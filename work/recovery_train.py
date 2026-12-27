"""Two epochs of rank-8 supervised adaptation; select only by frozen dev NLL."""
import json,time,random,hashlib,math
import numpy as np,torch
from speculative_full_model import OUT,ROOT
from recovery_model import RecoveryModel

PATH=OUT/'recovery_training.json'

def run(smoke=False):
    torch.set_num_threads(8);torch.set_num_interop_threads(1);torch.manual_seed(81020)
    data=json.loads((OUT/'recovery_tokens.json').read_text());train=[r for r in data['rows'] if r['split']=='train'];dev=[r for r in data['rows'] if r['split']=='dev']
    report=dict(status='running',rank=8,epochs=2,batch_size=8,learning_rate=.001,seed=81020,steps=[],checkpoints=[],
        selection='Minimum answer-token cross entropy on the fixed 64-example development split; test answers are not loaded or used for optimization.',
        train_examples=len(train),dev_examples=len(dev),dataset_sha256=data['dataset_sha256'],base='protected30')
    model=RecoveryModel(rank=8);start=time.perf_counter()
    def save():PATH.write_text(json.dumps(report,indent=2))
    try:
        got=model.predict_first(data['reference']);n=len(got)
        match=sum(a[0]==b['native_top'][0]['id'] for a,b in zip(got,data['reference']))
        top5=sum(b['native_top'][0]['id'] in a for a,b in zip(got,data['reference']))
        report['reference_validation']=dict(n=n,top1=match,top5=top5,our_top5=got)
        assert match>=n-2 and top5==n,report['reference_validation']
        print('RECOVERY_REFERENCE_VALIDATED',match,top5,n,flush=True);save()
        def validation():
            total=0.;tokens=0
            with torch.no_grad():
                for i in range(0,len(dev),8):
                    loss,num=model.loss(dev[i:i+8]);total+=float(loss)*num;tokens+=num
            return total/tokens
        report['baseline_dev_nll']=validation();save();print('RECOVERY_BASE_DEV',report['baseline_dev_nll'],flush=True)
        optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=0.)
        schedule=[]
        for epoch in range(2):
            order=list(train);random.Random(81020+epoch).shuffle(order)
            schedule.extend([order[i:i+8] for i in range(0,len(order),8)])
        best=(report['baseline_dev_nll'],None);total_steps=2 if smoke else len(schedule)
        for step,rows in enumerate(schedule[:total_steps],1):
            lr=.001*min(1.,step/8)*(.2+.8*.5*(1+math.cos(math.pi*(step-1)/max(1,total_steps-1))))
            optimizer.param_groups[0]['lr']=lr;optimizer.zero_grad(set_to_none=True);t0=time.perf_counter()
            loss,num=model.loss(rows,trace=smoke and step==1)
            assert torch.isfinite(loss);loss.backward();gn=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            assert torch.isfinite(gn);optimizer.step()
            row=dict(step=step,answer_nll=float(loss.detach()),tokens=num,gradient_norm=float(gn),lr=lr,elapsed_s=time.perf_counter()-t0)
            report['steps'].append(row);save();print('RECOVERY_STEP',json.dumps(row),flush=True)
            if step%32==0 or step==total_steps:
                val=validation();path=ROOT/f'recovery_adapter_step{step:03d}.npz';meta=model.save(path,step,val)
                report['checkpoints'].append(dict(step=step,dev_nll=val,path=str(path),bytes=path.stat().st_size));save()
                if val<best[0]:best=(val,str(path))
                print('RECOVERY_CHECKPOINT',step,val,best,flush=True)
        report.update(status='smoke_completed' if smoke else 'completed',selected_adapter=best[1],selected_dev_nll=best[0],elapsed_s=time.perf_counter()-start,
            trainable_parameters=sum(p.numel() for p in model.parameters()),gpu_cached_weight_bytes=model.engine.cached,
            gemm_calls=model.engine.calls,host_to_device_bytes=model.engine.uploaded)
        save();print('RECOVERY_TRAINING_COMPLETE',report['selected_adapter'],report['elapsed_s'],flush=True)
    finally:model.close()

if __name__=='__main__':
    import sys;run('--smoke' in sys.argv)
