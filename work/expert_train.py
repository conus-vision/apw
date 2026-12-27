"""Distill verified original-model answers on the selectively restored base."""
import json,time,random,math
import torch
from speculative_full_model import OUT,ROOT
from recovery_model import RecoveryModel

def run():
    torch.set_num_threads(8);torch.set_num_interop_threads(1);torch.manual_seed(81020)
    teacher=json.loads((OUT/'expert_teacher_answers.json').read_text());config=teacher['config']
    restoration=json.loads((OUT/'expert_restoration.json').read_text());assert restoration['render_completed']
    train=[q for q in teacher['selected'] if q['split']=='train'];dev=[q for q in teacher['selected'] if q['split']=='dev'];batch=config['distillation_batch_size']
    path=OUT/'expert_training.json';report=dict(status='running',config=config,steps=[],checkpoints=[],train_examples=len(train),dev_examples=len(dev),
        seed=81020,selection='Minimum verified-teacher answer NLL on the separate development questions; heldout answers unused.',base='teacher_restore',rank=8)
    model=RecoveryModel(rank=8,cache_gib=6,base_profile='teacher_restore');start=time.perf_counter()
    def save():path.write_text(json.dumps(report,indent=2))
    def validation():
        total=0.;tokens=0
        with torch.no_grad():
            for b in range(0,len(dev),batch):
                loss,n=model.loss(dev[b:b+batch]);total+=float(loss)*n;tokens+=n
        return total/tokens
    try:
        reference=restoration['reference'];got=model.predict_first(reference)
        top1=sum(a[0]==b['native_top'][0]['id'] for a,b in zip(got,reference));top5=sum(b['native_top'][0]['id'] in a for a,b in zip(got,reference))
        report['reference_validation']=dict(n=len(reference),top1=top1,top5=top5);assert top1>=len(reference)-1 and top5==len(reference)
        report['baseline_dev_nll']=validation();save();best=(report['baseline_dev_nll'],None)
        print('EXPERT_TRAIN_BASE',report['baseline_dev_nll'],flush=True)
        optimizer=torch.optim.AdamW(model.parameters(),lr=config['maximum_learning_rate'],weight_decay=0.)
        schedule=[]
        for epoch in range(config['distillation_epochs']):
            order=list(train);random.Random(81020+epoch).shuffle(order);schedule.extend([order[i:i+batch] for i in range(0,len(order),batch)])
        for step,rows in enumerate(schedule,1):
            lr=config['maximum_learning_rate']*min(1.,step/4)*(.2+.8*.5*(1+math.cos(math.pi*(step-1)/max(1,len(schedule)-1))))
            optimizer.param_groups[0]['lr']=lr;optimizer.zero_grad(set_to_none=True);t0=time.perf_counter()
            loss,n=model.loss(rows);assert torch.isfinite(loss);loss.backward();gn=torch.nn.utils.clip_grad_norm_(model.parameters(),1.);assert torch.isfinite(gn);optimizer.step()
            row=dict(step=step,answer_nll=float(loss.detach()),tokens=n,gradient_norm=float(gn),lr=lr,elapsed_s=time.perf_counter()-t0)
            report['steps'].append(row);save();print('EXPERT_TRAIN_STEP',json.dumps(row),flush=True)
            if step in [16,32,len(schedule)]:
                val=validation();checkpoint=ROOT/f'expert_adapter_step{step:03d}.npz';model.save(checkpoint,step,val)
                report['checkpoints'].append(dict(step=step,dev_nll=val,path=str(checkpoint),bytes=checkpoint.stat().st_size))
                if val<best[0]:best=(val,str(checkpoint))
                save();print('EXPERT_TRAIN_CHECKPOINT',step,val,best,flush=True)
        report.update(status='completed',selected_adapter=best[1],selected_dev_nll=best[0],elapsed_s=time.perf_counter()-start,
            trainable_parameters=sum(p.numel() for p in model.parameters()),gpu_cached_weight_bytes=model.engine.cached)
        save();print('EXPERT_TRAIN_COMPLETE',best,flush=True)
    finally:model.close()

if __name__=='__main__':run()
