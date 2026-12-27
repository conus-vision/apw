"""Probe original-precision chunks against verified teacher-answer loss.

Candidate screening uses prior code/math local error, then actual whole-model
teacher-answer NLL decides which source Q4 chunks to restore. Heldout is unused.
"""
import json,time,gc,ctypes as C,shutil
import numpy as np,torch,gguf
from speculative_full_model import OUT,ROOT,MODEL
from group_sensitivity_scores import CACHE
from group_mixed_formats import SIZES
from recovery_model import RecoveryModel
from group_mixed_render import render
from recovery_native import AdapterServer
from speculative_full_model import request

def run():
    teacher=json.loads((OUT/'expert_teacher_answers.json').read_text());config=teacher['config']
    plan=json.loads((OUT/'group_mixed_plans.json').read_text());ids=np.load(CACHE/'protected30.ids.npy');layout={x['name']:x for x in plan['layout']}
    questions={q['id']:q for q in teacher['selected']};cal=[questions[i] for i in teacher['restoration_calibration_ids']]
    candidates=[];block=config['chunk_groups']
    for t in plan['layout']:
        s=np.load(CACHE/(t['name']+'.scores.npy'),mmap_mode='r');local=ids[t['begin']:t['end']]
        for b in range(0,len(local),block):
            end=min(len(local),b+block);at=local[b:end]
            cost=int(np.sum(144-np.asarray(SIZES)[at]));error=float(np.maximum(s[b:end,0,:],s[b:end,1,:])[np.arange(len(at)),at].sum())
            if cost>0:candidates.append(dict(tensor=t['name'],begin_group=b,end_group=end,extra_native_bytes=cost,screen_score=error/cost))
    candidates=sorted(candidates,key=lambda x:x['screen_score'],reverse=True)[:config['restore_candidates']]
    original={t.name:t for t in gguf.GGUFReader(MODEL).tensors};torch.set_num_threads(8);torch.set_num_interop_threads(1)
    model=RecoveryModel(cache_gib=6);start=time.perf_counter();path=OUT/'expert_restoration.json'
    report=dict(status='running',config=config,calibration_ids=teacher['restoration_calibration_ids'],candidates=[],prefixes=[],
        scope='Actual source-Q4 restoration in the same 80 FFN tensors; complete-model answer loss on teacher training examples. Not semantic ownership of weights, and not whole-model aggressive quantization.')
    def save():path.write_text(json.dumps(report,indent=2))
    def nll():
        total=0.;n=0
        with torch.no_grad():
            for b in range(0,len(cal),4):
                loss,count=model.loss(cal[b:b+4]);total+=float(loss)*count;n+=count
        return total/n
    def set_chunk(c,restore):
        name=c['tensor'];lo=c['begin_group'];hi=c['end_group'];w=model.weights[name]
        if restore:
            raw=original[name].data.reshape(-1,144)[lo:hi]
            values=gguf.quants.dequantize(raw,gguf.GGMLQuantizationType.Q4_K).astype(np.float16).ravel()
        else:values=np.asarray(model.tensors[name].data).reshape(-1)[lo*256:hi*256]
        if w.device:model.engine.upload(np.ascontiguousarray(values),C.c_void_p(w.device.value+lo*256*2))
        else:
            if not w.data.flags.writeable:w.data=w.data.copy()
            w.data.reshape(-1)[lo*256:hi*256]=values
    try:
        baseline=nll();report['baseline_teacher_nll']=baseline;save();print('EXPERT_RESTORE_BASE',baseline,flush=True)
        for i,c in enumerate(candidates):
            set_chunk(c,True)
            try:value=nll()
            finally:set_chunk(c,False)
            row=dict(c,teacher_nll=value,improvement=baseline-value,gain_per_byte=(baseline-value)/c['extra_native_bytes'])
            report['candidates'].append(row);save();print('EXPERT_RESTORE_PROBE',i+1,len(candidates),c['tensor'],row['improvement'],flush=True)
        repeat=nll();report['baseline_repeat_nll']=repeat;assert abs(repeat-baseline)<1e-4,(repeat,baseline)
        useful=sorted([c for c in report['candidates'] if c['improvement']>max(5e-5,5*abs(repeat-baseline))],key=lambda c:c['gain_per_byte'],reverse=True)
        best=(baseline,[]);active=[]
        for count in [1,2,4,8]:
            selected=useful[:min(count,config['maximum_restored_chunks'])]
            while sum(c['extra_native_bytes'] for c in selected)>config['maximum_extra_native_bytes']:selected=selected[:-1]
            if not selected or [c['tensor']+str(c['begin_group']) for c in selected]==[c['tensor']+str(c['begin_group']) for c in active]:continue
            for c in active:set_chunk(c,False)
            active=selected
            for c in active:set_chunk(c,True)
            value=nll();report['prefixes'].append(dict(chunks=len(active),extra_native_bytes=sum(c['extra_native_bytes'] for c in active),teacher_nll=value))
            if value<best[0]:best=(value,list(active))
            save();print('EXPERT_RESTORE_PREFIX',len(active),value,flush=True)
        chosen=best[1];new=ids.copy()
        for c in chosen:
            t=layout[c['tensor']];new[t['begin']+c['begin_group']:t['begin']+c['end_group']]=3
        np.save(CACHE/'teacher_restore.ids.npy',new)
        report.update(status='completed',chosen=chosen,chosen_teacher_nll=best[0],group_counts=np.bincount(new,minlength=4).tolist(),
            changed_groups=int(np.count_nonzero(new!=ids)),extra_native_bytes=sum(c['extra_native_bytes'] for c in chosen),elapsed_s=time.perf_counter()-start)
        save();print('EXPERT_RESTORATION_SELECTED',len(chosen),best[0],report['changed_groups'],flush=True)
    finally:model.close()
    del model;gc.collect()
    # Preserve the first branch's verified base before rendering the second branch.
    preserved=ROOT/'recovery_base_protected30.gguf'
    if not preserved.exists():shutil.copyfile(ROOT/'group_mixed_trial.gguf',preserved)
    _,info=render('teacher_restore');report['render']=info;save()
    reference=[]
    with AdapterServer(ROOT/'group_mixed_trial.gguf','expert_restored_reference') as server:
        for row in cal[::2]:
            tokens=row['tokens'][:row['prefix_length']]
            prediction=request(server.port,'/completion',{'prompt':tokens,'n_predict':1,'temperature':0,'cache_prompt':False,'n_probs':5,'post_sampling_probs':False})
            assert prediction['tokens_evaluated']==len(tokens)
            reference.append(dict(id=row['id'],tokens=tokens,native_top=prediction['completion_probabilities'][0]['top_logprobs']))
    report['reference']=reference;report['render_completed']=True;save()

if __name__=='__main__':run()
