"""Collect verified original-model demonstrations without using heldout answers."""
import json,time,random,hashlib
from pathlib import Path
from speculative_full_model import OUT,MODEL,request
from recovery_native import AdapterServer
from domain_prompt_check import prompt
from domain_sensitive_experiment import correct_answer

CONFIG=dict(version=1,expert_domains=['programming','arithmetic'],teacher_source='original Q4_K_M',
    train_per_domain=64,dev_per_domain=24,calibration_per_domain=8,seed=92417,
    restore_candidates=16,maximum_restored_chunks=8,maximum_extra_native_bytes=24000000,
    chunk_groups=16384,restore_format='Original Q4_K groups',base='protected30',adapter_rank=8,
    distillation_epochs=2,distillation_batch_size=4,maximum_learning_rate=.0005,
    selection='Verified teacher answers; development answer NLL only; fresh and previous heldout answers excluded.',
    scope='Precision restoration pilot on the same 80 FFN tensors; other quantized matrices remain at their original precision. Not a test of ternarizing every model tensor.')

def run():
    config_path=OUT/'expert_experiment_config.json'
    if config_path.exists():assert json.loads(config_path.read_text())==CONFIG
    else:config_path.write_text(json.dumps(CONFIG,indent=2))
    path=OUT/'expert_teacher_answers.json'
    if path.exists():return json.loads(path.read_text())
    while True:
        q=OUT/'recovery_quality.json'
        if q.exists() and json.loads(q.read_text())['status']=='completed':break
        time.sleep(2)
    source=[q for q in json.loads((OUT/'recovery_dataset.json').read_text())['questions'] if q['split'] in ['train','dev']]
    rows=[]
    with AdapterServer(MODEL,'expert_original_teacher') as server:
        for q in source:
            prefix=request(server.port,'/tokenize',{'content':prompt(q),'add_special':False,'parse_special':True})['tokens']
            assert prefix[0]==128000 and prefix[1]!=128000
            r=request(server.port,'/completion',{'prompt':prefix,'n_predict':48,'temperature':0,'seed':619,'cache_prompt':False,'stream':False},timeout=120)
            assert r['tokens_evaluated']==len(prefix)
            answer=r['content'].strip();valid=correct_answer(q,answer)
            entry=dict(id=q['id'],domain=q['domain'],split=q['split'],family=q['family'],question=q['question'],teacher_answer=answer,verified_final_answer=valid)
            if valid:
                suffix=request(server.port,'/tokenize',{'content':answer+'<|eot_id|>','add_special':False,'parse_special':True})['tokens']
                entry.update(tokens=prefix+suffix,prefix_length=len(prefix))
            rows.append(entry)
            if len(rows)%32==0:print('EXPERT_TEACHER',len(rows),flush=True)
    rng=random.Random(CONFIG['seed']);chosen=[];counts={}
    for split,cap in [('train',CONFIG['train_per_domain']),('dev',CONFIG['dev_per_domain'])]:
        counts[split]={}
        for domain in CONFIG['expert_domains']:
            eligible=[r for r in rows if r['split']==split and r['domain']==domain and r['verified_final_answer']]
            rng.shuffle(eligible);selected=eligible[:cap];chosen+=selected;counts[split][domain]=dict(eligible=len(eligible),selected=len(selected))
    assert all(counts['train'][d]['selected']==CONFIG['train_per_domain'] for d in CONFIG['expert_domains']),counts
    calibration=[]
    for domain in CONFIG['expert_domains']:
        calibration += [r['id'] for r in chosen if r['split']=='train' and r['domain']==domain][:CONFIG['calibration_per_domain']]
    result=dict(status='completed',config=CONFIG,counts=counts,answers=rows,selected=chosen,restoration_calibration_ids=calibration,
        question_source_sha256=hashlib.sha256((OUT/'recovery_dataset.json').read_bytes()).hexdigest(),
        note='Teacher text is preserved for distillation, including formatting. The executable/constructed exact-answer check verifies the final answer, not every intermediate reasoning statement.')
    path.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8');print('EXPERT_TEACHER_READY',counts,flush=True);return result

if __name__=='__main__':run()
