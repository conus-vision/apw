"""Corrected single-BOS evaluation; no forced-choice grammar or prompt re-tokenization."""
import json,re,time
from domain_quantization_pilot import Server
from domain_sensitive_experiment import correct_answer,DOMAINS
from domain_prompt_check import prompt
from speculative_full_model import MODEL,ROOT,OUT,request
from group_quant_questions import dataset

def evaluate(model,tag,data):
    rows=[]
    with Server(model,tag) as server:
        for q in data:
            tokens=request(server.port,'/tokenize',{'content':prompt(q),'add_special':False,'parse_special':True})['tokens']
            assert tokens[0]==128000 and tokens[1]!=128000
            r=request(server.port,'/completion',{'prompt':tokens,'n_predict':48,'temperature':0,'seed':619,'cache_prompt':False,'stream':False},timeout=120)
            assert r['tokens_evaluated']==len(tokens),(q['id'],r['tokens_evaluated'],len(tokens))
            text=r['content'].strip()
            rows.append(dict(id=q['id'],domain=q['domain'],split=q['split'],response=text,correct=correct_answer(q,text),prompt_tokens=len(tokens)))
            if len(rows)%32==0:print('GROUP_QUALITY',tag,len(rows),flush=True)
    return dict(tag=tag,file_bytes=model.stat().st_size,answers=rows,owned_server_stopped=True,
        summary={d:{s:dict(correct=sum(r['correct'] for r in rows if r['domain']==d and r['split']==s),n=sum(r['domain']==d and r['split']==s for r in rows)) for s in ('calibration','heldout')} for d in DOMAINS})

def baseline():
    result=evaluate(MODEL,'group_single_bos_baseline',dataset())
    (OUT/'group_quality_baseline.json').write_text(json.dumps(result,indent=2))
    print('GROUP_BASELINE_COMPLETE',result['summary'],flush=True)

def validate():
    path=OUT/'group_calibration_tokens.json';rows=json.loads(path.read_text());validation=json.loads((OUT/'group_activation_calibration.json').read_text())
    with Server(MODEL,'group_single_bos_validation') as server:
        for row,entry in zip(rows,validation['validation']):
            r=request(server.port,'/completion',{'prompt':row['tokens'],'n_predict':1,'temperature':0,'cache_prompt':False,'n_probs':20,'post_sampling_probs':False})
            assert r['tokens_evaluated']==len(row['tokens'])
            row['native_top']=r['completion_probabilities'][0]['top_logprobs'];row['native_prediction']=r['content']
            top=row['native_top'][0];entry['native_top']=top;entry['same_top_id']=top['id']==entry['reference_top_ids'][0]
            entry['native_top_in_reference_top5']=top['id'] in entry['reference_top_ids']
    path.write_text(json.dumps(rows,indent=2));validation['prompt_protocol']='Explicit token list, exactly one BOS; native/reference inputs identical.'
    validation['same_top1']=sum(e['same_top_id'] for e in validation['validation'])
    validation['native_top_in_reference_top5']=sum(e['native_top_in_reference_top5'] for e in validation['validation'])
    (OUT/'group_activation_calibration.json').write_text(json.dumps(validation,indent=2))
    assert validation['same_top1']>=43 and validation['native_top_in_reference_top5']==48,validation['same_top1']
    print('REFERENCE_VALIDATED',validation['same_top1'],validation['native_top_in_reference_top5'],flush=True)

if __name__=='__main__':validate();baseline()
