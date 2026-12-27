"""Check both task profiles on the same 128 held-out questions as before."""
import json
from llama_vram_test import run
from speculative_full_model import OUT
from vram_tokenizer import tokenizer
from domain_prompt_check import prompt
from domain_sensitive_experiment import correct_answer

def evaluate(tag='quality_native'):
 data=json.loads((OUT/'expert_switch_dataset.json').read_text())['questions'];old=json.loads((OUT/'expert_switch_quality.json').read_text())['profiles'];tok=tokenizer()
 cfg=json.loads((OUT/'llama_vram_config_native.json').read_text());requests=[]
 for q in data:
  requests.append(dict(id=q['id'],profile=int(q['domain']=='arithmetic'),tokens=tok.encode(prompt(q),add_special_tokens=False).ids))
 requests.append(dict(requests[0],id='switch_back_check'))
 cfg.update(requests=requests,new_tokens=48,stop_eos=True,warm_tokens=8)
 p=OUT/'llama_vram_quality_config.json';p.write_text(json.dumps(cfg,indent=2));result=run('native',config=p,tag=tag)
 records=[]
 for q,r in zip(data,result['runs']):
  ref=next(x for x in old[q['domain']]['answers'] if x['id']==q['id']);text=r['text'].strip()
  records.append(dict(id=q['id'],domain=q['domain'],response=text,correct=correct_answer(q,text),previous_response=ref['response'],previous_correct=ref['correct'],text_exact=text==ref['response']))
 summary={}
 for d in ['programming','arithmetic']:
  rows=[x for x in records if x['domain']==d]
  summary[d]=dict(n=len(rows),correct=sum(x['correct'] for x in rows),previous_correct=sum(x['previous_correct'] for x in rows),same_text=sum(x['text_exact'] for x in rows),lost=sum(x['previous_correct'] and not x['correct'] for x in rows),gained=sum(not x['previous_correct'] and x['correct'] for x in rows))
 repeated=result['runs'][0]['tokens']==result['runs'][-1]['tokens'];assert repeated
 report=dict(status='completed',summary=summary,records=records,switch_back_exact=repeated,scope='Existing fixed 128-question held-out set. No training or profile selection based on this test. Fast packed kernel uses standard Q8_1 activation quantization; saved reference used expanded FP16 weights.')
 (OUT/f'llama_vram_{tag}_summary.json').write_text(json.dumps(report,indent=2));print('LLAMA_VRAM_QUALITY',summary,flush=True)

if __name__=='__main__':evaluate()
