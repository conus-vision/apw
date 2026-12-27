"""Task-labelled greedy generation and switch-back checks against saved native answers."""
import json,time
from vram_graph_model import GraphModel
from vram_tokenizer import tokenizer
from domain_prompt_check import prompt
from domain_sensitive_experiment import correct_answer
from speculative_full_model import OUT

def run():
 data=json.loads((OUT/'expert_switch_dataset.json').read_text())['questions'];previous=json.loads((OUT/'expert_switch_quality.json').read_text())['profiles']
 chosen=[q for d in ['programming','arithmetic'] for q in [x for x in data if x['domain']==d][:2]]
 tok=tokenizer();m=GraphModel('mixed_ans_4k');rows=[]
 try:
  for profile in ['programming','arithmetic']:m.prepare(profile)
  for q in chosen+[chosen[0]]:
   profile=q['domain'];ids=tok.encode(prompt(q),add_special_tokens=False).ids;start=time.perf_counter();token=m.prompt(ids,profile);answer=[]
   for _ in range(48):
    if token in [128001,128008,128009]:break
    answer.append(token);token=m.step(token)
   text=tok.decode(answer,skip_special_tokens=True).strip();ref=next(x for x in previous[profile]['answers'] if x['id']==q['id'])
   rows.append(dict(id=q['id'],profile=profile,response=text,native_response=ref['response'],exact_text=text==ref['response'],correct=correct_answer(q,text),native_correct=ref['correct'],elapsed_s=time.perf_counter()-start))
   print('VRAM_PROFILE_QA',rows[-1],flush=True)
  assert rows[0]['response']==rows[-1]['response'],'Switch-back changed output'
  result=dict(status='completed',rows=rows,switch_back_exact=True,memory=m.snapshot(),scope='Four short functional checks plus repeated first request, not a new capability benchmark. Both adapters and precision patches remain GPU-resident.')
  assert result['memory']['weight_upload_bytes_since_ready']==0
  (OUT/'vram_profile_quality.json').write_text(json.dumps(result,indent=2))
 finally:m.close()

if __name__=='__main__':run()
