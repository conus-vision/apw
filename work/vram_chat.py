"""Run one or more labelled tasks without reloading compressed GPU weights."""
import argparse,json,time
from pathlib import Path
from vram_model import Model
from vram_graph_model import GraphModel
from vram_tokenizer import tokenizer,chat_prompt,choose_profile

def run():
 p=argparse.ArgumentParser();p.add_argument('--task');p.add_argument('--tasks-json',type=Path)
 p.add_argument('--profile',choices=['auto','programming','arithmetic','base'],default='auto')
 p.add_argument('--codec',choices=['mixed_native','mixed_ans','mixed_ans_4k'],default='mixed_ans')
 p.add_argument('--cache',choices=['none','native','fp16'],default='none');p.add_argument('--cache-mib',type=int,default=0)
 p.add_argument('--tokens',type=int,default=64);p.add_argument('--context',type=int,default=512);p.add_argument('--graph',action='store_true')
 a=p.parse_args();assert bool(a.task)!=bool(a.tasks_json),'Provide exactly one of --task or --tasks-json'
 tasks=json.loads(a.tasks_json.read_text(encoding='utf8')) if a.tasks_json else [dict(task=a.task,profile=a.profile)]
 tok=tokenizer();model=(GraphModel if a.graph else Model)(a.codec,a.cache,a.cache_mib,context=a.context)
 try:
  if a.graph:
   for item in tasks:
    task=item if isinstance(item,str) else item['task'];requested=a.profile if isinstance(item,str) else item.get('profile',a.profile)
    model.prepare(choose_profile(task,requested))
  for item in tasks:
   task=item if isinstance(item,str) else item['task'];requested=a.profile if isinstance(item,str) else item.get('profile',a.profile);profile=choose_profile(task,requested)
   ids=tok.encode(chat_prompt(task),add_special_tokens=False).ids;assert len(ids)+a.tokens<=a.context,'Request exceeds configured context'
   begin=time.perf_counter();next_token=model.prompt(ids,profile);first=time.perf_counter()-begin;answer=[];start=time.perf_counter()
   for i in range(a.tokens):
    if next_token in [128001,128008,128009]:break
    answer.append(next_token)
    if i+1<a.tokens:next_token=model.step(next_token)
   elapsed=time.perf_counter()-start
   print(json.dumps(dict(profile=profile,text=tok.decode(answer,skip_special_tokens=True),generated_tokens=len(answer),first_token_s=first,
    generation_after_first_s=elapsed,memory=model.snapshot()),ensure_ascii=False),flush=True)
 finally:model.close()

if __name__=='__main__':run()
