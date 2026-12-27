"""Per-process real generation, task switches, memory and cache measurements."""
import argparse,json,time,statistics,os
from pathlib import Path
from vram_model import Model
from vram_tokenizer import tokenizer,chat_prompt,choose_profile
from speculative_full_model import OUT

TASKS={'programming':'Write a Python function that returns the sum of the squares of a list of numbers. Explain how it works.',
 'arithmetic':'Explain how to calculate 15 percent of 240, then show a second example with different numbers.'}

def run(mode,cache,mib,fused=True,graphs=False):
 tag=f'{mode}_{cache}{mib}'+('' if fused else '_cublas')+('_graph' if graphs else '');path=OUT/'vram_runs'/f'{tag}.json';path.parent.mkdir(exist_ok=True)
 tok=tokenizer();inputs={d:tok.encode(chat_prompt(t),add_special_tokens=False).ids for d,t in TASKS.items()}
 config=dict(tag=tag,mode=mode,cache=cache,cache_mib=mib,fused=fused,graphs=graphs,context=512,new_tokens=24,trials=2,tasks=TASKS,
  scope='Batch 1, all attention and KV on GPU, serial token-by-token prefill. Fixed 24 greedy tokens ignoring EOS for equal work; not a tuned serving runtime.')
 if graphs:
  from vram_graph_model import GraphModel
  cls=GraphModel
 else:cls=Model
 start=time.perf_counter();m=cls(mode,cache,mib,context=512,fused=fused);report=dict(status='running',config=config,pid=os.getpid(),initial=m.initial,loaded=m.loaded,load_s=time.perf_counter()-start,runs=[])
 def save():path.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
 try:
  if graphs:
   stamp=time.perf_counter()
   for profile in (['base'] if mode=='original' else ['programming','arithmetic']):m.prepare(profile)
   report['graph_preparation_s']=time.perf_counter()-stamp
  # Warm all matrix tiles and the cache without using the benchmark prompts.
  for token in [128000,2028,374,264]:m.step(token)
  report['warmed']=m.snapshot();save()
  for trial in range(2):
   order=['programming','arithmetic'] if trial==0 else ['arithmetic','programming']
   for domain in order:
    profile=choose_profile(TASKS[domain]);assert profile==domain
    if mode=='original':profile='base'
    m.g.sync();stamp=time.perf_counter();m.reset(profile);m.g.sync();switch_s=time.perf_counter()-stamp
    before=dict(m.counters);stamp=time.perf_counter();next_token=m.prompt(inputs[domain],profile);prefill_s=time.perf_counter()-stamp
    answer=[next_token];stamp=time.perf_counter()
    for _ in range(config['new_tokens']-1):next_token=m.step(next_token);answer.append(next_token)
    decode_s=time.perf_counter()-stamp;snapshot=m.snapshot()
    assert snapshot['weight_upload_bytes_since_ready']==0
    row=dict(trial=trial,domain=domain,profile=profile,input_tokens=len(inputs[domain]),output_tokens=answer,text=tok.decode(answer,skip_special_tokens=True),
      switch_s=switch_s,time_to_first_token_s=prefill_s,decode_s=decode_s,decode_tokens=len(answer)-1,decode_tps=(len(answer)-1)/decode_s,
      counters={k:m.counters[k]-before[k] for k in before},memory=snapshot)
    report['runs'].append(row);save();print('VRAM_BENCH_RUN',tag,trial,domain,row['decode_tps'],row['time_to_first_token_s'],snapshot['dxgi']['local_used'],flush=True)
  report['repeat_exact']={d:report['runs'][[r['domain'] for r in report['runs']].index(d)]['output_tokens']==[r for r in report['runs'] if r['domain']==d][-1]['output_tokens'] for d in TASKS}
  assert all(report['repeat_exact'].values()),'Profile switch/cache invalidation changed repeated output'
  report.update(status='completed',elapsed_s=time.perf_counter()-start,
   median_decode_tps=statistics.median(r['decode_tps'] for r in report['runs']),
   peak_dxgi_local=max(r['memory']['dxgi']['local_used'] for r in report['runs']),
   peak_dxgi_nonlocal=max(r['memory']['dxgi']['nonlocal_used'] for r in report['runs']),
   peak_owned=m.g.peak)
  from vram_windows_memory import query
  report['windows_process_memory']=query();save();print('VRAM_BENCH_COMPLETE',tag,report['median_decode_tps'],report['peak_dxgi_local'],flush=True)
 finally:m.close()

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--mode',default='mixed_ans');p.add_argument('--cache',default='none');p.add_argument('--mib',type=int,default=0);p.add_argument('--cublas',action='store_true');p.add_argument('--graph',action='store_true');a=p.parse_args();run(a.mode,a.cache,a.mib,not a.cublas,a.graph)
