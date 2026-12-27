"""Independent expanded-weight comparisons at multiple real prompt lengths."""
import json,os
from llama_vram_test import run
from speculative_full_model import ROOT,OUT,MODEL
from vram_tokenizer import tokenizer,chat_prompt

def main():
 tok=tokenizer();requests=[]
 known=json.loads((OUT/'llama_vram_v2_probe_config.json').read_text())['requests'][0]
 requests.append(dict(known,id='original_problem'))
 for p in [0,1]:
  for length in [1024,2048,4096]:
   if p==0:
    lines=[f'Record {i}: the service accepts a list of integers and keeps its original input unchanged.\n' for i in range(600)]
    ending='\nWrite a Python function that removes duplicates while preserving order. Explain the time and space complexity. Use a small example.'
   else:
    lines=[f'Ledger row {i}: an item has a price of 40 dollars; the warehouse has 12 shelves.\n' for i in range(600)]
    ending='\nIgnore the ledger rows. A train travels 180 km in 2.5 hours, then 120 km in 1.5 hours. Find its average speed over the entire journey and explain why averaging the two speeds is wrong.'
   prefix='Background notes for this task:\n'
   selected=[]
   for line in lines:
    if len(tok.encode(chat_prompt(prefix+''.join(selected)+line+ending),add_special_tokens=False).ids)>length:break
    selected.append(line)
   ids=tok.encode(chat_prompt(prefix+''.join(selected)+ending),add_special_tokens=False).ids
   requests.append(dict(id=f'profile{p}_length{length}',profile=p,tokens=ids))
 cfg=dict(model=str(MODEL),context=8192,batch=8192,ubatch=128,new_tokens=128,warm_tokens=16,stop_eos=False,
          adapters=[str(OUT/'recovery_adapter_r8.gguf'),str(OUT/'expert_adapter_r8.gguf')],requests=requests)
 os.environ['GGML_CUDA_GRAPH_CACHE_LIMIT']='1'
 refs={}
 for p,model in [(0,'recovery_base_protected30.gguf'),(1,'group_mixed_trial.gguf')]:
  c=dict(cfg,model=str(ROOT/model),requests=[x for x in requests if x['profile']==p]);path=OUT/f'llama_vram_v2_long_ref{p}_config.json';path.write_text(json.dumps(c))
  for r in run('original',config=path,tag=f'v2_long_ref{p}')['runs']:refs[r['id']]=r
 path=OUT/'llama_vram_v2_long_config.json';path.write_text(json.dumps(cfg));summary={}
 for name,decode in [('fast','q8'),('exact','stock-warp')]:
  os.environ['GGML_CUDA_VRAM_PREFILL']='stock';os.environ['GGML_CUDA_VRAM_DECODE']=decode
  result=run('native',config=path,tag=f'v2_long_{name}');rows=[]
  for r in result['runs']:
   ref=refs[r['id']];prefix=next((i for i,(a,b) in enumerate(zip(ref['tokens'],r['tokens'])) if a!=b),len(ref['tokens']))
   rows.append(dict(id=r['id'],input_tokens=r['input_tokens'],exact_tokens=r['tokens']==ref['tokens'],prefix_equal=prefix,first_top_exact=r['first_top']==ref['first_top'],tps=r['tokens_per_second'],local_bytes=r['memory']['local_used'],ttft_s=r['first_token_s']))
  summary[name]=rows;(OUT/'llama_vram_v2_long_summary.json').write_text(json.dumps(summary,indent=2));print('LONG_COMPARISON',name,rows,flush=True)

if __name__=='__main__':main()
