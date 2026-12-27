"""Fair short-context speed/memory and held-out quality comparisons."""
import json,os,statistics as st
from llama_vram_test import run
from speculative_full_model import ROOT,OUT,MODEL
from domain_sensitive_experiment import correct_answer

def main():
 os.environ['GGML_CUDA_GRAPH_CACHE_LIMIT']='1';os.environ['GGML_CUDA_VRAM_PREFILL']='stock'
 modes=[('original','original','q8',MODEL),('fast','native','q8',MODEL),('exact','native','stock-warp',MODEL),('budget3','native','q8',ROOT/'llama_vram_v2_q6_to_q3.gguf')]
 summary={}
 for name,mode,decode,model in modes:
  os.environ['GGML_CUDA_VRAM_DECODE']=decode
  cfg=json.loads((OUT/'llama_vram_config_bounded_original.json' if mode=='original' else OUT/'llama_vram_config_bounded_native.json').read_text())
  cfg.update(model=str(model),context=512,new_tokens=128,warm_tokens=32)
  p=OUT/f'llama_vram_v2_bench_{name}_config.json';p.write_text(json.dumps(cfg));r=run(mode,config=p,tag=f'v2_bench_{name}')
  memories=[r['loaded'],r['warmed']]+[x['memory'] for x in r['runs']]
  summary[name]=dict(median_tps=st.median(x['tokens_per_second'] for x in r['runs']),min_tps=min(x['tokens_per_second'] for x in r['runs']),max_tps=max(x['tokens_per_second'] for x in r['runs']),max_observed_vram=max(x['local_used'] for x in memories),median_ttft_ms=1000*st.median(x['first_token_s'] for x in r['runs']),nonlocal_max=max(x['nonlocal_used'] for x in memories))
  (OUT/'llama_vram_v2_bench_summary.json').write_text(json.dumps(summary,indent=2))
 questions=json.loads((OUT/'expert_switch_dataset.json').read_text())['questions']
 previous=json.loads((OUT/'expert_switch_quality.json').read_text())['profiles'];quality={}
 for name,mode,decode,model in modes[1:]:
  os.environ['GGML_CUDA_VRAM_DECODE']=decode
  cfg=json.loads((OUT/'llama_vram_quality_config.json').read_text());cfg.update(model=str(model),context=512,warm_tokens=8)
  p=OUT/f'llama_vram_v2_quality_{name}_config.json';p.write_text(json.dumps(cfg));result=run(mode,config=p,tag=f'v2_quality_{name}')
  records=[]
  for q,r in zip(questions,result['runs']):
   ref=next(x for x in previous[q['domain']]['answers'] if x['id']==q['id']);text=r['text'].strip()
   records.append(dict(id=q['id'],domain=q['domain'],response=text,correct=correct_answer(q,text),previous_correct=ref['correct'],same_text=text==ref['response']))
  domains={}
  for d in ['programming','arithmetic']:
   rows=[x for x in records if x['domain']==d];domains[d]=dict(n=len(rows),correct=sum(x['correct'] for x in rows),same_text=sum(x['same_text'] for x in rows),lost=sum(x['previous_correct'] and not x['correct'] for x in rows),gained=sum(not x['previous_correct'] and x['correct'] for x in rows))
  assert result['runs'][0]['tokens']==result['runs'][-1]['tokens']
  quality[name]=dict(summary=domains,records=records,repeat_exact=True)
  (OUT/'llama_vram_v2_quality_summary.json').write_text(json.dumps(quality,indent=2));print('QUALITY',name,domains,flush=True)
 print('BENCHMARK',summary,flush=True)

if __name__=='__main__':main()
