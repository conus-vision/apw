"""Separate prefill arithmetic from fast Q8_1 generation on the known mismatch."""
import json,os
from llama_vram_test import run
from speculative_full_model import ROOT,OUT

os.environ['GGML_CUDA_GRAPH_CACHE_LIMIT']='4'
cfg=json.loads((OUT/'llama_vram_context4096_native.json').read_text())
cfg.update(new_tokens=128,warm_tokens=32)
p=OUT/'llama_vram_v2_probe_config.json';p.write_text(json.dumps(cfg))
reference=dict(cfg,model=str(ROOT/'recovery_base_protected30.gguf'))
rp=OUT/'llama_vram_v2_ref_problem_config.json';rp.write_text(json.dumps(reference))
ref=run('original',config=rp,tag='v2_ref_problem')['runs'][0]
summary={}
for prefill in ['stock','tile16']:
 os.environ['GGML_CUDA_VRAM_PREFILL']=prefill
 r=run('native',config=p,tag='v2_'+prefill+'_problem')['runs'][0]
 equal=0
 for a,b in zip(ref['tokens'],r['tokens']):
  if a!=b:break
  equal+=1
 summary[prefill]=dict(equal_prefix_tokens=equal,total_tokens=len(ref['tokens']),first_top_exact=ref['first_top']==r['first_top'],tps=r['tokens_per_second'],memory=r['memory'],text=r['text'])
(OUT/'llama_vram_v2_probe_summary.json').write_text(json.dumps(summary,indent=2));print('V2_PROBE',summary,flush=True)
