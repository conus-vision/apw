import json,os,statistics as st
from llama_vram_test import run
from speculative_full_model import OUT
os.environ['GGML_CUDA_GRAPH_CACHE_LIMIT']='1';os.environ['GGML_CUDA_VRAM_PREFILL']='stock'
summary={}
for name in ['original','fast','exact','budget3']:
 os.environ['GGML_CUDA_VRAM_DECODE']='stock-warp' if name=='exact' else 'q8'
 result=run('original' if name=='original' else 'native',config=OUT/f'llama_vram_v2_bench_{name}_config.json',tag=f'v2_final_{name}')
 rows=result['runs'];mem=[result['loaded'],result['warmed']]+[r['memory'] for r in rows]
 summary[name]=dict(median_tps=st.median(r['tokens_per_second'] for r in rows),min_tps=min(r['tokens_per_second'] for r in rows),max_tps=max(r['tokens_per_second'] for r in rows),max_observed_vram=max(m['local_used'] for m in mem),nonlocal_max=max(m['nonlocal_used'] for m in mem),median_ttft_ms=1000*st.median(r['first_token_s'] for r in rows),sidecar_weight_upload_after_load=rows[-1]['memory']['sidecar_uploaded']-result['loaded']['sidecar_uploaded'])
 summary[name]['vram_saving_pct']=100*(1-summary[name]['max_observed_vram']/summary['original']['max_observed_vram'])
 (OUT/'llama_vram_v2_final_bench_summary.json').write_text(json.dumps(summary,indent=2))
print('FINAL_BENCHMARK',summary,flush=True)
