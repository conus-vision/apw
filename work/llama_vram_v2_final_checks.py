"""Validate final paired CUDA decoder, long prompts, profiles and stock ops."""
import json,os,subprocess,sys
from llama_vram_test import run,environment
from speculative_full_model import ROOT,OUT

os.environ['GGML_CUDA_GRAPH_CACHE_LIMIT']='1';os.environ['GGML_CUDA_VRAM_PREFILL']='stock';os.environ['GGML_CUDA_VRAM_DECODE']='stock-warp'
checks={}
for mode in ['native','ans16384']:
 cfg=json.loads((OUT/'llama_vram_validation_config_native.json').read_text());p=OUT/f'llama_vram_v2_validate_{mode}_config.json';p.write_text(json.dumps(cfg))
 r=run(mode,config=p,tag=f'v2_validate_{mode}');v=r['validation'];assert not v['native_bytes_mismatch'] and not v['fp16_mismatch'];checks[mode]=v
refs={}
for profile in [0,1]:
 for row in json.loads((OUT/f'llama_vram_run_v2_long_ref{profile}.json').read_text())['runs']:refs[row['id']]=row
r=run('native',config=OUT/'llama_vram_v2_long_config.json',tag='v2_long_exact_final');rows=[]
for row in r['runs']:
 ref=refs[row['id']];assert row['tokens']==ref['tokens'] and row['first_top']==ref['first_top'],row['id']
 rows.append(dict(id=row['id'],input_tokens=row['input_tokens'],tokens_exact=True,first_top_exact=True,tps=row['tokens_per_second'],local_bytes=row['memory']['local_used'],ttft_s=row['first_token_s']))
checks['long_exact']=rows
cfg=json.loads((OUT/'llama_vram_v2_long_config.json').read_text());cfg['adapters']=[];p=OUT/'llama_vram_v2_long_original_config.json';p.write_text(json.dumps(cfg));run('original',config=p,tag='v2_long_original')
run('native',config=OUT/'llama_vram_v2_bench_exact_config.json',tag='v2_bench_exact_final')
r=run('native',config=OUT/'llama_vram_v2_quality_exact_config.json',tag='v2_quality_exact_final');old=json.loads((OUT/'llama_vram_run_v2_quality_exact.json').read_text());assert all(a['tokens']==b['tokens'] for a,b in zip(r['runs'],old['runs']))
checks['quality_final_tokens_exact']=len(r['runs'])
args=[str(ROOT/'llama-vram-build/bin/test-backend-ops.exe'),'test','-o','MUL_MAT','-b','CUDA0','-p','type_a=(q2_K|q3_K|q4_K|f16),type_b=f32,.*k=256,']
p=subprocess.run(args,env=environment('original'),capture_output=True,creationflags=subprocess.CREATE_NO_WINDOW);(ROOT/'llama_vram_v2_backend_ops.log').write_bytes(p.stdout+p.stderr)
assert p.returncode==0 and b'102/102 tests passed' in p.stdout+p.stderr;checks['stock_backend_ops']=102
subprocess.run([sys.executable,'-X','utf8',str(ROOT/'llama_vram_chat.py'),'--tasks-json',str(OUT/'llama_vram_example_tasks.json'),'--tokens','12','--compute-mode','exact'],check=True)
r=json.loads((OUT/'llama_vram_chat_result.json').read_text());assert r['runs'][0]['tokens']==r['runs'][-1]['tokens'];checks['cli_profile_repeat_exact']=True
(OUT/'llama_vram_v2_final_checks.json').write_text(json.dumps(checks,indent=2));print('V2_FINAL_CHECKS_PASS',flush=True)
