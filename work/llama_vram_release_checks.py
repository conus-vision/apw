"""Exercise the public wrapper, bounded cache and the final GPU binary."""
import json,os,subprocess,sys
from speculative_full_model import ROOT,OUT
from llama_vram_test import run,environment

os.environ['GGML_CUDA_GRAPH_CACHE_LIMIT']='4'
subprocess.run([sys.executable,'-X','utf8',str(ROOT/'llama_vram_chat.py'),'--tasks-json',str(OUT/'llama_vram_example_tasks.json'),'--tokens','12'],check=True)
result=json.loads((OUT/'llama_vram_chat_result.json').read_text());assert result['runs'][0]['tokens']==result['runs'][-1]['tokens']
assert [r['profile'] for r in result['runs']]==[0,1,2,0]
for mode in ['native','ans16384_rows']:
 cfg=json.loads((OUT/'llama_vram_validation_config_native.json').read_text())
 path=OUT/f'llama_vram_release_validation_{mode}.json';path.write_text(json.dumps(cfg))
 result=run(mode,config=path,tag='release_validated_'+mode)
 assert result['validation']['native_bytes_mismatch']==0 and result['validation']['fp16_mismatch']==0
 args=[str(ROOT/'llama-vram-build/bin/test-backend-ops.exe'),'test','-o','MUL_MAT','-b','CUDA0','-p','type_a=(q2_K|q3_K|q4_K|f16),type_b=f32,.*k=256,']
 # One operation sweep after the custom kernel checks.
 if mode=='native':
  p=subprocess.run(args,env=environment('original'),capture_output=True,creationflags=subprocess.CREATE_NO_WINDOW)
  (ROOT/'llama_vram_backend_ops_release.log').write_bytes(p.stdout+p.stderr)
  assert p.returncode==0 and b'102/102 tests passed' in p.stdout+p.stderr,(p.returncode,(p.stdout+p.stderr)[-1000:])
(OUT/'llama_vram_release_checks.json').write_text(json.dumps({'status':'passed','cli_profiles':[0,1,2,0],'repeat_exact':True,'backend_tests':102}))
