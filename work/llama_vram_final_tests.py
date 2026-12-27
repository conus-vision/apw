"""Final benchmarks, independent GPU checks and held-out profile regression."""
import json,subprocess
from llama_vram_test import run,environment
from speculative_full_model import ROOT,OUT

if __name__=='__main__':
 args=[str(ROOT/'llama-vram-build/bin/test-backend-ops.exe'),'test','-o','MUL_MAT','-b','CUDA0','-p','type_a=(q2_K|q3_K|q4_K|f16),type_b=f32,.*k=256,']
 with (ROOT/'llama_vram_backend_ops.log').open('wb') as f:r=subprocess.run(args,env=environment('original'),stdout=f,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
 print('LLAMA_VRAM_BACKEND_TEST_EXIT',r.returncode,flush=True)
 if r.returncode:raise RuntimeError('Backend operation regression failed')
 for mode in ['original','native','ans16384']:
  run(mode,tokens=128,trials=3,tag='final_'+mode)
 for mode in ['native','ans16384_rows']:
  cfg=json.loads((OUT/'llama_vram_config_native.json').read_text());cfg.update(requests=[],adapters=[],warm_tokens=0,validate_native_dir=str(ROOT/'llama_vram_native'))
  path=OUT/f'llama_vram_validation_config_{mode}.json';path.write_text(json.dumps(cfg));run(mode,config=path,tag='validated_'+mode)
 from llama_vram_quality import evaluate
 evaluate()
 (OUT/'llama_vram_completed.json').write_text(json.dumps(dict(status='completed')))
