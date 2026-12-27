"""Verify bounded graph caching on varied requests, then compare throughput."""
import json,os,subprocess
from llama_vram_test import run,environment
from speculative_full_model import ROOT,OUT

os.environ['GGML_CUDA_GRAPH_CACHE_LIMIT']='4'
from llama_vram_quality import evaluate
evaluate('quality_bounded')
for mode in ['original','native','ans16384']:
 run(mode,tokens=128,trials=3,tag='bounded_'+mode)
args=[str(ROOT/'llama-vram-build/bin/test-backend-ops.exe'),'test','-o','MUL_MAT','-b','CUDA0','-p','type_a=(q2_K|q3_K|q4_K|f16),type_b=f32,.*k=256,']
with (ROOT/'llama_vram_backend_ops_final.log').open('wb') as f:
 r=subprocess.run(args,env=environment('original'),stdout=f,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
assert r.returncode==0
(OUT/'llama_vram_cache_tests.json').write_text(json.dumps({'status':'completed','graph_cache_limit':4}))
