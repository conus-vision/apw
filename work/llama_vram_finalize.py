"""Final default-path checks and the optional stock-FP16 compatibility profile."""
import json,os,subprocess,sys
from speculative_full_model import ROOT,OUT
from llama_vram_test import run

os.environ['GGML_CUDA_GRAPH_CACHE_LIMIT']='4'
subprocess.run([sys.executable,'-X','utf8',str(ROOT/'llama_vram_release_checks.py')],check=True)
run('native',tokens=64,trials=1,fp16=True,tag='compatibility')
ref=json.loads((OUT/'llama_vram_run_long_reference.json').read_text())['runs'][0]
compat=json.loads((OUT/'llama_vram_run_long_compat.json').read_text())['runs'][0]
assert ref['tokens']==compat['tokens'] and ref['first_top']==compat['first_top']
(OUT/'llama_vram_compatibility_check.json').write_text(json.dumps(dict(status='passed',long_prefix_tokens=len(ref['tokens']),long_top10_bit_exact=True,
    interpretation='The stock F16 cuBLAS path uses COMPUTE_16F and F16 output; the fast tiled path uses F32 accumulation/output. Stock dispatch on a temporary full F16 matrix matches the saved expanded reference on this request. This is not a proof for arbitrary prompts.'),indent=2))
