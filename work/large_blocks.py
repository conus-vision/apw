"""Capacity-only sweep of larger sorting blocks. No GPU timing claim."""
import json
import numpy as np
from delta_codec import prepare,sizes,encode,decode
from cuda_microbench import ROOT,OUT

raw=np.load(ROOT/'llama_q_fp16_bits.npy')
results=[]
for block in (4096,16384,65536):
    base,delta,perm=prepare(raw,block)
    candidates=[sizes(base,delta,perm,k) for k in (0,1,2,3,4,5,6,7,8,10,12)]
    best=min(candidates,key=lambda c:c['payload_bytes'])
    codec=encode(raw,block,best['delta_bits'])
    exact=bool(np.array_equal(raw,decode(codec)))
    assert exact
    results.append({'best':best,'bit_exact':exact,'gpu_implementation':False,'candidates':candidates})
    print(json.dumps(best),flush=True)
(OUT/'large_blocks_capacity_only.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
