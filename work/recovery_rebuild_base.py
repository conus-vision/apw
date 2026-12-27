"""Recreate the frozen protected30 base from the original authorized local blob.

Uses the packed selector shipped with the recovery experiment; never retunes it.
Native quantization caches and ternary scales are rebuilt only when missing.
"""
import json
import numpy as np,gguf
from speculative_full_model import ROOT,OUT,MODEL
from domain_native_quantize import cached_tensor
from group_mixed_formats import unpack_map,ternary
from group_sensitivity_scores import CACHE
from group_mixed_render import render

def run():
    plan=json.loads((OUT/'group_mixed_plans.json').read_text());layout={r['name']:r for r in plan['layout']}
    with np.load(OUT/'recovery_base_selection.npz') as f:ids=unpack_map(f['packed'].tobytes(),int(f['groups']))
    assert len(ids)==plan['groups'];CACHE.mkdir(exist_ok=True)
    np.save(CACHE/'protected30.ids.npy',ids)
    for i,t in enumerate(gguf.GGUFReader(MODEL).tensors):
        if t.name not in layout:continue
        cached_tensor(t,2);cached_tensor(t,3)
        path=CACHE/(t.name+'.T128.bin');expected=layout[t.name]['groups']*56
        if not path.exists() or path.stat().st_size!=expected:
            raw=np.asarray(t.data).reshape(-1,144)
            with path.open('wb') as dest:
                for start in range(0,len(raw),4096):dest.write(ternary(raw[start:start+4096]).tobytes())
        print('RECOVERY_REBUILD',t.name,flush=True)
    return render('protected30')

if __name__=='__main__':run()
