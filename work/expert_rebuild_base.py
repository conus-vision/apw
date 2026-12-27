"""Rebuild either frozen base using its shipped selector, without retuning.

Usage: python work/expert_rebuild_base.py protected30|teacher_restore
The original local Q4_K_M model is required. This writes an expanded evaluation
GGUF; it does not claim to implement compressed GPU inference.
"""
import json,sys,shutil
import numpy as np,gguf
from speculative_full_model import ROOT,OUT,MODEL
from group_sensitivity_scores import CACHE
from group_mixed_formats import unpack_map,ternary
from group_mixed_render import render
from domain_native_quantize import cached_tensor

def run(profile='teacher_restore'):
    assert profile in ['protected30','teacher_restore']
    selection='recovery_base_selection.npz' if profile=='protected30' else 'expert_base_selection.npz'
    plan=json.loads((OUT/'group_mixed_plans.json').read_text());layout={r['name']:r for r in plan['layout']}
    with np.load(OUT/selection) as f:ids=unpack_map(f['packed'].tobytes(),int(f['groups']))
    assert len(ids)==plan['groups'];CACHE.mkdir(exist_ok=True);np.save(CACHE/(profile+'.ids.npy'),ids)
    for t in gguf.GGUFReader(MODEL).tensors:
        if t.name not in layout:continue
        cached_tensor(t,2);cached_tensor(t,3)
        p=CACHE/(t.name+'.T128.bin');expected=layout[t.name]['groups']*56
        if not p.exists() or p.stat().st_size!=expected:
            raw=np.asarray(t.data).reshape(-1,144)
            with p.open('wb') as dest:
                for b in range(0,len(raw),4096):dest.write(ternary(raw[b:b+4096]).tobytes())
        print('EXPERT_REBUILD',profile,t.name,flush=True)
    result,info=render(profile)
    if profile=='protected30':shutil.copyfile(result,ROOT/'recovery_base_protected30.gguf')
    print('EXPERT_REBUILT',profile,info,flush=True);return result

if __name__=='__main__':run(sys.argv[1] if len(sys.argv)>1 else 'teacher_restore')
