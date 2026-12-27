"""Rebuild native caches and GPU containers, without expanded FP16 model files."""
import json,hashlib
import numpy as np,gguf
from speculative_full_model import ROOT,OUT,MODEL
from domain_native_quantize import cached_tensor
from group_mixed_formats import unpack_map,ternary
from group_sensitivity_scores import CACHE
from vram_pack import pack
from vram_native_layout import run as native_layout

def run():
 digest=hashlib.sha256()
 with MODEL.open('rb') as f:
  for b in iter(lambda:f.read(16*1024*1024),b''):digest.update(b)
 assert digest.hexdigest()==MODEL.name.removeprefix('sha256-'),'Unexpected source model'
 plan=json.loads((OUT/'group_mixed_plans.json').read_text());layout={r['name']:r for r in plan['layout']}
 with np.load(OUT/'recovery_base_selection.npz') as f:ids=unpack_map(f['packed'].tobytes(),int(f['groups']))
 CACHE.mkdir(exist_ok=True);np.save(CACHE/'protected30.ids.npy',ids)
 for t in gguf.GGUFReader(MODEL).tensors:
  if t.name not in layout:continue
  cached_tensor(t,2);cached_tensor(t,3);p=CACHE/(t.name+'.T128.bin')
  if not p.exists() or p.stat().st_size!=layout[t.name]['groups']*56:
   raw=np.asarray(t.data).reshape(-1,144)
   with p.open('wb') as f:
    for b in range(0,len(raw),4096):f.write(ternary(raw[b:b+4096]).tobytes())
 for mode in ['original','mixed_native','mixed_ans','mixed_ans_4k']:pack(mode)
 for mode in ['original','mixed_native']:native_layout(mode)
 print('VRAM_PREPARATION_COMPLETE',flush=True)

if __name__=='__main__':run()
