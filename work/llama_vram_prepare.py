"""Regenerate only the llama.cpp sidecars, using the existing local GGUF."""
import argparse,json,os
import numpy as np,gguf
from speculative_full_model import ROOT,OUT,MODEL
from llama_vram_integrity import verify_source,verify_packets

def run(modes,check_only=False):
 verify_source()
 if check_only:
  for mode in modes:verify_packets(mode)
  print('LLAMA_VRAM_INTEGRITY_OK',flush=True);return
 quantizer=ROOT/'quantizer/ggml-base.dll'
 if quantizer.exists():os.environ['LLAMA_VRAM_QUANTIZER_DLL']=str(quantizer)
 from domain_native_quantize import cached_tensor
 from group_mixed_formats import unpack_map,ternary
 from group_sensitivity_scores import CACHE
 layout={r['name']:r for r in json.loads((OUT/'group_mixed_plans.json').read_text())['layout']}
 with np.load(OUT/'recovery_base_selection.npz') as f:ids=unpack_map(f['packed'].tobytes(),int(f['groups']))
 CACHE.mkdir(exist_ok=True);np.save(CACHE/'protected30.ids.npy',ids)
 for index,t in enumerate(t for t in gguf.GGUFReader(MODEL).tensors if t.name in layout):
  cached_tensor(t,2);cached_tensor(t,3);path=CACHE/(t.name+'.T128.bin')
  if not path.exists() or path.stat().st_size!=layout[t.name]['groups']*56:
   raw=np.asarray(t.data).reshape(-1,144);temp=path.with_suffix('.partial')
   with temp.open('wb') as f:
    for b in range(0,len(raw),4096):f.write(ternary(raw[b:b+4096]).tobytes())
   temp.replace(path)
  print('LLAMA_VRAM_CACHES',index+1,80,flush=True)
 from llama_vram_pack import run as pack
 for mode in modes:
  pack('native' if mode=='native' else 'ans',16384)
  verify_packets(mode)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--modes',nargs='+',choices=['native','ans16384'],default=['native']);p.add_argument('--check-only',action='store_true');a=p.parse_args();run(a.modes,a.check_only)
