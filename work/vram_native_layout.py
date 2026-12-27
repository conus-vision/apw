"""One-time local transform: raw baselines use native group-major layout."""
import json
import numpy as np
from vram_pack import PACK,WIDTHS

def run(mode):
 path=PACK/(mode+'.json');index=json.loads(path.read_text())
 if index.get('native_layout'):return
 data=np.memmap(PACK/(mode+'.code.bin'),np.uint8,'r+');aux=np.memmap(PACK/(mode+'.aux.bin'),np.uint8,'r')
 for t in index['tiles']:
  spec=aux[t['spec_offset']:t['spec_offset']+48].view(np.uint32);kind=int(spec[9]);kinds=range(4) if kind==0xffffffff else [kind]
  for k in kinds:
   at=k if k<4 else 0;n=int(spec[at]);off=t['code_offset']+int(spec[4+at]);size=n*WIDTHS[k]
   if size:data[off:off+size]=data[off:off+size].reshape(WIDTHS[k],n).T.copy().ravel()
 data.flush();index['native_layout']=True;path.write_text(json.dumps(index,indent=2));print('NATIVE_LAYOUT',mode,flush=True)

if __name__=='__main__':
 for mode in ['original','mixed_native']:run(mode)
