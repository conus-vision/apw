"""Append compact row/group coordinates for uniform-format GEMV kernels."""
import json,sys,shutil
import numpy as np
from llama_vram_pack import HEADER
from speculative_full_model import ROOT,OUT
from group_mixed_formats import unpack_map

def run(mode='native'):
 source=ROOT/('llama_vram_'+mode);target=ROOT/('llama_vram_'+mode+'_rows');target.mkdir(exist_ok=True);rows=[]
 for path in source.glob('*.lvw'):
  data=bytearray(path.read_bytes());h=list(HEADER.unpack_from(data));k,n,groups=h[2:5];maps=h[17]
  ids=unpack_map(bytes(data[maps:maps+(groups+3)//4]),groups).reshape(n,k//256)
  counts=np.stack([(ids==j).sum(axis=1) for j in range(4)],axis=1)
  prefixes=np.vstack([np.zeros((1,4),np.uint32),np.cumsum(counts,axis=0)]).astype('<u4').tobytes()
  columns=b''.join(np.nonzero(ids==j)[1].astype(np.uint8).tobytes() for j in range(4))
  previous=len(data);assert previous%256==0;h[8]=previous//256
  data.extend(prefixes);data.extend(bytes((-len(data))%256));data.extend(columns);data.extend(bytes((-len(data))%256))
  h[24]=len(data);data[:136]=HEADER.pack(*h);(target/path.name).write_bytes(data)
  rows.append(dict(name=path.name,bytes=len(data),extra_bytes=len(data)-previous))
 shutil.copyfile(source/'tables.bin',target/'tables.bin')
 report=dict(status='completed',source_mode=mode,records=rows,total_bytes=sum(x['bytes'] for x in rows),extra_bytes=sum(x['extra_bytes'] for x in rows))
 (target/'manifest.json').write_text(json.dumps(report,indent=2));(OUT/f'llama_vram_rows_{mode}.json').write_text(json.dumps(report,indent=2));print('LLAMA_VRAM_ROWS',mode,report['extra_bytes'],flush=True)

if __name__=='__main__':
 for mode in sys.argv[1:] or ['native','ans16384']:run(mode)
