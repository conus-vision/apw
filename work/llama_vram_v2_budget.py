"""Measure extra LOSSY Q6 conversion separately from the lossless CUDA codec."""
import ctypes as ct,json,struct,gc,os
from pathlib import Path
import numpy as np,gguf
from speculative_full_model import ROOT,OUT,MODEL,EXE
_dll_dir=os.add_dll_directory(str(EXE.parent))
os.environ['LLAMA_VRAM_QUANTIZER_DLL']=str(ROOT/'quantizer/ggml-base.dll')
from domain_native_quantize import _lib

def build(bits):
 reader=gguf.GGUFReader(MODEL);target=getattr(gguf.GGMLQuantizationType,f'Q{bits}_K');bs,size=gguf.GGML_QUANT_SIZES[target]
 cache=ROOT/'v2_budget_cache';cache.mkdir(exist_ok=True);parts={};records=[]
 for t in reader.tensors:
  if t.tensor_type!=gguf.GGMLQuantizationType.Q6_K:continue
  path=cache/f'{t.name}_{target.name}.bin'
  if not path.exists():
   tmp=path.with_suffix('.partial');cols=int(t.shape[0])
   with tmp.open('wb') as f:
    for row in range(0,int(t.shape[1]),128):
     a=np.ascontiguousarray(gguf.quants.dequantize(t.data[row:row+128],t.tensor_type),np.float32)
     dest=np.empty(a.size//bs*size,np.uint8);n=_lib.ggml_quantize_chunk(int(target),a.ctypes.data,dest.ctypes.data,0,len(a),cols,None)
     assert n==dest.nbytes;f.write(dest.tobytes())
   assert tmp.stat().st_size==t.n_elements//bs*size;tmp.replace(path)
  parts[t.name]=path;records.append(dict(name=t.name,source_bytes=t.n_bytes,target_bytes=path.stat().st_size))
 with MODEL.open('rb') as f:header=bytearray(f.read(reader.data_offset))
 plan=[];cursor=0
 for t in reader.tensors:
  cursor=(cursor+31)//32*32;part=parts.get(t.name);typ=target if part else t.tensor_type;length=part.stat().st_size if part else t.n_bytes
  at=t.field.offset+8+len(t.name.encode())+4+8*len(t.shape);struct.pack_into('<IQ',header,at,int(typ),cursor)
  plan.append((t,part,cursor,length));cursor+=length
 output=ROOT/f'llama_vram_v2_q6_to_q{bits}.gguf'
 with output.open('wb') as out,MODEL.open('rb') as source:
  out.write(header)
  for t,part,offset,length in plan:
   out.write(bytes(reader.data_offset+offset-out.tell()))
   if part:
    with part.open('rb') as f:
     while data:=f.read(16*1024*1024):out.write(data)
   else:
    source.seek(t.data_offset)
    while length:
     data=source.read(min(length,16*1024*1024));assert data;out.write(data);length-=len(data)
 check=gguf.GGUFReader(output);same=0
 for t,u in zip(reader.tensors,check.tensors):
  assert t.name==u.name
  if t.name not in parts:assert t.tensor_type==u.tensor_type and np.array_equal(t.data,u.data);same+=1
  else:
   assert u.tensor_type==target and u.n_bytes==parts[t.name].stat().st_size
   assert np.array_equal(u.data.reshape(-1),np.memmap(parts[t.name],np.uint8,'r'))
 report=dict(model=str(output),lossy=True,target=target.name,selected=records,unchanged_tensors_byte_exact=same,weight_bytes_saved=sum(r['source_bytes']-r['target_bytes'] for r in records),file_bytes=output.stat().st_size)
 (OUT/f'llama_vram_v2_budget_q{bits}.json').write_text(json.dumps(report,indent=2));print('BUDGET_MODEL',target,report['weight_bytes_saved'],flush=True)
 return output

if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser();p.add_argument('--bits',type=int,choices=[3,4],default=3);a=p.parse_args();build(a.bits)
