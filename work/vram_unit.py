"""Meaningful native-bit and dequantization checks before model integration."""
import json,time
import numpy as np,gguf
from vram_driver import GPU,I
from vram_pack import load,make_layout,encode,frequencies,WIDTHS,BASE
from group_mixed_render import variant_arrays
from group_mixed_formats import values
from speculative_full_model import OUT

def run():
 reader,layout,ids=load();t=next(t for t in reader.tensors if t.name in layout);parts=[np.asarray(a[:2048]).copy() for a in variant_arrays(t)]
 # Small deterministic table suffices to exercise ANS state/renormalization.
 rng=np.random.default_rng(773);freq=np.full((604,256),8,np.uint16);freq[:,0]=2056
 cdf=np.c_[np.zeros(604,np.uint16),np.cumsum(freq,axis=1)[:,:-1]].astype(np.uint16);lut=np.empty((604,4096),np.uint32)
 for c in range(604):
  for s in range(256):lut[c,int(cdf[c,s]):int(cdf[c,s])+int(freq[c,s])]=s|(int(freq[c,s])<<8)|(int(cdf[c,s])<<20)
 tables=dict(freq=freq,cdf=cdf,lut=lut);gpu=GPU();records=[]
 try:
  dp=gpu.upload(lut,'LUT')
  for kind in range(5):
   if kind<4:a=parts[kind];expected=values(a,kind)
   else:
    t6=next(t for t in reader.tensors if t.tensor_type.name=='Q6_K');a=np.asarray(t6.data).reshape(-1,210)[:2048].copy();expected=gguf.quants.dequantize(a,gguf.GGMLQuantizationType.Q6_K).astype(np.float16)
   raw,maps,ranks,spec,planes=make_layout(a,kind=kind);rp=gpu.upload(raw,'native');sp=gpu.upload(spec,'spec');out=gpu.malloc(expected.nbytes,'FP16')
   gpu.launch('dequant',(expected.size+255)//256,256,rp,0,0,sp,0,out,I(1));got=gpu.read(out,expected.shape,np.float16)
   assert np.array_equal(got,expected),(kind,float(np.max(np.abs(got.astype(float)-expected))))
   records.append(dict(kind=kind,native_values_equal=True));gpu.free(rp);gpu.free(sp);gpu.free(out)
  local=rng.integers(0,4,2048,dtype=np.uint8);raw,maps,ranks,spec,planes=make_layout(parts,local)
  rp=gpu.upload(raw,'mixed');mp=gpu.upload(maps,'maps');ap=gpu.upload(ranks,'ranks');sp=gpu.upload(spec,'spec');op=gpu.malloc(2048*512,'FP16')
  gpu.launch('dequant',2048,256,rp,mp,ap,sp,0,op,I(1));got=gpu.read(op,(2048,256),np.float16);expected=np.empty_like(got)
  for k in range(4):expected[local==k]=values(parts[k][local==k],k)
  assert np.array_equal(got,expected);records.append(dict(mixed_values_equal=True))
  for size in [1,31,32,33,511,512,16383,16384,16501]:
   raw=rng.choice(np.arange(256,dtype=np.uint8),size=size,p=np.r_[.501953125,np.full(255,.001953125)]).astype(np.uint8)
   # Use one byte-plane; manual small width by splitting the byte stream.
   from vram_pack import lib,PAGE,PAGE_DTYPE
   buf=np.empty(PAGE*2+512,np.uint8);chunks=[];descs=[];pos=0
   for b in range(0,size,PAGE):
    piece=raw[b:b+PAGE];length=lib.encode_page(piece.ctypes.data,len(piece),freq[0].ctypes.data,cdf[0].ctypes.data,buf.ctypes.data)
    chunks.append(buf[:length].tobytes());descs.append((pos,b,len(piece),0));pos+=length
   blob=np.frombuffer(b''.join(chunks),np.uint8);desc=np.array(descs,dtype=PAGE_DTYPE)
   cp=gpu.upload(blob,'ANS');pp=gpu.upload(desc,'pages');op2=gpu.malloc(size,'decoded')
   gpu.launch('ans_decode',(len(desc)+7)//8,256,cp,pp,dp,op2,I(len(desc)));back=gpu.read(op2,(size,),np.uint8);assert np.array_equal(back,raw),size
   for p in [cp,pp,op2]:gpu.free(p)
  records.append(dict(ans_roundtrip_sizes=[1,31,32,33,511,512,16383,16384,16501]))
  result=dict(status='passed',records=records,owned_peak_bytes=gpu.peak,memory=gpu.info());(OUT/'vram_unit_results.json').write_text(json.dumps(result,indent=2));print('VRAM_UNITS',result,flush=True)
 finally:gpu.close()

if __name__=='__main__':run()
