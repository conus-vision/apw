"""Offline byte-rANS preparation. Original quantized bits are preserved exactly."""
import ctypes as C,json,time,struct
from pathlib import Path
import numpy as np,gguf
from speculative_full_model import ROOT,OUT,MODEL
from group_mixed_render import variant_arrays
from group_mixed_formats import pack_map,SIZES
PACK=ROOT/'vram_pack';PACK.mkdir(exist_ok=True)
WIDTHS=[56,84,110,144,210];BASE=np.cumsum([0]+WIDTHS[:-1]).tolist();PAGE=16384;ROWS=2048
PAGE_DTYPE=np.dtype([('input','<u8'),('output','<u4'),('size','<u2'),('context','<u2')])
lib=C.CDLL(str(ROOT/'vram_codec.dll'))
lib.byte_counts.argtypes=[C.c_void_p,C.c_size_t,C.c_uint,C.c_void_p]
lib.encode_page.argtypes=[C.c_void_p,C.c_uint,C.c_void_p,C.c_void_p,C.c_void_p];lib.encode_page.restype=C.c_size_t

def load():
 plan=json.loads((OUT/'group_mixed_plans.json').read_text());layout={r['name']:r for r in plan['layout']}
 ids=np.load(ROOT/'group_quant_cache/protected30.ids.npy',mmap_mode='r');reader=gguf.GGUFReader(MODEL)
 return reader,layout,ids

def frequencies():
 path=PACK/'tables.npz'
 if path.exists():return dict(np.load(path))
 reader,layout,ids=load();counts=np.zeros((sum(WIDTHS),256),np.uint64);start=time.perf_counter()
 for i,t in enumerate(reader.tensors):
  if t.tensor_type.name not in ['Q4_K','Q6_K']:continue
  if t.name in layout:
   r=layout[t.name];local=ids[r['begin']:r['end']];parts=variant_arrays(t)
   for b in range(0,len(local),32768):
    for kind in range(4):
     a=np.ascontiguousarray(parts[kind][b:b+32768][local[b:b+32768]==kind]);c=counts[BASE[kind]:BASE[kind]+WIDTHS[kind]]
     lib.byte_counts(a.ctypes.data,len(a),WIDTHS[kind],c.ctypes.data)
  else:
   kind=3 if t.tensor_type.name=='Q4_K' else 4;a=np.ascontiguousarray(t.data).reshape(-1,WIDTHS[kind]);c=counts[BASE[kind]:BASE[kind]+WIDTHS[kind]]
   lib.byte_counts(a.ctypes.data,len(a),WIDTHS[kind],c.ctypes.data)
  if i%32==0:print('VRAM_TABLES',i,round(time.perf_counter()-start,1),flush=True)
 desired=(counts.astype(np.float64)+1);desired=desired/desired.sum(axis=1,keepdims=True)*4096
 freq=np.maximum(1,np.floor(desired).astype(np.int32))
 for c in range(len(freq)):
  while freq[c].sum()<4096:freq[c,np.argmax(desired[c]-freq[c])]+=1
  while freq[c].sum()>4096:
   score=np.where(freq[c]>1,freq[c]-desired[c],-1.e20);freq[c,np.argmax(score)]-=1
 freq=freq.astype(np.uint16);cdf=np.c_[np.zeros(len(freq),np.uint16),np.cumsum(freq,axis=1)[:,:-1]].astype(np.uint16)
 lut=np.empty((len(freq),4096),np.uint32)
 for c in range(len(freq)):
  for s in range(256):lut[c,int(cdf[c,s]):int(cdf[c,s])+int(freq[c,s])]=s|(int(freq[c,s])<<8)|(int(cdf[c,s])<<20)
 np.savez(path,freq=freq,cdf=cdf,lut=lut);return dict(freq=freq,cdf=cdf,lut=lut)

def make_layout(parts,local=None,kind=None,group_start=0):
 counts=[0]*4;offsets=[0]*4;streams=[];plane_info=[];pos=0
 if local is None:
  a=parts;idx=kind if kind<4 else 0;counts[idx]=len(a);offsets[idx]=0
  streams.append(np.ascontiguousarray(a.T).ravel());plane_info=[(0,len(a),kind)];groups=len(a);maps=np.empty(0,np.uint64);ranks=np.empty(0,np.uint32)
 else:
  groups=len(local);padded=np.pad(local,(0,(-len(local))%32));maps=np.frombuffer(pack_map(padded),np.uint64).copy()
  sizes=np.stack([(padded.reshape(-1,32)==k).sum(axis=1) for k in range(4)],axis=1)
  ranks=np.vstack([np.zeros((1,4),np.uint32),np.cumsum(sizes,axis=0)[:-1]]).astype(np.uint32).ravel()
  for k in range(4):
   a=np.ascontiguousarray(parts[k][local==k]);counts[k]=len(a);offsets[k]=pos
   streams.append(np.ascontiguousarray(a.T).ravel());plane_info.append((pos,len(a),k));pos+=a.size
  kind=-1
 spec=np.array(counts+offsets+[groups,kind&0xffffffff,group_start,0],np.uint32)
 raw=np.concatenate(streams);return raw,maps,ranks,spec,plane_info

def encode(raw,planes,tables,base_offset=0):
 payload=[];pages=[];pos=0;buf=np.empty(PAGE*2+512,np.uint8)
 for begin,n,kind in planes:
  if n==0:continue
  if n<512:
   for b in range(begin,begin+n*WIDTHS[kind],PAGE):
    size=min(PAGE,begin+n*WIDTHS[kind]-b);blob=raw[b:b+size].tobytes()
    pages.append((base_offset+pos,b,size,65535));payload.append(blob);pos+=len(blob)
   continue
  for plane in range(WIDTHS[kind]):
   context=BASE[kind]+plane;f=tables['freq'][context];c=tables['cdf'][context]
   for b in range(0,n,PAGE):
    size=min(PAGE,n-b);at=begin+plane*n+b;a=raw[at:at+size]
    length=lib.encode_page(a.ctypes.data,size,f.ctypes.data,c.ctypes.data,buf.ctypes.data)
    if length>=size:blob=a.tobytes();ctx=65535
    else:blob=buf[:length].tobytes();ctx=context
    pages.append((base_offset+pos,at,size,ctx));payload.append(blob);pos+=len(blob)
 return b''.join(payload),np.array(pages,dtype=PAGE_DTYPE)

def pack(mode):
 global PAGE
 assert mode in ['original','mixed_native','mixed_ans','mixed_ans_4k'];PAGE=4096 if mode=='mixed_ans_4k' else 16384;path=PACK/(mode+'.json')
 if path.exists():
  old=json.loads(path.read_text())
  if all((PACK/(mode+'.'+suffix+'.bin')).exists() and (PACK/(mode+'.'+suffix+'.bin')).stat().st_size==old[field] for suffix,field in [('code','code_bytes'),('pages','page_bytes'),('aux','aux_bytes')]):return old
 reader,layout,ids=load();tables=frequencies() if mode.startswith('mixed_ans') else None
 result=dict(mode=mode,tile_rows=ROWS,page_size=PAGE,tensors={},tiles=[],source_bytes=MODEL.stat().st_size);start=time.perf_counter()
 with (PACK/(mode+'.code.bin')).open('wb') as code,(PACK/(mode+'.pages.bin')).open('wb') as pages,(PACK/(mode+'.aux.bin')).open('wb') as aux:
  def append_aux(a):
   pad=(-aux.tell())%8
   if pad:aux.write(bytes(pad))
   at=aux.tell();aux.write(a.tobytes());return at
  for t in reader.tensors:
   if t.tensor_type.name=='F32':continue
   kind=3 if t.tensor_type.name=='Q4_K' else 4;n=int(t.shape[1]);k=int(t.shape[0]);raw_source=np.asarray(t.data).reshape(-1,WIDTHS[kind])
   tensor=dict(n=n,k=k,kind=kind,tiles=[])
   if t.name=='token_embd.weight':
    tensor.update(code_offset=code.tell(),raw_bytes=t.n_bytes,embedding=True);code.write(raw_source.tobytes());result['tensors'][t.name]=tensor;continue
   mixed=t.name in layout and mode!='original';variants=variant_arrays(t) if mixed else None
   for row in range(0,n,ROWS):
    rows=min(ROWS,n-row);b=row*k//256;e=(row+rows)*k//256
    if mixed:
     l=layout[t.name];local=ids[l['begin']+b:l['begin']+e];parts=[a[b:e] for a in variants]
     raw,maps,ranks,spec,planes=make_layout(parts,local,group_start=b)
    else:raw,maps,ranks,spec,planes=make_layout(raw_source[b:e],kind=kind,group_start=b)
    cp=code.tell();pp=pages.tell()
    if mode.startswith('mixed_ans'):blob,desc=encode(raw,planes,tables,cp);code.write(blob);pages.write(desc.tobytes());npages=len(desc)
    else:code.write(raw.tobytes());npages=0
    tile=dict(tensor=t.name,row=row,rows=rows,k=k,groups=e-b,group_start=b,code_offset=cp,code_bytes=code.tell()-cp,
      pages_offset=pp,npages=npages,raw_bytes=raw.nbytes,map_offset=append_aux(maps),rank_offset=append_aux(ranks),spec_offset=append_aux(spec),mixed=mixed)
    tensor['tiles'].append(len(result['tiles']));result['tiles'].append(tile)
   result['tensors'][t.name]=tensor
   if len(result['tensors'])%16==0:print('VRAM_PACK',mode,len(result['tensors']),round(time.perf_counter()-start,1),flush=True)
  result.update(code_bytes=code.tell(),page_bytes=pages.tell(),aux_bytes=aux.tell(),elapsed_s=time.perf_counter()-start)
 path.write_text(json.dumps(result,indent=2));print('VRAM_PACK_DONE',mode,{k:v for k,v in result.items() if k not in ['tensors','tiles']},flush=True);return result

if __name__=='__main__':
 import sys
 for mode in sys.argv[1:] or ['original','mixed_native','mixed_ans']:pack(mode)
