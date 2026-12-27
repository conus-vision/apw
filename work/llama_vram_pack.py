"""Export fixed mixed profiles for the private llama.cpp CUDA backend."""
import argparse,ctypes as C,json,struct,time,hashlib
from pathlib import Path
import numpy as np,gguf
from speculative_full_model import ROOT,OUT,MODEL
from group_mixed_render import variant_arrays
from group_mixed_formats import pack_map
from vram_pack import frequencies,BASE,WIDTHS

HEADER=struct.Struct('<8s16I8Q')
PATCH=struct.Struct('<IIQ')
PAGE=np.dtype([('input','<u8'),('output','<u4'),('size','<u2'),('kind','<u2')])

def run(mode='native',page_size=4096):
 target=ROOT/('llama_vram_'+(mode if mode=='native' else 'ans'+str(page_size)));target.mkdir(exist_ok=True)
 tables=frequencies();tables['lut'].tofile(target/'tables.bin')
 lib=C.CDLL(str(ROOT/'llama_vram_codec.dll'));lib.encode_interleaved.argtypes=[C.c_void_p,C.c_uint,C.c_uint,C.c_void_p,C.c_void_p,C.c_void_p];lib.encode_interleaved.restype=C.c_size_t
 layout={x['name']:x for x in json.loads((OUT/'group_mixed_plans.json').read_text())['layout']};ids=np.load(ROOT/'group_quant_cache/protected30.ids.npy',mmap_mode='r')
 chosen=json.loads((OUT/'expert_restoration.json').read_text())['chosen'];start=time.perf_counter();records=[]
 for t in gguf.GGUFReader(MODEL).tensors:
  if t.name not in layout:continue
  path=target/(t.name+'.lvw');r=layout[t.name];local=np.asarray(ids[r['begin']:r['end']]);groups=len(local);k=int(t.shape[0]);n=int(t.shape[1])
  counts=[int(np.count_nonzero(local==j)) for j in range(4)];offsets=[];native=[];pos=0;pages=[];payload=[];cp=0
  for kind,a in enumerate(variant_arrays(t)):
   pad=(-pos)%8
   if pad:native.append(bytes(pad));pos+=pad
   offsets.append(pos);a=np.ascontiguousarray(a[local==kind]);raw=a.ravel();native.append(raw.tobytes());pos+=len(raw)
   if mode!='native':
    width=WIDTHS[kind];step=max(1,page_size//width)*width;buf=np.empty(step*2+512,np.uint8);f=tables['freq'][BASE[kind]:BASE[kind]+width];c=tables['cdf'][BASE[kind]:BASE[kind]+width]
    for b in range(0,len(raw),step):
     chunk=raw[b:b+step];size=lib.encode_interleaved(chunk.ctypes.data,len(chunk),width,f.ctypes.data,c.ctypes.data,buf.ctypes.data)
     raw_page=size>=len(chunk);blob=chunk.tobytes() if raw_page else buf[:size].tobytes();pages.append((cp,offsets[-1]+b,len(chunk),kind|(32768 if raw_page else 0)));payload.append(blob);cp+=len(blob)
  raw=b''.join(native);blob=raw if mode=='native' else b''.join(payload)
  maps=pack_map(local);padded=np.pad(local,(0,(-groups)%32));sums=np.stack([(padded.reshape(-1,32)==j).sum(axis=1) for j in range(4)],axis=1)
  ranks=np.vstack([np.zeros((1,4),np.uint32),np.cumsum(sums,axis=0)[:-1]]).astype('<u4').tobytes()
  patchmeta=[];patchdata=[];pp=0
  for p in chosen:
   if p['tensor']!=t.name:continue
   a=np.asarray(t.data).reshape(-1,144)[p['begin_group']:p['end_group']].tobytes();patchmeta.append((p['begin_group'],p['end_group'],pp));patchdata.append(a);pp+=len(a)
  assert len(patchmeta)<=8
  sections=[maps,ranks,np.array(pages,dtype=PAGE).tobytes(),b''.join(patchdata),blob];section_offsets=[];out=bytearray(264)
  for section in sections:
   out.extend(bytes((-len(out))%256));section_offsets.append(len(out));out.extend(section)
  out.extend(bytes((-len(out))%256));header=HEADER.pack(b'LVRAM01\0',1,k,n,groups,int(mode!='native'),len(pages),len(patchmeta),0,*counts,*offsets,*section_offsets,len(blob),len(raw),len(out))
  out[:136]=header
  for j,p in enumerate(patchmeta):out[136+j*16:152+j*16]=PATCH.pack(*p)
  path.write_bytes(out)
  records.append(dict(name=t.name,k=k,n=n,groups=groups,bytes=len(out),native_bytes=len(raw),payload_bytes=len(blob),pages=len(pages),patch_bytes=pp,sha256=hashlib.sha256(out).hexdigest()))
  if len(records)%10==0:print('LLAMA_VRAM_PACK',mode,page_size,len(records),round(time.perf_counter()-start,1),flush=True)
 report=dict(status='completed',mode=mode,page_size=page_size,source_sha256=MODEL.name[7:],source_commit='27c54b4bbcefadedcec6397477cc2e866c1db716',records=records,total_bytes=sum(x['bytes'] for x in records),table_bytes=tables['lut'].nbytes,elapsed_s=time.perf_counter()-start)
 report['tables_sha256']=hashlib.sha256((target/'tables.bin').read_bytes()).hexdigest()
 (target/'manifest.json').write_text(json.dumps(report,indent=2));(OUT/('llama_vram_pack_'+target.name+'.json')).write_text(json.dumps(report,indent=2));print('LLAMA_VRAM_PACK_DONE',report['total_bytes'],flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--mode',choices=['native','ans'],default='native');p.add_argument('--page-size',type=int,default=4096);a=p.parse_args();run(a.mode,a.page_size)
