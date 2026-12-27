"""Batch-one Llama GPU inference with VRAM-resident compressed weights.

GPU: ANS, dequantization, cuBLAS, RMSNorm, RoPE, attention/KV and LoRA.
CPU: scheduling, input tokens, final argmax transfer. No weight H2D in step.
"""
import json,time,ctypes as C
import numpy as np,gguf
from vram_driver import GPU,I,P
from vram_pack import PACK
from speculative_full_model import ROOT,OUT,MODEL

class Model:
 def __init__(self,mode='mixed_ans',cache_kind='none',cache_mib=0,context=512,fused=True,gpu_factory=None):
  assert context<=2048;self.mode=mode;self.ctx=context;self.pos=0;self.profile='programming';self.cache_kind=cache_kind;self.cache_budget=cache_mib*1024**2
  self.fused=fused;self.ans=mode.startswith('mixed_ans');self.index=json.loads((PACK/(mode+'.json')).read_text());self.tiles=self.index['tiles'];self.tensors=self.index['tensors'];self.g=(gpu_factory or GPU)();self.initial=self.g.snapshot()
  assert self.ans or self.index.get('native_layout'),'Run vram_native_layout.py first'
  g=self.g;self.code=g.upload(np.memmap(PACK/(mode+'.code.bin'),np.uint8,'r'),'compressed_or_native_weights')
  p=PACK/(mode+'.pages.bin');self.pages=g.upload(np.memmap(p,np.uint8,'r') if p.stat().st_size else np.empty(0,np.uint8),'page_descriptors')
  self.aux=g.upload(np.memmap(PACK/(mode+'.aux.bin'),np.uint8,'r'),'selectors_ranks_specs')
  self.tables=0
  if self.ans:
   with np.load(PACK/'tables.npz') as f:self.tables=g.upload(f['lut'],'ANS_tables')
  self.patch_specs={};self.patch_meta={};self.adapters={};self.norms={};reader=gguf.GGUFReader(MODEL);source={t.name:t for t in reader.tensors}
  for name,t in source.items():
   if t.tensor_type.name=='F32' and name!='rope_freqs.weight':self.norms[name]=g.upload(np.asarray(t.data).copy(),'norm_parameters')
  inv=(500000.**(-np.arange(0,128,2,dtype=np.float32)/128))/np.asarray(source['rope_freqs.weight'].data).reshape(-1)
  self.inv=g.upload(inv.astype(np.float32),'rope_parameters')
  if mode!='original':
   patches=json.loads((OUT/'expert_restoration.json').read_text())['chosen'];patch_arrays=[];offset=0
   for p in patches:
    a=np.asarray(source[p['tensor']].data).reshape(-1,144)[p['begin_group']:p['end_group']].copy();patch_arrays.append(a.ravel());p['byte_offset']=offset;offset+=a.nbytes
   patch_base=g.upload(np.concatenate(patch_arrays),'precision_patch_native')
   hostaux=np.memmap(PACK/(mode+'.aux.bin'),np.uint8,'r');specs=[];meta=[]
   for i,tile in enumerate(self.tiles):
    spec=hostaux[tile['spec_offset']:tile['spec_offset']+48].copy().view(np.uint32)
    chosen=[p for p in patches if p['tensor']==tile['tensor'] and p['begin_group']<tile['group_start']+tile['groups'] and p['end_group']>tile['group_start']]
    spec[-1]=len(chosen);self.patch_meta[i]=len(meta)*16
    meta.extend([(patch_base+p['byte_offset'],p['begin_group'],p['end_group']) for p in chosen]);specs.append(spec)
    tile['has_patch']=bool(chosen)
   dtype=np.dtype([('ptr','<u8'),('begin','<u4'),('end','<u4')]);self.patch_p=g.upload(np.array(meta,dtype=dtype),'patch_descriptors')
   self.math_specs=g.upload(np.stack(specs),'math_specs')
   arrays=[];adapteroffset=0;references={}
   for profile,filename in [('programming','recovery_adapter_r8.gguf'),('arithmetic','expert_adapter_r8.gguf')]:
    refs={}
    for t in gguf.GGUFReader(OUT/filename).tensors:
     a=np.ascontiguousarray(t.data);refs[t.name]=adapteroffset;arrays.append(a.view(np.uint8).ravel());adapteroffset+=a.nbytes
    references[profile]=refs
   ap=g.upload(np.concatenate(arrays),'both_adapters_fp16')
   self.adapters={profile:{name:(ap+refs[name+'.lora_a'],ap+refs[name+'.lora_b']) for name in self.tensors if name+'.lora_a' in refs} for profile,refs in references.items()}
  maxnative=max(t['raw_bytes'] for t in self.tiles);maxfp16=max(t['groups']*512 for t in self.tiles)
  self.scratch_native=g.malloc(maxnative,'native_scratch') if self.ans else 0
  self.scratch_planar=g.malloc(maxnative,'planar_scratch') if self.ans else 0
  self.scratch_half=g.malloc(maxfp16,'FP16_tile_scratch') if not fused else 0
  self.buf={};sizes={'x':4096,'norm':4096,'q':4096,'k':1024,'v':1024,'att':4096,'delta':4096,'gate':14336,'up':14336,
   'logits':128256,'small':8,'scores':32*context}
  for key,n in sizes.items():self.buf[key]=g.malloc(n*4,'activation_buffers')
  self.xhalf=g.malloc(14336*2,'activation_half');self.smallhalf=g.malloc(16,'activation_half');self.next=g.malloc(4,'argmax')
  kvbytes=32*context*8*128*4;self.kc=g.malloc(kvbytes,'KV_FP32');self.vc=g.malloc(kvbytes,'KV_FP32');g.zero(self.kc,kvbytes);g.zero(self.vc,kvbytes)
  self.cache={};self.valid={};used=0;self.cache_allocator='single_slab'
  if cache_kind!='none':
   cache_base=g.malloc(self.cache_budget,'decoded_cache_'+cache_kind);g.zero(cache_base,self.cache_budget)
   rank=sorted(range(len(self.tiles)),key=lambda i:self.tiles[i]['npages']/max(1,(self.tiles[i]['raw_bytes'] if cache_kind=='native' else self.tiles[i]['groups']*512)),reverse=True)
   for i in rank:
    size=self.tiles[i]['raw_bytes'] if cache_kind=='native' else self.tiles[i]['groups']*512
    aligned=(used+63)//64*64
    if aligned+size<=self.cache_budget:self.cache[i]=cache_base+aligned;used=aligned+size
  self.cache_used=used;self.cache_allocated=self.cache_budget if cache_kind!='none' else 0;self.counters=dict(weight_requests=0,native_hits=0,fp16_hits=0,entropy_decodes=0,dequantizations=0)
  self.loaded=g.snapshot();self.upload_at_ready=g.uploaded
 def reset(self,profile=None):
  if profile is not None:
   assert profile in ['programming','arithmetic','base','teacher_base'];self.profile=profile
  self.pos=0
 def tile_context(self,i):
  t=self.tiles[i]
  if self.mode!='original' and self.profile in ['arithmetic','teacher_base']:spec=self.math_specs+i*48;patch=self.patch_p+self.patch_meta[i]
  else:spec=self.aux+t['spec_offset'];patch=0
  return (self.aux+t['map_offset'],self.aux+t['rank_offset'],spec,patch)
 def native(self,i):
  t=self.tiles[i];g=self.g
  if self.ans:
   if self.cache_kind=='native' and i in self.cache and i in self.valid:raw=self.cache[i];self.counters['native_hits']+=1
   else:
    raw=self.cache[i] if self.cache_kind=='native' and i in self.cache else self.scratch_native
    g.launch('ans_decode',(t['npages']+7)//8,256,self.code,self.pages+t['pages_offset'],self.tables,self.scratch_planar,I(t['npages']))
    g.launch('unplane',((t['groups']+127)//128,1,4),256,self.scratch_planar,raw,self.aux+t['spec_offset'])
    self.counters['entropy_decodes']+=1
    if self.cache_kind=='native' and i in self.cache:self.valid[i]='shared'
  else:raw=self.code+t['code_offset']
  return raw
 def weight(self,i):
  t=self.tiles[i];g=self.g;self.counters['weight_requests']+=1
  key=self.profile if t.get('has_patch') else 'shared'
  if self.cache_kind=='fp16' and i in self.cache and self.valid.get(i)==key:self.counters['fp16_hits']+=1;return self.cache[i]
  raw=self.native(i);maps,ranks,spec,patch=self.tile_context(i)
  out=self.cache[i] if self.cache_kind=='fp16' and i in self.cache else self.scratch_half
  assert out;g.launch('dequant',t['groups'],256,raw,maps,ranks,spec,patch,out,I(0))
  self.counters['dequantizations']+=1
  if self.cache_kind=='fp16' and i in self.cache:self.valid[i]=key
  return out
 def lin(self,name,x,y):
  t=self.tensors[name];g=self.g;n=t['n'];k=t['k'];g.launch('tohalf',(k+255)//256,256,x,self.xhalf,I(k))
  for i in t['tiles']:
   tile=self.tiles[i]
   if self.fused and not (self.cache_kind=='fp16' and i in self.cache):
    self.counters['weight_requests']+=1;raw=self.native(i);maps,ranks,spec,patch=self.tile_context(i)
    g.launch('gemv_native',(tile['rows']+7)//8,256,raw,maps,ranks,spec,patch,self.xhalf,y+tile['row']*4,I(k),I(tile['rows']))
   else:g.gemm(self.weight(i),self.xhalf,y+tile['row']*4,tile['rows'],k)
  if name in self.adapters.get(self.profile,{}):
   a,b=self.adapters[self.profile][name];g.gemm(a,self.xhalf,self.buf['small'],8,k)
   g.launch('tohalf',1,256,self.buf['small'],self.smallhalf,I(8));g.gemm(b,self.smallhalf,y,n,8,beta=1.)
 def step(self,token,head=True,logits=False):
  assert self.pos<self.ctx;g=self.g;b=self.buf;t=self.tensors['token_embd.weight']
  g.launch('embed',16,256,self.code+t['code_offset'],b['x'],I(token),I(4096),I(t['kind']),I(144 if t['kind']==3 else 210))
  for layer in range(32):
   p=f'blk.{layer}.';g.launch('rms',1,256,b['x'],self.norms[p+'attn_norm.weight'],b['norm'],I(4096))
   for suffix,buf in [('attn_q','q'),('attn_k','k'),('attn_v','v')]:self.lin(p+suffix+'.weight',b['norm'],b[buf])
   g.launch('rope_cache',8,256,b['q'],b['k'],b['v'],self.inv,self.kc,self.vc,I(self.pos),I(self.ctx),I(layer))
   g.launch('att_scores',(32,self.pos+1,1),128,b['q'],self.kc,b['scores'],I(self.pos),I(self.ctx),I(layer))
   g.launch('att_values',32,256,b['scores'],self.vc,b['att'],I(self.pos),I(self.ctx),I(layer))
   self.lin(p+'attn_output.weight',b['att'],b['delta']);g.launch('add',16,256,b['x'],b['delta'],I(4096))
   g.launch('rms',1,256,b['x'],self.norms[p+'ffn_norm.weight'],b['norm'],I(4096))
   self.lin(p+'ffn_gate.weight',b['norm'],b['gate']);self.lin(p+'ffn_up.weight',b['norm'],b['up'])
   g.launch('silumul',56,256,b['gate'],b['up'],I(14336));self.lin(p+'ffn_down.weight',b['gate'],b['delta']);g.launch('add',16,256,b['x'],b['delta'],I(4096))
  self.pos+=1
  if not head:return None
  g.launch('rms',1,256,b['x'],self.norms['output_norm.weight'],b['norm'],I(4096));self.lin('output.weight',b['norm'],b['logits'])
  if logits:return g.read(b['logits'],(128256,))
  g.launch('argmax',1,256,b['logits'],self.next,I(128256));return int(g.read(self.next,(1,),np.int32)[0])
 def prompt(self,tokens,profile='programming',logits=False):
  self.reset(profile)
  for token in tokens[:-1]:self.step(token,head=False)
  return self.step(tokens[-1],logits=logits)
 def snapshot(self):
  r=self.g.snapshot();r.update(mode=self.mode,profile=self.profile,context=self.ctx,fused=self.fused,cache_kind=self.cache_kind,cache_allocated=self.cache_allocated,cache_used=self.cache_used,cache_allocator=self.cache_allocator,
   counters=dict(self.counters),weight_upload_bytes_since_ready=self.g.uploaded-self.upload_at_ready);return r
 def close(self):self.g.close()
