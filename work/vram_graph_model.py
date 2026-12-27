"""CUDA Graph replay removes thousands of Python/driver launches per token."""
import ctypes as C
import numpy as np
from vram_driver import GPU,P,I
from vram_model import Model

class GraphGPU(GPU):
 def __init__(self):
  super().__init__();self.rt.cudaStreamCreate.argtypes=[C.POINTER(P)];self.rt.cudaStreamDestroy.argtypes=[P]
  self.rt.cudaStreamBeginCapture.argtypes=[P,I];self.rt.cudaStreamEndCapture.argtypes=[P,C.POINTER(P)]
  self.rt.cudaGraphInstantiateWithFlags.argtypes=[C.POINTER(P),P,C.c_ulonglong];self.rt.cudaGraphLaunch.argtypes=[P,P]
  self.rt.cudaGraphExecDestroy.argtypes=[P];self.rt.cudaGraphDestroy.argtypes=[P]
  self.blas.cublasSetStream_v2.argtypes=[P,P];self.stream=P();self.check(self.rt.cudaStreamCreate(C.byref(self.stream)),'stream')
  self.check(self.blas.cublasSetStream_v2(self.handle,self.stream),'blas stream')
 def close(self):super().close();self.rt.cudaStreamDestroy(self.stream)

class GraphModel(Model):
 def __init__(self,*args,**kwargs):
  assert kwargs.get('cache_kind','none')!='fp16','Graph mode uses profile-invariant native cache only'
  super().__init__(*args,**kwargs,gpu_factory=GraphGPU)
  assert self.cache_kind!='fp16';self.state=self.g.upload(np.array([128000,0],np.int32),'token_position_state');self.state_uploaded=0
  self.upload_at_ready=self.g.uploaded;self.graphs={};self.graph_counts={}
 def enqueue(self,head):
  g=self.g;b=self.buf;t=self.tensors['token_embd.weight']
  g.launch('embed_state',16,256,self.code+t['code_offset'],b['x'],self.state,I(4096),I(t['kind']),I(144 if t['kind']==3 else 210))
  for layer in range(32):
   p=f'blk.{layer}.';g.launch('rms',1,256,b['x'],self.norms[p+'attn_norm.weight'],b['norm'],I(4096))
   for suffix,buf in [('attn_q','q'),('attn_k','k'),('attn_v','v')]:self.lin(p+suffix+'.weight',b['norm'],b[buf])
   g.launch('rope_state',8,256,b['q'],b['k'],b['v'],self.inv,self.kc,self.vc,self.state,I(self.ctx),I(layer))
   g.launch('scores_state',(32,self.ctx,1),128,b['q'],self.kc,b['scores'],self.state,I(self.ctx),I(layer))
   g.launch('values_state',32,256,b['scores'],self.vc,b['att'],self.state,I(self.ctx),I(layer))
   self.lin(p+'attn_output.weight',b['att'],b['delta']);g.launch('add',16,256,b['x'],b['delta'],I(4096))
   g.launch('rms',1,256,b['x'],self.norms[p+'ffn_norm.weight'],b['norm'],I(4096))
   self.lin(p+'ffn_gate.weight',b['norm'],b['gate']);self.lin(p+'ffn_up.weight',b['norm'],b['up']);g.launch('silumul',56,256,b['gate'],b['up'],I(14336))
   self.lin(p+'ffn_down.weight',b['gate'],b['delta']);g.launch('add',16,256,b['x'],b['delta'],I(4096))
  if head:
   g.launch('rms',1,256,b['x'],self.norms['output_norm.weight'],b['norm'],I(4096));self.lin('output.weight',b['norm'],b['logits']);g.launch('argmax',1,256,b['logits'],self.next,I(128256))
 def prepare(self,profile):
  if (profile,True) in self.graphs:return
  self.reset(profile);Model.step(self,128000);self.g.sync();self.reset(profile)
  for head in [False,True]:
   before=dict(self.counters);graph=P();exe=P();g=self.g
   g.check(g.rt.cudaStreamBeginCapture(g.stream,0),'capture begin');self.enqueue(head)
   g.check(g.rt.cudaStreamEndCapture(g.stream,C.byref(graph)),'capture end')
   g.check(g.rt.cudaGraphInstantiateWithFlags(C.byref(exe),graph,0),'instantiate')
   self.graphs[(profile,head)]=(graph,exe);self.graph_counts[(profile,head)]={k:self.counters[k]-before[k] for k in before}
  self.reset(profile)
 def step(self,token,head=True,logits=False):
  assert self.pos<self.ctx;key=(self.profile,head);assert key in self.graphs,'Prepare profile before starting a request'
  g=self.g;g.sync();g.upload(np.array([token,self.pos],np.int32),'state_update',self.state);self.state_uploaded+=8
  g.check(g.rt.cudaGraphLaunch(self.graphs[key][1],g.stream),'graph launch');self.pos+=1
  for k,v in self.graph_counts[key].items():self.counters[k]+=v
  if not head:return None
  g.sync()
  return g.read(self.buf['logits'],(128256,)) if logits else int(g.read(self.next,(1,),np.int32)[0])
 def snapshot(self):
  r=super().snapshot();r['weight_upload_bytes_since_ready']-=self.state_uploaded;r['token_position_upload_bytes']=self.state_uploaded;r['cuda_graphs']=len(self.graphs);return r
 def close(self):
  self.g.sync()
  for graph,exe in self.graphs.values():self.g.rt.cudaGraphExecDestroy(exe);self.g.rt.cudaGraphDestroy(graph)
  super().close()
