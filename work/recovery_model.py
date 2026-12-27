"""Differentiable Llama reference with fixed mixed weights and small FFN LoRA.

Frozen linear GEMMs and their input gradients run through installed cuBLAS.
Attention, nonlinearities, adapters and optimizer use CPU PyTorch FP32.
The original mixed representation is unchanged; FP16 expansion is a training aid.
"""
import json,time,gc
import numpy as np,torch,gguf
import torch.nn.functional as F
from speculative_full_model import ROOT,OUT
from recovery_cuda import Engine,linear

class RecoveryModel(torch.nn.Module):
    def __init__(self,rank=8,cache_gib=9,model_path=None,base_profile='protected30'):
        super().__init__();self.rank=rank;self.engine=Engine(int(cache_gib*1024**3))
        self.base_profile=base_profile
        self.reader=gguf.GGUFReader(model_path or ROOT/'group_mixed_trial.gguf');self.tensors={t.name:t for t in self.reader.tensors}
        self.selected={r['name'] for r in json.loads((OUT/'group_mixed_plans.json').read_text())['layout']}
        self.weights={};self.norms={};self.adapters=torch.nn.ParameterDict();self.names={};start=time.perf_counter()
        def array(name,half=False):
            t=self.tensors[name]
            if t.tensor_type==gguf.GGMLQuantizationType.F16:return np.asarray(t.data)
            return gguf.quants.dequantize(t.data,t.tensor_type).astype(np.float16 if half else np.float32)
        # Cache output and attention first; then as much FFN as the fixed GPU budget allows.
        order=['output.weight']
        order += [f'blk.{l}.{s}.weight' for l in range(32) for s in ['attn_q','attn_k','attn_v','attn_output']]
        order += [f'blk.{l}.{s}.weight' for l in range(32) for s in ['ffn_gate','ffn_up','ffn_down']]
        for i,name in enumerate(order):
            self.weights[name]=self.engine.weight(array(name,True),name)
            if name in self.selected:
                n,k=self.weights[name].shape;key=name.replace('.','_');self.names[name]=key
                a=torch.empty(rank,k);torch.nn.init.kaiming_uniform_(a,a=5**.5)
                self.adapters[key+'_A']=torch.nn.Parameter(a)
                self.adapters[key+'_B']=torch.nn.Parameter(torch.zeros(n,rank))
            if i%32==0:print('RECOVERY_LOAD',i,len(order),round(time.perf_counter()-start,2),flush=True)
        for name in ['output_norm.weight']+[f'blk.{l}.{s}.weight' for l in range(32) for s in ['attn_norm','ffn_norm']]:
            self.norms[name]=torch.from_numpy(array(name).copy())
        self.inv=500000.**(-torch.arange(0,128,2,dtype=torch.float32)/128)/torch.from_numpy(array('rope_freqs.weight').reshape(-1).copy())
        gc.collect();print('RECOVERY_MODEL_READY',sum(p.numel() for p in self.parameters()),self.engine.cached,round(time.perf_counter()-start,2),flush=True)
    def lin(self,x,name):
        y=linear(x,self.weights[name])
        if name in self.names:
            key=self.names[name];y=y+F.linear(F.linear(x,self.adapters[key+'_A']),self.adapters[key+'_B'])
        return y
    def norm(self,x,name):return x*torch.rsqrt(torch.mean(x*x,dim=-1,keepdim=True)+1e-5)*self.norms[name]
    def hidden(self,ids,trace=False):
        B,L=ids.shape;emb=self.tensors['token_embd.weight']
        x=torch.from_numpy(gguf.quants.dequantize(emb.data[ids.numpy()],emb.tensor_type).copy())
        angle=torch.arange(L,dtype=torch.float32)[:,None]*self.inv[None,:]
        cosine=angle.cos()[None,:,None,:];sine=angle.sin()[None,:,None,:]
        def rope(y):
            z=y.reshape(B,L,-1,64,2);a=z[...,0];b=z[...,1]
            return torch.stack([a*cosine-b*sine,b*cosine+a*sine],dim=-1).reshape(B,L,-1,128)
        for layer in range(32):
            tag=f'blk.{layer}.';a=self.norm(x,tag+'attn_norm.weight')
            query=rope(self.lin(a,tag+'attn_q.weight'));key=rope(self.lin(a,tag+'attn_k.weight'))
            value=self.lin(a,tag+'attn_v.weight').reshape(B,L,8,128)
            attention=F.scaled_dot_product_attention(query.transpose(1,2),key.repeat_interleave(4,dim=2).transpose(1,2),value.repeat_interleave(4,dim=2).transpose(1,2),is_causal=True)
            x=x+self.lin(attention.transpose(1,2).reshape(B,L,4096),tag+'attn_output.weight')
            a=self.norm(x,tag+'ffn_norm.weight');gate=self.lin(a,tag+'ffn_gate.weight');up=self.lin(a,tag+'ffn_up.weight')
            x=x+self.lin(F.silu(gate)*up,tag+'ffn_down.weight')
            if trace and layer%8==0:print('RECOVERY_FORWARD_LAYER',layer,flush=True)
        return self.norm(x,'output_norm.weight')
    def batch(self,rows):
        lengths=[len(r['tokens'])-1 for r in rows];ids=torch.zeros(len(rows),max(lengths),dtype=torch.long)
        bi=[];ti=[];labels=[]
        for i,r in enumerate(rows):
            ids[i,:lengths[i]]=torch.tensor(r['tokens'][:-1])
            for j in range(r['prefix_length']-1,lengths[i]):bi.append(i);ti.append(j);labels.append(r['tokens'][j+1])
        return ids,torch.tensor(bi),torch.tensor(ti),torch.tensor(labels)
    def loss(self,rows,trace=False):
        ids,bi,ti,labels=self.batch(rows);h=self.hidden(ids,trace)
        logits=self.lin(h[bi,ti], 'output.weight')
        return F.cross_entropy(logits,labels),len(labels)
    def predict_first(self,rows):
        lengths=[len(r['tokens']) for r in rows];ids=torch.zeros(len(rows),max(lengths),dtype=torch.long)
        for i,r in enumerate(rows):ids[i,:lengths[i]]=torch.tensor(r['tokens'])
        with torch.no_grad():
            h=self.hidden(ids);logits=self.lin(h[torch.arange(len(rows)),torch.tensor(lengths)-1],'output.weight')
        return torch.topk(logits,5,dim=-1).indices.tolist()
    def save(self,path,step,loss):
        arrays={name:parameter.detach().numpy().astype('<f2') for name,parameter in self.adapters.items()}
        meta=dict(rank=self.rank,alpha=self.rank,scaling=1.,base=self.base_profile,step=step,validation_answer_nll=loss,names=self.names,
          dtype='float16',method='Supervised exact-answer cross entropy, frozen mixed weights, FFN low-rank adapters; CPU autograd with installed cuBLAS frozen-linears.')
        arrays['metadata_json']=np.frombuffer(json.dumps(meta,separators=(',',':')).encode(),np.uint8)
        np.savez(path,**arrays);return meta
    def close(self):self.engine.close()
