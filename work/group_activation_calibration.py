"""CPU reference Llama forward, task activation moments and local FFN sensitivity.

Uses existing local GGUF and tokenizer from an owned llama.cpp server. No downloads.
GGUF Llama q/k weights use adjacent-pair RoPE; the model stores per-frequency factors.
"""
import json,time,gc
import numpy as np,torch,gguf
import torch.nn.functional as F
from speculative_full_model import MODEL,ROOT,OUT,request
from domain_quantization_pilot import Server,questions
from domain_prompt_check import prompt

DOMAINS=['programming','arithmetic','general_knowledge']

def prepare_tokens():
    path=OUT/'group_calibration_tokens.json'
    if path.exists():return json.loads(path.read_text())
    data=[q for q in questions() if q['split']=='calibration']
    rows=[]
    with Server(MODEL,'group_tokenizer') as server:
        for q in data:
            text=prompt(q)
            tokens=request(server.port,'/tokenize',{'content':text,'add_special':False,'parse_special':True})['tokens']
            # Tokenizer output is checked against the native server's next-token distribution.
            pred=request(server.port,'/completion',{'prompt':tokens,'n_predict':1,'temperature':0,'cache_prompt':False,'n_probs':20,'post_sampling_probs':False})
            row=dict(id=q['id'],domain=q['domain'],tokens=tokens,native_prediction=pred['content'],native_top=pred['completion_probabilities'][0]['top_logprobs'])
            rows.append(row)
    path.write_text(json.dumps(rows,indent=2))
    return rows

def run():
    torch.set_num_threads(16);torch.set_num_interop_threads(1)
    rows=prepare_tokens();reader=gguf.GGUFReader(MODEL);by={t.name:t for t in reader.tensors}
    def weight(name):
        t=by[name]
        return torch.from_numpy(np.array(gguf.quants.dequantize(t.data,t.tensor_type),dtype=np.float32,copy=True))
    lens=np.array([len(r['tokens']) for r in rows]);B=len(rows);L=int(max(lens));ids=np.zeros((B,L),np.int64)
    for i,r in enumerate(rows):ids[i,:len(r['tokens'])]=r['tokens']
    emb=by['token_embd.weight'];x=torch.from_numpy(gguf.quants.dequantize(emb.data[ids],emb.tensor_type).copy())
    domains=torch.tensor([DOMAINS.index(r['domain']) for r in rows]);mask=torch.arange(L)[None,:]<torch.tensor(lens)[:,None]
    masks=[mask&(domains[:,None]==i) for i in range(3)]
    factors=weight('rope_freqs.weight').reshape(-1)
    inv=500000.0**(-torch.arange(0,128,2,dtype=torch.float32)/128)/factors
    angle=torch.arange(L,dtype=torch.float32)[:,None]*inv[None,:]
    cosine=angle.cos()[None,:,None,:];sine=angle.sin()[None,:,None,:]
    def rope(y):
        z=y.reshape(B,L,-1,64,2);a=z[...,0];b=z[...,1]
        return torch.stack([a*cosine-b*sine,b*cosine+a*sine],dim=-1).reshape(B,L,-1,128)
    def norm(y,w):return y*torch.rsqrt(torch.mean(y*y,dim=-1,keepdim=True)+1e-5)*w
    def moments(v):return torch.stack([(v[m].double()**2).mean(dim=0).float() for m in masks]).numpy()
    saved={};start=time.perf_counter()
    with torch.inference_mode():
        for layer in range(32):
            tag=f'blk.{layer}.';t0=time.perf_counter()
            a=norm(x,weight(tag+'attn_norm.weight'))
            query=rope(F.linear(a,weight(tag+'attn_q.weight')))
            key=rope(F.linear(a,weight(tag+'attn_k.weight')))
            value=F.linear(a,weight(tag+'attn_v.weight')).reshape(B,L,8,128)
            attention=F.scaled_dot_product_attention(query.transpose(1,2),key.repeat_interleave(4,dim=2).transpose(1,2),value.repeat_interleave(4,dim=2).transpose(1,2),is_causal=True)
            x=x+F.linear(attention.transpose(1,2).reshape(B,L,4096),weight(tag+'attn_output.weight'))
            a=norm(x,weight(tag+'ffn_norm.weight'));gate=F.linear(a,weight(tag+'ffn_gate.weight'));up=F.linear(a,weight(tag+'ffn_up.weight'))
            middle=F.silu(gate)*up;down=weight(tag+'ffn_down.weight');y=F.linear(middle,down)
            output_energy=np.array([float((y[m].double()**2).sum(dim=-1).mean()) for m in masks],np.float32)
            colnorm=(down.double()**2).sum(dim=0).float().numpy();sig=gate.sigmoid();derivative=sig*(1+gate*(1-sig))
            inp=moments(a);mid=moments(middle)
            gate_factor=moments(up*derivative)*colnorm[None,:]
            up_factor=moments(F.silu(gate))*colnorm[None,:]
            for suffix,factor,input_moment in [('ffn_gate.weight',gate_factor,inp),('ffn_up.weight',up_factor,inp),('ffn_down.weight',np.ones((3,4096),np.float32),mid)]:
                name=tag+suffix
                if by[name].tensor_type.name=='Q4_K':
                    saved[name+'|input']=input_moment;saved[name+'|row_factor']=factor;saved[name+'|output_energy']=output_energy
            x=x+y
            del a,gate,up,middle,down,y,query,key,value,attention,sig,derivative
            gc.collect();print('ACTIVATIONS',layer,round(time.perf_counter()-t0,2),flush=True)
        last=x[torch.arange(B),torch.tensor(lens-1)]
        last=norm(last,weight('output_norm.weight'));outweight=weight('output.weight');logits=F.linear(last,outweight)
        top=torch.topk(logits,20,dim=-1);logp=torch.log_softmax(logits,dim=-1)
        validation=[]
        # Decode native IDs through the existing GGUF token vocabulary.
        vocab=reader.fields['tokenizer.ggml.tokens'].contents()
        for i,r in enumerate(rows):
            native_ids=[p['id'] for p in r['native_top'] if 'id' in p]
            ours=top.indices[i].tolist();native_first=r['native_top'][0]
            validation.append(dict(id=r['id'],native_top=native_first,reference_top_ids=ours[:5],reference_top_token=vocab[ours[0]],reference_top_logprob=float(logp[i,ours[0]]),same_top_id=(ours[0]==native_ids[0]) if native_ids else None))
    np.savez_compressed(OUT/'group_activation_moments.npz',**saved)
    result=dict(status='completed',questions=len(rows),tokens=int(lens.sum()),padded_tokens=B*L,elapsed_s=time.perf_counter()-start,validation=validation,
      method='Per-domain input second moments and factorized local FFN output-error proxy. Gate/up row sensitivities include SwiGLU derivative and down-projection column norms; normalized by original FFN output energy. This is an approximation, not a full loss gradient or certified causal attribution.')
    (OUT/'group_activation_calibration.json').write_text(json.dumps(result,indent=2))
    print('ACTIVATIONS_COMPLETE',result['elapsed_s'],flush=True)

if __name__=='__main__':run()
