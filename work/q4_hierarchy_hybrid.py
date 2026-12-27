"""Shared-model hybrid and same-granularity controls, all bytes charged."""
import json,struct,time
import numpy as np
import gguf
from search_channel_groups import MODEL,OUT
import q4_combined_codec as old
import q4_hierarchy_codecs as hierarchy
import q4_profile_advanced as profiles

def decode(stream):
    magic,n,chunk,nmodels=struct.unpack_from('<4sIII',stream);assert magic==b'HYQ1';p=16;models={}
    for _ in range(nmodels):
        kind,size=struct.unpack_from('<BI',stream,p);p+=5;models[kind]=stream[p:p+size];p+=size
    nt=(n+chunk-1)//chunk;off=np.frombuffer(stream,'<u8',nt+1,p);p+=8*(nt+1);out=[]
    for i in range(nt):
        body=stream[p+int(off[i]):p+int(off[i+1])];kind=body[0];body=body[1:];nn=min(chunk,n-i*chunk)
        if kind==0:r=old.decode_rans(body,'rans_zero_scale',np.frombuffer(models[0],'<u2').reshape(256,16).copy(),nn)
        elif kind==1:r=hierarchy.grammar_decode(body[:22]+models[1]+body[22:])
        elif kind==2:r=hierarchy.vq_decode(body[:21]+models[2]+body[21:])
        elif kind==3:r=profiles.decode(body[:17]+models[3]+body[17:])
        elif kind==255:r=np.frombuffer(body,np.uint8).reshape(nn,144)
        else:raise ValueError(kind)
        out.append(r)
    assert p+int(off[-1])==len(stream);return np.concatenate(out)

def run():
    reader=gguf.GGUFReader(MODEL);t=next(t for t in reader.tensors if t.name=='blk.15.ffn_down.weight');raw=t.data.reshape(-1,144)
    rng=np.random.default_rng(20261227);ix=rng.choice(len(raw),12288,replace=False);train=raw[ix[:4096]].copy()
    f,_=old.model(raw,'rans_zero_scale')
    # Match the advanced one-stream methods' granularity with the old codec.
    _,control=old.serialize(raw,['rans_zero_scale'],{'rans_zero_scale':f},chunk=len(raw))
    print('MATCHED_GLOBAL_CONTROL',control['bytes'],control['saving_pct'],flush=True)
    rules=hierarchy.train_grammar(train,2)[:240].copy();vq=hierarchy.train_vq(train,32,16,1)
    profile=profiles.train(raw,1024,8,1)
    pieces=[];shared={0:f.tobytes()};chunk=4096;started=time.perf_counter()
    for i in range(0,len(raw),chunk):
        r=raw[i:i+chunk];candidates={0:old.encode_rans(r,'rans_zero_scale',f),255:r.tobytes()}
        data,m=hierarchy.grammar_encode(r,2,rules,'brotli8');shared[1]=data[22:m['fixed_bytes']];candidates[1]=data[:22]+data[m['fixed_bytes']:]
        data,m=hierarchy.vq_encode(r,vq);shared[2]=data[21:m['fixed_bytes']];candidates[2]=data[:21]+data[m['fixed_bytes']:]
        data,m=profiles.encode(r,profile);shared[3]=data[17:17+m['table_bytes']];candidates[3]=data[:17]+data[17+m['table_bytes']:]
        pieces.append(candidates)
        if len(pieces)%16==0:print('HYBRID_CHUNKS',len(pieces),flush=True)
    nt=len(pieces)
    def score(allowed):
        selected=[min(allowed,key=lambda k:len(c[k])) for c in pieces];used=set(selected)-{255}
        size=16+8*(nt+1)+sum(5+len(shared[k]) for k in used)+sum(1+len(c[k]) for c,k in zip(pieces,selected))
        return size,selected,used
    allowed=[0,1,2,3,255];before=score(allowed)[0]
    while True:
        best=score(allowed)[0];remove=None
        for key in allowed:
            if key==255:continue
            candidate=score([k for k in allowed if k!=key])[0]
            if candidate<best:best=candidate;remove=key
        if remove is None:break
        allowed.remove(remove)
    expected,selection,used=score(allowed)
    header=struct.pack('<4sIII',b'HYQ1',len(raw),chunk,len(used))
    for key in sorted(used):header+=struct.pack('<BI',key,len(shared[key]))+shared[key]
    chunks=[bytes([key])+c[key] for c,key in zip(pieces,selection)]
    offsets=np.r_[0,np.cumsum([len(c) for c in chunks])].astype('<u8').tobytes()
    stream=header+offsets+b''.join(chunks);assert len(stream)==expected
    assert np.array_equal(decode(stream),raw)
    result={'status':'completed','source':t.name,'source_bytes':raw.nbytes,'same_granularity_global_baseline':control,
      'hybrid':{'bytes':len(stream),'before_pruning_model_cost':before,'saving_pct':100*(1-len(stream)/raw.nbytes),
                'chosen_chunks':{str(k):selection.count(k) for k in sorted(set(selection))},
                'method_ids':{'0':'previous_rans_zero_scale','1':'recursive_grammar','2':'vector_template','3':'latent_profiles','255':'raw'},
                'shared_model_bytes':sum(len(shared[k]) for k in used),'bit_exact':True,'seconds':time.perf_counter()-started}}
    (OUT/'q4_hierarchy_hybrid_results.json').write_text(json.dumps(result,indent=2));print('HYBRID_DONE',result['hybrid'],flush=True)

if __name__=='__main__':run()
