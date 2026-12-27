"""Few-bit group membership selects a conditional distribution, exactly coded."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','4')
os.environ.setdefault('OMP_NUM_THREADS','4')
import struct,json,time
import numpy as np
from sklearn.cluster import MiniBatchKMeans
import gguf
from search_channel_groups import MODEL,OUT
from q4_combined_codec import context,expanded,shrink,compress,decompress
from q4_hierarchy_codecs import mapped,unmapped,encode_symbols,decode_symbols
from q4_repeat_inventory import pack_ids,unpack_ids

def inputs(raw,g):
    q=mapped(raw,1).reshape(-1,g)
    base,_=context(raw[:,:16],'rans_zero_scale')
    scales=np.repeat((base.ravel()&7),32).reshape(-1,g).astype(np.uint16)
    loc=np.arange(len(q),dtype=np.int64)[:,None]*128+scales.astype(np.int64)*16+q
    hist=np.bincount(loc.ravel(),minlength=len(q)*128).reshape(len(q),128).astype(np.float32)
    return q,scales,hist
def normalize(counts):
    prob=(counts+.25)/(counts.sum(axis=1,keepdims=True)+4)
    x=prob*4080;f=np.floor(x).astype(np.int32)+1
    for i in range(len(f)):
        order=np.argsort(-(x[i]-np.floor(x[i])),kind='stable');f[i,order[:4096-int(f[i].sum())]]+=1
    f=f.astype('<u2');assert np.all(f.sum(axis=1)==4096);return f
def classify(hist,f,k):
    logs=-np.log2(f.astype(np.float64)/4096).reshape(k,128)
    labels=np.empty(len(hist),np.uint16)
    for start in range(0,len(hist),8192):labels[start:start+8192]=(hist[start:start+8192]@logs.T).argmin(axis=1)
    return labels
def train(raw,g,k):
    _,_,hist=inputs(raw,g);collapsed=hist.reshape(-1,8,16).sum(axis=1)
    km=MiniBatchKMeans(n_clusters=k,batch_size=2048,n_init=1,max_iter=50,random_state=7781).fit(collapsed)
    labels=km.predict(collapsed);prior=hist.sum(axis=0).reshape(8,16)
    prior=(prior+.25)/(prior.sum(axis=1,keepdims=True)+4)
    for _ in range(6):
        counts=np.zeros((k,128),np.float64);np.add.at(counts,labels,hist)
        f=normalize(counts.reshape(k*8,16)+np.tile(prior,(k,1))*16)
        labels=classify(hist,f,k)
    return {'group':g,'profiles':k,'frequencies':f}
def encode(raw,m):
    g,k,f=m['group'],m['profiles'],m['frequencies'];q,scales,hist=inputs(raw,g);labels=classify(hist,f,k)
    ctx=(labels[:,None]*8+scales).astype(np.uint16)
    meta=compress(expanded(raw[:,:16]).T.copy().tobytes(),'zstd15');ids=pack_ids(labels,(k-1).bit_length())
    body=encode_symbols(q,ctx,f)
    stream=struct.pack('<4sIHHI',b'PGC1',len(raw),g,k,len(meta))+f.tobytes()+meta+ids+body
    assert np.array_equal(decode(stream),raw)
    return stream,{'bytes':len(stream),'source_bytes':raw.nbytes,'group':g,'profiles':k,
                  'id_bytes':len(ids),'probability_table_bytes':f.nbytes,'residual_code_bytes':len(body),
                  'fixed_bytes':16+f.nbytes,'bit_exact':True,
                  'used_profiles':len(np.unique(labels)),'saving_pct':100*(1-len(stream)/raw.nbytes)}
def decode(stream):
    magic,n,g,k,ms=struct.unpack_from('<4sIHHI',stream);assert magic==b'PGC1';p=16
    f=np.frombuffer(stream,'<u2',k*8*16,p).reshape(k*8,16).copy();p+=f.nbytes
    meta=shrink(np.frombuffer(decompress(stream[p:p+ms],'zstd15'),np.uint8).reshape(20,n).T.copy());p+=ms
    count=n*256//g;bits=(k-1).bit_length();size=(count*bits+7)//8;labels=unpack_ids(stream[p:p+size],count,bits);p+=size
    base,_=context(meta,'rans_zero_scale');scales=np.repeat(base.ravel()&7,32).reshape(-1,g)
    ctx=(labels[:,None]*8+scales).astype(np.uint16);q=decode_symbols(stream[p:],ctx,f)
    return unmapped(q,meta,1)

def run():
    reader=gguf.GGUFReader(MODEL);t=next(t for t in reader.tensors if t.name=='blk.15.ffn_down.weight');raw=t.data.reshape(-1,144)
    rng=np.random.default_rng(20261227);ix=rng.choice(len(raw),12288,replace=False)
    trainraw=raw[ix[:4096]].copy();test=raw[ix[4096:8192]].copy();holdout=raw[ix[8192:]].copy()
    result={'status':'running','source':t.name,'disjoint_training_test_holdout':True,'screening':[]};models={}
    path=OUT/'q4_profile_groups_results.json'
    def save():path.write_text(json.dumps(result,indent=2))
    for g in (16,32,64,128):
        for k in (8,32,64):
            m=train(trainraw,g,k);models[(g,k)]=m;_,r=encode(test,m)
            r['full_size_estimate']=(r['bytes']-r['fixed_bytes'])*len(raw)/len(test)+r['fixed_bytes']
            result['screening'].append(r);save();print('PROFILE',g,k,r['saving_pct'],r['full_size_estimate'],flush=True)
    best=min(result['screening'],key=lambda r:r['full_size_estimate']);m=models[(best['group'],best['profiles'])]
    _,result['holdout']=encode(holdout,m);save();print('PROFILE_FULL_START',best['group'],best['profiles'],flush=True)
    started=time.perf_counter();_,r=encode(raw,m);r['seconds']=time.perf_counter()-started
    result['full']=r;result['status']='completed';save();print('PROFILE_COMPLETE',r,flush=True)

if __name__=='__main__':run()
