"""Full-data conditional profile mixtures, with every trained table stored."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','4')
os.environ.setdefault('OMP_NUM_THREADS','4')
from pathlib import Path
import ctypes as ct
import struct,json,time
import numpy as np
import gguf
from sklearn.cluster import MiniBatchKMeans
from search_channel_groups import MODEL,OUT
from q4_combined_codec import context,expanded,shrink,compress,decompress
from q4_hierarchy_codecs import mapped,unmapped,encode_symbols,decode_symbols
from q4_repeat_inventory import pack_ids,unpack_ids
from q4_profile_groups import normalize
ROOT=Path(__file__).resolve().parent
_fit=ct.CDLL(str(ROOT/'q4_profile_fit.dll'))
_fit.profile_counts.argtypes=[ct.c_void_p,ct.c_void_p,ct.c_void_p,ct.c_size_t,ct.c_uint,ct.c_uint,ct.c_uint,ct.c_void_p]
# signature has three unsigned parameters: group size, profiles, metadata contexts
_fit.profile_assign.argtypes=[ct.c_void_p,ct.c_void_p,ct.c_size_t,ct.c_uint,ct.c_uint,ct.c_uint,ct.c_void_p,ct.c_void_p]

def base_context(meta,kind):
    base,center=context(meta,'rans_zero_scale')
    if kind==0:
        difference=(base//8-2*center.astype(np.uint16))&31
        frac=np.where(difference==31,2,difference).astype(np.uint16)
        assert np.all(frac<3)
        base=(base&7)*3+frac
    return np.ascontiguousarray(np.repeat(base.ravel(),32),np.uint16)

def assign(q,base,f,g,k,mc):
    logs=np.ascontiguousarray(-np.log2(f.astype(np.float64)/4096));labels=np.empty(len(q)//g,np.uint16)
    _fit.profile_assign(q.ctypes.data,base.ctypes.data,len(q),g,k,mc,logs.ctypes.data,labels.ctypes.data)
    return labels

def train(raw,g,k,kind):
    q=mapped(raw,1);base=base_context(raw[:,:16],kind);mc=24 if kind==0 else 256
    # Initial clusters summarize each group's centered symbol histogram.
    values=q.reshape(-1,g);loc=np.arange(len(values),dtype=np.int64)[:,None]*16+values
    hist=np.bincount(loc.ravel(),minlength=len(values)*16).reshape(-1,16).astype(np.float32);del loc
    km=MiniBatchKMeans(n_clusters=k,batch_size=4096,n_init=1,max_iter=40,random_state=8832).fit(hist)
    labels=np.ascontiguousarray(km.predict(hist),np.uint16);del hist,values
    counts=np.empty((k*mc,16),np.uint64);history=[]
    for iteration in range(6):
        _fit.profile_counts(q.ctypes.data,base.ctypes.data,labels.ctypes.data,len(q),g,k,mc,counts.ctypes.data)
        f=normalize(counts.astype(np.float64));labels=assign(q,base,f,g,k,mc)
        history.append({'iteration':iteration,'used_profiles':len(np.unique(labels))})
    return {'group':g,'profiles':k,'kind':kind,'frequencies':f,'history':history}

def encode(raw,m):
    g,k,kind,f=m['group'],m['profiles'],m['kind'],m['frequencies'];mc=24 if kind==0 else 256
    q=mapped(raw,1);base=base_context(raw[:,:16],kind);ids=assign(q,base,f,g,k,mc)
    ctx=(np.repeat(ids,g).astype(np.uint32)*mc+base).astype(np.uint16)
    meta=compress(expanded(raw[:,:16]).T.copy().tobytes(),'zstd15');packed=pack_ids(ids,(k-1).bit_length());body=encode_symbols(q,ctx,f)
    stream=struct.pack('<4sIHHBI',b'PGC2',len(raw),g,k,kind,len(meta))+f.tobytes()+meta+packed+body
    assert np.array_equal(decode(stream),raw)
    return stream,{'bytes':len(stream),'source_bytes':raw.nbytes,'group':g,'profiles':k,'kind':kind,
                  'table_bytes':f.nbytes,'index_bytes':len(packed),'code_bytes':len(body),
                  'metadata_bytes':len(meta),'saving_pct':100*(1-len(stream)/raw.nbytes),'bit_exact':True}

def decode(stream):
    magic,n,g,k,kind,ms=struct.unpack_from('<4sIHHBI',stream);assert magic==b'PGC2';p=17;mc=24 if kind==0 else 256
    f=np.frombuffer(stream,'<u2',k*mc*16,p).reshape(k*mc,16).copy();p+=f.nbytes
    meta=shrink(np.frombuffer(decompress(stream[p:p+ms],'zstd15'),np.uint8).reshape(20,n).T.copy());p+=ms
    count=n*256//g;b=(k-1).bit_length();size=(count*b+7)//8;ids=unpack_ids(stream[p:p+size],count,b);p+=size
    base=base_context(meta,kind);ctx=(np.repeat(ids,g)*mc+base).astype(np.uint16)
    q=decode_symbols(stream[p:],ctx,f);return unmapped(q,meta,1)

def run():
    reader=gguf.GGUFReader(MODEL);t=next(t for t in reader.tensors if t.name=='blk.15.ffn_down.weight');raw=t.data.reshape(-1,144)
    result={'status':'running','source':t.name,'full':[],
            'scope':'Probability profiles trained on full tensor, explicitly stored and charged to the file.'}
    path=OUT/'q4_profile_advanced_results.json'
    for g,k,kind in [(128,8,0),(512,8,0),(512,8,1),(1024,8,1)]:
        print('ADVANCED_START',g,k,kind,flush=True);start=time.perf_counter()
        m=train(raw,g,k,kind);_,r=encode(raw,m);r['seconds']=time.perf_counter()-start;r['training']=m['history']
        result['full'].append(r);path.write_text(json.dumps(result,indent=2));print('ADVANCED_DONE',r['bytes'],r['saving_pct'],flush=True)
    result['status']='completed';path.write_text(json.dumps(result,indent=2));print('ADVANCED_COMPLETE',flush=True)

if __name__=='__main__':run()
