"""Exact recursive pair grammars and residual vector codebooks for Q4_K."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','4')
os.environ.setdefault('OMP_NUM_THREADS','4')
from pathlib import Path
import ctypes as ct
import struct,time
import numpy as np
from scipy.spatial.distance import cdist
from sklearn.cluster import MiniBatchKMeans
from q4_combined_codec import logical_codes,pack_codes,expanded,shrink,context,compress,decompress,dll,tables
from q4_repeat_inventory import pack_ids,unpack_ids

ROOT=Path(__file__).resolve().parent
def fourpack(a):
    a=np.asarray(a,np.uint8).ravel();assert len(a)%2==0
    return (a[::2]|(a[1::2]<<4)).tobytes()
def fourunpack(data):
    a=np.frombuffer(data,np.uint8);out=np.empty(len(a)*2,np.uint8);out[::2]=a&15;out[1::2]=a>>4;return out

def mapped(raw,kind):
    q=logical_codes(raw).copy();base,center=context(raw[:,:16],'rans_zero_scale')
    if kind:q=(q-center[:,:,None])&15
    if kind==2:q=q.reshape(-1,32)[np.argsort(base.ravel(),kind='stable')]
    return np.ascontiguousarray(q.ravel())
def unmapped(q,meta,kind):
    base,center=context(meta,'rans_zero_scale')
    if kind==2:
        order=np.argsort(base.ravel(),kind='stable');restored=np.empty((len(order),32),np.uint8);restored[order]=q.reshape(-1,32);q=restored
    q=q.reshape(len(meta),8,32)
    if kind:q=(q+center[:,:,None])&15
    return np.c_[meta,pack_codes(q)]

_grammar=None
def grammar_dll():
    global _grammar
    if _grammar is None:
        _grammar=ct.CDLL(str(ROOT/'q4_grammar.dll'))
        _grammar.grammar_train.argtypes=[ct.c_void_p,ct.c_size_t,ct.c_uint,ct.c_void_p];_grammar.grammar_train.restype=ct.c_uint
        _grammar.grammar_encode.argtypes=[ct.c_void_p,ct.c_size_t,ct.c_void_p,ct.c_uint,ct.c_void_p];_grammar.grammar_encode.restype=ct.c_size_t
        _grammar.grammar_decode.argtypes=[ct.c_void_p,ct.c_size_t,ct.c_void_p,ct.c_uint,ct.c_void_p,ct.c_size_t];_grammar.grammar_decode.restype=ct.c_size_t
    return _grammar
def train_grammar(raw,kind):
    data=mapped(raw,kind);rules=np.empty((240,2),np.uint8)
    n=grammar_dll().grammar_train(data.ctypes.data,len(data),240,rules.ctypes.data)
    assert n>0;return rules[:n].copy()

def grammar_encode(raw,kind,rules,backend='zstd15'):
    q=mapped(raw,kind);tokens=np.empty(len(q),np.uint8)
    n=grammar_dll().grammar_encode(q.ctypes.data,len(q),rules.ctypes.data,len(rules),tokens.ctypes.data);assert n>0
    metadata=compress(expanded(raw[:,:16]).T.copy().tobytes(),'zstd15')
    body=compress(tokens[:n].tobytes(),backend);backend_id=0 if backend=='zstd15' else 1
    stream=struct.pack('<4sIBBIII',b'GRM1',len(raw),kind,backend_id,len(rules),len(metadata),n)+rules.tobytes()+metadata+body
    got=grammar_decode(stream);assert np.array_equal(got,raw)
    return stream,{'bytes':len(stream),'source_bytes':raw.nbytes,'tokens':n,'rules':len(rules),
      'rule_bytes':rules.nbytes,'kind':kind,'backend':backend,'bit_exact':True,'fixed_bytes':22+rules.nbytes}
def grammar_decode(stream):
    magic,n,kind,backend,nr,ms,nt=struct.unpack_from('<4sIBBIII',stream);assert magic==b'GRM1';p=22
    rules=np.frombuffer(stream,np.uint8,nr*2,p).reshape(nr,2).copy();p+=nr*2
    meta=shrink(np.frombuffer(decompress(stream[p:p+ms],'zstd15'),np.uint8).reshape(20,n).T.copy());p+=ms
    tok=np.frombuffer(decompress(stream[p:],'zstd15' if backend==0 else 'brotli8'),np.uint8);assert len(tok)==nt
    q=np.empty(n*256,np.uint8);used=grammar_dll().grammar_decode(tok.ctypes.data,len(tok),rules.ctypes.data,nr,q.ctypes.data,len(q));assert used==len(q)
    return unmapped(q,meta,kind)

def frequencies(q,ctx,nc):
    counts=np.bincount((ctx.astype(np.int64)*16+q).ravel(),minlength=nc*16).reshape(nc,16)
    probability=(counts+.5)/(counts.sum(axis=1,keepdims=True)+8)
    a=probability*4080;f=np.floor(a).astype(np.int32)+1
    for i in range(nc):
        order=np.argsort(-(a[i]-np.floor(a[i])),kind='stable');f[i,order[:4096-int(f[i].sum())]]+=1
    f=f.astype('<u2');assert np.all(f.sum(axis=1)==4096);return f
def encode_symbols(q,ctx,f):
    q=np.ascontiguousarray(q,np.uint8).ravel();ctx=np.ascontiguousarray(ctx,np.uint16).ravel();cdf,_=tables(f)
    buf=np.empty(q.size*2+64,np.uint8);n=dll().rans_encode(q.ctypes.data,ctx.ctypes.data,len(q),f.ctypes.data,cdf.ctypes.data,buf.ctypes.data,len(buf));assert n>0
    return buf[:n].tobytes()
def decode_symbols(data,ctx,f):
    a=np.frombuffer(data,np.uint8);ctx=np.ascontiguousarray(ctx,np.uint16).ravel();out=np.empty(len(ctx),np.uint8);cdf,lut=tables(f)
    used=dll().rans_decode(a.ctypes.data,len(a),ctx.ctypes.data,len(out),f.ctypes.data,cdf.ctypes.data,lut.ctypes.data,out.ctypes.data,0)
    assert used==len(a);return out

def signed(q):return ((q.astype(np.int16)+8)%16-8).astype(np.int8)
def assign(v,prototypes):
    ids=np.empty(len(v),np.uint16)
    for start in range(0,len(v),8192):ids[start:start+8192]=cdist(v[start:start+8192].astype(np.float32),prototypes.astype(np.float32),'sqeuclidean').argmin(axis=1)
    return ids
def residual_ids(v,codebooks):
    residual=v.copy();ids=[]
    for c in codebooks:
        ind=assign(residual,c);ids.append(ind);residual=signed(residual.astype(np.int16)-c[ind])
    return residual,ids
def id_context(ids,k,g):
    joint=ids[0].astype(np.uint32)
    for ind in ids[1:]:joint=joint*k+ind
    return (joint[:,None]*g+np.arange(g,dtype=np.uint32)[None,:]).astype(np.uint16)

def train_vq(raw,g,k,stages):
    v=signed(mapped(raw,1)).reshape(-1,g);rng=np.random.default_rng(20261227)
    indices=rng.choice(len(v),min(32768,len(v)),replace=False);sample=v[indices];books=[];working=sample.copy()
    for stage in range(stages):
        km=MiniBatchKMeans(n_clusters=k,n_init=1,max_iter=60,batch_size=2048,random_state=20261227+stage).fit(working.astype(np.float32))
        c=np.rint(km.cluster_centers_).clip(-8,7).astype(np.int8);books.append(c)
        working=signed(working.astype(np.int16)-c[assign(working,c)])
    books=np.stack(books);res,ids=residual_ids(v,books);ctx=id_context(ids,k,g)
    f=frequencies(res.astype(np.uint8)&15,ctx,k**stages*g)
    return {'g':g,'k':k,'stages':stages,'books':books,'frequencies':f}

def vq_encode(raw,model):
    g,k,s=model['g'],model['k'],model['stages'];books=model['books'];f=model['frequencies']
    v=signed(mapped(raw,1)).reshape(-1,g);res,ids=residual_ids(v,books);ctx=id_context(ids,k,g)
    metadata=compress(expanded(raw[:,:16]).T.copy().tobytes(),'zstd15');b=(k-1).bit_length()
    codes=b''.join(pack_ids(ix,b) for ix in ids);body=encode_symbols(res.astype(np.uint8)&15,ctx,f)
    bookbytes=fourpack(books.astype(np.uint8)&15)
    stream=struct.pack('<4sIHHBII',b'VQC1',len(raw),g,k,s,len(metadata),len(f))+bookbytes+f.tobytes()+metadata+codes+body
    got=vq_decode(stream);assert np.array_equal(got,raw)
    return stream,{'bytes':len(stream),'source_bytes':raw.nbytes,'group':g,'codebook_size':k,'stages':s,
      'book_bytes':len(bookbytes),'probability_table_bytes':f.nbytes,'index_bytes':len(codes),
      'residual_bytes':len(body),'metadata_bytes':len(metadata),'bit_exact':True,
      'fixed_bytes':21+len(bookbytes)+f.nbytes}

def vq_decode(stream):
    magic,n,g,k,s,ms,nc=struct.unpack_from('<4sIHHBII',stream);assert magic==b'VQC1';p=21
    nb=s*k*g//2;books=signed(fourunpack(stream[p:p+nb])).reshape(s,k,g);p+=nb
    f=np.frombuffer(stream,'<u2',nc*16,p).reshape(nc,16).copy();p+=nc*32
    meta=shrink(np.frombuffer(decompress(stream[p:p+ms],'zstd15'),np.uint8).reshape(20,n).T.copy());p+=ms
    count=n*256//g;b=(k-1).bit_length();isize=(count*b+7)//8;ids=[]
    for stage in range(s):ids.append(unpack_ids(stream[p:p+isize],count,b));p+=isize
    ctx=id_context(ids,k,g);res=decode_symbols(stream[p:],ctx,f).reshape(count,g).astype(np.int16)
    for stage in range(s):res+=books[stage,ids[stage]].astype(np.int16)
    q=(res&15).astype(np.uint8).ravel();return unmapped(q,meta,1)

