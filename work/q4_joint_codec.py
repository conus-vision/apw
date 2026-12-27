"""Exact five-axis Q4 transforms and causal inter-matrix entropy models."""
import struct,time
import numpy as np
from q4_combined_codec import logical_codes,pack_codes,context,expanded,shrink,compress,decompress
from q4_hierarchy_codecs import encode_symbols,decode_symbols
from q4_profile_groups import normalize
from q4_peeling_masks import packed4,unpacked4

LAYOUTS=[(0,1,2,3,4),(2,3,4,0,1),(1,2,3,4,0),(2,0,1,3,4),(0,2,3,4,1),(3,4,2,0,1)]
BACKENDS=['zstd15','brotli8']

def components(raw):
    l,k,n,_=raw.shape
    q=logical_codes(raw.reshape(-1,144)).reshape(l,k,n,8,32)
    base,center=context(raw.reshape(-1,144)[:,:16],'rans_zero_scale')
    return q,base.reshape(l,k,n,8),center.reshape(l,k,n,8)

def metadata(raw):return compress(expanded(raw.reshape(-1,144)[:,:16]).T.copy().tobytes(),'zstd15')
def decode_metadata(data,l,k,n):return shrink(np.frombuffer(decompress(data,'zstd15'),np.uint8).reshape(20,l*k*n).T.copy()).reshape(l,k,n,16)
def restore(q,meta):return np.concatenate([meta,pack_codes(q).reshape(*meta.shape[:3],128)],axis=-1)

def layout_decode(data):
    head=struct.unpack_from('<4sBBBBI5BII',data);magic,l,k,transform,backend,n=head[:6];axes=head[6:11];ms,bs=head[-2:];p=25
    assert magic==b'JLY1' and len(data)==p+ms+bs
    meta=decode_metadata(data[p:p+ms],l,k,n);p+=ms
    shape=(l,k,n,8,32);body=decompress(data[p:],'zstd15' if backend==0 else 'brotli8')
    q=unpacked4(body,l*k*n*256).reshape(tuple(shape[i] for i in axes)).transpose(np.argsort(axes)).copy()
    if transform==2:
        for i in range(1,l):q[i]=(q[i]+q[i-1])&15
    if transform:
        center=context(meta.reshape(-1,16),'rans_zero_scale')[1].reshape(l,k,n,8)
        q=(q+center[...,None])&15
    return restore(q,meta)

def layout_encode(raw,transform,axes,backend):
    l,k,n,_=raw.shape;q,base,center=components(raw)
    if transform:q=(q-center[...,None])&15
    if transform==2:
        # Reverse traversal keeps the predictor's original value intact.
        for i in range(l-1,0,-1):q[i]=(q[i]-q[i-1])&15
    body=compress(packed4(q.transpose(axes).ravel()),backend);md=metadata(raw)
    stream=struct.pack('<4sBBBBI5BII',b'JLY1',l,k,transform,BACKENDS.index(backend),n,*axes,len(md),len(body))+md+body
    start=time.perf_counter();got=layout_decode(stream);seconds=time.perf_counter()-start;assert np.array_equal(got,raw)
    return stream,{'bytes':len(stream),'source_bytes':raw.nbytes,'saving_pct':100*(1-len(stream)/raw.nbytes),'transform':transform,'axes':list(axes),'backend':backend,'metadata_bytes':len(md),'bit_exact':True,'decode_seconds_single':seconds}

def matrix_context(q,base,i,j,mode):
    b=np.repeat(base[i,j].ravel(),32).astype(np.uint16)
    if mode==0:return b
    prevkind=q[i,j-1].ravel() if j else np.full(b.size,8,np.uint8)
    prevlayer=q[i-1,j].ravel() if i else np.full(b.size,8,np.uint8)
    if mode==1:p=prevkind
    elif mode==2:p=prevlayer
    elif mode==3:p=(prevkind//4)*4+(prevlayer//4)
    else:raise ValueError(mode)
    return (b*16+p).astype(np.uint16)

def cross_decode(data):
    magic,l,k,n,mode,ms=struct.unpack_from('<4sBBIBI',data);assert magic==b'JCR1';p=15;nc=256 if mode==0 else 4096
    f=np.frombuffer(data,'<u2',nc*16,p).reshape(nc,16).copy();p+=f.nbytes
    meta=decode_metadata(data[p:p+ms],l,k,n);p+=ms
    base,center=context(meta.reshape(-1,16),'rans_zero_scale');base=base.reshape(l,k,n,8);center=center.reshape(l,k,n,8)
    q=np.zeros((l,k,n,8,32),np.uint8)
    for i in range(l):
        for j in range(k):
            size=struct.unpack_from('<I',data,p)[0];p+=4
            ctx=matrix_context(q,base,i,j,mode)
            q[i,j]=decode_symbols(data[p:p+size],ctx,f).reshape(n,8,32);p+=size
    assert p==len(data)
    return restore((q+center[...,None])&15,meta)

def cross_encode(raw,mode):
    l,k,n,_=raw.shape;q,base,center=components(raw);q=(q-center[...,None])&15
    nc=256 if mode==0 else 4096;counts=np.zeros((nc,16),np.uint64)
    for i in range(l):
        for j in range(k):
            ctx=matrix_context(q,base,i,j,mode)
            counts+=np.bincount(ctx.astype(np.int64)*16+q[i,j].ravel(),minlength=nc*16).reshape(nc,16).astype(np.uint64)
    f=normalize(counts.astype(np.float64));md=metadata(raw);parts=[]
    for i in range(l):
        for j in range(k):
            ctx=matrix_context(q,base,i,j,mode);body=encode_symbols(q[i,j].ravel(),ctx,f);parts.append(struct.pack('<I',len(body))+body)
    stream=struct.pack('<4sBBIBI',b'JCR1',l,k,n,mode,len(md))+f.tobytes()+md+b''.join(parts)
    start=time.perf_counter();got=cross_decode(stream);seconds=time.perf_counter()-start;assert np.array_equal(got,raw)
    return stream,{'bytes':len(stream),'source_bytes':raw.nbytes,'saving_pct':100*(1-len(stream)/raw.nbytes),'mode':mode,'table_bytes':f.nbytes,'metadata_bytes':len(md),'bit_exact':True,'decode_seconds_single':seconds,
      'dependencies':['no other matrix','previous matrix type','previous layer','previous layer and type'][mode]}
