"""Native Q4_K: reversible transforms, context rANS and adaptive chunk selection."""
from pathlib import Path
import ctypes as ct
import struct,zlib,lzma,bz2,time
import numpy as np
import zstandard as zstd
import brotli
import gguf

ROOT=Path(__file__).resolve().parent
CHUNK=4096
BACKENDS=['zstd3','zstd15','zlib9','lzma6','bz2','brotli8']
TRANSFORMS=['raw','byteplanes','field_planes','centered_gray','context_sorted']
RANS_MODES=['rans_uniform','rans_zero','rans_zero_scale','rans_zero_previous']
NAMES=[t+'+'+c for t in TRANSFORMS for c in BACKENDS]+RANS_MODES

def compress(data,name):
    if name.startswith('zstd'):return zstd.ZstdCompressor(level=int(name[4:])).compress(data)
    if name=='zlib9':return zlib.compress(data,9)
    if name=='lzma6':return lzma.compress(data,preset=6)
    if name=='bz2':return bz2.compress(data)
    if name=='brotli8':return brotli.compress(data,quality=8)
    raise ValueError(name)

def decompress(data,name):
    if name.startswith('zstd'):return zstd.ZstdDecompressor().decompress(data)
    if name=='zlib9':return zlib.decompress(data)
    if name=='lzma6':return lzma.decompress(data)
    if name=='bz2':return bz2.decompress(data)
    if name=='brotli8':return brotli.decompress(data)
    raise ValueError(name)

def logical_codes(raw):
    n=len(raw);return ((raw[:,16:].reshape(n,4,1,32)>>np.array([0,4],np.uint8).reshape(1,1,2,1))&15).reshape(n,8,32)
def pack_codes(q):
    q=np.asarray(q,np.uint8).reshape(-1,4,2,32);return (q[:,:,0]|(q[:,:,1]<<4)).reshape(-1,128)
def fields(meta):
    sc,m=gguf.quants.Q4_K.get_scale_min(np.ascontiguousarray(meta[:,4:16]));return sc,m
def expanded(meta):
    sc,m=fields(meta);return np.c_[meta[:,:4],sc,m]
def shrink(e):
    sc=e[:,4:12];m=e[:,12:20]
    return np.c_[e[:,:4],sc[:,:4]|((sc[:,4:]>>4)<<6),m[:,:4]|((m[:,4:]>>4)<<6),(sc[:,4:]&15)|((m[:,4:]&15)<<4)]
def context(meta,mode):
    sc,m=fields(meta)
    d=np.ascontiguousarray(meta[:,:2]).view('<f2').astype(np.float64)
    dm=np.ascontiguousarray(meta[:,2:4]).view('<f2').astype(np.float64)
    denom=d*sc;zero=np.divide(dm*m,denom,out=np.zeros_like(denom),where=denom!=0)
    zero=np.clip(np.nan_to_num(zero),0,15.5)
    center=np.floor(zero+.5).astype(np.uint8)&15
    base=np.floor(zero*2+.5).clip(0,31).astype(np.uint16)
    if mode=='rans_uniform':base=np.zeros_like(base)
    elif mode=='rans_zero_scale':base=base*8+(sc.astype(np.uint16)>>3)
    return base,center

def transform(raw,name):
    raw=np.ascontiguousarray(raw,np.uint8)
    if name=='raw':return raw.tobytes()
    if name=='byteplanes':return raw.T.copy().tobytes()
    meta=raw[:,:16];e=expanded(meta);q=logical_codes(raw)
    if name=='field_planes':return e.T.copy().tobytes()+q.reshape(-1,256).T.copy().tobytes()
    base,center=context(meta,'rans_zero')
    if name=='centered_gray':
        q=(q-center[:,:,None])&15;q=q^(q>>1)
        planes=((q.ravel()[None,:]>>np.arange(4,dtype=np.uint8)[:,None])&1).astype(np.uint8)
        body=np.packbits(planes.ravel(),bitorder='little').tobytes()
    elif name=='context_sorted':
        order=np.argsort(base.ravel(),kind='stable');body=q.reshape(-1,32)[order].tobytes()
    else:raise ValueError(name)
    return e.T.copy().tobytes()+body

def untransform(data,name,n):
    if name=='raw':return np.frombuffer(data,np.uint8).reshape(n,144)
    if name=='byteplanes':return np.frombuffer(data,np.uint8).reshape(144,n).T.copy()
    e=np.frombuffer(data,np.uint8,count=n*20).reshape(20,n).T.copy();meta=shrink(e);body=data[n*20:]
    if name=='field_planes':q=np.frombuffer(body,np.uint8).reshape(256,n).T.copy().reshape(n,8,32)
    else:
        base,center=context(meta,'rans_zero')
        if name=='centered_gray':
            planes=np.unpackbits(np.frombuffer(body,np.uint8),bitorder='little').reshape(4,n*256)
            q=np.sum(planes.astype(np.uint8)<<np.arange(4,dtype=np.uint8)[:,None],axis=0,dtype=np.uint8)
            q=q^(q>>1)^(q>>2)^(q>>3);q=((q.reshape(n,8,32)+center[:,:,None])&15)
        else:
            order=np.argsort(base.ravel(),kind='stable');q=np.empty((n*8,32),np.uint8)
            q[order]=np.frombuffer(body,np.uint8).reshape(-1,32);q=q.reshape(n,8,32)
    return np.c_[meta,pack_codes(q)]

_dll=None
def dll():
    global _dll
    if _dll is None:
        _dll=ct.CDLL(str(ROOT/'q4_rans.dll'))
        _dll.rans_encode.argtypes=[ct.c_void_p,ct.c_void_p,ct.c_size_t,ct.c_void_p,ct.c_void_p,ct.c_void_p,ct.c_size_t]
        _dll.rans_encode.restype=ct.c_size_t
        _dll.rans_decode.argtypes=[ct.c_void_p,ct.c_size_t,ct.c_void_p,ct.c_size_t,ct.c_void_p,ct.c_void_p,ct.c_void_p,ct.c_void_p,ct.c_int]
        _dll.rans_decode.restype=ct.c_size_t
    return _dll

def model(raw,name):
    q=logical_codes(raw).reshape(-1,32);base,_=context(raw[:,:16],name)
    ctx=np.repeat(base.ravel(),32).reshape(-1,32)
    if name.endswith('previous'):
        prev=np.c_[np.full(len(q),8,np.uint8),q[:,:-1]];ctx=ctx*16+prev
    nc={'rans_uniform':1,'rans_zero':32,'rans_zero_scale':256,'rans_zero_previous':512}[name]
    counts=np.bincount((ctx.astype(np.int64)*16+q).ravel(),minlength=nc*16).reshape(nc,16)
    prob=(counts+.5)/(counts.sum(axis=1,keepdims=True)+8)
    scaled=prob*(4096-16);freq=np.floor(scaled).astype(np.int32)+1
    for i in range(nc):
        order=np.argsort(-(scaled[i]-np.floor(scaled[i])),kind='stable');freq[i,order[:4096-int(freq[i].sum())]]+=1
    freq=freq.astype('<u2');assert np.all(freq.sum(axis=1)==4096)
    rate=float(np.sum(-counts*np.log2(freq.astype(np.float64)/4096))/max(1,counts.sum()))
    return freq,{'contexts':nc,'table_bytes':freq.nbytes,'empirical_cross_entropy_bpw':rate,
                 'note':'Model-family diagnostic, not a universal compression lower bound.'}

def tables(freq):
    cdf=np.c_[np.zeros(len(freq),np.uint32),np.cumsum(freq,axis=1)[:,:-1]].astype('<u2')
    lut=np.stack([np.repeat(np.arange(16,dtype=np.uint8),row.astype(int)) for row in freq])
    return np.ascontiguousarray(cdf),np.ascontiguousarray(lut)

def encode_rans(raw,name,freq):
    q=np.ascontiguousarray(logical_codes(raw).ravel());base,_=context(raw[:,:16],name)
    ctx=np.repeat(base.ravel(),32).astype(np.uint16)
    if name.endswith('previous'):
        prev=np.c_[np.full(q.size//32,8,np.uint8),q.reshape(-1,32)[:,:-1]].ravel();ctx=ctx*16+prev
    ctx=np.ascontiguousarray(ctx);cdf,_=tables(freq);buf=np.empty(q.size*2+64,np.uint8)
    length=dll().rans_encode(q.ctypes.data,ctx.ctypes.data,len(q),freq.ctypes.data,cdf.ctypes.data,buf.ctypes.data,len(buf));assert length>0
    meta=compress(expanded(raw[:,:16]).T.copy().tobytes(),'zstd15')
    return struct.pack('<I',len(meta))+meta+buf[:length].tobytes()

def decode_rans(data,name,freq,n):
    size=struct.unpack_from('<I',data)[0];meta=shrink(np.frombuffer(decompress(data[4:4+size],'zstd15'),np.uint8).reshape(20,n).T.copy())
    base,_=context(meta,name);base=np.ascontiguousarray(np.repeat(base.ravel(),32),np.uint16)
    encoded=np.frombuffer(data[4+size:],np.uint8);q=np.empty(n*256,np.uint8);cdf,lut=tables(freq)
    used=dll().rans_decode(encoded.ctypes.data,len(encoded),base.ctypes.data,len(q),freq.ctypes.data,cdf.ctypes.data,lut.ctypes.data,q.ctypes.data,int(name.endswith('previous')))
    assert used==len(encoded),(used,len(encoded))
    return np.c_[meta,pack_codes(q)]

def serialize(raw,modes,models,chunk=CHUNK):
    raw=np.ascontiguousarray(raw,np.uint8).reshape(-1,144);chunks=[];selected={};started=time.perf_counter()
    for i in range(0,len(raw),chunk):
        r=raw[i:i+chunk];options=[]
        for name in modes:
            if name in RANS_MODES:body=encode_rans(r,name,models[name])
            else:
                t,c=name.split('+');body=compress(transform(r,t),c)
            options.append((NAMES.index(name),body))
        # Raw fallback adds no decoder complexity and prevents expanded chunks.
        mid,body=min(options+[(255,r.tobytes())],key=lambda x:len(x[1]))
        chunks.append(bytes([mid])+body);label=NAMES[mid] if mid!=255 else 'raw_fallback';selected[label]=selected.get(label,0)+1
    # Tables are charged for all offered rANS candidates, including unused ones.
    active=[name for name in modes if name in RANS_MODES]
    head=struct.pack('<4sIII',b'QCB1',len(raw),chunk,len(active))
    for name in active:
        f=models[name];head+=struct.pack('<BI',NAMES.index(name),len(f))+f.tobytes()
    offsets=np.r_[0,np.cumsum([len(x) for x in chunks])].astype('<u8').tobytes()
    data=head+offsets+b''.join(chunks)
    encode_seconds=time.perf_counter()-started;start=time.perf_counter();restored=decode(data);elapsed=time.perf_counter()-start
    assert np.array_equal(restored,raw)
    return data,{'bytes':len(data),'source_bytes':raw.nbytes,'saving_pct':100*(1-len(data)/raw.nbytes),
      'offered_modes':modes,'chosen_chunks':selected,'header_tables_offsets_bytes':len(head)+len(offsets),
      'bit_exact':True,'encode_seconds':encode_seconds,'cpu_decode_seconds':elapsed,'chunk_blocks':chunk}

def decode(data):
    magic,n,chunk,nmodels=struct.unpack_from('<4sIII',data);assert magic==b'QCB1';p=16;models={}
    for _ in range(nmodels):
        mid,nc=struct.unpack_from('<BI',data,p);p+=5;models[mid]=np.frombuffer(data,'<u2',nc*16,p).reshape(nc,16).copy();p+=nc*32
    nt=(n+chunk-1)//chunk;off=np.frombuffer(data,'<u8',nt+1,p);p+=8*(nt+1);out=[]
    for i in range(nt):
        body=data[p+int(off[i]):p+int(off[i+1])];mid=body[0];body=body[1:];nn=min(chunk,n-i*chunk)
        if mid==255:r=np.frombuffer(body,np.uint8).reshape(nn,144)
        elif NAMES[mid] in RANS_MODES:r=decode_rans(body,NAMES[mid],models[mid],nn)
        else:
            t,c=NAMES[mid].split('+');r=untransform(decompress(body,c),t,nn)
        out.append(r)
    assert p+int(off[-1])==len(data);return np.concatenate(out)
