"""Lossless native Q2_K/Q3_K/Q4_K coding, reversible byte/bit planes and framed chunks."""
import struct, zlib, lzma, time
import numpy as np
import zstandard as zstd
import brotli
from q4_combined_codec import logical_codes, pack_codes, context
from q4_weight_tree import dyn_encode, dyn_decode, normalize

METHODS=['raw_zstd3','planes_zstd9','bits_zstd9','raw_zlib6','raw_brotli4','context_rans','hybrid']
SIZES={'Q2_K':84,'Q3_K':110,'Q4_K':144,'Q6_K':210,'F32':4}
FRAME=struct.Struct('<BIII')  # mode, native length, payload length, CRC32
INDEX_BYTES=16  # uint64 encoded offset + uint64 decoded offset

def plane(raw,kind,inverse=False):
    n,s=raw.shape
    if kind=='raw':return raw.copy()
    if not inverse:
        a=raw.T.copy()
        if kind=='planes':return a.reshape(n,s)
        b=np.unpackbits(a,axis=1,bitorder='little').reshape(s,n,8).transpose(0,2,1)
        return np.packbits(b.reshape(-1),bitorder='little').reshape(n,s)
    if kind=='planes':return raw.reshape(s,n).T.copy()
    b=np.unpackbits(raw.reshape(-1),bitorder='little').reshape(s,8,n).transpose(0,2,1)
    return np.packbits(b.reshape(s,n*8),axis=1,bitorder='little').T.copy()

def split(raw,typ):
    n=len(raw)
    if typ=='Q4_K':return raw[:,:16].copy(),logical_codes(raw).reshape(n,256)
    shifts=np.array([0,2,4,6],np.uint8).reshape(1,1,4,1)
    if typ=='Q2_K':
        q=((raw[:,16:80].reshape(n,2,1,32)>>shifts)&3).reshape(n,256)
        return np.c_[raw[:,:16],raw[:,80:]],q
    if typ=='Q3_K':
        q=((raw[:,32:96].reshape(n,2,1,32)>>shifts)&3).reshape(n,256)
        h=((raw[:,:32].reshape(n,1,32)>>np.arange(8,dtype=np.uint8).reshape(1,8,1))&1).reshape(n,256)
        return raw[:,96:].copy(),q|(h<<2)
    raise ValueError(typ)

def merge(meta,q,typ):
    n=len(meta);q=q.reshape(n,256)
    if typ=='Q4_K':return np.c_[meta,pack_codes(q)]
    low=q.reshape(n,2,4,32)&3
    packed=np.bitwise_or.reduce(low<<np.array([0,2,4,6],np.uint8).reshape(1,1,4,1),axis=2).reshape(n,64)
    if typ=='Q2_K':return np.c_[meta[:,:16],packed,meta[:,16:]]
    h=np.bitwise_or.reduce((q.reshape(n,8,32)>>2)<<np.arange(8,dtype=np.uint8).reshape(1,8,1),axis=1)
    return np.c_[h,packed,meta]

def contexts(meta,typ):
    if typ=='Q4_K':return np.repeat(context(meta,'rans_zero_scale')[0].ravel(),32).astype(np.uint32)
    if typ=='Q2_K':
        sc=meta[:,:16]&15;mi=meta[:,:16]>>4
        d=np.ascontiguousarray(meta[:,16:18]).view('<f2').astype(np.float64)
        dm=np.ascontiguousarray(meta[:,18:20]).view('<f2').astype(np.float64)
        denom=d*sc
        with np.errstate(invalid='ignore',divide='ignore',over='ignore'):
            zero=np.divide(dm*mi,denom,out=np.zeros_like(denom),where=denom!=0)
        zero=np.clip(np.nan_to_num(zero,nan=0,posinf=3.75,neginf=0),0,3.75)
        c=(np.floor(zero*4).astype(np.uint32)*4+(sc>>2))
    else:
        n=len(meta)
        lo=(meta[:,:8].reshape(n,1,8)>>np.array([0,4],np.uint8).reshape(1,2,1)).reshape(n,16)&15
        hi=(meta[:,8:12].reshape(n,1,4)>>np.array([0,2,4,6],np.uint8).reshape(1,4,1)).reshape(n,16)&3
        c=((lo|(hi<<4))>>2).astype(np.uint32)
    return np.repeat(c.ravel(),16).astype(np.uint32)

def train(raw,typ):
    meta,q=split(raw,typ);ctx=contexts(meta,typ)
    nc={'Q4_K':256,'Q2_K':64,'Q3_K':16}[typ];alphabet={'Q4_K':16,'Q2_K':4,'Q3_K':8}[typ]
    mass=np.bincount(ctx.astype(np.int64)*16+q.ravel(),minlength=nc*16).reshape(nc,16).astype(np.float64)
    mass[:,:alphabet]+=.5
    return normalize(mass)

def encode_payload(raw,typ,method,models):
    if method=='context_rans' and typ in models:
        meta,q=split(raw,typ);m=zstd.ZstdCompressor(level=9).compress(meta.T.copy().tobytes())
        code=dyn_encode(q.ravel(),contexts(meta,typ),models[typ])
        return 6,struct.pack('<I',len(m))+m+code
    if method=='context_rans':method='planes_zstd9'
    kind,codec=method.split('_');body=plane(raw,kind).tobytes()
    if codec=='zstd3':result=zstd.ZstdCompressor(level=3).compress(body)
    elif codec=='zstd9':result=zstd.ZstdCompressor(level=9).compress(body)
    elif codec=='zlib6':result=zlib.compress(body,6)
    elif codec=='brotli4':result=brotli.compress(body,quality=4)
    elif codec=='lzma6':result=lzma.compress(body,preset=6)
    else:raise ValueError(method)
    return METHODS.index(method)+1,result

def decode_payload(payload,tag,n,s,typ,models):
    if tag==0:return np.frombuffer(payload,np.uint8).reshape(n,s).copy()
    if tag==6:
        mlen=struct.unpack_from('<I',payload)[0];ms={'Q4_K':16,'Q3_K':14,'Q2_K':20}[typ]
        meta=np.frombuffer(zstd.ZstdDecompressor().decompress(payload[4:4+mlen]),np.uint8).reshape(ms,n).T.copy()
        q=dyn_decode(payload[4+mlen:],contexts(meta,typ),models[typ])
        return merge(meta,q,typ)
    method=METHODS[tag-1];kind,codec=method.split('_')
    if codec.startswith('zstd'):data=zstd.ZstdDecompressor().decompress(payload)
    elif codec=='zlib6':data=zlib.decompress(payload)
    else:data=brotli.decompress(payload)
    return plane(np.frombuffer(data,np.uint8).reshape(n,s),kind,True)

def encode_frame(raw,typ,method,models):
    tag,payload=encode_payload(raw,typ,method,models)
    original=raw.tobytes()
    if len(payload)>=len(original):tag,payload=0,original
    return FRAME.pack(tag,len(original),len(payload),zlib.crc32(original))+payload

def decode_frame(frame,typ,s,models):
    tag,olen,clen,crc=FRAME.unpack_from(frame);assert clen==len(frame)-FRAME.size and olen%s==0
    raw=decode_payload(frame[FRAME.size:],tag,olen//s,s,typ,models)
    assert raw.nbytes==olen and zlib.crc32(raw.tobytes())==crc
    return raw

def tests():
    rng=np.random.default_rng(992)
    for s in [1,4,84,110,144,210]:
        for n in [1,3,8,17,256]:
            a=rng.integers(0,256,(n,s),dtype=np.uint8)
            for kind in ('raw','planes','bits'):assert np.array_equal(a,plane(plane(a,kind),kind,True))
    for typ in ('Q2_K','Q3_K','Q4_K'):
        a=rng.integers(0,256,(100,SIZES[typ]),dtype=np.uint8)
        m,q=split(a,typ);assert np.array_equal(a,merge(m,q,typ))
    print('MIXED_CODEC_LAYOUT_TESTS_PASS',flush=True)

if __name__=='__main__':tests()
