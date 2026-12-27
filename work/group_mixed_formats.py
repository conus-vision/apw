"""256-weight group alternatives: ternary (two FP16 scales), Q2_K, Q3_K, Q4_K."""
import struct
import numpy as np,gguf,zstandard as zstd
from domain_ternary_probe import pack3,unpack3
from mixed_quant_codec import encode_frame
from mixed_decode_fast import decode as decode_frame

NAMES=['T128','Q2_K','Q3_K','Q4_K'];SIZES=[56,84,110,144]

def ternary(raw):
    w=gguf.quants.dequantize(raw,gguf.GGMLQuantizationType.Q4_K).reshape(-1,128)
    s=np.mean(np.abs(w),axis=1)*1.4
    for _ in range(12):
        t=np.where(np.abs(w)>.5*s[:,None],np.sign(w),0)
        count=np.sum(t*t,axis=1);s=np.divide(np.sum(w*t,axis=1),count,out=np.zeros_like(s),where=count!=0)
    s=s.astype('<f2');t=(np.where(np.abs(w)>.5*s.astype(np.float32)[:,None],np.sign(w),0)+1).astype(np.uint8).reshape(-1,256)
    padded=np.pad(t,((0,0),(0,4)),constant_values=1).reshape(-1,52,5)
    codes=np.sum(padded.astype(np.uint16)*np.array([1,3,9,27,81],np.uint16),axis=2).astype(np.uint8)
    return np.c_[s.reshape(-1,2).view(np.uint8),codes]

def values(raw,kind):
    if kind:
        return gguf.quants.dequantize(raw,getattr(gguf.GGMLQuantizationType,NAMES[kind])).astype('<f2').reshape(-1,256)
    n=len(raw);s=np.ascontiguousarray(raw[:,:4]).view('<f2').astype(np.float32).reshape(n,2)
    code=raw[:,4:].astype(np.uint16)
    digits=((code[:,:,None]//np.array([1,3,9,27,81],np.uint16))%3).astype(np.float32).reshape(n,260)[:,:256]-1
    return (digits.reshape(n,2,128)*s[:,:,None]).reshape(n,256).astype('<f2')

def pack_map(ids):
    ids=np.pad(np.asarray(ids,np.uint8),(0,(-len(ids))%4)).reshape(-1,4)
    return np.bitwise_or.reduce(ids<<np.array([0,2,4,6],np.uint8),axis=1).tobytes()

def unpack_map(data,n):
    a=np.frombuffer(data,np.uint8)
    return ((a[:,None]>>np.array([0,2,4,6],np.uint8))&3).ravel()[:n]

def encode_chunk(variants,ids,method,models):
    packed=zstd.ZstdCompressor(level=3).compress(pack_map(ids));parts=[]
    for kind in range(4):
        a=np.ascontiguousarray(variants[kind][ids==kind]);n=len(a)
        if not n:parts.append(b'');continue
        if kind==0:
            body=zstd.ZstdCompressor(level=9).compress(a.T.copy().tobytes())
            parts.append(struct.pack('<I',n)+body)
        else:parts.append(encode_frame(a,NAMES[kind],method,models))
    return struct.pack('<4sI5I',b'GMC1',len(ids),len(packed),*map(len,parts))+packed+b''.join(parts)

def decode_chunk_native(data,models):
    magic,n,mlen,*sizes=struct.unpack_from('<4sI5I',data);assert magic==b'GMC1'
    pos=28;ids=unpack_map(zstd.ZstdDecompressor().decompress(data[pos:pos+mlen]),n);pos+=mlen
    parts=[]
    for kind,size in enumerate(sizes):
        body=data[pos:pos+size];pos+=size;count=int(np.count_nonzero(ids==kind))
        if not count:
            assert size==0;parts.append(np.empty((0,SIZES[kind]),np.uint8));continue
        if kind==0:
            assert struct.unpack_from('<I',body)[0]==count
            a=np.frombuffer(zstd.ZstdDecompressor().decompress(body[4:]),np.uint8).reshape(56,count).T.copy()
        else:a=decode_frame(body,NAMES[kind],SIZES[kind],models)
        parts.append(a)
    assert pos==len(data)
    return parts,ids

def decode_chunk(data,models):
    parts,ids=decode_chunk_native(data,models);output=np.empty((len(ids),256),'<f2')
    for kind,a in enumerate(parts):
        if len(a):output[ids==kind]=values(a,kind)
    return output,ids
