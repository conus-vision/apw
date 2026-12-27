"""Compatible CPU decoders for unchanged MXC1 payloads. Same compressed lengths."""
import ctypes as ct,struct,zlib
from functools import lru_cache
import numpy as np,zstandard as zstd
from speculative_full_model import ROOT
from mixed_quant_codec import FRAME,decode_frame as old_decode,contexts
from q4_combined_codec import tables,context,dll

lib=ct.CDLL(str(ROOT/'mixed_decode_fast.dll'))
lib.decode_native.argtypes=[ct.c_void_p,ct.c_size_t,ct.c_void_p,ct.c_size_t,ct.c_int,ct.c_void_p,ct.c_void_p,ct.c_void_p,ct.c_void_p];lib.decode_native.restype=ct.c_size_t
lib.unplane.argtypes=[ct.c_void_p,ct.c_void_p,ct.c_size_t,ct.c_size_t]

@lru_cache(maxsize=12)
def cached_tables(data):
    freq=np.frombuffer(data,np.uint16).reshape(-1,16).copy();cdf,lut=tables(freq)
    return freq,cdf,lut

def group_context(meta,typ):
    if typ=='Q4_K':return np.ascontiguousarray(context(meta,'rans_zero_scale')[0].ravel(),np.uint16)
    if typ=='Q2_K':
        sc=meta[:,:16]&15;mi=meta[:,:16]>>4
        d=np.ascontiguousarray(meta[:,16:18]).view('<f2').astype(np.float64);dm=np.ascontiguousarray(meta[:,18:20]).view('<f2').astype(np.float64)
        denom=d*sc;zero=np.divide(dm*mi,denom,out=np.zeros_like(denom),where=denom!=0)
        zero=np.clip(np.nan_to_num(zero,nan=0,posinf=3.75,neginf=0),0,3.75)
        c=np.floor(zero*4).astype(np.uint16)*4+(sc>>2)
    else:
        n=len(meta);lo=(meta[:,:8].reshape(n,1,8)>>np.array([0,4],np.uint8).reshape(1,2,1)).reshape(n,16)&15
        hi=(meta[:,8:12].reshape(n,1,4)>>np.array([0,2,4,6],np.uint8).reshape(1,4,1)).reshape(n,16)&3;c=(lo|(hi<<4))>>2
    return np.ascontiguousarray(c.ravel(),np.uint16)

def unplane(data,n,s):
    a=np.frombuffer(data,np.uint8);out=np.empty((n,s),np.uint8)
    assert len(a)==n*s;lib.unplane(a.ctypes.data,out.ctypes.data,n,s);return out

def decode(frame,typ,s,models):
    tag,olen,clen,crc=FRAME.unpack_from(frame);assert clen==len(frame)-FRAME.size;n=olen//s;payload=frame[FRAME.size:]
    if tag==2:
        raw=unplane(zstd.ZstdDecompressor().decompress(payload),n,s)
    elif tag==6:
        mlen=struct.unpack_from('<I',payload)[0];ms={'Q4_K':16,'Q3_K':14,'Q2_K':20}[typ]
        meta=unplane(zstd.ZstdDecompressor().decompress(payload[4:4+mlen]),n,ms);base=group_context(meta,typ)
        freq,cdf,lut=cached_tables(models[typ].tobytes());raw=np.zeros((n,s),np.uint8)
        if typ=='Q4_K':raw[:,:16]=meta
        elif typ=='Q3_K':raw[:,96:]=meta
        else:raw[:,:16]=meta[:,:16];raw[:,80:]=meta[:,16:]
        code=np.frombuffer(payload[4+mlen:],np.uint8)
        used=lib.decode_native(code.ctypes.data,len(code),base.ctypes.data,n,int(typ[1]),freq.ctypes.data,cdf.ctypes.data,lut.ctypes.data,raw.ctypes.data)
        assert used==len(code)
    else:return old_decode(frame,typ,s,models)
    assert zlib.crc32(raw.tobytes())==crc
    return raw

def test():
    import gguf
    from speculative_full_model import MODEL,OUT
    from domain_compression_benchmark import array
    from mixed_quant_codec import encode_frame
    by={t.name:t for t in gguf.GGUFReader(MODEL).tensors}
    with np.load(OUT/'domain_compression_frequency_tables.npz') as f:models={k:f[k] for k in f.files}
    count=0
    for typ in ('Q2_K','Q3_K','Q4_K','Q6_K'):
        name='blk.15.ffn_down.weight' if typ!='Q6_K' else 'blk.16.ffn_down.weight'
        path=ROOT/'domain_quant_cache'/f'{name}_{typ}.bin' if typ in ('Q2_K','Q3_K') else None
        a=array((path,by[name]),typ)
        for n in (1,3,128,1025,16384):
            raw=np.ascontiguousarray(a[11:11+n])
            for method in ('planes_zstd9','context_rans'):
                frame=encode_frame(raw,typ,method,models);got=decode(frame,typ,raw.shape[1],models)
                assert np.array_equal(got,raw);count+=1
    print('FAST_NATIVE_DECODER_TESTS_PASS',count,flush=True)

if __name__=='__main__':test()
