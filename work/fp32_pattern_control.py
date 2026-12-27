"""Exact compression of original FP32 checkpoint tensors, without conversion."""
from pathlib import Path
import struct,zlib,json,time
import numpy as np
import safetensors.numpy

ROOT=Path(__file__).resolve().parent

def encode_decode(w,mode,chunk=65536):
    raw=np.ascontiguousarray(w,dtype='<f4').view('<u4').ravel()
    modes=['raw_zlib','byte_shuffle_zlib','bitplane_zlib','exponent_zlib','fp16_prediction_exact_residual']
    pieces=[]
    for start in range(0,len(raw),chunk):
        r=raw[start:start+chunk];n=len(r)
        if mode=='raw_zlib':payload=zlib.compress(r.tobytes(),6)
        elif mode=='byte_shuffle_zlib':payload=zlib.compress(r.view(np.uint8).reshape(-1,4).T.copy().tobytes(),6)
        elif mode=='bitplane_zlib':
            bits=((r[None,:]>>np.arange(32,dtype=np.uint32)[:,None])&1).astype(np.uint8)
            payload=zlib.compress(np.packbits(bits.ravel(),bitorder='little').tobytes(),6)
        elif mode=='exponent_zlib':
            exponent=((r>>23)&255).astype(np.uint8)
            low=(r&0x7fffff)|((r>>31)<<23)
            lowbytes=low.view(np.uint8).reshape(-1,4)[:,:3].copy().tobytes()
            ec=zlib.compress(exponent.tobytes(),6)
            payload=struct.pack('<I',len(ec))+ec+lowbytes
        else:
            base=r.view('<f4').astype('<f2')
            pred=base.astype('<f4').view('<u4')
            residual=r^pred
            bc=zlib.compress(base.view(np.uint8).reshape(-1,2).T.copy().tobytes(),6)
            rc=zlib.compress(residual.view(np.uint8).reshape(-1,4).T.copy().tobytes(),6)
            payload=struct.pack('<I',len(bc))+bc+rc
        pieces.append(struct.pack('<I',len(payload))+payload)
    data=struct.pack('<4sQIII',b'F32C',len(raw),chunk,modes.index(mode),len(pieces))+b''.join(pieces)
    magic,count,block,which,nchunks=struct.unpack_from('<4sQIII',data)
    assert magic==b'F32C';pos=24;restored=[];t0=time.perf_counter()
    for i in range(nchunks):
        size=struct.unpack_from('<I',data,pos)[0];pos+=4;payload=data[pos:pos+size];pos+=size
        n=min(block,count-i*block)
        if which==0:r=np.frombuffer(zlib.decompress(payload),'<u4')
        elif which==1:r=np.frombuffer(zlib.decompress(payload),np.uint8).reshape(4,n).T.copy().view('<u4').ravel()
        elif which==2:
            bits=np.unpackbits(np.frombuffer(zlib.decompress(payload),np.uint8),bitorder='little')[:32*n].reshape(32,n)
            r=np.sum(bits.astype(np.uint32)<<np.arange(32,dtype=np.uint32)[:,None],axis=0,dtype=np.uint32)
        elif which==3:
            size=struct.unpack_from('<I',payload)[0]
            e=np.frombuffer(zlib.decompress(payload[4:4+size]),np.uint8).astype(np.uint32)
            low3=np.frombuffer(payload[4+size:],np.uint8).reshape(n,3)
            low=np.sum(low3.astype(np.uint32)<<np.array([0,8,16],np.uint32),axis=1,dtype=np.uint32)
            r=(e<<23)|(low&0x7fffff)|((low>>23)<<31)
        else:
            size=struct.unpack_from('<I',payload)[0]
            b=np.frombuffer(zlib.decompress(payload[4:4+size]),np.uint8).reshape(2,n).T.copy().view('<f2').ravel()
            res=np.frombuffer(zlib.decompress(payload[4+size:]),np.uint8).reshape(4,n).T.copy().view('<u4').ravel()
            r=b.astype('<f4').view('<u4')^res
        restored.append(r)
    restored=np.concatenate(restored)
    assert pos==len(data) and np.array_equal(restored,raw)
    return {'mode':mode,'bytes':len(data),'original_bytes':raw.nbytes,'ratio':raw.nbytes/len(data),
            'bit_exact':True,'cpu_decode_seconds_single_run':time.perf_counter()-t0,'chunk_values':chunk}

def run():
    path=Path.home()/'.cache/huggingface/hub/models--sentence-transformers--all-MiniLM-L6-v2/blobs/53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db'
    tensors=safetensors.numpy.load_file(str(path));entries=[]
    for kind in ('intermediate.dense.weight','output.dense.weight'):
        w=tensors['encoder.layer.0.'+kind]
        assert w.dtype==np.float32
        codecs=[encode_decode(w,m) for m in ['raw_zlib','byte_shuffle_zlib','bitplane_zlib','exponent_zlib','fp16_prediction_exact_residual']]
        entries.append({'tensor':kind,'shape':list(w.shape),'dtype':str(w.dtype),'codecs':codecs})
        print(kind,[(r['mode'],r['bytes']) for r in codecs],flush=True)
    result={'source':'Original MiniLM FP32 checkpoint; no prior FP16 rounding','tensors':entries}
    (ROOT.parent/'outputs'/'fp32_pattern_control_results.json').write_text(json.dumps(result,indent=2))

if __name__=='__main__':run()
