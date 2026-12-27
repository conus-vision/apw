"""Small ternary+native-Q4 exception probe. Weight distortion only, no inference claims."""
import json,struct
import numpy as np,gguf,zstandard as zstd
from speculative_full_model import MODEL,ROOT,OUT
from q4_combined_codec import logical_codes,pack_codes

def z(a):return zstd.ZstdCompressor(level=9).compress(a)
def uz(a):return zstd.ZstdDecompressor().decompress(a)
def pack3(a):
    a=np.pad(a.ravel(),(0,(-a.size)%5),constant_values=1).reshape(-1,5)
    return np.sum(a.astype(np.uint16)*np.array([1,3,9,27,81],np.uint16),axis=1).astype(np.uint8).tobytes()
def unpack3(a,n):
    v=np.frombuffer(a,np.uint8).astype(np.uint16)
    return ((v[:,None]//np.array([1,3,9,27,81],np.uint16))%3).astype(np.uint8).ravel()[:n]

def fit(w):
    a=w.reshape(-1,128);s=np.mean(np.abs(a),axis=1)*1.4
    for _ in range(20):
        t=np.where(np.abs(a)>.5*s[:,None],np.sign(a),0)
        count=np.sum(t*t,axis=1);s=np.divide(np.sum(a*t,axis=1),count,out=np.zeros_like(s),where=count!=0)
    s=s.astype('<f2');t=np.where(np.abs(a)>.5*s.astype(np.float32)[:,None],np.sign(a),0).astype(np.int8)
    return s,(t+1).astype(np.uint8).ravel()

def trial(raw,fraction,s,tern):
    w=gguf.quants.dequantize(raw,gguf.GGMLQuantizationType.Q4_K).ravel()
    approx=(tern.astype(np.float32).reshape(-1,128)-1)*s.astype(np.float32)[:,None]
    error=(w-approx.ravel())**2;n=len(w);count=int(round(n*fraction));mask=np.zeros(n,bool)
    if count:mask[np.argpartition(error,-count)[-count:]]=True
    q=logical_codes(raw).ravel();exc=q[mask]
    excpack=np.pad(exc,(0,len(exc)%2));excpack=(excpack[::2]|(excpack[1::2]<<4)).tobytes()
    touched=mask.reshape(-1,256).any(axis=1)
    # Block positions follow from the mask; no uncounted coordinate table.
    metadata=raw[touched,:16].T.copy().tobytes()
    parts=[z(s.tobytes()),z(pack3(tern)),z(np.packbits(mask,bitorder='little').tobytes()),z(excpack),z(metadata)]
    frame=struct.pack('<4sII5I',b'TEX1',n,count,*map(len,parts))+b''.join(parts)
    magic,nn,cc,*sizes=struct.unpack_from('<4sII5I',frame);assert magic==b'TEX1' and nn==n and cc==count
    pos=32;back=[]
    for size in sizes:back.append(uz(frame[pos:pos+size]));pos+=size
    assert pos==len(frame)
    scales=np.frombuffer(back[0],'<f2').astype(np.float32);trits=unpack3(back[1],n)
    got=((trits.astype(np.float32).reshape(-1,128)-1)*scales[:,None]).ravel()
    bad=np.unpackbits(np.frombuffer(back[2],np.uint8),bitorder='little')[:n].astype(bool)
    eb=np.frombuffer(back[3],np.uint8);codes=np.stack([eb&15,eb>>4],axis=1).ravel()[:count]
    m=np.zeros((len(raw),16),np.uint8);touch=bad.reshape(-1,256).any(axis=1)
    m[touch]=np.frombuffer(back[4],np.uint8).reshape(16,int(touch.sum())).T
    qq=np.zeros(n,np.uint8);qq[bad]=codes
    original_exceptions=gguf.quants.dequantize(np.c_[m,pack_codes(qq)],gguf.GGMLQuantizationType.Q4_K).ravel()
    got[bad]=original_exceptions[bad]
    assert np.array_equal(got[bad],w[bad]) and np.array_equal(bad,mask)
    expected=approx.ravel().copy();expected[mask]=w[mask];assert np.array_equal(got,expected)
    return dict(exception_fraction=fraction,native_bytes=raw.nbytes,encoded_bytes=len(frame),saving_pct=100*(1-len(frame)/raw.nbytes),
                relative_weight_mse=float(np.mean((w-got)**2)/np.mean(w*w)),parts_bytes=dict(zip(['scales','ternary_codes','exception_mask','exception_codes','touched_Q4_metadata'],map(len,parts))),
                exception_values_exact=True,whole_weights_exact=bool(np.array_equal(got,w)))

def run():
    reader=gguf.GGUFReader(MODEL);by={t.name:t for t in reader.tensors};rows=[]
    for name in ('blk.0.ffn_gate.weight','blk.15.ffn_down.weight','blk.31.ffn_gate.weight'):
        a=np.asarray(by[name].data).reshape(-1,144);idx=np.linspace(0,len(a)-1,8192,dtype=np.int64);raw=a[idx].copy()
        w=gguf.quants.dequantize(raw,gguf.GGMLQuantizationType.Q4_K).ravel();s,t=fit(w)
        entry=dict(tensor=name,weights=len(w),source_bytes=raw.nbytes,variants=[trial(raw,f,s,t) for f in (0,.01,.05,.10,.20)])
        for typ,size in [('Q2_K',84),('Q3_K',110)]:
            cache=ROOT/'domain_quant_cache'/f'{name}_{typ}.bin';a=np.memmap(cache,np.uint8,'r').reshape(-1,size)[idx]
            other=gguf.quants.dequantize(a,getattr(gguf.GGMLQuantizationType,typ)).ravel()
            entry[typ]=dict(native_bytes=a.nbytes,relative_weight_mse=float(np.mean((other-w)**2)/np.mean(w*w)))
        rows.append(entry);print('TERNARY',name,[(v['exception_fraction'],round(v['saving_pct'],2),round(v['relative_weight_mse'],4)) for v in entry['variants']],flush=True)
    (OUT/'domain_ternary_probe_results.json').write_text(json.dumps(dict(rows=rows,scope='Three tensor samples, 6,291,456 source weights total. Simple MSE-fitted ternary groups, not Bonsai weights or its training recipe; no quality/inference test. Exception masks/codes/scales/native block metadata all counted; quality is weight error only.'),indent=2))

if __name__=='__main__':run()
