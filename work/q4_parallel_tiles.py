"""Shared entropy tables and independently decodable tiles; threaded CPU benchmark."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','4')
os.environ.setdefault('OMP_NUM_THREADS','4')
import struct,json,time,gc
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import gguf
from search_channel_groups import MODEL,OUT
from q4_combined_codec import encode_rans,tables,dll,shrink,decompress,context,pack_codes

def encode(raw,f,chunk):
    parts=[encode_rans(raw[i:i+chunk],'rans_zero_scale',f) for i in range(0,len(raw),chunk)]
    offsets=np.r_[0,np.cumsum([len(x) for x in parts])].astype('<u8')
    return struct.pack('<4sII',b'QPT1',len(raw),chunk)+f.astype('<u2').tobytes()+offsets.tobytes()+b''.join(parts)

def decode(data,workers=1):
    magic,n,chunk=struct.unpack_from('<4sII',data);assert magic==b'QPT1';p=12
    f=np.frombuffer(data,'<u2',4096,p).reshape(256,16).copy();p+=8192
    nt=(n+chunk-1)//chunk;offsets=np.frombuffer(data,'<u8',nt+1,p);p+=8*(nt+1);assert p+int(offsets[-1])==len(data)
    cdf,lut=tables(f);decoder=dll();out=np.empty((n,144),np.uint8);view=memoryview(data)
    def tile(i):
        nn=min(chunk,n-i*chunk);record=view[p+int(offsets[i]):p+int(offsets[i+1])]
        ms=struct.unpack_from('<I',record)[0]
        meta=shrink(np.frombuffer(decompress(record[4:4+ms],'zstd15'),np.uint8).reshape(20,nn).T.copy())
        base=np.ascontiguousarray(np.repeat(context(meta,'rans_zero_scale')[0].ravel(),32),np.uint16)
        q=np.empty(nn*256,np.uint8);encoded=np.frombuffer(record[4+ms:],np.uint8)
        used=decoder.rans_decode(encoded.ctypes.data,len(encoded),base.ctypes.data,len(q),f.ctypes.data,cdf.ctypes.data,lut.ctypes.data,q.ctypes.data,0)
        assert used==len(encoded)
        out[i*chunk:i*chunk+nn,:16]=meta;out[i*chunk:i*chunk+nn,16:]=pack_codes(q)
    if workers==1:
        for i in range(nt):tile(i)
    else:
        with ThreadPoolExecutor(max_workers=workers) as executor:list(executor.map(tile,range(nt)))
    return out

def run():
    reader=gguf.GGUFReader(MODEL);t=next(t for t in reader.tensors if t.name=='blk.15.ffn_down.weight');raw=t.data.reshape(-1,144).copy()
    stats=json.loads((OUT/'q4_global_statistics.json').read_text());idx=next(i for i,x in enumerate(stats['tensors']) if x['name']==t.name)
    tree=np.load(OUT/'q4_matrix_tree_tables.npz');mid=int(tree['model_ids'][idx]);f=tree['models'][mid].copy()
    report={'status':'running','source':t.name,'source_bytes':raw.nbytes,'shared_tree_model':mid,'scope':'CPU only, shared matrix-tree table, independent native-byte tiles. Every timing includes allocation and thread-pool startup; no disk or GPU transfers.','results':[]}
    path=OUT/'q4_parallel_tile_results.json'
    for chunk in (len(raw),1024,4096,16384):
        data=encode(raw,f,chunk)
        for workers in ((1,) if chunk==len(raw) else (1,4,8)):
            assert np.array_equal(decode(data,workers),raw)
            timings=[]
            for _ in range(3):
                gc.collect();start=time.perf_counter();a=decode(data,workers);timings.append(time.perf_counter()-start);assert np.array_equal(a,raw);del a
            r={'chunk_blocks':chunk,'weights_per_tile':chunk*256,'threads':workers,'bytes':len(data),'saving_pct':100*(1-len(data)/raw.nbytes),
               'seconds':timings,'median_seconds':float(np.median(timings)),'bit_exact':True}
            report['results'].append(r);path.write_text(json.dumps(report,indent=2));print('TILE_BENCH',r,flush=True)
    report['status']='completed';path.write_text(json.dumps(report,indent=2));print('TILES_COMPLETE',flush=True)

if __name__=='__main__':run()
