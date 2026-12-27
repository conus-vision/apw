"""Sequential CPU comparison of compatible decoders; run without other task jobs."""
import json,time,statistics
import numpy as np,gguf
from speculative_full_model import MODEL,ROOT,OUT
from domain_compression_benchmark import array
from mixed_quant_codec import encode_frame,decode_frame,INDEX_BYTES
from mixed_decode_fast import decode

def run():
    by={t.name:t for t in gguf.GGUFReader(MODEL).tensors}
    with np.load(OUT/'domain_compression_frequency_tables.npz') as f:models={k:f[k] for k in f.files}
    rows=[]
    for typ in ('Q2_K','Q3_K','Q4_K','Q6_K'):
        names=['blk.0.ffn_gate.weight','blk.15.ffn_down.weight','blk.31.ffn_gate.weight'] if typ!='Q6_K' else ['blk.0.ffn_down.weight','blk.16.ffn_down.weight','blk.31.ffn_down.weight']
        for name in names:
            path=ROOT/'domain_quant_cache'/f'{name}_{typ}.bin' if typ in ('Q2_K','Q3_K') else None
            a=array((path,by[name]),typ);raw=np.ascontiguousarray(a[len(a)//2:len(a)//2+16384])
            for method,implementation in [('raw_zstd3','reference'),('planes_zstd9','reference'),('planes_zstd9','tiled_native'),('context_rans','reference'),('context_rans','fused_native')]:
                frame=encode_frame(raw,typ,method,models);fn=decode_frame if implementation=='reference' else decode;times=[]
                for i in range(7):
                    start=time.perf_counter();got=fn(frame,typ,raw.shape[1],models);elapsed=time.perf_counter()-start
                    assert got.tobytes()==raw.tobytes()
                    if i>=2:times.append(elapsed)
                med=statistics.median(times)
                rows.append(dict(type=typ,tensor=name,method=method,implementation=implementation,native_bytes=raw.nbytes,
                    encoded_bytes=len(frame)+INDEX_BYTES,decode_median_s=med,decode_GB_s=raw.nbytes/med/1e9))
    result=dict(rows=rows,scope='CPU only; sequential, five repetitions after two warmups; includes CRC, output allocation and inverse transforms, excludes disk I/O. Optimized decoders consume exactly the old encoded byte streams. Lookup tables are cached decoder workspace, not extra encoded data.',
      lookup_workspace_bytes={k:len(v)*4096 for k,v in models.items()})
    (OUT/'group_lossless_decoder_benchmark.json').write_text(json.dumps(result,indent=2));print('LOSSLESS_DECODERS_COMPLETE',len(rows),flush=True)

if __name__=='__main__':run()
