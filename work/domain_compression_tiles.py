"""Sequential CPU decode timing and compression/index cost for independent tiles."""
import json,time,statistics
import gguf,numpy as np
from speculative_full_model import MODEL,ROOT,OUT
from domain_compression_benchmark import array
from mixed_quant_codec import encode_frame,decode_frame,INDEX_BYTES

def run():
    reader=gguf.GGUFReader(MODEL);by={t.name:t for t in reader.tensors}
    with np.load(OUT/'domain_compression_frequency_tables.npz') as f:models={k:f[k] for k in f.files}
    rows=[]
    for typ in ('Q2_K','Q3_K','Q4_K','Q6_K'):
        name='blk.15.ffn_down.weight' if typ!='Q6_K' else 'blk.16.ffn_down.weight'
        path=ROOT/'domain_quant_cache'/f'{name}_{typ}.bin' if typ in ('Q2_K','Q3_K') else None
        a=array((path,by[name]),typ)
        for blocks in (512,2048,16384,65536):
            start=len(a)//2;raw=np.ascontiguousarray(a[start:start+blocks])
            for method in ('raw_zstd3','planes_zstd9','context_rans'):
                frame=encode_frame(raw,typ,method,models);times=[]
                for repeat in range(6):
                    t=time.perf_counter();got=decode_frame(frame,typ,raw.shape[1],models);elapsed=time.perf_counter()-t
                    assert np.array_equal(got,raw)
                    if repeat:times.append(elapsed)
                med=statistics.median(times)
                rows.append(dict(type=typ,tensor=name,blocks=blocks,native_bytes=raw.nbytes,encoded_bytes=len(frame)+INDEX_BYTES,
                    method=method,decode_median_s=med,decode_min_s=min(times),decode_max_s=max(times),
                    decoded_GB_per_s=raw.nbytes/med/1e9,index_and_frame_bytes=29))
    result=dict(rows=rows,scope='Sequential CPU reference decoder including CRC, allocations and inverse transforms; excludes disk I/O and frequency-table loading. Not GPU speed, not LLM throughput. Five measured repetitions after one warmup.',
        source='Existing mixed precision experiment tensors; identical native bytes verified each time.')
    (OUT/'domain_compression_tile_timings.json').write_text(json.dumps(result,indent=2))
    print('TILE_BENCHMARK_COMPLETE',len(rows),flush=True)

if __name__=='__main__':run()
