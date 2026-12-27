"""Fused lossless reconstruction + GEMV with the coordinate map in host RAM.

Includes a 128 MiB untimed GPU read/write sweep before every timed sample
to reduce repeated-layer L2-cache bias. Mapped pinned RAM avoids an explicit
device map buffer. This is a prototype GEMV, not a production inference engine.
"""
import ctypes as C
import json
import numpy as np
from cuda_microbench import CUDA,ROOT,OUT
from delta_codec import encode

def run():
    raw=np.load(ROOT/'llama_q_fp16_bits.npy');n=raw.size;rows=cols=4096
    gpu=CUDA()
    dw=gpu.upload(raw)
    x=np.random.default_rng(20261226).normal(size=cols).astype(np.float32)
    dx=gpu.upload(x);dy=gpu.alloc(rows*4)
    trash=gpu.upload(np.zeros(128*1024**2//4,dtype=np.uint32))
    def evict():gpu.launch('touch',(128*1024**2//4+255)//256,256,[trash,128*1024**2//4])
    def mv(w):gpu.launch('gemv',rows,256,[w,dx,dy,cols])
    def bench(fn):return gpu.bench(fn,repeats=15,loops=1,prepare=evict)
    mv(dw);ref=gpu.read(dy,np.float32,rows)
    cpu_ref=raw.view(np.float16).reshape(rows,cols)[:16].astype(np.float64)@x.astype(np.float64)
    hraw=gpu.pin(raw)
    stream_weight=gpu.alloc(raw.nbytes)
    def full_offload():
        gpu.cuMemcpyHtoDAsync_v2(stream_weight,hraw,raw.nbytes,None);mv(stream_weight)
    initial_baseline=bench(lambda:mv(dw))
    offload=bench(full_offload)
    analysis=json.loads((OUT/'compression_analysis.json').read_text())
    sample=next(r for r in analysis['results'] if r['tensor']=='blk.15.attn_q.weight')
    results=[]
    for block in (64,256,1024):
        best=min((c for c in sample['candidates'] if c['block']==block),key=lambda c:c['payload_bytes'])
        bits=best['delta_bits'];codec=encode(raw,block,bits)
        payload={k:gpu.upload(codec[k]) for k in ('base','low','exceptions','offsets')}
        hmap=gpu.pin(codec['map'],mapped=True)
        mapped=C.c_uint64();gpu.cuMemHostGetDevicePointer_v2(C.byref(mapped),hmap,0)
        dmap=gpu.upload(codec['map']);partial=gpu.alloc((n//block)*4)
        def fused(map_ptr):
            gpu.launch('fused',n//block,block,[payload['base'],payload['low'],payload['exceptions'],payload['offsets'],map_ptr,dx,partial,bits,block.bit_length()-1,cols])
            gpu.launch('reduce_partial',(rows+255)//256,256,[partial,dy,rows,cols//block])
        fused(mapped)
        actual=gpu.read(dy,np.float32,rows)
        maxerr=float(np.max(np.abs(actual-ref)))
        assert np.allclose(actual,ref,rtol=2e-5,atol=2e-5),maxerr
        assert np.allclose(actual[:16],cpu_ref,rtol=2e-5,atol=2e-5)
        def copied():
            gpu.cuMemcpyHtoDAsync_v2(dmap,hmap,codec['map'].nbytes,None);fused(dmap)
        def copy_only():gpu.cuMemcpyHtoDAsync_v2(dmap,hmap,codec['map'].nbytes,None)
        # Interleave modes so changing external GPU load is visible in all modes.
        measurements={k:[] for k in ('baseline','mapped_ram_fused','copied_map_fused','resident_map_fused','map_copy_only')}
        functions={'baseline':lambda:mv(dw),'mapped_ram_fused':lambda:fused(mapped),
                   'copied_map_fused':copied,'resident_map_fused':lambda:fused(dmap),'map_copy_only':copy_only}
        for trial in range(15):
            names=list(functions)
            names=names[trial%len(names):]+names[:trial%len(names)]
            for name in names:
                measurements[name].append(gpu.bench(functions[name],repeats=1,loops=1,prepare=evict)['median_ms'])
        timing={name:{'median_ms':float(np.median(vals)),'p10_ms':float(np.percentile(vals,10)),
                      'p90_ms':float(np.percentile(vals,90)),'samples_ms':vals} for name,vals in measurements.items()}
        result={'stats':codec['stats'],'timing':timing,'max_abs_gemv_difference_from_baseline':maxerr,
                'max_abs_gemv_difference_from_float64_reference':float(np.max(np.abs(actual[:16]-cpu_ref))),
                'persistent_payload_vram_bytes':sum(codec[k].nbytes for k in ('base','low','exceptions','offsets')),
                'mapped_mode_extra_vram_bytes':(n//block)*4+cols*4+rows*4,
                'pinned_host_map_bytes':codec['map'].nbytes}
        results.append(result)
        print(json.dumps({'block':block,'stats':codec['stats'],'timing':{k:round(v['median_ms'],4) for k,v in timing.items()},'maxerr':maxerr}),flush=True)
        gpu.free(partial);gpu.free(dmap);gpu.unpin(hmap)
        for p in payload.values():gpu.free(p)
    report={'gpu':'RTX 4090','n':n,'shape':[rows,cols],'fp16_reference_bytes':raw.nbytes,
            'gguf_source_bytes':9437184,'baseline':initial_baseline,'fp16_offload_copy_gemv':offload,
            'prototype_allocated_vram_peak_bytes':gpu.peak_allocated,
            'method':'15 rotated/interleaved samples per mode; 128 MiB untimed GPU read/write sweep before each sample; CUDA events; pinned mapped RAM; same FP16 input.',
            'limitations':['Concurrent external GPU workload, no exclusivity.','Real weights are FP16 reconstruction of an already-quantized GGUF matrix.','No full model integration, no measured tokens/s.','Custom basic GEMV kernels, not optimized production cuBLAS.','FP16 weights reconstructed bit-exactly; fused GEMV changes reduction order, so outputs are numerically equivalent within tested tolerance, not necessarily bit-identical.'],
            'results':results}
    (OUT/'fused_benchmark.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    gpu.close();print('Saved fused_benchmark.json',flush=True)

if __name__=='__main__':run()
