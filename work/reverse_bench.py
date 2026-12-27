"""Compare coordinate-map-in-RAM with delta-payload-in-RAM.

Same real FP16 matrix, CUDA kernels, bit-exact reconstruction and rotated
timings. Host payload is a single mapped pinned allocation. No full-weight
reconstruction is used by timed fused paths. GPU usage is capped by CUDA class.
"""
import ctypes as C
import json
import numpy as np
from cuda_microbench import CUDA, ROOT, OUT
from delta_codec import encode

PARTS=('base','low','exceptions','offsets')

def host_payload(codec):
    layout={};size=0
    for name in PARTS:
        size=(size+127)//128*128
        layout[name]=size
        size+=max(4,codec[name].nbytes)
    packed=np.zeros(size,np.uint8)
    for name in PARTS:
        start=layout[name];data=codec[name].view(np.uint8).ravel()
        packed[start:start+data.size]=data
    return packed,layout

def summarize(samples):
    return {'median_ms':float(np.median(samples)),
            'p10_ms':float(np.percentile(samples,10)),
            'p90_ms':float(np.percentile(samples,90)),
            'samples_ms':samples}

def run():
    raw=np.load(ROOT/'llama_q_fp16_bits.npy')
    n=raw.size;rows=cols=4096
    assert n==rows*cols
    gpu=CUDA()
    try:
        dw=gpu.upload(raw)
        x=np.random.default_rng(20261226).normal(size=cols).astype(np.float32)
        dx=gpu.upload(x);dy=gpu.alloc(rows*4)
        trash=gpu.upload(np.zeros(128*1024**2//4,np.uint32))
        def evict():gpu.launch('touch',(128*1024**2//4+255)//256,256,[trash,128*1024**2//4])
        def mv():gpu.launch('gemv',rows,256,[dw,dx,dy,cols])
        mv();ref=gpu.read(dy,np.float32,rows)
        cpu_ref=raw.view(np.float16).reshape(rows,cols)[:16].astype(np.float64)@x.astype(np.float64)
        analysis=json.loads((OUT/'compression_analysis.json').read_text())
        sample=next(r for r in analysis['results'] if r['tensor']=='blk.15.attn_q.weight')
        results=[]
        for block in (64,256,1024):
            best=min((s for s in sample['candidates'] if s['block']==block),key=lambda s:s['payload_bytes'])
            bits=best['delta_bits'];codec=encode(raw,block,bits)
            gp={name:gpu.upload(codec[name]) for name in PARTS}
            dmap=gpu.upload(codec['map'])
            hmap=gpu.pin(codec['map'],mapped=True)
            mapped_map=C.c_uint64();gpu.cuMemHostGetDevicePointer_v2(C.byref(mapped_map),hmap,0)
            packed,layout=host_payload(codec)
            hp=gpu.pin(packed,mapped=True)
            mapped_start=C.c_uint64();gpu.cuMemHostGetDevicePointer_v2(C.byref(mapped_start),hp,0)
            mapped_payload={name:C.c_uint64(mapped_start.value+layout[name]) for name in PARTS}
            hybrid={name:(mapped_payload[name] if name in ('low','exceptions') else gp[name]) for name in PARTS}
            partial=gpu.alloc(n//block*4)
            def fused(payload,map_ptr):
                gpu.launch('fused',n//block,block,[payload['base'],payload['low'],payload['exceptions'],payload['offsets'],map_ptr,dx,partial,bits,block.bit_length()-1,cols])
                gpu.launch('reduce_partial',(rows+255)//256,256,[partial,dy,rows,cols//block])
            modes={
                'map_ram_payload_vram':(gp,mapped_map),
                'map_vram_payload_ram':(mapped_payload,dmap),
                'map_base_offsets_vram_deltas_ram':(hybrid,dmap),
                'all_compressed_vram':(gp,dmap),
            }
            checks={}
            restore_buffer=gpu.alloc(raw.nbytes)
            for name,(payload,map_ptr) in modes.items():
                gpu.launch('restore',n//block,block,[payload['base'],payload['low'],payload['exceptions'],payload['offsets'],map_ptr,restore_buffer,bits,block.bit_length()-1])
                assert np.array_equal(gpu.read(restore_buffer,np.uint16,n),raw),(block,name,'weight mismatch')
                fused(payload,map_ptr)
                actual=gpu.read(dy,np.float32,rows)
                assert np.allclose(actual,ref,rtol=2e-5,atol=2e-5),(block,name,'GEMV mismatch')
                assert np.allclose(actual[:16],cpu_ref,rtol=2e-5,atol=2e-5)
                checks[name]={'weights_bit_exact':True,'max_abs_gemv_error':float(np.max(np.abs(actual-ref)))}
            gpu.free(restore_buffer)
            functions={'fp16_resident':mv}
            for name,(payload,map_ptr) in modes.items():
                functions[name]=lambda payload=payload,map_ptr=map_ptr:fused(payload,map_ptr)
            samples={name:[] for name in functions}
            for trial in range(21):
                names=list(functions)
                names=names[trial%len(names):]+names[:trial%len(names)]
                for name in names:
                    v=gpu.bench(functions[name],repeats=1,loops=1,prepare=evict)['median_ms']
                    samples[name].append(v)
            timing={name:summarize(v) for name,v in samples.items()}
            total_payload=sum(codec[name].nbytes for name in PARTS)
            metadata=codec['base'].nbytes+codec['offsets'].nbytes
            extra=n//block*4+cols*4+rows*4
            map_bytes=codec['map'].nbytes
            memory={
                'fp16_resident':{'vram_bytes':raw.nbytes+cols*4+rows*4,'ram_representation_bytes':0},
                'map_ram_payload_vram':{'vram_bytes':total_payload+extra,'ram_representation_bytes':map_bytes},
                'map_vram_payload_ram':{'vram_bytes':map_bytes+extra,'ram_representation_bytes':total_payload},
                'map_base_offsets_vram_deltas_ram':{'vram_bytes':map_bytes+metadata+extra,'ram_representation_bytes':total_payload-metadata},
                'all_compressed_vram':{'vram_bytes':map_bytes+total_payload+extra,'ram_representation_bytes':0},
            }
            result={'stats':codec['stats'],'memory_by_mode':memory,'timing':timing,
                    'correctness':checks,'mapped_host_payload_allocation_bytes':packed.nbytes,
                    'logical_payload_bytes':total_payload,
                    'host_payload_alignment_padding_bytes':packed.nbytes-total_payload}
            results.append(result)
            print(json.dumps({'block':block,'timing':{k:round(v['median_ms'],5) for k,v in timing.items()},
                              'VRAM_MiB':{k:round(v['vram_bytes']/1024**2,3) for k,v in memory.items()}}),flush=True)
            gpu.free(partial);gpu.free(dmap);gpu.unpin(hmap);gpu.unpin(hp)
            for p in gp.values():gpu.free(p)
        report={'date':'2026-12-27','gpu':'RTX 4090','shape':[rows,cols],'n':n,
                'reference':'local Llama 3.1 8B blk.15.attn_q.weight, GGUF Q4_K dequantized to FP32 then FP16',
                'method':'21 rotated/interleaved samples per mode, CUDA events, untimed 128 MiB read/write cache-eviction sweep before each timed sample, mapped pinned host memory, identical CUDA fused kernel for all compressed modes.',
                'prototype_peak_device_allocation_bytes':gpu.peak_allocated,
                'limitations':['Single matrix-vector multiply, not full LLM inference.','GPU is concurrently used by other applications.','FP16 input derived from already quantized GGUF.','Prototype kernels; no production optimization or inter-layer overlap.','Reported algorithm memory excludes baseline reference, cache-eviction buffer, and other comparison-mode allocations held by the test harness.','Host payload allocation has small 128-byte alignment padding, recorded separately.'],
                'results':results}
        path=OUT/'reverse_placement_benchmark.json'
        path.write_text(json.dumps(report,indent=2),encoding='utf-8')
        print('Saved',path.name,flush=True)
    finally:
        gpu.close()

if __name__=='__main__':run()
