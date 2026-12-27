"""Measured acceleration experiments. All inputs are the same real matrix."""
import ctypes as C
import json
from pathlib import Path
import numpy as np
from speed_cuda import GPU,BLAS
from delta_codec import encode
from accel_codecs import local_dictionary,anchor_residual
from cuda_microbench import ROOT,OUT

def ptr(p,offset):return C.c_uint64(p.value+int(offset))

def run():
    raw=np.load(ROOT/'llama_q_fp16_bits.npy');n=raw.size;rows=cols=4096
    gpu=GPU();blas=BLAS(gpu)
    report={'date':'2026-12-27','shape':[rows,cols],'source':'Llama 3.1 8B Q4_K tensor reconstructed as FP16',
            'method':'13 rotated samples; CUDA events; 128 MiB untimed cache-eviction sweep; identical FP16 weights and FP16-representable inputs; full weight reconstruction checks.',
            'sections':{}}
    def save():
        report['peak_test_device_allocations_bytes']=gpu.peak_allocated
        (OUT/'acceleration_suite_results.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    try:
        dw=gpu.upload(raw)
        xhalf=np.random.default_rng(20261227).normal(size=(16,cols)).astype(np.float16)
        x=xhalf.astype(np.float32)
        dx=gpu.upload(x);dxhalf=gpu.upload(xhalf);dy=gpu.alloc(rows*16*4)
        trash=gpu.upload(np.zeros(128*1024**2//4,np.uint32))
        def evict():gpu.launch('touch',(128*1024**2//4+255)//256,256,[trash,128*1024**2//4])
        def dense(batch=1):gpu.launch('dense_fast',rows,256,[dw,dx,dy,cols,rows,batch])
        def cb(batch=1):blas.run(dw,dxhalf,dy,rows,cols,batch)
        reference={}
        for batch in (1,2,4,8,16):
            dense(batch);reference[batch]=gpu.read(dy,np.float32,rows*batch)
            cb(batch);actual=gpu.read(dy,np.float32,rows*batch)
            assert np.allclose(actual,reference[batch],rtol=3e-5,atol=3e-5),('cuBLAS',batch,np.max(np.abs(actual-reference[batch])))
        cpu=raw.view(np.float16).reshape(rows,cols)[:16].astype(np.float64)@x[0].astype(np.float64)
        assert np.allclose(reference[1][:16],cpu,rtol=2e-5,atol=2e-5)
        def check(batch=1):
            actual=gpu.read(dy,np.float32,rows*batch)
            assert np.allclose(actual,reference[batch],rtol=3e-5,atol=3e-5),float(np.max(np.abs(actual-reference[batch])))
            return float(np.max(np.abs(actual-reference[batch])))
        report['sections']['baseline']=gpu.measure_modes({'original_dense':lambda:gpu.launch('gemv',rows,256,[dw,dx,dy,cols]),'fast_dense':dense,'cublas':cb},evict)
        print('BASELINE',json.dumps(report['sections']['baseline']),flush=True);save()

        # 1: exact, original-order representations: local codebook and anchor+residual.
        codec_results=[]
        for kind,parameter in [('dictionary',32),('dictionary',64),('anchor',8),('anchor',12)]:
            obj=local_dictionary(raw,parameter) if kind=='dictionary' else anchor_residual(raw,parameter)
            names=('codes','values','offsets') if kind=='dictionary' else ('codes','bases')
            device={k:gpu.upload(obj[k]) for k in names};s=obj['stats']
            output=gpu.alloc(raw.nbytes)
            if kind=='dictionary':
                gpu.launch('dictionary_restore',(n+255)//256,256,[device['codes'],device['values'],device['offsets'],output,s['bits'],parameter,n])
                def evaluate():gpu.launch('dictionary_gemv',rows,256,[device['codes'],device['values'],device['offsets'],dx,dy,s['bits'],parameter,cols,rows,1])
            else:
                gpu.launch('anchor_restore',(n+255)//256,256,[device['codes'],device['bases'],output,s['bits'],parameter,n])
                def evaluate():gpu.launch('anchor_gemv',rows,256,[device['codes'],device['bases'],dx,dy,s['bits'],parameter,cols,rows,1])
            assert np.array_equal(gpu.read(output,np.uint16,n),raw)
            gpu.free(output);evaluate();error=check()
            timing=gpu.measure_modes({'compressed':evaluate,'fast_dense':dense,'cublas':cb},evict)
            result={'stats':s,'weight_bit_exact':True,'max_abs_output_error':error,'timing':timing}
            codec_results.append(result)
            print('NO_MAP',json.dumps({'stats':s,'ms':{k:v['median_ms'] for k,v in timing.items()}}),flush=True)
            for p in device.values():gpu.free(p)
        report['sections']['original_order']=codec_results;save()

        # Remaining experiments use the same sorted-block delta format as before.
        delta_results=[]
        for block,bits in ((256,8),(1024,6)):
            codec=encode(raw,block,bits)
            payload={k:gpu.upload(codec[k]) for k in ('base','low','exceptions','offsets')}
            hmap,mapped=gpu.mapped(codec['map']);dmap=gpu.upload(codec['map'])
            nb=n//block;partial=gpu.alloc(nb*16*4)
            def fast(map_ptr=mapped,batch=1,start=0,count=None,origin=0,stream=None):
                count=nb-start if count is None else count
                gpu.launch_on('fast_chunk',count,block,[payload['base'],payload['low'],payload['exceptions'],payload['offsets'],map_ptr,dx,partial,bits,block.bit_length()-1,cols,batch,nb,start,origin],stream)
            def reduce(batch=1,stream=None):gpu.launch_on('reduce_multi',(rows*batch+255)//256,256,[partial,dy,rows,cols//block,batch],stream)
            def optimized(map_ptr=mapped,batch=1):fast(map_ptr,batch);reduce(batch)
            def old(map_ptr=mapped):
                gpu.launch('fused',nb,block,[payload['base'],payload['low'],payload['exceptions'],payload['offsets'],map_ptr,dx,partial,bits,block.bit_length()-1,cols])
                gpu.launch('reduce_partial',(rows+255)//256,256,[partial,dy,rows,cols//block])
            restored=gpu.alloc(raw.nbytes)
            gpu.launch('fast_restore',nb,block,[payload['base'],payload['low'],payload['exceptions'],payload['offsets'],mapped,restored,bits,block.bit_length()-1])
            assert np.array_equal(gpu.read(restored,np.uint16,n),raw)
            gpu.free(restored);optimized();error=check()
            timing=gpu.measure_modes({'old_map_ram':old,'optimized_map_ram':optimized,'old_all_vram':lambda:old(dmap),
                                      'optimized_all_vram':lambda:optimized(dmap),'fast_dense':dense,'cublas':cb},evict)
            result={'block':block,'stats':codec['stats'],'weight_bit_exact':True,'max_abs_output_error':error,'decoder':timing}
            print('FAST_DECODER',block,json.dumps({k:v['median_ms'] for k,v in timing.items()}),flush=True)

            # 2: hybrid row placement. Fixture holds full reference arrays for comparison;
            # recorded representation sizes describe the parts logically required.
            fractions=[]
            for fraction in (0,.1,.25,.5,1):
                host_rows=int(round(rows*fraction/32))*32
                gpu_rows=rows-host_rows;start=gpu_rows*cols//block
                def hybrid():
                    if gpu_rows:gpu.launch('dense_fast',gpu_rows,256,[dw,dx,dy,cols,gpu_rows,1])
                    if host_rows:
                        fast(mapped,1,start=start)
                        gpu.launch('reduce_multi',(host_rows+255)//256,256,[ptr(partial,start*4),ptr(dy,gpu_rows*4),host_rows,cols//block,1])
                hybrid();check()
                timings=gpu.measure_modes({'hybrid':hybrid,'fast_dense':dense},evict,repeats=11)
                ex_start=int(codec['offsets'][start]);ex_count=codec['exceptions'].size-ex_start
                tail_payload=(nb-start)*2+(host_rows*cols*bits+7)//8+4+ex_count*4+(nb-start+1)*4 if host_rows else 0
                logical_vram=gpu_rows*cols*2+tail_payload+(nb-start)*4+cols*4+rows*4
                logical_ram=(host_rows*cols*(block.bit_length()-1)+7)//8+4 if host_rows else 0
                fractions.append({'ram_row_fraction':host_rows/rows,'timing':timings,
                                  'logical_vram_bytes':logical_vram,'logical_ram_map_bytes':logical_ram,
                                  'memory_note':'Logical subarray representation; test fixture retains full comparison allocations.'})
            result['partial_offload']=fractions
            print('PARTIAL',block,[(r['ram_row_fraction'],round(r['timing']['hybrid']['median_ms'],4)) for r in fractions],flush=True)

            # 3: same chunked copy/decode path with and without copy/compute overlap.
            pipelines=[]
            for chunk_rows in (64,256,1024):
                chunk_blocks=chunk_rows*cols//block
                chunk_bytes=chunk_rows*cols*(block.bit_length()-1)//8
                buffers=[gpu.alloc(chunk_bytes+4),gpu.alloc(chunk_bytes+4)]
                copy_stream=gpu.stream();compute_stream=gpu.stream()
                gate=gpu.event();done=gpu.event();ready=[gpu.event(),gpu.event()];used=[gpu.event(),gpu.event()]
                def pipeline(overlap=True):
                    cs=copy_stream if overlap else compute_stream
                    gpu.cuEventRecord(gate,None)
                    gpu.cuStreamWaitEvent(cs,gate,0);gpu.cuStreamWaitEvent(compute_stream,gate,0)
                    for ci,start in enumerate(range(0,nb,chunk_blocks)):
                        slot=ci&1
                        if ci>=2:gpu.cuStreamWaitEvent(cs,used[slot],0)
                        gpu.cuMemcpyHtoDAsync_v2(buffers[slot],C.c_void_p(hmap.value+ci*chunk_bytes),chunk_bytes+4,cs)
                        gpu.cuEventRecord(ready[slot],cs)
                        gpu.cuStreamWaitEvent(compute_stream,ready[slot],0)
                        fast(buffers[slot],1,start=start,count=chunk_blocks,origin=start*block,stream=compute_stream)
                        gpu.cuEventRecord(used[slot],compute_stream)
                    reduce(1,compute_stream)
                    gpu.cuEventRecord(done,compute_stream);gpu.cuStreamWaitEvent(None,done,0)
                pipeline(True);check();pipeline(False);check()
                timings=gpu.measure_modes({'overlap':lambda:pipeline(True),'sequential':lambda:pipeline(False),'direct_mapped':optimized},evict,repeats=11)
                pipelines.append({'chunk_rows':chunk_rows,'two_buffers_bytes':2*(chunk_bytes+4),'timing':timings})
                print('PIPELINE',block,chunk_rows,{k:round(v['median_ms'],4) for k,v in timings.items()},flush=True)
                gpu.cuCtxSynchronize()
                for p in buffers:gpu.free(p)
            result['pipeline']=pipelines

            # 4/5: reuse one decoded weight across several input vectors. This is
            # target-layer verification throughput, not end-to-end speculative decoding.
            batches=[]
            for batch in (1,2,4,8,16):
                optimized(mapped,batch);check(batch)
                timing=gpu.measure_modes({'mapped_compressed':lambda:optimized(mapped,batch),
                    'resident_compressed':lambda:optimized(dmap,batch),
                    'fast_dense':lambda:dense(batch),'cublas':lambda:cb(batch)},evict,repeats=11)
                batches.append({'batch':batch,'timing':timing,
                                'mapped_ms_per_vector':timing['mapped_compressed']['median_ms']/batch,
                                'note':'All vectors processed; no draft generation or acceptance test included.'})
                print('BATCH',block,batch,{k:round(v['median_ms'],4) for k,v in timing.items()},flush=True)
            result['batch_reuse']=batches
            delta_results.append(result)
            report['sections']['delta_acceleration']=delta_results;save()
            gpu.free(partial);gpu.free(dmap);gpu.unpin(hmap)
            for p in payload.values():gpu.free(p)
        print('Saved acceleration_suite_results.json',flush=True)
    finally:
        blas.close();gpu.close()

if __name__=='__main__':run()
