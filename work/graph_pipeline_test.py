"""Double buffering with CUDA Graphs removes Python launch gaps from the test."""
import ctypes as C,json
import numpy as np
from speed_cuda import GPU,BLAS
from delta_codec import encode
from cuda_microbench import ROOT,OUT

def run():
    raw=np.load(ROOT/'llama_q_fp16_bits.npy');n=raw.size;rows=cols=4096
    g=GPU();blas=BLAS(g);results=[]
    try:
        dw=g.upload(raw);xh=np.random.default_rng(20261227).normal(size=cols).astype(np.float16)
        dx=g.upload(xh.astype(np.float32));dxh=g.upload(xh);dy=g.alloc(rows*4)
        trash=g.upload(np.zeros(128*1024**2//4,np.uint32))
        def evict():g.launch('touch',(128*1024**2//4+255)//256,256,[trash,128*1024**2//4])
        def baseline():blas.run(dw,dxh,dy,rows,cols,1)
        baseline();ref=g.read(dy,np.float32,rows)
        for B,k in ((256,8),(1024,6)):
            codec=encode(raw,B,k);nb=n//B
            p={key:g.upload(codec[key]) for key in ('base','low','exceptions','offsets')}
            hm,dm=g.mapped(codec['map']);partial=g.alloc(nb*4)
            compute=g.stream();copy=g.stream()
            def kernel(map_ptr,start,count,origin,stream):
                g.launch_on('fast_chunk',count,B,[p['base'],p['low'],p['exceptions'],p['offsets'],map_ptr,dx,partial,k,B.bit_length()-1,cols,1,nb,start,origin],stream)
            def reduce(stream):g.launch_on('reduce_multi',(rows+255)//256,256,[partial,dy,rows,cols//B,1],stream)
            def direct():kernel(dm,0,nb,0,None);reduce(None)
            def cap_direct():kernel(dm,0,nb,0,compute);reduce(compute)
            direct_graph=g.capture(compute,cap_direct)
            direct_graph_fn=lambda:g.cuGraphLaunch(direct_graph,None)
            for chunk_rows in (64,256,1024):
                cb=chunk_rows*cols//B;byte_count=chunk_rows*cols*(B.bit_length()-1)//8
                buffers=[g.alloc(byte_count+4),g.alloc(byte_count+4)]
                gate=g.event();ready=[g.event(),g.event()];used=[g.event(),g.event()]
                def enqueue(overlap):
                    cs=copy if overlap else compute
                    g.cuEventRecord(gate,compute)
                    if overlap:g.cuStreamWaitEvent(copy,gate,0)
                    for ci,start in enumerate(range(0,nb,cb)):
                        slot=ci&1
                        if ci>=2:g.cuStreamWaitEvent(cs,used[slot],0)
                        g.cuMemcpyHtoDAsync_v2(buffers[slot],C.c_void_p(hm.value+ci*byte_count),byte_count+4,cs)
                        g.cuEventRecord(ready[slot],cs)
                        g.cuStreamWaitEvent(compute,ready[slot],0)
                        kernel(buffers[slot],start,cb,start*B,compute)
                        g.cuEventRecord(used[slot],compute)
                    reduce(compute)
                overlap=g.capture(compute,lambda:enqueue(True))
                sequential=g.capture(compute,lambda:enqueue(False))
                funcs={'graph_overlap':lambda:g.cuGraphLaunch(overlap,None),
                       'graph_sequential':lambda:g.cuGraphLaunch(sequential,None),
                       'graph_direct_mapped':direct_graph_fn,'direct_mapped':direct,'cublas':baseline}
                for fn in funcs.values():
                    fn();out=g.read(dy,np.float32,rows)
                    assert np.allclose(out,ref,rtol=3e-5,atol=3e-5)
                timing=g.measure_modes(funcs,evict,repeats=15)
                rec={'block':B,'chunk_rows':chunk_rows,'two_buffers_bytes':2*(byte_count+4),'timing':timing,'output_validated':True}
                results.append(rec)
                print('GRAPH',B,chunk_rows,{name:round(v['median_ms'],5) for name,v in timing.items()},flush=True)
                g.cuCtxSynchronize()
                # Graph objects remain until close; their executions are complete.
                for buf in buffers:g.free(buf)
            g.free(partial);g.unpin(hm)
            for buf in p.values():g.free(buf)
        (OUT/'graph_pipeline_results.json').write_text(json.dumps({'results':results,'method':'15 rotated samples; CUDA Graph capture includes copies, dependencies, kernels and reduction; untimed 128 MiB cache sweep.'},indent=2),encoding='utf-8')
    finally:blas.close();g.close()

if __name__=='__main__':run()
