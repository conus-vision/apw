"""CUDA Driver + NVRTC benchmark. No CUDA PyTorch installation is required.

Only local NVIDIA DLLs are used. Inputs are real local GGUF-derived FP16
matrices. All times are layer microbenchmarks, not LLM tokens per second.
"""
import ctypes as C
import importlib.util
import json
import os
from pathlib import Path
import statistics
import time
import numpy as np
from delta_codec import encode, decode

ROOT=Path(__file__).resolve().parent
OUT=ROOT.parent/'outputs'

SOURCE=r'''
__device__ unsigned unpack(const unsigned char* p, unsigned long long idx, int bits) {
    if (bits == 0) return 0;
    unsigned long long bit=idx*bits;
    const unsigned char* q=p+(bit>>3);
    unsigned word=(unsigned)q[0] | ((unsigned)q[1]<<8) | ((unsigned)q[2]<<16);
    return (word>>(bit&7)) & ((1u<<bits)-1);
}
extern "C" __global__ void restore(const unsigned short* base,
    const unsigned char* low, const unsigned* exceptions, const unsigned* offsets,
    const unsigned char* coords, unsigned short* output, int bits, int coord_bits) {
    __shared__ unsigned s[1024];
    unsigned t=threadIdx.x, b=blockIdx.x, B=blockDim.x;
    unsigned long long idx=(unsigned long long)b*B+t;
    s[t]=unpack(low,idx,bits);
    __syncthreads();
    for(unsigned e=offsets[b]+t;e<offsets[b+1];e+=B) {
        unsigned ex=exceptions[e];
        s[ex&65535]=ex>>16;
    }
    __syncthreads();
    for(unsigned step=1;step<B;step<<=1) {
        unsigned v=t>=step?s[t-step]:0;
        __syncthreads();
        s[t]+=v;
        __syncthreads();
    }
    unsigned key=(unsigned)base[b]+s[t];
    unsigned short raw=(key&32768)?(key^32768):((~key)&65535);
    unsigned pos=unpack(coords,idx,coord_bits);
    output[(unsigned long long)b*B+pos]=raw;
}
__device__ float half_to_float(unsigned short h) {
    unsigned sign=((unsigned)h&32768)<<16;
    unsigned e=(h>>10)&31, m=h&1023;
    if(e==0) return (h&32768)?-(float)m*5.9604644775390625e-8f:(float)m*5.9604644775390625e-8f;
    if(e==31) return __uint_as_float(sign|0x7f800000u|(m<<13));
    return __uint_as_float(sign|((e+112)<<23)|(m<<13));
}
extern "C" __global__ void gemv(const unsigned short* w,const float* x,float* y,int cols) {
    __shared__ float sums[256];
    unsigned row=blockIdx.x,t=threadIdx.x;
    float sum=0;
    for(unsigned c=t;c<(unsigned)cols;c+=blockDim.x)
        sum=fmaf(half_to_float(w[(unsigned long long)row*cols+c]),x[c],sum);
    sums[t]=sum; __syncthreads();
    for(unsigned stride=blockDim.x/2;stride;stride>>=1) {
        if(t<stride) sums[t]+=sums[t+stride];
        __syncthreads();
    }
    if(t==0)y[row]=sums[0];
}
extern "C" __global__ void fused(const unsigned short* base,
    const unsigned char* low, const unsigned* exceptions, const unsigned* offsets,
    const unsigned char* coords, const float* x, float* partial,
    int bits, int coord_bits, int cols) {
    __shared__ unsigned s[1024];
    __shared__ float sums[1024];
    unsigned t=threadIdx.x,b=blockIdx.x,B=blockDim.x;
    unsigned long long idx=(unsigned long long)b*B+t;
    s[t]=unpack(low,idx,bits); __syncthreads();
    for(unsigned e=offsets[b]+t;e<offsets[b+1];e+=B) {
        unsigned ex=exceptions[e];s[ex&65535]=ex>>16;
    }
    __syncthreads();
    for(unsigned step=1;step<B;step<<=1) {
        unsigned v=t>=step?s[t-step]:0;
        __syncthreads();s[t]+=v;__syncthreads();
    }
    unsigned key=(unsigned)base[b]+s[t];
    unsigned short raw=(key&32768)?(key^32768):((~key)&65535);
    unsigned pos=unpack(coords,idx,coord_bits);
    unsigned col=((unsigned long long)b*B+pos)%cols;
    sums[t]=half_to_float(raw)*x[col];__syncthreads();
    for(unsigned stride=B/2;stride;stride>>=1) {
        if(t<stride)sums[t]+=sums[t+stride];__syncthreads();
    }
    if(t==0)partial[b]=sums[0];
}
extern "C" __global__ void reduce_partial(const float* p,float* y,int rows,int groups) {
    unsigned r=blockIdx.x*blockDim.x+threadIdx.x;
    if(r<(unsigned)rows) {
        float sum=0;for(int j=0;j<groups;j++)sum+=p[r*groups+j];y[r]=sum;
    }
}
extern "C" __global__ void touch(unsigned* p,unsigned n) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n)p[i]=p[i]*1664525u+i+1013904223u;
}
'''

class CUDA:
    def __init__(self):
        self.dll=C.WinDLL('nvcuda.dll')
        self.allocations=[]
        self.pinned=[]
        self.allocated=0
        self.peak_allocated=0
        self.bind('cuInit',[C.c_uint])(0)
        self.bind('cuDeviceGet',[C.POINTER(C.c_int),C.c_int])
        self.bind('cuDevicePrimaryCtxRetain',[C.POINTER(C.c_void_p),C.c_int])
        self.bind('cuCtxSetCurrent',[C.c_void_p])
        self.bind('cuCtxSynchronize',[])
        self.bind('cuMemAlloc_v2',[C.POINTER(C.c_uint64),C.c_size_t])
        self.bind('cuMemFree_v2',[C.c_uint64])
        self.bind('cuMemHostAlloc',[C.POINTER(C.c_void_p),C.c_size_t,C.c_uint])
        self.bind('cuMemFreeHost',[C.c_void_p])
        self.bind('cuMemHostGetDevicePointer_v2',[C.POINTER(C.c_uint64),C.c_void_p,C.c_uint])
        self.bind('cuMemcpyHtoD_v2',[C.c_uint64,C.c_void_p,C.c_size_t])
        self.bind('cuMemcpyHtoDAsync_v2',[C.c_uint64,C.c_void_p,C.c_size_t,C.c_void_p])
        self.bind('cuMemcpyDtoH_v2',[C.c_void_p,C.c_uint64,C.c_size_t])
        self.bind('cuModuleLoadData',[C.POINTER(C.c_void_p),C.c_void_p])
        self.bind('cuModuleGetFunction',[C.POINTER(C.c_void_p),C.c_void_p,C.c_char_p])
        self.bind('cuLaunchKernel',[C.c_void_p,C.c_uint,C.c_uint,C.c_uint,C.c_uint,C.c_uint,C.c_uint,C.c_uint,C.c_void_p,C.POINTER(C.c_void_p),C.c_void_p])
        self.bind('cuEventCreate',[C.POINTER(C.c_void_p),C.c_uint])
        self.bind('cuEventRecord',[C.c_void_p,C.c_void_p])
        self.bind('cuEventSynchronize',[C.c_void_p])
        self.bind('cuEventElapsedTime',[C.POINTER(C.c_float),C.c_void_p,C.c_void_p])
        self.bind('cuEventDestroy_v2',[C.c_void_p])
        dev=C.c_int(); self.cuDeviceGet(C.byref(dev),0)
        self.ctx=C.c_void_p(); self.cuDevicePrimaryCtxRetain(C.byref(self.ctx),dev)
        self.cuCtxSetCurrent(self.ctx)
        self.compile()

    def bind(self,name,args):
        f=getattr(self.dll,name);f.argtypes=args;f.restype=C.c_int
        def checked(*a):
            rc=f(*a)
            if rc: raise RuntimeError(f'{name}: CUDA error {rc}')
            return rc
        setattr(self,name,checked)
        return checked

    def compile(self):
        spec=importlib.util.find_spec('nvidia.cuda_nvrtc')
        folder=Path(next(iter(spec.submodule_search_locations)))/'bin'
        self.dll_path=os.add_dll_directory(str(folder))
        self.builtins=C.WinDLL(str(folder/'nvrtc-builtins64_129.dll'))
        nv=C.WinDLL(str(folder/'nvrtc64_120_0.dll'))
        def bind(name,args):
            f=getattr(nv,name);f.argtypes=args;f.restype=C.c_int;return f
        create=bind('nvrtcCreateProgram',[C.POINTER(C.c_void_p),C.c_char_p,C.c_char_p,C.c_int,C.c_void_p,C.c_void_p])
        comp=bind('nvrtcCompileProgram',[C.c_void_p,C.c_int,C.POINTER(C.c_char_p)])
        logsize=bind('nvrtcGetProgramLogSize',[C.c_void_p,C.POINTER(C.c_size_t)])
        getlog=bind('nvrtcGetProgramLog',[C.c_void_p,C.c_void_p])
        getsize=bind('nvrtcGetPTXSize',[C.c_void_p,C.POINTER(C.c_size_t)])
        getptx=bind('nvrtcGetPTX',[C.c_void_p,C.c_void_p])
        destroy=bind('nvrtcDestroyProgram',[C.POINTER(C.c_void_p)])
        prog=C.c_void_p()
        assert create(C.byref(prog),SOURCE.encode(),b'compression_test.cu',0,None,None)==0
        opts=(C.c_char_p*2)(b'--gpu-architecture=compute_89',b'--std=c++14')
        rc=comp(prog,2,opts)
        n=C.c_size_t();logsize(prog,C.byref(n));log=C.create_string_buffer(n.value);getlog(prog,log)
        if rc: raise RuntimeError(log.value.decode())
        getsize(prog,C.byref(n));ptx=C.create_string_buffer(n.value);assert getptx(prog,ptx)==0
        module=C.c_void_p();self.cuModuleLoadData(C.byref(module),ptx)
        self.functions={}
        for name in ('restore','gemv','fused','reduce_partial','touch'):
            fn=C.c_void_p();self.cuModuleGetFunction(C.byref(fn),module,name.encode());self.functions[name]=fn
        destroy(C.byref(prog))

    def alloc(self,n):
        n=max(n,4)
        if self.allocated+n>512*1024**2: raise RuntimeError('512 MiB experiment memory cap')
        p=C.c_uint64();self.cuMemAlloc_v2(C.byref(p),n)
        self.allocations.append((p,n));self.allocated+=n;self.peak_allocated=max(self.peak_allocated,self.allocated)
        return p

    def free(self,p):
        self.cuMemFree_v2(p)
        for i,(q,n) in enumerate(self.allocations):
            if q.value==p.value:
                self.allocated-=n;self.allocations.pop(i);return

    def upload(self,a):
        a=np.ascontiguousarray(a);p=self.alloc(a.nbytes)
        if a.nbytes:self.cuMemcpyHtoD_v2(p,C.c_void_p(a.ctypes.data),a.nbytes)
        return p

    def pin(self,a,mapped=False):
        p=C.c_void_p();self.cuMemHostAlloc(C.byref(p),a.nbytes,2 if mapped else 0)
        C.memmove(p,a.ctypes.data,a.nbytes);self.pinned.append(p);return p

    def unpin(self,p):
        self.cuMemFreeHost(p);self.pinned.remove(p)

    def read(self,p,dtype,n):
        a=np.empty(n,dtype);self.cuMemcpyDtoH_v2(C.c_void_p(a.ctypes.data),p,a.nbytes);return a

    def launch(self,name,grid,block,args):
        vals=[x if isinstance(x,C.c_uint64) else C.c_int(x) for x in args]
        params=(C.c_void_p*len(vals))(*(C.cast(C.byref(v),C.c_void_p) for v in vals))
        self.cuLaunchKernel(self.functions[name],grid,1,1,block,1,1,0,None,params,None)

    def bench(self,fn,repeats=9,loops=5,prepare=None):
        for _ in range(3):fn()
        self.cuCtxSynchronize()
        start=C.c_void_p();end=C.c_void_p()
        self.cuEventCreate(C.byref(start),0);self.cuEventCreate(C.byref(end),0)
        times=[];walls=[]
        for _ in range(repeats):
            if prepare is not None:
                prepare()
                self.cuCtxSynchronize()
            t=time.perf_counter();self.cuEventRecord(start,None)
            for _ in range(loops):fn()
            self.cuEventRecord(end,None);self.cuEventSynchronize(end)
            ms=C.c_float();self.cuEventElapsedTime(C.byref(ms),start,end)
            times.append(ms.value/loops);walls.append((time.perf_counter()-t)*1000/loops)
        self.cuEventDestroy_v2(start);self.cuEventDestroy_v2(end)
        return {'median_ms':float(np.median(times)),'p10_ms':float(np.percentile(times,10)),
                'p90_ms':float(np.percentile(times,90)),'samples_ms':times,
                'wall_median_ms':float(np.median(walls)),'loops_per_sample':loops}

    def close(self):
        self.cuCtxSynchronize()
        for p in list(self.pinned):self.unpin(p)
        for p,_ in list(self.allocations):self.free(p)

def run():
    raw=np.load(ROOT/'llama_q_fp16_bits.npy')
    n=raw.size;rows=cols=4096
    assert n==rows*cols
    gpu=CUDA()
    print('CUDA kernels compiled; real matrix has',n,'weights',flush=True)
    x=np.random.default_rng(20261226).normal(size=cols).astype(np.float32)
    dw=gpu.upload(raw);dx=gpu.upload(x);dy=gpu.alloc(rows*4)
    dout=gpu.alloc(raw.nbytes)
    pinned_raw=gpu.pin(raw)
    def mv(w):gpu.launch('gemv',rows,256,[w,dx,dy,cols])
    baseline=gpu.bench(lambda:mv(dw))
    reference=gpu.read(dy,np.float32,rows)
    cpu_reference=raw.view(np.float16).reshape(rows,cols)[:16].astype(np.float64)@x.astype(np.float64)
    cpu_error=float(np.max(np.abs(reference[:16]-cpu_reference)))
    assert np.allclose(reference[:16],cpu_reference,rtol=2e-5,atol=2e-5)
    copy_full=lambda:gpu.cuMemcpyHtoDAsync_v2(dout,pinned_raw,raw.nbytes,None)
    full_copy=gpu.bench(copy_full)
    def full_offload():copy_full();mv(dout)
    offload=gpu.bench(full_offload)
    analysis=json.loads((OUT/'compression_analysis.json').read_text())
    sample=next(r for r in analysis['results'] if r['tensor']=='blk.15.attn_q.weight')
    configurations=[]
    for block in (32,64,128,256,512,1024):
        best=min((c for c in sample['candidates'] if c['block']==block),key=lambda c:c['payload_bytes'])
        configurations.append((block,best['delta_bits']))
    results=[]
    for block,bits in configurations:
        codec=encode(raw,block,bits)
        assert np.array_equal(decode(codec),raw)
        payload={k:gpu.upload(codec[k]) for k in ('base','low','exceptions','offsets')}
        dmap=gpu.upload(codec['map']);hmap=gpu.pin(codec['map'])
        def restore():
            gpu.launch('restore',n//block,block,[payload['base'],payload['low'],payload['exceptions'],payload['offsets'],dmap,dout,bits,block.bit_length()-1])
        def copy_map():gpu.cuMemcpyHtoDAsync_v2(dmap,hmap,codec['map'].nbytes,None)
        restore()
        actual=gpu.read(dout,np.uint16,n)
        assert np.array_equal(actual,raw),f'GPU bitwise restoration failed {block}/{bits}'
        mv(dout)
        assert np.array_equal(gpu.read(dy,np.float32,rows),reference)
        def resident():restore();mv(dout)
        def ram():copy_map();restore();mv(dout)
        timing={'map_copy':gpu.bench(copy_map),'restore_only':gpu.bench(restore),
                'resident_map_restore_gemv':gpu.bench(resident),'ram_map_copy_restore_gemv':gpu.bench(ram),
                'baseline_before_after':gpu.bench(lambda:mv(dw),repeats=5)}
        result={'stats':codec['stats'],'gpu_bit_exact':True,'gemv_bit_exact':True,'timing':timing,
                'resident_payload_bytes':sum(codec[k].nbytes for k in ('base','low','exceptions','offsets')),
                'transient_vram_bytes_map_plus_output':codec['map'].nbytes+raw.nbytes,
                'map_pinned_host_bytes':codec['map'].nbytes}
        results.append(result)
        print(json.dumps({'block':block,'bits':bits,'payload_bpw':codec['stats']['payload_bpw'],
                          'map_bpw':codec['stats']['map_bpw'],
                          'copy_ms':timing['map_copy']['median_ms'],'decode_ms':timing['restore_only']['median_ms'],
                          'ram_path_ms':timing['ram_map_copy_restore_gemv']['median_ms'],
                          'baseline_ms':timing['baseline_before_after']['median_ms']}),flush=True)
        for p in payload.values():gpu.free(p)
        gpu.free(dmap);gpu.unpin(hmap)
    result={'gpu':'RTX 4090','reference':'real Llama 3.1 8B blk.15.attn_q, GGUF Q4_K dequantized then FP16',
            'shape':[rows,cols],'n':n,'reference_fp16_bytes':raw.nbytes,
            'baseline_gemv':baseline,'fp16_copy_from_pinned_ram':full_copy,
            'fp16_offload_copy_gemv':offload,'cpu_reference_max_absolute_error':cpu_error,
            'prototype_allocated_vram_peak_bytes':gpu.peak_allocated,
            'method':'CUDA Driver API and NVRTC; same simple FP16 GEMV for all paths, no cuBLAS; serialized map H2D + restoration + GEMV; pinned RAM; 9 samples x 5 iterations.',
            'limitations':['Concurrent external GPU workload; timings are indicative.','No full-model integration or token-generation benchmark.','No inter-layer copy/compute overlap in this implementation.','Input FP16 is derived from already-quantized GGUF; does not recover original unquantized model.'],
            'results':results}
    (OUT/'gpu_benchmark.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    gpu.close()
    print('Saved gpu_benchmark.json',flush=True)

if __name__=='__main__':run()
