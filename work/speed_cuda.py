"""Optimized experimental kernels and CUDA stream helpers."""
import ctypes as C
from pathlib import Path
import importlib.util,os,time
import numpy as np
import cuda_microbench as cm

EXTRA=r'''
__device__ unsigned unpack_word(const unsigned char* p,unsigned long long i,int bits) {
    if(!bits)return 0;
    unsigned long long bit=i*bits;
    const unsigned* words=(const unsigned*)p;
    unsigned shift=bit&31,lo=words[bit>>5],hi=words[(bit>>5)+1];
    return ((lo>>shift)|(shift?(hi<<(32-shift)):0))&((1u<<bits)-1);
}
__device__ unsigned scan_fast(unsigned v,unsigned* totals) {
    unsigned lane=threadIdx.x&31,warp=threadIdx.x>>5;
    for(unsigned d=1;d<32;d<<=1){unsigned q=__shfl_up_sync(0xffffffff,v,d);if(lane>=d)v+=q;}
    if(lane==31)totals[warp]=v;
    __syncthreads();
    if(warp==0){
        unsigned s=lane<(blockDim.x>>5)?totals[lane]:0;
        for(unsigned d=1;d<32;d<<=1){unsigned q=__shfl_up_sync(0xffffffff,s,d);if(lane>=d)s+=q;}
        totals[lane]=s;
    }
    __syncthreads();
    return v+(warp?totals[warp-1]:0);
}
__device__ float sum_fast(float v,float* totals) {
    unsigned lane=threadIdx.x&31,warp=threadIdx.x>>5;
    for(unsigned d=16;d;d>>=1)v+=__shfl_down_sync(0xffffffff,v,d);
    if(lane==0)totals[warp]=v;
    __syncthreads();
    float result=0;
    if(warp==0){
        result=lane<(blockDim.x>>5)?totals[lane]:0;
        for(unsigned d=16;d;d>>=1)result+=__shfl_down_sync(0xffffffff,result,d);
    }
    __syncthreads();
    return result;
}
extern "C" __global__ void dense_fast(const unsigned short* w,const float* x,float* y,int cols,int rows,int batch) {
    __shared__ float totals[32];
    unsigned row=blockIdx.x,t=threadIdx.x;
    float acc[16];for(int j=0;j<batch;j++)acc[j]=0;
    for(unsigned col=t;col<(unsigned)cols;col+=blockDim.x){
        float value=half_to_float(w[(unsigned long long)row*cols+col]);
        for(int j=0;j<batch;j++)acc[j]=fmaf(value,x[j*cols+col],acc[j]);
    }
    for(int j=0;j<batch;j++){
        float sum=sum_fast(acc[j],totals);if(t==0)y[j*rows+row]=sum;
    }
}
extern "C" __global__ void fast_chunk(const unsigned short* base,const unsigned char* low,
    const unsigned* exceptions,const unsigned* offsets,const unsigned char* coords,
    const float* x,float* partial,int bits,int coord_bits,int cols,int batch,int nb_total,
    int start_block,int map_origin) {
    __shared__ unsigned s[1024],wt[32];
    __shared__ float sums[32];
    unsigned t=threadIdx.x,B=blockDim.x,b=blockIdx.x+start_block;
    unsigned long long idx=(unsigned long long)b*B+t;
    s[t]=unpack_word(low,idx,bits);__syncthreads();
    for(unsigned e=offsets[b]+t;e<offsets[b+1];e+=B){unsigned ex=exceptions[e];s[ex&65535]=ex>>16;}
    __syncthreads();
    unsigned key=scan_fast(s[t],wt)+base[b];
    unsigned short raw=(key&32768)?(key^32768):((~key)&65535);
    unsigned pos=unpack_word(coords,idx-map_origin,coord_bits);
    unsigned col=((unsigned long long)b*B+pos)%cols;
    float value=half_to_float(raw);
    for(int j=0;j<batch;j++){
        float sum=sum_fast(value*x[j*cols+col],sums);
        if(t==0)partial[(unsigned long long)j*nb_total+b]=sum;
    }
}
extern "C" __global__ void fast_restore(const unsigned short* base,const unsigned char* low,
    const unsigned* exceptions,const unsigned* offsets,const unsigned char* coords,
    unsigned short* output,int bits,int coord_bits) {
    __shared__ unsigned s[1024],wt[32];
    unsigned t=threadIdx.x,B=blockDim.x,b=blockIdx.x;
    unsigned long long idx=(unsigned long long)b*B+t;
    s[t]=unpack_word(low,idx,bits);__syncthreads();
    for(unsigned e=offsets[b]+t;e<offsets[b+1];e+=B){unsigned ex=exceptions[e];s[ex&65535]=ex>>16;}
    __syncthreads();
    unsigned key=scan_fast(s[t],wt)+base[b];
    unsigned short raw=(key&32768)?(key^32768):((~key)&65535);
    unsigned pos=unpack_word(coords,idx,coord_bits);
    output[(unsigned long long)b*B+pos]=raw;
}
extern "C" __global__ void reduce_multi(const float* partial,float* y,int rows,int groups,int batch) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<(unsigned)(rows*batch)){
        float sum=0;for(int j=0;j<groups;j++)sum+=partial[(unsigned long long)i*groups+j];y[i]=sum;
    }
}
extern "C" __global__ void dictionary_gemv(const unsigned char* codes,const unsigned short* values,
    const unsigned* offsets,const float* x,float* y,int bits,int group,int cols,int rows,int batch) {
    __shared__ float totals[32];
    unsigned row=blockIdx.x,t=threadIdx.x;
    float acc[16];for(int j=0;j<batch;j++)acc[j]=0;
    for(unsigned col=t;col<(unsigned)cols;col+=blockDim.x){
        unsigned long long i=(unsigned long long)row*cols+col;
        unsigned code=unpack_word(codes,i,bits);
        float w=half_to_float(values[offsets[i/group]+code]);
        for(int j=0;j<batch;j++)acc[j]=fmaf(w,x[j*cols+col],acc[j]);
    }
    for(int j=0;j<batch;j++){float sum=sum_fast(acc[j],totals);if(t==0)y[j*rows+row]=sum;}
}
extern "C" __global__ void dictionary_restore(const unsigned char* codes,const unsigned short* values,
    const unsigned* offsets,unsigned short* output,int bits,int group,int n) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<(unsigned)n)output[i]=values[offsets[i/group]+unpack_word(codes,i,bits)];
}
extern "C" __global__ void anchor_gemv(const unsigned char* codes,const unsigned short* bases,
    const float* x,float* y,int bits,int low_bits,int cols,int rows,int batch) {
    __shared__ float totals[32];
    unsigned row=blockIdx.x,t=threadIdx.x;
    float acc[16];for(int j=0;j<batch;j++)acc[j]=0;
    for(unsigned col=t;col<(unsigned)cols;col+=blockDim.x){
        unsigned code=unpack_word(codes,(unsigned long long)row*cols+col,bits);
        unsigned key=bases[code>>low_bits]+(code&((1u<<low_bits)-1));
        unsigned short raw=(key&32768)?(key^32768):((~key)&65535);
        float w=half_to_float(raw);
        for(int j=0;j<batch;j++)acc[j]=fmaf(w,x[j*cols+col],acc[j]);
    }
    for(int j=0;j<batch;j++){float sum=sum_fast(acc[j],totals);if(t==0)y[j*rows+row]=sum;}
}
extern "C" __global__ void anchor_restore(const unsigned char* codes,const unsigned short* bases,
    unsigned short* output,int bits,int low_bits,int n) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<(unsigned)n){unsigned code=unpack_word(codes,i,bits);unsigned key=bases[code>>low_bits]+(code&((1u<<low_bits)-1));
        output[i]=(key&32768)?(key^32768):((~key)&65535);}
}
'''

class GPU(cm.CUDA):
    def compile(self):
        original=cm.SOURCE
        try:
            cm.SOURCE=original+EXTRA
            super().compile()
        finally:cm.SOURCE=original
        self.bind('cuFuncGetModule',[C.POINTER(C.c_void_p),C.c_void_p])
        module=C.c_void_p();self.cuFuncGetModule(C.byref(module),self.functions['gemv'])
        for name in ('dense_fast','fast_chunk','fast_restore','reduce_multi','dictionary_gemv','dictionary_restore','anchor_gemv','anchor_restore'):
            fn=C.c_void_p();self.cuModuleGetFunction(C.byref(fn),module,name.encode());self.functions[name]=fn
        self.bind('cuStreamCreate',[C.POINTER(C.c_void_p),C.c_uint])
        self.bind('cuStreamDestroy_v2',[C.c_void_p])
        self.bind('cuStreamWaitEvent',[C.c_void_p,C.c_void_p,C.c_uint])
        self.bind('cuStreamBeginCapture',[C.c_void_p,C.c_int])
        self.bind('cuStreamEndCapture',[C.c_void_p,C.POINTER(C.c_void_p)])
        self.bind('cuGraphInstantiateWithFlags',[C.POINTER(C.c_void_p),C.c_void_p,C.c_uint64])
        self.bind('cuGraphLaunch',[C.c_void_p,C.c_void_p])
        self.bind('cuGraphDestroy',[C.c_void_p])
        self.bind('cuGraphExecDestroy',[C.c_void_p])
        self.streams=[];self.events=[];self.graphs=[]

    def launch_on(self,name,grid,block,args,stream=None):
        vals=[x if isinstance(x,C.c_uint64) else C.c_int(x) for x in args]
        params=(C.c_void_p*len(vals))(*(C.cast(C.byref(v),C.c_void_p) for v in vals))
        self.cuLaunchKernel(self.functions[name],grid,1,1,block,1,1,0,stream,params,None)

    def stream(self):
        s=C.c_void_p();self.cuStreamCreate(C.byref(s),1);self.streams.append(s);return s

    def event(self):
        e=C.c_void_p();self.cuEventCreate(C.byref(e),0);self.events.append(e);return e

    def mapped(self,array):
        h=self.pin(array,mapped=True);p=C.c_uint64();self.cuMemHostGetDevicePointer_v2(C.byref(p),h,0);return h,p

    def capture(self,stream,enqueue):
        self.cuCtxSynchronize();self.cuStreamBeginCapture(stream,0)
        enqueue()
        graph=C.c_void_p();self.cuStreamEndCapture(stream,C.byref(graph))
        executable=C.c_void_p();self.cuGraphInstantiateWithFlags(C.byref(executable),graph,0)
        self.graphs.append((graph,executable))
        return executable

    def measure_modes(self,functions,prepare,repeats=13):
        data={k:[] for k in functions}
        for f in functions.values():f()
        self.cuCtxSynchronize()
        for rep in range(repeats):
            keys=list(functions);keys=keys[rep%len(keys):]+keys[:rep%len(keys)]
            for key in keys:
                data[key].append(self.bench(functions[key],repeats=1,loops=1,prepare=prepare)['median_ms'])
        return {k:{'median_ms':float(np.median(v)),'p10_ms':float(np.percentile(v,10)),
                   'p90_ms':float(np.percentile(v,90)),'samples_ms':v} for k,v in data.items()}

    def close(self):
        self.cuCtxSynchronize()
        for graph,executable in self.graphs:
            self.cuGraphExecDestroy(executable);self.cuGraphDestroy(graph)
        super().close()
        for e in self.events:self.cuEventDestroy_v2(e)
        for s in self.streams:self.cuStreamDestroy_v2(s)

class BLAS:
    def __init__(self,gpu):
        folder=Path(next(iter(importlib.util.find_spec('nvidia.cublas').submodule_search_locations)))/'bin'
        self.directory=os.add_dll_directory(str(folder))
        self.dll=C.WinDLL(str(folder/'cublas64_12.dll'))
        self.handle=C.c_void_p()
        self.create=self.bind('cublasCreate_v2',[C.POINTER(C.c_void_p)])
        self.destroy=self.bind('cublasDestroy_v2',[C.c_void_p])
        self.gemm=self.bind('cublasGemmEx',[C.c_void_p,C.c_int,C.c_int,C.c_int,C.c_int,C.c_int,
            C.c_void_p,C.c_void_p,C.c_int,C.c_int,C.c_void_p,C.c_int,C.c_int,
            C.c_void_p,C.c_void_p,C.c_int,C.c_int,C.c_int,C.c_int])
        self.create(C.byref(self.handle));self.alpha=C.c_float(1);self.beta=C.c_float(0)

    def bind(self,name,args):
        f=getattr(self.dll,name);f.argtypes=args;f.restype=C.c_int
        def call(*a):
            rc=f(*a)
            if rc:raise RuntimeError(f'{name}: {rc}')
        return call

    def run(self,w,x_half,y,rows,cols,batch):
        # W is row-major, interpreted as column-major W^T, then transposed.
        self.gemm(self.handle,1,0,rows,batch,cols,C.byref(self.alpha),C.c_void_p(w.value),2,cols,
                  C.c_void_p(x_half.value),2,cols,C.byref(self.beta),C.c_void_p(y.value),0,rows,68,-1)

    def close(self):self.destroy(self.handle)
