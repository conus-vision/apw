"""Frozen FP16 linear layers on installed cuBLAS, with CPU PyTorch autograd.

No CUDA PyTorch installation is needed. Weight gradients are deliberately absent;
input gradients propagate through the frozen matrix to train ordinary CPU LoRA.
All device buffers are owned by this process and released explicitly.
"""
import os,ctypes as C,time,json
from pathlib import Path
import numpy as np
import torch

DLL_DIR=Path.home()/'AppData/Local/Programs/Ollama/lib/ollama/cuda_v12'

class Engine:
    def __init__(self,cache_bytes=6*1024**3):
        self.directory=os.add_dll_directory(str(DLL_DIR))
        self.rt=C.CDLL(str(DLL_DIR/'cudart64_12.dll'))
        self.blas=C.CDLL(str(DLL_DIR/'cublas64_12.dll'))
        P=C.c_void_p;I=C.c_int;S=C.c_size_t
        self.rt.cudaMalloc.argtypes=[C.POINTER(P),S]
        self.rt.cudaFree.argtypes=[P]
        self.rt.cudaMemcpy.argtypes=[P,P,S,I]
        self.rt.cudaMemGetInfo.argtypes=[C.POINTER(S),C.POINTER(S)]
        self.rt.cudaGetErrorString.argtypes=[I];self.rt.cudaGetErrorString.restype=C.c_char_p
        self.blas.cublasCreate_v2.argtypes=[C.POINTER(P)]
        self.blas.cublasDestroy_v2.argtypes=[P]
        self.blas.cublasGemmEx.argtypes=[P,I,I,I,I,I,P,P,I,I,P,I,I,P,P,I,I,I,I]
        self.handle=P();self.check(self.blas.cublasCreate_v2(C.byref(self.handle)),'cublasCreate')
        self.cache_bytes=cache_bytes;self.cached=0;self.weights=[];self.buffers={};self.calls=0;self.uploaded=0
    def check(self,status,where):
        if status:raise RuntimeError(f'{where}: {status}')
    def allocate(self,n):
        p=C.c_void_p();self.check(self.rt.cudaMalloc(C.byref(p),n),'cudaMalloc');return p
    def buffer(self,name,n):
        old=self.buffers.get(name)
        if old is None or old[1]<n:
            if old:self.check(self.rt.cudaFree(old[0]),'cudaFree')
            self.buffers[name]=(self.allocate(n),n)
        return self.buffers[name][0]
    def upload(self,a,dest):
        assert a.flags.c_contiguous
        self.check(self.rt.cudaMemcpy(dest,C.c_void_p(a.ctypes.data),a.nbytes,1),'H2D');self.uploaded+=a.nbytes
    def weight(self,a,name='',cache=True):
        w=Weight(self,np.asarray(a,dtype=np.float16,order='C'),name)
        if cache and self.cached+w.data.nbytes<=self.cache_bytes:
            w.device=self.allocate(w.data.nbytes);self.upload(w.data,w.device);self.cached+=w.data.nbytes
            w.data=None
        self.weights.append(w);return w
    def linear(self,w,x,backward=False):
        factor=1.
        if backward:
            amplitude=float(np.max(np.abs(x)))
            if amplitude and amplitude<1:factor=2.**min(30,int(np.floor(-np.log2(amplitude))))
        x=np.ascontiguousarray(x*factor if factor!=1 else x,dtype=np.float16);n,k=w.shape;m=len(x)
        assert x.shape[1]==(n if backward else k)
        wp=w.device
        if wp is None:
            wp=self.buffer('weight',w.data.nbytes);self.upload(w.data,wp)
        xp=self.buffer('input',x.nbytes);self.upload(x,xp)
        out=np.empty((m,k if backward else n),dtype=np.float32)
        yp=self.buffer('output',out.nbytes)
        alpha=C.c_float(1.);beta=C.c_float(0.)
        # Row-major output is viewed as a transposed column-major matrix.
        rows=k if backward else n;inner=n if backward else k
        status=self.blas.cublasGemmEx(self.handle,0 if backward else 1,0,rows,m,inner,
          C.byref(alpha),wp,2,k,xp,2,inner,C.byref(beta),yp,0,rows,68,-1)
        self.check(status,'cublasGemmEx')
        self.check(self.rt.cudaMemcpy(C.c_void_p(out.ctypes.data),yp,out.nbytes,2),'D2H');self.calls+=1
        if factor!=1:out/=factor
        return out
    def close(self):
        for w in self.weights:
            if w.device:self.rt.cudaFree(w.device);w.device=None
        for p,n in self.buffers.values():self.rt.cudaFree(p)
        self.buffers.clear()
        if self.handle:self.blas.cublasDestroy_v2(self.handle);self.handle=None
        self.directory.close()

class Weight:
    def __init__(self,engine,data,name):self.engine=engine;self.data=data;self.name=name;self.device=None;self.shape=data.shape

class FrozenLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,w):
        ctx.w=w;ctx.shape=x.shape
        a=x.detach().reshape(-1,x.shape[-1]).numpy()
        out=w.engine.linear(w,a)
        return torch.from_numpy(out).reshape(*x.shape[:-1],w.shape[0])
    @staticmethod
    def backward(ctx,grad):
        if not ctx.needs_input_grad[0]:return None,None
        out=ctx.w.engine.linear(ctx.w,grad.detach().reshape(-1,grad.shape[-1]).numpy(),True)
        return torch.from_numpy(out).reshape(ctx.shape),None

def linear(x,w):return FrozenLinear.apply(x,w)

def self_test():
    torch.set_num_threads(4);rng=np.random.default_rng(173)
    engine=Engine(cache_bytes=1000000);rows=[]
    try:
        for m,n,k,cache in [(3,7,5,True),(128,256,512,False),(64,4096,4096,True)]:
            weight=(rng.standard_normal((n,k))/np.sqrt(k)).astype(np.float16)
            x=rng.standard_normal((m,k)).astype(np.float16).astype(np.float32)
            g=rng.standard_normal((m,n)).astype(np.float16).astype(np.float32)
            w=engine.weight(weight,cache=cache);t=torch.tensor(x,requires_grad=True)
            start=time.perf_counter();y=linear(t,w);y.backward(torch.from_numpy(g))
            expected=x@weight.astype(np.float32).T;dx=g@weight.astype(np.float32)
            err=float(np.max(np.abs(y.detach().numpy()-expected)));ge=float(np.max(np.abs(t.grad.numpy()-dx)))
            assert np.allclose(y.detach().numpy(),expected,atol=2e-5,rtol=2e-4),(err,m,n,k)
            assert np.allclose(t.grad.numpy(),dx,atol=2e-5,rtol=2e-4),(ge,m,n,k)
            rows.append(dict(shape=[m,n,k],forward_max_abs=err,backward_max_abs=ge,seconds=time.perf_counter()-start))
        result=dict(passed=True,rows=rows,scope='FP16 inputs/weights, FP32 accumulation; validates frozen-linear input gradients, not an entire training run.')
        (Path(__file__).resolve().parent.parent/'outputs/recovery_cuda_test.json').write_text(json.dumps(result,indent=2))
        print(json.dumps(result),flush=True)
    finally:engine.close()

if __name__=='__main__':self_test()
