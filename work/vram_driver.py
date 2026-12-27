"""Owned CUDA buffers, CUDA-driver kernels and cuBLAS; no CUDA PyTorch required."""
import ctypes as C,os,time
from pathlib import Path
import numpy as np
from recovery_cuda import DLL_DIR
ROOT=Path(__file__).resolve().parent
P=C.c_void_p;I=C.c_int;U=C.c_uint;S=C.c_size_t

class GPU:
 def __init__(self):
  self.directory=os.add_dll_directory(str(DLL_DIR));self.rt=C.CDLL(str(DLL_DIR/'cudart64_12.dll'));self.blas=C.CDLL(str(DLL_DIR/'cublas64_12.dll'));self.driver=C.WinDLL('nvcuda.dll')
  self.rt.cudaMalloc.argtypes=[C.POINTER(P),S];self.rt.cudaFree.argtypes=[P];self.rt.cudaMemcpy.argtypes=[P,P,S,I];self.rt.cudaMemGetInfo.argtypes=[C.POINTER(S),C.POINTER(S)]
  self.rt.cudaMemset.argtypes=[P,I,S]
  self.rt.cudaEventCreate.argtypes=[C.POINTER(P)];self.rt.cudaEventRecord.argtypes=[P,P];self.rt.cudaEventElapsedTime.argtypes=[C.POINTER(C.c_float),P,P]
  self.rt.cudaEventSynchronize.argtypes=[P];self.rt.cudaEventDestroy.argtypes=[P]
  self.blas.cublasCreate_v2.argtypes=[C.POINTER(P)];self.blas.cublasDestroy_v2.argtypes=[P];self.blas.cublasGemmEx.argtypes=[P,I,I,I,I,I,P,P,I,I,P,I,I,P,P,I,I,I,I]
  self.driver.cuModuleLoadData.argtypes=[C.POINTER(P),P];self.driver.cuModuleGetFunction.argtypes=[C.POINTER(P),P,C.c_char_p];self.driver.cuModuleUnload.argtypes=[P]
  self.driver.cuLaunchKernel.argtypes=[P,U,U,U,U,U,U,U,P,C.POINTER(P),P]
  self.check(self.rt.cudaFree(None),'initialize');self.before=self.info();self.handle=P();self.check(self.blas.cublasCreate_v2(C.byref(self.handle)),'cublasCreate')
  self.module=P();data=C.create_string_buffer((ROOT/'vram_gpu.cubin').read_bytes());self.check(self.driver.cuModuleLoadData(C.byref(self.module),data),'module')
  self.functions={};self.allocations={};self.live=0;self.peak=0;self.uploaded=0;self.downloaded=0
 def check(self,x,where):
  if x:raise RuntimeError(f'{where}: CUDA status {x}')
 def info(self):
  free=S();total=S();self.check(self.rt.cudaMemGetInfo(C.byref(free),C.byref(total)),'memory');return dict(free=free.value,total=total.value,used=total.value-free.value)
 def malloc(self,n,label):
  p=P();self.check(self.rt.cudaMalloc(C.byref(p),max(n,1)),'allocate '+label);self.allocations[p.value]=(n,label);self.live+=n;self.peak=max(self.peak,self.live);return p.value
 def free(self,p):
  if p in self.allocations:self.check(self.rt.cudaFree(P(p)),'free');self.live-=self.allocations.pop(p)[0]
 def upload(self,a,label,dest=None):
  a=np.ascontiguousarray(a);p=dest if dest is not None else self.malloc(a.nbytes,label)
  self.check(self.rt.cudaMemcpy(P(p),P(a.ctypes.data),a.nbytes,1),'H2D');self.uploaded+=a.nbytes;return p
 def read(self,p,shape,dtype=np.float32):
  a=np.empty(shape,dtype);self.check(self.rt.cudaMemcpy(P(a.ctypes.data),P(p),a.nbytes,2),'D2H');self.downloaded+=a.nbytes;return a
 def sync(self):self.check(self.rt.cudaDeviceSynchronize(),'sync')
 def zero(self,p,n):self.check(self.rt.cudaMemset(P(p),0,n),'memset')
 def snapshot(self):
  self.sync();r=dict(cuda=self.info(),owned_live=self.live,owned_peak=self.peak,uploaded=self.uploaded,downloaded=self.downloaded)
  memory=C.CDLL(str(ROOT/'vram_memory.dll'));memory.memory_info.argtypes=[P];a=np.empty(6,np.uint64);status=memory.memory_info(P(a.ctypes.data))
  r['dxgi_status']=status
  if status==0:r['dxgi']=dict(zip(['local_used','local_budget','local_reservable','nonlocal_used','nonlocal_budget','nonlocal_reservable'],map(int,a)))
  groups={}
  for n,label in self.allocations.values():groups[label]=groups.get(label,0)+n
  r['allocation_categories']=groups;return r
 def launch(self,name,grid,block,*args):
  if name not in self.functions:
   f=P();self.check(self.driver.cuModuleGetFunction(C.byref(f),self.module,name.encode()),'function '+name);self.functions[name]=f
  vals=[x if isinstance(x,C._SimpleCData) else P(x) for x in args]
  params=(P*len(vals))(*[C.cast(C.byref(x),P) for x in vals])
  if isinstance(grid,int):grid=(grid,1,1)
  self.check(self.driver.cuLaunchKernel(self.functions[name],*grid,block,1,1,0,getattr(self,'stream',None),params,None),'launch '+name)
 def gemm(self,w,x,y,n,k,m=1,beta=0.):
  a=C.c_float(1.);b=C.c_float(beta)
  self.check(self.blas.cublasGemmEx(self.handle,1,0,n,m,k,C.byref(a),P(w),2,k,P(x),2,k,C.byref(b),P(y),0,n,68,-1),'gemm')
 def event(self):
  p=P();self.check(self.rt.cudaEventCreate(C.byref(p)),'event');return p
 def elapsed(self,a,b):
  self.check(self.rt.cudaEventSynchronize(b),'event sync');v=C.c_float();self.check(self.rt.cudaEventElapsedTime(C.byref(v),a,b),'elapsed');return v.value/1000
 def close(self):
  self.sync()
  for p in list(self.allocations):self.free(p)
  self.blas.cublasDestroy_v2(self.handle);self.driver.cuModuleUnload(self.module);self.directory.close()
