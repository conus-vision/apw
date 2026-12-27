#include <cuda_fp16.h>
#include <stdint.h>
#include <math.h>
struct Page {uint64_t input;uint32_t output;uint16_t size;uint16_t context;};
extern "C" __global__ void ans_decode(const unsigned char* input,const Page* pages,const uint32_t* table,unsigned char* output,int npages){
 unsigned warp=(blockIdx.x*blockDim.x+threadIdx.x)/32,lane=threadIdx.x&31;if(warp>=npages)return;
 Page p=pages[warp];const unsigned char* src=input+p.input;
 if(p.context==65535){for(unsigned j=lane;j<p.size;j+=32)output[p.output+j]=src[j];return;}
 unsigned off=src[2*lane]|(src[2*lane+1]<<8);const unsigned char* ptr=src+off;
 uint32_t x=ptr[0]|ptr[1]<<8|ptr[2]<<16|ptr[3]<<24;ptr+=4;
 for(unsigned j=lane;j<p.size;j+=32){
  uint32_t slot=x&4095,v=table[(unsigned)p.context*4096+slot];
  output[p.output+j]=v&255;unsigned f=(v>>8)&4095,start=v>>20;
  x=f*(x>>12)+slot-start;while(x<(1u<<23)){x=(x<<8)|*ptr++;}
 }
}
struct Spec {uint32_t counts[4];uint32_t offsets[4];uint32_t groups;int kind;uint32_t group_start;uint32_t patch_n;};
struct Patch {uint64_t ptr;uint32_t begin;uint32_t end;};
struct Bytes {
 const unsigned char* p;unsigned count,index;bool planar;
 __device__ unsigned get(unsigned b)const{return p[planar?b*count+index:index*count+b];}
 __device__ float h(unsigned b)const {unsigned short v=get(b)|(get(b+1)<<8);return __half2float(__ushort_as_half(v));}
};
__device__ float val(Bytes a,unsigned kind,unsigned j){
 if(kind==0){unsigned pow=1;for(unsigned k=0;k<j%5;k++)pow*=3;int q=(a.get(4+j/5)/pow)%3-1;return a.h((j/128)*2)*q;}
 if(kind==1){unsigned sc=a.get(j/16);unsigned q=(a.get(16+(j/128)*32+(j&31))>>((j/32%4)*2))&3;
  return (a.h(80)*(sc&15))*q-a.h(82)*(sc>>4);}
 if(kind==2){unsigned z=j/16;int sc=((a.get(96+z%8)>>(z/8*4))&15)|(((a.get(104+z%4)>>(z/4*2))&3)<<4);sc-=32;
  int q=(a.get(32+(j/128)*32+(j&31))>>((j/32%4)*2))&3;q-=(((a.get(j&31)>>(j/32))&1)^1)*4;
  return (a.h(108)*sc)*q;}
 if(kind==3){unsigned z=j/32,sc,mi;
  if(z<4){sc=a.get(4+z)&63;mi=a.get(8+z)&63;}
  else{sc=(a.get(8+z)&15)|((a.get(z)>>6)<<4);mi=(a.get(8+z)>>4)|((a.get(4+z)>>6)<<4);}
  unsigned q=(a.get(16+(j/64)*32+(j&31))>>((j/32%2)*4))&15;
  return (a.h(0)*sc)*q-a.h(2)*mi;}
 // Q6_K
 unsigned lo=(a.get((j/128)*64+(j%64))>>((j/64%2)*4))&15;
 unsigned hi=(a.get(128+(j/128)*32+(j&31))>>((j/32%4)*2))&3;
 int sc=(signed char)a.get(192+j/16);return (a.h(208)*sc)*(int((lo|(hi<<4)))-32);
}
__device__ float weight(const unsigned char* raw,const uint64_t* maps,const uint32_t* ranks,Spec s,const Patch* patches,unsigned g,unsigned j,int planar){
 unsigned kind=s.kind,idx=g;Bytes a;
 if(s.kind<0){uint64_t word=maps[g/32];kind=(word>>(2*(g&31)))&3;
  uint64_t eq=~(word^(0x5555555555555555ull*kind));eq=eq&(eq>>1)&0x5555555555555555ull;
  uint64_t mask=(g&31)?((1ull<<(2*(g&31)))-1):0;idx=ranks[(g/32)*4+kind]+__popcll(eq&mask);
 }
 unsigned widths[5]={56,84,110,144,210};
 a={raw+s.offsets[kind<4?kind:0],planar?s.counts[kind<4?kind:0]:widths[kind],idx,(bool)planar};
 for(unsigned p=0;p<s.patch_n;p++){Patch patch=patches[p];unsigned glob=g+s.group_start;
  if(glob>=patch.begin&&glob<patch.end){a={(const unsigned char*)patch.ptr,144,glob-patch.begin,false};kind=3;break;}}
 return val(a,kind,j);
}
extern "C" __global__ void dequant(const unsigned char* raw,const uint64_t* maps,const uint32_t* ranks,const Spec* spec,const Patch* patches,half* out,int planar){
 unsigned i=blockIdx.x*blockDim.x+threadIdx.x,g=i>>8,j=i&255;Spec s=*spec;if(g>=s.groups)return;
 out[i]=__float2half_rn(weight(raw,maps,ranks,s,patches,g,j,planar));
}
extern "C" __global__ void unplane(const unsigned char* in,unsigned char* out,const Spec* spec){
 __shared__ unsigned char tile[224][129];Spec s=*spec;unsigned kind=s.kind<0?blockIdx.z:s.kind;
 if(s.kind>=0&&blockIdx.z)return;unsigned at=kind<4?kind:0,n=s.counts[at];unsigned widths[5]={56,84,110,144,210},w=widths[kind];
 unsigned gb=blockIdx.x*128;if(gb>=n)return;
 for(unsigned i=threadIdx.x;i<w*128;i+=256){unsigned b=i/128,g=i%128;if(gb+g<n)tile[b][g]=in[s.offsets[at]+b*n+gb+g];}__syncthreads();
 for(unsigned i=threadIdx.x;i<w*128;i+=256){unsigned g=i/w,b=i%w;if(gb+g<n)out[s.offsets[at]+(gb+g)*w+b]=tile[b][g];}
}
extern "C" __global__ void gemv_native(const unsigned char* raw,const uint64_t* maps,const uint32_t* ranks,const Spec* spec,const Patch* patches,const half* x,float* y,int k,int rows){
 unsigned row=blockIdx.x*8+threadIdx.x/32,t=threadIdx.x&31;if(row>=rows)return;Spec s=*spec;float sum=0;
 for(unsigned col=t;col<k;col+=32){unsigned i=row*k+col;float w=__half2float(__float2half_rn(weight(raw,maps,ranks,s,patches,i>>8,i&255,0)));
  sum+=w*__half2float(x[col]);}
 for(unsigned d=16;d;d>>=1)sum+=__shfl_down_sync(0xffffffff,sum,d);if(!t)y[row]=sum;
}
extern "C" __global__ void embed(const unsigned char* raw,float* out,unsigned token,unsigned width,unsigned kind,unsigned stride){
 unsigned j=blockIdx.x*blockDim.x+threadIdx.x;if(j>=width)return;unsigned g=(token*width+j)/256;
 Bytes a={raw,stride,g,false};out[j]=val(a,kind,j&255);
}
extern "C" __global__ void tohalf(const float* a,half* b,int n){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)b[i]=__float2half_rn(a[i]);}
extern "C" __global__ void argmax(const float* a,int* out,int n){
 __shared__ float v[256];__shared__ int ix[256];unsigned t=threadIdx.x;float best=-INFINITY;int at=0;
 for(unsigned i=t;i<n;i+=256)if(a[i]>best){best=a[i];at=i;}v[t]=best;ix[t]=at;__syncthreads();
 for(unsigned d=128;d;d>>=1){if(t<d&&(v[t+d]>v[t]||(v[t+d]==v[t]&&ix[t+d]<ix[t]))){v[t]=v[t+d];ix[t]=ix[t+d];}__syncthreads();}if(!t)*out=ix[0];
}
extern "C" __global__ void add(float* a,const float* b,int n){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)a[i]+=b[i];}
extern "C" __global__ void silumul(float* gate,const float* up,int n){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)gate[i]=gate[i]/(1.f+expf(-gate[i]))*up[i];}
extern "C" __global__ void rms(const float* a,const float* weight,float* out,int n){
 __shared__ float ss[256];unsigned t=threadIdx.x;float sum=0;
 for(unsigned i=t;i<n;i+=256)sum+=a[i]*a[i];ss[t]=sum;__syncthreads();
 for(unsigned d=128;d;d>>=1){if(t<d)ss[t]+=ss[t+d];__syncthreads();}
 float inv=rsqrtf(ss[0]/n+1.e-5f);for(unsigned i=t;i<n;i+=256)out[i]=a[i]*inv*weight[i];
}
extern "C" __global__ void rope_cache(float* q,const float* k,const float* v,const float* inv,float* kc,float* vc,int pos,int ctx,int layer){
 unsigned i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=2048)return;
 unsigned j=i%64;float angle=pos*inv[j],c=cosf(angle),s=sinf(angle),a=q[2*i],b=q[2*i+1];
 q[2*i]=a*c-b*s;q[2*i+1]=b*c+a*s;
 if(i<512){unsigned h=i/64;unsigned at=((layer*ctx+pos)*8+h)*128+2*j;float u=k[2*i],w=k[2*i+1];
 kc[at]=u*c-w*s;kc[at+1]=w*c+u*s;vc[at]=v[2*i];vc[at+1]=v[2*i+1];}
}
extern "C" __global__ void att_scores(const float* q,const float* kc,float* scores,int pos,int ctx,int layer){
 __shared__ float ss[128];unsigned h=blockIdx.x,t=blockIdx.y,d=threadIdx.x;
 ss[d]=q[h*128+d]*kc[((layer*ctx+t)*8+h/4)*128+d];__syncthreads();
 for(unsigned k=64;k;k>>=1){if(d<k)ss[d]+=ss[d+k];__syncthreads();}
 if(!d)scores[h*ctx+t]=ss[0]*0.08838834764831844f;
}
extern "C" __global__ void att_values(const float* scores,const float* vc,float* out,int pos,int ctx,int layer){
 __shared__ float ss[256];__shared__ float prob[2048];unsigned h=blockIdx.x,t=threadIdx.x;float best=-1.e30f;
 for(unsigned i=t;i<=pos;i+=256)best=fmaxf(best,scores[h*ctx+i]);ss[t]=best;__syncthreads();
 for(unsigned d=128;d;d>>=1){if(t<d)ss[t]=fmaxf(ss[t],ss[t+d]);__syncthreads();}
 best=ss[0];float sum=0;for(unsigned i=t;i<=pos;i+=256){float v=expf(scores[h*ctx+i]-best);prob[i]=v;sum+=v;}ss[t]=sum;__syncthreads();
 for(unsigned d=128;d;d>>=1){if(t<d)ss[t]+=ss[t+d];__syncthreads();}
 if(t<128){float v=0;for(unsigned i=0;i<=pos;i++)v+=prob[i]*vc[((layer*ctx+i)*8+h/4)*128+t];out[h*128+t]=v/ss[0];}
}
#include "vram_graph.cu"
