// Included in the same module. Dynamic token/position permit graph replay.
extern "C" __global__ void embed_state(const unsigned char* raw,float* out,const int* state,unsigned width,unsigned kind,unsigned stride){
 unsigned j=blockIdx.x*blockDim.x+threadIdx.x;if(j>=width)return;unsigned g=(state[0]*width+j)/256;
 Bytes a={raw,stride,g,false};out[j]=val(a,kind,j&255);
}
extern "C" __global__ void rope_state(float* q,const float* k,const float* v,const float* inv,float* kc,float* vc,const int* state,int ctx,int layer){
 unsigned i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=2048)return;int pos=state[1];
 unsigned j=i%64;float angle=pos*inv[j],c=cosf(angle),s=sinf(angle),a=q[2*i],b=q[2*i+1];q[2*i]=a*c-b*s;q[2*i+1]=b*c+a*s;
 if(i<512){unsigned h=i/64;unsigned at=((layer*ctx+pos)*8+h)*128+2*j;float u=k[2*i],w=k[2*i+1];kc[at]=u*c-w*s;kc[at+1]=w*c+u*s;vc[at]=v[2*i];vc[at+1]=v[2*i+1];}
}
extern "C" __global__ void scores_state(const float* q,const float* kc,float* scores,const int* state,int ctx,int layer){
 __shared__ float ss[128];unsigned h=blockIdx.x,t=blockIdx.y,d=threadIdx.x;int pos=state[1];if(t>pos)return;
 ss[d]=q[h*128+d]*kc[((layer*ctx+t)*8+h/4)*128+d];__syncthreads();for(unsigned k=64;k;k>>=1){if(d<k)ss[d]+=ss[d+k];__syncthreads();}if(!d)scores[h*ctx+t]=ss[0]*0.08838834764831844f;
}
extern "C" __global__ void values_state(const float* scores,const float* vc,float* out,const int* state,int ctx,int layer){
 __shared__ float ss[256];__shared__ float prob[2048];unsigned h=blockIdx.x,t=threadIdx.x;int pos=state[1];float best=-1.e30f;
 for(unsigned i=t;i<=pos;i+=256)best=fmaxf(best,scores[h*ctx+i]);ss[t]=best;__syncthreads();for(unsigned d=128;d;d>>=1){if(t<d)ss[t]=fmaxf(ss[t],ss[t+d]);__syncthreads();}
 best=ss[0];float sum=0;for(unsigned i=t;i<=pos;i+=256){float v=expf(scores[h*ctx+i]-best);prob[i]=v;sum+=v;}ss[t]=sum;__syncthreads();for(unsigned d=128;d;d>>=1){if(t<d)ss[t]+=ss[t+d];__syncthreads();}
 if(t<128){float v=0;for(unsigned i=0;i<=pos;i++)v+=prob[i]*vc[((layer*ctx+i)*8+h/4)*128+t];out[h*128+t]=v/ss[0];}
}
