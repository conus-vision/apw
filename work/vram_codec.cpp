#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <vector>
#include <dxgi1_4.h>
extern "C" __declspec(dllexport) int memory_info(uint64_t* out){
 IDXGIFactory1* factory=nullptr;HRESULT h=CreateDXGIFactory1(__uuidof(IDXGIFactory1),(void**)&factory);if(FAILED(h))return (int)h;
 IDXGIAdapter1* adapter=nullptr;int status=-1;
 for(unsigned i=0;factory->EnumAdapters1(i,&adapter)!=DXGI_ERROR_NOT_FOUND;i++){
  DXGI_ADAPTER_DESC1 desc;adapter->GetDesc1(&desc);
  if(desc.VendorId==0x10de){IDXGIAdapter3* a=nullptr;h=adapter->QueryInterface(__uuidof(IDXGIAdapter3),(void**)&a);
   if(SUCCEEDED(h)){DXGI_QUERY_VIDEO_MEMORY_INFO v[2];h=a->QueryVideoMemoryInfo(0,DXGI_MEMORY_SEGMENT_GROUP_LOCAL,&v[0]);
    if(SUCCEEDED(h))h=a->QueryVideoMemoryInfo(0,DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL,&v[1]);
    if(SUCCEEDED(h)){for(unsigned g=0;g<2;g++){out[g*3]=v[g].CurrentUsage;out[g*3+1]=v[g].Budget;out[g*3+2]=v[g].AvailableForReservation;}status=0;}a->Release();}
   adapter->Release();break;}
  adapter->Release();
 }
 factory->Release();return status;
}
extern "C" __declspec(dllexport) void byte_counts(const uint8_t* a,size_t n,unsigned s,uint64_t* counts){
 for(size_t r=0;r<n;r++)for(unsigned c=0;c<s;c++)counts[c*256+a[r*s+c]]++;
}
// One warp decodes a page. 32 independent ANS streams, coalesced output.
extern "C" __declspec(dllexport) size_t encode_page(const uint8_t* a,unsigned n,const uint16_t* freq,const uint16_t* cdf,uint8_t* out){
 size_t pos=64;
 for(unsigned lane=0;lane<32;lane++){
  uint8_t tmp[2048];uint8_t *p=tmp+sizeof(tmp);uint32_t x=1u<<23;
  int i=((int)n-1-(int)lane)/32*32+(int)lane;
  if(lane>=n)i=-1;
  for(;i>=0;i-=32){unsigned sym=a[i],f=freq[sym],start=cdf[sym];uint32_t lim=((1u<<23)>>12)*256*f;
   while(x>=lim){*--p=(uint8_t)x;x>>=8;}x=(x/f<<12)+(x%f)+start;
  }
  p-=4;memcpy(p,&x,4);uint16_t off=(uint16_t)pos;memcpy(out+lane*2,&off,2);
  size_t len=tmp+sizeof(tmp)-p;memcpy(out+pos,p,len);pos+=len;
 }
 return pos;
}
