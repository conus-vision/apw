#include "vram.cuh"
#include "mmf.cuh"
#include "quantize.cuh"
#include "vecdotq.cuh"
#include <array>
#include <fstream>
#include <mutex>
#include <unordered_map>
#include <unordered_set>

struct vram_patch { uint32_t begin, end; uint64_t offset; };
struct vram_header {
    char magic[8];
    uint32_t version, k, n, groups, mode, npages, npatch, pad;
    uint32_t counts[4], offsets[4];
    uint64_t maps, ranks, pages, patches, payload, payload_bytes, native_bytes, storage_bytes;
    vram_patch patch[8];
};
struct vram_page { uint64_t input; uint32_t output; uint16_t size, kind; };
static_assert(sizeof(vram_header) == 264, "VRAM header layout");
static_assert(sizeof(vram_page) == 16, "VRAM page layout");
struct vram_entry { vram_header h = {}; std::string path; };

static std::unordered_map<std::string, vram_entry> entries;
static std::unordered_map<void *, size_t> loaded;
static std::unordered_map<void *, std::string> loaded_names;
static std::mutex entry_mutex;
static uint32_t * tables = nullptr;
static uint64_t uploaded = 0, decode_calls = 0, mat_calls = 0;
static bool lut_ready = false;
static int prefill_stage = 0;
static __device__ __constant__ int active_profile;
static __device__ uint64_t ternary_lut[243];

bool ggml_cuda_vram_enabled() {
    const char * path = getenv("GGML_CUDA_VRAM_DIR");
    return path && path[0];
}

void ggml_cuda_vram_set_stage(int prefill) { GGML_ASSERT(prefill==0 || prefill==1);prefill_stage=prefill; }
int ggml_cuda_vram_stage() { return ggml_cuda_vram_enabled() ? prefill_stage : 0; }

static const vram_entry * entry(const ggml_tensor * t) {
    if (!ggml_cuda_vram_enabled() || t->type != GGML_TYPE_Q4_K || t->op != GGML_OP_NONE || t->view_src || t->ne[2] != 1 || t->ne[3] != 1) {
        return nullptr;
    }
    std::lock_guard<std::mutex> lock(entry_mutex);
    auto it = entries.find(t->name);
    if (it == entries.end()) {
        vram_entry e;
        e.path = std::string(getenv("GGML_CUDA_VRAM_DIR")) + "/" + t->name + ".lvw";
        std::ifstream f(e.path, std::ios::binary);
        if (f) {
            f.read(reinterpret_cast<char *>(&e.h), sizeof(e.h));
            GGML_ASSERT(f && memcmp(e.h.magic, "LVRAM01", 7) == 0 && e.h.version == 1);
            GGML_ASSERT(e.h.mode <= 1 && e.h.npatch <= 8);
            GGML_ASSERT(e.h.storage_bytes >= e.h.payload + e.h.payload_bytes);
            GGML_ASSERT(e.h.maps + (e.h.groups + 3)/4 <= e.h.ranks);
            GGML_ASSERT(e.h.ranks + ((e.h.groups + 31)/32)*16 <= e.h.pages);
            GGML_ASSERT(e.h.pages + e.h.npages*sizeof(vram_page) <= e.h.patches);
            GGML_ASSERT(!e.h.pad || uint64_t(e.h.pad)*256+((uint64_t(e.h.n+1)*16+255)/256)*256+e.h.groups<=e.h.storage_bytes);
        } else {
            e.path.clear();
        }
        it = entries.emplace(t->name, std::move(e)).first;
    }
    if (it->second.path.empty()) { return nullptr; }
    GGML_ASSERT(t->ne[0] == it->second.h.k && t->ne[1] == it->second.h.n);
    GGML_ASSERT(uint64_t(it->second.h.groups)*256 == uint64_t(t->ne[0])*t->ne[1]);
    return &it->second;
}

bool ggml_cuda_vram_tensor(const ggml_tensor * t) { return entry(t) != nullptr; }
size_t ggml_cuda_vram_size(const ggml_tensor * t) {
    const auto * e = entry(t);
    return e ? e->h.storage_bytes : 0;
}

bool ggml_cuda_vram_init(ggml_tensor * t) {
    const auto * e = entry(t);
    if (!e) { return false; }
    GGML_ASSERT(ggml_cuda_get_device() == 0);
    std::vector<uint8_t> bytes(e->h.storage_bytes);
    std::ifstream f(e->path, std::ios::binary);
    f.read(reinterpret_cast<char *>(bytes.data()), bytes.size());
    GGML_ASSERT(f);
    CUDA_CHECK(cudaMemcpy(t->data, bytes.data(), bytes.size(), cudaMemcpyHostToDevice));
    loaded[t->data] = bytes.size();
    loaded_names[t->data] = t->name;
    uploaded += bytes.size();
    if (!lut_ready) {
        uint64_t lut[243];
        for (unsigned c = 0; c < 243; ++c) {
            unsigned v = c;
            lut[c] = 0;
            for (unsigned j = 0; j < 5; ++j) {
                lut[c] |= uint64_t(uint8_t(int(v%3) - 1)) << (8*j);
                v /= 3;
            }
        }
        CUDA_CHECK(cudaMemcpyToSymbol(ternary_lut, lut, sizeof(lut)));
        lut_ready = true;
    }
    if (e->h.mode && !tables) {
        std::vector<uint32_t> lut(604*4096);
        std::ifstream input(std::string(getenv("GGML_CUDA_VRAM_DIR")) + "/tables.bin", std::ios::binary);
        input.read(reinterpret_cast<char *>(lut.data()), lut.size()*4);
        GGML_ASSERT(input);
        CUDA_CHECK(cudaMalloc(&tables, lut.size()*4));
        CUDA_CHECK(cudaMemcpy(tables, lut.data(), lut.size()*4, cudaMemcpyHostToDevice));
        uploaded += lut.size()*4;
    }
    return true;
}

void ggml_cuda_vram_release(void * base, size_t bytes) {
    const uintptr_t begin = reinterpret_cast<uintptr_t>(base);
    for (auto it = loaded.begin(); it != loaded.end();) {
        uintptr_t p = reinterpret_cast<uintptr_t>(it->first);
        if (p >= begin && p < begin + bytes) { loaded_names.erase(it->first); it = loaded.erase(it); }
        else { ++it; }
    }
    if (loaded.empty() && tables) { CUDA_CHECK(cudaFree(tables)); tables = nullptr; }
}

void ggml_cuda_vram_profile(int profile) {
    GGML_ASSERT(profile == 0 || profile == 1);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpyToSymbol(active_profile, &profile, sizeof(profile)));
}

void ggml_cuda_vram_stats(uint64_t * v) {
    v[0] = 0;
    for (const auto & it : loaded) { v[0] += it.second; }
    v[1] = loaded.size(); v[2] = uploaded; v[3] = decode_calls; v[4] = mat_calls;
    v[5] = tables ? 604*4096*4 : 0;
}

template<int width, int base>
static __device__ void decode_page(const uint8_t * src, const vram_page & p, const uint32_t * lut, uint8_t * out, unsigned lane) {
    unsigned off = src[2*lane] | (src[2*lane+1] << 8);
    const uint8_t * ptr = src + off;
    uint32_t x = ptr[0] | uint32_t(ptr[1])<<8 | uint32_t(ptr[2])<<16 | uint32_t(ptr[3])<<24;
    ptr += 4;
    for (unsigned j = lane; j < p.size; j += 32) {
        unsigned slot = x & 4095;
        uint32_t v = __ldg(lut + (base + j%width)*4096 + slot);
        out[p.output+j] = uint8_t(v);
        x = ((v>>8)&4095)*(x>>12) + slot - (v>>20);
        while (x < (1u<<23)) { x = (x<<8) | *ptr++; }
    }
}

static __global__ void decode_ans(const uint8_t * packet, const uint32_t * lut, uint8_t * out) {
    const auto * h = reinterpret_cast<const vram_header *>(packet);
    unsigned warp = (blockIdx.x*blockDim.x + threadIdx.x)/32, lane = threadIdx.x%32;
    if (warp >= h->npages) { return; }
    vram_page p = reinterpret_cast<const vram_page *>(packet+h->pages)[warp];
    const uint8_t * src = packet + h->payload + p.input;
    if (p.kind & 32768) {
        for (unsigned j = lane; j < p.size; j += 32) { out[p.output+j] = src[j]; }
    } else {
        switch (p.kind) {
            case 0: decode_page<56,0>(src,p,lut,out,lane); break;
            case 1: decode_page<84,56>(src,p,lut,out,lane); break;
            case 2: decode_page<110,140>(src,p,lut,out,lane); break;
            case 3: decode_page<144,250>(src,p,lut,out,lane); break;
        }
    }
}

static __device__ __forceinline__ const uint8_t * group_ptr(const uint8_t * packet, const uint8_t * raw, unsigned g, unsigned & kind) {
    const auto * h = reinterpret_cast<const vram_header *>(packet);
    if (active_profile) {
        for (unsigned p = 0; p < h->npatch; ++p) {
            vram_patch patch = h->patch[p];
            if (g >= patch.begin && g < patch.end) {
                kind = 3;
                return packet + h->patches + patch.offset + (g-patch.begin)*144;
            }
        }
    }
    uint64_t word = reinterpret_cast<const uint64_t *>(packet+h->maps)[g/32];
    kind = (word >> (2*(g%32))) & 3;
    uint64_t eq = ~(word ^ (0x5555555555555555ull*kind));
    eq = eq & (eq>>1) & 0x5555555555555555ull;
    uint64_t mask = g%32 ? (1ull << (2*(g%32)))-1 : 0;
    unsigned index = reinterpret_cast<const uint32_t *>(packet+h->ranks)[(g/32)*4+kind] + __popcll(eq&mask);
    constexpr unsigned widths[4] = {56,84,110,144};
    return raw + h->offsets[kind] + index*widths[kind];
}

static __device__ __forceinline__ float ternary_dot(const uint8_t * a, const block_q8_1 * x, unsigned lane) {
    unsigned j = lane*16, qblock = j/32;
    int sum = 0;
    for (unsigned b = 0; b < 16; b += 4) {
        unsigned at=j+b, offset=at%5;
        uint64_t digits=__ldg(ternary_lut+a[4+at/5]);
        if(offset>1) {digits|=__ldg(ternary_lut+a[5+at/5])<<40;}
        uint32_t packed=uint32_t(digits>>(8*offset));
        int q8 = *reinterpret_cast<const int *>(x[qblock].qs + j%32 + b);
        sum = __dp4a(int(packed), q8, sum);
    }
    float scale = __half2float(reinterpret_cast<const half *>(a)[j/128]);
    return sum*scale*__low2float(x[qblock].ds);
}

static __global__ void mixed_mmvq(const uint8_t * packet, const uint8_t * raw, const block_q8_1 * x, float * y, unsigned k, unsigned n) {
    unsigned row = blockIdx.x*4 + threadIdx.x/32, lane = threadIdx.x%32;
    if (row >= n) { return; }
    unsigned ng = k/256;
    float sum = 0;
    for (unsigned col = lane/16; col < ng; col += 2) {
        unsigned kind;
        const uint8_t * a = group_ptr(packet, raw, row*ng+col, kind);
        const block_q8_1 * b = x + col*8;
        unsigned t = lane%16;
        switch (kind) {
            case 0: sum += ternary_dot(a,b,t); break;
            case 1: sum += vec_dot_q2_K_q8_1(a,b,0,t); break;
            case 2: sum += vec_dot_q3_K_q8_1(a,b,0,t); break;
            case 3: sum += vec_dot_q4_K_q8_1(a,b,0,2*t); break;
        }
    }
    for (unsigned d = 16; d; d >>= 1) { sum += __shfl_down_sync(0xffffffff,sum,d); }
    if (!lane) { y[row] = sum; }
}

template<unsigned kind>
static __global__ void row_mmvq(const uint8_t * packet, const uint8_t * raw, const block_q8_1 * x, float * partial, unsigned k, unsigned n) {
    unsigned row=blockIdx.x*4+threadIdx.x/32,lane=threadIdx.x%32;
    if(row>=n) {return;}
    const auto * h=reinterpret_cast<const vram_header *>(packet);
    const auto * ranges=reinterpret_cast<const uint32_t *>(packet+uint64_t(h->pad)*256);
    const uint8_t * columns=packet+uint64_t(h->pad)*256+((uint64_t(n+1)*16+255)/256)*256;
    unsigned offset=0;for(unsigned p=0;p<kind;++p) {offset+=h->counts[p];}
    unsigned begin=ranges[row*4+kind],end=ranges[(row+1)*4+kind];
    constexpr unsigned widths[4]={56,84,110,144};float sum=0;
    for(unsigned index=begin+lane/16;index<end;index+=2) {
        unsigned col=columns[offset+index],t=lane%16;const block_q8_1 * b=x+col*8;
        const uint8_t * a=raw+h->offsets[kind]+index*widths[kind];bool patched=false;
        if(active_profile) {
            unsigned g=row*(k/256)+col;
            for(unsigned p=0;p<h->npatch;++p) {
                auto patch=h->patch[p];
                if(g>=patch.begin && g<patch.end) {a=packet+h->patches+patch.offset+(g-patch.begin)*144;patched=true;break;}
            }
        }
        if(patched) {sum+=vec_dot_q4_K_q8_1(a,b,0,2*t);}
        else if constexpr(kind==0) {sum+=ternary_dot(a,b,t);}
        else if constexpr(kind==1) {sum+=vec_dot_q2_K_q8_1(a,b,0,t);}
        else if constexpr(kind==2) {sum+=vec_dot_q3_K_q8_1(a,b,0,t);}
        else {sum+=vec_dot_q4_K_q8_1(a,b,0,2*t);}
    }
    for(unsigned d=16;d;d>>=1) {sum+=__shfl_down_sync(0xffffffff,sum,d);}
    if(!lane) {partial[kind*n+row]=sum;}
}

static __global__ void sum_rows(const float * partial,float * out,unsigned n) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n) {out[i]=(partial[i]+partial[n+i])+(partial[2*n+i]+partial[3*n+i]);}
}

static __device__ __forceinline__ float hval(const uint8_t * a, unsigned at) { return __half2float(*reinterpret_cast<const half *>(a+at)); }
static __device__ float dequant_value(const uint8_t * a, unsigned kind, unsigned j) {
    if (kind == 0) {
        uint64_t digits = __ldg(ternary_lut + a[4+j/5]);
        int q = int(int8_t((digits >> (8*(j%5)))&255));
        return hval(a,(j/128)*2)*q;
    }
    if (kind == 1) {
        unsigned sc=a[j/16],q=(a[16+(j/128)*32+(j&31)]>>((j/32%4)*2))&3;
        return __fsub_rn(__fmul_rn(__fmul_rn(hval(a,80),sc&15),q),__fmul_rn(hval(a,82),sc>>4));
    }
    if (kind == 2) {
        unsigned z=j/16; int sc=((a[96+z%8]>>(z/8*4))&15)|(((a[104+z%4]>>(z/4*2))&3)<<4); sc-=32;
        int q=(a[32+(j/128)*32+(j&31)]>>((j/32%4)*2))&3; q-=(((a[j&31]>>(j/32))&1)^1)*4;
        return __fmul_rn(__fmul_rn(hval(a,108),sc),q);
    }
    unsigned z=j/32,sc,mi;
    if (z<4) { sc=a[4+z]&63; mi=a[8+z]&63; }
    else { sc=(a[8+z]&15)|((a[z]>>6)<<4); mi=(a[8+z]>>4)|((a[4+z]>>6)<<4); }
    unsigned q=(a[16+(j/64)*32+(j&31)]>>((j/32%2)*4))&15;
    return __fsub_rn(__fmul_rn(__fmul_rn(hval(a,0),sc),q),__fmul_rn(hval(a,2),mi));
}

static __global__ void mixed_dequant(const uint8_t * packet, const uint8_t * raw, half * out, unsigned groups, unsigned begin) {
    unsigned index=blockIdx.x, g=begin+index, j=threadIdx.x;
    if (index>=groups) { return; }
    unsigned kind;
    const uint8_t * a=group_ptr(packet,raw,g,kind);
    out[index*256+j]=__float2half_rn(dequant_value(a,kind,j));
}

template<unsigned kind>
static __device__ __forceinline__ half2 dequant_pair_kind(const uint8_t * a,unsigned j) {
    if constexpr(kind==0) {
        uint64_t digits=__ldg(ternary_lut+a[4+j/5]);
        if(j%5==4) {digits|=__ldg(ternary_lut+a[5+j/5])<<40;}
        int q0=int(int8_t(digits>>(8*(j%5))));
        int q1=int(int8_t(digits>>(8*(j%5+1))));
        unsigned scale=*reinterpret_cast<const uint16_t *>(a+(j/128)*2);
        unsigned h0=(q0 ? scale : 0) ^ (q0<0 ? 0x8000u : 0);
        unsigned h1=(q1 ? scale : 0) ^ (q1<0 ? 0x8000u : 0);
        unsigned packed=h0|(h1<<16);return *reinterpret_cast<half2 *>(&packed);
    }
    float d,m=0.f;int q0,q1;
    if constexpr(kind==1) {
        unsigned sc=a[j/16],at=16+(j/128)*32+(j&31),shift=(j/32%4)*2;
        unsigned packed=*reinterpret_cast<const uint16_t *>(a+at);
        q0=(packed>>shift)&3;q1=(packed>>(shift+8))&3;
        d=__fmul_rn(hval(a,80),sc&15);m=__fmul_rn(hval(a,82),sc>>4);
    } else if constexpr(kind==2) {
        unsigned z=j/16,at=32+(j/128)*32+(j&31),shift=(j/32%4)*2;
        int sc=((a[96+z%8]>>(z/8*4))&15)|(((a[104+z%4]>>(z/4*2))&3)<<4);sc-=32;
        unsigned packed=*reinterpret_cast<const uint16_t *>(a+at),hi=*reinterpret_cast<const uint16_t *>(a+(j&31));
        q0=((packed>>shift)&3)-((((hi>>(j/32))&1)^1)*4);
        q1=((packed>>(shift+8))&3)-((((hi>>(j/32+8))&1)^1)*4);
        d=__fmul_rn(hval(a,108),sc);
        return __floats2half2_rn(__fmul_rn(d,q0),__fmul_rn(d,q1));
    } else {
        unsigned z=j/32,sc,mi;
        if(z<4) {sc=a[4+z]&63;mi=a[8+z]&63;}
        else {sc=(a[8+z]&15)|((a[z]>>6)<<4);mi=(a[8+z]>>4)|((a[4+z]>>6)<<4);}
        unsigned at=16+(j/64)*32+(j&31),shift=(j/32%2)*4;
        unsigned packed=*reinterpret_cast<const uint16_t *>(a+at);
        q0=(packed>>shift)&15;q1=(packed>>(shift+8))&15;
        d=__fmul_rn(hval(a,0),sc);m=__fmul_rn(hval(a,2),mi);
    }
    return __floats2half2_rn(__fsub_rn(__fmul_rn(d,q0),m),__fsub_rn(__fmul_rn(d,q1),m));
}

static __device__ __forceinline__ half2 dequant_pair(const uint8_t * a,unsigned kind,unsigned j) {
    switch(kind) {
        case 0:return dequant_pair_kind<0>(a,j);
        case 1:return dequant_pair_kind<1>(a,j);
        case 2:return dequant_pair_kind<2>(a,j);
        default:return dequant_pair_kind<3>(a,j);
    }
}

template<unsigned kind>
static __device__ __forceinline__ void accumulate_group(const uint8_t * a,unsigned col,const float * x,half2 * sums) {
    #pragma unroll
    for(unsigned sub=0;sub<4;++sub) {
        const half2 w=dequant_pair_kind<kind>(a,col%256+sub*64);
        const float2 y=reinterpret_cast<const float2 *>(x)[col/2+sub*32];
        sums[sub]+=w*make_half2(y.x,y.y);
    }
}

// Match the stock F16 MMVF accumulation while keeping weights packed.
template<bool fp32>
static __global__ void mixed_mmvf(const uint8_t * packet, const uint8_t * raw, const float * x, float * out, unsigned k) {
    const unsigned tid=threadIdx.x,row=blockIdx.x;
    __shared__ float partial[32];
    if(tid<32) {partial[tid]=0.f;}
    __syncthreads();
    half2 sumh=make_half2(0.f,0.f);
    float sum=0.f;
    for(unsigned col=2*tid;col<k;col+=512) {
        unsigned kind;
        const uint8_t * a=group_ptr(packet,raw,row*(k/256)+col/256,kind);
        const half2 w=__floats2half2_rn(dequant_value(a,kind,col%256),dequant_value(a,kind,col%256+1));
        const float2 y=reinterpret_cast<const float2 *>(x)[col/2];
        if constexpr(fp32) {
            const float2 wf=__half22float2(w);
            ggml_cuda_mad(sum,wf.x,y.x);ggml_cuda_mad(sum,wf.y,y.y);
        } else {sumh+=w*make_half2(y.x,y.y);}
    }
    if constexpr(!fp32) {sum=__low2float(sumh)+__high2float(sumh);}
    sum=warp_reduce_sum<32>(sum);
    partial[tid/32]=sum;
    __syncthreads();
    if(tid<32) {sum=warp_reduce_sum<32>(partial[tid]);}
    if(!tid) {out[row]=sum;}
}

static __global__ void mixed_mmvf_warp(const uint8_t * packet, const uint8_t * raw, const float * x, float * out, unsigned k) {
    const unsigned lane=threadIdx.x%32,warp=threadIdx.x/32,row=blockIdx.x*4+warp;
    __shared__ float partial[4][32];
    partial[warp][lane]=0.f;
    __syncwarp();
    half2 sums[8];
    #pragma unroll
    for(unsigned w=0;w<8;++w) {sums[w]=make_half2(0.f,0.f);}
    for(unsigned base=0;base<k;base+=512) {
        #pragma unroll
        for(unsigned pair=0;pair<2;++pair) {
            const unsigned col=base+pair*256+2*lane;
            unsigned kind;
            const uint8_t * a=group_ptr(packet,raw,row*(k/256)+col/256,kind);
            switch(kind) {
                case 0:accumulate_group<0>(a,col,x,sums+pair*4);break;
                case 1:accumulate_group<1>(a,col,x,sums+pair*4);break;
                case 2:accumulate_group<2>(a,col,x,sums+pair*4);break;
                default:accumulate_group<3>(a,col,x,sums+pair*4);break;
            }
        }
    }
    #pragma unroll
    for(unsigned w=0;w<8;++w) {
        float s=__low2float(sums[w])+__high2float(sums[w]);
        s=warp_reduce_sum<32>(s);
        if(!lane) {partial[warp][w]=s;}
    }
    __syncwarp();
    float s=warp_reduce_sum<32>(partial[warp][lane]);
    if(!lane) {out[row]=s;}
}

static __global__ void vram_to_half(const float * in, half * out, unsigned n) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<n) {out[i]=__float2half_rn(in[i]);}
}

static __global__ void sampled_dequant(const uint8_t * packet, const uint8_t * raw, const unsigned * ids, half * out) {
    unsigned kind,g=ids[blockIdx.x],j=threadIdx.x;
    const uint8_t * a=group_ptr(packet,raw,g,kind);
    const half2 pair=dequant_pair(a,kind,j&~1u);
    out[blockIdx.x*256+j]=(j&1) ? __high2half(pair) : __low2half(pair);
}

static void cpu_group(const std::vector<uint8_t> & file, unsigned g, int profile, float * w) {
    const auto & h=*reinterpret_cast<const vram_header *>(file.data());
    const uint8_t * a=nullptr;unsigned kind=0;
    if (profile) {
        for(unsigned p=0;p<h.npatch;++p) {
            auto v=h.patch[p];
            if(g>=v.begin && g<v.end) {a=file.data()+h.patches+v.offset+(g-v.begin)*144;kind=3;break;}
        }
    }
    if(!a) {
        uint64_t word=reinterpret_cast<const uint64_t *>(file.data()+h.maps)[g/32];
        kind=(word>>(2*(g%32)))&3;
        unsigned rank=reinterpret_cast<const uint32_t *>(file.data()+h.ranks)[(g/32)*4+kind];
        for(unsigned i=0;i<g%32;++i) {rank+=((word>>(2*i))&3)==kind;}
        const unsigned widths[4]={56,84,110,144};
        a=file.data()+h.payload+h.offsets[kind]+rank*widths[kind];
    }
    if(kind) {
        const ggml_type types[4]={GGML_TYPE_F16,GGML_TYPE_Q2_K,GGML_TYPE_Q3_K,GGML_TYPE_Q4_K};
        ggml_get_type_traits(types[kind])->to_float(a,w,256);
    } else {
        const unsigned powers[5]={1,3,9,27,81};
        for(unsigned j=0;j<256;++j) {
            ggml_fp16_t scale;memcpy(&scale,a+(j/128)*2,2);
            w[j]=ggml_fp16_to_fp32(scale)*(int((a[4+j/5]/powers[j%5])%3)-1);
        }
    }
}

void ggml_cuda_vram_validate(const char * native_dir, uint64_t * counts, double * errors) {
    std::fill(counts,counts+5,0);std::fill(errors,errors+3,0.0);
    for(const auto & item:loaded) {
        const auto & name=loaded_names.at(item.first);const auto & h=entries.at(name).h;
        std::ifstream input(std::string(native_dir)+"/"+name+".lvw",std::ios::binary|std::ios::ate);
        GGML_ASSERT(input);std::vector<uint8_t> expected(size_t(input.tellg()));input.seekg(0);input.read(reinterpret_cast<char *>(expected.data()),expected.size());GGML_ASSERT(input);
        const auto & eh=*reinterpret_cast<const vram_header *>(expected.data());
        GGML_ASSERT(eh.mode==0 && eh.native_bytes==h.native_bytes);
        const uint8_t * packet=static_cast<const uint8_t *>(item.first);uint8_t * allocated=nullptr;
        const uint8_t * raw=packet+h.payload;
        if(h.mode) {CUDA_CHECK(cudaMalloc(&allocated,h.native_bytes));raw=allocated;decode_ans<<<(h.npages+7)/8,256>>>(packet,tables,allocated);}
        std::vector<uint8_t> bytes(h.native_bytes);CUDA_CHECK(cudaMemcpy(bytes.data(),raw,bytes.size(),cudaMemcpyDeviceToHost));
        const unsigned widths[4]={56,84,110,144};
        for(unsigned k=0;k<4;++k) {
            size_t n=size_t(h.counts[k])*widths[k];counts[0]+=n;
            for(size_t j=0;j<n;++j) {counts[1]+=bytes[h.offsets[k]+j]!=expected[eh.payload+eh.offsets[k]+j];}
        }
        std::vector<unsigned> sample;
        for(unsigned j=0;j<256;++j) {sample.push_back(unsigned(uint64_t(j)*(h.groups-1)/255));}
        for(unsigned p=0;p<h.npatch;++p) {
            for(int offset=-1;offset<=1;++offset) {
                int64_t a=int64_t(h.patch[p].begin)+offset,b=int64_t(h.patch[p].end)+offset;
                if(a>=0 && a<h.groups) {sample.push_back(unsigned(a));}
                if(b>=0 && b<h.groups) {sample.push_back(unsigned(b));}
            }
        }
        unsigned * ids=nullptr;half * fp16=nullptr;float * x=nullptr,*y=nullptr;block_q8_1 * q8=nullptr;
        CUDA_CHECK(cudaMalloc(&ids,sample.size()*4));CUDA_CHECK(cudaMemcpy(ids,sample.data(),sample.size()*4,cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&fp16,sample.size()*512));CUDA_CHECK(cudaMalloc(&x,h.k*4));CUDA_CHECK(cudaMalloc(&y,h.n*4));CUDA_CHECK(cudaMalloc(&q8,h.k/32*sizeof(block_q8_1)));
        std::vector<float> hx(h.k),hy(h.n);for(unsigned i=0;i<h.k;++i) {hx[i]=sinf(i*.031f)+cosf(i*.017f);}
        CUDA_CHECK(cudaMemcpy(x,hx.data(),h.k*4,cudaMemcpyHostToDevice));
        quantize_row_q8_1_cuda(x,nullptr,q8,GGML_TYPE_Q4_K,h.k,h.k,h.k,h.k,h.k,1,1,1,nullptr);
        std::vector<block_q8_1> hq(h.k/32);CUDA_CHECK(cudaMemcpy(hq.data(),q8,hq.size()*sizeof(block_q8_1),cudaMemcpyDeviceToHost));
        for(int p=0;p<2;++p) {
            ggml_cuda_vram_profile(p);sampled_dequant<<<sample.size(),256>>>(packet,raw,ids,fp16);
            std::vector<ggml_fp16_t> got(sample.size()*256);CUDA_CHECK(cudaMemcpy(got.data(),fp16,got.size()*2,cudaMemcpyDeviceToHost));
            float w[256];
            for(unsigned s=0;s<sample.size();++s) {
                cpu_group(expected,sample[s],p,w);
                for(unsigned j=0;j<256;++j) {++counts[2];counts[3]+=got[s*256+j]!=ggml_fp32_to_fp16(w[j]);}
            }
            float * partial=nullptr;
            if(h.pad) {
                CUDA_CHECK(cudaMalloc(&partial,h.n*16));
                row_mmvq<0><<<(h.n+3)/4,128>>>(packet,raw,q8,partial,h.k,h.n);
                row_mmvq<1><<<(h.n+3)/4,128>>>(packet,raw,q8,partial,h.k,h.n);
                row_mmvq<2><<<(h.n+3)/4,128>>>(packet,raw,q8,partial,h.k,h.n);
                row_mmvq<3><<<(h.n+3)/4,128>>>(packet,raw,q8,partial,h.k,h.n);
                sum_rows<<<(h.n+255)/256,256>>>(partial,y,h.n);
            } else {mixed_mmvq<<<(h.n+3)/4,128>>>(packet,raw,q8,y,h.k,h.n);}
            CUDA_CHECK(cudaMemcpy(hy.data(),y,h.n*4,cudaMemcpyDeviceToHost));
            if(partial) {CUDA_CHECK(cudaFree(partial));}
            for(unsigned s=0;s<32;++s) {
                unsigned row=unsigned(uint64_t(s)*(h.n-1)/31);double reference=0;
                for(unsigned col=0;col<h.k/256;++col) {
                    cpu_group(expected,row*(h.k/256)+col,p,w);
                    for(unsigned j=0;j<256;++j) {
                        const auto & q=hq[col*8+j/32];ggml_fp16_t scale;memcpy(&scale,&q.ds,2);
                        reference+=double(w[j])*q.qs[j%32]*ggml_fp16_to_fp32(scale);
                    }
                }
                double error=double(hy[row])-reference;++counts[4];errors[0]=std::max(errors[0],fabs(error));errors[1]+=error*error;errors[2]+=reference*reference;
            }
        }
        CUDA_CHECK(cudaFree(ids));CUDA_CHECK(cudaFree(fp16));CUDA_CHECK(cudaFree(x));CUDA_CHECK(cudaFree(y));CUDA_CHECK(cudaFree(q8));
        if(allocated) {CUDA_CHECK(cudaFree(allocated));}
    }
    ggml_cuda_vram_profile(0);
}

static __global__ void vram_scatter_half(const half * src, float * dst, unsigned rows, unsigned cols, unsigned stride) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<rows*cols) {dst[(i/rows)*stride+i%rows]=__half2float(src[i]);}
}

bool ggml_cuda_vram_mul_mat(ggml_backend_cuda_context & ctx, const ggml_tensor * a, const ggml_tensor * b, ggml_tensor * out) {
    const auto * e=entry(a);
    if (!e) { return false; }
    GGML_ASSERT(ctx.device==0 && b->type==GGML_TYPE_F32 && out->type==GGML_TYPE_F32);
    GGML_ASSERT(b->ne[2]==1 && b->ne[3]==1 && ggml_is_contiguous(b) && ggml_is_contiguous(out));
    const auto & h=e->h;
    const uint8_t * packet=static_cast<const uint8_t *>(a->data);
    const uint8_t * raw=packet+h.payload;
    auto stream=ctx.stream();
    ggml_cuda_pool_alloc<uint8_t> decoded(ctx.pool());
    if (h.mode) {
        decoded.alloc(h.native_bytes);raw=decoded.get();
        decode_ans<<<(h.npages+7)/8,256,0,stream>>>(packet,tables,decoded.get());
        ++decode_calls;
    }
    ++mat_calls;
    const char * prefill=getenv("GGML_CUDA_VRAM_PREFILL");
    const bool stock_prefill=prefill_stage && prefill && strcmp(prefill,"stock")==0;
    const bool half_prefill=prefill_stage && prefill && strcmp(prefill,"tile16")==0;
    if (getenv("GGML_CUDA_VRAM_FP16") || stock_prefill) {
        ggml_cuda_pool_alloc<half> expanded(ctx.pool(),uint64_t(h.groups)*256);
        mixed_dequant<<<h.groups,256,0,stream>>>(packet,raw,expanded.get(),h.groups,0);
        ggml_tensor plain=*a;
        plain.type=GGML_TYPE_F16;plain.data=expanded.get();plain.extra=nullptr;
        plain.nb[0]=sizeof(half);plain.nb[1]=h.k*sizeof(half);
        plain.nb[2]=plain.nb[1]*h.n;plain.nb[3]=plain.nb[2];
        ggml_cuda_vram_plain_mat(ctx,&plain,b,out);
    } else if (b->ne[1]==1 && !half_prefill && getenv("GGML_CUDA_VRAM_DECODE") && strcmp(getenv("GGML_CUDA_VRAM_DECODE"),"stock-warp")==0) {
        GGML_ASSERT(h.k%512==0 && h.n%4==0);
        if(out->op_params[0]==GGML_PREC_DEFAULT) {
            mixed_mmvf_warp<<<h.n/4,128,0,stream>>>(packet,raw,static_cast<const float *>(b->data),static_cast<float *>(out->data),h.k);
        } else {
            mixed_mmvf<true><<<h.n,256,0,stream>>>(packet,raw,static_cast<const float *>(b->data),static_cast<float *>(out->data),h.k);
        }
    } else if (b->ne[1]==1 && !half_prefill && getenv("GGML_CUDA_VRAM_DECODE") && strcmp(getenv("GGML_CUDA_VRAM_DECODE"),"stock")==0) {
        if(out->op_params[0]==GGML_PREC_DEFAULT) {
            mixed_mmvf<false><<<h.n,256,0,stream>>>(packet,raw,static_cast<const float *>(b->data),static_cast<float *>(out->data),h.k);
        } else {
            mixed_mmvf<true><<<h.n,256,0,stream>>>(packet,raw,static_cast<const float *>(b->data),static_cast<float *>(out->data),h.k);
        }
    } else if (b->ne[1]==1 && !half_prefill) {
        ggml_cuda_pool_alloc<block_q8_1> xq(ctx.pool(),h.k/32);
        quantize_row_q8_1_cuda(static_cast<const float *>(b->data),nullptr,xq.get(),GGML_TYPE_Q4_K,h.k,h.k,h.k,h.k,h.k,1,1,1,stream);
        if(h.pad) {
            ggml_cuda_pool_alloc<float> partial(ctx.pool(),h.n*4);
            row_mmvq<0><<<(h.n+3)/4,128,0,stream>>>(packet,raw,xq.get(),partial.get(),h.k,h.n);
            row_mmvq<1><<<(h.n+3)/4,128,0,stream>>>(packet,raw,xq.get(),partial.get(),h.k,h.n);
            row_mmvq<2><<<(h.n+3)/4,128,0,stream>>>(packet,raw,xq.get(),partial.get(),h.k,h.n);
            row_mmvq<3><<<(h.n+3)/4,128,0,stream>>>(packet,raw,xq.get(),partial.get(),h.k,h.n);
            sum_rows<<<(h.n+255)/256,256,0,stream>>>(partial.get(),static_cast<float *>(out->data),h.n);
        } else {
            mixed_mmvq<<<(h.n+3)/4,128,0,stream>>>(packet,raw,xq.get(),static_cast<float *>(out->data),h.k,h.n);
        }
    } else {
        const unsigned tile=512, cols=unsigned(b->ne[1]);
        ggml_cuda_pool_alloc<half> xhalf(ctx.pool(),uint64_t(h.k)*cols);
        ggml_cuda_pool_alloc<half> weights(ctx.pool(),uint64_t(h.k)*tile);
        ggml_cuda_pool_alloc<half> yhalf(ctx.pool());
        if(half_prefill) {yhalf.alloc(uint64_t(tile)*cols);}
        vram_to_half<<<(h.k*cols+255)/256,256,0,stream>>>(static_cast<const float *>(b->data),xhalf.get(),h.k*cols);
        float alpha=1.f,beta=0.f;
        for(unsigned row=0;row<h.n;row+=tile) {
            unsigned rows=std::min(tile,h.n-row),groups=rows*h.k/256;
            mixed_dequant<<<groups,256,0,stream>>>(packet,raw,weights.get(),groups,row*h.k/256);
            if(half_prefill) {
                const half ah=__float2half(1.f),bh=__float2half(0.f);
                CUBLAS_CHECK(cublasGemmEx(ctx.cublas_handle(),CUBLAS_OP_T,CUBLAS_OP_N,rows,cols,h.k,
                    &ah,weights.get(),CUDA_R_16F,h.k,xhalf.get(),CUDA_R_16F,h.k,&bh,
                    yhalf.get(),CUDA_R_16F,rows,CUBLAS_COMPUTE_16F,CUBLAS_GEMM_DEFAULT_TENSOR_OP));
                vram_scatter_half<<<(rows*cols+255)/256,256,0,stream>>>(yhalf.get(),static_cast<float *>(out->data)+row,rows,cols,h.n);
            } else {
                CUBLAS_CHECK(cublasGemmEx(ctx.cublas_handle(),CUBLAS_OP_T,CUBLAS_OP_N,rows,cols,h.k,
                    &alpha,weights.get(),CUDA_R_16F,h.k,xhalf.get(),CUDA_R_16F,h.k,&beta,
                    static_cast<float *>(out->data)+row,CUDA_R_32F,h.n,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            }
        }
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}
