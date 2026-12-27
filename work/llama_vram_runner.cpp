#include "llama.h"
#include "ggml-backend.h"
#include <nlohmann/json.hpp>
#include <windows.h>
#include <dxgi1_4.h>
#include <psapi.h>
#include <algorithm>
#include <chrono>
#include <fstream>
#include <iostream>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <vector>

using json = nlohmann::json;
using clock_type = std::chrono::steady_clock;
using stats_fn = void (*)(uint64_t *);
using profile_fn = void (*)(int);
static stats_fn stats = nullptr;
static stats_fn graph_stats = nullptr;
static profile_fn profile = nullptr;

static double seconds(clock_type::time_point start) { return std::chrono::duration<double>(clock_type::now()-start).count(); }
static json memory(llama_context * ctx) {
    if (ctx) { llama_synchronize(ctx); }
    json j;
    IDXGIFactory1 * f = nullptr;
    HRESULT status = CreateDXGIFactory1(__uuidof(IDXGIFactory1),reinterpret_cast<void **>(&f));
    if (SUCCEEDED(status)) {
        IDXGIAdapter1 * a = nullptr;
        for (unsigned i=0; f->EnumAdapters1(i,&a)!=DXGI_ERROR_NOT_FOUND; ++i) {
            DXGI_ADAPTER_DESC1 d; a->GetDesc1(&d);
            if (d.VendorId==0x10de) {
                IDXGIAdapter3 * a3=nullptr;
                status=a->QueryInterface(__uuidof(IDXGIAdapter3),reinterpret_cast<void **>(&a3));
                if (SUCCEEDED(status)) {
                    DXGI_QUERY_VIDEO_MEMORY_INFO local={},shared={};
                    status=a3->QueryVideoMemoryInfo(0,DXGI_MEMORY_SEGMENT_GROUP_LOCAL,&local);
                    if (SUCCEEDED(status)) { status=a3->QueryVideoMemoryInfo(0,DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL,&shared); }
                    if (SUCCEEDED(status)) { j["local_used"]=local.CurrentUsage; j["nonlocal_used"]=shared.CurrentUsage; j["local_budget"]=local.Budget; }
                    a3->Release();
                }
                a->Release();break;
            }
            a->Release();
        }
        f->Release();
    }
    j["dxgi_status"]=status;
    PROCESS_MEMORY_COUNTERS_EX pm={}; pm.cb=sizeof(pm);
    if (GetProcessMemoryInfo(GetCurrentProcess(),reinterpret_cast<PROCESS_MEMORY_COUNTERS *>(&pm),sizeof(pm))) {
        j["host_working_set"]=pm.WorkingSetSize;j["host_private_bytes"]=pm.PrivateUsage;
    }
    if (stats) {
        uint64_t v[6]={};stats(v);
        j["sidecar_resident"]=v[0];j["sidecar_tensors"]=v[1];j["sidecar_uploaded"]=v[2];
        j["host_decode_enqueues"]=v[3];j["host_mat_enqueues"]=v[4];j["ans_tables"]=v[5];
    }
    if (graph_stats) {
        uint64_t v[2]={};graph_stats(v);j["graph_cache_peak_entries"]=v[0];j["graph_cache_evictions"]=v[1];
    }
    return j;
}

int main(int argc,char ** argv) {
    if (argc!=3) { std::cerr<<"usage: llama-vram-runner configuration.json results.json\n";return 2; }
    try {
        std::ifstream input(argv[1]);json cfg;input>>cfg;
        llama_backend_init();ggml_backend_load_all();
        auto reg=ggml_backend_reg_by_name("CUDA");
        if (!reg) { throw std::runtime_error("CUDA backend is unavailable"); }
        profile=reinterpret_cast<profile_fn>(ggml_backend_reg_get_proc_address(reg,"ggml_cuda_vram_profile"));
        auto set_stage=reinterpret_cast<profile_fn>(ggml_backend_reg_get_proc_address(reg,"ggml_cuda_vram_set_stage"));
        stats=reinterpret_cast<stats_fn>(ggml_backend_reg_get_proc_address(reg,"ggml_cuda_vram_stats"));
        graph_stats=reinterpret_cast<stats_fn>(ggml_backend_reg_get_proc_address(reg,"ggml_cuda_vram_graph_stats"));
        auto dev=ggml_backend_reg_dev_get(reg,0);
        llama_model_tensor_buft_override override[]={{"token_embd.weight",ggml_backend_dev_buffer_type(dev)},{nullptr,nullptr}};
        auto mp=llama_model_default_params();mp.n_gpu_layers=99;mp.split_mode=LLAMA_SPLIT_MODE_NONE;mp.tensor_buft_overrides=override;
        auto begin=clock_type::now();
        std::unique_ptr<llama_model,decltype(&llama_model_free)> model(llama_model_load_from_file(cfg["model"].get<std::string>().c_str(),mp),llama_model_free);
        if (!model) { throw std::runtime_error("Model load failed"); }
        std::vector<llama_adapter_lora *> adapters;
        for (auto & path:cfg.value("adapters",json::array())) {
            auto * a=llama_adapter_lora_init(model.get(),path.get<std::string>().c_str());
            if (!a) { throw std::runtime_error("Adapter load failed"); }adapters.push_back(a);
        }
        auto cp=llama_context_default_params();cp.n_ctx=cfg.value("context",512);cp.n_batch=cfg.value("batch",256);cp.n_ubatch=cfg.value("ubatch",128);cp.n_seq_max=1;
        cp.n_threads=8;cp.n_threads_batch=8;cp.type_k=GGML_TYPE_F32;cp.type_v=GGML_TYPE_F32;
        cp.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_DISABLED;cp.offload_kqv=true;cp.no_perf=false;
        std::unique_ptr<llama_context,decltype(&llama_free)> ctx(llama_init_from_model(model.get(),cp),llama_free);
        if (!ctx) { throw std::runtime_error("Context initialization failed"); }
        auto * vocab=llama_model_get_vocab(model.get());int nv=llama_vocab_n_tokens(vocab);
        json result={{"status","running"},{"config",cfg},{"load_seconds",seconds(begin)},{"loaded",memory(ctx.get())},{"runs",json::array()}};
        auto save=[&] { std::ofstream out(argv[2]);out<<result.dump(2); };
        if(cfg.contains("validate_native_dir")) {
            auto validate=reinterpret_cast<void (*)(const char *,uint64_t *,double *)>(ggml_backend_reg_get_proc_address(reg,"ggml_cuda_vram_validate"));
            if(!validate){throw std::runtime_error("GPU validator unavailable");}
            uint64_t counts[5]={};double errors[3]={};validate(cfg["validate_native_dir"].get<std::string>().c_str(),counts,errors);
            result["validation"]={{"native_bytes_checked",counts[0]},{"native_bytes_mismatch",counts[1]},{"fp16_values_checked",counts[2]},{"fp16_mismatch",counts[3]},{"dot_rows",counts[4]},{"dot_max_absolute_error",errors[0]},{"dot_squared_error",errors[1]},{"dot_reference_squared",errors[2]}};
            save();if(counts[1] || counts[3]){throw std::runtime_error("GPU lossless validation failed");}
        }
        auto select=[&](int p) {
            if (p<0 || p>2) { throw std::runtime_error("Profile must be 0 (code), 1 (math), or 2 (base)"); }
            llama_synchronize(ctx.get());
            if (profile) { profile(p==1 ? 1 : 0); }
            if (p==2) {
                if (llama_set_adapters_lora(ctx.get(),nullptr,0,nullptr)!=0) { throw std::runtime_error("Adapter clear failed"); }
            } else if (!adapters.empty()) {
                float scale=1.f;auto * a=adapters.at(p);
                if (llama_set_adapters_lora(ctx.get(),&a,1,&scale)!=0) { throw std::runtime_error("Adapter switch failed"); }
            }
            llama_memory_clear(llama_get_memory(ctx.get()),true);
        };
        auto decode=[&](std::vector<llama_token> & tokens, bool prefill=false) {
            if(set_stage) {set_stage(prefill ? 1 : 0);}
            if (llama_decode(ctx.get(),llama_batch_get_one(tokens.data(),int(tokens.size())))!=0) { throw std::runtime_error("Decode failed"); }
        };
        for (int p=0;p<(adapters.empty()?1:2);++p) {
            select(p);std::vector<llama_token> warm={128000,2028,374,264};decode(warm,true);
            for(int i=0;i<cfg.value("warm_tokens",32);++i) {
                float * logits=llama_get_logits_ith(ctx.get(),-1);
                std::vector<llama_token> one={int(std::max_element(logits,logits+nv)-logits)};decode(one);
            }
            llama_synchronize(ctx.get());
        }
        result["warmed"]=memory(ctx.get());save();
        for (auto & request:cfg["requests"]) {
            begin=clock_type::now();int p=request.value("profile",0);select(p);double switch_s=seconds(begin);
            std::vector<llama_token> ids=request["tokens"].get<std::vector<llama_token>>();
            if (ids.empty() || ids.size()>cp.n_batch || ids.size()+cfg.value("new_tokens",64)>llama_n_ctx(ctx.get())) { throw std::runtime_error("Request exceeds runner batch/context limit"); }
            begin=clock_type::now();decode(ids,true);float * logits=llama_get_logits_ith(ctx.get(),-1);
            llama_token token=int(std::max_element(logits,logits+nv)-logits);double ttft=seconds(begin);
            std::vector<int> top(nv);std::iota(top.begin(),top.end(),0);std::partial_sort(top.begin(),top.begin()+10,top.end(),[&](int a,int b){return logits[a]>logits[b];});top.resize(10);
            json first=json::array();for(int id:top){first.push_back({{"id",id},{"logit",logits[id]}});}
            if (request.contains("logits_path")) {std::ofstream lf(request["logits_path"].get<std::string>(),std::ios::binary);lf.write(reinterpret_cast<char *>(logits),nv*4);}
            std::vector<llama_token> answer;std::string text;int steps=0;begin=clock_type::now();
            int limit=cfg.value("new_tokens",64);bool stop=cfg.value("stop_eos",false);
            for(int i=0;i<limit;++i) {
                if(stop && llama_vocab_is_eog(vocab,token)){break;}
                answer.push_back(token);char buffer[512];int n=llama_token_to_piece(vocab,token,buffer,sizeof(buffer),0,false);if(n>0){text.append(buffer,n);}
                if(i+1<limit) {std::vector<llama_token> one={token};decode(one);logits=llama_get_logits_ith(ctx.get(),-1);token=int(std::max_element(logits,logits+nv)-logits);++steps;}
            }
            double dt=seconds(begin);json row={{"id",request["id"]},{"profile",p},{"input_tokens",ids.size()},{"tokens",answer},{"text",text},{"switch_s",switch_s},{"first_token_s",ttft},{"decode_s",dt},{"decode_steps",steps},{"tokens_per_second",steps/dt},{"first_top",first},{"memory",memory(ctx.get())}};
            result["runs"].push_back(row);save();std::cout<<"LLAMA_VRAM_RUN "<<request["id"]<<" "<<steps/dt<<" "<<row["memory"]["local_used"]<<"\n"<<std::flush;
        }
        result["status"]="completed";save();llama_perf_context_print(ctx.get());
        return 0;
    } catch(const std::exception & e) { std::cerr<<e.what()<<"\n";return 1; }
}
