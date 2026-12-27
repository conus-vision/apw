// Local calibration and GGUF requantization for APW Studio.
#define NOMINMAX
#include <windows.h>
#include <dxgi1_4.h>
#include "llama.h"
#include "ggml-backend.h"
#include <nlohmann/json.hpp>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <numeric>
#include <thread>
#include <unordered_map>
#include <vector>
using json = nlohmann::json;
using namespace std;
namespace fs = std::filesystem;

static void require(bool ok, const string &msg) {
    if (!ok) throw runtime_error(msg);
}

struct Meter {
    IDXGIAdapter3 *device = nullptr;
    uint64_t peak = 0;
    Meter() {
        IDXGIFactory1 *factory = nullptr;
        require(SUCCEEDED(CreateDXGIFactory1(IID_PPV_ARGS(&factory))), "DXGI unavailable");
        IDXGIAdapter1 *adapter = nullptr;
        for (UINT i=0; SUCCEEDED(factory->EnumAdapters1(i,&adapter)); ++i) {
            DXGI_ADAPTER_DESC1 d{};
            adapter->GetDesc1(&d);
            if (d.VendorId==0x10de) adapter->QueryInterface(IID_PPV_ARGS(&device));
            adapter->Release();
            if (device) break;
        }
        factory->Release();
        require(device!=nullptr,"No NVIDIA adapter");
    }
    void sample() {
        DXGI_QUERY_VIDEO_MEMORY_INFO usage{};
        require(SUCCEEDED(device->QueryVideoMemoryInfo(0,DXGI_MEMORY_SEGMENT_GROUP_LOCAL,&usage)),
                "Cannot sample GPU memory");
        peak = max<uint64_t>(peak,usage.CurrentUsage);
    }
    ~Meter() {if(device) device->Release();}
};

struct Moment {
    vector<float> x;
    double weight = 0, y = 0;
};
struct Calibration {
    unordered_map<string,Moment> rows;
    double priority = 0;
    vector<float> buffer;
    bool invalid = false;
};

static bool collect(ggml_tensor *t, bool ask, void *user) {
    auto &cal = *static_cast<Calibration*>(user);
    if (!cal.priority || t->op!=GGML_OP_MUL_MAT) return false;
    const auto hit = cal.rows.find(t->src[0]->name);
    if (hit==cal.rows.end()) return false;
    if (ask) return true;
    auto &m = hit->second;
    const auto x = t->src[1];
    if (x->type!=GGML_TYPE_F32 || t->type!=GGML_TYPE_F32 ||
        !ggml_is_contiguous(x) || !ggml_is_contiguous(t) || x->ne[0]!=int64_t(m.x.size())) {
        cal.invalid=true;
        return true;
    }
    auto &buf = cal.buffer;
    buf.resize(ggml_nelements(x));
    ggml_backend_tensor_get(x,buf.data(),0,buf.size()*4);
    const float scale = float(cal.priority * m.x.size() / buf.size());
    for (size_t i=0; i<buf.size(); i+=m.x.size()) {
        for (size_t j=0; j<m.x.size(); ++j) m.x[j] += scale * buf[i+j] * buf[i+j];
    }
    buf.resize(ggml_nelements(t));
    ggml_backend_tensor_get(t,buf.data(),0,buf.size()*4);
    m.y += cal.priority * inner_product(buf.begin(),buf.end(),buf.begin(),0.0) / buf.size();
    m.weight += cal.priority;
    return true;
}

static vector<float> read_rows(ifstream &source, const json &r, int start, int count) {
    const int k=r["shape"][0];
    const auto type=ggml_type(r["typ"].get<int>());
    const size_t stride=ggml_row_size(type,k);
    require(stride*r["shape"][1].get<size_t>()==r["size"].get<size_t>(), "Bad GGUF row width");
    vector<uint8_t> data(count*stride);
    source.seekg(r["absolute"].get<int64_t>()+start*stride);
    source.read((char*)data.data(),data.size());
    require(bool(source),"Source read failed");
    vector<float> values(size_t(count)*k);
    if (type==GGML_TYPE_F32) memcpy(values.data(),data.data(),data.size());
    else {
        const auto convert=ggml_get_type_traits(type)->to_float;
        require(convert!=nullptr, "No dequantizer for this tensor");
        convert(data.data(),values.data(),values.size());
    }
    return values;
}

static vector<uint8_t> quant(const vector<float> &values, ggml_type type,
                             const vector<float> &weights, int workers) {
    const int cols=int(weights.size()), n=int(values.size()/cols);
    const size_t stride=ggml_row_size(type,cols);
    vector<uint8_t> output(stride*n);
    vector<thread> threads;
    atomic<bool> failed(false);
    auto worker=[&](int i) {
        const int start=i*n/workers, end=(i+1)*n/workers;
        if(start==end) return;
        size_t written=ggml_quantize_chunk(type, values.data()+size_t(start)*cols,
                         output.data()+start*stride,0,end-start,cols,weights.data());
        if(written!=stride*(end-start)) failed=true;
    };
    for(int i=1;i<workers;++i) threads.emplace_back(worker,i);
    worker(0);
    for(auto &th:threads) th.join();
    require(!failed,"Quantizer returned a truncated block");
    return output;
}

static void measure(Calibration &cal, const json &cfg, json &result) {
    require(!cal.invalid,"Incompatible activation layout");
    ifstream source(fs::u8path(cfg["model"].get<string>()),ios::binary);
    ofstream file("moments.bin",ios::binary);
    for(auto &r:cfg["matrices"]) {
        string name=r["name"];
        auto &m=cal.rows.at(name);
        require(m.weight>0 && m.y>0 && isfinite(m.y),"Missing activation data for "+name);
        double mean=accumulate(m.x.begin(),m.x.end(),0.0)/m.x.size();
        require(isfinite(mean)&&mean>0,"Invalid activation data");
        for(auto &x:m.x) x=float(max(x/mean,1e-8));
        file.write((char*)m.x.data(),m.x.size()*4);
        // Sample rows across the matrix, measure error against the original decoded weights.
        vector<float> values;
        const int n=r["shape"][1];
        for(int j=0;j<8;++j) {
            auto block=read_rows(source,r,j*n/8,8);
            values.insert(values.end(),block.begin(),block.end());
        }
        vector<float> restored(values.size());
        vector<double> costs{0};
        for(auto type:{GGML_TYPE_Q3_K,GGML_TYPE_Q2_K}) {
            auto data=quant(values,type,m.x,1);
            ggml_get_type_traits(type)->to_float(data.data(),restored.data(),values.size());
            double e=0;
            for(size_t i=0;i<values.size();++i) {
                double delta=values[i]-restored[i];
                e+=m.x[i%m.x.size()]*delta*delta;
            }
            costs.push_back(e*mean/(64*m.y));
        }
        result["costs"][name]=costs;
    }
    file.close();
    require(bool(file),"Failed to write activation statistics");
}

static void compress(const json &cfg) {
    ifstream source(fs::u8path(cfg["model"].get<string>()),ios::binary);
    ifstream file("moments.bin",ios::binary);
    int index=0;
    for(auto &r:cfg["matrices"]) {
        int k=r["shape"][0], n=r["shape"][1], bits=r["bits"];
        vector<float> importance(k);
        file.read((char*)importance.data(),k*4);
        require(bool(file),"Truncated activation statistics");
        string name="blocks/"+to_string(index++)+".bin";
        if(bits==0) continue;
        const auto type=bits==3?GGML_TYPE_Q3_K:GGML_TYPE_Q2_K;
        ofstream target(name,ios::binary);
        for(int i=0;i<n;i+=1024) {
            auto values=read_rows(source,r,i,min(1024,n-i));
            auto blob=quant(values,type,importance,8);
            target.write((char*)blob.data(),blob.size());
        }
        target.close();
        require(bool(target),"Failed to save "+name);
        cout<<"Wrote "<<name<<endl;
    }
}

static void evaluate(const json &cfg, json &result) {
    Meter meter;
    auto reg=ggml_backend_reg_by_name("CUDA");
    require(reg!=nullptr,"CUDA backend unavailable");
    auto mp=llama_model_default_params();
    mp.n_gpu_layers=999;
    mp.split_mode=LLAMA_SPLIT_MODE_NONE;
    unique_ptr<llama_model,decltype(&llama_model_free)> model(
        llama_model_load_from_file(cfg["model"].get<string>().c_str(),mp),llama_model_free);
    require(bool(model),"Model load failed. Check the GGUF and free GPU memory.");
    auto vocab=llama_model_get_vocab(model.get());
    Calibration cal;
    const bool calibrate=cfg.contains("matrices");
    if(calibrate) for(auto &r:cfg["matrices"]) {
        cal.rows[r["name"].get<string>()].x.resize(r["shape"][0].get<int>());
    }
    auto cp=llama_context_default_params();
    cp.n_ctx=512; cp.n_batch=384; cp.n_ubatch=384; cp.n_seq_max=1;
    cp.n_threads=8; cp.n_threads_batch=8;
    cp.type_k=cp.type_v=GGML_TYPE_F32;
    cp.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_DISABLED;
    auto context=[&](bool capture) {
        cp.cb_eval=capture?collect:nullptr;
        cp.cb_eval_user_data=capture?&cal:nullptr;
        auto p=llama_init_from_model(model.get(),cp);
        require(p!=nullptr,"Context creation failed");
        return unique_ptr<llama_context,decltype(&llama_free)>(p,llama_free);
    };
    auto ctx=context(false);
    auto tokenize=[&](const string &text, bool special) {
        vector<llama_token> ids(384);
        int count=llama_tokenize(vocab,text.data(),int(text.size()),ids.data(),int(ids.size()),special,special);
        require(count>0,"A prompt exceeds 384 tokens or tokenization failed");
        ids.resize(count);
        return ids;
    };
    auto decode=[&](vector<llama_token> ids) {
        require(!ids.empty() && ids.size()<=384,"Invalid token count");
        llama_memory_clear(llama_get_memory(ctx.get()),true);
        require(llama_decode(ctx.get(),llama_batch_get_one(ids.data(),int(ids.size())))==0,"Decode failed");
        llama_synchronize(ctx.get());
        return llama_get_logits_ith(ctx.get(),-1);
    };
    meter.sample();
    if(cfg.contains("prompt")) {
        string prompt=cfg.at("prompt");
        auto tmpl=llama_model_chat_template(model.get(),nullptr);
        llama_chat_message message{"user",prompt.c_str()};
        vector<char> buffer(65536);
        int n=tmpl?llama_chat_apply_template(tmpl,&message,1,true,buffer.data(),int(buffer.size())):-1;
        if(n>0 && n<int(buffer.size())) prompt=string(buffer.data(),n);
        char arch[64]={};
        llama_model_meta_val_str(model.get(),"general.architecture",arch,sizeof(arch));
        if (n>0 && (string(arch)=="qwen35" || string(arch)=="qwen3")) {
            if (prompt.find("<think>")==string::npos) prompt+="<think>\n";
            if (prompt.find("</think>")==string::npos) prompt+="\n</think>\n\n";
        }
        auto ids=tokenize(prompt,true);
        float *logits=decode(ids);
        string text;
        for(int i=0;i<128;++i) {
            llama_token id=llama_token(max_element(logits,logits+llama_vocab_n_tokens(vocab))-logits);
            if(llama_vocab_is_eog(vocab,id)) break;
            char piece[4096];
            int len=llama_token_to_piece(vocab,id,piece,sizeof(piece),0,false);
            if(len>0) text.append(piece,len);
            require(llama_decode(ctx.get(),llama_batch_get_one(&id,1))==0,"Generation failed");
            logits=llama_get_logits_ith(ctx.get(),-1);
        }
        result["text"]=text;
        return;
    }
    // The same prefix and two candidate continuations are used in both passes.
    for(auto &q:cfg.at("questions")) {
        auto prefix=tokenize("Question: "+q["question"].get<string>()+"\nAnswer:",true);
        auto a=tokenize(" "+q["expected"].get<string>(),false);
        auto b=tokenize(" "+q["other"].get<string>(),false);
        // A newline distinguishes a complete answer from a longer continuation.
        if (equal(a.begin(),a.begin()+min(a.size(),b.size()),b.begin())) {
            a=tokenize(" "+q["expected"].get<string>()+"\n",false);
            b=tokenize(" "+q["other"].get<string>()+"\n",false);
        }
        size_t j=0;
        while(j<min(a.size(),b.size()) && a[j]==b[j]) prefix.push_back(a[j++]);
        require(j<min(a.size(),b.size()),"Candidates must have distinct token continuations");
        auto logits=decode(prefix);
        const double gap=double(logits[a[j]])-logits[b[j]];
        require(isfinite(gap),"Non-finite output logits");
        result["margins"][q["id"].get<string>()]=gap;
        meter.sample();
    }
    result["peak"]=meter.peak;
    auto stats=reinterpret_cast<void(*)(uint64_t*)>(ggml_backend_reg_get_proc_address(reg,"ggml_cuda_vram_stats"));
    uint64_t v[6]={};
    if(stats) stats(v);
    result["packets"]=v[1]; result["packet_bytes"]=v[0]; result["kernels"]=v[4];
    if(calibrate) {
        ctx.reset();
        ctx=context(true);
        for(auto &row:cfg["examples"]) {
            cal.priority=row["weight"];
            decode(tokenize(row["text"],true));
        }
        ctx.reset();
        measure(cal,cfg,result);
    }
}

int main(int argc,char **argv) {
    try {
        require(argc==3,"Usage: studio-probe config.json result.json");
        json cfg,result=json::object();
        ifstream(argv[1])>>cfg;
        llama_backend_init();
        ggml_backend_load_all();
        if(cfg.value("quantize",false)) compress(cfg);
        else evaluate(cfg,result);
        llama_backend_free();
        ofstream out(argv[2]);
        out<<result.dump(2,' ',false,json::error_handler_t::replace);
        out.close();
        require(bool(out),"Could not write output");
        return 0;
    } catch(const exception &e) {
        cerr<<"Studio: "<<e.what()<<endl;
        return 1;
    }
}
