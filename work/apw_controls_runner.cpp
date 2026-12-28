// Standalone APW v0.3 control runner:
// - Configurable KV cache type (f32 / f16 / q8_0) and flash_attn (off / auto / on)
// - Continuous ~1 ms background DXGI VRAM peak polling across load/warmup/prefill/decode/switch
// - Teacher-forced decode-step full-logit comparison (KL, max abs err, top-1 match, top1-top2 margin)
// Leaves runtime/windows-x64/bin and llama.cpp untouched.
#define NOMINMAX
#include "llama.h"
#include "ggml-backend.h"
#include <nlohmann/json.hpp>
#include <windows.h>
#include <dxgi1_4.h>
#include <psapi.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using json = nlohmann::json;
using clock_type = std::chrono::steady_clock;
using stats_fn = void (*)(uint64_t *);
using profile_fn = void (*)(int);

static stats_fn g_stats = nullptr;
static stats_fn g_graph_stats = nullptr;
static profile_fn g_profile = nullptr;

static double seconds(clock_type::time_point start) {
    return std::chrono::duration<double>(clock_type::now() - start).count();
}

static ggml_type parse_kv_type(const std::string & s) {
    if (s == "f32" || s == "F32") return GGML_TYPE_F32;
    if (s == "f16" || s == "F16") return GGML_TYPE_F16;
    if (s == "q8_0" || s == "Q8_0") return GGML_TYPE_Q8_0;
    if (s == "q4_0" || s == "Q4_0") return GGML_TYPE_Q4_0;
    throw std::runtime_error("Unsupported KV type: " + s);
}

static llama_flash_attn_type parse_fa(const std::string & s) {
    if (s == "off" || s == "disabled") return LLAMA_FLASH_ATTN_TYPE_DISABLED;
    if (s == "on" || s == "enabled") return LLAMA_FLASH_ATTN_TYPE_ENABLED;
    if (s == "auto") return LLAMA_FLASH_ATTN_TYPE_AUTO;
    throw std::runtime_error("Unsupported flash_attn: " + s);
}

struct ContinuousMeter {
    IDXGIAdapter3 * dev = nullptr;
    std::atomic<bool> running{false};
    std::atomic<int> stage{0}; // 0=load, 1=warmup, 2=prefill, 3=decode, 4=switch
    std::atomic<uint64_t> peak_local{0};
    std::atomic<uint64_t> peak_nonlocal{0};
    std::atomic<uint64_t> stage_peak[5];
    std::atomic<uint64_t> samples{0};
    std::atomic<int> last_status{0};
    std::thread worker;

    ContinuousMeter() {
        for (int i = 0; i < 5; ++i) stage_peak[i].store(0);
        IDXGIFactory1 * f = nullptr;
        if (FAILED(CreateDXGIFactory1(__uuidof(IDXGIFactory1), reinterpret_cast<void **>(&f)))) {
            last_status.store(-1);
            return;
        }
        IDXGIAdapter1 * a = nullptr;
        for (UINT i = 0; f->EnumAdapters1(i, &a) != DXGI_ERROR_NOT_FOUND; ++i) {
            DXGI_ADAPTER_DESC1 d{};
            a->GetDesc1(&d);
            if (d.VendorId == 0x10de) {
                a->QueryInterface(__uuidof(IDXGIAdapter3), reinterpret_cast<void **>(&dev));
                a->Release();
                break;
            }
            a->Release();
        }
        f->Release();
        if (!dev) {
            last_status.store(-2);
            return;
        }
        running.store(true);
        worker = std::thread([this]() {
            while (running.load(std::memory_order_relaxed)) {
                sample_once(stage.load(std::memory_order_relaxed));
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
        });
    }

    void sample_once(int s) {
        if (!dev) return;
        DXGI_QUERY_VIDEO_MEMORY_INFO local{}, shared{};
        HRESULT st = dev->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &local);
        if (SUCCEEDED(st)) st = dev->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &shared);
        last_status.store(int(st), std::memory_order_relaxed);
        if (SUCCEEDED(st)) {
            uint64_t prev = peak_local.load(std::memory_order_relaxed);
            while (local.CurrentUsage > prev && !peak_local.compare_exchange_weak(prev, local.CurrentUsage)) {}
            uint64_t prev_s = stage_peak[s].load(std::memory_order_relaxed);
            while (local.CurrentUsage > prev_s && !stage_peak[s].compare_exchange_weak(prev_s, local.CurrentUsage)) {}
            uint64_t prev_nl = peak_nonlocal.load(std::memory_order_relaxed);
            while (shared.CurrentUsage > prev_nl && !peak_nonlocal.compare_exchange_weak(prev_nl, shared.CurrentUsage)) {}
            samples.fetch_add(1, std::memory_order_relaxed);
        }
    }

    void set_stage(int s) {
        stage.store(s, std::memory_order_relaxed);
        sample_once(s);
    }

    void stop() {
        running.store(false);
        if (worker.joinable()) worker.join();
    }

    json summary() const {
        return {
            {"continuous_peak_local", peak_local.load()},
            {"continuous_peak_nonlocal", peak_nonlocal.load()},
            {"continuous_samples", samples.load()},
            {"last_dxgi_status", last_status.load()},
            {"stage_peaks", {
                {"load", stage_peak[0].load()},
                {"warmup", stage_peak[1].load()},
                {"prefill", stage_peak[2].load()},
                {"decode", stage_peak[3].load()},
                {"switch", stage_peak[4].load()}
            }}
        };
    }

    ~ContinuousMeter() {
        stop();
        if (dev) dev->Release();
    }
};

static json point_memory(llama_context * ctx, ContinuousMeter & meter) {
    if (ctx) llama_synchronize(ctx);
    json j;
    if (meter.dev) {
        DXGI_QUERY_VIDEO_MEMORY_INFO local{}, shared{};
        HRESULT st = meter.dev->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &local);
        if (SUCCEEDED(st)) st = meter.dev->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &shared);
        j["dxgi_status"] = int(st);
        if (SUCCEEDED(st)) {
            j["local_used"] = local.CurrentUsage;
            j["nonlocal_used"] = shared.CurrentUsage;
            j["local_budget"] = local.Budget;
        }
    } else {
        j["dxgi_status"] = meter.last_status.load();
    }
    PROCESS_MEMORY_COUNTERS_EX pm{};
    pm.cb = sizeof(pm);
    if (GetProcessMemoryInfo(GetCurrentProcess(), reinterpret_cast<PROCESS_MEMORY_COUNTERS *>(&pm), sizeof(pm))) {
        j["host_working_set"] = pm.WorkingSetSize;
        j["host_private_bytes"] = pm.PrivateUsage;
    }
    if (g_stats) {
        uint64_t v[6] = {};
        g_stats(v);
        j["sidecar_resident"] = v[0];
        j["sidecar_tensors"] = v[1];
        j["sidecar_uploaded"] = v[2];
        j["host_decode_enqueues"] = v[3];
        j["host_mat_enqueues"] = v[4];
        j["ans_tables"] = v[5];
    }
    if (g_graph_stats) {
        uint64_t v[2] = {};
        g_graph_stats(v);
        j["graph_cache_peak_entries"] = v[0];
        j["graph_cache_evictions"] = v[1];
    }
    return j;
}

static void log_softmax(const float * logits, int n, std::vector<double> & out_logp, int & top1, double & margin) {
    float mx = -INFINITY;
    float mx2 = -INFINITY;
    top1 = 0;
    for (int i = 0; i < n; ++i) {
        float v = logits[i];
        if (v > mx) {
            mx2 = mx;
            mx = v;
            top1 = i;
        } else if (v > mx2) {
            mx2 = v;
        }
    }
    margin = double(mx) - double(mx2);
    double sum = 0.0;
    out_logp.resize(n);
    for (int i = 0; i < n; ++i) sum += std::exp(double(logits[i]) - double(mx));
    double lse = double(mx) + std::log(sum);
    for (int i = 0; i < n; ++i) out_logp[i] = double(logits[i]) - lse;
}

int main(int argc, char ** argv) {
    if (argc != 3) {
        std::cerr << "usage: apw-controls-runner config.json result.json\n";
        return 2;
    }
    try {
        std::ifstream input(argv[1]);
        if (!input) throw std::runtime_error("Cannot open config JSON");
        json cfg;
        input >> cfg;

        ContinuousMeter meter;
        meter.set_stage(0);

        llama_backend_init();
        ggml_backend_load_all();
        auto reg = ggml_backend_reg_by_name("CUDA");
        if (!reg) throw std::runtime_error("CUDA backend is unavailable");
        g_profile = reinterpret_cast<profile_fn>(ggml_backend_reg_get_proc_address(reg, "ggml_cuda_vram_profile"));
        auto set_stage = reinterpret_cast<profile_fn>(ggml_backend_reg_get_proc_address(reg, "ggml_cuda_vram_set_stage"));
        g_stats = reinterpret_cast<stats_fn>(ggml_backend_reg_get_proc_address(reg, "ggml_cuda_vram_stats"));
        g_graph_stats = reinterpret_cast<stats_fn>(ggml_backend_reg_get_proc_address(reg, "ggml_cuda_vram_graph_stats"));

        auto dev = ggml_backend_reg_dev_get(reg, 0);
        llama_model_tensor_buft_override override_emb[] = {
            {"token_embd.weight", ggml_backend_dev_buffer_type(dev)},
            {nullptr, nullptr}
        };
        auto mp = llama_model_default_params();
        mp.n_gpu_layers = 99;
        mp.split_mode = LLAMA_SPLIT_MODE_NONE;
        mp.tensor_buft_overrides = override_emb;

        auto begin = clock_type::now();
        std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
            llama_model_load_from_file(cfg["model"].get<std::string>().c_str(), mp), llama_model_free);
        if (!model) throw std::runtime_error("Model load failed");

        std::vector<llama_adapter_lora *> adapters;
        for (auto & path : cfg.value("adapters", json::array())) {
            auto * a = llama_adapter_lora_init(model.get(), path.get<std::string>().c_str());
            if (!a) throw std::runtime_error("Adapter load failed");
            adapters.push_back(a);
        }

        auto cp = llama_context_default_params();
        cp.n_ctx = cfg.value("context", 512);
        cp.n_batch = cfg.value("batch", 512);
        cp.n_ubatch = cfg.value("ubatch", 512);
        cp.n_seq_max = 1;
        cp.n_threads = 8;
        cp.n_threads_batch = 8;
        cp.type_k = parse_kv_type(cfg.value("type_k", "f32"));
        cp.type_v = parse_kv_type(cfg.value("type_v", "f32"));
        cp.flash_attn_type = parse_fa(cfg.value("flash_attn", "off"));
        cp.offload_kqv = true;
        cp.no_perf = false;

        std::unique_ptr<llama_context, decltype(&llama_free)> ctx(llama_init_from_model(model.get(), cp), llama_free);
        if (!ctx) throw std::runtime_error("Context initialization failed");
        double load_s = seconds(begin);

        auto * vocab = llama_model_get_vocab(model.get());
        int nv = llama_vocab_n_tokens(vocab);

        json result = {
            {"status", "running"},
            {"config", cfg},
            {"load_seconds", load_s},
            {"loaded", point_memory(ctx.get(), meter)},
            {"runs", json::array()}
        };
        auto save = [&] {
            std::ofstream out(argv[2]);
            out << result.dump(2);
        };

        auto select = [&](int p) {
            if (p < 0 || p > 2) throw std::runtime_error("Profile must be 0, 1, or 2");
            meter.set_stage(4);
            llama_synchronize(ctx.get());
            if (g_profile) g_profile(p == 1 ? 1 : 0);
            if (p == 2) {
                if (llama_set_adapters_lora(ctx.get(), nullptr, 0, nullptr) != 0)
                    throw std::runtime_error("Adapter clear failed");
            } else if (!adapters.empty()) {
                float scale = 1.f;
                auto * a = adapters.at(p);
                if (llama_set_adapters_lora(ctx.get(), &a, 1, &scale) != 0)
                    throw std::runtime_error("Adapter switch failed");
            }
            llama_memory_clear(llama_get_memory(ctx.get()), true);
        };

        auto decode = [&](std::vector<llama_token> & tokens, bool prefill) {
            if (set_stage) set_stage(prefill ? 1 : 0);
            if (llama_decode(ctx.get(), llama_batch_get_one(tokens.data(), int(tokens.size()))) != 0)
                throw std::runtime_error("Decode failed");
        };

        meter.set_stage(1);
        for (int p = 0; p < (adapters.empty() ? 1 : 2); ++p) {
            select(p);
            std::vector<llama_token> warm = {128000, 2028, 374, 264};
            meter.set_stage(2);
            decode(warm, true);
            meter.set_stage(3);
            for (int i = 0; i < cfg.value("warm_tokens", 16); ++i) {
                float * logits = llama_get_logits_ith(ctx.get(), -1);
                std::vector<llama_token> one = {int(std::max_element(logits, logits + nv) - logits)};
                decode(one, false);
            }
            llama_synchronize(ctx.get());
        }
        result["warmed"] = point_memory(ctx.get(), meter);
        save();

        const bool tf_mode = cfg.value("teacher_force", false);
        for (auto & request : cfg["requests"]) {
            begin = clock_type::now();
            int p = request.value("profile", 0);
            select(p);
            double switch_s = seconds(begin);

            std::vector<llama_token> ids = request["tokens"].get<std::vector<llama_token>>();
            if (tf_mode) {
                std::vector<llama_token> target = request["target_tokens"].get<std::vector<llama_token>>();
                if (ids.empty() || target.empty() || ids.size() > cp.n_batch || ids.size() + target.size() > llama_n_ctx(ctx.get()))
                    throw std::runtime_error("Teacher-force request exceeds batch/context limit");
                const std::string save_path = request.value("save_logits", "");
                const std::string ref_path = request.value("ref_logits", "");
                std::ofstream fout;
                std::ifstream fin;
                if (!save_path.empty()) {
                    fout.open(save_path, std::ios::binary);
                    if (!fout) throw std::runtime_error("Cannot open save_logits: " + save_path);
                }
                if (!ref_path.empty()) {
                    fin.open(ref_path, std::ios::binary);
                    if (!fin) throw std::runtime_error("Cannot open ref_logits: " + ref_path);
                }

                std::vector<float> ref_buf;
                std::vector<double> lp_ref, lp_cur;
                double max_abs = 0.0, sum_abs = 0.0, sum_kl = 0.0, max_kl = 0.0;
                double sum_margin_ref = 0.0, min_margin_mismatch = INFINITY;
                int top1_match = 0, exact_logits_count = 0, n_steps = int(target.size());
                double sum_nll = 0.0;

                meter.set_stage(2);
                begin = clock_type::now();
                decode(ids, true);
                float * logits = llama_get_logits_ith(ctx.get(), -1);
                double ttft = seconds(begin);
                meter.set_stage(3);

                for (int i = 0; i < n_steps; ++i) {
                    if (fout.is_open()) fout.write(reinterpret_cast<const char *>(logits), size_t(nv) * 4);
                    int cur_top1 = 0;
                    double cur_margin = 0.0;
                    log_softmax(logits, nv, lp_cur, cur_top1, cur_margin);
                    sum_nll -= lp_cur[target[i]];

                    if (fin.is_open()) {
                        ref_buf.resize(nv);
                        fin.read(reinterpret_cast<char *>(ref_buf.data()), size_t(nv) * 4);
                        if (!fin) throw std::runtime_error("Truncated ref_logits at step " + std::to_string(i));
                        int ref_top1 = 0;
                        double ref_margin = 0.0;
                        log_softmax(ref_buf.data(), nv, lp_ref, ref_top1, ref_margin);
                        sum_margin_ref += ref_margin;
                        if (cur_top1 == ref_top1) {
                            ++top1_match;
                        } else {
                            min_margin_mismatch = std::min(min_margin_mismatch, ref_margin);
                        }
                        double kl = 0.0;
                        bool all_eq = true;
                        for (int v = 0; v < nv; ++v) {
                            double d = std::fabs(double(logits[v]) - double(ref_buf[v]));
                            if (d > 0.0) all_eq = false;
                            if (d > max_abs) max_abs = d;
                            sum_abs += d;
                            double pr = std::exp(lp_ref[v]);
                            kl += pr * (lp_ref[v] - lp_cur[v]);
                        }
                        if (all_eq) ++exact_logits_count;
                        if (kl < 0.0) kl = 0.0;
                        sum_kl += kl;
                        if (kl > max_kl) max_kl = kl;
                    }
                    if (i + 1 < n_steps) {
                        std::vector<llama_token> one = {target[i]};
                        decode(one, false);
                        logits = llama_get_logits_ith(ctx.get(), -1);
                    }
                }
                json row = {
                    {"id", request["id"]},
                    {"profile", p},
                    {"input_tokens", ids.size()},
                    {"steps", n_steps},
                    {"first_token_s", ttft},
                    {"mean_nll", sum_nll / n_steps},
                    {"memory", point_memory(ctx.get(), meter)}
                };
                if (!ref_path.empty()) {
                    row["max_abs_err"] = max_abs;
                    row["mean_abs_err"] = sum_abs / (double(n_steps) * double(nv));
                    row["mean_kl"] = sum_kl / n_steps;
                    row["max_kl"] = max_kl;
                    row["top1_match"] = top1_match;
                    row["exact_logit_steps"] = exact_logits_count;
                    row["mean_top1_top2_margin_ref"] = sum_margin_ref / n_steps;
                    if (std::isfinite(min_margin_mismatch)) row["min_ref_margin_on_mismatch"] = min_margin_mismatch;
                }
                result["runs"].push_back(row);
                save();
                std::cout << "TF_RUN " << request["id"] << " nll=" << (sum_nll / n_steps) << "\n" << std::flush;
                continue;
            }

            if (ids.empty() || ids.size() > cp.n_batch || ids.size() + cfg.value("new_tokens", 64) > llama_n_ctx(ctx.get()))
                throw std::runtime_error("Request exceeds runner batch/context limit");

            meter.set_stage(2);
            begin = clock_type::now();
            decode(ids, true);
            float * logits = llama_get_logits_ith(ctx.get(), -1);
            llama_token token = int(std::max_element(logits, logits + nv) - logits);
            double ttft = seconds(begin);

            std::vector<llama_token> answer;
            std::string text;
            int steps = 0;
            int limit = cfg.value("new_tokens", 64);
            bool stop = cfg.value("stop_eos", false);
            meter.set_stage(3);
            begin = clock_type::now();
            for (int i = 0; i < limit; ++i) {
                if (stop && llama_vocab_is_eog(vocab, token)) break;
                answer.push_back(token);
                char buffer[512];
                int n = llama_token_to_piece(vocab, token, buffer, sizeof(buffer), 0, false);
                if (n > 0) text.append(buffer, n);
                if (i + 1 < limit) {
                    std::vector<llama_token> one = {token};
                    decode(one, false);
                    logits = llama_get_logits_ith(ctx.get(), -1);
                    token = int(std::max_element(logits, logits + nv) - logits);
                    ++steps;
                }
            }
            double dt = seconds(begin);
            json row = {
                {"id", request["id"]},
                {"profile", p},
                {"input_tokens", ids.size()},
                {"tokens", answer},
                {"text", text},
                {"switch_s", switch_s},
                {"first_token_s", ttft},
                {"decode_s", dt},
                {"decode_steps", steps},
                {"tokens_per_second", dt > 0 ? steps / dt : 0.0},
                {"memory", point_memory(ctx.get(), meter)}
            };
            result["runs"].push_back(row);
            save();
            std::cout << "CTRL_RUN " << request["id"] << " " << (dt > 0 ? steps / dt : 0.0) << " " << row["memory"]["local_used"] << "\n" << std::flush;
        }

        meter.stop();
        result["continuous_vram"] = meter.summary();
        result["status"] = "completed";
        save();
        return 0;
    } catch (const std::exception & e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
}
