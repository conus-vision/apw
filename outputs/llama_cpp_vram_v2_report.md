# APW v0.2 benchmark results

December 27, 2026. Llama 3.1 8B Instruct on a single RTX 4090 running Windows.

The target was to save 30% of working VRAM, generate about 125 tokens/s and match the expanded mixed model. No configuration met all three targets. `fast` came close to the throughput target at 19.36% savings. `exact` matched all seven reference responses. `budget3` reached 30.15% savings with additional losses on both tasks.

## Short prompts

| Configuration | Median tok/s | Range (tok/s) | VRAM (GB) | VRAM saved | Median time to first token (ms) |
|---|---:|---:|---:|---:|---:|
| Original Q4_K_M | 126.68 | 121.90 to 129.20 | 5.536 | 0.00% | 23.10 |
| APW fast | 119.25 | 115.37 to 123.21 | 4.465 | 19.36% | 74.37 |
| APW exact | 92.74 | 91.28 to 95.85 | 4.465 | 19.36% | 78.20 |
| APW budget3 | 129.39 | 125.83 to 130.29 | 3.867 | 30.15% | 81.39 |

[Benchmark summary](../outputs/llama_vram_v2_final_bench_summary.json) · [CSV](../outputs/apw_v2_results.csv) · Raw runs for [Q4](../outputs/llama_vram_run_v2_final_original.json), [fast](../outputs/llama_vram_run_v2_final_fast.json), [exact](../outputs/llama_vram_run_v2_final_exact.json) and [budget3](../outputs/llama_vram_run_v2_final_budget3.json)

Each configuration ran two prompts three times with the same final DLL. Inputs contained 31 or 32 tokens. Greedy decoding generated 128 tokens per request with EOS stopping disabled. Throughput covers the 127 steps after the first token. First-token latency includes prompt processing.

The runner used a 512-token context, F32 keys and values, flash attention off, 33/33 layers plus embeddings on the GPU, a one-graph cache limit and 32 warmup steps per profile. Both adapters stayed resident for APW. The build used CUDA 13.2.51, driver 621.47, MSVC 14.44 and sm_89. Runs were sequential on a workstation shared with other processes. The ranges show observed variation across six requests.

VRAM is the largest DXGI Local CurrentUsage sample after loading, warmup and each request. One GB is 10^9 bytes. These readings include weights, indexes, Q4 patches, adapters, KV cache, CUDA graphs, context and temporary allocations present at sampling time. **Short peaks between samples may be higher.** Nonlocal usage was about 88.1 MB and is reported separately. All main weights stayed on the GPU. The sidecar upload counter did not increase after loading.

An intermediate build reached 96.11 tok/s in `exact`. The table uses the final measurement after explicit warp synchronization.

## Long prompts

The runner allocated 8,192 tokens of context. The independent reference used an FP16 expansion of the same mixed weights and the corresponding LoRA. Programming used `recovery_base_protected30.gguf` and arithmetic used `group_mixed_trial.gguf`. This comparison tests the implementation of packed inference. The Q4 baseline measures the effects of changing the model.

| Request | Input tokens | Exact tok/s | Matching output tokens |
|---|---:|---:|---:|
| original_problem | 232 | 90.15 | 128/128 |
| profile0_length1024 | 1,011 | 84.13 | 128/128 |
| profile0_length2048 | 2,037 | 79.36 | 128/128 |
| profile0_length4096 | 4,089 | 70.22 | 128/128 |
| profile1_length1024 | 1,006 | 76.25 | 128/128 |
| profile1_length2048 | 2,041 | 74.08 | 128/128 |
| profile1_length4096 | 4,088 | 63.26 | 128/128 |

The [final exact run](../outputs/llama_vram_run_v2_long_exact_final.json) also matched the top ten logits and their values at the first step. Later checks compared token IDs only. These tests cover two templates at three lengths and one earlier failure. They give no guarantee for arbitrary inputs or hardware.

With stock prefill, [fast](../outputs/llama_vram_run_v2_long_fast.json) matched four complete responses. The other three shared prefixes of 125, 64 and 84 tokens with the reference. A greedy sequence can diverge after one differing token. The prefix length alone says little about answer quality.

APW used up to 6.568 GB against 7.640 GB for [original Q4](../outputs/llama_vram_run_v2_long_original.json). The larger KV cache reduced the relative savings to about 14%. Even Q4 generated about 89 tok/s with roughly 4,096 input tokens.

## Answer quality

| Configuration | Python correct / 64 | Arithmetic correct / 64 | Previously correct Q4 answers lost (Python / arithmetic) |
|---|---:|---:|---:|
| Original Q4_K_M | 40 | 46 | 0 / 0 |
| APW fast | 51 | 52 | 3 / 4 |
| APW exact | 51 | 52 | 3 / 4 |
| APW budget3 | 49 | 49 | 5 / 7 |

The last column compares `correct` by question ID in the [Q4 answers](../outputs/llama_vram_v2_original_quality_summary.json) and [APW answers](../outputs/llama_vram_v2_quality_summary.json). The stored `previous_correct` field uses an earlier experiment as its reference. A higher total can hide a lost answer. For example, `fast` gained 14 Python answers and lost three relative to Q4.

These are 128 synthetic questions from an existing holdout set. The adapters trained on similar tasks. No new training took place in this iteration. An earlier Q4 run scored 41 and 46. This table uses the rerun on the current build. The set has seen repeated use, so future tuning needs a fresh, independent test. The results cannot establish broad programming ability, mathematical accuracy or retention of unrelated facts.

`budget3` requantizes the 33 remaining Q6_K matrices to Q3_K, saving 598,425,600 weight bytes. It copies the other GGUF tensors bit for bit and keeps the 80 mixed FFN packets intact. Relative to `fast`, it lost two Python answers and four arithmetic answers, gaining one arithmetic answer. It remains a benchmark experiment outside the chat CLI.

## Why the numerical results changed

The earlier prefill path used 512-row tiles and cuBLAS with F32 accumulation. The stock FP16 path on this GPU used different compute types and algorithms. Changing GEMM dimensions also affected rounding. Even tiles with F16 output missed the first token of the failing prompt.

Prefill now expands one matrix at a time and calls the stock llama.cpp dispatcher. The runner sizes the batch to the input and checks context capacity. The CUDA graph key distinguishes prefill from decode even when both handle one token.

During generation, the fused MMVF kernel decodes pairs in registers. A warp handles one row and a CUDA block handles four rows. Eight independent accumulators per lane preserve the reference's 256-thread accumulation and reduction order. Ternary pairs use FP16 bit patterns, while Q2, Q3 and Q4 have dedicated decoders and paired loads. The kernel uses explicit warp synchronization and has an F32 fallback.

`fast` still uses Q8_1 activations and DP4A or native vector dot products. `exact` follows the current FP16 reference arithmetic. Matching that particular accumulation order makes it reproducible on the tested setup, without establishing that it minimizes numerical error.

## Validation

The [final checks](../outputs/llama_vram_v2_final_checks.json) recorded the following results.

| Check | Result |
|---|---|
| Native and ANS packets | 1,368,899,842 bytes per codec, zero mismatches |
| Paired decoder across both task profiles | 10,508,288 FP16 values checked, zero mismatches |
| Q8 vector dot products against CPU | 5,120 rows, maximum absolute error 1.24e-6 |
| Stock `test-backend-ops` | 102/102 selected `MUL_MAT` tests passed |
| Final versus preceding exact build | All 129 requests matched, including the repeated request after profile switches |
| Final versus independent expanded model | All seven sequences matched |

The Q8 check uses a CPU implementation of the same calculation. It does not test equality with FP16 MMVF.

## What reduced memory use?

Most of the gain came from assigning lower precision to less sensitive groups, keeping the packets in VRAM and unpacking them inside the matrix kernel. Both profiles run the same dense model. Their adapters and Q4 patches change the computation without skipping layers or partitioning knowledge by topic.

In the [earlier llama.cpp benchmark](../outputs/llama_cpp_vram_report.md), separate ANS decoding saved 21.0% at about 31 tok/s. Native packets saved 20.4% at 124.8 tok/s. The best earlier contextual rANS archive, including both adapters, was 3.5107 GB, **28.66% smaller** than the original GGUF. Archive size measures storage. It cannot predict working VRAM or GPU throughput.

See [reproduction instructions](../docs/REPRODUCIBILITY.md) for the checkpoint hash and pinned backend. The full private snapshot retains earlier measurements. Run one request at a time and clear the KV cache on profile changes.
