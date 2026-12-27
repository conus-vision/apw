# Packed weights in llama.cpp on an RTX 4090

December 27, 2026. Historical v1 benchmark. For the later prefill fix and exact decoder, see [APW v0.2](../docs/RESULTS.md).

The private CUDA backend generated 124.8 tok/s on Llama 3.1 8B, 92.1% of stock Q4 throughput. Observed process VRAM fell from 5.55 to 4.42 GB, saving 20.4% against a 30% target. The full-model test includes CUDA, KV, both adapters, format maps, Q4 patches, workspace and graphs. The source GGUF and installed Ollama stayed unchanged.

## One build across all configurations

| Variant | Median tok/s | Range | VRAM, GB | VRAM saved | First token, ms |
|---|---:|---:|---:|---:|---:|
| Original Q4_K_M | 135.57 | 131.14 to 136.85 | 5.553 | 0.00% | 25.58 |
| Mixed packets with fused MMVQ | 124.81 | 119.66 to 128.41 | 4.419 | 20.43% | 84.98 |
| Same model with ANS, 16 KiB pages | 31.00 | 30.65 to 31.41 | 4.387 | 21.00% | 109.42 |

One GB is 10⁹ bytes. VRAM is the highest DXGI Local CurrentUsage reading in the process after loading, warmup and each request. Shorter peaks could go unsampled. Nonlocal memory peaked separately at 88,080,384 bytes in all three variants. There was no subtraction of background activity from system-wide readings.

The environment used Windows, driver 621.47, CUDA 13.2.51, MSVC 14.44 and sm_89. A single model served sequential requests with batch one during generation, context 512, F32 KV, flash attention off, eight CPU threads, 33/33 layers and embeddings on CUDA and a four-graph cache limit. Each profile warmed up for 32 steps. Two tasks ran three times each with alternating order. Prompts contained 31 or 32 tokens. Greedy output continued to 128 tokens without stopping on EOS. Decode covers the 127 steps after the first token.

The alternative prefill path increased first-token latency from 25.6 to 85.0 ms. The next table reports one longer request per variant with 4,096 tokens of context allocated.

| Variant | Input tokens | Tok/s | First token, ms | VRAM, GB |
|---|---:|---:|---:|---:|
| Original Q4_K_M | 232 | 129.03 | 93.4 | 6.493 |
| Mixed packets with fused MMVQ | 232 | 120.09 | 206.5 | 5.318 |

The larger KV cache remained partly empty. Weight savings persisted but became a smaller fraction of memory. The experiment excluded 100k contexts, parallel users, Linux, multi-GPU and other models.

## Packed inference and profiles

The 80 mixed FFN matrices used 256-weight groups. The base contained 9,198,517 T128, 6,065,173 Q2_K, 2,945,053 Q3_K and 141,337 Q4_K groups. T128 packs −1/0/+1 with two FP16 scales and uses no BitNet training. Other tensors kept native Q4_K/Q6_K/F32.

`programming` selects the rank-eight recovery adapter. `arithmetic` selects another rank-eight adapter and eight original Q4 ranges. `base` disables both corrections. All profile data stays in VRAM. Switching the flag and adapter and clearing KV took a median 0.273 ms before fresh prefill. Restoring a patch recovers source Q4. All dense layers still run per token, with no expert routing or isolated subject areas.

The fast matrix-vector kernel reads packets directly and uses ggml Q2/Q3/Q4 dot products with Q8_1 activations. T128 uses DP4A and a 243-entry table. Four coefficients require one or two lookups instead of four. During v1 prefill, cuBLAS used tiles of 512 rows, up to 14,680,064 bytes. ANS needed up to 21,991,552 more bytes for reusable native blocks of one matrix in the backend pool.

## Storage and resident memory

| Component | Fast bytes |
|---|---:|
| Unchanged tensors | 2 270 486 784 |
| Native mixed blocks without alignment | 1 368 899 842 |
| Maps, prefix ranks, headers and packet alignment | 13 813 502 |
| Eight Q4 recovery ranges | 18 874 368 |
| Both adapters | 47 185 920 |
| Total persistent weights and metadata listed | 3 719 260 416 |

Source tensors occupy 4,912,898,304 bytes, so the listed persistent data shrank 24.30%. Process VRAM fell 20.43% after KV, buffers, CUDA modules, cuBLAS and graphs. DXGI includes the 1,944-byte T128 table inside the module. The GGUF file occupies 4,920,738,944 bytes including vocabulary and metadata.

ANS reduced persistent data to 3,661,032,704 bytes (25.48% savings), including 9,895,936 bytes of tables. Temporary storage left just 31,457,280 extra bytes of VRAM savings against fast, while decode fell from 124.8 to 31.0 tok/s. Direct fused decoding stayed the default. Earlier disk savings near 29.5% used stronger CPU codecs and one adapter.

The fast process reached a 3.126 GB resident host working set and 5.580 GB private bytes. These overlapping metrics include mappings and overhead. The sidecar upload counter stayed fixed after loading. Requests did not shuttle layers back and forth.

## Optimizations

Initial throughput was about 92 to 96 tok/s. Tiled prefill reduced workspace and a faster ternary lookup brought decode close to 125 tok/s. Separate kernels by format with row grouping produced 96 to 103 tok/s and added 34,099,200 metadata bytes. That pilot was retained for comparison.

Varying input shapes initially grew graph memory use from about 4.38 to 5.22 GB of process VRAM. A four-entry LRU cache with synchronization before eviction stabilized usage at 4.419 GB over 129 requests with 129 evictions. Shorter limits may increase recapture and request latency.

## Correctness

All 80 GPU-decoded ANS packets matched 1,368,899,842 native bytes. Samples across all matrices, both task profiles and patch boundaries matched 10,508,288 FP16 values exactly. A CPU double sum using the same Q8_1 activations checked 5,120 fused dot rows. Maximum absolute error was 1.24e-06 for the main kernel and 1.29e-06 for row grouping. The stock backend passed 102/102 selected CUDA tests for Q2_K/Q3_K/Q4_K/F16. A final output flush preserved the summary during Windows DLL unload.

| Profile | Tasks | Correct before integration | Correct after | Identical responses |
|---|---:|---:|---:|---:|
| Programming | 64 | 51 | 51 | 64 |
| Arithmetic | 64 | 51 | 51 | 64 |

Programming repeated exactly after arithmetic. The CLI also tested programming, arithmetic, base and programming again. ANS and fast agreed on six benchmark outputs. These checks involved no retraining or block selection.

A 232-token input exposed a failure. The fast path started a number list while the earlier FP16 path wrote code. Yet 10,506,240 values sampled across 80 mixed matrices matched the earlier FP16 GGUF bitwise. Stock cuBLAS on this GPU used COMPUTE_16F and F16 output. The tiled path accumulated and returned F32. Fast generation also used Q8_1 activations.

The `--fp16` compatibility mode expanded one matrix at a time and used the stock dispatcher. It recovered the first 12 tokens and exact top-ten reference logits for this case. Two 64-token pilot replies ran at 20.1 tok/s and 4.465 GB, with a temporary matrix as large as 117,440,512 bytes. These checks separate implementation effects from the earlier lossy conversion of Q4. Packet and ANS coding preserve the mixed bytes.

## Running the historical build

The original working directory was `${APW_ROOT}`. The CLI verifies all packets and the source Ollama blob with SHA256 `667b0c1932bc6ffc593ed1d03f895bf2dc8dc6df21db3042284a6f4416b06a29`. A different checkpoint needs new selections, adapters and packets.

```powershell
C:\Python313\python.exe -X utf8 work/llama_vram_chat.py --task "Write a Python function to sum squares." --profile programming --tokens 128
C:\Python313\python.exe -X utf8 work/llama_vram_chat.py --task "Calculate 15 percent of 240." --profile arithmetic --tokens 128
C:\Python313\python.exe -X utf8 work/llama_vram_chat.py --tasks-json outputs/llama_vram_example_tasks.json --tokens 128
```

A JSON queue keeps the loaded model in one process. Separate invocations reload it. `--profile auto` uses keywords and falls back to base. `--codec ans16384`, `--fp16` and `--graph-cache 4` select ANS, compatibility arithmetic and graph limits. The v1 runner capped inputs at 256 tokens and required the entire request and reply to fit `--context`.

The private v1 bundle contains the runner, DLLs, source snapshot, patch, adapters, tables, selected blocks, scripts and results. Regenerate large sidecars from the local GGUF and private assets.

```powershell
python -X utf8 work/llama_vram_prepare.py --modes native ans16384
python -X utf8 work/llama_vram_prepare.py --check-only --modes native ans16384
```

Allow about 10 GB beyond the model for Q2/Q3/T128 caches and packets. The historical `requirements_llama_vram.txt` lists NumPy, gguf, tokenizers, zstandard and brotli. Installations supplied CUDA 13.2, cuBLAS and MSVC runtime. NVIDIA DLLs were excluded. Kernels target RTX 4090/sm_89.

```powershell
python -X utf8 work/llama_vram_restore_source.py
.\work\llama_vram_build.cmd
.\work\llama_vram_codec_build.cmd
.\work\llama_vram_runner_build.cmd
```

The snapshot came from `C:\AI\llama-codacus` at commit `27c54b4bbcefadedcec6397477cc2e866c1db716`. The restore script verifies archive and overlay hashes. Review paths for Visual Studio 2022 Professional and `C:\AI\qwen38-local\tools\cuda-13.2` on other machines. The original repository stayed unchanged and no pull request was opened.

The global CUDA0 flag supports one model and sequential profile changes only. Training on compact packets, CPU offload, cross-backend tensor copies and arbitrary packed operations are unsupported. The implementation explicitly rejects unsupported copy paths. For current instructions see the [setup guide](../docs/REPRODUCIBILITY.md).
