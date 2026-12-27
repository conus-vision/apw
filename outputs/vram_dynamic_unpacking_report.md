# Decoding packed weights in a standalone CUDA engine

December 27, 2026. RTX 4090, Windows, driver 621.47. The local Llama 3.1 8B Instruct Q4_K_M GGUF occupied 4,920,738,944 bytes.

The experimental engine kept compressed weights on the GPU, decoded blocks before use and switched between programming and arithmetic. Its smallest configuration reduced working VRAM from 5.411 to 4.161 GB (23.1%) at 2.41 tok/s. Most savings came from T128/Q2/Q3/Q4 quantization. Lossless ANS added just 58.72 MB (1.39% relative to mixed weights alone). The target was 30%.

## Execution and profiles

The GPU handles all 32 layers, attention, KV cache, normalization, RoPE, LoRA and the output projection. The CPU tokenizes and manages requests. After loading, each test recorded zero bytes of weight uploads. With CUDA Graphs, eight bytes of token and position state go to the GPU per step and a token index comes back.

Programming uses `protected30` and `recovery_adapter_r8.gguf`. Arithmetic restores eight ranges of that base to source Q4 and uses `expert_adapter_r8.gguf`. Both adapters and all patches stay resident. Switching selects corrections and an adapter without reloading. The highest available source precision is Q4 for those ranges.

Keyword rules or `--profile` choose the task. Neutral prompts use `base`, which disables adapters while retaining mixed weights. Only the 80 selected FFN matrices use mixed groups. Every token touches every dense layer. The fixed cache pins blocks with many pages relative to their size. The compressed copy survives eviction. This prototype has no automatic TTL, LRU or sparse expert routing.

## Memory and speed

GB means 10⁹ bytes and MiB means 2²⁰ bytes. Each configuration ran in a separate process with context 512, batch one, FP32 KV and greedy generation. After warmup, two prompts ran twice each for 24 tokens. Median throughput covers 23 steps after the first token over four requests. Small differences need more samples.

| Configuration | Process VRAM, GB | Savings vs source in this engine | Tok/s | First token, s |
|---|---:|---:|---:|---:|
| Original Q4_K_M in this engine | 5.411 | 0.0% | 4.032 | 7.25 |
| Mixed without ANS | 4.219 | 22.0% | 4.104 | 7.14 |
| ANS with 16 KiB pages | 4.161 | 23.1% | 2.413 | 12.06 |
| ANS with 4 KiB pages | 4.228 | 21.9% | 3.269 | 8.94 |
| ANS 16 KiB and 256 MiB native cache¹ | 4.582 | 15.3% | 2.564 | 11.30 |
| ANS 16 KiB and 256 MiB FP16 cache¹ | 4.423 | 18.3% | 2.455 | 11.84 |
| Original Q4_K_M with CUDA Graphs | 5.432 | -0.4% | 4.211 | 6.99 |
| Mixed with CUDA Graphs | 4.295 | 20.6% | 4.179 | 7.03 |
| ANS 16 KiB with CUDA Graphs | 4.284 | 20.8% | 2.456 | 11.85 |
| ANS 4 KiB with CUDA Graphs | 4.352 | 19.6% | 3.327 | 8.79 |
| ANS 16 KiB with 256 MiB native cache and Graphs² | 4.545 | 16.0% | 2.613 | 11.10 |

¹ The early cache used one `cudaMalloc` per block. An optional external Windows counter failed after all four FP16 cache runs. The retained samples and process DXGI readings supplied the result.

² The final implementation used 268,371,532 bytes of one contiguous 268,435,456-byte buffer. The allocator change complicates direct comparisons of graph effects with earlier rows.

The smallest variant used 16 KiB ANS pages without graphs or an extra cache. Smaller 4 KiB pages decoded faster but needed more stream and descriptor space, reaching 4.228 GB against 4.219 GB without ANS.

For comparable graph runs the final shared native cache added 260.05 MB for 6.4% more speed. The earlier FP16 cache gained about 1.7%. CUDA Graphs for both ANS profiles cost 123.73 MB for about 2%.

Selecting a loaded profile and resetting position took microseconds. The new context still required prefill because prior KV entries were discarded. Capturing four graphs for two profiles took about 0.9 to 1.1 seconds before requests. Generation times exclude initial container loading, recorded in JSON.

## Smallest configuration

| Component | Bytes | MiB |
|---|---:|---:|
| Compressed and original weights including embedding | 3,512,243,735 | 3349.537 |
| ANS page descriptors | 4,424,672 | 4.220 |
| Format selectors, ranks and specifications | 13,799,376 | 13.160 |
| ANS decoding tables | 9,895,936 | 9.438 |
| Normalization | 1,064,960 | 1.016 |
| RoPE parameters | 256 | 0.000 |
| Original Q4 blocks for arithmetic | 18,874,368 | 18.000 |
| Patch descriptors | 128 | 0.000 |
| Arithmetic profile specifications | 36,816 | 0.035 |
| Both FP16 LoRA adapters | 47,185,920 | 45.000 |
| Decoded native blocks | 24,084,480 | 22.969 |
| Byte-plane workspace | 24,084,480 | 22.969 |
| Activations and attention scores | 783,392 | 0.747 |
| Temporary FP16 activations | 28,688 | 0.027 |
| Argmax result | 4 | 0.000 |
| FP32 KV cache, context 512 | 134,217,728 | 128.000 |
| Explicit allocations | 3,790,724,939 | 3615.117 |
| CUDA/WDDM overhead, alignment and other process costs | 370,024,629 | 352.883 |
| DXGI total | 4,160,749,568 | 3968.000 |

The weight stream shrank by 126.08 MB against `mixed_native`. Two 24,084,480-byte intermediate buffers, 9,895,936 bytes of tables and page descriptors consumed most of that gain.

DXGI Local CurrentUsage measured the process after synchronization and requests. Readings include both profiles, KV, workspace, cache and CUDA overhead. Brief initialization peaks could go unsampled. The process already used about 363 MB before model loading. CUDA MemGetInfo recorded device-wide figures separately.

DXGI showed about 80 MB of additional nonlocal memory. The tokenizer, JSON descriptions and file mappings live on the CPU. The study did not profile complete host RAM or OS file cache. Model files and containers stayed on disk without further weight uploads during requests.

## Verification

- Five GPU format decoders matched CPU FP16 references. Tests included mixed selectors and ANS page boundaries.
- Both 16 and 4 KiB pages recovered all 767 blocks (3,342,819,586 bytes) exactly against `mixed_native`.
- All six tiles affected by the eight patches matched. The 4 KiB reference used CPU reconstruction from native blocks and Q4 patches.
- Tokenization matched 544 saved prefixes. Three complete forward checks matched the earlier native engine's first token.
- All compression, cache and graph variants matched on two 24-token responses. All 11 configurations reproduced the first request after switching profiles.
- Four extra short tasks matched the native engine's text. Three were correct and the reference shared the fourth error. Repeating the first request also matched.

ANS preserved the mixed representation exactly. Earlier low-bit quantization had already changed it. The checks cover only the listed tasks.

## Comparison with stock llama.cpp

Installed llama.cpp generated 138.0 tok/s on original Q4_K_M with 33/33 layers and embeddings on CUDA0, context 512, FP32 KV and flash attention off. Batched prefix processing took 14.19 ms at the median. The prototype processed the prefix sequentially. The external memory counter failed for llama.cpp, so the savings above compare only variants of the standalone engine.

Even without ANS, this engine managed about 4 tok/s. ANS reduced 4.10 tok/s to 2.41 with 16 KiB pages or 3.27 with 4 KiB pages. Generic compute kernels accounted for much of the gap. The next experiment should fuse decoding with efficient quantized GEMV/GEMM, reduce workspace and integrate with an optimized engine.

## Reproduction

The private experiment archive includes Python, CUDA and C++ sources, custom DLLs, sm_89 CUBIN, adapters, selectors, tables and tests. Rebuild the four containers from the existing checkpoint. Allow about 16 GB of disk plus temporary native caches. Preparation needs no full FP16 model.

The environment used Python 3.13.1, NumPy 2.5.3, gguf 0.19.0, tokenizers 0.22.1, torch 2.9.0+cpu, zstandard 0.23.0, Ollama CUDA/cuBLAS DLLs, CUDA compiler 13.2 and MSVC 14.44. Check local paths in `work/speculative_full_model.py` and `work/recovery_cuda.py`. Run from the historical project root.

```powershell
# Rebuild the binaries if needed
cmd /c work\vram_build.cmd

# Verify the source SHA256 and rebuild missing containers
C:\Python313\python.exe -X utf8 work\vram_prepare.py

# Run two tasks in one model with automatic profile selection
C:\Python313\python.exe -X utf8 work\vram_chat.py --tasks-json outputs\vram_demo_tasks.json --codec mixed_ans --tokens 48

# Use smaller pages and CUDA Graphs
C:\Python313\python.exe -X utf8 work\vram_chat.py --task "Calculate 15 percent of 240" --profile arithmetic --codec mixed_ans_4k --tokens 48 --graph

# Check GPU decoding and benchmark
C:\Python313\python.exe -X utf8 work\vram_validate.py --mode mixed_ans_4k --skip-reference
C:\Python313\python.exe -X utf8 work\vram_benchmark.py --mode mixed_ans --cache none --mib 0
```

The code accepts up to 2,048 context tokens. Tests used 512. Graphs support no cache or a native cache. FP16 cache ran without graphs. Results reside in `outputs/vram_summary.json`, `outputs/vram_results.csv`, `outputs/vram_runs/*.json`, `outputs/vram_validation*.json`, `outputs/vram_profile_quality.json` and `outputs/vram_native_baseline.json`.

Measurement references include [Microsoft QueryVideoMemoryInfo](https://learn.microsoft.com/en-us/windows/win32/api/dxgi1_4/nf-dxgi1_4-idxgiadapter3-queryvideomemoryinfo), [DXGI_QUERY_VIDEO_MEMORY_INFO](https://learn.microsoft.com/en-us/windows/win32/api/dxgi1_4/ns-dxgi1_4-dxgi_query_video_memory_info) and the [NVIDIA CUDA Driver API](https://docs.nvidia.com/cuda/cuda-programming-guide/03-advanced/driver-api.html).
