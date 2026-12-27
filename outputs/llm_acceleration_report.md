# Faster weight decoding and channel permutations without a map

December 27, 2026. RTX 4090, Windows/WDDM. One MiB equals 2²⁰ bytes.

The fastest compressed variant kept weights in their original order and used local dictionary codes. It reduced an expanded FP16 matrix from 32 to 23.063 MiB and multiplied it in 0.109 ms against 0.070 ms for cuBLAS. The native Q4_K tensor occupies just 9 MiB. The dictionary increased size on a separate MiniLM checkpoint. Coordinated channel permutations preserved the block's function but did not make direct deltas smaller than FP16.

## Method

The main input was Llama 3.1 8B Q4_K_M `blk.15.attn_q.weight`, 4,096 by 4,096 (16,777,216 weights). All lossless checks used FP16 bits after expansion. Controls used Gaussian FP16 and six matrices from MiniLM's first block rounded from local FP32 safetensors.

The tests used CUDA Driver API, NVRTC, custom kernels and cuBLAS with driver 621.47 and Python 3.13.1. The libraries were already installed. The main series alternated 13 measurements, some used 11 and CUDA Graphs used 15. CUDA events followed warmup and a 128 MiB cache eviction pass. Tables show medians. Raw files include all samples and p10/p90. Other applications shared the workstation.

Inputs were identical and representable in FP16. cuBLAS used FP16 weights and inputs with FP32 accumulation. Custom kernels recovered FP16 weights exactly, matched cuBLAS within tolerance and passed FP64 checks on 16 rows. Reduction order can affect low bits. These kernel times cover one matrix.

## Keep the original order

A dictionary stores FP16 values and short selectors in place. The base and residual scheme codes high and low bits of ordered FP16 representations.

| Format | Weight VRAM, MiB | Matrix-vector product, ms | Time / cuBLAS |
| --- | --- | --- | --- |
| FP16 cuBLAS | 32,000 | 0.069632 | 1,00× |
| Dictionary, block 32 | 23.063 | 0.108512 | 1.56× |
| Dictionary, block 64 | 24.031 | 0.109568 | 1.55× |
| Bases and 8-bit residuals | 30.000 | 0.087040 | 1.25× |
| Bases and 12-bit residuals | 30.000 | 0.095232 | 1.33× |

| Sample | Weights | Dictionary 32, bits/weight | Base and 8-bit residuals, bits/weight |
| --- | --- | --- | --- |
| Llama GGUF-derived FP16; first 1M weights | 1048576 | 11.535 | 15.002 |
| Synthetic Gaussian FP16 control; not a trained LLM | 1048576 | 21.971 | 15.001 |
| MiniLM original FP32 checkpoint rounded to FP16; non-GGUF control | 1769472 | 21.973 | 15.001 |

Sizes include codes, dictionaries or bases, offsets and guard bytes. Common vectors and CUDA context memory are excluded. Results on expanded Q4 weights may differ from trained FP16 or BF16 models.

## Speed up sorted deltas

Warp shuffles and a short inter-warp step replaced a heavily synchronized scan. Unpacking and reduction changed while the format and weight bits stayed fixed.

| Block | Placement | Before, ms | After, ms | Time saved |
| --- | --- | --- | --- | --- |
| 256 | All in VRAM | 0.284800 | 0.215840 | 24.2% |
| 256 | Map in pinned RAM | 0.843584 | 0.801792 | 5.0% |
| 1024 | All in VRAM | 0.521856 | 0.331872 | 36.4% |
| 1024 | Map in pinned RAM | 1.027104 | 0.988160 | 3.8% |

Host memory access limited the gain to about 4% to 5% with a host map. Putting everything on the GPU sped up decoding more but exceeded the FP16 input size.

## Offload some rows

Some rows use resident FP16 weights and the rest use deltas with a host map. The calculated sizes include required subarrays and working vectors. The test process also kept reference arrays. All rows still run on the GPU.

| Block | Rows with host map | VRAM, MiB | Host map, MiB | Time, ms |
| --- | --- | --- | --- | --- |
| 256 | 0.00% | 32.031 | 0.000 | 0.078848 |
| 256 | 10.16% | 30.798 | 1.625 | 0.159584 |
| 256 | 25.00% | 28.990 | 4.000 | 0.273408 |
| 256 | 50.00% | 25.943 | 8.000 | 0.454656 |
| 256 | 100.00% | 19.853 | 16.000 | 0.798592 |
| 1024 | 0.00% | 32.031 | 0.000 | 0.087936 |
| 1024 | 10.16% | 30.365 | 2.031 | 0.179200 |
| 1024 | 25.00% | 27.925 | 5.000 | 0.314368 |
| 1024 | 50.00% | 23.813 | 10.000 | 0.548864 |
| 1024 | 100.00% | 15.589 | 20.000 | 0.993280 |

Moving about 10% of rows roughly doubled time against the simple FP16 kernel while saving only 1.2 to 1.7 MiB out of 32.

## Prefetch and overlap

One stream copied chunks of 64, 256 or 1,024 map rows from pinned RAM while another processed the previous chunk. CUDA Graphs captured copies, dependencies and compute to reduce Python launch gaps. Timings include transfer and final reduction.

| Block | Rows/chunk | Extra VRAM buffers, MiB | Sequential, ms | Overlapped, ms | Direct host reads with graphs, ms |
| --- | --- | --- | --- | --- | --- |
| 256 | 64 | 0.500 | 5.691392 | 2.885632 | 0.788416 |
| 256 | 256 | 2.000 | 2.063360 | 1.060864 | 0.786400 |
| 256 | 1024 | 8.000 | 1.122976 | 0.757760 | 0.786432 |
| 1024 | 64 | 0.625 | 5.792704 | 3.250176 | 0.971776 |
| 1024 | 256 | 2.500 | 2.203584 | 1.210368 | 0.971680 |
| 1024 | 1024 | 10.000 | 1.413888 | 0.940032 | 0.971776 |

At B=256 the best result took 0.758 ms against 0.786 ms for direct mapped reads in the same series. Double buffering added 8 MiB and raised the working footprint from 19.85 to 27.85 MiB. At B=1024 the buffers cost 10 MiB. Tiny chunks performed poorly. Overlap helped most against sequential copies.

## Reuse weights across inputs

One pass handled 1, 2, 4, 8 or 16 vectors. These independent inputs represent batches or parallel verification of proposed tokens. Sequential generation has dependencies.

| Block | Inputs/pass | Host map total, ms | Per input, ms | cuBLAS total, ms |
| --- | --- | --- | --- | --- |
| 256 | 1 | 0.800768 | 0.800768 | 0.069440 |
| 256 | 2 | 0.805888 | 0.402944 | 0.069632 |
| 256 | 4 | 0.811008 | 0.202752 | 0.069344 |
| 256 | 8 | 0.828416 | 0.103552 | 0.069632 |
| 256 | 16 | 0.855040 | 0.053440 | 0.070656 |
| 1024 | 1 | 0.983040 | 0.983040 | 0.068544 |
| 1024 | 2 | 0.984064 | 0.492032 | 0.069248 |
| 1024 | 4 | 0.986112 | 0.246528 | 0.070464 |
| 1024 | 8 | 0.986112 | 0.123264 | 0.070656 |
| 1024 | 16 | 1.207072 | 0.075442 | 0.070656 |

At B=256, moving from one to 16 inputs improved throughput about 15x within the compressed path. cuBLAS also reused weights and remained much faster. Benefit for one chat depends on proposal cost and token acceptance.

## Full-model speculative decoding

This separate test used stock llama.cpp from Ollama without the experimental codec. `ngram-simple` proposed repeated fragments without a draft network (N=4, M=8, min_hits=1). It alternated three runs each with `none` and speculation, generating 64 tokens at temperature 0, seed 20261227, `cache_prompt=false`, context 1,024 and eight threads. Logs confirmed four of 33 layers on CUDA, with the rest on CPU. Other applications occupied about 18 GiB of VRAM.

| Scenario | Mode | Decode tok/s | Whole request, s | Accepted/proposed |
| --- | --- | --- | --- | --- |
| repetitive_positive_control | none | 9.42 | 7.218 | N/A |
| repetitive_positive_control | ngram-simple | 59.37 | 1.688 | 168/168 |
| ordinary_explanation | none | 9.47 | 7.165 | N/A |
| ordinary_explanation | ngram-simple | 11.77 | 5.868 | 30/72 |

Median generation speed rose 6.30x on `repetitive_positive_control` and 1.24x on `ordinary_explanation`. Text matched in all paired repeats. A deliberately repetitive control and a single ordinary prompt cannot establish general accuracy or codec speed.

The first diagnostic failed to load CUDA and ran on CPU. Its `full_model_speculation_results.json` is excluded. The final script loaded the installed backend only in child processes, verified offload in the logs and shut down both local servers. See [backend registration](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-backend-reg.cpp).

## Reordering without a runtime map

A single permutation P can be folded into SwiGLU weights.

```text
G′ = P G
U′ = P U
D′ = D P⁻¹
D′ [SiLU(G′x) ⊙ (U′x)] = D [SiLU(Gx) ⊙ (Ux)]
```

Sorting each D row independently breaks shared input connections. For input `[2,3]`, sorting both rows of `[[1,100],[100,1]]` changes the output from `[302,203]` to `[302,302]`.

The complete Llama block used G/U of 14,336 by 4,096 and D of 4,096 by 14,336. One FP64 input tested all channels. The size survey used 128 evenly spaced D rows (1,835,008 weights).

| Channel order | Max output error | Direct map-free deltas, bits/weight | B32 dictionary, bits/weight |
| --- | --- | --- | --- |
| original | 8.33e-17 | 16.04691 | 11.51280 |
| columns_by_mean | 9.71e-17 | 16.04691 | 21.93067 |
| columns_by_energy | 6.94e-17 | 16.04691 | 21.92907 |
| columns_by_principal_component | 1.11e-16 | 16.04691 | 21.92743 |
| columns_by_morton_four_components | 9.71e-17 | 16.04691 | 21.93056 |
| groups_of_32_by_magnitude | 1.80e-16 | 16.04691 | 11.51280 |
| random_control | 7.63e-17 | 16.04691 | 21.93137 |

Direct deltas used ordered FP16 codes, zigzag, block bases and exceptions. Tests covered blocks of 64, 256 and 1,024 with widths 0/2/4/6/8/10/12/14/15/16/17 bits. The best cost 16.04691 bits per weight against 16 for FP16. Individual channel moves broke Q4 repeats and increased dictionary costs from about 11.51 to 21.93 bits per weight. Moving whole groups of 32 preserved the original cost.

A formula and its inverse worked on 1,024 positions. Encoding an arbitrary ordering still requires enough information to recover it. These five optimization directions and heuristic permutations leave other algorithms open. The study excluded training, an integrated codec engine, neural draft models, broad quality tests, BF16 and full unquantized LLMs. For this checkpoint the native Q4 representation remains smaller. In-order decoding inside the kernel and reuse across inputs merit further tests.

## Reproduction

Check RAM, VRAM and local paths. The historical scripts use NumPy, gguf, safetensors, CUDA Driver, NVRTC, cuBLAS and, for generation, llama-server and a local GGUF. The research archive includes code, JSON, CSV and logs. Model weights and private caches are separate. The speculation script stops its own two localhost servers in `finally`.

```powershell
python work/analyze_weights.py
python work/accel_codecs.py
python work/acceleration_suite.py
python work/graph_pipeline_test.py
python work/permutation_tests.py
python work/speculative_full_model.py --gpu-layers 4 --tag hybrid4
python work/report_acceleration.py
```
