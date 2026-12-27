# Keeping bases and deltas in VRAM and the position map in RAM

December 26, 2026. GeForce RTX 4090, Windows, driver 621.47.

A CUDA kernel read a position map directly from mapped pinned host memory, reconstructed the weights and multiplied a matrix by a vector. With 1,024 weights per block, a matrix of 16,777,216 values needed 15.59 MiB of VRAM including workspace, down from about 32.03 MiB for FP16. The map took 20 MiB of RAM. Reading it over PCIe raised median time from 0.0786 to 1.009 ms, a 12.8x slowdown.

Copying the entire FP16 matrix from RAM and multiplying took 1.381 ms. Direct map reads took 0.833 ms for 256 weights per block and 1.009 ms for 1,024. This approach may help when FP16 weights do not fit. The source Q4_K tensor already fits in 9 MiB, well below the prototype's GPU footprint.

## Data and accuracy

The size survey sampled 1,048,576 weights from each of 12 matrices in layers 0, 15 and 31 of a local Ollama Llama 3.1 8B Q4_K_M GGUF, totaling 12,582,912 values. The GPU test used the entire 4,096 by 4,096 `blk.15.attn_q.weight`. The codec preserves the FP16 array produced by expanding Q4_K to FP32 and rounding to FP16. Its guarantee ends at that input.

Fifteen configurations reconstructed all 65,536 FP16 bit patterns, including both zeros, subnormals, infinities and NaNs. The GPU recovered every weight bit for block sizes 32, 64, 128, 256, 512 and 1,024. Separate decoding followed by the original GEMV produced identical bits. Fusing the operations changed summation order. Maximum absolute error against the GPU baseline was at most 1.91e-6. The first 16 rows also passed an FP64 check with `rtol=atol=2e-5`.

## Encoding and GPU measurements

Sort each block and take differences between ordered integer FP16 codes to avoid floating-point subtraction errors. Store the initial base, packed low bits, full large deltas with local positions and exception-list offsets. The map uses log2(block size) bits per original position. The GPU reads bases and deltas from VRAM and uses decoded values immediately, retaining a small partial-sum array. Sizes include all these costs.

| Block | Bases and deltas in VRAM, MiB | Workspace, MiB | Map in RAM, MiB | Resident FP16 GEMV, ms | Read host map, decode and run GEMV, ms | Slowdown |
|---:|---:|---:|---:|---:|---:|---:|
| 64 | 24.534 | 1.031 | 12.000 | 0.0796 | 0.9564 | 12.0× |
| 256 | 19.571 | 0.281 | 16.000 | 0.0788 | 0.8326 | 10.6× |
| 1024 | 15.496 | 0.094 | 20.000 | 0.0786 | 1.0086 | 12.8× |

The alternatives copy the map to VRAM or keep it there throughout.

| Block | Map copy to VRAM only, ms | Copy and fused GEMV, ms | Resident map and fused GEMV, ms |
|---:|---:|---:|---:|
| 64 | 0.5006 | 0.9830 | 0.4465 |
| 256 | 0.6595 | 0.9667 | 0.2857 |
| 1024 | 0.8154 | 1.3996 | 0.5508 |

A permanently resident map adds 12, 16 or 20 MiB of VRAM respectively.

## Larger groups on the CPU

| Group size | Bases and deltas, MiB | Map in RAM, MiB | Total, MiB |
|---:|---:|---:|---:|
| 4096 | 11.573 | 24.000 | 35.573 |
| 16384 | 7.779 | 28.000 | 35.779 |
| 65536 | 4.397 | 32.000 | 36.397 |

At 65,536 weights per group, bases and deltas occupied 4.40 MiB, about 7.3 times smaller than the 32 MiB FP16 input. The map alone grew to 32 MiB. CPU checks confirmed exact recovery. These large groups have no GPU kernel or timing result.

## Measurement limits

CUDA events timed 15 samples per mode in rotating order. An untimed 128 MiB GPU read/write pass before each sample reduced L2 reuse. For 1,024 weights per block, the 10th to 90th percentile interval was 1.007 to 1.034 ms with direct host reads and 0.0718 to 0.0799 ms for baseline GEMV. Other applications shared the GPU. Test allocations reached 229.57 MiB including the reference, cache eviction buffer and comparison variants. Tables count only the algorithm's memory.

These simple NVRTC kernels cover one matrix and one vector at batch size one. They do not measure prefill, larger batches, overlapping layers, KV cache or token generation. The machine had CPU-only Torch, no WSL and no access to download a checkpoint. The experiment used existing CUDA Driver API and NVRTC DLLs without changing packages or system settings.

## Reproduction

Use Python, NumPy, gguf, local CUDA libraries and the authorized GGUF. Check the blob path in `work/analyze_weights.py`. The source package omits weights.

```powershell
python work/analyze_weights.py
python work/cuda_microbench.py
python work/fused_bench.py
python work/large_blocks.py
python work/make_report.py
```

Use `fused_benchmark.json` for final timings. The preliminary `gpu_benchmark.json` used separate decoding and hot repeats.
