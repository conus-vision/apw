# Moving the map to VRAM and deltas to RAM

December 27, 2026. RTX 4090 on Windows, driver 621.47. Follow-up to the [host map test](delta_ram_report.md).

At 1,024 weights per block, moving the map to VRAM and all bases, deltas and offsets to RAM took 1.217 ms, up from 1.015 ms. Keeping bases and exception offsets on the GPU as well cost about 96 KiB and brought time down to 0.826 ms. Against the original placement at that block size, time fell 18.6%, VRAM rose from 15.59 to 20.19 MiB and RAM fell from 20 to 15.40 MiB.

The best original configuration used 256 weights per block and took 0.831 ms at 19.85 MiB. The best new configuration took 0.826 ms at 20.19 MiB. The roughly 0.6% difference falls inside the observed variation.

## Measured configurations

Time includes reconstruction and GEMV. The same kernel reads mapped pinned RAM directly in each host variant. Only array placement and addresses change. VRAM includes workspace.

| Block | Placement | VRAM, MiB | RAM, MiB | Median, ms | p10 to p90, ms |
|---:|---|---:|---:|---:|---:|
| 64 | Resident FP16 weights | 32.031 | 0.000 | 0.0778 | 0.0768 to 0.0797 |
| 64 | Host map, GPU bases, deltas and metadata | 25.566 | 12.000 | 0.9582 | 0.9533 to 1.1930 |
| 64 | GPU map, host bases, deltas and metadata | 13.031 | 24.534 | 3.0403 | 3.0013 to 4.3653 |
| 64 | GPU map, bases and offsets, host deltas | 14.531 | 23.034 | 1.8883 | 1.8840 to 2.1340 |
| 64 | All compressed data on GPU | 37.566 | 0.000 | 0.4321 | 0.4239 to 0.4564 |
| 256 | Resident FP16 weights | 32.031 | 0.000 | 0.0778 | 0.0776 to 0.0788 |
| 256 | Host map, GPU bases, deltas and metadata | 19.853 | 16.000 | 0.8313 | 0.8261 to 0.8387 |
| 256 | GPU map, host bases, deltas and metadata | 16.281 | 19.571 | 1.2759 | 1.2636 to 1.6462 |
| 256 | GPU map, bases and offsets, host deltas | 16.656 | 19.196 | 1.0353 | 1.0271 to 1.0455 |
| 256 | All compressed data on GPU | 35.853 | 0.000 | 0.2652 | 0.2570 to 0.2724 |
| 1024 | Resident FP16 weights | 32.031 | 0.000 | 0.0778 | 0.0769 to 0.0779 |
| 1024 | Host map, GPU bases, deltas and metadata | 15.589 | 20.000 | 1.0148 | 1.0066 to 1.2585 |
| 1024 | GPU map, host bases, deltas and metadata | 20.094 | 15.496 | 1.2173 | 1.1807 to 2.3798 |
| 1024 | GPU map, bases and offsets, host deltas | 20.188 | 15.402 | 0.8264 | 0.8090 to 1.0926 |
| 1024 | All compressed data on GPU | 35.589 | 0.000 | 0.5171 | 0.5096 to 0.5229 |

The kernel needs list boundaries before it can read exceptions. Moving these offsets and the base to the GPU removes dependent PCIe reads, a plausible explanation for the improvement. The test did not profile hardware transactions. Host deltas include packed low bits and large exceptions with positions. Larger blocks make the deltas smaller but require longer position codes.

## Checks and scope

The input was the same 16,777,216-element `blk.15.attn_q.weight` from Llama 3.1 8B, expanded from Q4_K to FP32 then rounded to FP16. The GPU reproduced every FP16 bit for each placement and block size. Fused GEMV used a different summation order and passed the GPU baseline and first 16 FP64 rows at `rtol=atol=2e-5`.

CUDA events measured 21 samples per variant in rotating order. Each sample followed an untimed 128 MiB read/write pass to reduce reuse. Other applications shared the GPU. This measures a single matrix operation. Logical host sizes exclude 128-byte alignment within one pinned allocation. The JSON records padding and peak test allocations, including comparison buffers excluded here.

## Reproduction

Use a local GGUF at the path in `work/analyze_weights.py`. The first step produces `work/llama_q_fp16_bits.npy` if needed. The archive omits weights.

```powershell
python work/analyze_weights.py
python work/reverse_bench.py
python work/report_reverse.py
```
