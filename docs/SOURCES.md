# Sources and scope

The project recorded these sources on December 27, 2026. [APW measurements](RESULTS.md) come from local runs.

- [NVIDIA cuBLAS 13.2](https://docs.nvidia.com/cuda/archive/13.2.0/cublas/index.html) documents GEMM compute types, operands and outputs. Matrix shapes and algorithm choices can change floating-point results. Local code inspection and comparisons identified the prefill discrepancy.
- [Fan et al., ZipServ (2026)](https://arxiv.org/html/2603.17435v1) describes fixed bitmaps for BF16 exponents, distinct treatment of prefill and decode, and fused unpacking. The authors' reported savings of up to 30% apply to their experiments. APW did not reproduce them on Q4.
- [Schätzle and Püschel, MINE (2026)](https://arxiv.org/abs/2611.09424) describes entropy-coded inference and per-tensor size and latency tuning in the indexed abstract. The original review could not retrieve the full text. The implementation and speedups remain unverified locally.
- The [llama.cpp overlay manifest](../work/llama_vram_source_patch/manifest.json) identifies the local snapshot as commit `27c54b4bbcefadedcec6397477cc2e866c1db716`. The uncompressed tar has SHA256 `fcd2d104db6137234793cd4894aed9004a2eb73dfa0c7c9876b8179c68addea9`. The analysis covered `mmvf.cu`, `mmf.cuh`, `mmf.cu`, `ggml-cuda.cu`, `quantize.cuh` and `vecdotq.cuh`. The snapshot had no configured remote, so its relationship to the current upstream branch remains unverified.

Adaptive Packed Weights is a working name. Mixed precision, sensitivity-guided quantization, LoRA, entropy coding and fused dequantization are established techniques. The project has not assessed novelty, patentability or name availability.
