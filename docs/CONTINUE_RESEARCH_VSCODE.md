# Continue APW research in VS Code

Start with the [direct comparison](COMPARISON.md) and [next experiments](ROADMAP.md). Read [v0.4](ITERATION_V04_IMATRIX_FA.md), [v0.3](ITERATION_V03_CONTROLS.md), [limitations](LIMITATIONS.md) and [reproduction](REPRODUCIBILITY.md) first. Keep experiments local. Preserve the checkpoint, installed binaries, historical outputs and archive checksums. Work in a new output tree and review the pinned backend's project instructions.

## Starting point

Use Llama 3.1 8B Instruct Q4_K_M with SHA256 `667b0c1932bc6ffc593ed1d03f895bf2dc8dc6df21db3042284a6f4416b06a29`. Backend base commit `27c54b4bbcefadedcec6397477cc2e866c1db716`. The [lecture](LECTURE.md) and profile CLI describe v0.2.

The primary reproducible recipe is the standard `ffn80_q3im_q6q4` GGUF. Compare with the mix850 sidecar. Both use Q8_0 KV with FA enabled and no LoRA. The corresponding unchanged model used 6.178 GB at 8,192 allocated tokens. Use 7.640 GB only as a historical F32 comparison. The Studio user interface runs a different planner.

## Order of work

1. Rebuild in isolation. Check runtime paths, DLL hashes and GPU headroom. Invalidate stale packet manifests and moments. Save configs, per-run traces and logits outside the archived tree.
2. Repeat identical prompts across cache types and FA modes where supported. Randomize ordering and report medians and spread. Investigate the mix850 F16 speed range and Q2im first-token outlier.
3. Use the native preset results to design a closer memory match. Compare quantization from BF16 with requantization from Q4. Change one of T128, importance weighting, FFN selection or Q6 conversion at a time.
4. Pre-register a separate holdout and loss limits. Repair incomplete-answer scoring before tuning. Compare Q4 plus LoRA, patches alone and the full arithmetic profile. Run generated code only in isolation.
5. Follow the [roadmap](ROADMAP.md). Preserve the original v0.2 correctness tests as regression checks. Keep license, release and deployment decisions with the owner.
