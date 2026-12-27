# Continue APW research in VS Code

Use the following brief to continue the existing experiments. Open the source root (`F:\_APW\github` in the full local package). Read the [overview](../README.md), [results](RESULTS.md), [architecture](ARCHITECTURE.md), [limitations](LIMITATIONS.md) and [roadmap](ROADMAP.md). The private archive stores the working snapshot and prior results in `../research/snapshot/work/` and `../research/snapshot/outputs/`.

## Objective

Reduce measured working VRAM by about 30% relative to the original Q4 model while keeping generation near 125 tokens/s and protecting programming and mathematics. Measure any losses in other domains. Allow configurable precision and task preferences. Expect substantial overlap between domains.

## Starting point

- Use Llama 3.1 8B Instruct Q4_K_M with SHA256 `667b0c1932bc6ffc593ed1d03f895bf2dc8dc6df21db3042284a6f4416b06a29`. The private llama.cpp snapshot starts at `27c54b4bbcefadedcec6397477cc2e866c1db716`. Review its `AGENTS.md` and contributing guidance. Keep work local. There has been no publication or upstream pull request.
- The 80 mixed FFN matrices contain 18,350,080 groups of 256 weights in T128/Q2_K/Q3_K/Q4_K. The other tensors retain native Q4/Q6/F32 formats. The dense graph always runs every layer.
- `programming` uses the recovery LoRA. `arithmetic` uses eight Q4 ranges and the expert LoRA. `base` uses neither. Both adapters and all patches stay resident.
- Across the last two series, `fast` reached roughly 119 to 124 tok/s at about 19% VRAM savings. Stock prefill fixed one discrepancy. Q8_1 activations in fused MMVQ can still change greedy tokens.
- `exact` unpacks pairs in registers and follows the reference `half2` MMVF order. All seven tested responses matched the independent FP16 expansion of the mixed model. Use the [final JSON](../outputs/llama_vram_v2_final_bench_summary.json) for performance figures.
- The extra Q6 to Q3 conversion reached roughly 129 to 138 tok/s across two series at about 30% savings. Python fell from 51 to 49 and arithmetic from 52 to 49 out of 64. Keep this experiment separate from the default.
- Separate ANS decoding reached only about 31 tok/s in v1. Coordinate formulas, trees and valid permutations fell short of 30% lossless Q4 savings. Ideal sorting without a position map cannot reconstruct the matrix.

## Prepare the workspace

Check GPU access, free memory, toolchain versions and write access. Leave Ollama and the source GGUF unchanged. Follow the [setup guide](REPRODUCIBILITY.md). For the full package, run `python tools/bootstrap_local.py` if necessary, then `. .\tools\env.ps1`. Avoid automatic driver installation or model downloads.

Check `APW_MODEL`, `APW_ASSET_WORK` and `APW_PROFILE_DIR`. Use `work/llama-vram-build/bin/` and record the SHA256 of the rebuilt DLL. Verify that no DLL or configuration came from an earlier workspace. Run one GPU benchmark at a time.

## Order of work

1. Repeat a short Q4, fast and exact series and one long reference check. Compare the settings before repeating older experiments.
2. Profile exact decode for register pressure, spills, occupancy, memory traffic, ternary pairs, Q2/Q3/Q4 and recovery patches. Preserve `half2` accumulation order. Give different arithmetic a separate mode.
3. Compare full teacher-forced logits and trace peak VRAM by phase. Account for the larger KV cache on long inputs.
4. Test sensitivity-guided Q6 reduction and bounded lossless entropy decoding inside the kernel. Count all maps, parameters, residuals and tables. Account for any RAM offload separately.
5. Freeze independent code and math tests before tuning. The 128-question set has seen repeated use. Measure losses of previously correct answers when testing LoRA or distillation.

Start with `work/llama_vram_runner.cpp`, `work/llama_vram_chat.py`, `work/llama_vram_pack.py`, the CUDA overlay files `vram.cu` and `ggml-cuda.cu`, and `work/llama_vram_v2_*.py`. Edit the restored tree under `work/llama-vram/` and refresh the overlay with `python work/llama_vram_make_patch.py`.

Give short progress updates with measured results. Save new runs under distinct names with their settings, raw samples, hashes, accuracy and full memory usage. Keep archive sizes separate from VRAM and kernel timings separate from model throughput. Update the results, roadmap and a separate iteration report. If a target remains out of reach, state the measured trade-off.
