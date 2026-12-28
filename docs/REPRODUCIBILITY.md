# Build and reproduce APW

Run the commands from the directory containing `README.md` in PowerShell. The tested environment used Windows, Python 3.13, an RTX 4090 and CUDA 13.2. The [measurement protocol](RESULTS.md#short-prompts) lists the exact versions.

## Repeating the comparison

The published scripts read `CUDA_PATH` and default to the standard Windows CUDA 13.2 directory. The builder checks the distributed v0.4 driver with normalized line endings. Hashes in the recorded runs refer to the original workstation files. In historical summaries, `${APW_WORK}` stands for the sibling `research/snapshot/work` directory. Only the path labels have changed in those two JSON files.

Use the [protocol and tables](COMPARISON.md) and [frozen items](../outputs/apw_compare_questions.json). The private Windows workspace supplies the pinned FA build, MSVC, CUDA DLLs, Studio probe, tokenizer and local GGUF. The public tree excludes binaries and model weights. Work in an isolated copy with a fresh sibling `research/comparison_01` folder. Existing completion markers skip completed measurements. Keep that directory immutable after a run.

From the GitHub directory, use the following sequence in a **fresh workspace**. Include the pinned catalog files described below for the full comparison.

```powershell
python -B work/apw_compare_build.py probe
python -B work/apw_compare_build.py native
python -B work/apw_compare_build.py apw
python -B work/apw_compare_build.py align
python -B work/apw_compare_eval.py build
python -B work/apw_compare_eval.py buildshort
python -B work/apw_compare_eval.py repeat,tf,quiz,short
python -B work/apw_compare_report.py --traces-only
```

The [builder](../work/apw_compare_build.py) checks the quantizer ABI and redirects the v0.4 scratch directory without executing its historical benchmark. The [evaluation driver](../work/apw_compare_eval.py) compiles private copies of the runner. It adds choice logits and, for short answers, an explicit completion flag. No generated code runs. The [report](../work/apw_compare_report.py) checks the frozen inputs, validates the packet files and recomputes KL, NLL and top-token agreement from saved logits. Compare runs by tag and prompt ID. Raw hashes identify individual runs and will change with absolute paths and timings. The `--traces-only` option hashes the saved evidence and recomputes all scores without a second full read of every weight file. Omit that flag to rehash all model files and packets too.

**Why two BF16 rows?** The specified historical file has 291 tensors, including 226 BF16 matrices and 65 F32 tensors. It lacks the 64-element F32 `rope_freqs.weight` array found in the Q4 control. Its tokenizer tag is `smaug-bpe`. The token ID mappings, token types and merges match. All runners receive the same precomputed token IDs.

The `align` command verifies the source SHA-256 as it copies the 291 tensors into a separate file, adds only the Q4 rotary position factors and matches the `llama-bpe` tag. It checks tensor names, shapes, types and relative offsets. The original remains untouched. Use the public file as delivered for the download comparison and the aligned copy for the high-precision drift reference. Both use the same Q8_0 KV cache as the other main rows. BF16 here describes the weights. No upstream training checkpoint or full-precision cache is implied.

Use [Bartowski’s GGUF repository](https://huggingface.co/bartowski/Meta-Llama-3.1-8B-Instruct-GGUF) under its model terms. The table gives the exact revisions, local names under `research/comparison_01` and SHA-256 for files named `Meta-Llama-3.1-8B-Instruct-<type>.gguf` upstream.

| Local file | Revision | SHA-256 |
|---|---|---|
| `catalog_Q3_K_M.gguf` | `bf5b95e96dac0462e2a09145ec66cae9a3f12067` | `6be122b5c8f2a33974953e58e0ffd2be505661acc6f4caf733e4bca130e89fea` |
| `catalog_IQ3_M.gguf` | `bf5b95e96dac0462e2a09145ec66cae9a3f12067` | `e15a3e54436cb7de4b201c084ae59755627908341faa15bfc1f2259b8ae63e96` |
| `catalog_bf16.gguf` | `58a2c0f0e63c32d8d06d1b59d05de6b1e3b9c214` | `ac84ede971a0e3002acc627bdc9a249a1e7a7a4d76c590088ef15216ceb33e99` |

## Reconstructing v0.3 and v0.4

Start with the [v0.3](ITERATION_V03_CONTROLS.md) and [v0.4](ITERATION_V04_IMATRIX_FA.md) tables. The distributed evidence includes aggregate timings and teacher-forced metrics plus per-task responses. The [audit](../outputs/apw_audit_controls.json) repeated the available controls. The historical candidates were temporary files. The comparison rebuilds the recipes and records new traces.

1. Use a **separate disposable copy** with the private package layout. Read [the v0.3 driver](../work/apw_v03_controls.py) and [the v0.4 driver](../work/apw_v04_experiment.py). They write to fixed output names and reuse cached quantized tensors, moments and manifests. Redirect outputs and start with fresh temporary directories. The evaluation harness runs generated Python. Use an isolated environment without secrets or network access.
2. Verify the checkpoint below, the tokenizer under `research/snapshot/work/vram_pack`, Studio probe, quantizer DLL, v0.2 native packets and the evaluation dataset. v0.3 also uses adapters and the budget3 base. The source archive alone cannot reproduce the entire experiment.
3. Inspect [the control build](../work/apw_controls_build.cmd) and [the separate FA build](../work/apw_v04_fa_build.cmd). Keep the installed runtime unchanged. The FA build uses `GGML_CUDA_FA=ON` and `GGML_CUDA_FA_ALL_QUANTS=ON`. Check runner and CUDA DLL hashes against the summaries. For the standard recipe, quantize the 80 FFN Q4_K tensors to Q3_K with the five-example calibration and the 33 Q6_K tensors to Q4_K. No sidecar is needed.
4. Preserve each request, logits, commands, GPU telemetry and hashes. At `ctx=8192` repeat F32/off and Q8_0/on with the same 1,024 input tokens, `ubatch=512` and 128 generated tokens. Repeat both modes with identical weights before changing precision. Regrade the 48 answers by ID against both F16 and Q8_0. Keep strict, last-number and completed answers separate.

## If you have the source archive

You can inspect [recorded results](RESULTS.md) and restore the patched llama.cpp source without model files or a GPU.

```powershell
python tools/bootstrap_local.py --source-only
```

The script decompresses `vendor/llama_source.tar.gz`, checks its SHA256 and applies the [verified overlay](../work/llama_vram_source_patch/manifest.json) to `work/llama-vram/`. It refuses to replace a different working tree. The base commit is `27c54b4bbcefadedcec6397477cc2e866c1db716`.

Inference requires private files outside this distribution. Use authorized copies of these assets.

| Location | Required contents |
|---|---|
| `APW_MODEL` | Llama 3.1 8B Instruct Q4_K_M GGUF with SHA256 `667b0c1932bc6ffc593ed1d03f895bf2dc8dc6df21db3042284a6f4416b06a29` |
| `APW_PROFILE_DIR` | `recovery_adapter_r8.gguf` and `expert_adapter_r8.gguf` |
| `APW_ASSET_WORK` | `llama_vram_native/` with its manifest and 80 verified packets. ANS also needs `llama_vram_ans16384/` with its tables. The tokenizer can read `vram_pack/tokenizer.json` or rebuild it from the GGUF vocabulary. |
| `work/llama-vram-build/bin/` | The matching Windows runner, backend DLLs and test binary |

For a custom layout, set the three environment variables in PowerShell. The bootstrap script never downloads weights or runs installers. To regenerate sidecars, [llama_vram_prepare.py](../work/llama_vram_prepare.py) also requires the saved `outputs/recovery_base_selection.npz`, profile data, format metadata and a compatible CPU quantizer. That script writes to its own working directories. Check the paths before regenerating files.

## If you have the full private package

Open the `github` folder in VS Code or PowerShell. Use a Python 3.13 virtual environment with the local CUDA DLLs available.

```powershell
python -m pip install -r requirements.txt
python tools/bootstrap_local.py
. .\tools\env.ps1
python work/llama_vram_prepare.py --check-only
python work/llama_vram_chat.py --task "Write a Python function that preserves list order while removing duplicates" --profile programming --context 4096 --tokens 128 --compute-mode exact
```

Bootstrap also copies the checked runtime and CPU quantizer from the sibling `runtime/` directory. The environment script points to `../models/`, `../research/snapshot/work/` and `../data/profiles/`. It sets `LLAMA_VRAM_QUANTIZER_DLL` for this PowerShell session. Model files and caches stay outside the source tree.

Use `--compute-mode fast` for Q8_1 activations. Use explicit task labels for benchmarks. The CLI defaults to keyword routing. Increase `--context` to 8192 for longer inputs and allow room for the reply. A larger KV cache costs memory and longer attention takes time.

## Rebuild the backend

Review the hardcoded Visual Studio 2022, CUDA and compiler paths in the [backend build](../work/llama_vram_build.cmd) and [runner build](../work/llama_vram_runner_build.cmd). The scripts use MSVC, CMake and Ninja and target sm_89. Stop the runner before rebuilding a loaded DLL.

```powershell
cmd /c work\llama_vram_build.cmd
cmd /c work\llama_vram_runner_build.cmd
```

Edit the restored CUDA files under `work/llama-vram/ggml/src/ggml-cuda/`. Run `python work/llama_vram_make_patch.py` to update the overlay, its manifest and `work/llama_vram_patch.diff`. Keep the base tarball unchanged.

## Repeat the measurements

This section covers v0.2.

Use a separate working copy. The scripts reuse filenames under `outputs/` and can overwrite recorded results. Save new runs under distinct names. The final benchmark also needs `llama_vram_v2_q6_to_q3.gguf` in `APW_ASSET_WORK`. The validation run requires both codecs, the test executable and the saved independent reference outputs.

```powershell
python work/llama_vram_v2_final_bench.py
python work/llama_vram_v2_final_checks.py
python work/llama_vram_v2_baseline_quality.py
```

To regenerate the long references, review `work/llama_vram_v2_long.py` first. It expects the two expanded models under its own `work/` and the adapters in `outputs/`. Some historical scripts assume the original snapshot layout, retrain adapters or recreate large files. Use a copy of the complete snapshot or adjust the paths explicitly. Earlier results may also depend on the archived DLL for that run.

## Compare runs fairly

Use the same context, KV format, flash attention setting, batch and microbatch sizes, output length, warmup, graph limit and task order. Run GPU tests sequentially. The original tests left other workstation processes running. Report first-token latency separately from decode throughput.

Count the weights, adapters, patches, indexes, caches, allocator and CUDA context. Record shared memory separately and add a continuous peak trace for new tests. Report GGUF size, compressed archive size and working VRAM independently. Compare with expanded mixed weights for numerical equivalence and with the original Q4 for answer quality and efficiency.
