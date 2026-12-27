# Build and reproduce APW

Run the commands from the directory containing `README.md` in PowerShell. The tested environment used Windows, Python 3.13, an RTX 4090 and CUDA 13.2. The [measurement protocol](RESULTS.md#short-prompts) lists the exact versions.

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
