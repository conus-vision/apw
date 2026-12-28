# APW Studio

Build a smaller model for the tasks you actually use. Pick a local checkpoint, choose from [57 domains](../studio/subjects.json) and optionally add a typical request. Studio measures how the original model responds to those examples, chooses a precision for each eligible matrix and checks the compressed result. The interface is in English. Processing stays on your computer and needs no second LLM or API key.

## Start on Windows

Install the dependencies once from the directory containing the [launcher](../APW%20Studio.cmd). The tested system used Python 3.13, Windows x64 and an NVIDIA RTX 4090.

```powershell
python -m pip install -r requirements.txt
```

Double-click `APW Studio.cmd`. Leave its console open while using the browser. Studio listens on a random port on `127.0.0.1` and prints the local address. Press Ctrl+C in the console to exit. To open the address yourself, use `python -m studio serve --no-browser`.

The source archive includes planning, the domain library and offline tests. The full local installation also includes the Windows runtime and a pinned model. The [runtime instructions](#local-runtime) explain what to add for live builds.

Open **Quick guide** for the five steps in the browser. Choose a **Domain preset** to set an initial group of priorities. The [12 presets](../studio/presets.json) include web development, data analysis, cloud operations, writing and multilingual support. Edit the selection to match your tasks. A preset does not start a build.

## Build for your workload

1. **Model** lists trusted single-file GGUFs in `../models/` and downloaded Ollama models. Add a file to that folder and use the refresh button. Set `APW_MODELS_DIR` for a different GGUF directory or `OLLAMA_MODELS` for another Ollama store. Studio reads the local manifests and blobs directly. Cloud-only entries have no weights to compress.
2. **Output** selects a standalone GGUF or APW packets. Set the reduction target and, optionally, a GPU memory limit in decimal MB. The target ranges from 1% to the smaller of 22% and the model's estimated maximum. Keep enough GPU memory free for the original model.
3. **Browse 57 domains** opens the searchable checklist. Filter by category, select several domains and choose **Done**. **Clear selection** removes the defaults. Priority 3 has three times the calibration weight of priority 1. **Off** removes the domain from the acceptance criteria.
4. **Add a task example** accepts a short request, such as “Rank stores by monthly sales in PostgreSQL and explain how to handle ties.” Keep it below 384 model tokens and 1,000 characters. Studio gives the example the same weight as all selected domain examples combined. The example affects calibration. Only the separate built-in questions count toward the test results. Avoid secrets because Studio saves the text in local plans, logs or reports.
5. **Build and test** creates one candidate. Review the measured memory and the scores for each domain. Expand the comparison to inspect individual losses. The top-right history menu reopens up to 20 completed comparisons.

| Output | Reduction target | Files to keep |
|---|---|---|
| GGUF | Minimum reduction in the original file size | One standalone `candidate.gguf` |
| APW | Reduction in equivalent weight bytes, including packet overhead, relative to the original GGUF size | The `candidate.apw` directory, original GGUF and APW CUDA runtime |

APW packets are available only for the packaged [Llama 3.1 8B Instruct Q4_K_M](REPRODUCIBILITY.md#if-you-have-the-source-archive). The original checkpoint stays intact in both modes. An APW build consumes additional disk space even when it saves GPU memory.

## What the tests tell you

| Mode | When Studio uses it | What a correct answer means |
|---|---|---|
| Live calibration | A different checkpoint, an additional domain or a task example | The model prefers the expected continuation to a distractor at the first token where they differ. Choose 1 to 4 checks per selected domain. |
| Packaged calibration | The bundled Llama with only Python, arithmetic or general knowledge selected and no task example | A generated short answer matches the reference after limited formatting normalization. Choose 1 to 32 [held-out questions](../outputs/group_quant_questions.json) per domain. All three domains appear for comparison. |

A **loss** is a previously correct answer the new model missed. A gain on another question cannot offset it. A run passes when every selected domain stays within the allowed losses and the highest sampled candidate VRAM stays within the optional limit. Zero losses can still mean both versions got a question wrong. Check the original score, too.

The live checks are small, two-choice probes. They cannot establish that a model writes correct software, translates well or retains all of a subject. Test the result on independent examples from your workload. A task example changes how weights are compressed. It does not train the model or delete knowledge of unselected subjects.

### Local measurements

These Studio runs use a different planner from the [v0.4 backend experiments](ITERATION_V04_IMATRIX_FA.md). The following runs used a 5% reduction target, four checks per selected domain and a 512-token context. Each model kept the eight elementary two-choice answers it originally got right.

| Model and output | Domains | Highest sampled VRAM, original | Candidate | Output size |
|---|---|---:|---:|---:|
| Qwen 3.5 4B GGUF | SQL and statistics | 3.530 GB | 3.397 GB | 2.516 GB file, down from 2.649 GB |
| Llama 3.1 8B APW | HTML & CSS and UI & UX design, plus a form design request | 5.360 GB | 5.182 GB | 2.395 GB of additional packets |

In the separate packaged profile at an 8% target, the Llama GGUF reduced observed VRAM from 5.539 to 5.146 GB and lost two previously correct Python answers and four arithmetic answers. Two of the arithmetic answers gave the right value inside an expression and failed the strict format check. That candidate failed the strict zero-loss threshold. The [earlier APW benchmarks](RESULTS.md) used different settings and workloads.

Note that `studio-probe.exe` (live table above) reported a **5.360 GB** baseline on Llama 3.1 8B, whereas `llama-vram-runner.exe` (packaged and backend benchmarks) reported **5.536–5.539 GB** (~178 MB higher). The two binaries allocate different context/batch/graph buffers (`batch=384`, no pinned `token_embd` override in `studio-probe` vs `batch=256/512` and explicit GPU embedding placement in `llama-vram-runner`), so compare each candidate only against its own runner's baseline.

### Live calibration limits & the Q2 guardrail

Each of the 57 domain templates in `studio/subjects.json` currently uses **one short example** (130–188 characters, median 157) for activation calibration and up to 4 elementary two-choice probes (167/228 expected answers are ≤8 characters). Those checks detect severe collapse, not regressions in real code generation, multi-step reasoning or long-context recall.

The greedy knapsack planner can also assign low-sensitivity early layers directly to `Q2_K` even at a **1% target** (for example, run `20261227-231348` dropped two matrices to `Q2_K` and three to `Q3_K`, losing one Python and one arithmetic answer). Use `--min-bits 3` in `studio.control` (or `plan_alternatives()` in `studio/planner.py`) to compare a **Q3-only** guardrail (available up to ~12% on Llama 3.1 8B) against the default `Q2/Q3/Q4` allocation. `plan()` and `studio.control analyze` also emit explicit warnings whenever a plan drops matrices to `Q2_K` or relies on two-choice probes.

## Command line

List available model IDs, names, domain IDs and compatibility notes. Substitute an installed model name or its ID for `qwen3.5:4b`.

```powershell
python -m studio list
python -m studio plan --model qwen3.5:4b --subjects sql=3 statistics=2 --saving 5
python -m studio build --model qwen3.5:4b --subjects sql=3 statistics=2 --saving 5 --tests 4
python -m studio build --model llama31 --format apw --subjects web=3 design=2 --saving 5 --example "Build an accessible booking form in HTML and CSS."
python -m studio plan --format gguf --weights 3 3 0 --saving 8
python -m unittest studio.test_studio studio.test_live
```

The three legacy weights are Python, arithmetic and general knowledge in order. The optional flags `--vram-mb` and `--max-lost` apply to either mode. Use the run directory from a passing build to try a short prompt.

```powershell
python -m studio ask "..\studio-runs\RUN_ID" "Write a SQL statement to count rows in the customers table."
```

## Control Studio with an AI assistant

The [APW Studio skill](../skills/apw-studio/SKILL.md) gives a local coding assistant access to the same planner and the open Studio window. For Codex, copy the `skills/apw-studio` folder to your skills directory and open a new session in the project. The controller needs no MCP service. Your assistant can read local settings, including any task example, so keep sensitive material out of the example field.

Try asking “Plan a GGUF for SQL and statistics, aim for 5% smaller, keep zero allowed losses and show me the settings before building.” You can also use the controller directly from the project folder.

```powershell
python -m studio.control presets
python -m studio.control suggest --model llama31 --preset code --saving 5 --min-bits 3 --max-lost 0
python -m studio.control current
```

The first two commands work without a browser. For the next steps leave Studio running. Replace `N` with the version from `current` and `M` with the **new** draft version from `apply`. Use a local model with the required runtime for the build. A newer edit invalidates the old version.

```powershell
python -m studio.control apply --version N --preset code --format gguf --saving 5 --max-lost 0
python -m studio.control build --version M
python -m studio.control status
python -m studio.control history
python -m studio.control analyze RUN_ID
```

Applying a plan only updates the controls. Use the run ID from history for analysis. Review the original scores, measured VRAM, lost answers and failed limits before deciding whether to reduce the target.

## Files and limits

Each run writes to a new directory under `../studio-runs/`. Override this path with `APW_STUDIO_RUNS`. Keep free disk space for the source-sized temporary blocks, output and logs. Studio removes temporary blocks after a run. Rejected candidates and complete files from interrupted evaluations may remain available for inspection.

- `plan.json` records the target, precision allocation and source checksum. In live mode the browser preview shows a budget. The final allocation becomes available after calibration.
- `baseline.json` and `trial.json` contain raw measurements. Live results include per-question logit differences. `moments.bin` holds activation statistics.
- `report.json` records the artifact checksum, measured GPU memory, question-level outcomes and the decision. The build command returns 0 for a pass, 2 for rejection, 3 for cancellation and 1 for an error.

The [model scanner](../studio/models.py) checks the GGUF header and supported dense feed-forward tensors before listing a model. Some Llama, Qwen, Gemma, Mistral and Phi layouts qualify. Compatibility still depends on the tokenizer, available memory and local llama.cpp build. Studio skips unsupported layouts, embedding models with pooling metadata and split checkpoints. It has been tested end to end with the two checkpoints in the measurement table.

## How live calibration works

The [native probe](../studio/probe.cpp) measures input and output energy during inference on domain examples. It samples 64 rows per eligible matrix and estimates activation-weighted reconstruction error for Q3_K and Q2_K. The [planner](../studio/planner.py) assigns each matrix the original format, Q3_K or Q2_K under a byte budget. [Studio](../studio/live.py) requantizes selected matrices with per-channel importance weights. It copies other tensors unchanged. Live APW uses one format per eligible matrix inside native packets.

Packaged GGUF uses the [cached calibration](../studio/catalog.json) for 80 matrices. Packaged APW can choose a precision separately for each of 18,350,080 groups of 256 weights. Its [packet writer](../studio/formats.py) accounts for maps, ranks and alignment. Neither Studio path adds trained adapters.

The VRAM forecast subtracts expected savings from a recorded Llama baseline or a rough allowance of file size plus 850 MB for other models. APW adds an estimated 168 MB for working memory. A VRAM target can force additional compression. It does not cap allocations. DXGI samples measure local GPU usage during the comparison, excluding the separate live calibration pass. Context length, drivers and backend buffers can change the result.

## Local runtime

Live builds require a supported GGUF, NVIDIA CUDA and `../runtime/windows-x64/bin/studio-probe.exe` alongside the matching APW backend DLLs. Use the [backend build instructions](REPRODUCIBILITY.md) to restore the pinned llama.cpp headers, vendor directory, libraries and CUDA backend. Run [build_probe.cmd](../studio/build_probe.cmd) from a Visual Studio 2022 x64 developer shell. Its defaults use the private package layout. For a local build, set `APW_BUILD` to the build directory containing the `src` and `ggml/src` import libraries, and `APW_BIN` to the runtime directory above. Make CUDA available through `CUDA_PATH` or `PATH`.

The packaged profile also needs `llama-vram-runner.exe`, the pinned GGUF at `../models/Llama-3.1-8B-Instruct-Q4_K_M.gguf` or `APW_MODEL`, and the tokenizer and caches in `../research/snapshot/work/` or `APW_ASSET_WORK`. These include `vram_pack/tokenizer.json`, `domain_quant_cache/` and, for APW, `group_quant_cache/*.scores.npy`. The [catalog builder](../studio/catalog_build.py) regenerates aggregate estimates from the original private package and its checksum manifest.

First alpha by Volodymyr Moskvin, Conus Vision. Experiments continue. [Test the alpha or propose a collaboration](https://apw.conus.vision/#contact) · [info@conus.vision](mailto:info@conus.vision) · [Project](https://github.com/conus-vision/apw)
