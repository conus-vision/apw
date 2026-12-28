# Adaptive Packed Weights (APW) · First Alpha

**Which answers survive compression?** We took a local Llama 3.1 8B Instruct model from **6.178 to 5.159 GB** of peak GPU memory. It decoded **18.9% faster** on one RTX 4090. Its short-answer score fell from 196 to 187 out of 512.

A drop of nine hides **46 lost answers and 37 new correct ones**. APW kept 150 of the 196 questions the Q4_K_M source got right. If your application depends on one of those 46, the total score can be misleading.

[![Each mark is one of 512 questions. APW kept 150 correct answers, lost 46 and gained 37.](media/answer-changes.gif)](https://raw.githubusercontent.com/conus-vision/apw/main/media/apw-comparison.mp4)

[Watch the film · 2:27](https://raw.githubusercontent.com/conus-vision/apw/main/media/apw-comparison.mp4) · [Transcript and subject scores](docs/RESEARCH_UPDATE.md) · [Slides](media/APW-comparison.pptx) · [PDF](media/APW-comparison.pdf) · [CSV](media/apw-comparison.csv) · [Website](https://apw.conus.vision/)

**APW Studio** builds and tests smaller GGUF models locally on Windows. Choose from 57 domain templates, set your priorities and [try a plan](#try-a-plan). **APW Backend** is the CUDA research prototype behind the [16-configuration comparison](docs/COMPARISON.md). These measurements cover four subjects on one checkpoint.

**First alpha by Volodymyr Moskvin, Conus Vision** · [info@conus.vision](mailto:info@conus.vision). Experiments continue. I welcome collaborators and testers, especially if you can share a task that broke after compression. [Report a test](https://github.com/conus-vision/apw/issues/new?template=alpha-test.md) · [Licensing status](THIRD_PARTY.md)

## Public downloads and local builds

**APW GGUF returned seven more correct short answers than the public IQ3_M, but nine fewer multiple-choice answers.** Both lost 46 short answers that Q4 got right. The public file used 115 MB less GPU memory. The ranking changes with the test format.

| Model | Disk GB | Peak GB | tok/s | KL to BF16¹ | Choice / 512 | Short / 512 |
|---|---:|---:|---:|---:|---:|---:|
| Public BF16 | 16.069 | 17.346 | 50.4 | 0.0025 | 195 | 199 |
| BF16 + RoPE | 16.069 | 17.346 | 50.7 | 0.0000 | 194 | 201 |
| Q4_K_M | 4.921 | 6.178 | 132.9 | 0.0325 | 194 | 196 |
| Public Q3_K_M | 4.019 | 5.276 | 151.8 | 0.0856 | 167 | 168 |
| Public IQ3_M | 3.785 | 5.044 | 160.2 | 0.1002 | 212 | 180 |
| IQ3_M | 3.785 | 5.044 | 161.1 | 0.1220 | 199 | 179 |
| APW GGUF | 3.902 | 5.159 | 158.0 | 0.1651 | 203 | 187 |
| APW mix850 | 6.318 | 5.073 | 148.0 | 0.2576 | 189 | 152 |

¹ Lower KL means closer predictions to **BF16 + RoPE** on 512 forced tokens. The [public BF16 download](https://huggingface.co/bartowski/Meta-Llama-3.1-8B-Instruct-GGUF/blob/58a2c0f0e63c32d8d06d1b59d05de6b1e3b9c214/Meta-Llama-3.1-8B-Instruct-bf16.gguf) lacks the rotary position factors present in Q4. We tested it as delivered and with those factors added to a separate copy. All 291 original tensors stayed byte-for-byte identical. Both versions use the same precomputed input tokens.

All eight rows use Q8_0 KV and Flash Attention on one RTX 4090. Public rows use downloaded GGUFs. Q4_K_M is the unchanged, already quantized local source for IQ3_M and both APW builds. The two answer columns score the same 512 template questions. Short answers must finish within six tokens and match the expected integer or name exactly.

**Where did the seven extra short answers come from?** APW got 73 ordering questions right to public IQ3_M’s 58. On the other three subjects combined, APW trailed by eight. IQ3_M also decoded slightly faster. Test a representative workload before choosing either file.

The standalone APW recipe uses standard GGUF blocks. Mix850 needs a separate base and custom kernels. [Full comparison and domain scores](docs/COMPARISON.md) · [Research slides](media/APW-comparison.pptx)

## Historical backend v0.4 · How much do the weights save?

On Llama 3.1 8B Instruct, **`ffn80_q3im_q6q4` was the leading standalone GGUF in the original v0.4 set near 5.1 GB.** This historical comparison predates the broader preset sweep. The model uses standard blocks. Rebuilding it requires the research inputs. Running the measured Q8_0 cache configuration requires a Flash Attention build. The mix850 sidecar needs APW kernels.

<!-- audit headline -->
| Q8_0 KV · FA on | GB | Saved vs F32 | Saved vs Q8_0 | tok/s | KL | Tasks | Lost/gained vs F16 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Q4_K_M | 6.178 | 19.1% | 0.0% | 128.4 | 0.0009 | 35/48 | 3/0 |
| GGUF · Q3im + Q6→Q4 | 5.159 | 32.5% | 16.5% | 153.8 | 0.1193 | 39/48 | 2/3 |
| APW · mix850 + Q6→Q4 | 5.073 | 33.6% | 17.9% | 144.9 | 0.2146 | 36/48 | 4/2 |
<!-- end audit -->

Peak VRAM and decode rate use a context capacity of 8,192 tokens on one RTX 4090. Compare with **6.178 GB** for the same Q8_0 KV cache and Flash Attention (FA) on. The **7.640 GB** F32 KV reference comes from v0.2 with FA off and a different prompt, build and sampling method. The 1.462 GB gap includes all those changes. A [same-input rerun](docs/ITERATION_V04_IMATRIX_FA.md#independent-check-with-the-same-input) measured 8.082 → 6.178 GB for the cache and FA change alone. The archived percentages keep their original denominators.

KL measures drift from Q4_K_M on one forced passage. The 48 greedy tasks use a separate run. The GGUF lost two checks and gained three against F16 KV. Even the unchanged Q8_0 model lost three. One unfinished math answer inflates the mix850 total by one. These small samples cannot establish a quality gain.

[![VRAM and logit drift for GGUF and APW](media/v04-tradeoffs.svg)](docs/ITERATION_V04_IMATRIX_FA.md)

[Full v0.4 measurements](docs/ITERATION_V04_IMATRIX_FA.md) · [What changed after the lecture](docs/LECTURE.md) · [Rebuild requirements](docs/REPRODUCIBILITY.md)

### Eight billion weights, 2.65 million distinct values

We found **2,645,306 distinct FP32 patterns** across 8,030,261,312 parameters after decoding the Llama 3.1 8B Q4_K_M checkpoint. A list of those patterns takes just 10.58 MB. Preserving their positions with fixed-width indices would bring the total to **22.09 GB**. The original file already fits in **4.92 GB**.

The archived [v0.2 lecture and research notes](docs/LECTURE.md) follow two experiments. How far can we get while preserving every value? What changes if we allow some answers to degrade and protect the tasks we care about?

[Channel permutations (03:00)](https://apw.conus.vision/?t=180#demo) · [Task priorities (04:51)](https://apw.conus.vision/?t=291#demo) · [Dynamic unpacking (06:47)](https://apw.conus.vision/?t=407#demo) · [Compare modes (08:15)](https://apw.conus.vision/?t=495#demo) · [English captions](media/apw.vtt)

## Try a plan

[![APW Studio selects a local model and domains, forecasts memory use and checks a smaller build](media/walkthrough.gif)](https://apw.conus.vision/#guide)

1. [Download the source](https://github.com/conus-vision/apw/archive/refs/heads/main.zip) and extract it on Windows. In the folder with the launcher, run `python -m pip install -r requirements.txt`. I tested with Python 3.13.
2. Double-click [APW Studio.cmd](APW%20Studio.cmd) and open **Quick guide**. The included Llama profile works for a first memory estimate without downloading weights.
3. For a live build, supply a compatible local GGUF or Ollama model and the [Windows CUDA runtime](docs/STUDIO.md#local-runtime). Choose one of 12 presets, adjust priorities across 57 domains and add a typical request. Start with a small reduction and zero allowed losses.
4. Select **Build and test**. Check the measured memory and the **Lost** column. A better average can hide a regression on a question you care about.

The engine handles planning and calibration locally. An optional [agent skill](skills/apw-studio/SKILL.md) can suggest parameters, update the open interface and analyze a completed run. Studio runs without a second LLM or an API key.

## What changed in two local tests?

| Model | Requested reduction | What we measured | Decision |
|---|---:|---|---|
| Qwen 3.5 4B, GGUF | 5% | Peak sampled VRAM fell from 3.530 to 3.397 GB. Both passed 8/8 elementary two-choice SQL and statistics probes. | Passed these checks |
| Llama 3.1 8B, GGUF | 8% | 5.539 to 5.146 GB. Two Python and four arithmetic answers failed the strict comparison. | Rejected at zero allowed losses |

The target applies to weight or file bytes. GPU memory also depends on context and runtime buffers. The Qwen run used two-choice probes and the Llama run used generated answers. [See the test methods and limits](docs/STUDIO.md#what-the-tests-tell-you).

## How APW compares

The [direct comparison](docs/COMPARISON.md) tests size, speed and answer changes on one RTX 4090. An off-the-shelf GGUF and a model requantized from an existing Q4 can have nearly identical file sizes and different errors. We report them separately. The comparison also distinguishes published server benchmarks from local results.

**Where specialization might help.** For a SQL assistant, use representative queries during calibration, then test new schemas and track every previously correct query that breaks. A general-purpose quantization is the baseline to beat. The [specialization plan](docs/ROADMAP.md#specialization-by-task) sets a memory limit and separate loss limits for critical and unrelated tasks.

**Could precision change between requests?** A future backend could load [stored corrections](docs/ARCHITECTURE.md#dynamic-precision-recovery) for a selected task before the prompt runs. The existing profile prototype keeps corrections in memory. A working on-demand version must account for transfer time, cache invalidation and storage.

| Approach | How it works | Where it fits |
|---|---|---|
| [llama.cpp quantization](https://github.com/ggml-org/llama.cpp/blob/master/tools/quantize/README.md) | Converts GGUF weights to a chosen quantization type. Supports importance matrices, per-tensor choices and size targets. | Use it directly for a portable GGUF with control over tensor formats. |
| [AWQ](https://arxiv.org/abs/2306.00978) | Uses activation statistics to identify important weight channels and rescales them to reduce quantization error. | Useful for low-bit weight quantization with a compatible inference stack. |
| [GPTQ](https://arxiv.org/abs/2210.17323) | Uses approximate second-order information to compensate for error as it quantizes weights. | Useful for post-training quantization with calibration data and a GPTQ-compatible runtime. |
| [APW Studio](docs/STUDIO.md#how-live-calibration-works) | Weights examples by task priority, assigns precision within a byte budget and checks previously correct answers by domain. | Use it to decide whether one local build saves enough memory while meeting your loss limits. |

**What you gain.** You can trace a rejected build to specific answers, keep the original model intact and export a standalone GGUF. The experimental APW packet format can also keep mixed-precision weights packed during generation on the supported Llama checkpoint.

**What you give up.** Live calibration adds compute time and needs enough memory to run the original. APW packets require the original GGUF and a custom backend. A domain choice changes calibration priorities. It cannot isolate knowledge, remove unrelated subjects or guarantee performance on unseen tasks.

## Work in progress

- [ ] Compare several builds under the same memory budget and allow separate loss limits for each domain.
- [ ] Extend executable coding tests, match measured VRAM and compare direct conversions from higher precision.
- [ ] Track peak memory across loading, prompt processing and generation on more GPUs.
- [ ] Reduce first-token latency and verify exact decoding over longer sequences.

[Research roadmap](docs/ROADMAP.md) · [Share a result or suggest an experiment](https://github.com/conus-vision/apw/issues)

## Archive · v0.2 with T128, F32 KV and FA off

The following **backend experiment** used Llama 3.1 8B Instruct on one RTX 4090. Its APW profiles differ from the Studio builds above. A pinned llama.cpp backend unpacks groups of 256 weights inside the CUDA kernel for 80 feed-forward matrices. Programming and arithmetic profiles share the same dense model.

<!-- audit history -->
| Configuration | Median tok/s | Range (tok/s) | VRAM (GB) | VRAM saved | Median TTFT (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original Q4_K_M | 126.68 | 121.90 to 129.20 | 5.536 | 0.00% | 23.10 |
| APW fast | 119.25 | 115.37 to 123.21 | 4.465 | 19.36% | 74.37 |
| APW exact | 92.74 | 91.28 to 95.85 | 4.465 | 19.36% | 78.20 |
| APW budget3 | 129.39 | 125.83 to 130.29 | 3.867 | 30.15% | 81.39 |
<!-- end audit -->

These are full-model measurements on Windows with a 512-token context and 128 generated tokens per request. VRAM is the highest observed sample. With an 8,192-token context allocation, savings fell to about 14%. [See the benchmark protocol and raw results](docs/RESULTS.md).

This experiment compared `fast` for throughput with `exact` to reproduce the FP16 expansion of the mixed weights. On seven prompts, `exact` matched all 128 output tokens in each response. Mixed quantization loses information. Packing preserves the resulting weights exactly.

The `budget3` experiment saved 30.15% by reducing the remaining Q6 matrices to Q3. Scores fell from 51 to 49 out of 64 on Python and from 52 to 49 on arithmetic compared with `fast`. It is a benchmark variant only.

On the short Python test, `fast` solved 14 questions the original model missed, but missed three the original solved. The [paired results](docs/RESULTS.md#answer-quality) count those losses separately.

## Reproduce the v0.2 backend experiment

**The source archive includes code and measurements.** Running inference also requires the matching checkpoint, adapters and packed weights. See [setup and build instructions](docs/REPRODUCIBILITY.md) for the exact files and the source-only workflow.

With the full private package, open PowerShell in this directory using Python 3.13 and the local CUDA runtime.

```powershell
python -m pip install -r requirements.txt
python tools/bootstrap_local.py
. .\tools\env.ps1
python work/llama_vram_chat.py --task "Write a Python function that preserves list order while removing duplicates" --profile programming --context 4096 --tokens 128 --compute-mode exact
```

Use `--profile programming`, `arithmetic` or `base` to select a profile for one request. The default, `auto`, uses keywords. Switching profiles clears the KV cache. Increase `--context` to fit the prompt and response together.

## Explore the project

- [Original lecture · 10:13](docs/LECTURE.md) covers equal values, position maps, channel permutations and earlier APW prototypes.

- [Architecture and diagrams](docs/ARCHITECTURE.md) explain how packing and profiles work.
- [Measurements](docs/RESULTS.md), [v0.3 controls](docs/ITERATION_V03_CONTROLS.md), [v0.4 `imatrix` + FA](docs/ITERATION_V04_IMATRIX_FA.md) and [limitations](docs/LIMITATIONS.md) cover speed, prefill latency, KV cache, memory and answer quality.
- [Experiment history](docs/RESEARCH_HISTORY.md) links to the earlier reports and failed approaches.
- [Roadmap](docs/ROADMAP.md) and [VS Code research notes](docs/CONTINUE_RESEARCH_VSCODE.md) describe the next experiments.
- [Sources](docs/SOURCES.md) and [third-party notices](THIRD_PARTY.md) document the code and research behind APW.

Start with the [CLI](work/llama_vram_chat.py), [runner](work/llama_vram_runner.cpp), [packer](work/llama_vram_pack.py) or [CUDA overlay](work/llama_vram_source_patch/ggml/src/ggml-cuda/vram.cu). Many other scripts under `work/` reproduce specific experiments.

The author has not selected a public license for the new APW code. [Third-party notices](THIRD_PARTY.md) cover bundled dependencies.
