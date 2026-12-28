# APW Studio · Adaptive Packed Weights

**Which answers would your local model lose if you made it smaller?** Pick the tasks you care about, set a size target and compare the original model with the compressed one, question by question.

[Website](https://apw.conus.vision/) · [Studio guide](docs/STUDIO.md) · [Watch the research lecture (10:13)](https://raw.githubusercontent.com/conus-vision/apw/main/media/apw-studio.mp4) · [Report a test](https://github.com/conus-vision/apw/issues/new?template=alpha-test.md)

[![APW Studio selects a local model and domains, forecasts memory use and checks a smaller build](media/walkthrough.gif)](https://apw.conus.vision/#demo)

**First alpha** by **Volodymyr Moskvin, Conus Vision** · [info@conus.vision](mailto:info@conus.vision). I’m looking for testers and collaborators. Experiments are ongoing. I’d especially like to hear about workloads where a smaller model passed the built-in checks and still failed a real task.

### Eight billion weights, 2.65 million distinct values

We found **2,645,306 distinct FP32 patterns** across 8,030,261,312 parameters after decoding the Llama 3.1 8B Q4_K_M checkpoint. A list of those patterns takes just 10.58 MB. Preserving their positions with fixed-width indices would bring the total to **22.09 GB**. The original file already fits in **4.92 GB**.

The [lecture and research notes](docs/LECTURE.md) follow two experiments. How far can we get while preserving every value? What changes if we allow some answers to degrade and protect the tasks we care about?

[Channel permutations (03:00)](https://apw.conus.vision/?t=180#demo) · [Task priorities (04:51)](https://apw.conus.vision/?t=291#demo) · [Dynamic unpacking (06:47)](https://apw.conus.vision/?t=407#demo) · [Compare modes (08:15)](https://apw.conus.vision/?t=495#demo) · [English captions](media/apw.vtt)

## Try a plan

1. [Download the source](https://github.com/conus-vision/apw/archive/refs/heads/main.zip) and extract it on Windows. In the folder with the launcher, run `python -m pip install -r requirements.txt`. I tested with Python 3.13.
2. Double-click [APW Studio.cmd](APW%20Studio.cmd) and open **Quick guide**. The included Llama profile works for a first memory estimate without downloading weights.
3. For a live build, supply a compatible local GGUF or Ollama model and the [Windows CUDA runtime](docs/STUDIO.md#local-runtime). Choose one of 12 presets, adjust priorities across 57 domains and add a typical request. Start with a small reduction and zero allowed losses.
4. Select **Build and test**. Check the measured memory and the **Lost** column. A better average can hide a regression on a question you care about.

The engine handles planning and calibration locally. An optional [agent skill](skills/apw-studio/SKILL.md) can suggest parameters, update the open interface and analyze a completed run. Studio runs without a second LLM or an API key.

## What changed in two local tests?

| Model | Requested reduction | What we measured | Decision |
|---|---:|---|---|
| Qwen 3.5 4B, GGUF | 5% | Peak sampled VRAM fell from 3.530 to 3.397 GB. Both versions passed all eight SQL and statistics checks. | Passed these checks |
| Llama 3.1 8B, GGUF | 8% | The smaller model missed two Python answers and four arithmetic answers the original got right. | Rejected at zero allowed losses |

The target applies to weight or file bytes. GPU memory also depends on context and runtime buffers. The Qwen run used two-choice probes and the Llama run used generated answers. [See the test methods and limits](docs/STUDIO.md#what-the-tests-tell-you).

## How APW compares

These approaches address different parts of compression. The table compares what each one does. We haven’t benchmarked them head to head.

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
- [ ] Add longer prompts, executable coding tests and independent evaluation sets.
- [ ] Track peak memory across loading, prompt processing and generation on more GPUs.
- [ ] Reduce first-token latency and verify exact decoding over longer sequences.

[Research roadmap](docs/ROADMAP.md) · [Share a result or suggest an experiment](https://github.com/conus-vision/apw/issues)

## What fits in VRAM?

The following **backend experiment** used Llama 3.1 8B Instruct on one RTX 4090. Its APW profiles differ from the Studio builds above. A pinned llama.cpp backend unpacks groups of 256 weights inside the CUDA kernel for 80 feed-forward matrices. Programming and arithmetic profiles share the same dense model.

| Configuration | Median tok/s | Range (tok/s) | VRAM (GB) | VRAM saved | Median time to first token (ms) |
|---|---:|---:|---:|---:|---:|
| Original Q4_K_M | 126.68 | 121.90 to 129.20 | 5.536 | 0.00% | 23.10 |
| APW fast | 119.25 | 115.37 to 123.21 | 4.465 | 19.36% | 74.37 |
| APW exact | 92.74 | 91.28 to 95.85 | 4.465 | 19.36% | 78.20 |
| APW budget3 | 129.39 | 125.83 to 130.29 | 3.867 | 30.15% | 81.39 |

These are full-model measurements on Windows with a 512-token context and 128 generated tokens per request. VRAM is the highest observed sample. With an 8,192-token context allocation, savings fell to about 14%. [See the benchmark protocol and raw results](docs/RESULTS.md).

Choose `fast` for throughput or `exact` to reproduce the FP16 expansion of the mixed weights. On seven prompts, `exact` matched all 128 output tokens in each response. Mixed quantization loses information. Packing preserves the resulting weights exactly.

The `budget3` experiment saved 30.15% by reducing the remaining Q6 matrices to Q3. Scores fell from 51 to 49 out of 64 on Python and from 52 to 49 on arithmetic compared with `fast`. It is a benchmark variant only.

On the short Python test, `fast` solved 14 questions the original model missed, but missed three the original solved. The [paired results](docs/RESULTS.md#answer-quality) count those losses separately.

## Reproduce the backend experiment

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

- [Architecture and diagrams](docs/ARCHITECTURE.md) explain how packing and profiles work.
- [Measurements](docs/RESULTS.md) and [limitations](docs/LIMITATIONS.md) cover speed, memory and answer quality.
- [Experiment history](docs/RESEARCH_HISTORY.md) links to the earlier reports and failed approaches.
- [Roadmap](docs/ROADMAP.md) and [VS Code research notes](docs/CONTINUE_RESEARCH_VSCODE.md) describe the next experiments.
- [Sources](docs/SOURCES.md) and [third-party notices](THIRD_PARTY.md) document the code and research behind APW.

Start with the [CLI](work/llama_vram_chat.py), [runner](work/llama_vram_runner.cpp), [packer](work/llama_vram_pack.py) or [CUDA overlay](work/llama_vram_source_patch/ggml/src/ggml-cuda/vram.cu). Many other scripts under `work/` reproduce specific experiments.

The author has not selected a public license for the new APW code. [Third-party notices](THIRD_PARTY.md) cover bundled dependencies.
