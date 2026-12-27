# Task profiles, selective Q4 restoration and adapter training

December 27, 2026. Standard fine-tuning produced a 3.4695 GB compressed base and adapter (29.49% savings). Selective Q4 restoration and training on verified teacher answers used 3.4761 GB (29.36%). Both totals count serialized streams and metadata. Working VRAM was still unmeasured at this stage.

The teacher variant lost 16 correct answers. It also fell short of matching the source totals in every protected domain on both sets. The tests covered short Python expressions and arithmetic.

## Choosing a profile by task

Development results suggested using `protected30` with the first adapter for code, and `teacher_restore` with the teacher adapter for arithmetic. The experiment fixed this rule before generating 64 new questions per domain. Explicit labels selected each profile. The rule never looked at individual candidate answers.

The new questions used familiar templates and wider number ranges without repeating previous texts. Neither training nor routing used this set. Earlier results were already known when the comparison was designed.

| Domain | Original Q4 /64 | Selected profile /64 | Correct baseline answers lost |
|---|---|---|---|
| programming | 41 | 51 | 3 |
| arithmetic | 46 | 51 | 4 |

Totals matched or beat the source in both domains, yet some previously correct answers were lost.

| Shared base and patch codec | Both profiles, GB | Savings vs source |
|---|---|---|
| raw_zstd3 | 3.6339 | 26.15% |
| planes_zstd9 | 3.5648 | 27.56% |
| context_rans | 3.5107 | 28.66% |

Storage includes one compressed base, both complete GGUF adapters and original Q4 bytes for changed positions in eight blocks with metadata and indexes. The format map identifies patch positions. Decoding passed bitwise checks. Generation still used two expanded GGUFs and a server restart between domains. In-VRAM switching latency and working cache usage remained open.

## Paired quality comparisons

The first table uses 48 new questions per task excluded from training, block selection and checkpoint selection. Both branches saw the same test. Results from the first branch were known when designing the second.

| Variant | Code /48 | Arithmetic /48 | Correct baseline answers lost |
|---|---|---|---|
| Original Q4_K_M | 35/48 | 39/48 | 0 |
| Mixed quantization | 21/48 | 37/48 | 22 |
| Mixed with standard fine-tuning | 38/48 | 36/48 | 13 |
| Selective Q4 restoration | 20/48 | 34/48 | 24 |
| Restored Q4 and teacher answers | 32/48 | 42/48 | 10 |

The earlier 32-question sets saw repeated use. A lower score on 32 simple factual questions cannot show that knowledge was erased or that all other losses were confined to factual recall.

| Variant | Code /32 | Arithmetic /32 | Facts /32 | Correct baseline answers lost |
|---|---|---|---|---|
| Original Q4_K_M | 22/32 | 22/32 | 32/32 | 0 |
| Mixed quantization | 6/32 | 25/32 | 31/32 | 18 |
| Mixed with standard fine-tuning | 27/32 | 25/32 | 29/32 | 2 |
| Selective Q4 restoration | 5/32 | 26/32 | 31/32 | 18 |
| Restored Q4 and teacher answers | 23/32 | 24/32 | 31/32 | 6 |

## What the two branches changed

The source was a local 4,920,738,944-byte Llama 3.1 8B Instruct Q4_K_M. Restoring precision means restoring saved Q4_K blocks. There were no original FP16/BF16 weights. The 80 mixed FFN matrices cover 18,350,080 groups of 256 weights, about 4.697 billion out of 8.03 billion weights. Other matrices kept their formats. T128 uses ternary codes with two FP16 scales per 256 weights. Sizes count scales, selectors and residuals.

The first branch trained rank-eight LoRA on the 80 matrices (11,796,480 parameters) using 384 verified synthetic examples, 64 selection examples, two epochs and 96 steps. Training and validation took 21.5 minutes. The original Q4 baseline had no comparable specialization.

The second branch asked the source Q4 teacher 448 questions. Python execution or arithmetic formulas verified final answers, leaving intermediate explanations unchecked. Sampling correct texts gave 128 training and 46 selection examples, balanced by domain. Sixteen training questions, eight per task, guided precision selection. The experiment shortlisted 16 local sensitivity candidates and measured full-model answer loss for each, then tested combinations of one, two, four and eight blocks.

The selected eight blocks restored 130,125 groups, adding 6.912 MB before coding. Training calibration loss fell from 0.98858 to 0.90201.

| Restored blocks | Extra bytes before entropy coding | Calibration loss |
|---|---|---|
| 1 | 899046 | 0.96921 |
| 2 | 1749954 | 0.95220 |
| 4 | 3529042 | 0.92418 |
| 8 | 6912098 | 0.90201 |

A second rank-eight LoRA trained on this restored base for two epochs, 64 steps, batch size four and peak learning rate 0.0005. Selection loss fell from 0.57634 to 0.35251 in 7.8 minutes of training and validation. Different training sizes, texts and settings prevent isolating the teacher's effect. The no-adapter control isolates Q4 restoration.

| Teacher training step | Selection set loss |
|---|---|
| 16 | 0.47072 |
| 32 | 0.40035 |
| 64 | 0.35251 |

The native llama-server loaded a separate GGUF LoRA without merging or requantizing. Deterministic requests used a single explicit BOS, verified input lengths and a common grader. CPU PyTorch ran autograd, attention and optimization. Existing CUDA/cuBLAS libraries ran frozen linear operations on the RTX 4090. Before training, first tokens agreed with native inference on 16/16 and 8/8 probes respectively. Later tokens and intermediate computations were outside that check.

## Lossless coding and decode cost

All rows use the same restored base and adapter. Native mixed bytes and format maps passed exact round trips. Unchanged matrices use earlier full verification results.

| Scheme | Base and adapter, GB | Savings vs original GGUF |
|---|---|---|
| Zstd-3 | 3.5987 | 26.87% |
| Byte shuffle + Zstd-9 | 3.5298 | 28.27% |
| Zstd-19 on mixed FFN | 3.5224 | 28.42% |
| Contextual rANS | 3.4761 | 29.36% |
| Zstd-9 on 25% of important blocks, rANS elsewhere | 3.5106 | 28.66% |
| Zstd-9 on 50% of important blocks, rANS elsewhere | 3.5202 | 28.46% |
| Zstd-9 on 75% of important blocks, rANS elsewhere | 3.5267 | 28.33% |

Hybrids give Zstd-9 to the most sensitive mixed blocks and rANS to the rest. Unchanged matrices use Zstd-9 in hybrids and in the Zstd-19 trial, which raises the level only on mixed FFN blocks. Sensitivity does not determine access frequency in a dense network.

Serialized sizes include unchanged matrices, the model header, rANS tables, two-bit maps, offsets and the full uncompressed adapter. Existing frame headers identify the codec. There was no GPU executor for this container.

| Mixed block codec | Encode, GB/s | Decode native bytes, GB/s |
|---|---|---|
| raw_zstd3 | 0.322 | 1.103 |
| planes_zstd9 | 0.258 | 1.025 |
| planes_zstd19 | 0.023 | 0.948 |
| context_rans | 0.080 | 0.133 |

After training and evaluation, sequential CPU tests used six fixed blocks across sensitivity quantiles. Warm medians cover five decodes and three encodes. The numerator counts native quantized bytes. Timings include maps and frame checks, excluding FP16 expansion, matrix products and GPU transfer. For the first mixed base, `raw_zstd3` saved another 2.28%, `planes_zstd9` 4.17% and `context_rans` 5.64% against already reduced native groups and maps.

## Decoded caches

For frozen weights the compressed copy can stay resident while decoded blocks are discarded on eviction. Training updates require refreshing changed blocks. Count both copies whenever both occupy VRAM.

A synthetic dense trace cycled through 1,120 mixed blocks eight times, one pass per hypothetical token. An LRU cache smaller than this working set had zero warm hits. Pinning retained hits for the chosen blocks only.

| Pinned blocks | Warm LRU hits | Pinned hits | Lower bound with native cache, GB | Lower bound with FP16 cache, GB |
|---|---|---|---|---|
| 25% | 0% | 25% | 3.932 | 5.868 |
| 50% | 0% | 50% | 4.295 | 8.226 |
| 75% | 0% | 75% | 4.621 | 10.582 |

Lower bounds include the compressed hybrid base, adapter, pinned blocks and one temporary block. They exclude KV cache, activations, decoder workspace, alignment, buffers for unchanged matrices and concurrent requests. These are calculated estimates. A sparse mixture of experts could skip inactive experts. Converting this Llama would require a different architecture, training and evaluation.

## Precision budgets for overlapping tasks

A prospective design could combine a low-precision base, shared corrections and overlapping task patches. Programming can also need language, arithmetic and reasoning. Restoring original FP16 would require saving those values or enough residuals to reconstruct them. Count every available patch, index and cache.

As an illustration, if fraction p uses FP16 and everything else costs two bits, the mean is `2 + 14p` bits per weight. At 10% it is 3.4 bits, a 15% saving against ideal Q4. Saving 30% permits only about 5.7% FP16 before scales, maps, alternative copies and workspace. A two-bit map of 18,350,080 groups takes 4,587,520 bytes. A hundred independent maps would take about 459 MB. Sharing, compression and coarser groups can reduce this overhead.

Compare different levels of granularity under one memory budget, including mixed tasks and switching latency. Smaller blocks can raise routing and GPU costs. The best number of domains remains unknown. This prototype selected tasks explicitly. Switch between requests and reprocess the context. Existing KV entries reflect the previous weights, so reusing them mid-response requires separate evaluation.

## Related work

[QLoRA](https://arxiv.org/abs/2305.14314) and [LQ-LoRA](https://arxiv.org/abs/2311.12023) discuss low-rank updates and quantization. [DeepSeekMoE](https://aclanthology.org/2024.acl-long.70/) studies shared and fine-grained routed experts without establishing one discipline per expert. [QMoE](https://arxiv.org/abs/2310.16795) combines aggressive quantization with GPU decoding against BF16. [FluxMoE](https://arxiv.org/html/2604.02715v2) studies placement across compressed GPU memory and host RAM. These approaches use different models and baselines.

## Reproduction

The original read-only blob retained SHA256 `667b0c1932bc6ffc593ed1d03f895bf2dc8dc6df21db3042284a6f4416b06a29`. The private experiment archive includes questions, answers, format maps and both adapters. The source distribution excludes large weights, expanded models, adapters and caches. Check `speculative_full_model.py` and `recovery_cuda.py` for local paths. The run used Python 3.13, torch 2.9.0+cpu, NumPy, SciPy, gguf, zstandard, brotli, safetensors, transformers, psutil and a compatible llama-server.

Use `python work/expert_rebuild_base.py protected30` with `outputs/recovery_adapter_r8.gguf` or `python work/expert_rebuild_base.py teacher_restore` with `outputs/expert_adapter_r8.gguf`. The script produces `work/group_mixed_trial.gguf` and also saves the first base as `work/recovery_base_protected30.gguf`. Keep each adapter with its intended base.

Use `recovery_train.py` and `recovery_native.py` for the first base or `expert_train.py` and `expert_native.py` for the second. Preserve prior result JSONs separately to avoid resuming completed profiles. `expert_codec.py` needs native caches and local scores for ranking only. `expert_cache.py` replays the saved selections. Different hardware, scheduling or libraries can change training results.

See `expert_experiment_summary.json`, `recovery_quality.json`, `expert_quality.json`, `expert_codec_results.json` and `expert_cache_results.json`. The historical report script is `expert_report.py`.
