# Mixed T128, Q2, Q3 and Q4 groups and decoding speed

December 27, 2026. `protected30` occupied 29.97% less storage than the complete source GGUF. No profile preserved every previously correct programming and arithmetic answer on both calibration and holdout.

**Prompt correction.** In the previous series the engine added a beginning-of-sequence token to text that already contained one. This changed answers. The new protocol passes explicit token IDs with exactly one BOS and checks the number of processed tokens. The baseline ran again. Earlier storage figures still apply, but earlier scores are excluded.

## Choosing a format for each group

The experiment covered 18,350,080 groups of 256 weights, or 4,697,620,480 weights in 80 Q4_K FFN matrices. Other Llama 3.1 8B Q4_K_M tensors stayed unchanged. Candidates were T128 (−s/0/+s with two FP16 scales per group), Q2_K, Q3_K and the original Q4_K. The source was already quantized. There was no FP16 original or fine-tuning.

For 48 calibration prompts the study measured second moments of input activations separately for programming, arithmetic and factual knowledge. Gate and up estimates included the SwiGLU derivative and corresponding down-column norms. Each candidate's error was weighted and normalized by original FFN output energy. This local approximation leaves out full task gradients.

On identical token lists the activation implementation matched the stock engine's first prediction for all 48 prompts. The quality test expanded changed tensors into a separate FP16 GGUF. An expansion-only control isolated the effect of that representation.

| Control | Calibration code | Calibration arithmetic | Calibration facts | Protected answers lost across both sets |
|---|---|---|---|---|
| Original GGUF | 7/16 | 11/16 | 14/16 | 0 |
| FP16 expansion only | 7/16 | 11/16 | 14/16 | 0 |

## Storage measurements

The denominator is the full 4,920,738,944-byte file. Actual encoded lengths include unchanged tensors, scales, selectors, segment descriptions, probability tables and indexes. Each group's native bytes and format choice passed bitwise checks. Deterministic FP16 expansion was verified separately, with all expanded values compared for the initial profiles.

| Profile | Target | Zstd-3 savings | Byte planes + Zstd-9 | Contextual rANS | rANS size, GB |
|---|---|---|---|---|---|
| protected08 | 8% | 4.57% | 6.67% | 8.08% | 4.523 |
| protected15 | 15% | 11.65% | 13.30% | 14.97% | 4.184 |
| protected22 | 22% | 18.83% | 20.28% | 21.93% | 3.842 |
| protected30 | 30% | 27.48% | 28.88% | 29.97% | 3.446 |
| domain_ratio30 | 30% | 27.49% | 28.87% | 29.96% | 3.446 |
| mse_control30 | 30% | 27.17% | 28.79% | 29.97% | 3.446 |

T128 always used byte regrouping and Zstd-9. Columns specify the other formats' codecs. rANS used fixed frequency tables. The planner estimated sizes from earlier averages, so selected groups can miss the target.

| Profile | T128 | Q2 | Q3 | Q4 | Compressed format map, MB |
|---|---|---|---|---|---|
| protected08 | 6.30% | 0.91% | 3.93% | 88.87% | 0.404 |
| protected15 | 9.20% | 7.62% | 44.63% | 38.54% | 1.797 |
| protected22 | 18.18% | 22.65% | 52.50% | 6.66% | 2.196 |
| protected30 | 50.13% | 33.05% | 16.05% | 0.77% | 2.294 |
| domain_ratio30 | 50.53% | 32.63% | 15.78% | 1.05% | 2.344 |
| mse_control30 | 36.46% | 56.63% | 6.71% | 0.20% | 2.359 |

Shares cover only the selected FFN groups. The raw selector map uses two bits per group, about 4.59 MB total. Encoding preserves the chosen groups exactly. The files omit residuals needed to recover original Q4 after requantization.

## Calibration

No correct programming or arithmetic answer could regress. The allowed factual score loss was 25 percentage points. `protected` takes the larger sensitivity of the two protected domains. `domain_ratio` favors groups with higher relative factual sensitivity. `mse_control` ignores task statistics.

| Profile | Code /16 | Arithmetic /16 | Facts /16 | Correct code and arithmetic answers lost | Passed both checks |
|---|---|---|---|---|---|
| protected08 | 7/16 | 10/16 | 15/16 | 3 | No |
| protected15 | 7/16 | 9/16 | 15/16 | 4 | No |
| protected22 | 7/16 | 6/16 | 14/16 | 8 | No |
| protected30 | 7/16 | 7/16 | 14/16 | 7 | No |
| domain_ratio30 | 8/16 | 6/16 | 13/16 | 7 | No |
| mse_control30 | 4/16 | 3/16 | 12/16 | 12 | No |

No candidate qualified. Before opening the holdout, the protocol specified testing `protected30` and the mildest option, `protected08`, in that case. Neither was selected by holdout score.

## New holdout

The 96 English questions included 32 per domain and were fixed before testing. They played no part in activation collection or bit allocation. The 48 calibration questions came from prior experiments. The holdout used short Python snippets, arithmetic and factual answers. One square-root question appeared in the facts set. It stayed there after results were available.

| Profile | Code /32 | Arithmetic /32 | Facts /32 | Previously correct code and arithmetic answers lost |
|---|---|---|---|---|
| Original GGUF | 22/32 | 22/32 | 32/32 | 0 |
| FP16 expansion only | 22/32 | 22/32 | 32/32 | 0 |
| protected30 | 6/32 | 25/32 | 31/32 | 18 |
| protected08 | 15/32 | 22/32 | 32/32 | 8 |

Strict answer formatting affected one of the 16 Python losses for `protected30`. The answer contained the correct final number plus an extra dictionary. Other errors included incorrect numbers, strings and lists. Arithmetic rose from 22 to 25 after losing two correct answers and gaining five. Scoring rules stayed fixed.

## Uniform FFN controls

The same 80 tensors ran with uniform Q3_K or Q2_K under the corrected protocol. These controls used native GGUF kernels and previous full encoding sizes. Mixed candidates used the verified FP16 expansion.

| Control | rANS savings | Code /32 | Arithmetic /32 | Facts /32 | Previously correct code and arithmetic answers lost |
|---|---|---|---|---|---|
| uniform_ffn_q3 | 16.84% | 15/32 | 19/32 | 32/32 | 14 |
| uniform_ffn_q2 | 27.80% | 10/32 | 18/32 | 32/32 | 25 |

At a 30% target, sensitivity scoring raised calibration code accuracy from 4 to 7 out of 16 and arithmetic from 3 to 7 relative to MSE. Both missed the preservation criterion. On holdout, `protected30` trailed uniform Q2 on code (6 versus 10) and led on arithmetic (25 versus 18), with slightly more storage savings.

## Domain overlap

| Domain pair | Rank correlation of estimated Q2 error |
|---|---|
| Code and arithmetic | 0.9032 |
| Code and facts | 0.8932 |
| Arithmetic and facts | 0.9108 |

The sample covers 327,680 groups. Similar rankings may explain why isolating losses proved difficult. They measure local error on prompt activations. They cannot establish a group's full contribution to generated answers or rule out other separation methods.

## Lossless decoding

Savings use the earlier whole-file benchmark. CPU speeds were measured again, sequentially, on three real matrices per format with two warmups and five timed runs. They include CRC, output allocation and inverse transforms without disk I/O. Other quality and size tests started afterwards.

| Codec | Savings on the full source GGUF | Q4: GB/s | Q2: GB/s | Q3: GB/s |
|---|---|---|---|---|
| Standard Zstd-3 | 1.85% | 0.741 | 0.775 | 1.733 |
| Optimized byte planes + Zstd-9 | 4.09% | 0.631 | 0.669 | 1.052 |
| Optimized contextual rANS | 5.51% | 0.083 | 0.052 | 0.085 |

rANS replaced binary search with lookup tables and fused symbol decoding with native Q2/Q3/Q4 reconstruction. Byte-plane inversion used small cache-friendly tiles. Compressed streams stayed unchanged. Frequency data generates working tables of 1 MiB for Q4, 256 KiB for Q2 and 64 KiB for Q3.

Q4 rANS sped up 2.61x and byte-plane decoding 1.64x. Plain Zstd favored latency, contextual rANS size, and byte planes with Zstd-9 offered a middle ground on this CPU. Fragment speeds cannot establish full-model decoding time, GPU throughput or VRAM. The expanded GGUF served only for quality checks.

## Method and reproduction

[AWQ](https://arxiv.org/html/2306.00978v5) uses activations to identify sensitive weights. [Task-Circuit Quantization](https://arxiv.org/html/2504.07389v2) considers quantization impact and gradient salience. The simplified local method here did not reproduce either paper. T128 is a custom approximation. Full-task gradients, training, FP16 optimization and post-quantization recovery remain separate experiments.

Use a separate working copy with the original tables and configurations. Resumable scripts skip saved results. Run `domain_compression_profiles.py` without `--quality` for Q2/Q3 caches, then `group_quant_questions.py`, `group_activation_calibration.py`, `group_quality.py`, `group_sensitivity_scores.py`, `run_group_pipeline.py`, `group_uniform_controls.py` and `report_group_mixed.py`.

The historical run used Python, NumPy, SciPy, Torch, gguf, zstandard, brotli, psutil, Ollama libraries, Windows decoders and the same local checkpoint. Review paths in `speculative_full_model.py` and related scripts. The experiment archive contains C sources, DLLs built with MinGW GCC `-O3 -shared`, frequencies, moments, questions, format allocations and answers. It excludes original weights, intermediate errors and the expanded model. The source blob stayed unchanged. `work/group_mixed_trial.gguf` is the expanded last trial.
