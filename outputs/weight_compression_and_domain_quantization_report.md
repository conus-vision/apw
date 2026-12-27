# Coordinate predictors and task-specific quantization

December 27, 2026. Llama 3.1 8B Instruct Q4_K_M on Windows with an RTX 4090.

Reordering weights produced a small additional lossless saving. A separate pilot used quality limits for selected tasks to decide where to lower precision. The same groups affected several tasks, making it difficult to confine losses to one domain.

## Lossless coordinate prediction

The study screened 36 configurations, including two controls. Three disjoint samples of 2,088,192 weights each covered all 193 Q4_K tensors and 32 layers. Candidates included linear and quadratic predictors, periodic coordinate bits, formulas by matrix family and region, coordinate-dependent distributions and learned partition trees. Sizes include parameters and sampled block coordinates.

The predictor chooses among 16 local codes using coordinates alone or existing Q4 parameters. The decoder never receives the original value as an input.

$$q_i=(\widehat q(l,r,c;\theta)+e_i)\bmod 16.$$

Fixed-point integer coefficients define predictions or conditional distributions by context and region. The decoder derives tables and reconstructs every Q4 byte, including scales and minima. The best new probability tree saved a few hundred payload bytes but cost 93 bytes more than the control on validation and 89 more on holdout after parameters. Direct polynomial predictors also failed to reduce total size.

The next test grouped rows and columns by mean and spread relative to the most likely code, using four or 16 classes, combined features and linear or quadratic probabilities. It counted class maps and also tested stable row permutations with a full inverse map.

| Full matrix | Control, bytes | Grouped by spread, bytes | Additional savings |
|---|---:|---:|---:|
| blk.15.ffn_down.weight | 30 895 207 | 30 868 555 | 26,652 bytes |
| blk.0.ffn_gate.weight | 30 884 672 | 30 871 991 | 12,681 bytes |
| blk.31.ffn_gate.weight | 30 970 068 | 30 946 348 | 23,720 bytes |

The three matrices contain 176,160,768 weights. Size fell from 99,090,432 to 92,686,894 bytes. Savings rose from 6.398685% to 6.462317%, an extra 63,053 bytes or 0.063632 percentage points. Every fragment chose spread grouping when allowed multiple formulas. Extra selectors and parameters made the mixture larger.

Sorting down rows by spread saved 7,115 bytes after map cost. Sorting by mean with a polynomial expanded the stream. Fifteen more round trips tested boundaries, polynomials, maps, permutations and mixtures. A synthetic matrix with a real formula hidden by permuted rows shrank from 36,864 to 894 bytes (97.57%). The earlier 6.740172% full Q4 result used different tables, data, format and fragment lengths. Percentages cannot be added. Lossless savings fell short of 30%.

## Protect programming and arithmetic

The pilot allowed some factual recall loss. Eight experiments each requantized the Q4_K FFN tensors of four consecutive layers to Q3_K. Q6_K, attention, embeddings and all other tensors remained unchanged. The most promising region also ran at Q2_K. Both formats include quantization parameters. The starting point was already Q4_K_M. Increasing bit depth later cannot reconstruct discarded precision.

The 96 English questions split each domain into 16 calibration and 16 held-out examples. Scoring checked Python output, final numbers and normalized names or terms with limited synonyms. Changes in the distribution over four choices supplied a secondary sensitivity estimate. Forced single-letter answers performed poorly on calculations. Short free responses gave the baseline 16/32 in programming and 17/32 in arithmetic. The pilot did not assess Russian-language performance.

Positive changes below indicate a decline in accuracy, in percentage points (pp).

| Region | Format | Whole GGUF reduction | Code drop | Arithmetic drop | General knowledge drop |
|---|---|---:|---:|---:|---:|
| ffn_layers_0_3 | Q3_K | 1.268% | +6.25 pp | +12.50 pp | +6.25 pp |
| ffn_layers_4_7 | Q3_K | 1.743% | +0.00 pp | +0.00 pp | +0.00 pp |
| ffn_layers_8_11 | Q3_K | 1.743% | +0.00 pp | -6.25 pp | +0.00 pp |
| ffn_layers_12_15 | Q3_K | 1.743% | -12.50 pp | -6.25 pp | +0.00 pp |
| ffn_layers_16_19 | Q3_K | 1.585% | +0.00 pp | +0.00 pp | +0.00 pp |
| ffn_layers_20_23 | Q3_K | 1.743% | +0.00 pp | +6.25 pp | +6.25 pp |
| ffn_layers_24_27 | Q3_K | 1.585% | +0.00 pp | +0.00 pp | +6.25 pp |
| ffn_layers_28_31 | Q3_K | 1.268% | +0.00 pp | +0.00 pp | +0.00 pp |
| ffn_layers_28_31 | Q2_K | 2.237% | +0.00 pp | +0.00 pp | +0.00 pp |

## Combining regions

Calibration first favored regions that preserved protected accuracy, then smaller changes in choice distributions. The combined model required a fresh evaluation because effects interact. The selected `ffn_layers_28_31` and `ffn_layers_24_27` reduced the complete GGUF from 4,920,738,944 to 4,780,360,832 bytes (2.853%) without an additional lossless codec.

| Model | Held-out code | Held-out arithmetic | Held-out facts |
|---|---:|---:|---:|
| Original | 7/16 | 10/16 | 16/16 |
| Selected Q3_K profile | 8/16 | 11/16 | 15/16 |
| Same regions in Q2_K | 7/16 | 10/16 | 16/16 |
| Higher calibration sensitivity | 7/16 | 10/16 | 15/16 |

Q2_K on the same regions used 4,673,012,864 bytes (5.034% smaller). The Q3_K profile passed the original aggregate holdout limits. The more sensitive control also used two regions selected from calibration, but tensor counts and bytes could differ. Repeating the original model reproduced correctness on all 96 questions.

One answer changes a 16-item score by 6.25 percentage points. Broader checks need independent questions, executable code tests and mixed tasks. See the [later correction to prompt handling](group_mixed_quantization_report.md) before comparing scores across experiments.

## Regressions hidden by totals

Q2_K lost one previously correct programming answer and two arithmetic answers on holdout. Gains elsewhere masked the losses. The original Q3_K profile preserved those holdout answers but lost one correct calibration arithmetic answer.

A stricter selection chose `ffn_layers_24_27` and `ffn_layers_4_7`, each with zero calibration regressions in isolation. Together they saved 3.328% and scored 8/16 on programming, 8/16 on arithmetic and 15/16 on facts. One programming and two arithmetic answers regressed on holdout. The combined profile failed. This diagnostic reused the holdout during development.

The [quality check](../work/domain_quality_gate.py) counts lost and gained answers separately. With zero protected regressions allowed on both splits, [all three combinations failed](domain_quality_gate_results.json).

## Configuring the pilot

Run `python work/domain_sensitive_experiment.py --list-domains` to inspect the available tasks. The script accepts a JSON file through `--profile`. The [strict example](domain_quantization_profile_strict.json) defines `protected_domains`, `relaxed_domains`, `requested_quantization` (Q3_K or Q2_K), `maximum_calibration_accuracy_drop` by domain and `maximum_protected_regressions`.

Programming, arithmetic and general knowledge each have a small dataset. A new domain needs calibration examples and an independent test. The pilot assigns a single requested format to selected shared regions. Supporting multiple simultaneous precision preferences requires optimizing overlapping sensitivities and checking the resulting model as a whole.

## Files and scope

Use a separate copy for experiments. A full run writes results and replaces `work/domain_trial.gguf` with trial models, including a comparison model. The saved trial is a rejected experiment. The source GGUF stayed read-only. Native GGML requantization copied unselected tensors bit for bit and verified types and bytes. A stock CLI converter changed unselected tensors and was excluded.

Models ran individually on temporary CUDA llama.cpp servers at 127.0.0.1. The tests stopped their own servers and left Ollama settings and other processes alone. They did not compare generation speed or peak VRAM. The research archive includes configuration, questions, answers, sizes, sensitivities and aggregate codec models. Its `README.txt` lists requirements. Large weights, caches and Ollama binaries are separate.

An LLM could propose model-specific compression programs. Evaluate the combined size of the program, parameters, maps and exact prediction errors. For lossy variants, measure size subject to explicit quality limits. A parameter can have little impact on a task while its exact bits remain expensive to predict.

[AWQ](https://arxiv.org/html/2306.00978v5) uses activations to estimate channel importance. [MxMoE](https://proceedings.mlr.press/v267/duanmu25a.html) considers block sensitivity, expert activation and hardware costs in sparse models. [Toy Models of Superposition](https://transformer-circuits.pub/2022/toy_model/index.html) explores overlapping features in simplified models. None establishes a unique parameter region for a topic in this checkpoint.
