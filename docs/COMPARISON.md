# Llama 3.1 8B Instruct · Size, quality and speed

[Research film and transcript · 2:27](RESEARCH_UPDATE.md) · [Slides](../media/APW-comparison.pptx) · [PDF](../media/APW-comparison.pdf) · [Download the 16 results](../media/apw-comparison.csv)

**Which model should you try near 5 GB of VRAM?** Start with IQ3_M and test your workload. In a controlled conversion from Q4_K_M, it saved 115 MB of GPU memory and 117 MB on disk versus the APW single-file recipe. Its median was 161.1 vs 158.0 tok/s. Its predictions were closer to Q4 on four text windows. The five timing samples overlap at the edges. A small lead on one workstation needs confirmation.

First alpha by Volodymyr Moskvin, Conus Vision · [info@conus.vision](mailto:info@conus.vision). Experiments continue. Independent tests, negative results and collaboration are welcome.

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

**Which answers survived?** APW GGUF used 16.5% less VRAM than Q4 and decoded 18.9% faster. Both answered 150 questions correctly without options. APW lost 46 of Q4’s 196 correct replies and gained 37 elsewhere, so it retained **76.5%** of the answers that Q4 got right.

[Measurement samples](../outputs/apw_compare_market.json) · [Download revisions and hashes](REPRODUCIBILITY.md#repeating-the-comparison) · [Research slides](../media/APW-comparison.pptx)

### Same questions without answer choices

After observing a strong bias toward A, we ran the same questions without options. Each response had to match the key exactly after trimming whitespace, including an end token within a six-token budget. Unfinished responses count as failures. The domain columns show short answers out of 128. Changes are relative to unchanged Q4_K_M with Q8_0 KV. Choice is the earlier four-option total for context.

| Method | SQL | Python | Arithmetic | Ordering | Short / 512 | Lost | Gained | Unfinished | Choice / 512 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Public BF16 | 49 | 20 | 65 | 65 | 199 | 26 | 29 | 16 | 195 |
| BF16 + RoPE | 49 | 21 | 65 | 66 | 201 | 24 | 29 | 18 | 194 |
| Q4_K_M · F32 KV | 46 | 23 | 61 | 71 | 201 | 8 | 13 | 9 | 198 |
| Q4_K_M | 47 | 20 | 61 | 68 | 196 | 0 | 0 | 10 | 194 |
| Public Q3_K_M | 39 | 20 | 44 | 65 | 168 | 57 | 29 | 38 | 167 |
| Public IQ3_M | 44 | 18 | 60 | 58 | 180 | 46 | 30 | 7 | 212 |
| Q3_K_M | 40 | 21 | 44 | 67 | 172 | 43 | 19 | 15 | 179 |
| IQ3_M | 30 | 28 | 52 | 69 | 179 | 52 | 35 | 24 | 199 |
| Q3_K_S | 25 | 23 | 38 | 66 | 152 | 80 | 36 | 0 | 167 |
| IQ3_XXS | 28 | 22 | 44 | 67 | 161 | 67 | 32 | 25 | 187 |
| IQ2_M | 23 | 15 | 16 | 57 | 111 | 108 | 23 | 147 | 148 |
| FFN Q3im | 41 | 13 | 49 | 72 | 175 | 48 | 27 | 17 | 169 |
| APW GGUF | 39 | 21 | 54 | 73 | 187 | 46 | 37 | 20 | 203 |
| FFN Q2im | 17 | 22 | 32 | 80 | 151 | 85 | 40 | 2 | 178 |
| APW mix700 | 25 | 18 | 52 | 71 | 166 | 66 | 36 | 57 | 180 |
| APW mix850 | 20 | 23 | 48 | 61 | 152 | 79 | 35 | 40 | 189 |

[Paired outcomes by question](../outputs/apw_compare_answers.json) · [Questions and keys](../outputs/apw_compare_questions.json)

APW GGUF scored 39 on SQL versus 44 for public IQ3_M, but 73 on ordering versus 58. The total can hide a loss in the very domain you need. Neither build was specialized for these questions. The public Q3_K_M and IQ3_M files have different conversion histories from our requantizations. The BF16 control below lets us check for differences hidden by the Q4 reference.

### How close are the predictions to BF16?

We recomputed full-vocabulary probabilities from the [saved runs](../outputs/apw_compare_results.json). Each row covers the same four windows of 128 forced tokens. Each KL column uses the indicated reference distribution first. The final column counts positions at which the most likely token matched the aligned BF16 reference. The tests use one prose collection. A closer match on this text need not mean more correct answers on a task.

| Method | KL to public BF16 | KL to BF16 + RoPE | Mean NLL | Top token matches / 512 |
|---|---:|---:|---:|---:|
| Public BF16 | 0.0000 | 0.0025 | 3.7602 | 497 |
| BF16 + RoPE | 0.0025 | 0.0000 | 3.7587 | 512 |
| Q4_K_M · F32 KV | 0.0337 | 0.0321 | 3.8225 | 454 |
| Q4_K_M | 0.0339 | 0.0325 | 3.8244 | 452 |
| Public Q3_K_M | 0.0881 | 0.0856 | 3.8611 | 415 |
| Public IQ3_M | 0.1011 | 0.1002 | 3.8995 | 395 |
| Q3_K_M | 0.1383 | 0.1369 | 3.9369 | 397 |
| IQ3_M | 0.1213 | 0.1220 | 3.9153 | 398 |
| Q3_K_S | 0.3373 | 0.3366 | 4.1821 | 325 |
| IQ3_XXS | 0.2579 | 0.2571 | 4.0291 | 349 |
| IQ2_M | 0.3980 | 0.3978 | 4.1733 | 298 |
| FFN Q3im | 0.1179 | 0.1167 | 3.9324 | 403 |
| APW GGUF | 0.1666 | 0.1651 | 3.9939 | 386 |
| FFN Q2im | 0.3290 | 0.3266 | 4.1561 | 342 |
| APW mix700 | 0.1938 | 0.1929 | 4.0209 | 378 |
| APW mix850 | 0.2588 | 0.2576 | 4.0945 | 362 |

**Why the reference matters.** Local IQ3_M is closer to Q4 than public IQ3_M on this test (0.0884 vs 0.1127 KL). With BF16 + RoPE as the reference, public IQ3_M is closer (0.1002 vs 0.1220). Requantizing a file can preserve some of its original errors. Both IQ3_M versions stayed closer to BF16 than APW GGUF did.

The public BF16 model and the aligned copy agreed on the highest-probability token at 497 of 512 positions. Their short-answer totals were 199 and 201. Their measured peaks were identical and their speed ranges overlapped (50.1–50.7 and 50.4–50.9 tok/s). The copy adds 64 F32 frequencies and changes the tokenizer tag. Its original weight payload is unchanged. [How to reproduce the control](REPRODUCIBILITY.md#repeating-the-comparison)

Relative to the aligned BF16 control, APW GGUF used 70.3% less peak GPU memory and ran 3.12 times as fast. That comparison includes the initial reduction to Q4. Only the change from the unchanged Q4 row measures the incremental APW recipe. Of the 201 short answers BF16 got right, APW retained 139, lost 62 and gained 48 elsewhere. Public IQ3_M retained 148 of those 201.

### Which comparison matters for deployment?

Between APW GGUF and public IQ3_M, 139 short replies were correct for both, 48 only for APW and 41 only for IQ3_M. APW led by 15 on ordering. Across the other three domains, APW scored 114 against 122. For a SQL workload, check execution results on your schemas before accepting the smaller model. For this workload the public IQ3_M is a sensible first choice if memory is tight. Test the APW recipe alongside it if specific failures matter more than a small difference in speed.

## One local Q4 as the source

| Method | Disk GB | Peak GB | tok/s | Min to max | TTFT ms | KL to Q4 | Same top token / 512 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Q4_K_M · F32 KV | 4.921 | 8.082 | 123.6 | 117.8–123.9 | 116.9 | 0.0000 | 512 |
| Q4_K_M | 4.921 | 6.178 | 132.9 | 130.6–133.4 | 103.8 | 0.0009 | 505 |
| Q3_K_M | 4.019 | 5.276 | 151.3 | 149.5–153.4 | 109.9 | 0.0945 | 419 |
| IQ3_M | 3.785 | 5.044 | 161.1 | 160.0–163.5 | 102.5 | 0.0884 | 422 |
| Q3_K_S | 3.665 | 4.922 | 161.5 | 159.3–162.1 | 110.9 | 0.2786 | 332 |
| IQ3_XXS | 3.275 | 4.532 | 178.1 | 177.0–180.3 | 100.8 | 0.2197 | 362 |
| IQ2_M | 2.948 | 4.207 | 194.9 | 194.1–196.6 | 111.3 | 0.3577 | 315 |
| FFN Q3im | 4.297 | 5.555 | 144.8 | 142.5–146.3 | 110.2 | 0.0776 | 418 |
| APW GGUF | 3.902 | 5.159 | 158.0 | 157.4–160.1 | 108.3 | 0.1245 | 395 |
| FFN Q2im | 3.820 | 5.077 | 159.8 | 158.7–160.8 | 124.7 | 0.2836 | 351 |
| APW mix700 | 6.468 | 5.224 | 145.7 | 144.2–145.8 | 158.9 | 0.1567 | 392 |
| APW mix850 | 6.318 | 5.073 | 148.0 | 147.0–149.3 | 158.8 | 0.2175 | 377 |

[Five timings and four KL measurements per row](../outputs/apw_compare_matched.json) · [Reproduction steps](REPRODUCIBILITY.md#repeating-the-comparison) · [Specialization and dynamic precision](ROADMAP.md)

- **Controls.** The first two rows load the same unchanged Q4_K_M weights. The first uses an F32 key/value cache with Flash Attention off. Every other row uses Q8_0 KV with Flash Attention on. This setting change accounts for 1.904 GB. The single-file APW recipe saves another 1.019 GB. Q4 is already quantized.
- **Standard formats.** Q3_K_M through IQ2_M use the native llama.cpp `llama_model_quantize` API with an importance matrix and requantization enabled. We used five calibration texts and collected activations across 224 matrices. These locally built files differ from public downloads. The methods share calibration inputs but select and weight tensors differently.
- **APW recipes.** FFN Q3im and Q2im change 80 feed-forward matrices. APW GGUF adds 33 Q6_K → Q4_K conversions to FFN Q3im. Mix700 and mix850 apply that Q6 change and substitute mixed Q2/Q3/Q4 groups for the 80 matrices at runtime. Disk counts the GGUF and weight packets in decimal GB, excluding logs and the manifest. No LoRA or task-specific corrections ran.
- **Timing.** One RTX 4090, Windows, the same pinned FA-capable build, all layers on GPU. One 4-token warmup with eight decode steps, then five requests with identical 1,024-token input, capacity 8,192, batch 1,536, microbatch 512 and 128 greedy tokens with early stop disabled. Decode measures 127 timed steps. TTFT is median time to the first token after loading. Peak is sampled process-local DXGI usage. Trials ran sequentially by model on a shared desktop. The table uses the full sweep after local builds finished. The preliminary timing pass overlapped model builds and is excluded.
- **Prediction quality.** At capacity 512, each of four non-overlapping windows starts with 256 tokens including BOS, then forces the next 128. KL is the mean divergence in nats from Q4 with F32 KV to the candidate. Lower means closer distributions. Top-token agreement counts matching first choices. Neither metric scores factual accuracy. Four excerpts from [one prose collection](../outputs/apw_v03_eval_dataset.json) cannot establish broad quality.

### What did the custom format buy?

At almost identical peaks, mix850 reduced KL from 0.2836 for uniform FFN Q2im to 0.2175. It also raised median TTFT from 124.7 to 158.8 ms, cut decode from 159.8 to 148.0 tok/s and required 6.318 GB on disk. IQ3_M used slightly less VRAM than either and reached 0.0884 KL. The larger FFN Q3im recipe preserved the closest predictions among the compressed variants at 0.0776 KL, with a 5.555 GB peak.

Mix850 stores 2,642,411,520 bytes of redundant feed-forward weights in its base. Removing them would leave **3,675,590,784 bytes before any new metadata**. That is a design estimate. There is no runnable file of that size yet. The practical case for APW depends on protecting specific tasks or loading corrections within a measured time budget.

### Which answers changed?

The [512 new questions](../outputs/apw_compare_questions.json) cover SQL, Python expressions, arithmetic and ordering, with 128 items each. Each letter is correct 32 times per domain. We compared the first logits of A, B, C and D and used the highest. We never executed generated code. Lost and gained count changes against the same Q4 with Q8_0 KV. Each domain column shows correct answers out of 128.

| Method | SQL | Python | Arithmetic | Ordering | Correct / 512 | Lost | Gained | Chose A |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Q4_K_M · F32 KV | 45 | 42 | 42 | 69 | 198 | 9 | 13 | 329 |
| Q4_K_M | 43 | 40 | 43 | 68 | 194 | 0 | 0 | 330 |
| Q3_K_M | 43 | 44 | 38 | 54 | 179 | 64 | 49 | 263 |
| IQ3_M | 53 | 44 | 38 | 64 | 199 | 49 | 54 | 301 |
| Q3_K_S | 33 | 46 | 34 | 54 | 167 | 80 | 53 | 306 |
| IQ3_XXS | 49 | 47 | 39 | 52 | 187 | 120 | 113 | 74 |
| IQ2_M | 44 | 35 | 36 | 33 | 148 | 122 | 76 | 254 |
| FFN Q3im | 36 | 37 | 35 | 61 | 169 | 73 | 48 | 265 |
| APW GGUF | 60 | 47 | 39 | 57 | 203 | 83 | 92 | 151 |
| FFN Q2im | 45 | 41 | 36 | 56 | 178 | 71 | 55 | 260 |
| APW mix700 | 46 | 42 | 34 | 58 | 180 | 93 | 79 | 170 |
| APW mix850 | 49 | 46 | 34 | 60 | 189 | 76 | 71 | 263 |

**APW GGUF gained nine answers overall and lost 83 that Q4 got right.** IQ3_M got four fewer correct than APW GGUF but lost only 49 relative to Q4. Q4 selected A 330 times against 128 correct A labels. Templates share structure and changing precision can change option bias. This diagnostic cannot settle the quality ranking. A deployment test should check generated outputs, then run real queries or isolated functions.

[Download the six-slide research update](../media/APW-comparison.pptx) · [Read the development plan](ROADMAP.md)

## Archive · original v0.4 measurements

The local [v0.4 records](../outputs/apw_v04_fa_summary.json) use Windows, one RTX 4090, Q8_0 KV and Flash Attention. Speed is single-request decode after a 1,024-token prompt with 8,192 tokens allocated. Memory is sampled peak local usage. The last two columns come from separate [quality tests](ITERATION_V04_IMATRIX_FA.md#paired-answers). Smaller KL means closer predictions to the original F32 KV reference on the forced passage.

| Tested recipe | Disk GB | Peak GB | tok/s | Mean KL | Checks |
|---|---:|---:|---:|---:|---:|
| Original Q4_K_M GGUF | 4.921 | 6.178 | 128.4 | 0.0009 | 35/48 |
| Uniform FFN Q2_K imatrix GGUF | 3.820 | 5.077 | 157.7 | 0.2753 | 31/48 |
| Q3im + Q6→Q4 GGUF | 3.902 | 5.159 | 153.8 | 0.1193 | 39/48 |
| APW mix850 + Q6→Q4 | 6.318 | 5.073 | 144.9 | 0.2146 | 36/48* |

Disk GB counts the data files the runner needs. For mix850, 4,525,778,048 bytes of base GGUF plus 1,792,224,256 packet bytes include redundant FFN storage on disk. The runtime substitutes the packets in GPU memory. The GGUF controls use the APW experiment's tensor choices. They are distinct from whole-model off-the-shelf quantizations.

*One incomplete math response counted as correct. A completed-number screen gives 35/48. No statistical ranking follows from these 48 prompts or a single timing request.*

## What can you download instead?

For this model family, [Bartowski's GGUF catalog](https://huggingface.co/bartowski/Meta-Llama-3.1-8B-Instruct-GGUF) lists Q4_K_M at 4.92 GB, Q3_K_M at 4.02 GB, IQ3_M at 3.78 GB, Q3_K_S at 3.66 GB and IQ2_M at 2.95 GB. **Q3_K_M and IQ3_M bracket the single-file APW candidate.** These are rounded download sizes. The catalog does not supply scores on the APW prompts or matching throughput measurements.

| Published implementation | Size | Published quality | Published speed | How to read it |
|---|---|---|---|---|
| [Red Hat AI W4A16 · AutoGPTQ](https://huggingface.co/RedHatAI/Meta-Llama-3.1-8B-Instruct-quantized.w4a16) | [5.74 GB weights](https://huggingface.co/RedHatAI/Meta-Llama-3.1-8B-Instruct-quantized.w4a16/tree/main) | Five-shot MMLU 68.3 → 66.9, HumanEval pass@1 67.3 → 67.1 | No matching result in the cited evaluation | Compare original and quantized scores within this model card. |
| [NVIDIA FP8 · TensorRT-LLM](https://huggingface.co/nvidia/Llama-3.1-8B-Instruct-FP8) | [9.09 GB repository](https://huggingface.co/nvidia/Llama-3.1-8B-Instruct-FP8/tree/main) | MMLU 69.4 → 68.7 | BF16 to FP8 throughput rose about 1.3× | Eight H100 GPUs with in-flight batching and batch size 1,024. This measures server capacity. |
| [TurboQuant KV · community test](https://tokatlas.github.io/notes/build-ab.html) | Weight format stays Q4_K_M | No paired APW score | F16 KV 150.59 → Q8_0 keys and Turbo4 values 136.37 tok/s | RTX 4090, v2 build, tg128. A change to cache precision on another build and workload. |

The published figures answer different questions. MMLU and HumanEval scores cannot be converted into teacher-forced KL or the APW check count. GPU count, batching, context occupancy, quantization source and runtime all affect speed. No external row establishes an APW speed or quality advantage.
