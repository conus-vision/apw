# APW v0.4 · What changed at the same memory budget?

**The strongest standalone GGUF tested near 5.1 GB was `ffn80_q3im_q6q4`.** It uses standard Q3_K and Q4_K blocks and needs no APW kernel or adapter. At the same KV setting, mix850 used 86 MB less GPU memory and showed more logit drift. Both are experimental rebuild recipes. The original temporary files were removed. [A separate comparison](COMPARISON.md) rebuilds the recipes in isolation.

<!-- audit headline -->
| Q8_0 KV · FA on | GB | Saved vs F32 | Saved vs Q8_0 | tok/s | KL | Tasks | Lost/gained vs F16 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Q4_K_M | 6.178 | 19.1% | 0.0% | 128.4 | 0.0009 | 35/48 | 3/0 |
| GGUF · Q3im + Q6→Q4 | 5.159 | 32.5% | 16.5% | 153.8 | 0.1193 | 39/48 | 2/3 |
| APW · mix850 + Q6→Q4 | 5.073 | 33.6% | 17.9% | 144.9 | 0.2146 | 36/48 | 4/2 |
<!-- end audit -->

Llama 3.1 8B Instruct Q4_K_M on one RTX 4090, Windows, 28 December 2026. The columns combine three different tests. Throughput and memory use `ctx=8192`, logit drift uses `ctx=512` and task scores use `ctx=1024`. [Recorded aggregates](../outputs/apw_v04_fa_summary.json) · [Responses](../outputs/apw_v04_eval_records.json) · [Test set](../outputs/apw_v03_eval_dataset.json) · [Driver](../work/apw_v04_experiment.py)

## Where the memory went

![Measured VRAM and logit drift across configurations](../media/v04-tradeoffs.svg)

The [historical Q4 run](../outputs/llama_vram_run_v2_long_original.json) peaked at 7,639,924,736 bytes with F32 KV and Flash Attention off. The unchanged checkpoint used 6,178,209,792 bytes with Q8_0 KV and Flash Attention on. This **1.462 GB** difference includes a different build, prompt, microbatch and sampling protocol. It estimates the change in setup. The [new control below](#independent-check-with-the-same-input) measures the setup change with identical inputs.

With Q8_0 KV fixed, the GGUF saved a further **1.019 GB** and mix850 **1.105 GB**. These are process-level differences, including runtime buffers. The two percentages in each row use different denominators. Adding the percentages would double-count part of the saving.

## Independent check with the same input

The [audit rerun](../outputs/apw_audit_controls.json) held the 1,024-token input, `ctx=8192`, `ubatch=512`, no adapters and the FA-capable binary fixed. Each row is one sequential request with the original weights. Other GPU work was present. Use the speed column as a repeatability check.

| KV format | FA | KV buffer MiB | Compute buffer MiB | Peak GB | TTFT ms | tok/s |
|---|---|---:|---:|---:|---:|---:|
| F32 | off | 2,048 | 564.01 | 8.082 | 209.6 | 108.1 |
| F16 | off | 1,024 | 564.01 | 7.038 | 247.2 | 114.5 |
| F16 | on | 1,024 | 258.50 | 6.673 | 117.2 | 121.3 |
| Q8_0 | on | 544 | 266.50 | 6.178 | 120.6 | 119.3 |

The matched peak difference was **1.904 GB (23.6%)**. The KV buffer itself shrank by **1,504 MiB**. At fixed F16 KV, enabling FA changed the peak by 0.365 GB. This illustrates why subtracting two process peaks cannot isolate KV bytes. The historical percentages above retain the earlier F32 reference. The Q8_0 peak repeated exactly, while its speed varied from 128.4 to 119.3 tok/s.

In a separate forced run, rescoring the saved logits in float64 reproduced the original NLL and the reported F16, Q8_0 and v0.2 packet KL, maximum error and top-1 counts. For the deleted v0.4 candidates, only the stored aggregate logit metrics remain.

## Memory and latency

Decimal GB and MB use 10⁹ and 10⁶ bytes. A GiB and MiB use 2³⁰ and 2²⁰ bytes. Savings equal `100 × (baseline bytes − measured bytes) / baseline bytes`. Negative savings mean extra memory. F16 rows show the total change in configuration against each baseline. Only Q8_0 rows hold the KV format fixed against Q8_0.

### Context capacity of 8,192 tokens

One 1,024-token input per configuration, `batch=1536`, `ubatch=512`, 128 tokens generated, Flash Attention on. Peak DXGI local usage sampled at roughly 1 ms intervals. Time to first token (TTFT) excludes loading and profile selection. Decode speed covers the subsequent 127 steps. The v0.2 F32 run used up to 4,089 input tokens, `ubatch=128` and point samples. Its timing belongs in the [historical table](RESULTS.md#long-prompts).

<!-- audit 8192 -->
| Configuration | tok/s | TTFT ms | Peak GB | Saved vs F32 | Saved vs Q8_0 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `orig_f16kv_faon` | 134.35 | 168.0 | 6.673 | 12.65% | −8.01% |
| `orig_q8kv_faon` | 128.44 | 115.2 | 6.178 | 19.13% | 0.00% |
| `ffn80_q3im_q6q4_f16kv` | 160.56 | 273.6 | 5.654 | 26.00% | 8.49% |
| `ffn80_q3im_q6q4_q8kv` | 153.77 | 121.7 | 5.159 | 32.47% | 16.50% |
| `ffn80_q2im_q8kv` | 157.69 | 407.9 | 5.077 | 33.54% | 17.82% |
| `apw_v02_base_q8kv` | 135.31 | 214.7 | 5.077 | 33.54% | 17.82% |
| `apw_v04_mix700_q6q4_f16kv` | 144.27 | 205.9 | 5.719 | 25.14% | 7.43% |
| `apw_v04_mix700_q6q4_q8kv` | 137.25 | 278.2 | 5.224 | 31.62% | 15.44% |
| `apw_v04_mix850_q6q4_q8kv` | 144.92 | 199.9 | 5.073 | 33.60% | 17.89% |
<!-- end audit -->

The stored percentage field uses a rounded 7,640,000,000-byte denominator. Using the exact peak changes the F16 saving from 12.66% to 12.65%. The Q2im TTFT of 407.9 ms is a single observation. Background contention is plausible but no synchronized GPU trace survives.

### Context capacity of 512 tokens

Two short prompts repeated three times, `batch=256`, `ubatch=128`. Median speed and TTFT with observed speed ranges. Both unmodified baselines are from this run. F32 used FA off. The other rows used FA on.

<!-- audit 512 -->
| Configuration | tok/s | Range | TTFT ms | Peak GB | Saved vs F32 | Saved vs Q8_0 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `orig_f32kv_faoff` | 127.37 | 125.79–129.32 | 22.2 | 5.536 | 0.00% | −2.09% |
| `orig_f16kv_faon` | 133.28 | 132.71–134.67 | 19.3 | 5.455 | 1.48% | −0.58% |
| `orig_q8kv_faon` | 128.61 | 127.73–129.37 | 23.9 | 5.423 | 2.05% | 0.00% |
| `ffn80_q3im_f16kv` | 149.01 | 143.49–156.04 | 20.6 | 4.832 | 12.73% | 10.90% |
| `ffn80_q3im_q8kv` | 147.09 | 144.70–149.46 | 23.0 | 4.800 | 13.30% | 11.48% |
| `ffn80_q3im_q6q4_f16kv` | 166.06 | 161.94–168.04 | 19.1 | 4.435 | 19.89% | 18.21% |
| `ffn80_q3im_q6q4_q8kv` | 159.55 | 158.13–161.73 | 22.8 | 4.404 | 20.45% | 18.79% |
| `ffn80_q2im_f16kv` | 171.82 | 171.27–173.84 | 18.2 | 4.354 | 21.36% | 19.72% |
| `ffn80_q2im_q8kv` | 164.09 | 158.31–164.86 | 21.6 | 4.322 | 21.93% | 20.30% |
| `apw_v02_base_f16kv` | 144.57 | 142.42–145.77 | 55.1 | 4.345 | 21.52% | 19.88% |
| `apw_v02_base_q8kv` | 139.21 | 138.67–140.67 | 57.3 | 4.314 | 22.08% | 20.46% |
| `apw_v04_mix700_q6q4_f16kv` | 150.10 | 147.46–152.47 | 54.4 | 4.492 | 18.86% | 17.17% |
| `apw_v04_mix700_q6q4_q8kv` | 143.93 | 137.60–145.71 | 57.5 | 4.461 | 19.43% | 17.75% |
| `apw_v04_mix850_q6q4_f16kv` | 113.50 | 74.59–146.78 | 75.3 | 4.341 | 21.59% | 19.95% |
| `apw_v04_mix850_q6q4_q8kv` | 137.62 | 131.12–139.68 | 60.9 | 4.310 | 22.16% | 20.53% |
<!-- end audit -->

The mix850 F16 range spans 74.59–146.78 tok/s. Its median below Q8_0 does not establish a KV speed advantage. Repeat on an idle GPU with randomized order, warmups and individual traces.

## Teacher-forced comparison

One technical passage, BOS plus 255 prose tokens followed by 128 fixed targets. All variants receive the same preceding tokens. The runner computes mean KL(reference ‖ candidate) and mean negative log likelihood in natural log units. Top-1 counts matching argmax tokens. Max error is the largest absolute raw logit difference across vocabulary and steps. The reference uses Q4_K_M, F32 KV, FA off. Both mixed `fast` rows use Q8_0 KV. The suffix describes the decode kernel.

<!-- audit tf04 -->
| No adapter | Mean NLL | Mean KL | Max absolute logit error | Top-1 matches |
| --- | ---: | ---: | ---: | ---: |
| Q4_K_M · F32 KV | 4.3156 | 0 | 0 | 128/128 |
| `orig_f16kv_faon` | 4.3166 | 0.0009 | 0.596 | 127/128 |
| `orig_q8kv_faon` | 4.3165 | 0.0009 | 0.637 | 128/128 |
| `ffn80_q3im_q8kv` | 4.4116 | 0.0769 | 5.043 | 103/128 |
| `ffn80_q3im_q6q4_q8kv` | 4.4873 | 0.1193 | 5.356 | 96/128 |
| `ffn80_q2im_q8kv` | 4.6182 | 0.2753 | 8.583 | 84/128 |
| `apw_v02_base_q8kv` | 5.6143 | 1.3315 | 14.893 | 37/128 |
| `apw_v04_mix700_q6q4_exact` | 4.5042 | 0.1515 | 5.305 | 96/128 |
| `apw_v04_mix700_q6q4_fast` | 4.5008 | 0.1501 | 5.358 | 96/128 |
| `apw_v04_mix850_q6q4_fast` | 4.5655 | 0.2146 | 7.249 | 94/128 |
<!-- end audit -->

Within mix700, fast versus its own exact decode gave KL 0.000787, max error 0.4087 and 123/128 matching top choices. Only one step matched every logit. The saved summaries support these quotations. Recomputing KL, NLL or top-1 requires new logits.

## Paired answers

The same 48 prompts as [v0.3](ITERATION_V03_CONTROLS.md), 16 per domain, greedy decode, up to 512 output tokens with EOS stopping, FA on, no adapters. Python uses executable tests. Syntax counts failures labeled SyntaxError. Strict uses the normalized response or first line. Last checks the final number anywhere in the math text. The >40 column counts math responses longer than 40 characters. Gen uses short answers and one JSON check. Total uses Py + Last + Gen. Eval GB belongs to this task run.

Lost and gained are **Python/math/general** relative to `orig_f16kv_faon`. Q8 L/G uses total losses and gains relative to `orig_q8kv_faon`.

<!-- audit eval04 -->
| Variant | Py | Syntax | Strict | Last | >40 | Gen | Total | Lost | Gained | Q8 L/G | Eval GB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `orig_f16kv_faon` | 12 | 0 | 0 | 15 | 16 | 11 | 38 | 0/0/0 | 0/0/0 | 0/3 | 5.732 |
| `orig_q8kv_faon` | 10 | 0 | 0 | 15 | 16 | 10 | 35 | 2/0/1 | 0/0/0 | 0/0 | 5.669 |
| `ffn80_q3im_q6q4_q8kv` | 14 | 0 | 0 | 13 | 16 | 12 | 39 | 0/2/0 | 2/0/1 | 2/6 | 4.649 |
| `ffn80_q2im_q8kv` | 10 | 1 | 0 | 11 | 16 | 10 | 31 | 3/4/2 | 1/0/1 | 8/4 | 4.568 |
| `apw_v02_base_q8kv` | 5 | 1 | 0 | 9 | 15 | 10 | 24 | 7/6/2 | 0/0/1 | 12/1 | 4.557 |
| `apw_v04_mix700_q6q4_q8kv` | 10 | 0 | 0 | 13 | 16 | 12 | 35 | 3/2/0 | 1/0/1 | 4/4 | 4.702 |
| `apw_v04_mix850_q6q4_q8kv` | 11 | 0 | 0 | 13 | 16 | 12 | 36 | 2/2/0 | 1/0/1 | 4/5 | 4.551 |
<!-- end audit -->

- **39/48 versus 38/48 is inconclusive.** The GGUF lost dice counting and binary conversion, gained deduplication, reverse Polish notation and SQL clause order. Even changing just F16 to Q8_0 with unchanged weights lost three checks. The tiny KL for Q8_0 is against F32 on a separate passage.
- **mix850 scored 36/48 under the recorded rule.** On `math_08_pythag`, the response ends with an empty final-answer label. The parser credited 41 from an intermediate expression. Requiring a completed numerical ending gives **35/48**. No other credited math answer fails this screen. All v0.4 variants scored zero on strict math.
- The v0.2 base here is a **new control** with Q8_0 KV, FA on and no adapters. The lecture used F32 KV, task profiles and different questions. Keep those results separate.

## Weight accounting

The starting file has 4,920,738,944 bytes. Both FFN conversions apply to 80 Q4_K matrices. Q6→Q4 covers all 33 Q6_K tensors, including the output. `im` denotes activation-weighted FFN requantization from an already quantized source.

<!-- audit files04 -->
| GGUF recipe | Tensors changed | File bytes | Weight bytes saved |
| --- | ---: | ---: | ---: |
| `q6_to_q4_only` | 33 | 4,525,778,048 | 394,960,896 |
| `ffn80_q3im` | 80 | 4,296,836,224 | 623,902,720 |
| `ffn80_q3im_q6q4` | 113 | 3,901,875,328 | 1,018,863,616 |
| `ffn80_q2im` | 80 | 3,819,734,144 | 1,101,004,800 |
<!-- end audit -->

The v0.4 planner compares Q3_K and Q2_K error against the original Q4_K group, scales it using matrix-level probe costs and prices the next reduction per byte. An unchanged group stays Q4_K. The two mixed budgets exclude T128. Each packet total includes selectors, ranks and alignment. Net saving uses 2,642,411,520 original FFN bytes. A mixed run also uses the Q6→Q4 base. A sidecar on disk adds to that base file.

<!-- audit packets -->
| Packets | T128 | Q2_K | Q3_K | Q4_K | Packet bytes | Net FFN bytes saved |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| v02 | 9,198,517 (50.13%) | 6,065,173 (33.05%) | 2,945,053 (16.05%) | 141,337 (0.77%) | 1,401,587,712 | 1,240,823,808 |
| mix700 | 0 (0.00%) | 4,108,252 (22.39%) | 13,750,144 (74.93%) | 491,684 (2.68%) | 1,942,225,664 | 700,185,856 |
| mix850 | 0 (0.00%) | 9,258,495 (50.45%) | 9,073,246 (49.45%) | 18,339 (0.10%) | 1,792,224,256 | 850,187,264 |
<!-- end audit -->

The five calibration texts contain 428 tokenizer tokens before special tokens. A case-insensitive word comparison found no complete prompt or calibration example in common. The longest contiguous match was three words against tasks and one word against the first 384 prose tokens. This check cannot exclude shared concepts or tuning on the reused task set.

At 5.073–5.077 GB, KL fell from 1.3315 for the old T128 recipe to 0.2753 for uniform FFN Q2im and 0.2146 for mix850. The old-to-mixed ratio is 6.2. Precision allocation, calibration, Q6 conversion and packet contents changed together. T128 alone has no measured effect size here.

**Follow-up.** The [matched comparison](COMPARISON.md) adds native llama.cpp importance-matrix presets and repeats the APW recipes. The historical rows above remain unchanged. [Reproduction limits](REPRODUCIBILITY.md) · [Next tests](ROADMAP.md)
