# APW v0.3 · Controls before Flash Attention

28 December 2026 · Llama 3.1 8B Instruct Q4_K_M · Windows · RTX 4090. [Aggregates](../outputs/apw_v03_controls_summary.json) · [Responses](../outputs/apw_v03_eval_records.json) · [Driver](../work/apw_v03_controls.py) · [Next iteration](ITERATION_V04_IMATRIX_FA.md)

## What changed the logits?

On the same mixed base, fast versus exact produced KL 0.000436, max absolute logit difference 0.2870 and 128/128 matching top choices. Only one step had completely identical logits. Against the original checkpoint, both modes had KL above 1.33. This points to the choice of weights as a much larger source of drift on this passage.

One technical passage, 256 input tokens including BOS, 128 forced targets, no adapters, FA off. Mean KL uses the original F32 KV distribution as reference. Mean negative log likelihood (NLL) and KL use natural logs. Top-1 compares argmax tokens. No raw logits remain for independent recomputation.

<!-- audit tf03 -->
| No adapter | Mean NLL | Mean KL | Max absolute logit error | Top-1 matches |
| --- | ---: | ---: | ---: | ---: |
| Q4_K_M · F32 KV | 4.3156 | 0 | 0 | 128/128 |
| `apw_exact_base` | 5.6185 | 1.3351 | 14.703 | 37/128 |
| `orig_f16kv` | 4.3145 | 0.0009 | 0.506 | 128/128 |
| `ffn80_q3_unweighted` | 4.4543 | 0.0879 | 4.687 | 103/128 |
| `ffn80_q3_imatrix` | 4.4235 | 0.0750 | 5.469 | 103/128 |
| `ffn80_q2_imatrix` | 4.6387 | 0.2721 | 6.871 | 83/128 |
| `apw_fast_base` | 5.6143 | 1.3337 | 14.716 | 37/128 |
| `apw_sel_fd_q3_base` | 6.4504 | 2.1447 | 18.977 | 27/128 |
| `apw_sel_fd_q3_out4_base` | 6.4707 | 2.1611 | 18.962 | 26/128 |
| `apw_q6_to_q4_base` | 5.9214 | 1.5826 | 17.642 | 33/128 |
| `apw_budget3_base` | 6.4066 | 2.0523 | 19.017 | 29/128 |
<!-- end audit -->

## File sizes

GGUF bytes and tensor savings relative to the 4,920,738,944-byte source. The selective recipes change Q6 tensors in the base file. When paired with APW, the separate FFN sidecar still occupies disk space. The v0.3 importance estimates use later excerpts of the same prose document. v0.4 uses separate calibration texts.

<!-- audit files03 -->
| GGUF recipe | Tensors changed | File bytes | Weight bytes saved |
| --- | ---: | ---: | ---: |
| `ffn80_q3_unweighted` | 80 | 4,296,836,224 | 623,902,720 |
| `ffn80_q2_unweighted` | 80 | 3,819,734,144 | 1,101,004,800 |
| `sel_q6_ffndown_q3` | 16 | 4,553,737,344 | 367,001,600 |
| `sel_q6_ffndown_q3_out_q4` | 17 | 4,418,299,008 | 502,439,936 |
| `q6_to_q4_all` | 33 | 4,525,778,048 | 394,960,896 |
| `ffn80_q3_imatrix` | 80 | 4,296,836,224 | 623,902,720 |
| `ffn80_q2_imatrix` | 80 | 3,819,734,144 | 1,101,004,800 |
<!-- end audit -->

## The 48 tasks

Greedy, 256 output tokens maximum, `ctx=512`. There are 16 Python functions, 16 math questions and 16 general prompts. Syntax counts Python failures reported as SyntaxError. Strict checks normalized math answers or the first line. Last is an auxiliary last-number rescore. >40 counts math responses longer than 40 characters. Total uses Python + **strict** math + general. Lost and gained show Python/math/general versus the F32 control. Eval GB is the peak during evaluation.

<!-- audit eval03 -->
| Variant | Py | Syntax | Strict | Last | >40 | Gen | Total | Lost | Gained | Eval GB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `orig_f32kv` | 8 | 4 | 0 | 9 | 16 | 11 | 19 | 0/0/0 | 0/0/0 | 5.608 |
| `orig_f16kv` | 7 | 4 | 0 | 9 | 16 | 10 | 17 | 1/0/1 | 0/0/0 | 5.543 |
| `ffn80_q3_unweighted` | 10 | 3 | 0 | 10 | 16 | 11 | 21 | 1/0/0 | 3/0/0 | 4.987 |
| `ffn80_q3_imatrix` | 10 | 3 | 0 | 11 | 16 | 13 | 23 | 1/0/0 | 3/0/2 | 4.987 |
| `ffn80_q2_imatrix` | 8 | 2 | 0 | 5 | 16 | 11 | 19 | 3/0/2 | 3/0/2 | 4.509 |
| `apw_base_no_lora` | 5 | 1 | 0 | 7 | 15 | 10 | 15 | 6/0/2 | 3/0/1 | 4.484 |
| `apw_fast_with_lora` | 4 | 1 | 4 | 5 | 0 | 10 | 18 | 6/0/2 | 2/4/1 | 4.536 |
| `apw_sel_fd_q3` | 4 | 1 | 5 | 6 | 0 | 7 | 16 | 6/0/5 | 2/5/1 | 4.169 |
| `apw_sel_fd_q3_out4` | 3 | 1 | 5 | 6 | 0 | 8 | 16 | 7/0/4 | 2/5/1 | 4.035 |
| `apw_q6_to_q4_all` | 4 | 1 | 4 | 4 | 0 | 10 | 18 | 6/0/3 | 2/4/2 | 4.140 |
| `apw_budget3` | 4 | 2 | 5 | 6 | 0 | 10 | 19 | 6/0/3 | 2/5/2 | 3.938 |
<!-- end audit -->

The original produced 16 long math responses, the packed base without adapters 15, and the profiled run with `expert_adapter_r8` zero. The profile switch also selects arithmetic patches. This measures response length and suggests a change of style. It cannot isolate the adapter or measure hidden reasoning. A longer token budget in v0.4 still left incomplete answers. Comparing totals across versions would also change the math grading rule.

## Short prompts

`ctx=512`, two prompts repeated three times, 128 output tokens. Median TTFT and decode rate with the observed range. Point samples and approximately 1 ms DXGI sampling agreed at the recorded peaks. GB and MB are decimal. No per-request timing trace remains. F32 is the default. The Q8_0 control used FA auto on an earlier build, so its timing cannot stand in for the FA-enabled v0.4 control. The APW base runs without LoRA. Other short APW runs load both adapters.

<!-- audit v03 -->
| Configuration | tok/s | Range | TTFT ms | Peak GB | Point GB | Gap B |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `orig_f32kv` | 134.39 | 132.23–134.84 | 22.0 | 5.536 | 5.536 | 0 |
| `orig_f16kv` | 134.44 | 133.75–134.73 | 22.6 | 5.471 | 5.471 | 0 |
| `orig_q8kv` | 50.75 | 49.76–52.43 | 36.1 | 5.417 | 5.417 | 0 |
| `ffn80_q3_imatrix` | 147.38 | 142.60–150.27 | 21.5 | 4.914 | 4.914 | 0 |
| `ffn80_q2_imatrix` | 160.61 | 159.21–162.30 | 21.0 | 4.435 | 4.435 | 0 |
| `apw_base_fast_f32kv` | 141.82 | 139.14–142.58 | 56.5 | 4.412 | 4.412 | 0 |
| `apw_fast_f32kv` | 126.68 | 118.96–129.84 | 74.4 | 4.465 | 4.465 | 0 |
| `apw_fast_f16kv` | 128.47 | 126.94–130.12 | 70.7 | 4.398 | 4.398 | 0 |
| `apw_exact_f32kv` | 66.92 | 42.59–99.84 | 86.0 | 4.465 | 4.465 | 0 |
| `apw_sel_fd_q3_f32kv` | 71.72 | 54.24–85.28 | 138.6 | 4.098 | 4.098 | 0 |
| `apw_sel_fd_q3_out4_f32kv` | 138.61 | 91.25–140.93 | 68.9 | 3.964 | 3.964 | 0 |
| `apw_q6_to_q4_f32kv` | 77.42 | 54.12–133.53 | 149.2 | 4.071 | 4.071 | 0 |
| `apw_budget3_f32kv` | 74.20 | 66.92–142.47 | 100.1 | 3.867 | 3.867 | 0 |
<!-- end audit -->

## Prefill and microbatch size

F16 KV, FA off, no LoRA, `ctx=1536`, `batch=1536`. Each TTFT is in ms for one request. The suffix indicates `ubatch`.

<!-- audit prefill -->
| F16 KV | Peak GB | 256 tokens | 512 tokens | 1,024 tokens |
| --- | ---: | ---: | ---: | ---: |
| `orig_f16kv_ub128` | 5.616 | 335.8 | 222.0 | 379.9 |
| `orig_f16kv_ub512` | 5.845 | 158.2 | 133.9 | 273.3 |
| `apw_fast_f16kv_ub128` | 4.488 | 460.8 | 586.3 | 1,077.1 |
| `apw_fast_f16kv_ub512` | 4.700 | 429.5 | 168.2 | 460.3 |
| `apw_fast_f16kv_ub1024` | 4.989 | 170.0 | 200.5 | 351.1 |
| `apw_exact_f16kv_ub512` | 4.700 | 249.5 | 206.4 | 455.6 |
<!-- end audit -->

For 1,024 input tokens, raising the packed fast microbatch from 128 to 512 or 1,024 divided TTFT by 2.34 or 3.07. The larger microbatch raised peak memory. Q4 also benefited. This is evidence that repeated expansion matters. It cannot identify the entire source of the earlier prefill gap.

The next test should hold calibration, Q6 conversion and cache settings fixed while varying the FFN formats. Include a Q4 plus adapter control. [Historical results](RESULTS.md) · [Reproduction](REPRODUCIBILITY.md)
