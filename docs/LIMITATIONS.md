# What the measurements cover

## Reading the direct comparison

- All measurements cover one local runtime and GPU. The public GGUF builds are independent conversions. The BF16 download predates the position factors in the local Q4. [Both BF16 controls](REPRODUCIBILITY.md#repeating-the-comparison) run with the same precomputed token IDs, Q8_0 cache and Flash Attention as the main weight comparisons.
- The 512 template questions were scored twice. The short format was added after inspecting the bias toward A. Failures include wrong content, formatting and unfinished output. Repeating each template with other numbers does not produce independent samples of broad ability.
- Comparing total scores can conceal regressions. APW GGUF got 187 short replies right against 196 for Q4, but only 150 were correct for both. Its retention on previously correct Q4 items is 150/196. A deployment decision needs a held-out test on the intended workload.

## Reading the v0.4 numbers

- The unmodified Q8_0 KV baseline uses the same FA-enabled build as the Q8_0 candidates. This experiment required a separate CUDA build. The historical F32 comparison at 8,192 tokens also changes input, microbatch and sampling method.
- v0.4 did not include native llama.cpp presets. The [follow-up](COMPARISON.md) uses the native quantizer API with an importance matrix. Starting from Q4_K_M adds a second quantization step. The presets have different measured peaks.
- The 48 greedy tasks are small, reused and sensitive to tiny logit differences. F16 to Q8_0 alone changed three graded outcomes. The last-number parser can reward incomplete math. [Paired counts](ITERATION_V04_IMATRIX_FA.md#paired-answers) expose regressions behind the totals.
- In v0.3, long math responses fell from 16/16 on Q4 and 15/16 on the unadapted packed base to 0/16 under the arithmetic profile with `expert_adapter_r8`. The profile also enables patches. Length over 40 characters is a weak proxy for written reasoning.
- Larger microbatches cut packed 1,024-token TTFT by factors of 2.34 and 3.07 in [v0.3](ITERATION_V03_CONTROLS.md). They also increased the peak. Long-context v0.4 timings are single observations. The original temporary candidates lack individual timing traces and logits. Fresh builds have separate records. The [new audit](ITERATION_V04_IMATRIX_FA.md#independent-check-with-the-same-input) repeats the available controls.

## Hardware and execution

The backend tests cover one Llama 3.1 8B Instruct Q4_K_M checkpoint on Windows with one RTX 4090 (sm_89) and CUDA 13.2. Linux, other GPUs and multi-GPU execution remain untested. The CLI verifies the checkpoint and sidecar hashes. A matching filename alone is insufficient.

Run one model and one request at a time. CUDA stores `active_profile` globally. Threads cannot safely select independent profiles. A switch clears the KV cache because the weights have changed. To continue a conversation after a switch, process the history again.

The CLI accepts more than 256 input tokens. The prompt and requested output must fit together. The longest tested input was 4,089 tokens with 8,192 tokens allocated.

## Accuracy in v0.2

`exact` matched an independent FP16 expansion of the same mixed weights on the tested backend. The original Q4 model and the unquantized FP16 or BF16 model are different references. The tests establish no cross-platform guarantee of bitwise equality.

`fast` quantizes activations to Q8_1. Even with stock prefill, that can change logits and greedy output tokens. `budget3` also requantizes Q6 weights and is available only as an experiment.

The synthetic Python and arithmetic questions cover a narrow range of skills. Higher totals can hide losses on individual questions. The tests say little about factual recall, general programming ability or mathematical reasoning.

## Memory and speed

DXGI samples include observed allocations for buffers and caches. Short peaks between samples may be higher. The allocator may retain physical memory after temporary arrays go out of scope. System-wide `nvidia-smi` readings cannot substitute for process-level measurements.

Earlier reports compare several quantities. Check whether the baseline is an FP16 expansion, the Q4 tensors alone, a complete GGUF or a compressed archive. Use full-model runs for inference speed and resident memory. A kernel microbenchmark only measures the work in that kernel.
