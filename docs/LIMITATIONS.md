# What the measurements cover

## Hardware and execution

The tests cover one Llama 3.1 8B Instruct Q4_K_M checkpoint on Windows with one RTX 4090 (sm_89) and CUDA 13.2. Linux, other GPUs and multi-GPU execution remain untested. The CLI verifies the checkpoint and sidecar hashes. A matching filename alone is insufficient.

Run one model and one request at a time. CUDA stores `active_profile` globally. Threads cannot safely select independent profiles. A switch clears the KV cache because the weights have changed. To continue a conversation after a switch, process the history again.

The CLI accepts more than 256 input tokens. The prompt and requested output must fit together. The longest tested input was 4,089 tokens with 8,192 tokens allocated.

## Accuracy

`exact` matched an independent FP16 expansion of the same mixed weights on the tested backend. The original Q4 model and the unquantized FP16 or BF16 model are different references. The tests establish no cross-platform guarantee of bitwise equality.

`fast` quantizes activations to Q8_1. Even with stock prefill, that can change logits and greedy output tokens. `budget3` also requantizes Q6 weights and is available only as an experiment.

The synthetic Python and arithmetic questions cover a narrow range of skills. Higher totals can hide losses on individual questions. The tests say little about factual recall, general programming ability or mathematical reasoning.

## Memory and speed

DXGI samples include observed allocations for buffers and caches. Short peaks between samples may be higher. The allocator may retain physical memory after temporary arrays go out of scope. System-wide `nvidia-smi` readings cannot substitute for process-level measurements.

Earlier reports compare several quantities. Check whether the baseline is an FP16 expansion, the Q4 tensors alone, a complete GGUF or a compressed archive. Use full-model runs for inference speed and resident memory. A kernel microbenchmark only measures the work in that kernel.
