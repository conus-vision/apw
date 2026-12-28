# How APW packs and runs a dense model

APW makes a lossy choice once, when it assigns precision to groups of weights. The packer then stores the selected representation reversibly. Decoding restores that representation. Recovering higher precision would require extra information, such as stored corrections. A LoRA adapter can improve answers without reconstructing the original weights.

## How v0.4 changed the recipe

The [v0.4 experiment](ITERATION_V04_IMATRIX_FA.md) estimated activation importance on separate text. It priced the error per byte saved for Q4_K → Q3_K → Q2_K, skipping Q3_K when a direct move to Q2_K was cheaper per unit of error. The mixed packets contain **no T128**. The alternative standalone GGUF uses Q3_K across the 80 eligible FFN matrices. Both leading candidates also converted all 33 Q6_K matrices to Q4_K without importance weights. Neither used an adapter.

KV precision is a separate runtime setting. The FA build supports Q8_0 keys and values. [Microbatch tests](ITERATION_V03_CONTROLS.md#prefill-and-microbatch-size) raised `ubatch` from 128 to 512–1,024 to reduce repeated expansion during prefill. v0.4 used 512 for its long-context benchmark and 128 for its short one. This is an experiment-specific choice.

## Historical design · v0.2

The diagrams, format counts and profile paths below describe the original T128 implementation used in the lecture.

## Assign precision and pack the weights

```mermaid
flowchart TD
  A["Source Q4_K_M model"] --> B["Estimate sensitivity by group"]
  B --> C["Choose T128, Q2_K, Q3_K or Q4_K"]
  C --> D["Pack format streams and build the index"]
  B --> E["Prepare profile adapters and Q4 patches"]
  D --> F["Keep the working set in VRAM"]
  E --> F
```

The packer groups 4,697,620,480 weights across 80 feed-forward matrices into 18,350,080 groups. Each group contains 256 weights.

| Format | Bytes per group | Groups in the shared base |
|---|---:|---:|
| T128 | 56 | 9,198,517 |
| Q2_K | 84 | 6,065,173 |
| Q3_K | 110 | 2,945,053 |
| Q4_K | 144 | 141,337 |

T128 stores 52 bytes of base-3 digits and two FP16 scales, one per 128 weights. The other formats include their native quantization parameters. A two-bit selector identifies each group's format. Rank indexes locate it within that format's stream. The native packets occupy 1,401,587,712 bytes including maps, alignment and recovery patches. The stock backend handles the remaining Q4, Q6 and F32 tensors.

## Process a prompt and generate tokens

```mermaid
flowchart TD
  A["Request and profile"] --> B["Clear KV cache and select adapter and patches"]
  B --> C{"Stage"}
  C -->|"Prefill"| D["Expand one matrix to FP16 and use stock GEMM"]
  C -->|"Decode"| E{"Compute mode"}
  E -->|"Fast"| F["Q8_1 activations and fused MMVQ"]
  E -->|"Exact"| G["Unpack pairs in registers and follow MMVF order"]
  D --> H["Attention, KV cache and logits"]
  F --> H
  G --> H
```

During prefill, the runner temporarily expands one full matrix so llama.cpp can select its usual matrix multiplication kernel. Memory measurements include that workspace. During generation, both modes read packed weights directly.

`fast` uses DP4A and native Q2/Q3/Q4 dot products with Q8_1 activations. `exact` reconstructs `half2` pairs in registers and follows the FP16 reference's accumulation and reduction order. [The long-prompt tests](RESULTS.md#long-prompts) show where the difference matters.

## Switch task profiles

```mermaid
flowchart TD
  A["Shared mixed-precision base"] --> B["Programming: recovery LoRA"]
  A --> C["Arithmetic: Q4 patches and expert LoRA"]
  A --> D["Base: no adapter or patches"]
  B --> E["Same dense model graph"]
  C --> E
  D --> E
```

Both adapters (about 47.2 MB combined) and all eight Q4 ranges (18,874,368 bytes) stay in VRAM. Every profile executes all layers. The CLI uses a keyword heuristic for `auto`. Benchmarks select the profile explicitly.

The [group planner](../work/group_mixed_plan.py) scores candidate formats using the larger of the local error estimates for programming and arithmetic in its protected mode. It trades that score against estimated bytes. In a [sample of 327,680 groups](../outputs/group_domain_overlap.json), the Q2 error rankings for programming, arithmetic and general knowledge had pairwise Spearman correlations of 0.89 to 0.91. These estimates overlap substantially. They cannot identify a separate set of weights for each domain.

## Dynamic precision recovery

**Proposed experiment.** In a low-bit group, rounding discards information. If the original group is still available at build time, store a small correction for selected positions or a higher-precision replacement block. Unpacking alone cannot recover discarded bits.

For example, a weight of 0.37 stored as 0.25 would need a correction of 0.12 to reach the reference value at that decimal precision. The correction has its own encoding cost and rounding error. Corrections derived from Q4 can only target that Q4 reference. Recovering BF16 detail requires information from a higher-precision source.

| Stage | Implementation to test | What could go wrong |
|---|---|---|
| Build | Estimate reduction in error per extra byte for each group and profile. Share identical correction pages. | Estimated group error may poorly predict task failures. |
| Select | Choose SQL, Python or general before prefill. Fall back to general on uncertain or mixed prompts. | A router can choose the wrong task or add latency. |
| Load | Copy selected pages into a bounded GPU cache, keyed by model hash, layer and correction version. | A cold request may move more data than the memory saving justifies. |
| Apply | Combine base and corrections in the kernel, or substitute an entire group. Keep the selection fixed during decoding. | An extra read or branch can slow every token. |
| Switch | Key prefix caches by effective weights and invalidate or recompute affected KV entries. | A previous profile can silently contaminate the next answer. |

Test identical prompts with corrections disabled, always resident and loaded on demand. Account for disk and host bytes, peak GPU use including staging buffers, bytes transferred, cold and warm time to first token, p95 latency, throughput and per-domain losses. A lossless correction option also needs bitwise reconstruction checks. [Decision criteria](ROADMAP.md#dynamic-precision-recovery)

## Why keep the original positions?

In a product `W x`, the position of each weight determines which input it multiplies. Sorting individual values requires a map or a rule that recovers those positions. Coordinated channel permutations can be folded into adjacent matrices, but the [measured savings](../outputs/channel_permutation_search_report.md) were small. Include residuals, maps, rules, masks and any decoded cache when comparing memory use.
