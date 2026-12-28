# Experiment history

Start with [v0.4](ITERATION_V04_IMATRIX_FA.md) for the latest backend measurements and [v0.2](RESULTS.md#short-prompts) for the lecture. Earlier studies measured different quantities. The table follows the work from single-matrix tests through working inference.

| Experiment | What the test showed |
|---|---|
| [Bases and deltas on the GPU](../outputs/delta_ram_report.md) | Moving the position map to RAM freed GPU memory, but PCIe reads slowed matrix-vector multiplication. |
| [Swapping map and delta placement](../outputs/reverse_placement_report.md) | The best placements had similar timings. Moving the map alone left the PCIe cost. |
| [Faster decoding and channel permutations](../outputs/llm_acceleration_report.md) | A local dictionary sped up the compressed path on expanded weights. Native Q4 was still smaller. |
| [Ideal sorting](../outputs/ideal_sorted_groups_report.md) | Sorted values compress well when original positions cost nothing. The resulting stream lacks the connections needed for inference. |
| [Function-preserving channel orders](../outputs/channel_permutation_search_report.md) | Coordinated permutations preserved the tested FFN function but saved very few bytes. |
| [Shared coefficients and distant blocks](../outputs/remote_patterns_report.md) | Grouping corresponding bytes helped. Exact residuals and parameters made many proposed predictors too expensive. |
| [Native Q4 combinations](../outputs/q4_combinations_report.md) | The best codec saved 6.462% on three complete FFN matrices. |
| [Repeated values and masks](../outputs/q4_groups_and_masks_report.md) | Equal local codes can represent different numerical weights. |
| [Mask decoding and permutations](../outputs/mask_speed_and_permutation_report.md) | Sequential masks added decoding time. |
| [Shared tables and parallel decoding](../outputs/q4_joint_tree_report.md) | Grouping probability tables saved 6.740172% of the Q4 portion alone. |
| [Global value trees](../outputs/q4_global_weight_tree_report.md) | A small formula can describe the tree. Storing each weight's group still costs space. |
| [Coordinate rules and task selection](../outputs/weight_compression_and_domain_quantization_report.md) | Quality limits can guide precision choices even when several tasks depend on the same weights. |
| [Selective quantization](../outputs/domain_lossy_compression_results.md) | Each tested lower-precision profile lost some correct answers on protected tasks. |
| [Mixed groups](../outputs/group_mixed_quantization_report.md) | Choosing T128/Q2/Q3/Q4 per group saved close to 30% in storage with quality losses. |
| [LoRA recovery](../outputs/mixed_quantization_recovery_report.md) | Average scores could improve while individual answers regressed. |
| [Teacher answers and Q4 patches](../outputs/expert_compression_report.md) | Task-specific adapters and selected Q4 ranges could share a compressed base. |
| [Standalone CUDA runtime](../outputs/vram_dynamic_unpacking_report.md) | Weights stayed resident and profiles switched on the GPU, but full-model generation was slow. |
| [llama.cpp v1](../outputs/llama_cpp_vram_report.md) | The fast path reached 124.8 tok/s with 20.4% observed savings. A longer prompt exposed numerical differences. |
| [APW v0.2](../outputs/llama_cpp_vram_v2_report.md) | Stock prefill and fused exact MMVF matched seven reference responses. Additional Q6 to Q3 conversion reached 30% savings with regressions. |
| [APW v0.3 controls](ITERATION_V03_CONTROLS.md) | At 1,024 input tokens, raising the microbatch from 128 to 1,024 cut packed TTFT by a factor of 3.07. The arithmetic profile suppressed long answers. |
| [APW v0.4](ITERATION_V04_IMATRIX_FA.md) | At 8,192 allocated tokens with Q8_0 KV and FA on, the GGUF saved 16.5% and mix850 saved 17.9%. Relative to the older F32 setup, savings were 32.5% and 33.6%. The tests used separate protocols for memory, drift and task scores. |

## Comparing historical runs

An early domain study accidentally included two beginning-of-sequence tokens. Later runs use explicit token IDs with one BOS. Keep the earlier quality scores separate. Storage measurements were unaffected.

The private package preserves original reports and earlier ZIP archives in `research/snapshot/outputs/`. Its `research/snapshot/work/` directory holds a snapshot of the research scripts at packaging time. Earlier ZIPs may be needed for the exact code or binaries used by a given experiment. Historical commands and dependency lists refer to those bundles. For the current source package, follow the [setup guide](REPRODUCIBILITY.md).
