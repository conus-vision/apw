# Recovering code and arithmetic performance after mixed quantization

December 27, 2026. The compressed base and uncompressed FP16 adapter occupied 3.4695 GB including trained parameters and metadata, saving 29.49% against the source GGUF. Zstd on the adapter raised savings to 29.53%.

The model lost 13 previously correct protected answers on a new test and two on the earlier holdout. It also failed to restore both average scores on both sets. Factual accuracy fell 9.38 percentage points, within the earlier 25-point allowance.

## Training

The local Llama 3.1 8B Instruct Q4_K_M file occupied 4,920,738,944 bytes. Its mixed version kept 18,350,080 groups across 80 FFN matrices fixed, including the T128/Q2_K/Q3_K/Q4_K map, scales and codes. Each matrix gained a rank-eight correction B·A. Attention, embeddings, output projection and normalization stayed frozen.

AdamW trained 11,796,480 parameters over two epochs, 96 steps, batch size eight and peak learning rate 0.001 with warmup and cosine decay. End-to-end cross entropy covered correct answer tokens and the end token only.

The data included 384 training tasks split evenly between code and arithmetic, 64 for model selection and 96 new test tasks. Running generated snippets produced Python answers and formulas produced arithmetic answers. Exact questions were disjoint across sets and earlier experiments, but the sets shared templates. Selection used only the lowest loss on the 64 examples. NLL fell from 1.28703 to 0.22177.

| Step | Selection set loss | NPZ size, MB |
|---|---|---|
| 32 | 0.22177 | 23.642 |
| 64 | 0.23214 | 23.642 |
| 96 | 0.26368 | 23.642 |

The machine had CPU-only PyTorch and could not install CUDA packages or WSL. Existing CUDA/cuBLAS DLLs handled linear operations and gradient propagation through frozen matrices. CPU PyTorch handled the remaining operations, adapter autograd and AdamW. Training released its GPU buffers. Forward and gradient checks passed for the frozen linear layer. Before training, first tokens matched the native engine on 16/16 controls. Training and selection took 21.5 minutes excluding preparation and evaluation.

## New test of 48 tasks per domain

| Model | Code /48 | Arithmetic /48 | Protected answers lost |
|---|---|---|---|
| Original Q4_K_M | 35/48 | 39/48 | 0 |
| Mixed before training | 21/48 | 37/48 | 22 |
| Mixed with trained LoRA | 38/48 | 36/48 | 13 |

## Earlier holdout

| Model | Code /32 | Arithmetic /32 | Facts /32 | Protected answers lost |
|---|---|---|---|---|
| Original Q4_K_M | 22/32 | 22/32 | 32/32 | 0 |
| Mixed before training | 6/32 | 25/32 | 31/32 | 18 |
| Mixed with trained LoRA | 27/32 | 25/32 | 29/32 | 2 |

The native GPU engine used the same generation settings across models, free responses and a single BOS. Strict scoring can penalize formatting. The 32 factual questions were excluded from training. Saved answers include paired correctness changes. The adapter was exported to FP16 GGUF, checked bit for bit and loaded separately through `--lora` without merging or requantization.

## Storage by stage

Requantization changes code distributions and can improve subsequent lossless coding. The earlier 29.97% already included both stages.

| Stage | Size, GB | Savings vs original file |
|---|---|---|
| Original GGUF | 4.9207 | 0% |
| Native mixed groups and map before entropy coding | 3.6518 | 25.79% |
| With byte planes and Zstd | 3.4997 | 28,88% |
| With contextual rANS | 3.4459 | 29,97% |
| rANS base and trained GGUF adapter | 3.4695 | 29.49% |

The pre-entropy estimate counts native blocks, scales, a two-bit map and the original header, omitting small custom header differences. Later rows and the adapter use serialized byte counts.

| Codec | Lossless savings on original GGUF | Approximate additional savings after mixed quantization |
|---|---|---|
| Zstd-3 | 1,85% | 2.28% |
| Byte planes + Zstd-9 | 4,09% | 4.17% |
| Contextual rANS | 5,51% | 5.64% |

Lower precision accounted for most savings. The frozen base retained its compression characteristics and only the adapter added bytes. Changing codes or scales would require measuring the full archive again.

## Limits and reproduction

The original Q4 baseline received no comparable fine-tuning. Improvements can reflect specialization on short synthetic tasks. The experiment did not train full weights or jointly optimize bit allocation. This adapter targets `protected30`. Adding it to the source Q4 changes the model. Training and native checks used a large FP16 expansion. Storage in the 3.4 to 3.5 GB range says nothing about resident memory or packed generation speed.

[QLoRA](https://arxiv.org/abs/2305.14314) trains low-rank updates over frozen quantized weights. [LQ-LoRA](https://arxiv.org/html/2311.12023v2) studies combined low-rank and quantized representations. The measurements above use the custom mixed format.

In a separate copy, preserve the maps and configurations. Run `recovery_rebuild_base.py` with the same source blob, then `recovery_data.py`, `recovery_train.py`, `recovery_native.py` and `recovery_report.py`. With a trained adapter, rebuild the base and use `group_mixed_trial.gguf` with `--lora outputs/recovery_adapter_r8.gguf`. Engine paths come from `speculative_full_model.py` and CUDA libraries from Ollama. The archive excludes the base weights and expanded model.
