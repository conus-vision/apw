# Selective requantization and compression of Llama 3.1 8B

December 27, 2026. The original read-only Q4_K_M GGUF held Q4_K, Q6_K and F32 tensors in 4,920,738,944 bytes (4.921 GB). Trials used a separate copy. The most aggressive control saved 36.34% of the full representation but damaged several skills. Every requantized profile lost at least one correct programming or arithmetic answer.

## Complete model sizes

One GB equals 10⁹ bytes. Savings include all tensors and metadata. FFN rows cover only the original Q4_K tensors in those layers. Q6_K stayed unchanged.

| Profile | After quantization, GB | After hybrid codec, GB | Total savings | Extra vs compressed original |
|---|---|---|---|---|
| Original Q4_K_M | 4.921 | 4.649 | 5.51% | 0.00% |
| Q3 FFN in 8 layers | 4.780 | 4.524 | 8.07% | 2.70% |
| Q2 FFN in 8 layers | 4.673 | 4.402 | 10.53% | 5.32% |
| Q2 FFN in 16 layers | 4.370 | 4.101 | 16.66% | 11.79% |
| Q2 FFN in 24 layers | 4.081 | 3.813 | 22.51% | 17.98% |
| Q3 FFN in all 32 layers | 4.297 | 4.092 | 16.84% | 11.99% |
| Q2 FFN in all 32 layers | 3.820 | 3.553 | 27.80% | 23.59% |
| Q2 on all original Q4 tensors (control) | 3.398 | 3.133 | 36.34% | 32.63% |

The total uses the actual encoded size after both stages. The final column compares with the original model compressed by the same hybrid codec. The percentages have different denominators.

## Codecs on all bytes

| Profile | Zstd-3 | Zlib-6 | Brotli-4 | Byte planes + Zstd-9 | Bit planes + Zstd-9 | Contextual rANS | Hybrid |
|---|---|---|---|---|---|---|---|
| Original Q4_K_M | 4.830 | 4.838 | 4.828 | 4.719 | 4.853 | 4.650 | 4.649 |
| Q3 FFN in 8 layers | 4.703 | 4.709 | 4.702 | 4.601 | 4.721 | 4.524 | 4.524 |
| Q2 FFN in 8 layers | 4.583 | 4.590 | 4.581 | 4.473 | 4.609 | 4.402 | 4.402 |
| Q2 FFN in 16 layers | 4.281 | 4.288 | 4.280 | 4.171 | 4.310 | 4.101 | 4.101 |
| Q2 FFN in 24 layers | 3.993 | 3.999 | 3.992 | 3.884 | 4.024 | 3.813 | 3.813 |
| Q3 FFN in all 32 layers | 4.266 | 4.266 | 4.265 | 4.193 | 4.262 | 4.092 | 4.092 |
| Q2 FFN in all 32 layers | 3.732 | 3.738 | 3.731 | 3.623 | 3.766 | 3.553 | 3.553 |
| Q2 on all original Q4 tensors (control) | 3.312 | 3.317 | 3.311 | 3.203 | 3.350 | 3.133 | 3.133 |

Sizes are in GB. Contextual rANS covers Q2_K, Q3_K and Q4_K. Other types use byte separation and Zstd-9. The hybrid selects the shortest measured stream for each block, falling back to tagged raw data if necessary. LZMA-6 ran only on a preliminary sample recorded in `domain_compression_codec_screen.json`.

## Answer quality

The 96 English questions included 16 calibration and 16 held-out examples per domain, reused from development. Short free responses used temperature zero and a 32-token cap. Treat these scores as historical diagnostics. The [next study corrected a duplicated BOS token](group_mixed_quantization_report.md).

| Profile | Code /32 | Arithmetic /32 | Facts /32 | Previously correct code and arithmetic answers lost |
|---|---|---|---|---|
| Original Q4_K_M | 16 | 17 | 32 | 0 |
| Q3 FFN in 8 layers | 17 | 18 | 30 | 1 |
| Q2 FFN in 8 layers | 16 | 17 | 32 | 4 |
| Q2 FFN in 16 layers | 13 | 15 | 31 | 10 |
| Q2 FFN in 24 layers | 11 | 12 | 31 | 13 |
| Q3 FFN in all 32 layers | 17 | 15 | 30 | 8 |
| Q2 FFN in all 32 layers | 12 | 11 | 30 | 12 |
| Q2 on all original Q4 tensors (control) | 2 | 4 | 26 | 28 |

The final column counts correct-to-incorrect transitions across the 64 protected tasks. New correct answers do not offset these losses. Formatting can affect strict grading. The original responses are available for review.

| Profile | Held-out code /16 | Held-out arithmetic /16 | Held-out facts /16 |
|---|---|---|---|
| Original Q4_K_M | 7 | 10 | 16 |
| Q3 FFN in 8 layers | 8 | 11 | 15 |
| Q2 FFN in 8 layers | 7 | 10 | 16 |
| Q2 FFN in 16 layers | 4 | 9 | 16 |
| Q2 FFN in 24 layers | 4 | 7 | 15 |
| Q3 FFN in all 32 layers | 6 | 8 | 15 |
| Q2 FFN in all 32 layers | 6 | 6 | 14 |
| Q2 on all original Q4 tensors (control) | 0 | 2 | 13 |

Larger regions hurt programming and arithmetic more than simple recall. This selection strategy failed to isolate factual knowledge. Other ways of selecting smaller groups remain possible.

## Region selection and accounting

Layers 24 through 31 came first. Further four-layer bands followed the order `[6,7,3,1,4,2,5,0]`, where each index times four gives the starting layer. Ranking used earlier Q3 calibration sensitivity on protected tasks. There was no separate Q2 search. The all-Q4 control changed attention and embeddings too.

The experiment encoded 565 unique tensor representations, reusing measured lengths for unchanged tensors. Every method decoded and compared every block byte. Totals include GGUF metadata, fixed frequency tables per format, segment descriptions, offsets, CRC32 and tags. Each block adds 13 header bytes and 16 index bytes and holds up to 16,384 superblocks of 256 weights or as many four-byte F32 elements. Contexts use scale and zero position for Q4, scale and minimum for Q2 and scale for Q3. Scales remain exact.

Totals sum serialized blocks, full container header and index. Multi-gigabyte archives were discarded. A small mixed container also passed assembly, decoding and random access for all seven methods. Unchanged GGUF tensors matched byte for byte. Precision loss occurs when requantizing Q4 to Q2/Q3. Subsequent coding preserves those bytes exactly.

## On-demand decoding

A GPU implementation could keep independent blocks resident, decode into reusable workspace and eventually combine decoding, dequantization and multiplication. A dense model revisits nearly every matrix for each generated token. Prefill may reuse one block for several inputs. Expanding everything at startup saves disk space only.

CPU timings cover five sequential repetitions after warmup with CRC, allocation and inverse transforms, excluding disk. They measure decoder throughput only.

| Format | Method | Block, KiB | Savings including index | Decode, GB/s |
|---|---|---|---|---|
| Q2_K | raw_zstd3 | 1344 | 3.67% | 0.785 |
| Q2_K | planes_zstd9 | 1344 | 7.04% | 0.392 |
| Q2_K | context_rans | 1344 | 10.51% | 0.025 |
| Q3_K | raw_zstd3 | 1760 | -0.00% | 1.755 |
| Q3_K | planes_zstd9 | 1760 | 0.81% | 0.502 |
| Q3_K | context_rans | 1760 | 4.97% | 0.027 |
| Q4_K | raw_zstd3 | 2304 | 2.33% | 0.773 |
| Q4_K | planes_zstd9 | 2304 | 4.40% | 0.392 |
| Q4_K | context_rans | 2304 | 6.43% | 0.033 |
| Q6_K | raw_zstd3 | 3360 | -0.00% | 1.718 |
| Q6_K | planes_zstd9 | 3360 | 2.81% | 0.441 |
| Q6_K | context_rans | 3360 | 2.81% | 0.440 |

See `domain_compression_tile_timings.json` for the size sweep. Smaller blocks increase index and launch overhead. Larger blocks need more workspace and can limit parallelism.

## Ternary groups with exceptions

A uniform sample covered 6,291,456 weights across three matrices. Each 128-weight group used a fitted FP16 scale with codes −1, 0 and +1 to minimize weight error. Five base-3 digits fit in one byte before Zstd-9. The largest squared errors became exceptions with exact original nibbles, a bitmask and the affected Q4 superblock metadata.

| Exception fraction | Savings vs original Q4 | Relative weight MSE |
|---|---|---|
| 0% | 63.58% | 0.1916 |
| 1% | 51.94% | 0.1570 |
| 5% | 43.01% | 0.1171 |
| 10% | 34.75% | 0.0949 |
| 20% | 20.94% | 0.0653 |

On the same sample Q2_K had relative MSE 0.0905 and Q3_K 0.0231. At 10% exceptions the ternary scheme approached Q2 error but exceeded even uncompressed Q2_K in size. Weight MSE alone cannot predict response quality. The experiment skipped ternary inference.

## Related work and next test

[Task-Circuit Quantization](https://arxiv.org/html/2504.07389v2) considers quantization impact and gradient salience. [EntroLLM](https://arxiv.org/html/2505.02380v1) combines quantization with entropy coding and parallel decoding. Neither result was reproduced here. [Ternary Bonsai](https://prismml.com/news/ternary-bonsai) describes −s/0/+s with an FP16 scale per 128 weights. Dense ternary encoding requires about 1.585 bits per weight plus 0.125 scale bits before layout overhead. [BitNet](https://huggingface.co/microsoft/bitnet-b1.58-2B-4T) uses ternary weights in training. This pilot rounded existing Llama weights.

A finer search should estimate activation or gradient sensitivity by task, set separate precision preferences and quality limits, evaluate on independent questions and consider low-precision adaptation.

## Reproduction

Use the same checkpoint, local Ollama ggml library and saved frequency tables. Run `python work/domain_compression_profiles.py`, `python work/domain_compression_benchmark.py` and `python work/domain_compression_profiles.py --quality`. After other measurements finish, run `python work/domain_compression_tiles.py` and `python work/domain_ternary_probe.py`. Saved intermediates support resuming full encoding.

See [byte counts](domain_lossy_compression_sizes.csv), [answers](domain_compression_quality.json), [profiles](domain_compression_profiles.json) and [source verification](domain_compression_source_verification.json). The final `work/domain_trial.gguf` is a rejected aggressive control.
