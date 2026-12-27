# Mask decoding speed and neuron permutations

December 27, 2026. Llama 3.1 8B Q4_K_M. Inserting a repeated value is cheap. Decoding its mask, decoding the remainder, finding the positions and writing the result took substantial time in this CPU prototype.

## Timing the complete decoder

The input was `blk.15.ffn_down.weight` with 58,720,256 weights in 33,030,144 Q4_K bytes. The compressed stream was already in RAM. Each time covers reconstruction of the native matrix, excluding disk, PCIe and subsequent byte comparisons. A complete verification pass warmed the decoder. The table shows medians of three runs. Permutation tests ran separately.

| Method | Bytes | Q4_K savings | Decode, s | Time vs direct rANS |
|---|---:|---:|---:|---:|
| Direct conditional rANS | 30 792 463 | 6.7747% | 0.4881 | 1.00× |
| One Zstd Q4 code mask | 31 313 596 | 5.1969% | 0.7773 | 1.59× |
| 15 Zstd Q4 code masks | 33 898 479 | -2.6289% | 1.8008 | 3.69× |
| One conditional rANS code mask | 30 792 590 | 6.7743% | 1.1147 | 2.28× |
| 15 conditional rANS code masks | 30 792 560 | 6.7744% | 4.2416 | 8.69× |
| One equal-value mask | 30 797 332 | 6.7599% | 0.7132 | 1.46× |
| 4 equal-value masks | 30 810 985 | 6.7186% | 0.9533 | 1.95× |
| 32 equal-value masks | 30 932 894 | 6.3495% | 3.3057 | 6.77× |

Even 32 numerical masks removed only 89,407 positions. The masks compressed well, but the sequential Python/NumPy/C implementation repeatedly scanned large arrays. Copying the 33 MB source took roughly 0.0040 s without dequantization or inference.

An on-demand GPU decoder could combine tile reconstruction, dequantization and multiplication with fewer serial mask levels. Expanding everything at load time would leave the full weights in VRAM. Any GPU comparison needs working buffers and a full-model test.

## Compensating for permutations

For the three layer 15 matrices (99,090,432 bytes), SwiGLU preserves its mathematical function under `G′ = PG`, `U′ = PU`, `D′ = DP⁻¹`. Moving neurons only within groups of 32 or moving entire blocks of 256 preserves Q4_K scales, offsets and codes.

The anchor method sorts each group using four down rows. The cluster method applies hierarchical clustering on 128 evenly spaced down rows and orders 256-neuron blocks by code-frequency similarity. These two heuristics cover a limited search.

| Order | Codec | Three matrices, bytes | Q4_K savings |
|---|---|---:|---:|
| Original | Direct rANS | 92 442 305 | 6.7092% |
| Original | 15 Zstd code masks | 101 724 523 | -2.6583% |
| Original | 4 Zstd equal-value masks | 92 496 795 | 6.6542% |
| Sort within groups of 32 | Direct rANS | 92 441 699 | 6.7098% |
| Sort within groups of 32 | 15 Zstd code masks | 101 721 948 | -2.6557% |
| Sort within groups of 32 | 4 Zstd equal-value masks | 92 496 356 | 6.6546% |
| Clustering and block ordering | Direct rANS | 92 441 503 | 6.7100% |
| Clustering and block ordering | 15 Zstd code masks | 101 724 270 | -2.6580% |
| Clustering and block ordering | 4 Zstd equal-value masks | 92 496 105 | 6.6549% |

With four equal-value masks the best permutation saved another 690 bytes (0.000696%). Sizes include parameters, probability dictionaries, residuals, masks and headers. Every stream reproduced the permuted bytes and inverse permutation restored all three original matrices.

Keeping the compensated model requires no runtime map. Restoring the original order would cost 28,672 bytes for a simple shared map of 14,336 uint16 indexes. The JSON also reports those totals. Timings above used the original order and exclude inversion.

Changing column order can change floating-point accumulation in down. Reproducing the original computation requires preserving its sum order or reversing the permutation. One shared permutation cannot sort each row independently. The study did not run the entire permuted model.

## Reproduction

Use the local GGUF path `MODEL` in `work/search_channel_groups.py` and versions in `outputs/q4_groups_masks_environment.json`. Run `python work/q4_mask_speed.py` then `python work/q4_mask_permutations.py`. Both read the source without modifying it. The historical experiment archive includes Python/C sources, matching Windows DLLs and JSON results. Rebuild DLLs from the corresponding C files with GCC `-O3 -shared`.
