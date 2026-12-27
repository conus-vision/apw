# Searching for channel orders that group similar weights

December 27, 2026. Fifteen Llama orderings and six MiniLM controls tested whether a coordinated permutation could preserve the network and recover the large savings of [ideal sorting](ideal_sorted_groups_report.md). The best ordering for the three Llama matrices at group size 32 reduced the row-major code format from 330.998539 to 330.981651 MiB. It saved 17,708 bytes (0.00510%) by sorting on a single row. Clustering on all 4,096 rows saved only 1,596 bytes.

## What can move together?

For SwiGLU, reorder the rows of G and U and the columns of D with the same permutation.

```text
G′ = G[p, :]
U′ = U[p, :]
D′ = D[:, p]
D′ (SiLU(G′x) ⊙ U′x) = D (SiLU(Gx) ⊙ Ux)
```

Apply it once before inference and no runtime coordinate map is necessary. All rows of D must share this order. Closeness on one row says little about the other connections of the same neuron.

Layer 15 of the local Llama 3.1 8B Q4_K_M has two 14,336 by 4,096 matrices and a 4,096 by 14,336 down projection. Together they hold 176,160,768 weights, 336 MiB after expansion and rounding to FP16. Exact recovery refers to these FP16 bits.

## Search and encoding

The first search used 64 random D rows for fitting and 128 disjoint rows for evaluation. Other candidates used a single row, joint G/U/D features, all 4,096 D coordinates or all three matrices projected to 192 features. Samples covered groups of 16, 32, 64, 128 and 256. Nine candidates used all three complete matrices at a common group size of 32. The two layouts either retain row-major G/U or place hidden channels together across all matrices.

The search included energy sorting, balanced KD splits on the widest coordinate, recursively balanced two-cluster partitions down to 32 channels, random projections, raw and normalized joint clustering and permutations of intact 32-channel groups. Controls used original, random and single-row order. Local swaps improved the sum of log ranges on 1,665 of 14,320 proposals. Minimizing actual numeric-format bytes on all rows accepted zero of 2,048 swaps and saved zero bytes on D. An independent pass checked the header-inclusive total.

The numeric codec stores a base, exact binary scale exponent and packed integer residual width, with raw16 fallback per group and matrix. The code codec maps FP16 bits reversibly to ordered integers and stores a minimum and exact offsets. A local dictionary stores FP16 values with position-specific codes. Sizes include a 16-byte header, 64-bit row offsets, one-byte group tags, bases, scales, dictionaries, packing and byte rounding. Random group access requires a tag scan or an additional index.

## Sampled rows

Ranges use the row standard deviation as the unit. Smaller ranges indicate closer values within a group.

| Order | Fit range | Control range | Numeric base, bits/weight | Code base, bits/weight | Dictionary, bits/weight |
| --- | --- | --- | --- | --- | --- |
| Original | 4.1311 | 4.1376 | 16.0309 | 15.7545 | 10.7783 |
| Random control | 4.1610 | 4.1716 | 16.2302 | 15.7545 | 21.1842 |
| Sort by one row | 4.0931 | 4.1700 | 16.2251 | 15.7545 | 19.8880 |
| Energy across 64 rows | 4.0800 | 4.1596 | 16.2302 | 15.7546 | 21.1832 |
| Balanced KD split | 3.8942 | 4.1676 | 16.2309 | 15.7545 | 21.1822 |
| Hierarchical two-cluster split, 64 rows | 3.8768 | 4.1668 | 16.2306 | 15.7546 | 21.1838 |
| Hierarchical random projections | 3.9689 | 4.1655 | 16.2301 | 15.7545 | 21.1842 |
| Joint G/U/D clustering, 192 features | 4.0798 | 4.1669 | 16.2303 | 15.7545 | 21.1816 |
| Normalized joint clustering | 4.0215 | 4.1659 | 16.2304 | 15.7546 | 21.1845 |
| Cluster original groups of 32 | 4.1311 | 4.1376 | 16.0309 | 15.7545 | 10.7783 |
| Clustering and local swaps | 3.8395 | 4.1661 | 16.2307 | 15.7546 | 21.1839 |
| Energy across all 4,096 rows † | 4.1309 | 4.1408 | 16.2295 | 15.7545 | 21.1826 |
| Clustering on all 4,096 rows † | 4.1397 | 4.1555 | 16.2305 | 15.7546 | 21.1894 |
| Project and cluster all G/U/D weights † | 4.1565 | 4.1639 | 16.2308 | 15.7546 | 21.1835 |
| Local byte minimization, all rows † | 4.1311 | 4.1376 | 16.0309 | 15.7545 | 10.7783 |

For rows marked †, fitting used all rows, so the control column is descriptive only. Local refinement reduced the fitting range without improving the disjoint sample.

## Complete matrices

D occupies 112 MiB in FP16. The numeric column shows sizes before matrix-level fallback. None of the new orders beat 112 MiB with that scheme.

| Order | Numeric base, MiB | Code base, MiB | Dictionary, MiB | Full FFN error, FP64 |
| --- | --- | --- | --- | --- |
| Original | 112.202440 | 110.280849 | 75.390039 | 0.00e+00 |
| Sort by one row | 113.557308 | 110.263962 | 139.174946 | 4.51e-17 |
| Cluster original groups of 32 | 112.202440 | 110.280849 | 75.390039 | 4.16e-17 |
| Energy across 64 rows | 113.607265 | 110.280922 | 148.278570 | 3.47e-17 |
| Hierarchical random projections | 113.608682 | 110.280849 | 148.287657 | 4.34e-17 |
| Energy across all 4,096 rows | 113.604748 | 110.280716 | 148.279490 | 3.64e-17 |
| Clustering on all 4,096 rows | 113.606672 | 110.279327 | 148.306782 | 4.16e-17 |
| Project and cluster all G/U/D weights | 113.609931 | 110.280849 | 148.291109 | 4.16e-17 |
| Local byte minimization, all rows | 112.202440 | 110.280849 | 75.390039 | 0.00e+00 |

The original dictionary encoded D in 75.39 MiB. Moving individual channels broke local repeats and increased this to roughly 139 to 148 MiB. Moving intact groups of 32 preserved their sizes. The JSON also covers larger groups.

The next table compares both layouts for the entire block using integer codes.

| Order | Row-major G/U, MiB | Adjacent hidden channels, MiB |
| --- | --- | --- |
| Original | 330.998539 | 330.843052 |
| Sort by one row | 330.981651 | 330.826180 |
| Cluster original groups of 32 | 330.998539 | 330.843052 |
| Energy across 64 rows | 330.998611 | 330.842922 |
| Hierarchical random projections | 330.998539 | 330.843113 |
| Energy across all 4,096 rows | 330.998405 | 330.842209 |
| Clustering on all 4,096 rows | 330.997017 | 330.841473 |
| Project and cluster all G/U/D weights | 330.998539 | 330.842968 |
| Local byte minimization, all rows | 330.998539 | 330.843052 |

## MiniLM control

The first FFN used local FP32 safetensors rounded to FP16. Its 1,536 by 384 and 384 by 1,536 matrices share a permutation with the intermediate bias. All coordinates participated in fitting. Eight inputs tested the GELU block.

| Order | Normalized range | Numeric base, bits/weight | Code base, bits/weight | FFN error |
| --- | --- | --- | --- | --- |
| original | 4.3022 | 16.2822 | 15.7920 | 0.00e+00 |
| random_control | 4.3024 | 16.2827 | 15.7920 | 4.00e-15 |
| one_row_sort | 4.2769 | 16.2647 | 15.7748 | 2.00e-15 |
| energy_all | 4.1666 | 16.2807 | 15.7920 | 1.11e-15 |
| balanced_two_means_all | 4.1589 | 16.2777 | 15.7862 | 1.33e-15 |
| balanced_two_means_joint | 4.2269 | 16.2807 | 15.7920 | 1.11e-15 |

Clustering reduced the range by a few percent, but the numeric codec still exceeded 16 bits per weight. The earlier 209x and 374x ratios applied to sorted values with no connectivity information.

## Verification and limits

Forty round trips covered real rows before and after permutation, sorted controls, constant groups, both zeros and extreme finite FP16 values. Serialized sizes equaled the formulas. Each whole-matrix size came from scanning every group without saving a file per candidate.

Nine full Llama orders and six MiniLM orders ran on eight inputs each. Llama used all 4,096 input/output and 14,336 hidden channels. The maximum FP64 discrepancy was 4.51e-17. Inverting the permutation restored all FP16 weight bits. FP16/FP32 summation can still change low output bits. The test did not measure full-model tokens, perplexity, CUDA integration or inference speed.

[RPTQ, Yuan et al.](https://arxiv.org/abs/2304.01089) groups channels by activation range for low-bit quantization and folds permutations into adjacent operations. The [Hutter compression guide experiment](https://bbondy.github.io/hutter/research/weight-permutations/) reports small container savings from sorting by row scale on another model. This independent search explored only some orders and codecs. Network-wide optimization and retraining for structure remain open.

The native GGUF tensors below already occupy less space than the tested FP16 formats.

| Tensor | GGUF type | MiB |
| --- | --- | --- |
| blk.15.ffn_down.weight | Q4_K | 31.500 |
| blk.15.ffn_gate.weight | Q4_K | 31.500 |
| blk.15.ffn_up.weight | Q4_K | 31.500 |

## Reproduction

Use NumPy, SciPy, gguf, safetensors and the local checkpoints. Check the hardcoded paths first. The full research archive contains NPZ permutations and JSON/CSV results. Scripts leave the source models intact.

```powershell
python work/search_channel_groups.py
python work/extend_channel_search.py
python work/validate_channel_search.py
python work/optimize_channel_bytes.py
python work/report_channel_search.py
```
