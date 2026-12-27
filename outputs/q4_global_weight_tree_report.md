# Representing a global Q4 value tree with a formula

December 27, 2026. A formula of 8 to 28 bytes replaced the tree description for Llama 3.1 8B Q4_K_M. Finer groups nearly eliminated residuals, but membership codes grew by almost the same amount. The exact-value tree beat the control by one byte on the common sample.

## Test design

Each Q4_K block holds 256 weights in 144 bytes including 16 bytes of quantization parameters. Tests recovered the entire block. The 102 configurations covered 56 numerical trees and residual schemes, 24 implicit trees, ten subgroup rule variants and 12 polynomial boundaries.

Training, validation and holdout sets each contained 16,371 blocks, or 4,190,976 weights in 2,357,424 bytes. Each sampled all 193 Q4_K tensors and 32 layers using a minimum quota per tensor plus a proportional allowance. Blocks were disjoint within each tensor. Combining layers in one stream permits shared patterns.

Boundaries and recursive pair rules used training data. Both codecs include the same 8,192-byte probability table fitted on all Q4 data, including validation blocks. This tests known-file compression. Generalization to a new model would require independent probability training.

Selected variants ran on seven complete matrices (411,041,792 weights, 231,211,008 bytes), covering gate/up in layers 0, 15 and 31 and down in layer 15. All 102 ran on the common sample. Another 162 bitwise checks covered nine residual codecs, small blocks, constants, empty residuals, deep leaves, non-power-of-two packing and polynomial boundaries. FP32 GGUF dequantization verified the numerical grid.

## How the decoder reconstructs a code

Global groups contain similar or bitwise equal FP32 values across layers. At position i the Q4 parameters θ allow only 16 possible codes. Store a group g among those locally possible and a residual r if more than one code remains.

$$q_i=q_{\min}(\theta_i,g_i)+r_i.$$

Residuals are stably grouped by global value group and number of possible codes. The decoded memberships and Q4 parameters determine ordering, reverse placement and probability tables. Sizes include headers, shared tables once per matrix, boundaries or formulas, rules, quantization parameters, memberships, residuals and 64-bit offsets.

## Implicit and polynomial boundaries

The implicit tree uses a prefix of an ordered FP32 key.

$$g_b(w)=K(w)\gg(32-b).$$

K inverts all bits for negative numbers and flips the high bit otherwise, preserving signed zeros. At b=32 each group represents one FP32 bit pattern. The rule costs eight bytes for any number of observed values. Tests used b=12, 20 and 32.

Linear and cubic formulas use training quantiles as coefficients. For G groups and degree p, boundary k is

$$T_k=\left\lfloor\frac{\sum_{j=0}^{p}\binom{p}{j}C_j(G-k)^{p-j}k^j}{G^p}\right\rfloor,\quad k=1,\ldots,G-1.$$

Exact integer arithmetic makes decoding deterministic. The linear description costs 20 bytes and the cubic 28, including type, count and degree. Tests used G=16, 256 and 4,096. Some groups can be empty. The formulas describe key boundaries. They leave the weight at each coordinate to be encoded.

## Membership versus residuals

The common validation input occupied 2,357,424 bytes. The table includes everything the decoder needs.

| Grouping | Membership bytes | Residual bytes | Total bytes |
|---|---:|---:|---:|
| 2 numerical groups | 521 812 | 1 464 791 | 2 220 203 |
| 16 numerical groups | 1 820 995 | 165 603 | 2 220 254 |
| 4,096 numerical groups | 1 986 395 | 201 | 2 236 572 |
| 598,591 exact FP32 groups at b=32 | 1 986 591 | 5 | 2 220 200 |

The control used 2,220,201 bytes. The exact tree used 2,220,200, comprising 1,986,591 membership bytes, five residual bytes, 225,375 Q4 parameter bytes, 8,192 table bytes, eight formula bytes and a 29-byte header. Several codes can dequantize to one value at zero scale, so exact byte recovery may still require residuals.

## Subgroup rules

Candidates used conditional rANS, Zstandard on nibbles, raw byte streams, first and second differences, recursive pairs with Zstandard/Brotli and packing in the actual local radix. Adaptive subgroups could choose constants, progressions modulo 16, periodic patterns, a mode with exceptions, minimum bit width or compressed residuals. Totals include rules, parameters, exceptions and stream lengths.

| Variant | Best total on common sample, bytes |
|---|---:|
| Contextual control | 2 220 201 |
| Explicit numerical boundaries | 2 220 203 |
| Implicit formula tree | 2 220 200 |
| Different subgroup rules | 2 220 206 |
| Polynomial boundaries | 2 220 212 |

The chosen polynomial used 2,220,639 bytes on holdout against 2,220,629 for the control.

| Test | Original bytes | Control bytes | Candidate bytes |
|---|---:|---:|---:|
| Numerical tree, six gate/up matrices | 198 180 864 | 185 555 768 | 185 556 010 |
| Implicit b=12, three gate matrices | 99 090 432 | 92 826 673 | 92 826 299 |
| Adaptive b=20, layer 15 down | 33 030 144 | 30 900 121 | 30 899 947 |

The three gate matrices in the second row also appear in the first. Sample results selected b=12 and b=20. The b=32 test covered the shared sample only. Small changes can arise from headers, final coder states and integer rounding. Synthetic zero-scale blocks with periodic codes shrank from 147,456 to 8,264 bytes (94.40%) and decoded exactly.

## Scope and reproduction

The earlier full Q4 run went from 3,655,139,328 to 3,408,776,652 bytes (6.740172%), excluding Q6_K, F32 and GGUF structure. The new sample saved about 5.82% and selected complete matrices about 6.2% to 6.5%. Different samples, a single shared table and shorter streams prevent a direct comparison. No method reached 30%. A better predictor would need to reduce the combined cost of membership, parameters and exact errors.

This Python storage prototype uses large temporary arrays. Some jobs ran concurrently, so JSON timings do not isolate performance. The study measured neither GPU generation nor working VRAM. The historical archive includes C modules, Windows x64 DLLs, tables, parameters, JSON results and commands in `README.txt`. Set the local GGUF path in `work/search_channel_groups.py`. See `outputs/q4_groups_masks_environment.json` for dependencies. Use trusted inputs only.
