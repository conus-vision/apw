# Shared coefficients and patterns across distant weight blocks

December 27, 2026. One MiB equals 1,048,576 bytes. The interrupted tests finished after correcting the Windows workspace path from `file:///workspace` to `C:\workspace` without privileged system changes.

## One complete feed-forward layer

Each of the three Llama 3.1 8B layer 15 matrices contains 58,720,256 weights, for 176,160,768 total.

| Representation | Bytes | MiB |
|---|---:|---:|
| FP16 copy of Q4 weights | 352,321,536 | 336.000 |
| Previous mixed codec | 142,797,576 | 136.182 |
| Previous codec with zlib per chunk | 126,973,361 | 121.091 |
| Byte-grouped coefficients and compressed chunks | **120,126,594** | **114.562** |
| Original Q4_K | 99,090,432 | 94.500 |
| Best direct lossless Q4_K codec | **95,027,729** | **90.626** |

The new FP16 format saved 15.88% against the previous mixed codec. The direct Q4 format saved 4.10% against the quantized input. The compressed FP16 copy still exceeded native Q4. FP16 checks refer to dequantized Q4 rounded to FP16. Direct Q4 checks restored the original bytes without dequantization.

## Sharing coefficients

The main 32-weight predictor is `FP16(a + s × q)` with exact corrections. Across 5,141,626 FP32 pairs of `a` and `s`, 56,433 occurrences repeated an earlier pair (1.098%). Tests included joint dictionaries at frequency thresholds 2, 3, 4, 8, 16 and 32, separate offset and step dictionaries, compressed dictionaries, adjacent-pair XOR, raw sequence compression and grouping corresponding byte positions.

Grouping bytes before zlib gave the smallest stream. Even different coefficients share bit patterns. This exploits repeated statistics within zlib's limited window. The experiment found no general algebraic rule for distant weights.

| Matrix | Old codec | Old codec with zlib per chunk | New complete stream | Distinct pairs / total pairs |
|---|---:|---:|---:|---:|
| ffn_gate | 47,601,936 | 42,388,436 | 40,156,111 | 1,701,827 / 1,714,945 |
| ffn_up | 47,598,938 | 42,293,461 | 39,980,485 | 1,692,881 / 1,713,953 |
| ffn_down | 47,596,702 | 42,291,464 | 39,989,998 | 1,690,485 / 1,712,728 |

Separating and regrouping coefficients saved another 5.39% against zlib on the old chunks. Ordinary compression accounts for part of the overall 15.88%.

| Coefficient stream | Raw bytes | Best pair dictionary, bytes | Best encoding, bytes |
|---|---:|---:|---:|
| ffn_gate | 13,719,560 | 13,874,252 | 10,037,752 |
| ffn_up | 13,711,624 | 13,834,214 | 9,868,146 |
| ffn_down | 13,701,824 | 13,818,973 | 9,868,548 |

Pair dictionaries cost more than they saved after including indexes. The coefficient stream preserves the original weight order without a coordinate map.

## Block templates and low rank

For Llama and two MiniLM matrices, dictionaries held 16, 64 or 256 real 32-weight templates. For each of 2,048 test blocks, the search chose the closest normalized template with either sign and fit an FP32 offset and scale. The 256 training blocks were disjoint. The stream includes templates, two-byte references, two FP32 parameters, width and exact residuals. Across all nine settings no block beat the local codec even before dictionary cost. Median correction width was 16 bits per weight.

A separate test fit ranks 1, 2, 4, 8 and 16 to 64 tiles of 64 by 64 per dataset. Llama used 64 evenly spaced rows, so neighboring sample rows may be far apart in the matrix. Each candidate stored both FP16 factors and compressed XOR corrections.

| Sample | Original FP16, bytes | zlib on the same tiles | Best low rank with exact residuals |
|---|---:|---:|---:|
| llama_down_sample | 524,288 | 441,447 | 530,221 (rank 1) |
| minilm_intermediate.dense.weight | 524,288 | 487,865 | 524,368 (rank 1) |
| minilm_output.dense.weight | 524,288 | 487,536 | 524,712 (rank 1) |

Plain compression of the tiles won every comparison. These results cover only the tested heuristics.

## Channel scaling

The best nontrivial preliminary option used RMS normalization of the up matrix with compensation in down. It scaled two channels. Both complete matrices passed serialization, decoding and bitwise inversion. Including gate and 14,352 metadata bytes, the result grew from 142,797,576 to 142,969,382 bytes, an increase of 171,806.

## Direct Q4_K coding

Six methods serialized and recovered every byte of all three tensors. Sizes include quantization parameters, headers and chunk lengths. Both sides exclude the outer GGUF header.

| Method | Bytes | MiB | Savings vs Q4 |
|---|---:|---:|---:|
| raw_zlib | 97,120,047 | 92.621 | 1.99% |
| block_byteplanes_zlib | 95,027,729 | 90.626 | 4.10% |
| metadata_and_huffman_nibbles | 95,949,521 | 91.505 | 3.17% |
| metadata_and_zlib_nibbles | 106,121,352 | 101.205 | -7.10% |
| metadata_and_code_bitplanes | 97,356,282 | 92.846 | 1.75% |
| metadata_and_gray_bitplanes | 95,216,449 | 90.805 | 3.91% |

Grouping bytes in corresponding positions within Q4_K blocks and compressing by chunk beat separate metadata and nibble coding, plain Huffman, bit planes and reversible Gray coding.

## Checks and limits

The new format stores a header, offset table, shared parameter stream and compressed chunks. The decoder restores coefficient positions before invoking the previous mixed decoder. All three full FP16 matrices passed bitwise checks. Tests also covered 12 supported block types without external templates, empty and repeated dictionaries and small complete files.

New-format and Q4 sizes use actual stream lengths. The zlib control sums compressed chunks, original header and offsets. These CPU storage codecs have no GPU or token timing here. Whole-model expansion restores the original footprint. Saving VRAM requires bounded decoding, accounting for buffers, KV cache and tables, and a way to access the shared coefficient stream efficiently.
