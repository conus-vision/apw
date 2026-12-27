# Combining lossless codecs for native Q4

December 27, 2026. The search screened 34 combinations, then tested five on three complete FFN matrices from layer 15 of Llama 3.1 8B. Every method preserved native Q4_K bytes and quantization parameters.

The input occupied 99,090,432 bytes (94.500 MiB). The previous best used 95,027,729 bytes (90.626 MiB), saving 4.1%. The new best used 92,687,004 bytes (88.393 MiB), saving 6.462% against Q4 and another 2,340,725 bytes against the previous best. A 30% reduction would require 66.150 MiB.

## Combinations

The five reversible layouts used raw bytes, grouped byte positions, split fields (two FP16 scales, six-bit coefficients and weight codes), centered codes modulo 16 with Gray coding and bit planes, or stable grouping by the center derived from metadata. The last layout needs no position map. Each used Zstandard 3 and 15, zlib 9, LZMA 6, bzip2 and Brotli 8.

Four more variants used a C rANS encoder with measured symbol frequencies. `rans_uniform` uses one context for all nibbles. The others use 32 zero-position contexts, 256 zero-and-scale contexts or 512 zero-and-previous-symbol contexts. The decoder already knows the preceding symbol.

For `weight = d × scale × q − dmin × min`, the zero position is `dmin × min / (d × scale)`. This lets the decoder choose a probability table from existing metadata without per-weight context IDs. Zstandard 15 compresses metadata separately.

## CPU decoding

| Variant | Bytes | MiB | Savings vs Q4 | Sum of median CPU decode times, s |
|---|---:|---:|---:|---:|
| fast | 95,498,973 | 91.075 | 3.624% | 0.220 |
| best_rans | 92,855,394 | 88.554 | 6.292% | 1.402 |
| rans_zero_scale | 92,687,004 | 88.393 | 6.462% | 1.945 |
| rans_zero_previous | 92,875,505 | 88.573 | 6.272% | 2.597 |
| adaptive | 92,855,394 | 88.554 | 6.292% | 1.399 |

`fast` groups bytes with Zstandard 3. `best_rans` uses 32 contexts, `rans_zero_scale` uses 256 and `rans_zero_previous` uses 512. `adaptive` chose among three conventional codecs and 32-context rANS per chunk. rANS won every chunk so selection added no savings.

The first 4,096 evenly spaced blocks made large tables look expensive. On complete matrices the 256-context scale model gave the smallest representation. The fast codec decoded about 8.9 times faster. Timings sum the per-matrix medians of three repetitions and include Q4_K reconstruction, context computation, table setup and NumPy operations. The CPU ran without affinity or isolation.

## Distance to 30%

A 144-byte Q4_K block holds 256 weights at 4.5 bits per weight including parameters. A further 30% saving would allow 3.15 bits including all metadata. The next table measures only the q symbols.

| Matrix | One context | Zero position | Zero and scale | Zero and previous symbol |
|---|---:|---:|---:|---:|
| blk.15.ffn_gate.weight | 3.8642 | 3.8009 | 3.7922 | 3.7997 |
| blk.15.ffn_up.weight | 3.8620 | 3.8005 | 3.7918 | 3.7994 |
| blk.15.ffn_down.weight | 3.8623 | 3.7969 | 3.7884 | 3.7956 |

The observed 3.79 to 3.86 bits already exceed that allowance before scales. Stronger dependency models might improve it. Full runs include the entire per-matrix frequency table. The independent check trained on blocks `0,32,64,...` and tested on `16,48,80,...`. The JSON records actual round trips and table costs.

## When decoding pays for itself

For sequential reads with fixed compute cost, `T_old = T_read + T_compute` and `T_new = 0.7 × T_read + T_decode + T_compute`. A 10 ms read therefore leaves less than 3 ms for decoding. The ideal read-bound speedup at zero decoding cost is about 1.43x. Overlap changes the threshold. If compression eliminates host transfers by fitting the model in VRAM, the benefit can be larger.

An inference experiment would need independent GPU streams that feed decoded tiles directly into matrix operations. Count workspace, tables and KV cache. This CPU prototype measures storage and decode time only.

## Validation and context

The test covered 176,160,768 weights. Streams include method IDs, probability tables, headers and 64-bit chunk offsets. Expanding chunks use raw storage with the header counted. Fifteen transforms and 15 complete files passed round trips, including zero data, random codes and rare extremes. The original archive includes C and Python sources, a Windows x64 DLL and measurements. Weight streams were created and checked in memory. This layer alone cannot determine savings on the other matrices or Q6_K tensors.

[DFloat11](https://proceedings.neurips.cc/paper_files/paper/2025/hash/8e8b4449c80879215ff2ee47b6dd01a6-Abstract-Conference.html) reports roughly 30% lossless BF16 savings with GPU decoding. [ZipNN](https://arxiv.org/abs/2411.05239) also exploits numerical fields. These results concern different input representations.
