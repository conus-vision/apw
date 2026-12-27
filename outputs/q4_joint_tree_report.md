# Joint matrix coding, group trees and parallel Q4 decoding

December 27, 2026. On Llama 3.1 8B Q4_K_M, sharing probability tables by distribution gave a small size improvement. Predicting one matrix from another failed to improve the previous codec. Independent tiles sped up CPU decoding.

## Shared statistics

All 193 Q4_K tensors contain 6,498,025,472 weights in 3,655,139,328 bytes. The denominator excludes Q6_K, F32 and GGUF metadata.

| Coding tables | Measured bytes | Q4_K savings |
|---|---:|---:|
| One per matrix (193) | 3 410 220 452 | 6.700671% |
| Shared by eight matrix types | 3 409 788 773 | 6.712482% |
| Tree with six statistical groups | 3 408 776 652 | 6.740172% |

The tree saved 1,443,800 bytes against separate tables, or 0.039501% of the original Q4 portion. All three schemes used at most 65,536 Q4_K blocks per stream. Each fragment passed byte-for-byte decoding. Totals include serialized headers, indexes, probability models and matrix assignments. No multi-gigabyte concatenation was written to disk.

Histograms covered every weight. Three hierarchies used average, complete and Ward linkage. At each node a dynamic program compared one shared distribution against the best child costs, including 8,192 bytes per table and predicted lengths at stored integer probabilities. This optimizes the cut within a particular tree and estimate. The actual codec then tested the chosen cut. Decoding needs only shared tables and group IDs.

## Cross-matrix predictions

Eight gate/up matrices from layers 4, 5, 14 and 15 formed a five-axis array of layer, matrix family, Q4 block, subgroup and position. The 36 layouts combined six axis orders, raw/centered/interlayer difference codes and Zstandard or Brotli. Four predictors used local Q4 metadata alone or added the preceding family, layer or both. Selection used 4,096 common block positions per matrix, then a disjoint control. Finalists ran on all 264,241,152 bytes including learned table costs.

| Method on eight complete matrices | Bytes | Savings |
|---|---:|---:|
| Previous independent codec | 246 566 344 | 6.6889% |
| Multidimensional scan with Brotli | 248 889 767 | 5.8096% |
| Shared distribution without cross-matrix prediction | 246 853 391 | 6.5803% |
| Cross-matrix prediction | 246 961 340 | 6.5394% |

Axis reordering preserves the original bytes and network computation. Prediction uses only decoded predecessors, complicating random access. In a synthetic control, copying two real matrices across four layers reduced a stream from 4,095,953 to 1,316,366 bytes with interlayer prediction. The original model lacked that artificial repetition.

## Trees of values

A balanced tree and a Huffman tree grouped 16 local Q4 codes. Each internal mask records left/right membership only for positions reaching that node. Raw masks, Zstandard and conditional binary rANS include quantization metadata, tree descriptions and tables.

| Tree | Masks | Savings | Mean decisions/weight | CPU decode, s |
|---|---|---:|---:|---:|
| balanced | raw | 2.0968% | 4.0000 | 2.0117 |
| balanced | zstd15 | 4.6860% | 4.0000 | 2.0534 |
| balanced | conditional_rans | 6.7743% | 4.0000 | 3.5658 |
| huffman | raw | 4.3130% | 3.9003 | 1.9213 |
| huffman | zstd15 | 4.8312% | 3.9003 | 1.8891 |
| huffman | conditional_rans | 6.7743% | 3.9003 | 3.3950 |

The down projection contains 33,030,144 bytes and 58,720,256 weights. Trees shorten sequential lookup, but each position still needs its path. The existing scales and offsets limit a position to 16 codes. With the same probability model, binary decisions carry roughly the same information as direct symbols.

## Independently addressable tiles

Each tile has an offset and independent stream. CPU threads share decoding tables built once. Measurements include allocations, pool startup and full Q4 byte reconstruction, excluding disk and PCIe. Values are medians of three warm runs without concurrent research jobs.

| Q4 blocks/tile | CPU threads | Savings | Decode, s |
|---:|---:|---:|---:|
| 229376 | 1 | 6.7730% | 0.4893 |
| 1024 | 1 | 5.9371% | 0.4918 |
| 1024 | 4 | 5.9371% | 0.2147 |
| 1024 | 8 | 5.9371% | 0.2579 |
| 4096 | 1 | 6.5260% | 0.4903 |
| 4096 | 4 | 6.5260% | 0.1871 |
| 4096 | 8 | 6.5260% | 0.2009 |
| 16384 | 1 | 6.4518% | 0.5366 |
| 16384 | 4 | 6.4518% | 0.2063 |
| 16384 | 8 | 6.4518% | 0.1885 |

Four threads with 4,096 blocks of 256 weights per tile took 0.1871 s against 0.4893 s for one complete stream using the same distribution, a 2.62x CPU speedup at 6.5260% savings. The next test should weigh tile overhead against parallelism and fuse GPU tile decoding with multiplication.

[ZipServ](https://arxiv.org/html/2603.17435v1) combines BF16 masks and GEMM. [DFloat11](https://arxiv.org/html/2504.11651v1) uses a specialized BF16 GPU decoder. [Tiled ANS research](https://arxiv.org/html/2606.15789v1) discusses addressable tiles across formats. The local conditional code length of about 3.79 bits per four-bit index applies only to the tested distributions.

## Checks and reproduction

All real streams round-tripped exactly. Additional tests covered 44 array shapes and causal cases and 18 tree cases including constant codes. The matrix tree merged four identical distributions and kept four distinct ones separate.

Set `MODEL` in `work/search_channel_groups.py`. Run `q4_global_statistics.py`, `q4_matrix_tree.py`, `q4_global_streams.py` and `q4_global_streams.py --tree` in order. Use `q4_joint_experiment.py` for the joint search. Time `q4_group_tree.py` and `q4_parallel_tiles.py` separately. Tests are in `test_q4_joint.py` and `test_q4_trees.py`. Build C modules with GCC `-O3 -shared`. See `outputs/q4_groups_masks_environment.json` for versions. The historical archive contains Python/C sources, Windows DLLs, aggregate tables and results without full weights.
