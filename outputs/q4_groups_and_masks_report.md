# Repeated Q4 weights, hierarchical rules and sequential masks

December 27, 2026. This CPU study compared 55 rule/profile configurations, a hybrid selector and 16 sequential mask variants. At equal stream length, the earlier conditional rANS codec still won with 6.7747% savings on one complete Q4_K matrix. The search fell short of 30%.

The local Ollama Llama 3.1 8B Q4_K_M file had SHA256 `667b0c1932bc6ffc593ed1d03f895bf2dc8dc6df21db3042284a6f4416b06a29`. Codec tests used `blk.15.ffn_down.weight`, with 58,720,256 weights in 229,376 blocks, or 33,030,144 bytes (31.5 MiB). Each block holds 256 nibbles and 16 parameter bytes, totaling 144 bytes or 4.5 bits per weight. Measurements include parameters, dictionaries, probability tables, indexes, residuals, exceptions and headers.

## Equal numbers and equal codes

Two streaming bitsets (1 GiB total) counted 2,645,306 distinct FP32 bit patterns after reference dequantization of 8,030,261,312 parameters. Of these patterns, 2,350,178 occurred at least twice and 295,128 once. The source contains 6,498,025,472 Q4_K parameters, 1,531,969,536 Q6_K and 266,304 F32. The count distinguishes signed zeros and applies after quantization.

| Layer 15 matrix | Weights | Distinct dequantized values |
|---|---:|---:|
| ffn_gate | 58 720 256 | 1 381 481 |
| ffn_up | 58 720 256 | 1 126 772 |
| ffn_down | 58 720 256 | 1 113 767 |

In down, 995,492 values repeated and 118,275 occurred once. Zero led with 3,287 occurrences. The 32 most frequent values covered only 89,407 positions. Each local Q4 group has 16 codes, but scales and offsets vary. A direct fixed-width global dictionary would need 22 bits per index plus the dictionary itself.

## Sequential masks

Remove groups in descending frequency order. A zero marks a member, a one a remaining position. For `[A,B,A,C,B,A]`, the first mask is `010110`, leaving `[B,C,B]`. The B mask is `010`, implying the final C. Each mask carries position information. The sixteenth code needs no mask. Conditional rANS stores any remaining codes.

Raw, Zstandard and conditional binary rANS masks all include group order and necessary tables. Conditional coding uses each position's known quantization parameters.

| Masks for local Q4 codes | Total bytes | Savings vs Q4_K |
|---|---:|---:|
| Direct rANS control | 30 792 463 | 6.7747% |
| Raw, 1 group | 34 628 182 | -4.8381% |
| Raw, 4 groups | 42 815 556 | -29.6257% |
| Raw, 8 groups | 48 362 442 | -46.4191% |
| Raw, 15 groups | 50 736 575 | -53.6069% |
| Zstandard, 1 group | 31 313 596 | 5.1969% |
| Zstandard, 4 groups | 32 523 768 | 1.5331% |
| Zstandard, 8 groups | 33 455 514 | -1.2878% |
| Zstandard, 15 groups | 33 898 479 | -2.6289% |
| Conditional rANS, 1 group | 30 792 590 | 6.7743% |
| Conditional rANS, 4 groups | 30 792 543 | 6.7744% |
| Conditional rANS, 8 groups | 30 792 530 | 6.7745% |
| Conditional rANS, 15 groups | 30 792 560 | 6.7744% |

All 12 variants reconstructed every byte. Negative savings indicate growth. The best conditional mask took 30,792,530 bytes, 67 more than direct rANS. The same probability model conveys nearly equal information through binary decisions or direct symbols, with small differences from rounding and framing.

The numerical variant stores removed FP32 values and Zstandard masks. Values and local parameters recover the codes. Exact exceptions resolve ambiguity. The full matrix needed none, while zero-scale tests exercised that path.

| Most frequent numerical groups removed | Total bytes | Savings |
|---|---:|---:|
| 1 | 30 797 332 | 6.7599% |
| 4 | 30 810 985 | 6.7186% |
| 16 | 30 863 833 | 6.5586% |
| 32 | 30 932 894 | 6.3495% |

For all 1,113,767 numerical groups, the raw sequential masks would total 9,422,417,474,800 bits (about 1.18 TB). This is the calculated length for that ordering. No such file was created and compression can reduce it.

## More complex rules

The study tried 24 recursive pair schemes, 15 vector dictionaries with one or two residual levels, 12 group probability profiles and four profiles fitted on the entire matrix. The first three families used disjoint training, test and control samples before full runs. The last four include their complete learned tables.

| Method on complete down projection | Bytes | Savings |
|---|---:|---:|
| Recursive rules and Brotli | 32 175 660 | 2.5870% |
| Vector templates and exact residuals | 31 344 596 | 5.1031% |
| 3 profile bits per 128 weights and exact codes | 30 953 637 | 6.2867% |
| 3 profile bits per 1,024 weights and exact codes | 30 870 263 | 6.5391% |
| Direct rANS, one full matrix stream | 30 792 463 | 6.7747% |

A second dictionary reduced residuals but cost more in indexes and tables. Each of the three layer 15 matrices had 229,376 distinct Q4_K blocks. Almost all 65,536 four-code patterns occurred, making a 16-bit dictionary ID as expensive as the codes. Down contained 7,309,595 distinct eight-code patterns out of 7,340,032. Aligned patterns of 16 and 32 codes never repeated within a matrix. Other offsets and transforms were outside the survey.

The hybrid compared direct rANS, recursive rules, vector dictionaries, profiles and raw storage. After accounting for shared tables, all 56 fragments chose direct rANS. At 4,096 Q4 blocks per stream the total was 30,874,095 bytes (6.5275% savings). Encoding the full matrix in one stream raised savings to 6.7747% at the cost of independent access and parallelism.

## Validation and reproduction

All serialized variants restored every original Q4 byte. Another 64 checks covered real data, constants, all 16 symbols, zero scales, empty residuals, odd tails and repetition counts across chunks. Only the inventory covered the whole model. Inference speed and working VRAM require a separate integrated decoder.

Use the historical experiment archive for C sources, Windows DLLs, tests and environment versions. Set `MODEL` in `work/search_channel_groups.py`, create `outputs/` if needed and install Python, NumPy, SciPy, scikit-learn, gguf, zstandard and brotli. Build with `gcc -O3 -shared work/q4_rans.c -o work/q4_rans.dll` and likewise for `q4_grammar` and `q4_profile_fit`. Add `-mpopcnt` for `q4_value_set`.

Run the following in order from the archive root. Allow several minutes and several GiB of RAM. Use trusted experiment inputs only.

```powershell
python work/test_q4_groups_masks.py
python work/count_model_values.py
python work/q4_repeat_inventory.py
python work/q4_hierarchy_experiment.py
python work/q4_profile_groups.py
python work/q4_profile_advanced.py
python work/q4_hierarchy_hybrid.py
python work/q4_peeling_masks.py
```
