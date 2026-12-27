# Group constants and residuals after an ideal sort

December 27, 2026. This size experiment assigns zero cost to the original order. The decoder recovers every bit of the sorted array. Without the original connections the array cannot run as a model. A direct map of 24-bit positions alone would occupy 48 MiB for the main matrix. That is one simple implementation, far from a proven lower bound.

## Encoding

For each group, write `wᵢ = A + 2ˢ qᵢ` with an FP16 base and nonnegative integer residuals. Exact numerical differences determine the shared step. The bitstream packs residuals across group boundaries. Sizes include all metadata and guard bytes. Random access would need an index or a prefix-length search.

- Fixed groups use a two-byte base, a one-byte exponent and a one-byte residual width, plus a 20-byte header and eight guard bytes per stream. In units of 2⁻²⁴, the step is the largest power of two dividing every difference. Exponent 255 marks groups containing negative zero and preserves their raw 16-bit values.
- Adaptive groups use a two-byte base, four-byte length and one-byte width, with a 16-byte header and eight guard bytes. Each group stays within one FP16 sign and exponent so the base implies the step. Dynamic programming minimizes size over equal-value run boundaries for this format.
- Constant runs store an FP16 value and a ULEB128 repetition count per run with a 16-byte header. All residuals are zero.

## Llama attention matrix

`blk.15.attn_q.weight` contains 4,096 by 4,096 weights, or 16,777,216 values and 32 MiB in FP16. Expanding local Q4_K and rounding to FP16 favors repetition. The result contains 24,781 distinct values with a median of 268 occurrences each.

| Weights per fixed group | Groups | Size, MiB | Bits/weight | Savings vs FP16 |
| --- | --- | --- | --- | --- |
| 16 | 1048576 | 4.0432 | 2.0216 | 7.91× |
| 32 | 524288 | 2.0875 | 1.0437 | 15.33× |
| 64 | 262144 | 1.1720 | 0.5860 | 27.30× |
| 128 | 131072 | 0.8282 | 0.4141 | 38.64× |
| 256 | 65536 | 0.8548 | 0.4274 | 37.44× |
| 512 | 32768 | 1.2066 | 0.6033 | 26.52× |
| 1024 | 16384 | 1.9472 | 0.9736 | 16.43× |
| 2048 | 8192 | 3.1931 | 1.5966 | 10.02× |
| 4096 | 4096 | 4.8374 | 2.4187 | 6.62× |
| 8192 | 2048 | 6.6231 | 3.3115 | 4.83× |
| 16384 | 1024 | 8.5039 | 4.2520 | 3.76× |
| 65536 | 256 | 12.5088 | 6.2544 | 2.56× |

| Variant | Groups | KiB | MiB | Savings vs FP16 |
| --- | --- | --- | --- | --- |
| Best fixed group | 131072 | 848.04 | 0.82817 | 38.6× |
| Adaptive base and residuals | 21487 | 156.48 | 0.15281 | 209.4× |
| Constant and repeat count | 24781 | 87.65 | 0.08559 | 373.9× |

In the adaptive format, 99.68% of weights belong to groups with zero residuals. Long runs of equal values account for most savings. The native tensor occupies 9 MiB and retains its connections. This experiment cannot recover the pre-quantization checkpoint.

## Other inputs

| Data | FP16, MiB | Distinct values | Fixed groups | Adaptive groups | Constant runs |
| --- | --- | --- | --- | --- | --- |
| Llama Q4_K-derived FP16, full attention matrix | 32.000 | 24781 | 38.6× | 209.4× | 373.9× |
| MiniLM original FP32 checkpoint rounded to FP16 | 3.375 | 25751 | 14.3× | 27.7× | 42.8× |
| Synthetic Gaussian FP16 control | 2.000 | 21716 | 11.9× | 20.0× | 30.7× |

MiniLM came from local unquantized FP32 safetensors rounded to FP16. Gaussian is synthetic. FP16 alone permits repeats even without source quantization. Exactness applies to the FP16 inputs and ratios depend on size and distribution.

## Restricting the sort

This control sorts within each region and uses a single base per region, still omitting the map. A region could support more than one group.

| Region/group size | Size, MiB | Bits/weight | Savings |
| --- | --- | --- | --- |
| 32 | 34.181 | 17.091 | 0.94× |
| 128 | 36.032 | 18.016 | 0.89× |
| 1024 | 39.743 | 19.872 | 0.81× |
| 4096 | 41.755 | 20.878 | 0.77× |
| 65536 | 43.860 | 21.930 | 0.73× |

The best fixed, adaptive and run formats each passed byte serialization and bitwise decoding on all three arrays. The dynamic program agreed with exhaustive searches on 80 small random cases. Tests covered finite arrays, both zeros, subnormals and maximum finite FP16 values. NaNs and infinities are outside this test. No coordinated neuron permutation, GPU memory measurement, lookup benchmark or inference timing took place.

## Reproduction

Use NumPy and safetensors. To create `work/llama_q_fp16_bits.npy`, install gguf and run `work/analyze_weights.py` with a local model path first. The source package includes code and JSON/CSV results without the weights.

```powershell
python work/ideal_sorted_groups.py
```
