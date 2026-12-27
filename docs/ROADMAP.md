# Research roadmap

The goal is to save about 30% of working VRAM relative to Q4_K_M while generating about 125 tokens/s and preserving performance on programming and mathematics. [The current measurements](RESULTS.md) show where each configuration falls short.

## Speed up exact decoding

Reproduce the final benchmark before optimizing. Profile memory traffic, occupancy, register use, spills and time per tensor. Measure the T128 and Q2/Q3/Q4 paths separately, then the arithmetic patches, remaining Q6 matrices, LoRA and attention.

Try changing rows per CUDA block, vector loads and format-specific templates. Test layouts for `half2`, reduce register pressure and fuse neighboring operations while preserving arithmetic order. Changes to fused multiply-add or reduction order need their own mode and accuracy criteria. A Tensor Core implementation would need an independent equivalence check.

Compare full logits at every step under teacher forcing. Record maximum absolute error, ULP distance, KL divergence and the gap between the top two logits. Freeze the test set before tuning. Include 1k, 2k, 4k and 8k prompts, code completion, executable Python tests, structured tables and long answers.

## Reduce memory without changing the mixed weights

Trace peak VRAM continuously during loading, prefill, decode, profile changes and release. Measure prefill workspace and allocator reservations. Test flash attention and lower-precision KV caches separately against matching baselines so their savings stay distinct from weight compression.

Try independent entropy streams of bounded length inside the compute kernel. Compare coding one, two or four values at a time, bit planes, lookup tables, escape streams and limited random access. Select a format per tensor using measured bytes and latency, including all tables and indexes. Compare against native `fast` and `exact`.

Contextual rANS produced the smallest complete archive tested so far. Its GPU decoding cost remains a separate question. [ZipServ and MINE](SOURCES.md) suggest experiments with stage-specific decoding and per-tensor tuning. Their reported figures refer to other formats and hardware.

## Test a 30% budget with explicit quality limits

Uniform Q6 to Q3 conversion caused regressions. Measure sensitivity by group in the remaining Q6 tensors. Test protecting the output head and sensitive attention and FFN groups, mixing Q3/Q4/Q6 under a common budget, adding small Q4/Q6 residual streams and using profile-specific patches.

[APW Studio](STUDIO.md) offers 57 domains and tests a single candidate against a shared loss limit applied to each selected domain. Extend it with independent limits, larger evaluation sets and a search across multiple candidates. Include measured speed and memory targets and report when none qualifies.

Train LoRA adapters or use distillation on separate data. Score both average accuracy and a stricter requirement that preserves every previously correct protected answer. Never use the expected answer to select the profile. Test more diverse programming and mathematics tasks alongside factual recall, language and instruction following.

## Evaluate routing and caching

Compare explicit profile selection with a trained router. Test mixed tasks and measure the cost of choosing the wrong profile. Each generated token uses every layer in this dense model. A small least-recently-used cache of decoded layers can evict its entire working set every pass.

A separate mixture-of-experts experiment could store infrequently activated experts at lower precision. It would require a different model and measurements of routing metadata, cache misses and worst-case latency.

## Improve portability and reporting

Test Linux, additional CUDA architectures and multiple checkpoints. Control batch size and sequence count, make profile state thread-safe and design a server API. The current prefill and decode controls depend on a custom runner. Standard `llama-server` integration remains open.

For each experiment, record the commit or patch hash, weight hashes, settings, raw samples and reasons for rejecting variants. Keep the baseline and reference explicit even for negative results. Before publication, the owner needs to choose a license for the new code and review the terms for model artifacts.
