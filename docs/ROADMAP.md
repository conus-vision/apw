# Research roadmap

The original target was about 30% lower working VRAM at about 125 tok/s while retaining useful answers. [v0.4](ITERATION_V04_IMATRIX_FA.md) passed those memory and speed thresholds only against the historical F32 setup at 8,192 tokens. The standalone GGUF and mix850 saved 32.5% and 33.6% against that setup. With Q8_0 KV held fixed, they saved 16.5% and 17.9%. Both lost answers.

## Where APW could help

The clearest use case is a fixed workload with explicit failure costs. A support team might accept less reliable trivia if its model still produces valid SQL on private schemas. A smaller generic quantization wins if it already meets the same limits. The [comparison](COMPARISON.md) separates off-the-shelf options from controlled conversions. Use its numbers to choose baselines, then evaluate on the actual workload.

### Specialization by task

1. Reserve unseen databases, functions and prompt families before calibration. Mark critical cases in advance. Start with at least 500 independently sourced tasks, including mixed instructions and out-of-domain checks. Varying numbers in a few templates does not meet that goal.
2. Build a general profile, SQL-first profile and Python-first profile at the same measured peak. Give each method the same calibration examples, task weights and byte allowance. Compare the best standard GGUF with APW groups. Disable adapters first.
3. Run SQL against read-only fixtures and Python in an isolated test harness. Check query results, edge cases and formatting. Report which previously correct tasks fail, by domain, alongside gains. Set a maximum loss for each domain and require zero losses on the designated critical set.
4. Reject a profile if the gain vanishes on unseen schemas or if general skills fall below their floor. Estimate uncertainty across independent task families and repeat on another checkpoint.

There is a reason to expect modest gains. [Error rankings](../outputs/group_domain_overlap.json) for programming, arithmetic and general knowledge correlated at 0.89 to 0.91 across 327,680 sampled groups. Most sensitive groups may be shared. A domain choice adjusts the cost of errors. It cannot locate a database of facts inside the model.

### Dynamic precision recovery

A future runtime could keep one compact model on the GPU and store corrections for selected groups in host memory. Start with explicit profile selection. A profile chosen before the prompt runs tells the backend which pages to copy. Keep those pages resident throughout generation. Rebuild the KV cache for a changed profile whenever its stored activations depend on the old weights.

[The proposed mechanism](ARCHITECTURE.md#dynamic-precision-recovery) differs from unpacking a fixed representation. The v0.2 prototype kept both adapters and eight correction ranges resident. The current benchmark uses no adapter. No on-demand speedup has been measured.

| Experiment | Hold fixed | Reject the idea if |
|---|---|---|
| No corrections vs always resident vs on demand | Same base and eligible corrections | Indexes, cache or transfers erase the memory benefit. |
| Explicit profile vs automatic routing | Same prompts without answer keys | Wrong routes lose the gains from explicit profiles. |
| Cold start, warm start and rapid switches | Same request sequence | Tail latency exceeds the service budget or a stale KV cache changes results. |

### Next engineering decisions

- First remove duplicated feed-forward tensors from the mix850 distribution. The arithmetic estimate is 4,525,778,048 + 1,792,224,256 − 2,642,411,520 = 3,675,590,784 bytes before new metadata. The runnable pair still needs 6,318,002,304 bytes. Verify a replacement loader with fresh logits and byte accounting.
- Test a portable file under 3.7 GB and a peak below 5.0 GB at the same 8,192-token capacity. Aim for at least 155 tok/s, with separately budgeted first-token latency. Treat these as trial targets. A legacy KL target of 0.15 only applies to the original 128-token passage and Q4 F32 KV reference. Use the new multi-window baseline for new comparisons.
- Match peak VRAM directly, then vary one factor at a time. Test starting from higher precision, protecting the output head, changing the microbatch, restoring selected groups and adding an adapter. Include additional runtimes such as [EXL2](https://github.com/turboderp-org/exllamav2) only with a compatible GPU stack and a shared protocol.
- Prefer the simplest qualifying GGUF. Retain a custom runtime only for a repeatable advantage in memory, quality or latency at the same constraints.

## Secondary work on historical exact decoding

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
