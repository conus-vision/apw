# Adaptive Packed Weights · Lecture notes

[Research film and transcript · 2:27](RESEARCH_UPDATE.md) · [Slides](../media/APW-comparison.pptx) · [PDF](../media/APW-comparison.pdf) · [Download the 16 results](../media/apw-comparison.csv)

> [!IMPORTANT]
> **Archive · v0.2 · 10:13. What changed after recording?**
>
> [v0.3](ITERATION_V03_CONTROLS.md) found a prefill bottleneck at small microbatches and much shorter math answers under the arithmetic profile. [v0.4](ITERATION_V04_IMATRIX_FA.md) tested importance-weighted FFN formats without T128 and enabled Flash Attention for Q8_0 KV.
>
> At `ctx=8192` the standalone GGUF used **5.159 GB** and mix850 **5.073 GB**. That saves **16.5% and 17.9%** against the matching Q8_0 baseline, or **32.5% and 33.6%** against the earlier F32 setup. The original video and transcript below retain their historical measurements.

**After v0.4** · [Research update in six slides](../media/APW-comparison.pptx) · [Full benchmark tables](COMPARISON.md)

The unmodified public BF16 file reached 50.4 tok/s at a peak of 17.346 GB. With the position factors aligned to Q4, the same weights reached 50.7 tok/s. Exact short answers rose from 199 to 201 out of 512. The BF16 rows keep the same Q8_0 cache as the main comparison.

The public IQ3_M file used 5.044 GB and returned 180 exact short answers versus 187 for APW GGUF. It led on multiple choice, 212 to 203. In the separate conversion test with the same Q4 source and cache, llama.cpp IQ3_M used 5.044 GB of GPU memory versus 5.159 GB for the standalone APW recipe. The two ran at 161.1 and 158.0 tok/s. APW scored four more answers on a 512-item choice test but lost more previously correct answers. The slides explain how to test specialization and what it would cost to load extra precision for one request.

[Watch the lecture](https://apw.conus.vision/#demo) · [Download MP4](https://raw.githubusercontent.com/conus-vision/apw/main/media/apw-studio.mp4) · [English captions](../media/apw.vtt) · [Studio guide](STUDIO.md)

First alpha by Volodymyr Moskvin, Conus Vision · [info@conus.vision](mailto:info@conus.vision). Experiments continue. Independent tests, feedback and collaboration are welcome.

## How we counted the weights

The [original census](../outputs/whole_model_value_counts.json) covered one Llama 3.1 8B Q4_K_M file. We decoded its 292 tensors using GGUF reference dequantization. Counts describe this checkpoint after quantization. They cannot recover the values from training. Positive and negative zero have different bit patterns.

| What we counted | Result |
|---|---:|
| Parameter positions | 8,030,261,312 |
| Distinct 32-bit patterns | 2,645,306 |
| Patterns seen at least twice | 2,350,178 |
| Patterns seen once | 295,128 |
| Occupied bins of nearby numbers | 28,462 |
| Bins containing at least two distinct patterns | 23,313 |

For the [second count](../outputs/whole_model_weight_bins.json) we grouped numbers sharing a sign, an exponent and the first ten fraction bits. The file contained no non-finite or subnormal values. Within a nonzero bin, the difference between any two numbers divided by the smaller absolute value is below 1/1,024, or 0.098%. This rule gives a reproducible count. Two close numbers can fall on opposite sides of a boundary. Replacing each bin by a single value would lose information.

Reproduce the count with Python 3.13, the [dependencies](../requirements.txt) and a local copy of the [matching checkpoint](REPRODUCIBILITY.md#if-you-have-the-source-archive). The [script](../tools/weight_bins.py) reads the GGUF in chunks and reserves a 4 GiB table.

```powershell
python tools/weight_bins.py "../models/Llama-3.1-8B-Instruct-Q4_K_M.gguf"
```

## What the dictionary would cost

Each position needs 22 bits to index a fixed-width dictionary because 2²¹ is below 2,645,306 and 2²² exceeds it. These are calculated payload sizes. Headers, alignment and runtime buffers are excluded.

| Representation | Bytes |
|---|---:|
| Hypothetical flat FP32 array | 32,121,045,248 |
| Dictionary alone, four bytes per distinct pattern | 10,581,224 |
| All 22-bit indices in their original order | 22,083,218,608 |
| Dictionary plus indices | 22,093,799,832 |
| Actual Q4_K_M GGUF file, including metadata | 4,920,738,944 |

This specific representation would reproduce the decoded FP32 array exactly, saving 31.22% relative to that array. It would take 4.49 times the size of the existing GGUF. Preserving the source GGUF bytes is a separate goal. The [whole-file lossless trials](../outputs/domain_lossy_compression_sizes.csv) saved up to 5.51% on the source file.

## Can a better ordering eliminate the map?

An arbitrary sort changes the computation. The six weights in the opening example are `[3, 1, 3, 2, 1, 3]`. With inputs `[1, 2, 3, 4, 5, 6]` their dot product is 45. Swapping just the first two weights changes it to 47.

A coordinated permutation can keep the original connections. In a feed-forward block, permute the rows of the gate and up matrices together. Apply the same index order to the columns of the down matrix. The outgoing weights now follow their corresponding activations. With a permutation matrix P, this gives `G′ = PG`, `U′ = PU` and `D′ = DP⁻¹`. The identity holds in exact arithmetic. Changing the accumulation order can affect floating-point rounding.

| Layer 15 channel order, direct rANS | Encoded bytes | Extra reduction |
|---|---:|---:|
| Original | 92,442,305 | — |
| Sort within groups of 32 | 92,441,699 | 606 B |
| Cluster and order blocks | 92,441,503 | 802 B |

All three matrices originally occupied 99,090,432 bytes in Q4_K. The [measured sizes](../outputs/mask_speed_and_permutation_report.md) include compression metadata. Keeping the coordinated order needs no runtime map. To restore the old order, one simple inverse map uses 14,336 two-byte indices, adding 28,672 bytes. The experiment did not measure the effect on full-model generation speed.

## Benchmarks and scope

- [Ideal sorting](../outputs/ideal_sorted_groups_report.md) omits position data. The 373.9× factor applies to one sorted FP16 array. The [PCIe experiment](../outputs/delta_ram_report.md) uses a separate indexed representation and times a single matrix operation.
- [Decoder rates and held-out answers](../outputs/group_mixed_quantization_report.md) use the corrected prompt protocol. The estimated [correlations](../outputs/group_domain_overlap.json) describe sensitivity to Q2 error. They do not establish which groups contain a particular fact.
- [Task profiles](../outputs/expert_compression_report.md) select an adapter and optional Q4 patches. [Architecture](ARCHITECTURE.md) explains how groups are decoded during generation. All layers still run.
- The [earlier runtime experiment](../outputs/llama_cpp_vram_report.md) measured the separate ANS pass. The [final benchmark](RESULTS.md) compares Fast, Exact and Budget 3. Its 64-question tests differ from the earlier 32-question holdout.
- [Current research goals](ROADMAP.md) include reducing latency and checking performance on fresh workloads.

## English transcript

### [00:00](https://apw.conus.vision/?t=0#demo) · Eight billion positions, how many values?

In one eight billion parameter model, we found fewer than three million distinct values. If you wrote each value down once, the list would occupy about 10.6 megabytes. So what takes up the other five gigabytes?

Take this row of six weights. Now swap the first two. Our list of values hasn't changed. Those two weights now multiply different inputs. To preserve the calculation, we have to know which value belongs at every position. That tension between storing a value and finding it again led to APW. The initials stand for Adaptive Packed Weights.

### [00:36](https://apw.conus.vision/?t=36#demo) · Equal weights and nearby values

We counted all 292 tensors in one Llama 3.1 8B checkpoint. It had already been quantized. We decoded each weight to a 32-bit number and compared the actual bits. Of the 2.65 million distinct patterns, 2.35 million appeared more than once. The rest appeared just once.

What if we group values that are almost equal? Here's one precise definition. Keep the sign, the exponent, and the first ten fraction bits. Within each group, nonzero values differ by less than one tenth of one percent. That gives us 28,462 occupied groups. But keeping only one number per group would change some of the weights.

For exact recovery, we'd also have to store the differences.

### [01:23](https://apw.conus.vision/?t=83#demo) · What lossless compression could save

Let's price an exact dictionary. Start with a hypothetical array of 32-bit weights. It would take just over 32 gigabytes. The dictionary takes very little space. But to choose between 2.65 million entries, each position needs a 22-bit index if all indices are the same width. Pack those indices together, add the dictionary, and we're down to 22.09 gigabytes. That's a theoretical saving of 31.2 percent. Every decoded weight stays identical.

Now put the actual checkpoint beside it. It's already under five gigabytes. Small blocks share a scale and use short local codes. Switching to that global dictionary would make the file about four and a half times larger.

### [02:09](https://apw.conus.vision/?t=129#demo) · Where the apparent 374-fold saving went

We can see the cost of order directly in a single attention matrix. After expanding it to half precision, we had nearly seventeen million positions, but only 24,781 distinct values. Sort them. Now each run needs just a value and a count. Thirty-two mebibytes collapse to less than a tenth of one.

That's a factor of 374. We recovered the sorted numbers exactly, but the connections are missing. One simple way to restore them uses a 24-bit address for each position. The map alone takes 48 mebibytes. We tried moving a position map to system memory in a separate experiment. The GPU had to read it across the bus.

One matrix operation went from 79 microseconds to just over a millisecond. Almost thirteen times slower.

### [03:00](https://apw.conus.vision/?t=180#demo) · Reordering weights without rewiring the model

There's a way around that map. Instead of moving one weight, move a whole hidden channel, including all its connections. Watch channels A and C. Swap their rows in both input matrices, called gate and up. Now swap the corresponding columns in the output matrix, called down. Each signal still meets its own outgoing weights.

In exact arithmetic, the result is unchanged. We can store this order permanently, with no extra lookup during inference. The catch is that one order has to work for every row. Neighbors in one row can be far apart in the next. We tested this on three matrices in layer fifteen, using the same lossless codec each time.

Sorting in small groups saved another 606 bytes. Clustering and reordering blocks saved 802. That's 802 bytes out of more than 92 million. An optional map to undo the change would cost over 28 thousand bytes. The trick works mathematically, but the saving was tiny. We didn't benchmark generation speed for this experiment.

### [04:04](https://apw.conus.vision/?t=244#demo) · The price of exact decoding

Could a mask do better? Mark the positions of a frequent value with zeros, then encode the remaining values. On one feed-forward matrix, a direct entropy decoder took about half a second on the CPU. With 32 masks for repeated numbers, decoding took over three seconds and the file was slightly larger.

Across the complete checkpoint, ordinary compression saved just under two percent. Rearranging bytes by significance brought that to four percent. The best of these three, contextual rANS, saved about five and a half percent. Every byte came back. On the tested four-bit data, that last decoder delivered about a ninth of the throughput of the first. And those are CPU decoding rates. We still need to measure generation.

### [04:51](https://apw.conus.vision/?t=291#demo) · Can we choose where quality drops?

So far we've insisted on preserving every weight. Now suppose you use the model mainly for Python and arithmetic. Would you accept weaker factual recall if your calculations and code stayed reliable? We allowed the factual score to fall by 25 percentage points. For code and arithmetic, even one previously correct answer turning wrong would fail the test.

We sampled over 327,000 groups and ranked them by how much error we expected from rounding, separately for each task. If different subjects depended on disjoint groups, we might find a clean place to cut. Instead, the rankings tracked each other closely. Even code and factual recall had a rank correlation of about 0.89.

That makes it hard to steer losses into just one subject. Let's see what actually happened.

### [05:42](https://apw.conus.vision/?t=342#demo) · A different precision for each group

We split eighty feed-forward matrices into more than eighteen million groups of 256 weights. Each group could keep its original four-bit format, drop to three or two bits, or use only three possible levels within each half. On 48 prompts, we measured how strongly each input was used. We then gave more bits to groups where rounding was likely to hurt either protected task.

Here's the result on 32 held-out questions per subject. Look at the last column. It counts previously correct answers lost across the two protected tasks. Uniform two-bit compression saved about 28 percent in storage and lost 25 protected answers. The task-aware plan saved almost 30 percent and lost eighteen. Arithmetic improved overall, but the Python score fell from 22 to six.

Factual recall barely changed. The damage landed in the very skill we wanted to protect. Even the milder plan lost eight answers. All of these figures describe stored files. We hadn't solved the runtime problem yet.

### [06:47](https://apw.conus.vision/?t=407#demo) · Dynamic unpacking by task

That failure led to a different question. Could we keep one packed model on the graphics card and change how it runs for each request? For Python, we used a small correction called an adapter, trained on examples of code and arithmetic. For arithmetic, we switched to a different adapter and restored eight selected ranges of weights to their original four-bit precision.

Both corrections stay on the GPU. A manual choice or a simple keyword rule selects the profile before generation. Watch one group move through the calculation. Two bits identify its format. An index points to the packed data. As each token is generated, the GPU decodes the values inside the multiplication kernel. The full expanded model never needs to sit in memory.

The task selects the corrections. Every dense layer still runs. Switching profiles also clears the conversation cache.

### [07:42](https://apw.conus.vision/?t=462#demo) · Decoding inside the kernel

We tested a way to compress those packets even further. It required a separate decoding pass. On an earlier build, that freed about 31 more megabytes. Generation fell from about 125 tokens per second to 31. Three quarters of the speed, gone. So we kept unpacking and multiplication together.

Our goal is thirty percent less working memory at about 125 tokens per second. We also want the packed calculation to match the expanded reference and preserve every protected answer.

### [08:15](https://apw.conus.vision/?t=495#demo) · What the final modes delivered

These runs used one RTX 4090, six short requests per mode, and a context of 512 tokens. The original used 5.536 gigabytes. Fast brought that down to 4.465, saving just over nineteen percent. Generation slowed by about six percent. The first token took 74 milliseconds, up from 23.

Exact used the same memory, at about 93 tokens per second. Its job is to check the arithmetic. On seven prompts, all 128 output tokens matched a reference that expanded the same mixed weights. That's a check on the decoder. The weights had already changed. Budget 3 cut another 33 matrices from six bits to three. It met both the memory and speed targets.

But look at the answers. These are separate tests, with 64 short questions per subject. The adapters trained on similar tasks. Fast improved the Python total from forty to fifty-one. Fourteen answers became correct, while three went the other way. Budget 3 lost five original Python answers and seven arithmetic answers. None of the modes met all of these goals.

### [09:28](https://apw.conus.vision/?t=568#demo) · What we kept and what comes next

So where did we land? We kept Fast for everyday generation on this machine and Exact to check the implementation. Budget 3 remains an experiment. Context length changes the result. With 8,192 tokens allocated, the memory saving fell to fourteen percent as the cache grew. The next experiments will keep more precision in the most sensitive groups, test fresh questions, and measure the cost of longer conversations separately.

The question for a new task is simple. Which answers must survive, and how much memory can we recover before the first one breaks?
