# Which answers survive compression? APW vs. IQ3_M on Llama 3.1 8B

[Watch the film · 2:27](https://raw.githubusercontent.com/conus-vision/apw/main/media/apw-comparison.mp4) · [Captions](../media/apw-comparison.vtt) · [Slides](../media/APW-comparison.pptx) · [PDF](../media/APW-comparison.pdf) · [CSV](../media/apw-comparison.csv)

Volodymyr Moskvin · Conus Vision · info@conus.vision

## How to read the result

Q4_K_M is the already quantized input to APW. The measured comparison starts with a separate public BF16 download. All three models in the film’s short-answer comparison used Q8_0 KV and Flash Attention. Each question required an exact integer or name within six tokens. “Kept” counts questions both models answered correctly. Counts refer to this test set, not to a percentage of knowledge retained.

| Short replies | Q4_K_M | Public IQ3_M | APW GGUF | APW minus public IQ3_M |
|---|---:|---:|---:|---:|
| SQL | 47 | 44 | 39 | -5 |
| Python | 20 | 18 | 21 | +3 |
| Arithmetic | 61 | 60 | 54 | -6 |
| Ordering | 68 | 58 | 73 | +15 |
| All subjects | 196 | 180 | 187 | +7 |

[All 16 builds](COMPARISON.md) · [Question set](../outputs/apw_compare_questions.json) · [Per-question results](../outputs/apw_compare_results.json) · [Reproduce the comparison](REPRODUCIBILITY.md) · [v0.2 lecture on repeated weights and permutations](LECTURE.md)

# Transcript

## 00:00  The hidden cost of nine answers

The original Q4 model got 196 questions right. After compression, it got 187 right. Did we lose just nine answers? Look at the same questions, one by one. Only 150 stayed correct. We lost 46 answers and gained 37 on different questions. For a team that depends on one of those 46, the total hides an important failure.

## 00:25  Where the savings come from

APW stands for Adaptive Packed Weights. Here we tested Llama 3.1, eight billion parameters, on one RTX 4090. The high-precision model used about 17.35 gigabytes of GPU memory. Most of the saving came from the first step down to Q4. That left 6.18 gigabytes. Our single-file recipe went further, to 5.16. The cache settings stayed the same.

## 00:53  What fits near five gigabytes

We used five calibration texts to estimate where rounding would cost the most. We lowered precision in 80 feed-forward matrices and 33 other tensors. The result produced 158 tokens a second. The public IQ3_M file reached about 160. It also used 115 megabytes less memory. So what did APW buy us?

## 01:17  When the ranking flips

We asked the same 512 questions twice. First, the model had to choose a letter. The public model led by nine. But the Q4 control kept choosing A, even when the key was balanced. So we took away the choices and asked for an integer or a name. Now APW led by seven. The answer format changed the ranking.

## 01:39  Where APW gained and lost

The advantage came from ordering tasks, like working out who finished first in a race. There, APW gained 15. Across the other three subjects combined, it trailed by eight. These questions reuse templates. For a database assistant, the next test is to run queries against unseen tables.

## 01:59  Which weights deserve more precision?

Could we protect the weights that matter for those queries, without raising the memory limit? One experiment would store corrections separately and load them before a request. Switching tasks may also mean rebuilding the cache. We need to measure that delay. This is still a first alpha. If a smaller model broke a task you rely on, we would like to test that example.

Adaptive Packed Weights (APW) is a first alpha. These questions reuse templates across four subjects. Task-specific calibration and loading corrections on demand are proposed experiments. We welcome testers, examples of failed tasks and research collaborators.
