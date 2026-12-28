"""Independent APW v0.3 evaluation suite.

Contains:
- 16 executable Python programming tasks checked via isolated subprocess unit tests.
- 16 non-template multi-step math & word problems.
- 16 general knowledge, SQL, reading comprehension & instruction-following checks.
- Diverse non-repetitive long prompts (~512, ~1024, ~2048 tokens) for teacher-forcing & prefill tests.

Deliberately distinct from the 128 synthetic templates in expert_switch_dataset.json
and the 96 items in group_quant_questions.json.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
import textwrap
from pathlib import Path

PYTHON_TASKS = [
    {
        "id": "py_01_merge_intervals",
        "prompt": "Write a Python function `merge_intervals(intervals)` that takes a list of `[start, end]` integer pairs and returns a sorted list of merged non-overlapping intervals (touching intervals like `[1,3]` and `[3,5]` should merge). Return only Python code inside a ```python block.",
        "tests": """
assert merge_intervals([]) == []
assert merge_intervals([[5,7],[1,3],[2,6],[8,10]]) == [[1,7],[8,10]]
assert merge_intervals([[1,4],[4,5]]) == [[1,5]]
assert merge_intervals([[1,10],[2,3],[4,5]]) == [[1,10]]
assert merge_intervals([[3,4]]) == [[3,4]]
""",
    },
    {
        "id": "py_02_dedupe_order",
        "prompt": "Write a Python function `dedupe_keep_order(items)` that removes duplicate values from a list while preserving first-seen order. Handle unhashable items such as dicts or lists too. Return only Python code inside a ```python block.",
        "tests": """
assert dedupe_keep_order([]) == []
assert dedupe_keep_order([3,1,2,1,3,4]) == [3,1,2,4]
assert dedupe_keep_order([{"a":1},{"b":2},{"a":1}]) == [{"a":1},{"b":2}]
assert dedupe_keep_order([[1,2],[3],[1,2]]) == [[1,2],[3]]
""",
    },
    {
        "id": "py_03_valid_brackets",
        "prompt": "Write a Python function `is_balanced(s)` that returns True if brackets `()`, `[]`, `{}` in string `s` are properly balanced and nested, ignoring other characters. Return only Python code inside a ```python block.",
        "tests": """
assert is_balanced("") is True
assert is_balanced("a+(b*[c-{d}])") is True
assert is_balanced("([)]") is False
assert is_balanced("(((") is False
assert is_balanced("}") is False
assert is_balanced("{[()]}") is True
""",
    },
    {
        "id": "py_04_eval_rpn",
        "prompt": "Write a Python function `eval_rpn(tokens)` that evaluates a Reverse Polish Notation list of strings supporting `+`, `-`, `*`, and `/` (integer division truncating toward zero, e.g. `-3 / 2 -> -1`). Return only Python code inside a ```python block.",
        "tests": """
assert eval_rpn(["2","1","+","3","*"]) == 9
assert eval_rpn(["4","13","5","/","+"]) == 6
assert eval_rpn(["10","6","9","3","+","-11","*","/","*","17","+","5","+"]) == 22
assert eval_rpn(["-3","2","/"]) == -1
""",
    },
    {
        "id": "py_05_rle_roundtrip",
        "prompt": "Write Python functions `rle_encode(s)` and `rle_decode(t)` where `rle_encode` returns a list of `(char, count)` tuples for consecutive runs in string `s`, and `rle_decode` reconstructs the string. Return only Python code inside a ```python block.",
        "tests": """
assert rle_encode("") == []
assert rle_encode("aaabbcdddd") == [("a",3),("b",2),("c",1),("d",4)]
assert rle_decode([("x",2),("y",5)]) == "xxyyyyy"
assert rle_decode(rle_encode("aabbba")) == "aabbba"
""",
    },
    {
        "id": "py_06_transpose",
        "prompt": "Write a Python function `transpose(matrix)` that returns the transpose of a 2D list of lists (return `[]` for an empty matrix). Return only Python code inside a ```python block.",
        "tests": """
assert transpose([]) == []
assert transpose([[1,2,3],[4,5,6]]) == [[1,4],[2,5],[3,6]]
assert transpose([[7]]) == [[7]]
assert transpose([[1],[2],[3]]) == [[1,2,3]]
""",
    },
    {
        "id": "py_07_search_insert",
        "prompt": "Write a Python function `search_insert(nums, target)` using binary search (do not import bisect) that returns the index of `target` in sorted list `nums`, or the index where it should be inserted to keep order. Return only Python code inside a ```python block.",
        "tests": """
assert search_insert([], 5) == 0
assert search_insert([1,3,5,6], 5) == 2
assert search_insert([1,3,5,6], 2) == 1
assert search_insert([1,3,5,6], 7) == 4
assert search_insert([1,3,5,6], 0) == 0
""",
    },
    {
        "id": "py_08_group_anagrams",
        "prompt": "Write a Python function `group_anagrams(words)` that groups strings that are anagrams of each other, returning a list of lists. Case-sensitive. Return only Python code inside a ```python block.",
        "tests": """
def norm(gs): return sorted([sorted(g) for g in gs])
assert norm(group_anagrams([])) == []
assert norm(group_anagrams(["eat","tea","tan","ate","nat","bat"])) == norm([["eat","tea","ate"],["tan","nat"],["bat"]])
assert norm(group_anagrams(["a"])) == [["a"]]
""",
    },
    {
        "id": "py_09_flatten_dict",
        "prompt": "Write a Python function `flatten_dict(d, sep='.')` that flattens nested dictionaries into a single-level dict joining keys with `sep`. Keep non-dict values (including empty dicts as `{}`). Return only Python code inside a ```python block.",
        "tests": """
assert flatten_dict({}) == {}
assert flatten_dict({"a":1,"b":{"c":2,"d":{"e":3}}}) == {"a":1,"b.c":2,"b.d.e":3}
assert flatten_dict({"a":{"b":{}}}, sep="/") == {"a/b":{}}
assert flatten_dict({"x":[1,2]}) == {"x":[1,2]}
""",
    },
    {
        "id": "py_10_compare_versions",
        "prompt": "Write a Python function `compare_versions(v1, v2)` that compares dotted numeric version strings like `'1.2'` and `'1.2.0'`, returning `-1`, `0`, or `1`. Return only Python code inside a ```python block.",
        "tests": """
assert compare_versions("1.2", "1.2.0") == 0
assert compare_versions("1.0.1", "1") == 1
assert compare_versions("1.10", "1.2") == 1
assert compare_versions("0.9.9", "1.0") == -1
""",
    },
    {
        "id": "py_11_prime_factors",
        "prompt": "Write a Python function `prime_factors(n)` that returns a sorted list of prime factors of integer `n >= 1` with multiplicity (e.g. `12 -> [2, 2, 3]`, `1 -> []`). Return only Python code inside a ```python block.",
        "tests": """
assert prime_factors(1) == []
assert prime_factors(2) == [2]
assert prime_factors(12) == [2, 2, 3]
assert prime_factors(97) == [97]
assert prime_factors(360) == [2, 2, 2, 3, 3, 5]
""",
    },
    {
        "id": "py_12_roman_to_int",
        "prompt": "Write a Python function `roman_to_int(s)` converting a standard uppercase Roman numeral string to an integer. Return only Python code inside a ```python block.",
        "tests": """
assert roman_to_int("III") == 3
assert roman_to_int("IV") == 4
assert roman_to_int("LVIII") == 58
assert roman_to_int("MCMXCIV") == 1994
assert roman_to_int("CDXLIV") == 444
""",
    },
    {
        "id": "py_13_shortest_path",
        "prompt": "Write a Python function `shortest_hops(graph, start, goal)` using BFS on an unweighted adjacency dict `graph` (mapping node -> iterable of neighbors). Return the minimum number of edges, or `-1` if unreachable. Return only Python code inside a ```python block.",
        "tests": """
g = {"a":["b","c"],"b":["d"],"c":["d","e"],"d":["f"],"e":["f"],"f":[]}
assert shortest_hops(g, "a", "a") == 0
assert shortest_hops(g, "a", "f") == 3
assert shortest_hops(g, "f", "a") == -1
assert shortest_hops({"a":["b"],"b":["a"]}, "a", "c") == -1
""",
    },
    {
        "id": "py_14_sliding_max",
        "prompt": "Write a Python function `sliding_max(nums, k)` returning the maximum of each contiguous window of length `k` (return `[]` if `k <= 0` or `k > len(nums)`). Return only Python code inside a ```python block.",
        "tests": """
assert sliding_max([1,3,-1,-3,5,3,6,7], 3) == [3,3,5,5,6,7]
assert sliding_max([4,2], 2) == [4]
assert sliding_max([4,2], 3) == []
assert sliding_max([5], 1) == [5]
""",
    },
    {
        "id": "py_15_has_cycle",
        "prompt": "Write a Python function `has_cycle(num_nodes, edges)` for a directed graph with nodes `0..num_nodes-1` and edge list `(u, v)`. Return True if the graph contains any directed cycle, else False. Return only Python code inside a ```python block.",
        "tests": """
assert has_cycle(3, [(0,1),(1,2)]) is False
assert has_cycle(3, [(0,1),(1,2),(2,0)]) is True
assert has_cycle(4, [(0,1),(0,2),(1,3),(2,3)]) is False
assert has_cycle(1, [(0,0)]) is True
""",
    },
    {
        "id": "py_16_parse_csv_line",
        "prompt": "Write a Python function `parse_csv_line(line)` without importing `csv` that splits one CSV line on commas, honoring double-quoted fields and escaped double quotes (`\"\"` inside quotes becomes `\"`). Return only Python code inside a ```python block.",
        "tests": """
assert parse_csv_line('a,b,c') == ['a','b','c']
assert parse_csv_line('"a,b",c,"d""e"') == ['a,b','c','d"e']
assert parse_csv_line('1,,3') == ['1','','3']
assert parse_csv_line('""') == ['']
""",
    },
]

MATH_TASKS = [
    {"id": "math_01_crt", "prompt": "Find the smallest positive integer x such that x mod 3 = 2, x mod 5 = 3, and x mod 7 = 2. Give only the integer.", "expected": "23"},
    {"id": "math_02_system", "prompt": "Solve for x: 3x + 2y = 19 and x - y = 3. Give only the integer value of x.", "expected": "5"},
    {"id": "math_03_comb", "prompt": "How many distinct subsets of a 6-element set contain exactly 2 elements? Give only the integer.", "expected": "15"},
    {"id": "math_04_geom_series", "prompt": "What is the sum 3 + 6 + 12 + 24 + 48 + 96? Give only the integer.", "expected": "189"},
    {"id": "math_05_pow_mod", "prompt": "What is 7^4 mod 13? Give only the integer.", "expected": "9"},
    {"id": "math_06_work_rate", "prompt": "Pump A fills a tank in 6 hours and Pump B fills the same tank in 12 hours. Working together, how many hours do they take to fill the tank? Give only the integer.", "expected": "4"},
    {"id": "math_07_discount_tax", "prompt": "A jacket costs $200. It receives a 25% discount, then 8% sales tax is added to the discounted price. What is the final price in dollars? Give only the number.", "expected": "162"},
    {"id": "math_08_pythag", "prompt": "A right triangle has legs of length 9 and 40. What is the length of the hypotenuse? Give only the integer.", "expected": "41"},
    {"id": "math_09_prob_dice", "prompt": "When rolling two fair six-sided dice, how many of the 36 equally likely outcomes sum to 9? Give only the integer.", "expected": "4"},
    {"id": "math_10_ap_sum", "prompt": "What is the sum of all integers from 11 to 30 inclusive? Give only the integer.", "expected": "410"},
    {"id": "math_11_gcd_lcm", "prompt": "What is the least common multiple (LCM) of 18 and 24? Give only the integer.", "expected": "72"},
    {"id": "math_12_avg_shift", "prompt": "The average of 5 numbers is 14. When a 6th number is added, the average becomes 16. What is the 6th number? Give only the integer.", "expected": "26"},
    {"id": "math_13_base_conv", "prompt": "Convert the binary number 110101 to decimal. Give only the integer.", "expected": "53"},
    {"id": "math_14_trailing_zeros", "prompt": "How many trailing zeros does 100! (100 factorial) have in base 10? Give only the integer.", "expected": "24"},
    {"id": "math_15_quadratic", "prompt": "What is the larger root of x^2 - 11x + 28 = 0? Give only the integer.", "expected": "7"},
    {"id": "math_16_clock_angle", "prompt": "What is the smaller angle in degrees between the hour and minute hands of an analog clock at 3:00? Give only the integer.", "expected": "90"},
]

GENERAL_TASKS = [
    {"id": "gen_01_cap_au", "prompt": "What is the capital city of Australia? Give only the city name.", "expected": "canberra"},
    {"id": "gen_02_elem_fe", "prompt": "Which chemical element has the symbol W? Give only the element name.", "expected": "tungsten"},
    {"id": "gen_03_http_404", "prompt": "Which HTTP status code indicates 'Too Many Requests'? Give only the 3-digit number.", "expected": "429"},
    {"id": "gen_04_tcp_port", "prompt": "What is the default TCP port for HTTPS? Give only the number.", "expected": "443"},
    {"id": "gen_05_planet_mars", "prompt": "Which planet in our solar system has the largest volcano, Olympus Mons? Give only the planet name.", "expected": "mars"},
    {"id": "gen_06_sql_order", "prompt": "In SQL, which clause is evaluated first logically: WHERE or HAVING? Give only the keyword.", "expected": "where"},
    {"id": "gen_07_unit_bytes", "prompt": "How many bits are in 3 bytes? Give only the integer.", "expected": "24"},
    {"id": "gen_08_continent", "prompt": "Through which European capital city does the river Danube NOT flow: Vienna, Budapest, Prague, or Belgrade? Give only the city name.", "expected": "prague"},
    {"id": "gen_09_read_comp", "prompt": "Passage: 'Mira moved to Oslo after leaving Lisbon in 2021. Two years later she transferred to Zurich.' In what year did Mira move to Zurich? Give only the year.", "expected": "2023"},
    {"id": "gen_10_neg_constraint", "prompt": "Answer with one word only: 'yes' or 'no'. Is 17 a composite number?", "expected": "no"},
    {"id": "gen_11_logic_order", "prompt": "If Alice is taller than Bob, and Carol is shorter than Bob, who is the shortest? Give only the name.", "expected": "carol"},
    {"id": "gen_12_json_format", "prompt": "Return valid JSON with a single key \"sum\" equal to the sum of 14 and 29. Output only the JSON object.", "type": "json", "key": "sum", "value": 43},
    {"id": "gen_13_git_cmd", "prompt": "Which Git subcommand displays the commit history log? Give only the subcommand.", "expected": "log"},
    {"id": "gen_14_algo_bigo", "prompt": "What is the worst-case time complexity of binary search on a sorted array of n elements? Answer in Big-O notation like O(n).", "expected": "o(log n)"},
    {"id": "gen_15_physics_speed", "prompt": "Approximately what is the speed of light in vacuum in kilometers per second (nearest integer)? Give only the integer.", "expected": "299792"},
    {"id": "gen_16_date_leap", "prompt": "Was the year 1900 a leap year in the Gregorian calendar? Answer only 'yes' or 'no'.", "expected": "no"},
]

# Diverse technical prose & algorithmic notes (~2,100 tokens total, >55% unique tokens when sliced).
DIVERSE_PROSE = textwrap.dedent("""
Distributed storage engines balance durability, tail latency, and space amplification across heterogeneous media.
Write-ahead logging converts random mutations into sequential appends, while log-structured merge trees defer
compaction until background threads amortize sorting cost across immutable SSTable levels. Bloom filters suppress
unnecessary disk seeks for absent keys, though false-positive rates rise sharply whenever filter bits per entry
drop below ten or hash families correlate with skewed key prefixes.

Memory allocators in GPU inference runtimes face a different constraint: fragmentation causes reservation spikes
that exceed steady-state resident bytes during shape transitions. Pre-warming fixed arena slabs prevents repeated
cudaMalloc synchronizations, yet introduces hidden overhead when an application alternates between short chat turns
and multi-kilobyte document ingestion. On WDDM under Windows, DXGI Local CurrentUsage captures process-visible
reservations including driver staging heaps, module images, and CUDA graph instantiations—quantities completely
invisible to static file-size accounting.

Floating-point determinism across tensor contraction libraries depends on tiling dimensions, epilogue fusion, and
warp reduction topology. Switching cuBLAS from F32 accumulation to mixed half-precision Tensor Core instructions
alters rounding boundaries even when input weights are bit-identical. In autoregressive greedy decoding, a single
flipped tie between top-two logits sends subsequent tokens along diverging trajectories, making exact prefix length
a weak proxy for semantic quality. Teacher-forced KL divergence and per-step logit margins offer far cleaner
diagnostics of numerical drift than unaligned string diffs.

Quantization formats trade decode throughput for representation density. Block-scaled schemes like GGML Q4_K attach
super-block scales and per-sub-block minima to groups of 256 parameters, capturing local dynamic range without a
global lookup table. When weights are decoded naively into flat FP32 values, billions of positions collapse onto
merely a few million distinct bit patterns. That statistical observation tempts engineers toward global dictionaries
or sorted run-length streams; however, entropy of the weight permutation dominates the budget unless coordinates
themselves follow a compact structural rule. Coordinated neuron permutations preserve SwiGLU computation exactly
in infinite precision, because permuting gate and up rows alongside down columns conjugates the hidden basis,
but one shared ordering must simultaneously compress thousands of rows whose local extrema rarely align.

Adaptive mixed-precision compression attempts to allocate tighter budgets to less sensitive weight groups while
shielding critical layers. Factorized activation-weighted error proxies—combining second-moment input energy with
output Jacobian norms—dramatically outperform raw MSE on synthetic tasks, yet empirical sensitivity rankings show
high correlation across seemingly distinct subjects such as Python syntax, arithmetic word problems, and factual
recall. Because dense feed-forward networks route every token through shared representations, aggressive bit
reduction in one domain frequently triggers collateral regressions elsewhere. Low-rank adapters can recover
average accuracy on targeted templates, although evaluating only aggregate scores conceals previously correct
answers flipped to failures.

In hardware-constrained deployment, KV-cache precision often competes directly with weight compression for the
same VRAM ceiling. An unquantized F32 KV cache for an eight-billion-parameter model at an 8,192-token context
absorbs over two gigabytes of dedicated memory—comparable to aggressively shrinking every feed-forward matrix from
four bits to two. Halving cache precision to F16 or applying block-wise Q8_0 quantization reclaims substantial
headroom with minimal perplexity impact when flash attention kernels are available. Consequently, realistic
compression studies must evaluate weight packing alongside standard cache configurations and importance-matrix
quantization baselines rather than isolating packed weights against worst-case F32 defaults.

Prefill latency poses an overlooked bottleneck for dynamically unpacked formats. During single-token generation,
memory bandwidth limits execution, so decoding compact bit-packed weights directly inside CUDA registers avoids
writing gigabytes of expanded intermediates back to HBM. During prompt ingestion, however, compute intensity
rises rapidly with batch length. Expanding every packed matrix sequentially into temporary FP16 buffers forces
extra write-then-read passes across billions of parameters, eroding responsiveness even on thirty-two-token prompts
and tripling time-to-first-token at four thousand tokens. Small-batch fused kernels or tile-resident dequantization
address this gap without sacrificing decode throughput.

Security and operational hygiene matter equally when distributing local model tooling. Checksums verify that
downloaded sidecar packets match the intended base checkpoint, preventing silent corruption or misaligned LoRA
merges. Subprocess isolation with strict wall-clock timeouts protects evaluation harnesses when executing
untrusted code completions generated by language models. Reproducible release engineering requires pinning exact
compiler toolchains, driver revisions, upstream commit hashes, and raw sample logs alongside negative findings.
Clear separation between experimental research prototypes and general-purpose desktop utilities prevents users
from over-interpreting toy two-choice probes as guarantees of production reliability.

Compilers for modern neural accelerators exploit hierarchical memory spaces—registers, warp shuffles, shared
scratchpads, L2 caches, and global DRAM—to keep arithmetic units saturated. Reducing register pressure below the
occupancy cliff lets streaming multiprocessors overlap latency across warps, hiding bank conflicts and unaligned
byte gathers. Packed ternary encodings represent five trits per byte via base-three packing; lookup tables in
constant or shared memory simplify unpacking, yet integer multiply-shift extraction or fused DP4A intrinsics can
be faster when table traffic creates divergent accesses across a warp. Profiling actual PTX spill counts,
instruction issue stalls, and achieved DRAM bandwidth guides optimization far more reliably than counting
theoretical operations per weight.

Finally, evaluation methodology decides whether engineering claims survive scrutiny. Reusing a small synthetic
holdout across dozens of iterations induces subtle overfitting, even when model weights remain frozen, because
researchers select hyperparameters, adapter checkpoints, and pruning rules guided by those same scores. Genuine
progress demands fresh executable unit tests, diverse non-template word problems, uncontaminated factual queries,
and realistic multi-paragraph documents spanning distinct vocabularies. Publishing exact failure lists alongside
wins—paired with independent baseline comparisons at equal memory budgets—turns an interesting prototype into
credible systems research that collaborators can verify, critique, and build upon.

Extra technical appendix notes on numerical linear algebra and statistics:
Singular value decomposition factors a rectangular matrix into orthogonal left and right singular vectors weighted
by descending non-negative singular values. By the Eckart-Young-Mirsky theorem, truncating below rank r produces
the optimal Frobenius-norm low-rank approximation, though neural weights often exhibit heavy-tailed spectra where
outliers drive output variance disproportionately. Randomized subspace iteration approximates leading components in
two passes over the matrix, enabling fast spectral diagnostics or residual low-rank compensation after aggressive
quantization. Second-order curvature approximations such as diagonal Fisher information or block-wise Kronecker
Hessians refine sensitivity estimates beyond input magnitudes alone, while calibration diversity prevents
over-fitting bit allocations to narrow prompt idioms.

Database query optimization illustrates analogous trade-offs between planning overhead and execution speed.
Cost-based optimizers estimate join cardinalities from column histograms and hyperloglog sketches, choosing
between hash joins, sort-merge scans, and nested-loop index probes. Mis-estimated correlations across columns
cause catastrophic plan regressions—just as ignoring cross-layer nonlinear error compounding in greedy knapsack
allocators causes a one-percent compression target to dump sensitive early layers directly into two-bit storage.
Adding explicit minimum-precision guardrails or exposing a Pareto frontier of risk versus saved bytes lets
operators inspect whether avoiding extreme quantization satisfies the same budget safely.

Audio codecs, image pipelines, and archival compressors share a fundamental theorem from Shannon's source coding:
lossless encoding cannot compress independent uniform symbols below their empirical entropy, and every adaptive
dictionary or side-information map must be paid for inside the final bitstream. Range coding and asymmetric
numeral systems approach fractional-bit efficiency on stationary distributions, yet their sequential state updates
resist massive single-instruction parallelism unless streams are chunked into independent pages whose headers,
rank tables, and synchronization markers erode the theoretical margin. Measuring end-to-end throughput on real
hardware—including table lookups, boundary padding, and memory allocation—always supersedes abstract bits-per-byte
ratios computed offline.

Practical software packaging for cross-platform teams relies on explicit licensing, consistent visual identity,
and concise documentation tailored to distinct reader roles. Users evaluating a desktop utility care about safety
gates, disk footprints, and realistic failure warnings; researchers inspecting a CUDA kernel seek roofline bounds,
register counts, exact reproduction commands, and honest comparisons against established libraries like llama.cpp,
AWQ, GPTQ, and vector-quantized codecs such as QuIP# or AQLM. Clear separation of concerns makes both audiences
immediately productive without diluting scientific rigor.
""").strip()


def extract_python_code(text: str) -> str:
    m = re.search(r"```(?:python|py)?\s*\n(.*?)```", text, re.S | re.I)
    if m:
        return m.group(1).strip()
    return text.strip()


def run_python_task(response: str, tests: str, timeout: float = 3.0) -> tuple[bool, str]:
    code = extract_python_code(response)
    script = code + "\n\n" + tests.strip() + "\nprint('__PASS__')\n"
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-B", "-c", script],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        if proc.returncode == 0 and "__PASS__" in proc.stdout:
            return True, "ok"
        err = (proc.stderr or proc.stdout).strip().splitlines()
        return False, (err[-1][:160] if err else f"rc={proc.returncode}")
    except subprocess.TimeoutExpired:
        return False, "timeout"
    except Exception as exc:
        return False, str(exc)[:160]


def norm_short(s: str) -> str:
    s = re.sub(r"^```(?:text|json)?\s*\n", "", s.strip(), flags=re.I)
    s = s.strip("`").strip()
    s = s.strip().strip(".").strip("\"'").strip()
    s = re.sub(r"^\$", "", s)
    s = " ".join(s.split()).casefold()
    return s


def grade_short(task: dict, response: str) -> tuple[bool, str]:
    if task.get("type") == "json":
        raw = re.sub(r"^```(?:json)?\s*\n", "", response.strip(), flags=re.I).strip("`").strip()
        try:
            obj = json.loads(raw)
            ok = isinstance(obj, dict) and set(obj.keys()) == {task["key"]} and obj[task["key"]] == task["value"]
            return ok, "ok" if ok else f"got={raw[:80]}"
        except Exception as exc:
            return False, f"json_err={exc}"
    got = norm_short(response)
    exp = task["expected"].casefold()
    # Allow exact match or simple trailing explanation on short line if exact line matches first line
    first = norm_short(response.splitlines()[0] if response.strip() else "")
    ok = (got == exp) or (first == exp)
    return ok, "ok" if ok else f"got={got[:80]}"


def save_dataset(path: Path) -> None:
    data = {
        "version": "apw-v0.3-independent",
        "python": PYTHON_TASKS,
        "math": MATH_TASKS,
        "general": GENERAL_TASKS,
        "diverse_prose": DIVERSE_PROSE,
    }
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    out = Path(__file__).resolve().parent.parent / "outputs" / "apw_v03_eval_dataset.json"
    save_dataset(out)
    print(f"Wrote {out} ({len(PYTHON_TASKS)} py, {len(MATH_TASKS)} math, {len(GENERAL_TASKS)} gen, {len(DIVERSE_PROSE)} prose chars)")
