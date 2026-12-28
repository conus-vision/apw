"""APW v0.4 experiment:
- Strictly disjoint broad imatrix calibration
- Group-level mixed Q2_K / Q3_K / Q4_K with imatrix and ZERO T128 (native LVRAM01 packets)
- Standalone GGUF controls: ffn80_q3im, ffn80_q3im + Q6->Q4, ffn80_q2im
- Isolated llama.cpp build with GGML_CUDA_FA=ON & GGML_CUDA_FA_ALL_QUANTS=ON
- ctx=512 and ctx=8192 comparisons across F32 / F16 / Q8_0 KV cache
- Teacher-forced KL/NLL/top-1 parity on disjoint technical prose
- Independent 48-task eval with new_tokens=512 (fixes v0.3 truncation)
"""
from __future__ import annotations

import concurrent.futures
import ctypes as ct
import hashlib
import json
import os
import re
import shutil
import statistics as st
import struct
import subprocess
import sys
import time
from pathlib import Path

import gguf
import numpy as np
from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
PACKAGE = REPO.parent
OUT = REPO / "outputs"
MODEL = PACKAGE / "models/Llama-3.1-8B-Instruct-Q4_K_M.gguf"
ASSETS = PACKAGE / "research/snapshot/work"
RUNTIME_BIN = PACKAGE / "runtime/windows-x64/bin"
FA_BIN = HERE / "apw-v04-fa-build/bin"
RUNNER_FA = FA_BIN / "apw-controls-runner-fa.exe"
PROBE = RUNTIME_BIN / "studio-probe.exe"
TOKENIZER_PATH = ASSETS / "vram_pack/tokenizer.json"
V02_NATIVE_DIR = ASSETS / "llama_vram_native"
TMP = ASSETS / "v04_tmp"
TMP.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE))
from studio.formats import group_levels, packet
from apw_v03_eval_suite import grade_short, run_python_task

_dll_dirs = []
for d in [PACKAGE / "runtime/quantizer", RUNTIME_BIN]:
    if d.is_dir():
        _dll_dirs.append(os.add_dll_directory(str(d)))
_qlib = ct.CDLL(str(PACKAGE / "runtime/quantizer/ggml-base.dll"))
_qlib.ggml_quantize_chunk.argtypes = [ct.c_int, ct.c_void_p, ct.c_void_p, ct.c_int64, ct.c_int64, ct.c_int64, ct.c_void_p]
_qlib.ggml_quantize_chunk.restype = ct.c_size_t

# Broad calibration corpus strictly disjoint from apw_v03_eval_dataset.json & DIVERSE_PROSE[0:384]
CALIBRATION_EXAMPLES = [
    {
        "weight": 1,
        "text": (
            "def dijkstra(adj, src):\n"
            "    import heapq\n"
            "    dist = {src: 0}\n"
            "    pq = [(0, src)]\n"
            "    while pq:\n"
            "        d, u = heapq.heappop(pq)\n"
            "        if d > dist[u]:\n"
            "            continue\n"
            "        for v, w in adj.get(u, ()):\n"
            "            nd = d + w\n"
            "            if nd < dist.get(v, float('inf')):\n"
            "                dist[v] = nd\n"
            "                heapq.heappush(pq, (nd, v))\n"
            "    return dist\n"
            "Explain time complexity with a binary heap, negative-weight limitations, and how to reconstruct shortest paths."
        ),
    },
    {
        "weight": 1,
        "text": (
            "Suppose a random variable X follows a Poisson distribution with rate lambda = 4.2. "
            "Compute E[X], Var(X), and explain why the normal approximation improves as lambda grows. "
            "Then prove by induction that the sum of the first n odd positive integers equals n squared, "
            "and check Bayes' theorem on a diagnostic test with 98% sensitivity, 95% specificity, and 1% prevalence."
        ),
    },
    {
        "weight": 1,
        "text": (
            "SELECT region, product_id, SUM(revenue) AS total_rev, "
            "RANK() OVER (PARTITION BY region ORDER BY SUM(revenue) DESC) AS rnk "
            "FROM orders WHERE order_date >= '2025-01-01' AND status = 'settled' "
            "GROUP BY region, product_id HAVING SUM(revenue) > 10000; "
            "Compare RANK, DENSE_RANK, and ROW_NUMBER when ties occur, and recommend a composite B-tree index."
        ),
    },
    {
        "weight": 1,
        "text": (
            "The Roman Republic balanced power among consuls, the Senate, and popular assemblies until civil wars "
            "and professionalized armies shifted loyalty toward individual generals during the first century BCE. "
            "In cellular biology, mitochondria generate ATP through oxidative phosphorylation across the inner membrane, "
            "where the electron transport chain builds a proton gradient driving ATP synthase."
        ),
    },
    {
        "weight": 1,
        "text": (
            "Summarize key differences between TCP congestion control algorithms CUBIC and BBR, including how BBR "
            "estimates bottleneck bandwidth and minimum round-trip propagation time without waiting for packet drops. "
            "Provide a compact JSON configuration object listing hostname, port, retry_count, and tls_enabled fields."
        ),
    },
]


def free_vram_mib() -> int:
    r = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=True,
    )
    return int(r.stdout.strip().splitlines()[0])


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(16 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def quantize_tensor_parallel(t: gguf.ReaderTensor, target: gguf.GGMLQuantizationType,
                             out_path: Path, imatrix: np.ndarray | None = None,
                             workers: int = 8) -> Path:
    if out_path.exists():
        return out_path
    bs, size = gguf.GGML_QUANT_SIZES[target]
    cols = int(t.shape[0])
    rows = int(t.shape[1])
    imp = None
    imp_ptr = None
    if imatrix is not None:
        imp = np.ascontiguousarray(imatrix, np.float32)
        assert imp.shape == (cols,)
        imp_ptr = imp.ctypes.data
    row_stride = cols // bs * size
    out_buf = np.empty((rows, row_stride), np.uint8)
    step = 1024
    # Process in 1024-row bands to bound RAM while parallelizing across CPU threads.
    for r0 in range(0, rows, step):
        r1 = min(rows, r0 + step)
        a = np.ascontiguousarray(gguf.quants.dequantize(t.data[r0:r1], t.tensor_type), np.float32)
        n_rows = r1 - r0

        def work(chunk):
            s, e = chunk
            dest = out_buf[r0 + s:r0 + e]
            src = np.ascontiguousarray(a[s:e], np.float32)
            n = _qlib.ggml_quantize_chunk(int(target), src.ctypes.data, dest.ctypes.data, 0, e - s, cols, imp_ptr)
            assert n == dest.nbytes, f"quant mismatch {n} vs {dest.nbytes}"

        chunks = [(i * n_rows // workers, (i + 1) * n_rows // workers) for i in range(workers)]
        chunks = [c for c in chunks if c[1] > c[0]]
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(chunks)) as ex:
            list(ex.map(work, chunks))
    tmp = out_path.with_suffix(".partial")
    tmp.write_bytes(out_buf.tobytes())
    assert tmp.stat().st_size == rows * row_stride
    tmp.replace(out_path)
    return out_path


def group_errors_for_tensor(t: gguf.ReaderTensor, q3_path: Path, q2_path: Path,
                            imp: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact activation-weighted MSE per 256-weight group vs original Q4_K."""
    cols = int(t.shape[0])
    rows = int(t.shape[1])
    groups = rows * cols // 256
    e3 = np.empty(groups, np.float32)
    e2 = np.empty(groups, np.float32)
    q3_mm = np.memmap(q3_path, dtype=np.uint8, mode="r").reshape(rows, cols // 256 * 110)
    q2_mm = np.memmap(q2_path, dtype=np.uint8, mode="r").reshape(rows, cols // 256 * 84)
    imp_row = np.ascontiguousarray(imp, np.float32).reshape(1, cols // 256, 256)
    step = 512
    g_cur = 0
    for r0 in range(0, rows, step):
        r1 = min(rows, r0 + step)
        nr = r1 - r0
        w4 = np.asarray(gguf.quants.dequantize(t.data[r0:r1], t.tensor_type), np.float32).reshape(nr, cols // 256, 256)
        w3 = np.asarray(gguf.quants.dequantize(q3_mm[r0:r1], gguf.GGMLQuantizationType.Q3_K), np.float32).reshape(nr, cols // 256, 256)
        w2 = np.asarray(gguf.quants.dequantize(q2_mm[r0:r1], gguf.GGMLQuantizationType.Q2_K), np.float32).reshape(nr, cols // 256, 256)
        n_g = nr * (cols // 256)
        e3[g_cur:g_cur + n_g] = np.sum(imp_row * (w4 - w3) ** 2, axis=2, dtype=np.float32).reshape(-1)
        e2[g_cur:g_cur + n_g] = np.sum(imp_row * (w4 - w2) ** 2, axis=2, dtype=np.float32).reshape(-1)
        g_cur += n_g
    assert g_cur == groups
    return e3, e2


def build_patched_gguf(out_path: Path, replacements: dict[str, tuple[gguf.GGMLQuantizationType, Path]]) -> dict:
    reader = gguf.GGUFReader(MODEL)
    with MODEL.open("rb") as f:
        header = bytearray(f.read(reader.data_offset))
    plan = []
    cursor = 0
    saved_bytes = 0
    for t in reader.tensors:
        cursor = (cursor + 31) // 32 * 32
        rep = replacements.get(t.name)
        if rep is not None:
            typ, p = rep
            length = p.stat().st_size
            saved_bytes += int(t.n_bytes) - length
        else:
            typ, p, length = t.tensor_type, None, int(t.n_bytes)
        at = t.field.offset + 8 + len(t.name.encode()) + 4 + 8 * len(t.shape)
        struct.pack_into("<IQ", header, at, int(typ), cursor)
        plan.append((t, p, cursor, length))
        cursor += length
    if not out_path.exists():
        tmp = out_path.with_suffix(".partial")
        with tmp.open("wb") as out, MODEL.open("rb") as src:
            out.write(header)
            for t, p, off, length in plan:
                pad = reader.data_offset + off - out.tell()
                if pad:
                    out.write(bytes(pad))
                if p is not None:
                    with p.open("rb") as pf:
                        while buf := pf.read(16 * 1024 * 1024):
                            out.write(buf)
                else:
                    src.seek(t.data_offset)
                    left = length
                    while left:
                        buf = src.read(min(left, 16 * 1024 * 1024))
                        assert buf
                        out.write(buf)
                        left -= len(buf)
        tmp.replace(out_path)
    return {
        "path": str(out_path),
        "file_bytes": out_path.stat().st_size,
        "weight_bytes_saved": saved_bytes,
        "replaced_tensors": len(replacements),
    }


def build_packet_dir(out_dir: Path, ffn_tensors: list[gguf.ReaderTensor],
                     levels: np.ndarray, q3_paths: dict[str, Path], q2_paths: dict[str, Path]) -> dict:
    if (out_dir / "manifest.json").exists():
        meta = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
        return {"dir": str(out_dir), "total_bytes": meta["total_bytes"],
                "counts": {str(k): int((levels == k - 1).sum()) for k in (1, 2, 3, 4)}}
    out_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for i, t in enumerate(ffn_tensors):
        ids = levels[i]
        assert not np.any(ids == 0), "T128 must be zero in v0.4 mixed Q2/Q3/Q4!"
        groups = int(t.n_elements) // 256
        arrays = {3: np.asarray(t.data).reshape(groups, 144)}
        if np.any(ids == 1):
            arrays[1] = np.fromfile(q2_paths[t.name], np.uint8).reshape(groups, 84)
        if np.any(ids == 2):
            arrays[2] = np.fromfile(q3_paths[t.name], np.uint8).reshape(groups, 110)
        blob = packet(ids, int(t.shape[0]), int(t.shape[1]), arrays)
        dst = out_dir / (t.name + ".lvw")
        dst.write_bytes(blob)
        records.append({"name": t.name, "bytes": len(blob), "sha256": hashlib.sha256(blob).hexdigest()})
    total = sum(r["bytes"] for r in records)
    counts = {str(k): int((levels == k - 1).sum()) for k in (1, 2, 3, 4)}
    meta = {"mode": "native", "no_t128": True, "records": records, "total_bytes": total, "counts": counts}
    (out_dir / "manifest.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return {"dir": str(out_dir), "total_bytes": total, "counts": counts}


def env_for(bin_dir: Path, vram_dir: Path | None, decode_mode: str = "q8") -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith("GGML_CUDA_VRAM") and k != "GGML_BACKEND_PATH"}
    cuda = Path(env.get("CUDA_PATH", "C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.2"))
    paths = [bin_dir, cuda / "bin", cuda / "bin/x64", Path.home() / "AppData/Local/Programs/Ollama/lib/ollama/cuda_v12"]
    env["PATH"] = os.pathsep.join([*map(str, paths), env.get("PATH", "")])
    env["GGML_CUDA_GRAPH_CACHE_LIMIT"] = "1"
    if vram_dir is not None:
        env.update(GGML_CUDA_VRAM_DIR=str(vram_dir), GGML_CUDA_VRAM_PREFILL="stock", GGML_CUDA_VRAM_DECODE=decode_mode)
    return env


def run_fa(tag: str, cfg: dict, vram_dir: Path | None, decode_mode: str = "q8", timeout: int = 900) -> dict:
    cfg_path = TMP / f"{tag}.config.json"
    res_path = TMP / f"{tag}.result.json"
    cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    proc = subprocess.run([str(RUNNER_FA), str(cfg_path), str(res_path)],
                          env=env_for(FA_BIN, vram_dir, decode_mode),
                          capture_output=True, text=True, timeout=timeout)
    if proc.returncode != 0:
        raise RuntimeError(f"{tag} failed ({proc.returncode}): {proc.stderr[-800:]} {proc.stdout[-400:]}")
    return json.loads(res_path.read_text(encoding="utf-8"))


def chat_ids(tok: Tokenizer, user_text: str) -> list[int]:
    prompt = (
        "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n"
        + user_text
        + "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
    )
    ids = tok.encode(prompt, add_special_tokens=False).ids
    assert ids[0] == 128000
    return ids


def prepare_all():
    t0 = time.monotonic()
    reader = gguf.GGUFReader(MODEL)
    tensors = {t.name: t for t in reader.tensors}
    ffn80 = [t for t in reader.tensors if t.tensor_type == gguf.GGMLQuantizationType.Q4_K and t.name.startswith("blk.") and ".ffn_" in t.name]
    q6_all = [t for t in reader.tensors if t.tensor_type == gguf.GGMLQuantizationType.Q6_K]
    assert len(ffn80) == 80 and len(q6_all) == 33

    # 1. Collect broad disjoint imatrix with studio-probe
    moments_path = TMP / "moments.bin"
    probe_res_path = TMP / "v04_probe.result.json"
    if not moments_path.exists() or not probe_res_path.exists():
        records = [
            {"name": t.name, "shape": [int(t.shape[0]), int(t.shape[1])], "typ": int(t.tensor_type),
             "size": int(t.n_bytes), "absolute": int(t.data_offset), "bits": 3}
            for t in ffn80
        ]
        p_cfg = TMP / "v04_probe.config.json"
        p_cfg.write_text(json.dumps({
            "model": str(MODEL),
            "examples": CALIBRATION_EXAMPLES,
            "questions": [{"id": "dummy_0", "domain": "gen", "question": "What is 2+2?", "expected": "4", "other": "5"}],
            "matrices": records,
        }, indent=2), encoding="utf-8")
        print("Collecting broad disjoint imatrix via studio-probe...", flush=True)
        proc = subprocess.run([str(PROBE), p_cfg.name, probe_res_path.name], cwd=TMP,
                              env=env_for(RUNTIME_BIN, None), capture_output=True, text=True, timeout=600)
        if proc.returncode != 0:
            raise RuntimeError(f"studio-probe failed ({proc.returncode}): {proc.stderr[-600:]} {proc.stdout[-400:]}")
    probe_costs = json.loads(probe_res_path.read_text(encoding="utf-8"))["costs"]
    raw_moments = moments_path.read_bytes()

    # 2. Parallel-quantize 80 FFN -> Q3_K_im, Q2_K_im and 33 Q6_K -> Q4_K
    print("Parallel-quantizing 80 FFN (Q3_K_im, Q2_K_im) and 33 Q6_K -> Q4_K...", flush=True)
    off = 0
    imp_map = {}
    q3_paths, q2_paths = {}, {}
    for t in ffn80:
        cols = int(t.shape[0])
        imp = np.frombuffer(raw_moments, np.float32, count=cols, offset=off).copy()
        off += cols * 4
        imp_map[t.name] = imp
        q3_paths[t.name] = quantize_tensor_parallel(t, gguf.GGMLQuantizationType.Q3_K, TMP / f"{t.name}_Q3_im.bin", imp, workers=8)
        q2_paths[t.name] = quantize_tensor_parallel(t, gguf.GGMLQuantizationType.Q2_K, TMP / f"{t.name}_Q2_im.bin", imp, workers=8)
    assert off == len(raw_moments)

    q6_q4_paths = {}
    for t in q6_all:
        q6_q4_paths[t.name] = quantize_tensor_parallel(t, gguf.GGMLQuantizationType.Q4_K, TMP / f"{t.name}_Q4.bin", None, workers=8)
    print(f"Quantization complete in {time.monotonic() - t0:.1f}s", flush=True)

    # 3. Compute exact per-group activation-weighted errors scaled by studio-probe normalized matrix cost
    print("Scoring 18,350,080 FFN groups (Q3_K_im vs Q2_K_im)...", flush=True)
    groups = 229376
    a_mat = np.empty((80, groups), np.float32)
    b_mat = np.empty((80, groups), np.float32)
    for i, t in enumerate(ffn80):
        e3, e2 = group_errors_for_tensor(t, q3_paths[t.name], q2_paths[t.name], imp_map[t.name])
        # Scale each matrix's group errors to match studio-probe normalized output error cost.
        c3_target, c2_target = float(probe_costs[t.name][1]), float(probe_costs[t.name][2])
        m3 = float(np.mean(e3))
        m2 = float(np.mean(e2))
        s3 = (c3_target / m3) if m3 > 0 else 1.0
        s2 = (c2_target / m2) if m2 > 0 else 1.0
        sc = 0.5 * (s3 + s2)
        a_mat[i] = (e3 * sc) / 34.0
        b_mat[i] = ((e2 - e3) * sc) / 26.0
    print("Group scoring complete.", flush=True)

    # 4. Build standalone GGUFs
    rep_q3 = {t.name: (gguf.GGMLQuantizationType.Q3_K, q3_paths[t.name]) for t in ffn80}
    rep_q2 = {t.name: (gguf.GGMLQuantizationType.Q2_K, q2_paths[t.name]) for t in ffn80}
    rep_q6q4 = {t.name: (gguf.GGMLQuantizationType.Q4_K, q6_q4_paths[t.name]) for t in q6_all}
    rep_q3_q6q4 = {**rep_q3, **rep_q6q4}

    models = {
        "q6_to_q4_only": build_patched_gguf(TMP / "q6_to_q4_only.gguf", rep_q6q4),
        "ffn80_q3im": build_patched_gguf(TMP / "ffn80_q3im.gguf", rep_q3),
        "ffn80_q3im_q6q4": build_patched_gguf(TMP / "ffn80_q3im_q6q4.gguf", rep_q3_q6q4),
        "ffn80_q2im": build_patched_gguf(TMP / "ffn80_q2im.gguf", rep_q2),
    }

    # 5. Build two group-level mixed Q2_K/Q3_K/Q4_K (imatrix, ZERO T128) APW packet sets!
    # Packet overhead is ~13.8 MB, so target raw FFN savings of 714 MB and 864 MB.
    packets = {}
    for label, target_mb in [("mix700", 714_000_000), ("mix850", 864_000_000)]:
        levels = group_levels(a_mat.copy(), b_mat.copy(), target_mb, lambda: None)
        pinfo = build_packet_dir(TMP / f"apw_v04_{label}", ffn80, levels, q3_paths, q2_paths)
        saved_vs_q4 = 2_642_411_520 - pinfo["total_bytes"]
        pinfo["net_saved_bytes_vs_ffn_q4"] = saved_vs_q4
        packets[label] = pinfo
        print(f"  APW v0.4 {label}: total={pinfo['total_bytes']/1e9:.3f}GB, net_saved={saved_vs_q4/1e6:.1f}MB, counts={pinfo['counts']}", flush=True)
    return models, packets


def main():
    print(f"Free VRAM before v0.4: {free_vram_mib()} MiB", flush=True)
    models, packets = prepare_all()
    eval_data = json.loads((OUT / "apw_v03_eval_dataset.json").read_text(encoding="utf-8"))
    tok = Tokenizer.from_file(str(TOKENIZER_PATH))
    prose_ids = tok.encode(eval_data["diverse_prose"], add_special_tokens=False).ids

    short_prompts = [
        ("0_prog", chat_ids(tok, "Write a Python function to reverse a list without mutating the input.")[:32]),
        ("0_math", chat_ids(tok, "What is 17 * 23? Show only the final integer answer.")[:31]),
    ]
    short_reqs = [{"id": f"{r}_{n}", "profile": 2, "tokens": ids} for r in range(3) for n, ids in short_prompts]

    # Experiment 1: ctx=512 FA=ON (plus F32 FA=OFF reference)
    print("\n=== Experiment 1: ctx=512 with GGML_CUDA_FA=ON (continuous 1 ms DXGI peak) ===", flush=True)
    exp1_specs = [
        ("orig_f32kv_faoff", MODEL, None, "f32", "off", "q8"),
        ("orig_f16kv_faon", MODEL, None, "f16", "on", "q8"),
        ("orig_q8kv_faon", MODEL, None, "q8_0", "on", "q8"),
        ("ffn80_q3im_f16kv", Path(models["ffn80_q3im"]["path"]), None, "f16", "on", "q8"),
        ("ffn80_q3im_q8kv", Path(models["ffn80_q3im"]["path"]), None, "q8_0", "on", "q8"),
        ("ffn80_q3im_q6q4_f16kv", Path(models["ffn80_q3im_q6q4"]["path"]), None, "f16", "on", "q8"),
        ("ffn80_q3im_q6q4_q8kv", Path(models["ffn80_q3im_q6q4"]["path"]), None, "q8_0", "on", "q8"),
        ("ffn80_q2im_f16kv", Path(models["ffn80_q2im"]["path"]), None, "f16", "on", "q8"),
        ("ffn80_q2im_q8kv", Path(models["ffn80_q2im"]["path"]), None, "q8_0", "on", "q8"),
        ("apw_v02_base_f16kv", MODEL, V02_NATIVE_DIR, "f16", "on", "q8"),
        ("apw_v02_base_q8kv", MODEL, V02_NATIVE_DIR, "q8_0", "on", "q8"),
        ("apw_v04_mix700_q6q4_f16kv", Path(models["q6_to_q4_only"]["path"]), Path(packets["mix700"]["dir"]), "f16", "on", "q8"),
        ("apw_v04_mix700_q6q4_q8kv", Path(models["q6_to_q4_only"]["path"]), Path(packets["mix700"]["dir"]), "q8_0", "on", "q8"),
        ("apw_v04_mix850_q6q4_f16kv", Path(models["q6_to_q4_only"]["path"]), Path(packets["mix850"]["dir"]), "f16", "on", "q8"),
        ("apw_v04_mix850_q6q4_q8kv", Path(models["q6_to_q4_only"]["path"]), Path(packets["mix850"]["dir"]), "q8_0", "on", "q8"),
    ]
    bench512 = {}
    for tag, mpath, vdir, kv, fa, dm in exp1_specs:
        cfg = {"model": str(mpath), "adapters": [], "context": 512, "batch": 256, "ubatch": 128,
               "type_k": kv, "type_v": kv, "flash_attn": fa, "new_tokens": 128, "warm_tokens": 16,
               "stop_eos": False, "requests": short_reqs}
        try:
            res = run_fa(f"b512_{tag}", cfg, vdir, dm)
            rows = res["runs"]
            cp = res["continuous_vram"]["continuous_peak_local"]
            bench512[tag] = {
                "status": "ok", "kv": kv, "fa": fa,
                "median_tps": st.median(r["tokens_per_second"] for r in rows),
                "min_tps": min(r["tokens_per_second"] for r in rows),
                "max_tps": max(r["tokens_per_second"] for r in rows),
                "median_ttft_ms": 1000.0 * st.median(r["first_token_s"] for r in rows),
                "continuous_peak_bytes": cp,
                "stage_peaks": res["continuous_vram"]["stage_peaks"],
            }
            print(f"  {tag:28s} | {bench512[tag]['median_tps']:6.2f} t/s | TTFT {bench512[tag]['median_ttft_ms']:5.1f} ms | {cp/1e9:.3f}GB", flush=True)
        except Exception as exc:
            bench512[tag] = {"status": "error", "error": str(exc)[:300]}
            print(f"  {tag:28s} | ERR: {str(exc)[:140]}", flush=True)

    # Experiment 2: ctx=8192 with FA=ON and ubatch=512 (diverse ~1,024-token prompt + 128 decode steps!)
    print("\n=== Experiment 2: ctx=8192 with GGML_CUDA_FA=ON, ubatch=512 (1,024 diverse tokens) ===", flush=True)
    req_8k = [{"id": "diverse_1024", "profile": 2, "tokens": [128000] + prose_ids[:1023]}]
    exp2_specs = [
        ("orig_f16kv_faon", MODEL, None, "f16", "on", "q8", 6900),
        ("orig_q8kv_faon", MODEL, None, "q8_0", "on", "q8", 6400),
        ("ffn80_q3im_q6q4_f16kv", Path(models["ffn80_q3im_q6q4"]["path"]), None, "f16", "on", "q8", 5900),
        ("ffn80_q3im_q6q4_q8kv", Path(models["ffn80_q3im_q6q4"]["path"]), None, "q8_0", "on", "q8", 5500),
        ("ffn80_q2im_q8kv", Path(models["ffn80_q2im"]["path"]), None, "q8_0", "on", "q8", 5400),
        ("apw_v02_base_q8kv", MODEL, V02_NATIVE_DIR, "q8_0", "on", "q8", 5400),
        ("apw_v04_mix700_q6q4_f16kv", Path(models["q6_to_q4_only"]["path"]), Path(packets["mix700"]["dir"]), "f16", "on", "q8", 5900),
        ("apw_v04_mix700_q6q4_q8kv", Path(models["q6_to_q4_only"]["path"]), Path(packets["mix700"]["dir"]), "q8_0", "on", "q8", 5500),
        ("apw_v04_mix850_q6q4_q8kv", Path(models["q6_to_q4_only"]["path"]), Path(packets["mix850"]["dir"]), "q8_0", "on", "q8", 5400),
    ]
    bench8k = {}
    for tag, mpath, vdir, kv, fa, dm, min_free_mb in exp2_specs:
        fm = free_vram_mib()
        if fm < min_free_mb:
            bench8k[tag] = {"status": "skipped_low_vram", "free_mib": fm, "required_mib": min_free_mb}
            print(f"  {tag:28s} | SKIPPED (free {fm} < {min_free_mb} MiB)", flush=True)
            continue
        cfg = {"model": str(mpath), "adapters": [], "context": 8192, "batch": 1536, "ubatch": 512,
               "type_k": kv, "type_v": kv, "flash_attn": fa, "new_tokens": 128, "warm_tokens": 8,
               "stop_eos": False, "requests": req_8k}
        try:
            res = run_fa(f"b8k_{tag}", cfg, vdir, dm)
            row = res["runs"][0]
            cp = res["continuous_vram"]["continuous_peak_local"]
            bench8k[tag] = {
                "status": "ok", "kv": kv, "fa": fa,
                "tps": row["tokens_per_second"],
                "ttft_ms": 1000.0 * row["first_token_s"],
                "continuous_peak_bytes": cp,
                "saving_vs_v02_f32_7640_pct": round(100.0 * (1.0 - cp / 7_640_000_000), 2),
                "stage_peaks": res["continuous_vram"]["stage_peaks"],
            }
            print(f"  {tag:28s} | {row['tokens_per_second']:6.2f} t/s | TTFT {1000*row['first_token_s']:5.0f} ms | {cp/1e9:.3f}GB ({bench8k[tag]['saving_vs_v02_f32_7640_pct']:+.1f}% vs 7.64GB F32)", flush=True)
        except Exception as exc:
            bench8k[tag] = {"status": "error", "error": str(exc)[:300]}
            print(f"  {tag:28s} | ERR: {str(exc)[:140]}", flush=True)

    # Experiment 3: Teacher-forced logits (256 in + 128 target diverse prose; strictly disjoint imatrix!)
    print("\n=== Experiment 3: Teacher-forced full-sequence logit drift (disjoint imatrix!) ===", flush=True)
    tf_in = [128000] + prose_ids[:255]
    tf_tgt = prose_ids[255:383]
    ref_orig = TMP / "ref_orig_v04.logits"
    ref_mix700_ex = TMP / "ref_mix700_exact.logits"

    def tf_cfg(mpath, kv, fa, save_p=None, ref_p=None):
        req = {"id": "prose_tf", "profile": 2, "tokens": tf_in, "target_tokens": tf_tgt}
        if save_p:
            req["save_logits"] = str(save_p)
        if ref_p:
            req["ref_logits"] = str(ref_p)
        return {"model": str(mpath), "adapters": [], "context": 512, "batch": 512, "ubatch": 256,
                "type_k": kv, "type_v": kv, "flash_attn": fa, "warm_tokens": 8,
                "teacher_force": True, "requests": [req]}

    tf_res = {"vs_orig_f32kv_faoff": {}, "vs_mix700_exact": {}}
    r0 = run_fa("tf_ref", tf_cfg(MODEL, "f32", "off", save_p=ref_orig), None, "q8")
    tf_res["ref_orig_nll"] = r0["runs"][0]["mean_nll"]
    print(f"  orig_f32kv_faoff (ref)          | NLL={tf_res['ref_orig_nll']:.4f}", flush=True)

    for tag, mpath, vdir, kv, fa, dm, save_p in [
        ("orig_f16kv_faon", MODEL, None, "f16", "on", "q8", None),
        ("orig_q8kv_faon", MODEL, None, "q8_0", "on", "q8", None),
        ("ffn80_q3im_q8kv", Path(models["ffn80_q3im"]["path"]), None, "q8_0", "on", "q8", None),
        ("ffn80_q3im_q6q4_q8kv", Path(models["ffn80_q3im_q6q4"]["path"]), None, "q8_0", "on", "q8", None),
        ("ffn80_q2im_q8kv", Path(models["ffn80_q2im"]["path"]), None, "q8_0", "on", "q8", None),
        ("apw_v02_base_q8kv", MODEL, V02_NATIVE_DIR, "q8_0", "on", "q8", None),
        ("apw_v04_mix700_q6q4_exact", Path(models["q6_to_q4_only"]["path"]), Path(packets["mix700"]["dir"]), "q8_0", "on", "stock-warp", ref_mix700_ex),
        ("apw_v04_mix700_q6q4_fast", Path(models["q6_to_q4_only"]["path"]), Path(packets["mix700"]["dir"]), "q8_0", "on", "q8", None),
        ("apw_v04_mix850_q6q4_fast", Path(models["q6_to_q4_only"]["path"]), Path(packets["mix850"]["dir"]), "q8_0", "on", "q8", None),
    ]:
        rr = run_fa(f"tf_{tag}", tf_cfg(mpath, kv, fa, save_p=save_p, ref_p=ref_orig), vdir, dm)
        row = rr["runs"][0]
        tf_res["vs_orig_f32kv_faoff"][tag] = row
        print(f"  {tag:30s} | NLL={row['mean_nll']:.4f} KL={row['mean_kl']:.4f} max|d|={row['max_abs_err']:.3f} top1={row['top1_match']}/128", flush=True)

    rf = run_fa("tf_mix700_fast_vs_exact", tf_cfg(Path(models["q6_to_q4_only"]["path"]), "q8_0", "on", ref_p=ref_mix700_ex),
                Path(packets["mix700"]["dir"]), "q8")
    tf_res["vs_mix700_exact"]["fast"] = rf["runs"][0]
    row = rf["runs"][0]
    print(f"  mix700 fast vs exact            | KL={row['mean_kl']:.6f} max|d|={row['max_abs_err']:.4f} top1={row['top1_match']}/128", flush=True)

    # Experiment 4: Independent 48-task eval with new_tokens=512 (no truncation!)
    print("\n=== Experiment 4: Independent 48-task eval (new_tokens=512, FA=ON, no LoRA) ===", flush=True)
    items = (
        [("python", t, chat_ids(tok, t["prompt"])) for t in eval_data["python"]]
        + [("math", t, chat_ids(tok, t["prompt"])) for t in eval_data["math"]]
        + [("general", t, chat_ids(tok, t["prompt"])) for t in eval_data["general"]]
    )
    reqs_eval = [{"id": t["id"], "profile": 2, "tokens": ids} for _, t, ids in items]
    eval_specs = [
        ("orig_f16kv_faon", MODEL, None, "f16", "on", "q8"),
        ("orig_q8kv_faon", MODEL, None, "q8_0", "on", "q8"),
        ("ffn80_q3im_q6q4_q8kv", Path(models["ffn80_q3im_q6q4"]["path"]), None, "q8_0", "on", "q8"),
        ("ffn80_q2im_q8kv", Path(models["ffn80_q2im"]["path"]), None, "q8_0", "on", "q8"),
        ("apw_v02_base_q8kv", MODEL, V02_NATIVE_DIR, "q8_0", "on", "q8"),
        ("apw_v04_mix700_q6q4_q8kv", Path(models["q6_to_q4_only"]["path"]), Path(packets["mix700"]["dir"]), "q8_0", "on", "q8"),
        ("apw_v04_mix850_q6q4_q8kv", Path(models["q6_to_q4_only"]["path"]), Path(packets["mix850"]["dir"]), "q8_0", "on", "q8"),
    ]
    eval_recs = {}
    eval_sum = {}
    exp_m = {t["id"]: t["expected"] for t in eval_data["math"]}
    for tag, mpath, vdir, kv, fa, dm in eval_specs:
        cfg = {"model": str(mpath), "adapters": [], "context": 1024, "batch": 512, "ubatch": 512,
               "type_k": kv, "type_v": kv, "flash_attn": fa, "new_tokens": 512, "warm_tokens": 8,
               "stop_eos": True, "requests": reqs_eval}
        res = run_fa(f"ev_{tag}", cfg, vdir, dm, timeout=1200)
        by_id = {r["id"]: r["text"] for r in res["runs"]}
        recs = []
        py_ok = py_syn = m_strict = m_last = m_cot = g_ok = 0
        for dom, t, _ in items:
            ans = by_id[t["id"]]
            if dom == "python":
                ok, reason = run_python_task(ans, t["tests"])
                py_ok += int(ok)
                py_syn += int("SyntaxError" in reason)
            elif dom == "math":
                ok, reason = grade_short(t, ans)
                m_strict += int(ok)
                if len(ans) > 40:
                    m_cot += 1
                nums = re.findall(r"-?\d+(?:\.\d+)?", ans)
                last_ok = bool(nums and nums[-1] == exp_m[t["id"]])
                m_last += int(last_ok)
                recs.append({"id": t["id"], "domain": dom, "correct": ok, "last_num_correct": last_ok, "reason": reason, "response": ans})
                continue
            else:
                ok, reason = grade_short(t, ans)
                g_ok += int(ok)
            recs.append({"id": t["id"], "domain": dom, "correct": ok, "reason": reason, "response": ans})
        eval_recs[tag] = recs
        eval_sum[tag] = {
            "python": py_ok, "python_syntax_err": py_syn,
            "math_strict": m_strict, "math_last_num": m_last, "math_cot": m_cot,
            "general": g_ok,
            "continuous_peak_bytes": res["continuous_vram"]["continuous_peak_local"],
        }
        print(f"  {tag:28s} | py={py_ok:2d}/16 (syn={py_syn}) | math_last={m_last:2d}/16 (cot={m_cot:2d}) | gen={g_ok:2d}/16 | {res['continuous_vram']['continuous_peak_local']/1e9:.3f}GB", flush=True)

    # Paired lost vs orig_f16kv_faon
    ref_map = {}
    for r in eval_recs["orig_f16kv_faon"]:
        ref_map[r["id"]] = r.get("last_num_correct", r["correct"]) if r["domain"] == "math" else r["correct"]
    for tag, recs in eval_recs.items():
        lost = {"python": 0, "math": 0, "general": 0}
        for r in recs:
            cur = r.get("last_num_correct", r["correct"]) if r["domain"] == "math" else r["correct"]
            if ref_map[r["id"]] and not cur:
                lost[r["domain"]] += 1
        eval_sum[tag]["lost_vs_orig_f16kv"] = lost

    summary = {
        "runner_fa_sha256": sha256_file(RUNNER_FA),
        "cuda_dll_fa_sha256": sha256_file(FA_BIN / "ggml-cuda.dll"),
        "model_sizes": models,
        "packets": packets,
        "bench_ctx512": bench512,
        "bench_ctx8192": bench8k,
        "teacher_forcing": tf_res,
        "eval_48_512tok": eval_sum,
    }
    (OUT / "apw_v04_fa_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (OUT / "apw_v04_eval_records.json").write_text(json.dumps(eval_recs, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\nSaved apw_v04_fa_summary.json and apw_v04_eval_records.json", flush=True)
    print("Cleaning up temp files in", TMP, flush=True)
    shutil.rmtree(TMP, ignore_errors=True)


if __name__ == "__main__":
    main()
