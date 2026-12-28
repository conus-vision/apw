"""APW v0.3 control benchmarks, independent eval, teacher-forcing logits, and Q6/KV alternatives.

Runs sequentially on GPU with apw-controls-runner.exe (continuous 1 ms DXGI peak polling).
Leaves original GGUF, runtime/windows-x64/bin, and prior outputs untouched.
"""
from __future__ import annotations

import ctypes as ct
import hashlib
import json
import os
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
PROFILES = PACKAGE / "data/profiles"
RUNTIME_BIN = PACKAGE / "runtime/windows-x64/bin"
RUNNER = HERE / "apw-controls-build/apw-controls-runner.exe"
PROBE = RUNTIME_BIN / "studio-probe.exe"
TOKENIZER_PATH = ASSETS / "vram_pack/tokenizer.json"
NATIVE_DIR = ASSETS / "llama_vram_native"
DOM_CACHE = ASSETS / "domain_quant_cache"
BUDGET_CACHE = ASSETS / "v2_budget_cache"
BUDGET3_GGUF = ASSETS / "llama_vram_v2_q6_to_q3.gguf"
TMP = ASSETS / "v03_tmp"
TMP.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(HERE))
from apw_v03_eval_suite import grade_short, run_python_task

_dll_dirs = []
for d in [PACKAGE / "runtime/quantizer", RUNTIME_BIN]:
    if d.is_dir():
        _dll_dirs.append(os.add_dll_directory(str(d)))
_qlib = ct.CDLL(str(PACKAGE / "runtime/quantizer/ggml-base.dll"))
_qlib.ggml_quantize_chunk.argtypes = [ct.c_int, ct.c_void_p, ct.c_void_p, ct.c_int64, ct.c_int64, ct.c_int64, ct.c_void_p]
_qlib.ggml_quantize_chunk.restype = ct.c_size_t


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


def quantize_tensor_to(t: gguf.ReaderTensor, target: gguf.GGMLQuantizationType, out_path: Path, imatrix: np.ndarray | None = None) -> Path:
    if out_path.exists():
        return out_path
    bs, size = gguf.GGML_QUANT_SIZES[target]
    cols = int(t.shape[0])
    rows = int(t.shape[1])
    imp_ptr = None
    if imatrix is not None:
        imp = np.ascontiguousarray(imatrix, np.float32)
        assert imp.shape == (cols,), f"imatrix shape {imp.shape} != ({cols},)"
        imp_ptr = imp.ctypes.data
    tmp = out_path.with_suffix(".partial")
    with tmp.open("wb") as f:
        for r0 in range(0, rows, 128):
            a = np.ascontiguousarray(gguf.quants.dequantize(t.data[r0:r0 + 128], t.tensor_type), np.float32)
            dest = np.empty(a.size // bs * size, np.uint8)
            n = _qlib.ggml_quantize_chunk(int(target), a.ctypes.data, dest.ctypes.data, 0, len(a), cols, imp_ptr)
            assert n == dest.nbytes, f"quant mismatch {n} vs {dest.nbytes}"
            f.write(dest.tobytes())
    assert tmp.stat().st_size == t.n_elements // bs * size
    tmp.replace(out_path)
    return out_path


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


def runner_env(native: bool, decode_mode: str = "q8") -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith("GGML_CUDA_VRAM") and k != "GGML_BACKEND_PATH"}
    cuda = Path(env.get("CUDA_PATH", "C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.2"))
    paths = [RUNTIME_BIN, cuda / "bin", cuda / "bin/x64", Path.home() / "AppData/Local/Programs/Ollama/lib/ollama/cuda_v12"]
    env["PATH"] = os.pathsep.join([*map(str, paths), env.get("PATH", "")])
    env["GGML_CUDA_GRAPH_CACHE_LIMIT"] = "1"
    if native:
        env.update(
            GGML_CUDA_VRAM_DIR=str(NATIVE_DIR),
            GGML_CUDA_VRAM_PREFILL="stock",
            GGML_CUDA_VRAM_DECODE=decode_mode,
        )
    return env


def run_cfg(tag: str, cfg: dict, native: bool, decode_mode: str = "q8", timeout: int = 900) -> dict:
    cfg_path = TMP / f"{tag}.config.json"
    res_path = TMP / f"{tag}.result.json"
    cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    t0 = time.monotonic()
    proc = subprocess.run(
        [str(RUNNER), str(cfg_path), str(res_path)],
        env=runner_env(native, decode_mode),
        capture_output=True, text=True, timeout=timeout,
    )
    elapsed = time.monotonic() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"{tag} failed ({proc.returncode}): {proc.stderr[-800:]} {proc.stdout[-400:]}")
    data = json.loads(res_path.read_text(encoding="utf-8"))
    data["wall_seconds"] = elapsed
    return data


def chat_ids(tok: Tokenizer, user_text: str) -> list[int]:
    prompt = (
        "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n"
        + user_text
        + "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
    )
    ids = tok.encode(prompt, add_special_tokens=False).ids
    assert ids[0] == 128000, f"missing BOS: {ids[:3]}"
    return ids


def prepare_models() -> dict[str, dict]:
    reader = gguf.GGUFReader(MODEL)
    tensors = {t.name: t for t in reader.tensors}
    ffn80 = [t.name for t in reader.tensors if t.tensor_type == gguf.GGMLQuantizationType.Q4_K and t.name.startswith("blk.") and ".ffn_" in t.name]
    assert len(ffn80) == 80
    q6_ffndown = [t.name for t in reader.tensors if t.tensor_type == gguf.GGMLQuantizationType.Q6_K and t.name.endswith(".ffn_down.weight")]
    q6_all = [t.name for t in reader.tensors if t.tensor_type == gguf.GGMLQuantizationType.Q6_K]
    assert len(q6_ffndown) == 16 and len(q6_all) == 33

    print("Building control GGUFs into", TMP, flush=True)
    models = {}

    # 1. Unweighted uniform Q3_K and Q2_K on 80 FFN matrices (from domain_quant_cache)
    rep_q3 = {n: (gguf.GGMLQuantizationType.Q3_K, DOM_CACHE / f"{n}_Q3_K.bin") for n in ffn80}
    rep_q2 = {n: (gguf.GGMLQuantizationType.Q2_K, DOM_CACHE / f"{n}_Q2_K.bin") for n in ffn80}
    models["ffn80_q3_unweighted"] = build_patched_gguf(TMP / "ffn80_q3_unweighted.gguf", rep_q3)
    models["ffn80_q2_unweighted"] = build_patched_gguf(TMP / "ffn80_q2_unweighted.gguf", rep_q2)

    # 2. Alternative: selective Q6 -> Q3 on 16 ffn_down ONLY (protect output.weight + 16 attn_v!)
    rep_sel_fd = {n: (gguf.GGMLQuantizationType.Q3_K, BUDGET_CACHE / f"{n}_Q3_K.bin") for n in q6_ffndown}
    models["sel_q6_ffndown_q3"] = build_patched_gguf(TMP / "sel_q6_ffndown_q3.gguf", rep_sel_fd)

    # 3. Alternative: 16 ffn_down Q6 -> Q3 + output.weight Q6 -> Q4 (keep 16 attn_v in Q6_K!)
    out_q4 = quantize_tensor_to(tensors["output.weight"], gguf.GGMLQuantizationType.Q4_K, TMP / "output.weight_Q4_K.bin")
    rep_sel_fd_out4 = dict(rep_sel_fd)
    rep_sel_fd_out4["output.weight"] = (gguf.GGMLQuantizationType.Q4_K, out_q4)
    models["sel_q6_ffndown_q3_out_q4"] = build_patched_gguf(TMP / "sel_q6_ffndown_q3_out_q4.gguf", rep_sel_fd_out4)

    # 4. Alternative: all 33 Q6 -> Q4
    rep_q6_q4 = {}
    for n in q6_all:
        p = out_q4 if n == "output.weight" else quantize_tensor_to(tensors[n], gguf.GGMLQuantizationType.Q4_K, TMP / f"{n}_Q4_K.bin")
        rep_q6_q4[n] = (gguf.GGMLQuantizationType.Q4_K, p)
    models["q6_to_q4_all"] = build_patched_gguf(TMP / "q6_to_q4_all.gguf", rep_q6_q4)

    # 5. Activation-weighted (imatrix-style) uniform Q3_K on 80 FFN matrices using studio-probe on diverse prose!
    # First calibrate via studio-probe on 2 diverse chunks (<384 tokens each) -> moments.bin
    eval_data = json.loads((OUT / "apw_v03_eval_dataset.json").read_text(encoding="utf-8"))
    tok = Tokenizer.from_file(str(TOKENIZER_PATH))
    prose_words = eval_data["diverse_prose"].split()
    chunks = [" ".join(prose_words[i:i + 180]) for i in (600, 820, 1040)]
    moments_path = TMP / "moments.bin"
    if not moments_path.exists():
        records = []
        for n in ffn80:
            t = tensors[n]
            records.append({"name": n, "shape": [int(t.shape[0]), int(t.shape[1])], "typ": int(t.tensor_type),
                            "size": int(t.n_bytes), "absolute": int(t.data_offset), "bits": 3})
        probe_cfg = {
            "model": str(MODEL),
            "examples": [{"weight": 1, "text": c} for c in chunks],
            "questions": [{"id": "dummy_0", "domain": "gen", "question": "What is 2+2?", "expected": "4", "other": "5"}],
            "matrices": records,
        }
        p_cfg = TMP / "imatrix_probe.config.json"
        p_res = TMP / "imatrix_probe.result.json"
        p_cfg.write_text(json.dumps(probe_cfg, indent=2), encoding="utf-8")
        print("Running studio-probe to collect activation importance weights (imatrix-style)...", flush=True)
        proc = subprocess.run([str(PROBE), str(p_cfg.name), str(p_res.name)], cwd=TMP, env=runner_env(False), capture_output=True, text=True, timeout=600)
        if proc.returncode != 0:
            raise RuntimeError(f"studio-probe calibration failed ({proc.returncode}): {proc.stderr[-600:]} {proc.stdout[-400:]}")
    raw_moments = moments_path.read_bytes()
    offset = 0
    rep_q3_im = {}
    for n in ffn80:
        cols = int(tensors[n].shape[0])
        imp = np.frombuffer(raw_moments, dtype=np.float32, count=cols, offset=offset)
        offset += cols * 4
        p = quantize_tensor_to(tensors[n], gguf.GGMLQuantizationType.Q3_K, TMP / f"{n}_Q3_K_im.bin", imatrix=imp)
        rep_q3_im[n] = (gguf.GGMLQuantizationType.Q3_K, p)
    assert offset == len(raw_moments), f"moments bytes mismatch {offset} vs {len(raw_moments)}"
    models["ffn80_q3_imatrix"] = build_patched_gguf(TMP / "ffn80_q3_imatrix.gguf", rep_q3_im)

    # Also build Q2_K imatrix for matched byte budget!
    offset = 0
    rep_q2_im = {}
    for n in ffn80:
        cols = int(tensors[n].shape[0])
        imp = np.frombuffer(raw_moments, dtype=np.float32, count=cols, offset=offset)
        offset += cols * 4
        p = quantize_tensor_to(tensors[n], gguf.GGMLQuantizationType.Q2_K, TMP / f"{n}_Q2_K_im.bin", imatrix=imp)
        rep_q2_im[n] = (gguf.GGMLQuantizationType.Q2_K, p)
    models["ffn80_q2_imatrix"] = build_patched_gguf(TMP / "ffn80_q2_imatrix.gguf", rep_q2_im)

    for k, v in models.items():
        print(f"  {k:28s}: file={v['file_bytes']/1e9:.3f}GB, weight_saved={v['weight_bytes_saved']/1e6:.1f}MB, replaced={v['replaced_tensors']}", flush=True)
    return models


def main():
    print(f"Free VRAM before benchmarks: {free_vram_mib()} MiB", flush=True)
    eval_data = json.loads((OUT / "apw_v03_eval_dataset.json").read_text(encoding="utf-8"))
    tok = Tokenizer.from_file(str(TOKENIZER_PATH))
    models = prepare_models()
    adapters = [str(PROFILES / "recovery_adapter_r8.gguf"), str(PROFILES / "expert_adapter_r8.gguf")]

    # Fixed short bench prompts matching v2 structure (2 prompts x 3 repeats)
    short_prompts = [
        ("0_prog", 0, chat_ids(tok, "Write a Python function to reverse a list without mutating the input.")[:32]),
        ("0_math", 1, chat_ids(tok, "What is 17 * 23? Show only the final integer answer.")[:31]),
    ]
    short_reqs = []
    for rep in range(3):
        for name, prof, ids in short_prompts:
            short_reqs.append({"id": f"{rep}_{name}", "profile": prof, "tokens": ids})

    # Experiment A: KV cache + continuous DXGI peak + throughput (ctx=512)
    exp_a_specs = [
        ("orig_f32kv", MODEL, False, [], "f32", "off", "q8", 0),
        ("orig_f16kv", MODEL, False, [], "f16", "off", "q8", 0),
        ("orig_q8kv", MODEL, False, [], "q8_0", "auto", "q8", 0),
        ("ffn80_q3_imatrix", Path(models["ffn80_q3_imatrix"]["path"]), False, [], "f32", "off", "q8", 2),
        ("ffn80_q2_imatrix", Path(models["ffn80_q2_imatrix"]["path"]), False, [], "f32", "off", "q8", 2),
        ("apw_base_fast_f32kv", MODEL, True, [], "f32", "off", "q8", 2),
        ("apw_fast_f32kv", MODEL, True, adapters, "f32", "off", "q8", None),
        ("apw_fast_f16kv", MODEL, True, adapters, "f16", "off", "q8", None),
        ("apw_exact_f32kv", MODEL, True, adapters, "f32", "off", "stock-warp", None),
        ("apw_sel_fd_q3_f32kv", Path(models["sel_q6_ffndown_q3"]["path"]), True, adapters, "f32", "off", "q8", None),
        ("apw_sel_fd_q3_out4_f32kv", Path(models["sel_q6_ffndown_q3_out_q4"]["path"]), True, adapters, "f32", "off", "q8", None),
        ("apw_q6_to_q4_f32kv", Path(models["q6_to_q4_all"]["path"]), True, adapters, "f32", "off", "q8", None),
        ("apw_budget3_f32kv", BUDGET3_GGUF, True, adapters, "f32", "off", "q8", None),
    ]
    print("\n=== Experiment A: Short bench + KV + continuous DXGI peak (ctx=512) ===", flush=True)
    bench_summary = {}
    for tag, mpath, native, adp, kv, fa, dmode, fixed_prof in exp_a_specs:
        reqs = [dict(r, profile=(fixed_prof if fixed_prof is not None else r["profile"])) for r in short_reqs]
        cfg = {
            "model": str(mpath), "adapters": adp, "context": 512, "batch": 256, "ubatch": 128,
            "type_k": kv, "type_v": kv, "flash_attn": fa, "new_tokens": 128, "warm_tokens": 16,
            "stop_eos": False, "requests": reqs,
        }
        try:
            res = run_cfg(f"bench_{tag}", cfg, native, dmode)
            rows = res["runs"]
            point_peak = max([res["loaded"]["local_used"], res["warmed"]["local_used"]] + [r["memory"]["local_used"] for r in rows])
            cont = res["continuous_vram"]
            bench_summary[tag] = {
                "status": "ok",
                "kv": kv,
                "fa": fa,
                "median_tps": st.median(r["tokens_per_second"] for r in rows),
                "min_tps": min(r["tokens_per_second"] for r in rows),
                "max_tps": max(r["tokens_per_second"] for r in rows),
                "median_ttft_ms": 1000.0 * st.median(r["first_token_s"] for r in rows),
                "point_peak_bytes": point_peak,
                "continuous_peak_bytes": cont["continuous_peak_local"],
                "continuous_samples": cont["continuous_samples"],
                "peak_gap_bytes": cont["continuous_peak_local"] - point_peak,
                "stage_peaks": cont["stage_peaks"],
                "nonlocal_peak_bytes": cont["continuous_peak_nonlocal"],
            }
            print(f"  {tag:26s} | {bench_summary[tag]['median_tps']:6.2f} tok/s | TTFT {bench_summary[tag]['median_ttft_ms']:5.1f} ms | pt={point_peak/1e9:.3f}GB cont={cont['continuous_peak_local']/1e9:.3f}GB (gap={bench_summary[tag]['peak_gap_bytes']/1e6:+.1f}MB)", flush=True)
        except Exception as exc:
            bench_summary[tag] = {"status": "unsupported_or_error", "error": str(exc)[:300]}
            print(f"  {tag:26s} | SKIPPED/ERROR: {str(exc)[:140]}", flush=True)

    # Experiment A2: Diverse non-repetitive prefill latency (256, 512, 1024 tokens; ctx=1536, F16 KV fits easily!)
    print("\n=== Experiment A2: Diverse non-repetitive prefill latency (ctx=1536, F16 KV) ===", flush=True)
    prose_ids = tok.encode(eval_data["diverse_prose"], add_special_tokens=False).ids
    prefill_reqs = [
        {"id": f"diverse_{n}", "profile": 2, "tokens": [128000] + prose_ids[:n - 1]}
        for n in (256, 512, 1024)
    ]
    prefill_summary = {}
    for tag, mpath, native, dmode, ubatch in [
        ("orig_f16kv_ub128", MODEL, False, "q8", 128),
        ("orig_f16kv_ub512", MODEL, False, "q8", 512),
        ("apw_fast_f16kv_ub128", MODEL, True, "q8", 128),
        ("apw_fast_f16kv_ub512", MODEL, True, "q8", 512),
        ("apw_fast_f16kv_ub1024", MODEL, True, "q8", 1024),
        ("apw_exact_f16kv_ub512", MODEL, True, "stock-warp", 512),
    ]:
        free_mb = free_vram_mib()
        if free_mb < 6200:
            prefill_summary[tag] = {"status": "skipped_low_vram", "free_mib": free_mb}
            print(f"  {tag}: skipped (free {free_mb} MiB)", flush=True)
            continue
        cfg = {
            "model": str(mpath), "adapters": [], "context": 1536, "batch": 1536, "ubatch": ubatch,
            "type_k": "f16", "type_v": "f16", "flash_attn": "off", "new_tokens": 64, "warm_tokens": 8,
            "stop_eos": False, "requests": prefill_reqs,
        }
        res = run_cfg(f"prefill_{tag}", cfg, native, dmode)
        prefill_summary[tag] = {
            "continuous_peak_bytes": res["continuous_vram"]["continuous_peak_local"],
            "stage_peaks": res["continuous_vram"]["stage_peaks"],
            "runs": [
                {"id": r["id"], "in": r["input_tokens"], "unique_tokens": len(set(r["tokens"])),
                 "ttft_ms": 1000.0 * r["first_token_s"], "tps": r["tokens_per_second"]}
                for r in res["runs"]
            ],
        }
        # Compute real prompt uniqueness separately
        for row, req in zip(prefill_summary[tag]["runs"], prefill_reqs):
            row["prompt_unique_pct"] = round(100.0 * len(set(req["tokens"])) / len(req["tokens"]), 1)
        print(f"  {tag:18s} | cont={res['continuous_vram']['continuous_peak_local']/1e9:.3f}GB | " +
              ", ".join(f"{r['id']}: TTFT={r['ttft_ms']:.0f}ms ({r['tps']:.1f}t/s)" for r in prefill_summary[tag]["runs"]), flush=True)

    # Experiment B: Independent 48-task eval (16 executable Python + 16 non-template math + 16 general/JSON/reading)
    print("\n=== Experiment B: Independent 48-task evaluation ===", flush=True)
    eval_reqs_by_prof = []
    for t in eval_data["python"]:
        eval_reqs_by_prof.append(("python", t, 0, chat_ids(tok, t["prompt"])))
    for t in eval_data["math"]:
        eval_reqs_by_prof.append(("math", t, 1, chat_ids(tok, t["prompt"])))
    for t in eval_data["general"]:
        eval_reqs_by_prof.append(("general", t, 2, chat_ids(tok, t["prompt"])))

    eval_specs = [
        ("orig_f32kv", MODEL, False, [], "f32", "q8", True),
        ("orig_f16kv", MODEL, False, [], "f16", "q8", True),
        ("ffn80_q3_unweighted", Path(models["ffn80_q3_unweighted"]["path"]), False, [], "f32", "q8", True),
        ("ffn80_q3_imatrix", Path(models["ffn80_q3_imatrix"]["path"]), False, [], "f32", "q8", True),
        ("ffn80_q2_imatrix", Path(models["ffn80_q2_imatrix"]["path"]), False, [], "f32", "q8", True),
        ("apw_base_no_lora", MODEL, True, [], "f32", "q8", True),
        ("apw_fast_with_lora", MODEL, True, adapters, "f32", "q8", False),
        ("apw_sel_fd_q3", Path(models["sel_q6_ffndown_q3"]["path"]), True, adapters, "f32", "q8", False),
        ("apw_sel_fd_q3_out4", Path(models["sel_q6_ffndown_q3_out_q4"]["path"]), True, adapters, "f32", "q8", False),
        ("apw_q6_to_q4_all", Path(models["q6_to_q4_all"]["path"]), True, adapters, "f32", "q8", False),
        ("apw_budget3", BUDGET3_GGUF, True, adapters, "f32", "q8", False),
    ]
    eval_records = {}
    eval_summary = {}
    for tag, mpath, native, adp, kv, dmode, force_base in eval_specs:
        reqs = [{"id": t["id"], "profile": (2 if force_base else prof), "tokens": ids}
                for _, t, prof, ids in eval_reqs_by_prof]
        cfg = {
            "model": str(mpath), "adapters": adp, "context": 512, "batch": 512, "ubatch": 256,
            "type_k": kv, "type_v": kv, "flash_attn": "off", "new_tokens": 256, "warm_tokens": 8,
            "stop_eos": True, "requests": reqs,
        }
        res = run_cfg(f"eval_{tag}", cfg, native, dmode, timeout=900)
        by_id = {r["id"]: r["text"] for r in res["runs"]}
        recs = []
        counts = {"python": 0, "math": 0, "general": 0}
        for dom, task, prof, _ in eval_reqs_by_prof:
            ans = by_id[task["id"]]
            if dom == "python":
                ok, reason = run_python_task(ans, task["tests"])
            else:
                ok, reason = grade_short(task, ans)
            counts[dom] += int(ok)
            recs.append({"id": task["id"], "domain": dom, "correct": ok, "reason": reason, "response": ans})
        eval_records[tag] = recs
        eval_summary[tag] = {
            "scores": counts,
            "total": sum(counts.values()),
            "continuous_peak_bytes": res["continuous_vram"]["continuous_peak_local"],
        }
        print(f"  {tag:22s} | py={counts['python']:2d}/16 math={counts['math']:2d}/16 gen={counts['general']:2d}/16 (tot={sum(counts.values()):2d}/48) | cont={res['continuous_vram']['continuous_peak_local']/1e9:.3f}GB", flush=True)

    # Paired lost/gained vs orig_f32kv
    orig_map = {r["id"]: r["correct"] for r in eval_records["orig_f32kv"]}
    for tag, recs in eval_records.items():
        lost = {d: 0 for d in ("python", "math", "general")}
        gained = {d: 0 for d in ("python", "math", "general")}
        lost_ids = []
        for r in recs:
            was = orig_map[r["id"]]
            if was and not r["correct"]:
                lost[r["domain"]] += 1
                lost_ids.append(r["id"])
            elif not was and r["correct"]:
                gained[r["domain"]] += 1
        eval_summary[tag]["lost_vs_orig"] = lost
        eval_summary[tag]["gained_vs_orig"] = gained
        eval_summary[tag]["lost_total"] = sum(lost.values())
        eval_summary[tag]["gained_total"] = sum(gained.values())
        eval_summary[tag]["lost_ids"] = lost_ids

    # Experiment C: Teacher-forced full-sequence logits on realistic diverse prose (256 in + 128 target)
    print("\n=== Experiment C: Teacher-forced full-sequence logit drift (256 in + 128 target diverse prose) ===", flush=True)
    tf_in = [128000] + prose_ids[:255]
    tf_tgt = prose_ids[255:383]
    assert len(tf_in) == 256 and len(tf_tgt) == 128
    ref_orig_logits = TMP / "ref_orig.logits"
    ref_exact_logits = TMP / "ref_exact_base.logits"
    tf_summary = {"vs_orig_f32kv": {}, "vs_apw_exact_base": {},
                  "prompt_unique_pct": round(100.0 * len(set(tf_in)) / len(tf_in), 1),
                  "target_unique_pct": round(100.0 * len(set(tf_tgt)) / len(tf_tgt), 1)}

    # Save reference logits
    def tf_cfg(mpath, kv, save_p=None, ref_p=None):
        req = {"id": "prose_tf", "profile": 2, "tokens": tf_in, "target_tokens": tf_tgt}
        if save_p:
            req["save_logits"] = str(save_p)
        if ref_p:
            req["ref_logits"] = str(ref_p)
        return {
            "model": str(mpath), "adapters": [], "context": 512, "batch": 512, "ubatch": 256,
            "type_k": kv, "type_v": kv, "flash_attn": "off", "warm_tokens": 8,
            "teacher_force": True, "requests": [req],
        }

    r0 = run_cfg("tf_ref_orig", tf_cfg(MODEL, "f32", save_p=ref_orig_logits), False, "q8")
    tf_summary["ref_orig_nll"] = r0["runs"][0]["mean_nll"]
    print(f"  orig_f32kv (ref)       | NLL={r0['runs'][0]['mean_nll']:.4f}", flush=True)

    re_ = run_cfg("tf_ref_exact_base", tf_cfg(MODEL, "f32", save_p=ref_exact_logits, ref_p=ref_orig_logits), True, "stock-warp")
    tf_summary["vs_orig_f32kv"]["apw_exact_base"] = re_["runs"][0]
    print(f"  apw_exact_base vs orig | NLL={re_['runs'][0]['mean_nll']:.4f} KL={re_['runs'][0]['mean_kl']:.4f} max|d|={re_['runs'][0]['max_abs_err']:.3f} top1={re_['runs'][0]['top1_match']}/128", flush=True)

    for tag, mpath, native, kv, dmode in [
        ("orig_f16kv", MODEL, False, "f16", "q8"),
        ("ffn80_q3_unweighted", Path(models["ffn80_q3_unweighted"]["path"]), False, "f32", "q8"),
        ("ffn80_q3_imatrix", Path(models["ffn80_q3_imatrix"]["path"]), False, "f32", "q8"),
        ("ffn80_q2_imatrix", Path(models["ffn80_q2_imatrix"]["path"]), False, "f32", "q8"),
        ("apw_fast_base", MODEL, True, "f32", "q8"),
        ("apw_sel_fd_q3_base", Path(models["sel_q6_ffndown_q3"]["path"]), True, "f32", "q8"),
        ("apw_sel_fd_q3_out4_base", Path(models["sel_q6_ffndown_q3_out_q4"]["path"]), True, "f32", "q8"),
        ("apw_q6_to_q4_base", Path(models["q6_to_q4_all"]["path"]), True, "f32", "q8"),
        ("apw_budget3_base", BUDGET3_GGUF, True, "f32", "q8"),
    ]:
        rr = run_cfg(f"tf_{tag}", tf_cfg(mpath, kv, ref_p=ref_orig_logits), native, dmode)
        row = rr["runs"][0]
        tf_summary["vs_orig_f32kv"][tag] = row
        print(f"  {tag:24s} vs orig | NLL={row['mean_nll']:.4f} KL={row['mean_kl']:.4f} max|d|={row['max_abs_err']:.3f} top1={row['top1_match']}/128", flush=True)

    # Direct fast vs exact teacher-forced parity!
    rf = run_cfg("tf_fast_vs_exact", tf_cfg(MODEL, "f32", ref_p=ref_exact_logits), True, "q8")
    tf_summary["vs_apw_exact_base"]["apw_fast_base"] = rf["runs"][0]
    row = rf["runs"][0]
    print(f"  apw_fast_base vs exact | KL={row['mean_kl']:.6f} max|d|={row['max_abs_err']:.4f} top1={row['top1_match']}/128 exact_steps={row['exact_logit_steps']}/128", flush=True)

    # Save compact summaries & detailed eval records
    summary = {
        "runner_sha256": sha256_file(RUNNER),
        "model_sizes": models,
        "bench_short_ctx512": bench_summary,
        "prefill_diverse_ctx1536": prefill_summary,
        "eval_independent_48": eval_summary,
        "teacher_forcing_prose": tf_summary,
    }
    (OUT / "apw_v03_controls_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (OUT / "apw_v03_eval_records.json").write_text(json.dumps(eval_records, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\nSaved apw_v03_controls_summary.json and apw_v03_eval_records.json", flush=True)

    # Cleanup huge temp GGUFs and logit dumps to save disk space
    print("Cleaning up temporary GGUFs & logit files in", TMP, flush=True)
    shutil.rmtree(TMP, ignore_errors=True)


if __name__ == "__main__":
    main()
