"""Bounded, single-candidate build and paired inference checks."""
import json
import os
import re
import secrets
import shutil
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path
from threading import Event

from .formats import checked_bytes, digest, materialize, scores, variant
from .planner import (ASSETS, DOMAINS, HERE, MODEL, PACKAGE, REPO, RUNS, SOURCE_BYTES,
                      SOURCE_SHA, plan, read)

RUNNER = PACKAGE / "runtime/windows-x64/bin/llama-vram-runner.exe"
TOKENIZER = ASSETS / "vram_pack/tokenizer.json"
QUESTIONS = REPO / "outputs/group_quant_questions.json"


class Cancelled(Exception):
    pass


def save(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf8")
    temp.replace(path)


def missing(p, catalog):
    for path in (MODEL, RUNNER, TOKENIZER, QUESTIONS):
        if not path.is_file():
            return path.name
    if MODEL.stat().st_size != SOURCE_BYTES:
        return "Wrong checkpoint size"
    for row in catalog["tensors"]:
        if p["config"]["format"] == "apw":
            paths = [scores(row), variant(row, 2), variant(row, 3)]
        else:
            b = p["bits"][row["name"]]
            paths = [] if b == 4 else [variant(row, b)]
        for path in paths:
            if not path.is_file():
                return path.name
    return None


def questions(count):
    pool = read(QUESTIONS)
    result = []
    for domain in DOMAINS:
        subset = [q for q in pool if q["domain"] == domain and q["split"] == "heldout"]
        if len(subset) < count:
            raise ValueError(f"Missing questions for {domain}")
        result.extend(subset[:count])
    if len({q["id"] for q in result}) != len(result):
        raise ValueError("Duplicate question ID")
    return result


def requests_for(tasks, catalog):
    from tokenizers import Tokenizer

    tok = Tokenizer.from_buffer(checked_bytes(TOKENIZER, catalog["tokenizer_sha256"]))
    requests = []
    for key, text in tasks:
        prompt = ("<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n" + text
                  + "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n")
        ids = tok.encode(prompt, add_special_tokens=False).ids
        if ids[:1] != [128000] or len(ids) > 256:
            raise ValueError("Expected a Llama prompt of at most 256 tokens")
        requests.append(dict(id=key, profile=2, tokens=ids))
    return requests


def environment(packets):
    env = {k: v for k, v in os.environ.items()
           if not k.startswith("GGML_CUDA_VRAM") and k != "GGML_BACKEND_PATH"}
    cuda = Path(env.get("CUDA_PATH", "C:/AI/qwen38-local/tools/cuda-13.2"))
    paths = [RUNNER.parent, cuda / "bin", cuda / "bin/x64",
             Path.home() / "AppData/Local/Programs/Ollama/lib/ollama/cuda_v12"]
    env["PATH"] = os.pathsep.join([*map(str, paths), env["PATH"]])
    env["GGML_CUDA_GRAPH_CACHE_LIMIT"] = "1"
    if packets:
        env.update(GGML_CUDA_VRAM_DIR=str(packets), GGML_CUDA_VRAM_PREFILL="stock",
                   GGML_CUDA_VRAM_DECODE="stock-warp")
    return env


def validate_run(result, expected, packet_bytes):
    rows = result["runs"]
    if result["status"] != "completed" or [r["id"] for r in rows] != expected or not rows:
        raise RuntimeError("Runner returned incomplete or unexpected answers")
    samples = [result["loaded"], result["warmed"], *(r["memory"] for r in rows)]
    for sample in samples:
        if not sample.get("local_used") or sample.get("dxgi_status") != 0:
            raise RuntimeError("DXGI local memory measurements are unavailable")
        if (sample.get("sidecar_tensors") != (80 if packet_bytes else 0)
                or sample.get("sidecar_resident") != packet_bytes):
            raise RuntimeError("Unexpected APW packet count or size")
    if packet_bytes and not samples[-1].get("host_mat_enqueues"):
        raise RuntimeError("APW kernels did not run")
    return dict(peak=max(m["local_used"] for m in samples),
                answers={r["id"]: r["text"] for r in rows})


def run_model(directory, name, artifact, requests, check, tokens=48):
    packets = artifact if artifact.is_dir() else None
    cfg = dict(model=str(MODEL if packets else artifact), context=512, batch=256, ubatch=128,
               new_tokens=tokens, warm_tokens=8, stop_eos=True, adapters=[], requests=requests)
    config = directory / (name + ".config.json")
    result = directory / (name + ".json")
    save(config, cfg)
    log = directory / (name + ".log")
    check()
    with log.open("wb") as out:
        proc = subprocess.Popen([str(RUNNER), config.name, result.name], cwd=directory, stdout=out,
                                stderr=subprocess.STDOUT, env=environment(packets),
                                creationflags=subprocess.CREATE_NO_WINDOW)
        deadline = time.monotonic() + 600
        try:
            while True:
                check()
                if time.monotonic() > deadline:
                    raise TimeoutError(f"Runner timed out. See {log.name}")
                try:
                    code = proc.wait(timeout=0.5)
                    break
                except subprocess.TimeoutExpired:
                    pass
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
    if code:
        raise RuntimeError(f"Runner failed ({code}). See {log.name}")
    size = read(packets / "manifest.json")["total_bytes"] if packets else 0
    return validate_run(read(result), [r["id"] for r in requests], size)


def normalize(text, domain):
    value = re.sub(r"^" + chr(96)*3 + r"(?:python|text)?\s*\n", "", text.strip())
    value = value.strip(chr(96)).strip()
    value = " ".join(value.split())
    if domain == "programming":
        return re.sub(r",\s*", ",", value)
    return value.removesuffix(".").casefold()


def compare(cfg, cases, baseline, trial):
    reasons, results, details = [], [], []
    for domain, weight in zip(DOMAINS, cfg["weights"]):
        subset = [q for q in cases if q["domain"] == domain]
        if len(subset) != cfg["tests"]:
            raise ValueError("Incomplete test set")
        before = after = lost = gained = 0
        for q in subset:
            key = q["id"]
            expected = q["choices"]["ABCD".index(q["answer"])]
            a, b = baseline["answers"][key], trial["answers"][key]
            reference = normalize(expected, domain)
            old = normalize(a, domain) == reference
            new = normalize(b, domain) == reference
            before += old
            after += new
            lost += old and not new
            gained += new and not old
            details.append(dict(id=key, domain=domain, question=q["question"], expected=expected,
                                original=a, candidate=b, was_correct=old, correct=new))
        if weight and lost > cfg["max_lost"]:
            reasons.append(domain)
        results.append(dict(domain=domain, weight=weight, before=before, after=after, lost=lost,
                            gained=gained, total=len(subset)))
    if cfg["vram_mb"] is not None and trial["peak"] > cfg["vram_mb"] * 1_000_000:
        reasons.append("vram")
    return dict(domains=results, reasons=reasons, before_vram=baseline["peak"],
                after_vram=trial["peak"], details=details)


@contextmanager
def gpu_slot():
    """Prevent overlapping comparisons from two Studio launchers in this package."""
    RUNS.mkdir(parents=True, exist_ok=True)
    with (RUNS / ".gpu.lock").open("a+b") as handle:
        if os.name == "nt":
            import msvcrt
            handle.seek(0)
            try:
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as exc:
                raise RuntimeError("Another APW Studio session is using the GPU") from exc
        yield


def build(raw, progress=lambda stage, pct: None, cancel=None):
    cancel = cancel or Event()

    def check():
        if cancel.is_set():
            raise Cancelled()

    cat = read(HERE / "catalog.json")
    p = plan(raw, cat)
    issue = missing(p, cat)
    if issue:
        raise FileNotFoundError(issue)
    with gpu_slot():
        return _build(p, cat, progress, check)


def _build(p, cat, progress, check):
    cfg = p["config"]
    directory = RUNS / (time.strftime("%Y%m%d-%H%M%S") + "-" + secrets.token_hex(4))
    directory.mkdir(parents=True)
    path = directory / ("candidate.gguf" if cfg["format"] == "gguf" else "candidate.apw")
    report = dict(directory=str(directory), config=cfg, status="running")
    try:
        save(directory / "plan.json", p)
        progress("source", 3)
        if shutil.disk_usage(directory).free < p["output_bytes"] + 100_000_000:
            raise OSError("Insufficient disk space")
        if digest(MODEL, check) != SOURCE_SHA:
            raise ValueError("Source model checksum mismatch")
        cases = questions(cfg["tests"])
        requests = requests_for([(q["id"], q["question"] +
                                 "\nGive only the exact answer/output, without explanation.")
                                 for q in cases], cat)
        progress("layout", 10)
        check()
        report["artifact"] = materialize(p, cat, path, progress, check)
        report["path"] = str(path)
        progress("baseline", 60)
        baseline = run_model(directory, "baseline", MODEL, requests, check)
        progress("trial", 79)
        trial = run_model(directory, "trial", path, requests, check)
        check()
        report.update(compare(cfg, cases, baseline, trial))
        report["status"] = "rejected" if report["reasons"] else "passed"
    except Cancelled:
        report["status"] = "cancelled"
    except Exception as exc:
        report.update(status="error", error=str(exc))
    finally:
        # Only the incomplete packets in the newly created run belong to this job.
        partial = directory / "candidate.partial"
        if partial.is_dir():
            shutil.rmtree(partial)
        save(directory / "report.json", report)
    return report


def ask(directory, prompt):
    """Use an evaluated build, checking the manifest before loading its weights."""
    import tempfile

    directory = Path(directory).resolve()
    report = read(directory / "report.json")
    if report["status"] != "passed":
        raise ValueError("This build did not pass its checks")
    is_apw = report["config"]["format"] == "apw"
    path = directory / ("candidate.apw" if is_apw else "candidate.gguf")
    check = lambda: None
    manifest = path / "manifest.json" if is_apw else path
    if digest(manifest, check) != report["artifact"]["sha256"]:
        raise ValueError("Artifact checksum mismatch")
    cat = read(HERE / "catalog.json")
    if is_apw:
        if digest(MODEL, check) != SOURCE_SHA:
            raise ValueError("Source model checksum mismatch")
        records = read(manifest)["records"]
        names = {r["name"] for r in cat["tensors"]}
        if {r["name"] for r in records} != names or {p.stem for p in path.glob("*.lvw")} != names:
            raise ValueError("Unexpected APW packet set")
        for row in records:
            if digest(path / (row["name"] + ".lvw"), check) != row["sha256"]:
                raise ValueError("Packet checksum mismatch")
    with gpu_slot(), tempfile.TemporaryDirectory(dir=directory) as work:
        if report.get("mode") == "live":
            from .live import invoke
            return invoke(Path(work), "ask", dict(model=str(MODEL if is_apw else path), prompt=prompt),
                          check, path if is_apw else None)["text"]
        requests = requests_for([("prompt", prompt)], cat)
        return run_model(Path(work), "ask", path, requests, check, 192)["answers"]["prompt"]
