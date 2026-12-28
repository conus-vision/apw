"""Select and test precision using measured activations from a local checkpoint."""
from __future__ import annotations

import hashlib
import math
import secrets
import shutil
import struct
import subprocess
import time

import numpy as np

from . import engine
from .formats import digest, packet
from .models import MODEL, PINNED, PROBE, discover, inspect
from .planner import (APW_WORKSPACE, DOMAINS, HERE, PACKET_OVERHEAD, RUNS, SIZES, SOURCE_SHA,
                      allocate, plan, read, settings)

SUBJECTS = {s["id"]:s for s in read(HERE / "subjects.json")}
SHARED = {"saving", "format", "vram_mb", "max_lost", "tests", "min_bits"}


def inventory():
    library = {}
    for key,(path,label,source) in discover().items():
        info, issue = inspect(path)
        max_pct = 0
        if info:
            limit = (info["width"]-84)*info["groups"]*len(info["matrices"])
            max_pct = min(22,100*limit//info["size"])
            if not max_pct:
                issue = "Less than 1% of this model can be saved"
        if key == PINNED:
            max_pct = 22
        public = dict(id=key, name=label, source=source, bytes=info["size"] if info else None,
                      arch=info["arch"] if info else "", maximum=max_pct, issue=issue,
                      apw=key==PINNED and path==MODEL, preview=key==PINNED and not info)
        library[key] = (path,info,public)
    return library


def choices(library):
    return dict(models=[r[2] for r in library.values()],
                subjects=[{k:s[k] for k in ("id","label","group")} for s in SUBJECTS.values()])


def prepare(raw, library):
    """Normalize the UI and CLI inputs. Preserve the frozen three-domain test path."""
    if not isinstance(raw,dict):
        raise ValueError("Invalid configuration")
    if "subjects" not in raw:
        return plan(raw)
    if set(raw) - SHARED - {"model","subjects","example"}:
        raise ValueError("Unknown build settings")
    key = raw.get("model",PINNED)
    if not isinstance(key,str) or key not in library:
        raise ValueError("Model unavailable. Refresh the local library.")
    path,info,model = library[key]
    chosen = raw["subjects"]
    if (not isinstance(chosen,dict) or not chosen or set(chosen)-SUBJECTS.keys()
            or any(type(v)!=int or not 1<=v<=3 for v in chosen.values())):
        raise ValueError("Select at least one listed domain and use priorities from 1 to 3.")
    example = raw.get("example","")
    if not isinstance(example,str) or len(example)>1000 or "\0" in example:
        raise ValueError("Use at most 1,000 characters in your task example.")
    example = example.strip()
    values = {k:raw[k] for k in SHARED if k in raw}
    if key==PINNED and path==MODEL and not example and set(chosen)<=set(DOMAINS):
        return plan(dict(values,weights=[chosen.get(d,0) for d in DOMAINS]))
    if not info or model["issue"]:
        raise ValueError(model["issue"] or "Install the matching GGUF to calibrate these domains.")
    if values.get("format")=="apw" and not model["apw"]:
        raise ValueError("APW packets require the packaged Llama 3.1 model. Use GGUF for other models.")
    cfg = settings({"tests":4, **values})
    cfg.pop("weights")
    if cfg["tests"]>4:
        raise ValueError("Live calibration has four checks per domain. Choose 1 to 4.")
    cfg.update(model=key,subjects={s:chosen[s] for s in SUBJECTS if s in chosen},example=example)
    if cfg["saving"]>model["maximum"]:
        raise ValueError(f"Choose a target of {model['maximum']}% or less for this model.")
    count = len(info["matrices"])
    groups, width = info["groups"], info["width"]
    apw = cfg["format"]=="apw"
    extra = PACKET_OVERHEAD*count if apw else 0
    baseline = 5536481280 if key==PINNED else info["size"]+850_000_000
    scratch = APW_WORKSPACE if apw else 0
    required = math.ceil(info["size"]*cfg["saving"]/100)
    if cfg["vram_mb"]:
        required = max(required, baseline+scratch-cfg["vram_mb"]*1_000_000)
    if required+extra>(width-84)*groups*count:
        raise ValueError("VRAM target is below this model's estimated minimum. Raise it or remove the limit.")
    return dict(config=cfg,mode="live",model_name=model["name"],baseline_vram=baseline,
                estimated_vram=baseline+scratch-required,original_bytes=info["size"],
                output_bytes=(width*groups*count if apw else info["size"])-required,
                raw_saving=required+extra,eligible=count,saving_pct=100*required/info["size"])


def preview(raw, library):
    p = prepare(raw,library)
    if p.get("mode")=="live":
        missing = None if PROBE.is_file() else "studio-probe.exe"
    else:
        missing = engine.missing(p,read(HERE/"catalog.json"))
    return dict(p,missing=missing)


def workload(cfg):
    examples, questions = [], []
    for key, weight in cfg["subjects"].items():
        s = SUBJECTS[key]
        examples.append(dict(weight=weight,text=s["example"]))
        for i,(question,expected,other) in enumerate(s["questions"][:cfg["tests"]]):
            questions.append(dict(id=f"{key}_{i}",domain=key,question=question,expected=expected,other=other))
    if cfg["example"]:
        examples.append(dict(weight=sum(cfg["subjects"].values()),text=cfg["example"]))
    return examples,questions


def invoke(directory, name, config, check, packets=None):
    config_path = directory/(name+".config.json")
    result = directory/(name+".json")
    engine.save(config_path,config)
    env = engine.environment(packets)
    log = directory/(name+".log")
    check()
    with log.open("wb") as output:
        proc = subprocess.Popen([str(PROBE),config_path.name,result.name],cwd=directory,env=env,
                                stdout=output,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
        try:
            deadline = time.monotonic()+1800
            while True:
                check()
                if time.monotonic()>deadline:
                    raise TimeoutError("Probe timed out. See "+log.name)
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
        message = log.read_bytes()[-1000:].decode("utf8",errors="replace")
        tail = message.rpartition("Studio: ")[2].strip() if "Studio: " in message else "Check model compatibility and free GPU memory."
        raise RuntimeError(f"{tail} See {log.name}")
    return read(result)


def assign(p, info, baseline):
    rows = info["matrices"]
    costs = [baseline["costs"][t["name"]] for t in rows]
    width = info["width"]
    bits = allocate(costs, math.ceil(p["raw_saving"]/(2*info["groups"])),width)
    selected = {t["name"]:b if b!=4 else 0 for t,b in zip(rows,bits)}
    saved = sum((width-SIZES[b])*info["groups"] for b in bits if b!=4)
    if saved<p["raw_saving"]:
        raise ValueError("Insufficient savings")
    p.update(selection=selected, counts={"original":bits.count(4),"2":bits.count(2),"3":bits.count(3)})
    if p["config"]["format"]=="gguf":
        p["output_bytes"]=info["size"]-saved
    return selected


def write_gguf(directory,source,info,p,check):
    path = directory/"candidate.gguf"
    tmp = directory/"candidate.partial"
    blocks = {r["name"]: directory/"blocks"/f"{i}.bin" for i,r in enumerate(info["matrices"])}
    h = hashlib.sha256()
    with source.open("rb") as src, tmp.open("xb") as out:
        header = bytearray(src.read(info["start"]))
        cursor = 0
        for r in info["tensors"]:
            b = p["selection"].get(r["name"])
            typ = {2:10,3:11}[b] if b else r["typ"]
            struct.pack_into("<IQ",header,r["pos"],typ,cursor)
            cursor += info["groups"]*SIZES[b] if b else r["size"]
        if cursor+len(header)!=p["output_bytes"]:
            raise ValueError("Unexpected tensor offsets")
        def emit(data):
            out.write(data)
            h.update(data)
        emit(header)
        for r in info["tensors"]:
            check()
            b = p["selection"].get(r["name"])
            if b:
                data = blocks[r["name"]].read_bytes()
                if len(data)!=info["groups"]*SIZES[b]:
                    raise ValueError("Invalid quantized block length")
                emit(data)
            else:
                src.seek(info["start"]+r["offset"])
                left = r["size"]
                while left:
                    check()
                    data = src.read(min(left,8<<20))
                    if not data:
                        raise ValueError("Truncated source model")
                    emit(data)
                    left -= len(data)
    if digest(tmp,check)!=h.hexdigest() or tmp.stat().st_size!=p["output_bytes"]:
        raise ValueError("GGUF verification failed")
    tmp.rename(path)
    return path,dict(sha256=h.hexdigest(),bytes=path.stat().st_size,counts=p["counts"])


def write_packets(directory,source,info,p,check):
    path = directory/"candidate.apw"
    tmp = directory/"candidate.partial"
    tmp.mkdir()
    records = []
    with source.open("rb") as f:
        for i,r in enumerate(info["matrices"]):
            check()
            name = r["name"]
            bits = p["selection"][name] or 4
            if bits==4:
                f.seek(info["start"]+r["offset"])
                data = f.read(r["size"])
            else:
                data = (directory/"blocks"/f"{i}.bin").read_bytes()
            matrix = np.frombuffer(data,np.uint8).reshape(info["groups"],SIZES[bits])
            ids = np.full(info["groups"],bits-1,np.uint8)
            block = packet(ids,*r["shape"],{bits-1:matrix})
            dst = tmp/(name+".lvw")
            dst.write_bytes(block)
            checksum = hashlib.sha256(block).hexdigest()
            if digest(dst,check)!=checksum:
                raise ValueError("Packet readback failed")
            records.append(dict(name=name,bytes=len(block),sha256=checksum))
    size = sum(r["bytes"] for r in records)
    if size>p["output_bytes"]:
        raise ValueError("Exceeded APW budget")
    manifest = tmp/"manifest.json"
    engine.save(manifest,dict(mode="native",source_sha256=p["source_sha256"],records=records,total_bytes=size))
    h = digest(manifest,check)
    tmp.rename(path)
    return path,dict(sha256=h,bytes=size,counts=p["counts"])


def compare(cfg, questions, before, after, packet_bytes=0):
    for row,size in [(before,0),(after,packet_bytes)]:
        if (not row.get("peak") or row["packets"]!=(80 if size else 0) or row["packet_bytes"]!=size
                or (size and not row["kernels"]) or set(row["margins"])!={q["id"] for q in questions}):
            raise ValueError("Incomplete or incompatible test run")
    details, domains, reasons = [], [], []
    for subject,weight in cfg["subjects"].items():
        a = b = lost = gained = 0
        cases = [q for q in questions if q["domain"]==subject]
        if len(cases)!=cfg["tests"]:
            raise ValueError("Incomplete checks")
        for q in cases:
            old,new = (r["margins"][q["id"]]>0 for r in (before,after))
            a += old
            b += new
            lost += old and not new
            gained += new and not old
            details.append(dict(q,was_correct=old,correct=new,original=q["expected" if old else "other"],
                                candidate=q["expected" if new else "other"]))
        domains.append(dict(domain=subject,weight=weight,before=a,after=b,lost=lost,gained=gained,total=len(cases)))
        if lost>cfg["max_lost"]:
            reasons.append(subject)
    if cfg["vram_mb"] and after["peak"]>cfg["vram_mb"]*1e6:
        reasons.append("vram")
    return dict(domains=domains,reasons=reasons,details=details,before_vram=before["peak"],after_vram=after["peak"])


def build(raw, library, progress, cancel):
    p = prepare(raw,library)
    if p.get("mode")!="live":
        return engine.build(p["config"],progress,cancel)
    cfg = p["config"]
    key = cfg["model"]
    source,info,_ = library[key]
    def check():
        if cancel.is_set():
            raise engine.Cancelled()
    with engine.gpu_slot():
        directory = RUNS/(time.strftime("%Y%m%d-%H%M%S")+"-"+secrets.token_hex(4))
        directory.mkdir()
        report = dict(status="running",mode="live",model_name=p["model_name"],config=cfg,directory=str(directory))
        try:
            if not PROBE.is_file():
                raise FileNotFoundError("Build studio-probe.exe first")
            if shutil.disk_usage(directory).free < p["output_bytes"]+info["size"]+100_000_000:
                raise OSError("Not enough disk space for intermediate tensors and output")
            progress("source",3)
            stamp = source.stat().st_mtime_ns
            actual,err = inspect(source)
            if actual!=info:
                raise ValueError(err or "Model changed. Refresh the local library.")
            sha = digest(source,check)
            if (key==PINNED and sha!=SOURCE_SHA) or (len(key)==64 and sha!=key):
                raise ValueError("Source checksum mismatch")
            p.update(source_sha256=sha)
            engine.save(directory/"plan.json",p)
            examples,questions = workload(cfg)
            records = [dict(t,absolute=info["start"]+t["offset"]) for t in info["matrices"]]
            progress("calibration",13)
            baseline = invoke(directory,"baseline",dict(model=str(source),examples=examples,questions=questions,
                                                         matrices=records),check)
            selection = assign(p,info,baseline)
            engine.save(directory/"plan.json",p)
            for r in records:
                r["bits"] = selection[r["name"]]
            (directory/"blocks").mkdir()
            progress("quantize",38)
            invoke(directory,"quantize",dict(model=str(source),matrices=records,quantize=True),check)
            progress("assemble",68)
            apw = cfg["format"]=="apw"
            writer = write_packets if apw else write_gguf
            path,artifact = writer(directory,source,info,p,check)
            report.update(path=str(path),artifact=artifact)
            progress("trial",85)
            trial = invoke(directory,"trial",dict(model=str(source if apw else path),questions=questions),
                           check,path if apw else None)
            check()
            if source.stat().st_mtime_ns!=stamp:
                raise ValueError("Source was modified during the run")
            report.update(compare(cfg,questions,baseline,trial,artifact["bytes"] if apw else 0))
            report["status"] = "rejected" if report["reasons"] else "passed"
        except engine.Cancelled:
            report["status"]="cancelled"
        except Exception as exc:
            report.update(status="error",error=str(exc))
        finally:
            for item in ("blocks","candidate.partial"):
                child = directory/item
                if child.is_dir():
                    shutil.rmtree(child)
                else:
                    child.unlink(missing_ok=True)
            engine.save(directory/"report.json",report)
        return report
