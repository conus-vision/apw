"""Read GGUF metadata without loading the weights or running model code."""
import hashlib
import json
import os
import struct
from collections import Counter
from pathlib import Path

from .planner import MODEL, PACKAGE, SOURCE_BYTES, SOURCE_SHA

PROBE = PACKAGE / "runtime/windows-x64/bin/studio-probe.exe"
FOLDER = Path(os.environ.get("APW_MODELS_DIR", PACKAGE / "models")).resolve()
STORE = Path(os.environ.get("OLLAMA_MODELS", Path.home()/".ollama/models")).resolve()
PINNED = "llama31"
# GGML types with dequantizers in the pinned runner. Bytes per 256 weights.
WIDTH = {0:1024,1:512,2:144,3:160,6:176,7:192,8:272,12:144,13:176,14:210,30:512}
ARCH = {"llama","qwen2","qwen3","qwen35","gemma2","gemma3","gemma4","mistral3","phi3"}
SCALAR = {0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}


def layout(path):
    size = path.stat().st_size
    with path.open("rb") as f:
        def unpack(fmt):
            fmt = "<"+fmt
            return struct.unpack(fmt, f.read(struct.calcsize(fmt)))
        def string():
            n, = unpack("Q")
            if n > 2**20:
                raise ValueError("Invalid GGUF string")
            return f.read(n).decode("utf8")
        def skip(typ, count):
            if count > 50_000_000:
                raise ValueError("Invalid metadata length")
            if typ == 8:
                for _ in range(count):
                    n, = unpack("Q")
                    if n > size:
                        raise ValueError("Invalid string length")
                    f.seek(n, 1)
            else:
                f.seek(SCALAR[typ]*count, 1)
        magic, version, nt, nk = unpack("4sIQQ")
        if magic != b"GGUF" or version not in (2,3) or not 1<=nt<=100000 or nk>100000:
            raise ValueError("Expected a single GGUF v2 or v3 model")
        info = {}
        for _ in range(nk):
            key = string()
            typ, = unpack("I")
            if key in ("general.architecture","general.name") and typ == 8:
                info[key] = string()
            elif key in ("general.alignment","split.count") and typ in (2,4):
                info[key], = unpack("H" if typ==2 else "I")
            elif key.endswith(".pooling_type"):
                raise ValueError("Embedding models are not supported")
            elif typ == 9:
                skip(*unpack("IQ"))
            else:
                skip(typ,1)
        arch = info.get("general.architecture","")
        if info.get("split.count",1)!=1 or info.get("general.alignment",32)!=32:
            raise ValueError("Requires one GGUF with 32-byte alignment")
        if arch not in ARCH:
            raise ValueError(f"Unsupported architecture: {arch[:40] or 'unknown'}")
        tensors = []
        for _ in range(nt):
            name = string()
            nd, = unpack("I")
            if not 1<=nd<=4:
                raise ValueError("Invalid tensor shape")
            shape = unpack("Q"*nd)
            pos = f.tell()
            typ,offset = unpack("IQ")
            tensors.append(dict(name=name, shape=shape, pos=pos, typ=typ, offset=offset))
        start = (f.tell()+31)//32*32
        if start > 256*1024**2 or len(set(t["name"] for t in tensors))!=nt:
            raise ValueError("Unexpected tensor directory")
        tensors.sort(key=lambda t:t["offset"])
        if tensors[0]["offset"]!=0:
            raise ValueError("Invalid tensor start")
        eligible = []
        for i,t in enumerate(tensors):
            end = tensors[i+1]["offset"] if i+1<nt else size-start
            t["size"] = end-t["offset"]
            if t["size"]<=0 or t["offset"]%32:
                raise ValueError("Invalid tensor alignment")
            shape = t["shape"]
            if (len(shape)==2 and 256<=shape[0]<=131072 and shape[0]%256==0
                    and 64<=shape[1]<=262144 and t["typ"] in WIDTH
                    and t["name"].startswith("blk.") and t["name"].endswith(
                        (".ffn_gate.weight",".ffn_up.weight",".ffn_down.weight"))):
                groups = shape[0]*shape[1]//256
                if groups*WIDTH[t["typ"]]==t["size"] and groups%32==0:
                    eligible.append(t)
        if not eligible:
            raise ValueError("No compatible dense feed-forward matrices")
        # A uniform source type and group count permit exact byte-budget optimization.
        def signature(t):
            return t["typ"], t["size"]
        sig,n = Counter(signature(t) for t in eligible).most_common(1)[0]
        selected = [t for t in eligible if signature(t)==sig]
        if n<4 or n>512:
            raise ValueError("Unsupported number of dense matrices")
        return dict(arch=arch, size=size, start=start, tensors=tensors, matrices=selected,
                    width=WIDTH[sig[0]], groups=sig[1]//WIDTH[sig[0]])


def discover():
    """Only server-enumerated local files receive IDs. Cloud manifests have no layers."""
    result = {}
    if MODEL.is_file() and MODEL.stat().st_size == SOURCE_BYTES:
        result[PINNED] = (MODEL,"Llama 3.1 8B Instruct · Q4_K_M","APW")
    if FOLDER.is_dir():
        for path in sorted(FOLDER.glob("*.gguf")):
            if not path.is_file() or not path.resolve().is_relative_to(FOLDER):
                continue
            if PINNED in result and path.resolve()==MODEL:
                continue
            key = hashlib.sha256(str(path.resolve()).encode()).hexdigest()[:20]
            result[key] = (path.resolve(),path.stem,"GGUF")
    if (STORE/"manifests").is_dir():
        for file in sorted((STORE/"manifests").glob("*/*/*/*")):
            if not file.is_file() or file.stat().st_size>1024*1024:
                continue
            try:
                data = json.loads(file.read_text(encoding="utf8"))
                for item in data.get("layers") or []:
                    if item["mediaType"]!="application/vnd.ollama.image.model":
                        continue
                    key = item["digest"].removeprefix("sha256:")
                    if len(key)!=64 or not set(key)<=set("0123456789abcdef"):
                        continue
                    if key==SOURCE_SHA and PINNED in result:
                        continue
                    path = STORE/"blobs"/("sha256-"+key)
                    if path.is_file() and path.resolve().is_relative_to(STORE):
                        result[PINNED if key==SOURCE_SHA else key] = (path,file.parent.name+":"+file.name,"Ollama")
            except (ValueError,TypeError,KeyError,OSError,AttributeError):
                continue
    if PINNED not in result:
        result[PINNED] = (MODEL,"Llama 3.1 8B Instruct · preview","APW")
    return result


def inspect(path):
    try:
        return layout(path), None
    except (ValueError,KeyError,struct.error,OSError,OverflowError) as e:
        return None,str(e)[:120]
