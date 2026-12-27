"""Allocate whole GGUF tensors to minimize calibration error for a given byte budget."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
PACKAGE = REPO.parent
MODEL = Path(os.environ.get("APW_MODEL", PACKAGE / "models/Llama-3.1-8B-Instruct-Q4_K_M.gguf")).resolve()
ASSETS = Path(os.environ.get("APW_ASSET_WORK", PACKAGE / "research/snapshot/work")).resolve()
RUNS = Path(os.environ.get("APW_STUDIO_RUNS", PACKAGE / "studio-runs")).resolve()
SOURCE_SHA = "667b0c1932bc6ffc593ed1d03f895bf2dc8dc6df21db3042284a6f4416b06a29"
SOURCE_BYTES = 4_920_738_944
DOMAINS = ("programming", "arithmetic", "general_knowledge")
SIZES = {2: 84, 3: 110, 4: 144}
DEFAULT = dict(weights=[3, 3, 0], saving=8, vram_mb=None, max_lost=0, tests=32, format="gguf")
GROUPS = 229376
FFN_BYTES = 80 * GROUPS * 144
# Upper bound per native packet: header, map, rank index, stream and file padding.
PACKET_OVERHEAD = 512 + GROUPS * 3 // 4 + 3 * 8 + 256
APW_WORKSPACE = 168_000_000  # Approximate extra scratch space for stock prefill.


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def settings(raw):
    if not isinstance(raw, dict) or set(raw) - DEFAULT.keys():
        raise ValueError("Unknown plan fields")
    cfg = {**DEFAULT, **raw}
    if cfg["format"] not in ("gguf", "apw"):
        raise ValueError("Select GGUF or APW")
    weights = cfg["weights"]
    if (type(weights) is not list or len(weights) != len(DOMAINS)
            or any(type(n) is not int or n not in range(4) for n in weights) or not any(weights)):
        raise ValueError("Select at least one domain. Priorities range from 0 to 3.")
    for key, lo, hi in [("saving", 1, 22), ("max_lost", 0, 32), ("tests", 1, 32)]:
        if type(cfg[key]) is not int or not lo <= cfg[key] <= hi:
            raise ValueError(f"{key} must be between {lo} and {hi}")
    if cfg["max_lost"] > cfg["tests"]:
        raise ValueError("Allowed regressions exceed the number of tests")
    limit = cfg["vram_mb"]
    if limit is not None and (type(limit) is not int or not 1 <= limit <= 99999):
        raise ValueError("Use a positive whole number of decimal MB for the VRAM limit")
    return cfg


def allocate(costs, required, width_bytes=144):
    """Exact multiple-choice knapsack in two-byte units per 256 weights."""
    costs = np.asarray(costs, dtype=float)
    n = len(costs)
    if costs.shape != (n, 3) or not np.isfinite(costs).all() or np.any(costs < 0):
        raise ValueError("Invalid calibration costs")
    width = n * ((width_bytes-84)//2) + 1
    if not 0 <= required < width:
        raise ValueError("Requested size is below this model's attainable minimum")
    best = np.full(width, np.inf)
    best[0] = 0
    choices = np.empty((n, width), dtype=np.uint8)
    for i, row in enumerate(costs):
        current = best + row[0]
        choices[i].fill(4)
        for bits, stride in [(3, (width_bytes-110)//2), (2, (width_bytes-84)//2)]:
            trial = best[:-stride] + row[4 - bits]
            better = trial < current[stride:]
            current[stride:][better] = trial[better]
            choices[i, stride:][better] = bits
        best = current
    col = required + int(np.argmin(best[required:]))
    bits = []
    for layer in reversed(choices):
        value = int(layer[col])
        bits.append(value)
        col -= (width_bytes - SIZES[value]) // 2 if value != 4 else 0
    if col:
        raise RuntimeError("Invalid allocation")
    return bits[::-1]


def plan(raw, catalog=None):
    cfg = settings(raw)
    cat = read(HERE / "catalog.json") if catalog is None else catalog
    tensors = cat["tensors"]
    if cat["source_sha256"] != SOURCE_SHA or cat["domains"] != list(DOMAINS):
        raise ValueError("Calibration belongs to another model or domain order")
    # The pinned checkpoint has equal-size FFN tensors. Preserve Q6, attention and embeddings.
    groups = tensors[0]["groups"]
    if len(tensors) != 80 or groups != 229376 or any(t["groups"] != groups for t in tensors):
        raise ValueError("Unexpected FFN layout")
    costs = np.asarray([t["error"] for t in tensors])
    # Normalize each task by its total Q2 error, avoiding an implicit preference for one task.
    normalized = costs / costs[:, :, 2].sum(axis=0)[None, :, None]
    weighted = np.einsum("tdb,d->tb", normalized, cfg["weights"])
    baseline = cat["baseline_vram"]
    apw = cfg["format"] == "apw"
    overhead = len(tensors) * PACKET_OVERHEAD if apw else 0
    workspace = APW_WORKSPACE if apw else 0
    required = math.ceil(SOURCE_BYTES * cfg["saving"] / 100)
    if cfg["vram_mb"] is not None:
        required = max(required, baseline + workspace - cfg["vram_mb"] * 1_000_000)
    max_save = groups * 60 * len(tensors) - overhead
    if required > max_save:
        raise ValueError(f"VRAM limit is too low. Estimated minimum is {math.ceil((baseline+workspace-max_save)/1e6)} MB.")
    if apw:
        return dict(config=cfg, original_bytes=SOURCE_BYTES, output_bytes=FFN_BYTES-required,
                    saving_pct=100*required/SOURCE_BYTES, estimated_vram=baseline+workspace-required,
                    baseline_vram=baseline, source_sha256=SOURCE_SHA, raw_saving=required+overhead)
    bits = allocate(weighted, math.ceil(required / (groups * 2)))
    saved = sum((144 - SIZES[b]) * groups for b in bits)
    selected = {t["name"]: b for t, b in zip(tensors, bits)}
    if len(selected) != 80:
        raise ValueError("Duplicate tensor in catalog")
    return dict(config=cfg, bits=selected, counts={str(k): bits.count(k) for k in SIZES},
                original_bytes=SOURCE_BYTES, output_bytes=SOURCE_BYTES - saved,
                saving_pct=100 * saved / SOURCE_BYTES, estimated_vram=baseline - saved,
                baseline_vram=baseline, source_sha256=SOURCE_SHA)
