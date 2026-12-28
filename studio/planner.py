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
DEFAULT = dict(weights=[3, 3, 0], saving=8, vram_mb=None, max_lost=0, tests=32, format="gguf", min_bits=2)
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
    if type(cfg["min_bits"]) is not int or cfg["min_bits"] not in (2, 3):
        raise ValueError("min_bits must be 2 or 3")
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


def allocate(costs, required, width_bytes=144, min_bits=2):
    """Exact multiple-choice knapsack in two-byte units per 256 weights."""
    costs = np.asarray(costs, dtype=float)
    n = len(costs)
    if costs.shape != (n, 3) or not np.isfinite(costs).all() or np.any(costs < 0):
        raise ValueError("Invalid calibration costs")
    if min_bits not in (2, 3):
        raise ValueError("min_bits must be 2 or 3")
    low_size = SIZES[min_bits]
    width = n * ((width_bytes - low_size) // 2) + 1
    if not 0 <= required < width:
        raise ValueError("Requested size is below this model's attainable minimum")
    best = np.full(width, np.inf)
    best[0] = 0
    choices = np.empty((n, width), dtype=np.uint8)
    options = [(3, (width_bytes - 110) // 2)]
    if min_bits == 2:
        options.append((2, (width_bytes - 84) // 2))
    for i, row in enumerate(costs):
        current = best + row[0]
        choices[i].fill(4)
        for bits, stride in options:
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


def plan_warnings(cfg, counts=None):
    warnings = []
    if counts and counts.get("2", 0) > 0:
        if cfg["saving"] <= 5:
            warnings.append(
                f"Low target ({cfg['saving']}%) still dropped {counts['2']} matrices to Q2_K. "
                "Try min_bits=3 to avoid 2-bit layers at small reductions."
            )
        else:
            warnings.append(
                f"Plan assigns {counts['2']} matrices to Q2_K, which increases risk of cascading error."
            )
    if cfg["format"] == "apw":
        warnings.append(
            "APW packets require disk space alongside the original GGUF and only run on the pinned CUDA backend."
        )
    return warnings


def plan_alternatives(raw, catalog=None):
    """Compare the default Q2/Q3/Q4 allocation against a Q3-only guardrail at the same target."""
    base_cfg = settings(raw)
    mixed = plan({**base_cfg, "min_bits": 2}, catalog)
    result = {"mixed": mixed, "q3_only": None}
    if base_cfg["format"] == "gguf":
        try:
            result["q3_only"] = plan({**base_cfg, "min_bits": 3}, catalog)
        except ValueError:
            result["q3_only"] = None
    return result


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
                    baseline_vram=baseline, source_sha256=SOURCE_SHA, raw_saving=required+overhead,
                    warnings=plan_warnings(cfg))
    bits = allocate(weighted, math.ceil(required / (groups * 2)), min_bits=cfg["min_bits"])
    saved = sum((144 - SIZES[b]) * groups for b in bits)
    selected = {t["name"]: b for t, b in zip(tensors, bits)}
    if len(selected) != 80:
        raise ValueError("Duplicate tensor in catalog")
    counts = {str(k): bits.count(k) for k in SIZES}
    return dict(config=cfg, bits=selected, counts=counts,
                original_bytes=SOURCE_BYTES, output_bytes=SOURCE_BYTES - saved,
                saving_pct=100 * saved / SOURCE_BYTES, estimated_vram=baseline - saved,
                baseline_vram=baseline, source_sha256=SOURCE_SHA,
                warnings=plan_warnings(cfg, counts))
