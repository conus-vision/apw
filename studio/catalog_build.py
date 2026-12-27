"""Summarize the private per-group calibration without publishing weight data."""
import json
from pathlib import Path

import numpy as np

from .planner import ASSETS, DOMAINS, HERE, PACKAGE, REPO, SOURCE_SHA, read


def main():
    outputs = REPO / "outputs"
    hashes = {r["path"]: r["sha256"] for r in read(PACKAGE / "manifests/package_manifest.json")["files"]}
    def digest(path: Path):
        return hashes[path.relative_to(PACKAGE).as_posix()]
    benchmark = read(outputs / "llama_vram_v2_final_bench_summary.json")
    layout = read(outputs / "group_sensitivity_manifest.json")
    tensors = []
    for t in layout["tensors"]:
        name = t["name"]
        file = ASSETS / "group_quant_cache" / (name + ".scores.npy")
        import hashlib
        if hashlib.sha256(file.read_bytes()).hexdigest() != digest(file):
            raise ValueError(f"Calibration checksum differs for {name}")
        scores = np.load(file, mmap_mode="r", allow_pickle=False)
        if scores.shape != (t["groups"], 4, 4):
            raise ValueError(name)
        error = scores[:, :3, 3:0:-1].sum(axis=0, dtype=np.float64)
        hashes_by_bits = {str(b): digest(ASSETS / "domain_quant_cache" / f"{name}_Q{b}_K.bin") for b in [2, 3]}
        tensors.append(dict(name=name, groups=t["groups"], error=error.tolist(), sha256=hashes_by_bits,
                            scores_sha256=digest(file)))
    result = dict(source_sha256=SOURCE_SHA, domains=DOMAINS, tensors=tensors,
                  tokenizer_sha256=digest(ASSETS / "vram_pack/tokenizer.json"),
                  baseline_vram=benchmark["original"]["max_observed_vram"])
    (HERE / "catalog.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
