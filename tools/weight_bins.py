"""Count occupied FP32 bins for the APW lecture. Uses up to 4 GiB for the table."""
import argparse
import hashlib
import json
from pathlib import Path

import gguf
import numpy as np


def chunks(tensor):
    if tensor.tensor_type.name == "F32":
        yield tensor.data.view(np.float32).ravel()
        return
    _, width = gguf.GGML_QUANT_SIZES[tensor.tensor_type]
    blocks = tensor.data.reshape(-1, width)
    for start in range(0, len(blocks), 16384):
        yield gguf.quants.dequantize(blocks[start:start + 16384], tensor.tensor_type).astype(
            np.float32, copy=False
        ).ravel()


def measure(path):
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    reader = gguf.GGUFReader(path)
    seen = np.zeros(1 << 32, dtype=np.bool_)
    count = 0
    for tensor in reader.tensors:
        for values in chunks(tensor):
            seen[values.view(np.uint32)] = True
            count += values.size
    assert count == sum(t.n_elements for t in reader.tensors)
    # A common sign and exponent plus ten high fraction bits define one bin.
    # The low 13 bits must be recoverable for an exact representation.
    bins = seen.reshape(-1, 8192).sum(axis=1, dtype=np.int32)
    unique = int(bins.sum())
    bits = (unique - 1).bit_length()
    payload = (count * bits + 7) // 8 + 4 * unique
    return dict(
        gguf_sha256=digest, parameters=count, tensors=len(reader.tensors),
        source_bytes=path.stat().st_size, fp32_bytes=4 * count,
        distinct_fp32_patterns=unique,
        subnormal_patterns=int(seen.reshape(2, 256, -1)[:, 0, 1:].sum()),
        nonfinite_patterns=int(seen.reshape(2, 256, -1)[:, 255, :].sum()),
        bin_rule="Same FP32 sign, exponent and ten most significant fraction bits",
        occupied_bins=int(np.count_nonzero(bins)),
        bins_with_multiple_patterns=int(np.count_nonzero(bins > 1)),
        max_distinct_patterns_in_bin=int(bins.max()),
        dictionary_bits_per_index=bits, fp32_dictionary_and_packed_indices_bytes=payload,
        saving_vs_fp32_percent=100 * (1 - payload / (4 * count)),
        scope="Reference GGUF dequantization. Fixed-width ordered indices and 32-bit dictionary entries. Excludes container metadata and runtime buffers."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    args = parser.parse_args()
    print(json.dumps(measure(args.checkpoint), indent=2))
