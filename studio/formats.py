"""Write a standalone GGUF or native CUDA packets for the fixed Llama checkpoint."""
import hashlib
import io
import struct

import numpy as np

from .planner import ASSETS, GROUPS, MODEL, SIZES

HEADER = struct.Struct("<8s16I8Q")


def digest(path, check):
    h = hashlib.sha256()
    with path.open("rb") as source:
        while block := source.read(8 << 20):
            check()
            h.update(block)
    return h.hexdigest()


def variant(row, bits):
    return ASSETS / "domain_quant_cache" / f"{row['name']}_Q{bits}_K.bin"


def scores(row):
    return ASSETS / "group_quant_cache" / (row["name"] + ".scores.npy")


def checked_bytes(path, expected):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Checksum mismatch for {path.name}")
    return data


def build_gguf(reader, rows, plan, path, progress, check):
    import gguf

    with MODEL.open("rb") as src:
        header = bytearray(src.read(reader.data_offset))
    if header[:4] != b"GGUF" or reader.alignment != 32:
        raise ValueError("Unexpected GGUF header")
    segments = []
    cursor = 0
    for t in reader.tensors:
        cursor = (cursor + 31) // 32 * 32
        bits = plan["bits"].get(t.name, 4)
        typ, size = t.tensor_type, t.n_bytes
        if bits < 4:
            typ = getattr(gguf.GGMLQuantizationType, f"Q{bits}_K")
            size = GROUPS * SIZES[bits]
        p = t.field.offset + 8 + len(t.name.encode()) + 4 + 8 * len(t.shape)
        struct.pack_into("<IQ", header, p, int(typ), cursor)
        segments.append((t, bits, reader.data_offset + cursor, size))
        cursor += size
    if reader.data_offset + cursor != plan["output_bytes"]:
        raise ValueError("Unexpected GGUF size")
    h = hashlib.sha256()
    temp = path.with_suffix(".partial")
    try:
        with temp.open("xb") as out, MODEL.open("rb") as src:
            def write(data):
                out.write(data)
                h.update(data)

            write(header)
            for t, bits, pos, size in segments:
                check()
                write(bytes(pos - out.tell()))
                if bits < 4:
                    row = rows[t.name]
                    write(checked_bytes(variant(row, bits), row["sha256"][str(bits)]))
                else:
                    src.seek(t.data_offset)
                    left = size
                    while left:
                        check()
                        data = src.read(min(left, 8 << 20))
                        if not data:
                            raise ValueError(f"Truncated tensor {t.name}")
                        write(data)
                        left -= len(data)
                if out.tell() != pos + size:
                    raise ValueError(f"Wrong length for {t.name}")
                progress("gguf", 15 + int(38 * out.tell() / plan["output_bytes"]))
        progress("verify", 54)
        if digest(temp, check) != h.hexdigest():
            raise ValueError("GGUF readback failed")
        temp.rename(path)
        return dict(bytes=path.stat().st_size, sha256=h.hexdigest(), counts=plan["counts"])
    finally:
        temp.unlink(missing_ok=True)


def group_levels(a, b, required, check):
    """a,b are marginal error per byte for Q4 -> Q3 and Q3 -> Q2.

    Skip Q3 when it is above the line from Q4 to Q2. Find the smallest
    float32 price meeting the byte budget, keeping tied groups together.
    """
    skip = a > b
    joint = (34 * a[skip] + 26 * b[skip]) / 60
    a[skip] = b[skip] = joint
    if not np.isfinite(b).all() or not np.isfinite(a).all() or a.min() < 0:
        raise ValueError("Invalid group costs")
    if not 0 < required <= 60 * a.size:
        raise ValueError("Infeasible packet budget")
    # IEEE 754 bit ordering is monotone for finite nonnegative floats.
    lo, hi = 0, int(np.float32(b.max()).view(np.uint32))
    while lo < hi:
        check()
        mid = (lo + hi) // 2
        price = np.uint32(mid).view(np.float32)
        saved = 34 * np.count_nonzero(a <= price) + 26 * np.count_nonzero(b <= price)
        if saved < required:
            lo = mid + 1
        else:
            hi = mid
    price = np.uint32(hi).view(np.float32)
    return np.uint8(3) - (a <= price).astype(np.uint8) - (b <= price).astype(np.uint8)


def determine_groups(rows, plan, progress, check):
    weights = np.array(plan["config"]["weights"], np.float64)
    weights /= np.array([r["error"] for r in rows.values()])[:, :, 2].sum(axis=0)
    a = np.empty((len(rows), GROUPS), dtype=np.float32)
    b = np.empty_like(a)
    for i, row in enumerate(rows.values()):
        check()
        raw = checked_bytes(scores(row), row["scores_sha256"])
        err = np.load(io.BytesIO(raw), allow_pickle=False)
        if err.shape != (GROUPS, 4, 4):
            raise ValueError("Unexpected calibration shape")
        q2, q3 = np.einsum("gdb,d->bg", err[:, :3, 1:3], weights)
        a[i], b[i] = q3 / 34, (q2 - q3) / 26
        progress("groups", 15 + int(12 * i / len(rows)))
    return group_levels(a, b, plan["raw_saving"], check)


def packet(ids, k, n, arrays):
    """Native LVRAM01 packet without ANS, restoration patches or row indexes."""
    if len(ids) * 256 != k * n or len(ids) % 32:
        raise ValueError("Unexpected group layout")
    masks = ids.reshape(-1, 32)
    sums = np.stack([(masks == j).sum(axis=1) for j in range(4)], axis=1)
    ranks = np.zeros_like(sums, dtype="<u4")
    ranks[1:] = np.cumsum(sums[:-1], axis=0)
    maps = np.bitwise_or.reduce(ids.reshape(-1, 4) << np.array([0, 2, 4, 6], np.uint8), axis=1)
    counts = sums.sum(axis=0).tolist()
    payload = bytearray()
    offsets = []
    for j in range(4):
        payload.extend(bytes(-len(payload) % 8))
        offsets.append(len(payload))
        if counts[j]:
            payload.extend(arrays[j][ids == j].tobytes())
    out = bytearray(264)
    starts = []
    for section in (maps.tobytes(), ranks.tobytes(), b"", b"", payload):
        out.extend(bytes(-len(out) % 256))
        starts.append(len(out))
        out.extend(section)
    out.extend(bytes(-len(out) % 256))
    HEADER.pack_into(out, 0, b"LVRAM01\0", 1, k, n, len(ids), 0, 0, 0, 0,
                     *counts, *offsets, *starts, len(payload), len(payload), len(out))
    return out


def build_apw(by_name, rows, plan, path, progress, check):
    import json

    levels = determine_groups(rows, plan, progress, check)
    temp = path.with_suffix(".partial")
    temp.mkdir()
    records = []
    for i, row in enumerate(rows.values()):
        check()
        name = row["name"]
        t = by_name[name]
        ids = levels[i]
        arrays = {3: np.asarray(t.data).reshape(-1, 144)}
        for bits in (2, 3):
            if np.any(ids == bits - 1):
                raw = checked_bytes(variant(row, bits), row["sha256"][str(bits)])
                arrays[bits - 1] = np.frombuffer(raw, np.uint8).reshape(GROUPS, SIZES[bits])
        data = packet(ids, int(t.shape[0]), int(t.shape[1]), arrays)
        dst = temp / (name + ".lvw")
        dst.write_bytes(data)
        expected = hashlib.sha256(data).hexdigest()
        if digest(dst, check) != expected:
            raise ValueError(f"Packet readback failed for {name}")
        records.append(dict(name=name, bytes=len(data), sha256=expected))
        progress("apw", 28 + int(30 * (i + 1) / len(rows)))
    total = sum(r["bytes"] for r in records)
    if total > plan["output_bytes"]:
        raise ValueError("Exceeded packet budget")
    meta = dict(mode="native", source_sha256=plan["source_sha256"], records=records, total_bytes=total)
    manifest = temp / "manifest.json"
    manifest.write_text(json.dumps(meta, indent=2), encoding="utf8")
    checksum = digest(manifest, check)
    temp.rename(path)
    return dict(bytes=total, sha256=checksum, counts={str(k): int((levels == k-1).sum()) for k in SIZES})


def materialize(plan, catalog, path, progress, check):
    import gguf

    reader = gguf.GGUFReader(MODEL)
    by_name = {t.name: t for t in reader.tensors}
    rows = {r["name"]: r for r in catalog["tensors"]}
    for name in rows:
        t = by_name[name]
        if t.tensor_type.name != "Q4_K" or t.n_bytes != GROUPS * 144:
            raise ValueError(f"Unexpected source tensor {name}")
    if plan["config"]["format"] == "gguf":
        return build_gguf(reader, rows, plan, path, progress, check)
    return build_apw(by_name, rows, plan, path, progress, check)
