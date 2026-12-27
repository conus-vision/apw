"""Lossless sorted-block delta codec for exact FP16 bit patterns.

Coordinate permutations can live in host RAM; payload remains on the GPU.
This codec preserves its FP16 input exactly. Converting a GGUF model to FP16
is a separate preprocessing step and is NOT a lossless conversion of GGUF.
"""
import numpy as np

def ordered_keys(raw):
    raw = np.asarray(raw, dtype=np.uint16)
    return np.where(raw & 0x8000, ~raw, raw ^ 0x8000).astype(np.uint16)

def from_keys(keys):
    keys = np.asarray(keys, dtype=np.uint16)
    return np.where(keys & 0x8000, keys ^ 0x8000, ~keys).astype(np.uint16)

def pack(values, bits):
    values = np.asarray(values, dtype=np.uint32).ravel()
    if bits == 0:
        return np.zeros(4, np.uint8)
    # Byte-array bit packing; four guard bytes permit a safe GPU word read.
    out = np.zeros((values.size * bits + 7)//8 + 4, np.uint8)
    pos = np.arange(values.size, dtype=np.uint64) * bits
    byte = (pos >> 3).astype(np.int64)
    shift = (pos & 7).astype(np.uint32)
    shifted = values << shift
    for j in range((bits+14)//8):
        np.bitwise_or.at(out, byte+j, ((shifted >> (8*j)) & 255).astype(np.uint8))
    return out

def unpack(packed, bits, count):
    if bits == 0:
        return np.zeros(count, np.uint32)
    pos = np.arange(count, dtype=np.uint64)*bits
    byte = (pos >> 3).astype(np.int64)
    shift = (pos & 7).astype(np.uint32)
    word = np.zeros(count, np.uint32)
    for j in range((bits+14)//8):
        word |= packed[byte+j].astype(np.uint32) << (8*j)
    return (word >> shift) & ((1 << bits)-1)

def prepare(raw, block):
    assert raw.size % block == 0 and block & (block-1) == 0
    keys = ordered_keys(raw).reshape(-1, block)
    perm = np.argsort(keys, axis=1, kind='stable').astype(np.uint16)
    sorted_keys = np.take_along_axis(keys, perm, axis=1)
    delta = np.zeros(sorted_keys.shape, np.uint16)
    delta[:,1:] = np.diff(sorted_keys, axis=1)
    return sorted_keys[:,0].copy(), delta, perm

def sizes(base, delta, perm, bits):
    block = delta.shape[1]
    ne = int(np.count_nonzero(delta >= (1 << bits)))
    payload = base.nbytes + (delta.size*bits+7)//8 + 4 + ne*4 + (base.size+1)*4
    map_bytes = (delta.size*(block.bit_length()-1)+7)//8 + 4
    return {'block':block,'delta_bits':bits,'n':delta.size,'exception_count':ne,
            'exception_fraction':ne/delta.size,'payload_bytes':payload,
            'map_bytes':map_bytes,'total_bytes':payload+map_bytes,
            'payload_bpw':payload*8/delta.size,'map_bpw':map_bytes*8/delta.size,
            'total_bpw':(payload+map_bytes)*8/delta.size}

def encode(raw, block, bits):
    base, delta, perm = prepare(raw, block)
    ei = np.flatnonzero(delta.ravel() >= (1 << bits))
    counts = np.bincount(ei//block, minlength=base.size)
    offsets = np.concatenate(([0], np.cumsum(counts))).astype(np.uint32)
    # Each exception fits one 32-bit word: 16-bit position + full 16-bit delta.
    exceptions = ((delta.ravel()[ei].astype(np.uint32) << 16) | (ei % block).astype(np.uint32))
    obj = {'base':base,'low':pack(delta & ((1 << bits)-1), bits),
           'exceptions':exceptions,'offsets':offsets,
           'map':pack(perm, block.bit_length()-1),'block':block,'bits':bits,'n':raw.size}
    obj['stats'] = sizes(base, delta, perm, bits)
    return obj

def decode(obj):
    block, n, bits = obj['block'], obj['n'], obj['bits']
    delta = unpack(obj['low'], bits, n).reshape(-1, block)
    for j in range(len(obj['base'])):
        ex = obj['exceptions'][obj['offsets'][j]:obj['offsets'][j+1]]
        delta[j, ex & 65535] = ex >> 16
    keys = (np.cumsum(delta, axis=1, dtype=np.uint32) + obj['base'][:,None]).astype(np.uint16)
    raw = from_keys(keys)
    perm = unpack(obj['map'], block.bit_length()-1, n).reshape(-1,block)
    result = np.empty_like(raw)
    np.put_along_axis(result, perm, raw, axis=1)
    return result.ravel()
