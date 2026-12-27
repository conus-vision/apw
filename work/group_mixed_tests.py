import json
import numpy as np,gguf
from group_mixed_formats import encode_chunk,decode_chunk,decode_chunk_native,values
from group_mixed_render import variant_arrays
from speculative_full_model import MODEL,OUT

def run():
    reader=gguf.GGUFReader(MODEL);t=next(x for x in reader.tensors if x.name=='blk.0.ffn_gate.weight');arrays=variant_arrays(t)
    with np.load(OUT/'domain_compression_frequency_tables.npz') as f:models={k:f[k] for k in f.files}
    rng=np.random.default_rng(82);count=0
    for n in [1,3,256,1001]:
        for mode in [0,1,2,3,4]:
            ids=rng.integers(0,4,n,dtype=np.uint8) if mode==4 else np.full(n,mode,np.uint8)
            parts=[v[:n] for v in arrays];blob=encode_chunk(parts,ids,'context_rans',models)
            native,ni=decode_chunk_native(blob,models);got,ii=decode_chunk(blob,models);expected=np.empty((n,256),np.float16)
            for k in range(4):
                assert np.array_equal(native[k],parts[k][ids==k])
                if (ids==k).any():expected[ids==k]=values(parts[k][ids==k],k)
            assert np.array_equal(ids,ni) and np.array_equal(ids,ii) and np.array_equal(got.view(np.uint16),expected.view(np.uint16));count+=1
    (OUT/'group_mixed_codec_tests.json').write_text(json.dumps(dict(passed=True,cases=count,native_bytes_verified=True,fp16_render_verified=True),indent=2))
    print('GROUP_NATIVE_AND_RENDER_TESTS_PASS',count,flush=True)

if __name__=='__main__':run()
