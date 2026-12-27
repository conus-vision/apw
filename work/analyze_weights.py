import json, pathlib, time, collections
import numpy as np
import gguf
from delta_codec import prepare, sizes, encode, decode

ROOT = pathlib.Path(__file__).resolve().parent
OUT = ROOT.parent/'outputs'
OUT.mkdir(exist_ok=True)
MODEL = pathlib.Path.home()/'.ollama/models/blobs/sha256-667b0c1932bc6ffc593ed1d03f895bf2dc8dc6df21db3042284a6f4416b06a29'

def run():
    # Edge cases check the exact bit representation, including signed zeros,
    # infinities, subnormals and NaN payloads. No arithmetic float deltas.
    rng=np.random.default_rng(20261226)
    edge=np.arange(65536,dtype=np.uint16)
    rng.shuffle(edge)
    for b in (64,256,1024):
        for k in (0,2,4,8,12):
            c=encode(edge,b,k)
            assert np.array_equal(decode(c),edge), (b,k)
    print('All 65,536 FP16 bit patterns round-trip, 15 codec configurations',flush=True)
    reader=gguf.GGUFReader(MODEL)
    wanted=[f'blk.{layer}.{kind}.weight' for layer in (0,15,31)
            for kind in ('attn_q','attn_k','attn_v','ffn_gate')]
    results=[]
    for tensor in reader.tensors:
        if tensor.name not in wanted:
            continue
        t0=time.perf_counter()
        width=int(tensor.shape[0])
        rows=min(int(tensor.shape[1]),256)
        # Dequantize a prefix containing full rows and complete GGUF blocks.
        n=width*rows
        quant_bytes=tensor.n_bytes*n//tensor.n_elements
        data=np.ascontiguousarray(tensor.data.reshape(-1)[:quant_bytes])
        fp32=gguf.quants.dequantize(data,tensor.tensor_type).ravel()[:n]
        raw=fp32.astype(np.float16).view(np.uint16)
        assert np.all(np.isfinite(raw.view(np.float16)))
        roundtrip=True
        candidates=[]
        for b in (32,64,128,256,512,1024):
            base,delta,perm=prepare(raw,b)
            for k in (0,1,2,3,4,5,6,7,8,10,12):
                candidates.append(sizes(base,delta,perm,k))
        best=min(candidates,key=lambda c:c['payload_bytes'])
        packed=encode(raw,best['block'],best['delta_bits'])
        roundtrip=bool(np.array_equal(raw,decode(packed)))
        assert roundtrip
        results.append({'tensor':tensor.name,'shape_sample':[rows,width],
                        'gguf_type':tensor.tensor_type.name,'original_gguf_bpw':quant_bytes*8/n,
                        'source':'local Llama 3.1 8B GGUF, dequantized to FP32 then rounded to FP16',
                        'fp16_roundtrip_bit_exact':roundtrip,
                        'fp16_conversion_max_absolute_error':float(np.max(np.abs(fp32-raw.view(np.float16).astype(np.float32)))),
                        'candidates':candidates,'best_payload':best})
        print(json.dumps({'tensor':tensor.name,'best':best,'seconds':round(time.perf_counter()-t0,2)}),flush=True)
    # Full q projection is used for timing, not a tiled synthetic repetition.
    tensor=next(t for t in reader.tensors if t.name=='blk.15.attn_q.weight')
    fp32=gguf.quants.dequantize(tensor.data,tensor.tensor_type).ravel()
    raw=fp32.astype(np.float16).view(np.uint16)
    np.save(ROOT/'llama_q_fp16_bits.npy',raw)
    metadata={'model':'local Llama 3.1 8B Q4_K_M','tensor':tensor.name,
              'shape':[int(tensor.shape[1]),int(tensor.shape[0])],
              'original_gguf_bytes':int(tensor.n_bytes),'fp16_bytes':raw.nbytes,
              'sampled_tensors':len(results),'sampled_weights':sum(r['candidates'][0]['n'] for r in results),
              'scope':'Layer microbenchmark; not whole-model inference; FP16 reference is derived from already-quantized weights.',
              'results':results}
    (OUT/'compression_analysis.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    print('Saved full real matrix:',metadata['shape'],raw.nbytes,flush=True)

if __name__=='__main__': run()
