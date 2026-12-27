"""Stream all GGUF tensors into two 512 MiB FP32-bit-pattern sets."""
from pathlib import Path
import ctypes as ct,json,time
import numpy as np
import gguf
from search_channel_groups import MODEL,OUT

def run():
    lib=ct.CDLL(str(Path(__file__).resolve().parent/'q4_value_set.dll'))
    lib.values_add.argtypes=[ct.c_void_p,ct.c_void_p,ct.c_size_t]
    lib.values_add_repeated.argtypes=[ct.c_void_p,ct.c_void_p,ct.c_void_p,ct.c_size_t]
    lib.values_count.argtypes=[ct.c_void_p,ct.c_size_t];lib.values_count.restype=ct.c_uint64
    seen=np.zeros(2**26,np.uint64);repeated=np.zeros_like(seen);reader=gguf.GGUFReader(MODEL);count=0;types={};start=time.perf_counter()
    result={'status':'running','parameters':0,'tensors':len(reader.tensors),'bitset_bytes':seen.nbytes+repeated.nbytes,
       'definition':'Distinct FP32 bit patterns after gguf reference dequantization; +0 and -0 are separate if present.'}
    for i,t in enumerate(reader.tensors):
        if t.tensor_type.name=='F32':
            arrays=[np.ascontiguousarray(t.data).view(np.float32).ravel()]
        else:
            block,packed=gguf.GGML_QUANT_SIZES[t.tensor_type];a=t.data.reshape(-1,packed)
            arrays=(gguf.quants.dequantize(a[j:j+32768],t.tensor_type).astype(np.float32).ravel() for j in range(0,len(a),32768))
        for values in arrays:
            bits=np.ascontiguousarray(values).view(np.uint32);lib.values_add_repeated(seen.ctypes.data,repeated.ctypes.data,bits.ctypes.data,len(bits));count+=len(bits)
        types[t.tensor_type.name]=types.get(t.tensor_type.name,0)+int(t.n_elements)
        if (i+1)%16==0:
            print('MODEL_VALUES',i+1,'/',len(reader.tensors),'parameters',count,'seconds',round(time.perf_counter()-start,1),flush=True)
    unique=int(lib.values_count(seen.ctypes.data,len(seen)))
    repeat_groups=int(lib.values_count(repeated.ctypes.data,len(repeated)))
    result.update(status='completed',parameters=count,unique_fp32_values=unique,
       extra_occurrences=count-unique,fixed_global_reference_bits=(unique-1).bit_length(),
       groups_with_repetitions=repeat_groups,singleton_groups=unique-repeat_groups,
       parameters_by_type=types,seconds=time.perf_counter()-start)
    assert count==sum(t.n_elements for t in reader.tensors)
    (OUT/'whole_model_value_counts.json').write_text(json.dumps(result,indent=2));print('WHOLE_MODEL_DONE',result,flush=True)

if __name__=='__main__':run()
