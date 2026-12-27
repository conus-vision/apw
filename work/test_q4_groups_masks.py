"""Edge cases: empty residues, zero scales, nested rules, duplicate counters."""
import ctypes as ct
import json
from pathlib import Path
import numpy as np
import gguf
from search_channel_groups import MODEL, OUT
from q4_combined_codec import model, pack_codes
from q4_peeling_masks import code_masks, numeric_masks, packed4, unpacked4
from q4_hierarchy_codecs import train_grammar, grammar_encode

def run():
    reader=gguf.GGUFReader(MODEL)
    tensor=next(t for t in reader.tensors if t.name=='blk.15.ffn_down.weight')
    raw=tensor.data.reshape(-1,144)[:4].copy()
    rng=np.random.default_rng(73)
    fixtures={'real':raw,'constant_code':raw.copy(),'all_symbols':raw.copy(),'zero_scales':raw.copy()}
    fixtures['constant_code'][:,16:]=pack_codes(np.full(1024,7,np.uint8))
    fixtures['all_symbols'][:,16:]=pack_codes(np.arange(1024,dtype=np.uint16).astype(np.uint8)&15)
    fixtures['zero_scales'][:,:16]=0
    fixtures['zero_scales'][:,16:]=rng.integers(0,256,(4,128),dtype=np.uint8)
    checked=[]
    for name,a in fixtures.items():
        f,_=model(a,'rans_zero_scale')
        for kind in (0,1,2):
            for k in (1,4,8,15):
                result=code_masks(a,k,kind,f)
                assert result['bit_exact']
                checked.append(f'{name}/code/{kind}/{k}')
        result=numeric_masks(a,(1,4))
        assert all(r['bit_exact'] for r in result['variants'])
        if name=='zero_scales':assert result['variants'][0]['exception_codes']>0
        checked.append(f'{name}/numeric')
        for kind in (0,1,2):
            rules=train_grammar(a,kind)
            _,result=grammar_encode(a,kind,rules)
            assert result['bit_exact']
            checked.append(f'{name}/grammar/{kind}')
    for n in (0,1,3,16,33):
        a=rng.integers(0,16,n,dtype=np.uint8)
        assert np.array_equal(unpacked4(packed4(a),n),a)
    lib=ct.CDLL(str(Path(__file__).with_name('q4_value_set.dll')))
    lib.values_add_repeated.argtypes=[ct.c_void_p,ct.c_void_p,ct.c_void_p,ct.c_size_t]
    lib.values_count.argtypes=[ct.c_void_p,ct.c_size_t];lib.values_count.restype=ct.c_uint64
    seen=np.zeros(1024,np.uint64);repeated=np.zeros_like(seen)
    a=np.array([0,1,63,64,63,127,65535,0,63],np.uint32)
    for part in (a[:4].copy(),a[4:].copy()):
        lib.values_add_repeated(seen.ctypes.data,repeated.ctypes.data,part.ctypes.data,len(part))
    assert lib.values_count(seen.ctypes.data,len(seen))==6
    assert lib.values_count(repeated.ctypes.data,len(repeated))==2
    result={'status':'passed','codec_cases':len(checked),'cases':checked,'odd_nibble_cases':5,'repeat_counter_cross_batch':True}
    (OUT/'q4_groups_masks_edge_tests.json').write_text(json.dumps(result,indent=2))
    print('EDGE_TESTS_PASSED',len(checked),flush=True)

if __name__=='__main__':run()
