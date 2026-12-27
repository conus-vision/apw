"""Exact numeric grouping, empty residues, predictors, radix tails, and recursive rules."""
import json
import numpy as np
import gguf
from search_channel_groups import MODEL,OUT
from q4_weight_tree import keys,prepare,train_rules,encode_prepared,decode,MODES

def run():
    reader=gguf.GGUFReader(MODEL);raw=next(t for t in reader.tensors if t.name=='blk.15.ffn_down.weight').data.reshape(-1,144)[:4].copy()
    f=np.load(OUT/'q4_global_statistics_tables.npz')['universal'].copy();cases=0
    constant=raw.copy();constant[:,16:]=0
    fixtures=[raw[:1],raw,constant]
    for a in fixtures:
        values=gguf.quants.dequantize(a,gguf.GGMLQuantizationType.Q4_K)
        lower,upper=int(keys(values).min()),int(keys(values).max())
        candidates=[np.array([],np.uint32),keys(np.array([-.01,0,.01],np.float32)),np.unique(keys(values).ravel()),np.array([0xffffffff,12],np.uint32),np.array([0xffffffff,32],np.uint32),np.array([0xfffffffe,16,1,lower,upper],np.uint32)]
        for cuts in candidates:
            p=prepare(a,cuts,f,verify_values=True);rules=train_rules(p)
            for mode in MODES:
                data,_=encode_prepared(p,cuts,f,mode,rules);got=decode(data);assert np.array_equal(got,a);cases+=1
    result={'status':'passed','roundtrips':cases,'includes':f'All {len(MODES)} residual codecs; constant and ordinary codes; exact grid/FP32 verification; deep leaves, polynomial boundaries, and empty residuals; non-power-of-two radix bases and short runs.'}
    (OUT/'q4_weight_tree_edge_tests.json').write_text(json.dumps(result,indent=2));print('WEIGHT_TREE_TESTS',result,flush=True)

if __name__=='__main__':run()
