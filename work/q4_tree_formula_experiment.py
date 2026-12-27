"""Infer compact integer formulas for all split thresholds from cross-layer weights."""
import json,gc
import numpy as np
import gguf
from search_channel_groups import MODEL,OUT
from q4_weight_tree_experiment import sample,baseline
from q4_weight_tree import keys,prepare,encode_prepared,decode,formula_thresholds
from q4_combined_codec import pack_codes

def run():
    reader=gguf.GGUFReader(MODEL);(train,test,held),manifest=sample(reader);f=np.load(OUT/'q4_global_statistics_tables.npz')['universal'].copy()
    data=np.sort(keys(gguf.quants.dequantize(train,gguf.GGMLQuantizationType.Q4_K)).ravel());rules=np.empty((0,2),np.uint8)
    result={'status':'running','description':'Integer Bernstein-polynomial boundary formulas, fitted from training quantiles. No stored node list; deterministic integer arithmetic.','screening':[],'holdout':[],'specs':{}}
    path=OUT/'q4_tree_formula_results.json'
    def save():path.write_text(json.dumps(result,indent=2))
    result['test_baseline']=baseline(test,f)
    for degree in (1,3):
        control=data[np.rint(np.arange(degree+1)*(len(data)-1)/degree).astype(np.int64)]
        for groups in (16,256,4096):
            spec=np.r_[np.array([0xfffffffe,groups,degree],np.uint32),control];name=f'polynomial_{degree}_groups_{groups}';result['specs'][name]=spec.tolist()
            p=prepare(test,spec,f)
            for mode in ('conditional','adaptive'):
                encoded,r=encode_prepared(p,spec,f,mode,rules);assert np.array_equal(decode(encoded),test)
                r.update(name=name,declared_groups=groups,degree=degree,bit_exact=True);result['screening'].append(r);save();print('TREE_FORMULA',name,mode,r['bytes'],r['tree_threshold_bytes'],flush=True)
            del p;gc.collect()
    chosen=min(result['screening'],key=lambda r:r['bytes']);spec=np.array(result['specs'][chosen['name']],np.uint32)
    p=prepare(held,spec,f);encoded,r=encode_prepared(p,spec,f,chosen['mode'],rules);assert np.array_equal(decode(encoded),held)
    r.update(name=chosen['name'],bit_exact=True);result['holdout'].append(r);del p,encoded
    # A positive control has repetitive raw codes despite identical numerical values.
    toy=np.zeros((1024,144),np.uint8);toy[:,16:]=pack_codes(np.tile(np.arange(4,dtype=np.uint8),1024*64))
    spec=np.array([0xffffffff,32],np.uint32);p=prepare(toy,spec,f,verify_values=True);encoded,r=encode_prepared(p,spec,f,'adaptive',rules);assert np.array_equal(decode(encoded),toy)
    assert r['saving_pct']>90;r['scope']='Synthetic zero-scale blocks with periodic native codes; not a real-model compression result.';r['bit_exact']=True;result['synthetic_positive_control']=r
    result['status']='completed';save();print('TREE_FORMULA_COMPLETE',chosen,flush=True)

if __name__=='__main__':run()
