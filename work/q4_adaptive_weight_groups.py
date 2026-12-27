"""Choose a different exact rule inside every numeric leaf/support subgroup."""
import json,gc
import numpy as np
import gguf
from search_channel_groups import MODEL,OUT
from q4_weight_tree_experiment import sample,baseline,bundle
from q4_weight_tree import keys,prepare,encode_prepared,decode
from q4_combined_codec import serialize

def run():
    reader=gguf.GGUFReader(MODEL);(train,test,held),manifest=sample(reader);f=np.load(OUT/'q4_global_statistics_tables.npz')['universal'].copy()
    training_keys=np.sort(keys(gguf.quants.dequantize(train,gguf.GGMLQuantizationType.Q4_K)).ravel());variants=[]
    for depth in (1,2,4,6,8,10,12):
        cuts=np.unique(training_keys[np.floor(np.arange(1,2**depth)*len(training_keys)/2**depth).astype(np.int64)]);variants.append((f'quantile_{depth}',cuts))
    for bits in (12,20,32):variants.append((f'prefix_{bits}',np.array([0xffffffff,bits],np.uint32)))
    rules=np.empty((0,2),np.uint8);report={'status':'running','screening':[],'holdout':[],'full_validation':[],
      'rules':'Per leaf/support subgroup: native nibble packing, minimum-bit packing, constant, exact arithmetic progression mod16, repeated pattern, constant plus exact exceptions, packed Zstd, delta Zstd, byte Zstd. Tags/lengths and outer compression all counted.'}
    path=OUT/'q4_adaptive_weight_group_results.json'
    def save():path.write_text(json.dumps(report,indent=2))
    report['test_baseline']=baseline(test,f)
    for name,cuts in variants:
        p=prepare(test,cuts,f);data,r=encode_prepared(p,cuts,f,'adaptive',rules);assert np.array_equal(decode(data),test)
        r.update(name=name,bit_exact=True);report['screening'].append(r);save();print('ADAPTIVE_LEAF',name,r['bytes'],r['residual_bytes'],flush=True);del p,data;gc.collect()
    selected=min(report['screening'],key=lambda r:r['bytes']);cuts=dict(variants)[selected['name']];report['selected']=selected['name']
    p=prepare(held,cuts,f);data,r=encode_prepared(p,cuts,f,'adaptive',rules);assert np.array_equal(decode(data),held)
    r.update(name=selected['name'],bit_exact=True);report['holdout'].append(r);save();del p,data
    name='blk.15.ffn_down.weight';raw=next(t for t in reader.tensors if t.name==name).data.reshape(-1,144);base_records=[];tree_records=[];shared=cuts.nbytes+f.nbytes
    for start in range(0,len(raw),16384):
        a=raw[start:start+16384];data,_=serialize(a,['rans_zero_scale'],{'rans_zero_scale':f},chunk=len(a));base_records.append(data)
        p=prepare(a,cuts,f);data,r=encode_prepared(p,cuts,f,'adaptive',rules);assert np.array_equal(decode(data),a);tree_records.append(data);del p,data
    b=bundle(base_records,21,8192);s=bundle(tree_records,29,shared)
    r={'name':name,'source_bytes':raw.nbytes,'baseline_bytes':len(b),'tree_bytes':len(s),'baseline_saving_pct':100*(1-len(b)/raw.nbytes),'tree_saving_pct':100*(1-len(s)/raw.nbytes),'bit_exact':True}
    report['full_validation'].append(r);report['status']='completed';save();print('ADAPTIVE_LEAF_COMPLETE',r,flush=True)

if __name__=='__main__':run()
