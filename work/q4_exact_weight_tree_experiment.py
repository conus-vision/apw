"""Implicit numeric prefix trees, including one leaf per exact FP32 value."""
import json,gc,time
import numpy as np
import gguf
from search_channel_groups import MODEL,OUT
from q4_weight_tree_experiment import sample,baseline,bundle
from q4_weight_tree import prepare,train_rules,encode_prepared,decode,MODES
from q4_combined_codec import serialize

def run():
    reader=gguf.GGUFReader(MODEL);(train,test,held),manifest=sample(reader);f=np.load(OUT/'q4_global_statistics_tables.npz')['universal'].copy()
    report={'status':'running','scope':'Same all-layer corpus as q4_weight_tree_results.json; implicit trees store eight bytes of rule parameters. Prefix32 groups exactly equal dequantized FP32 bit patterns.','screening':[],'holdout':[],'full_validation':[]}
    path=OUT/'q4_exact_weight_tree_results.json'
    def save():path.write_text(json.dumps(report,indent=2))
    report['test_baseline']=baseline(test,f);report['holdout_baseline']=baseline(held,f);trained={}
    for bits in (12,20,32):
        cuts=np.array([0xffffffff,bits],np.uint32);p=prepare(train,cuts,f,verify_values=True);rules=train_rules(p);del p
        trained[bits]=(cuts,rules);p=prepare(test,cuts,f,verify_values=True)
        for mode in MODES[:8]:
            data,r=encode_prepared(p,cuts,f,mode,rules);assert np.array_equal(decode(data),test)
            r.update(prefix_bits=bits,bit_exact=True);report['screening'].append(r);save();print('EXACT_WEIGHT_TREE',bits,mode,r['groups'],r['bytes'],r['membership_bytes'],r['residual_bytes'],flush=True);del data
        del p;gc.collect()
    selected=min(report['screening'],key=lambda r:r['bytes']);bits=selected['prefix_bits'];mode=selected['mode'];cuts,rules=trained[bits]
    p=prepare(held,cuts,f);data,r=encode_prepared(p,cuts,f,mode,rules);assert np.array_equal(decode(data),held)
    r.update(prefix_bits=bits,bit_exact=True);report['holdout'].append(r);save();del data,p
    report['selected']={'prefix_bits':bits,'mode':mode};shared=cuts.nbytes+f.nbytes+(rules.nbytes if mode.startswith('grammar') else 0)
    for layer in (0,15,31):
        name=f'blk.{layer}.ffn_gate.weight';raw=next(t for t in reader.tensors if t.name==name).data.reshape(-1,144)
        base_records=[];tree_records=[];membership=residual=0;chunk=16384
        for start in range(0,len(raw),chunk):
            a=raw[start:start+chunk];base_data,b=serialize(a,['rans_zero_scale'],{'rans_zero_scale':f},chunk=len(a));base_records.append(base_data)
            p=prepare(a,cuts,f);data,r=encode_prepared(p,cuts,f,mode,rules);assert np.array_equal(decode(data),a)
            tree_records.append(data);membership+=r['membership_bytes'];residual+=r['residual_bytes'];del p,data
        b=bundle(base_records,21,8192);s=bundle(tree_records,29,shared)
        entry={'name':name,'source_bytes':raw.nbytes,'chunk_blocks':chunk,'baseline_bytes':len(b),'tree_bytes':len(s),'baseline_saving_pct':100*(1-len(b)/raw.nbytes),'tree_saving_pct':100*(1-len(s)/raw.nbytes),'membership_bytes':membership,'residual_bytes':residual,'bit_exact':True}
        report['full_validation'].append(entry);save();print('EXACT_WEIGHT_TREE_FULL',entry,flush=True);del b,s,base_records,tree_records
    report['status']='completed';save();print('EXACT_WEIGHT_TREE_COMPLETE',flush=True)

if __name__=='__main__':run()
