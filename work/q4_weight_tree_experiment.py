"""Numeric trees learned from Q4 weights of all 32 layers, with nested exact residuals."""
import json,time,gc,struct
import numpy as np
import gguf
from search_channel_groups import MODEL,OUT
from q4_combined_codec import model,serialize
from q4_weight_tree import keys,prepare,train_rules,encode_prepared,decode,MODES

def bundle(records,insert,shared_size):
    shared=records[0][insert:insert+shared_size]
    assert all(r[insert:insert+shared_size]==shared for r in records)
    parts=[r[:insert]+r[insert+shared_size:] for r in records]
    offsets=np.r_[0,np.cumsum([len(p) for p in parts])].astype('<u8')
    data=struct.pack('<4sIII',b'BND1',len(records),insert,len(shared))+shared+offsets.tobytes()+b''.join(parts)
    magic,count,slot,length=struct.unpack_from('<4sIII',data);p=16;common=data[p:p+length];p+=length
    off=np.frombuffer(data,'<u8',count+1,p);p+=8*(count+1)
    for i,expected in enumerate(records):
        body=data[p+int(off[i]):p+int(off[i+1])]
        assert body[:slot]+common+body[slot:]==expected
    assert magic==b'BND1' and p+int(off[-1])==len(data)
    return data

def sample(reader):
    tensors=[t for t in reader.tensors if t.tensor_type.name=='Q4_K'];sizes=np.array([len(t.data.reshape(-1,144)) for t in tensors]);budget=16384
    quota=16+np.rint((budget-16*len(tensors))*sizes/sizes.sum()).astype(int)
    rng=np.random.default_rng(19031);parts=[[],[],[]];manifest=[]
    for t,n in zip(tensors,quota):
        a=t.data.reshape(-1,144);ids=rng.choice(len(a),3*n,replace=False)
        for split in range(3):parts[split].append(a[ids[split*n:(split+1)*n]].copy())
        manifest.append({'name':t.name,'sample_blocks_per_split':int(n),'total_blocks':len(a)})
    return [np.concatenate(p) for p in parts],manifest

def baseline(raw,f):
    data,r=serialize(raw,['rans_zero_scale'],{'rans_zero_scale':f},chunk=len(raw));del data
    return r

def run():
    reader=gguf.GGUFReader(MODEL);(train,test,held),manifest=sample(reader)
    f=np.load(OUT/'q4_global_statistics_tables.npz')['universal'].copy()
    report={'status':'running','source':'All 193 Q4_K tensors, all 32 transformer layers; Q6_K/F32 excluded.','training_blocks':len(train),'test_blocks':len(test),'holdout_blocks':len(held),
       'sampling':'Minimum per tensor plus proportional-to-weight-count allocation; three disjoint block samples in every tensor.','manifest':manifest,'screening':[],'holdout':[],'full_validation':[]}
    path=OUT/'q4_weight_tree_results.json'
    def save():path.write_text(json.dumps(report,indent=2))
    report['test_baseline']=baseline(test,f);report['holdout_baseline']=baseline(held,f);save()
    trainkeys=np.sort(keys(gguf.quants.dequantize(train,gguf.GGMLQuantizationType.Q4_K)).ravel())
    candidates={}
    for depth in (1,2,4,6,8,10,12):
        inds=np.floor(np.arange(1,2**depth)*len(trainkeys)/2**depth).astype(np.int64);cuts=np.unique(trainkeys[inds])
        ptrain=prepare(train,cuts,f);rules=train_rules(ptrain);del ptrain
        p=prepare(test,cuts,f,verify_values=True);candidates[depth]=(cuts,rules)
        for mode in MODES[:8]:
            start=time.perf_counter();data,r=encode_prepared(p,cuts,f,mode,rules);got=decode(data);assert np.array_equal(got,test)
            r.update(depth=depth,bit_exact=True,seconds=time.perf_counter()-start);report['screening'].append(r);save();print('WEIGHT_TREE_SCREEN',depth,mode,r['bytes'],r['membership_bytes'],r['residual_bytes'],flush=True);del got,data
        del p;gc.collect()
    # Confirm best overall and best extra-pattern residual method independently.
    best=min(report['screening'],key=lambda r:r['bytes'])
    patterned=min((r for r in report['screening'] if r['mode']!='conditional'),key=lambda r:r['bytes'])
    selected=list(dict.fromkeys((r['depth'],r['mode']) for r in (best,patterned)))
    for depth,mode in selected:
        cuts,rules=candidates[depth];p=prepare(held,cuts,f);data,r=encode_prepared(p,cuts,f,mode,rules);assert np.array_equal(decode(data),held)
        r.update(depth=depth,bit_exact=True);report['holdout'].append(r);save();del p,data
    chosen=min(report['holdout'],key=lambda r:r['bytes']);depth,mode=chosen['depth'],chosen['mode'];cuts,rules=candidates[depth]
    np.savez_compressed(OUT/'q4_weight_tree_selected.npz',cuts=cuts,rules=rules,frequencies=f,depth=depth,mode=mode)
    report['selected']={'depth':depth,'mode':mode,'groups':len(cuts)+1}
    # Complete tensors from early, middle and late layers; chunking bounds working memory.
    names=[f'blk.{layer}.{kind}.weight' for layer in (0,15,31) for kind in ('ffn_gate','ffn_up')]
    chunk=16384
    for name in names:
        tensor=next(t for t in reader.tensors if t.name==name);raw=tensor.data.reshape(-1,144);base_records=[];tree_records=[];membership=residual=0;nt=0
        # Shared f/cuts/rules are charged once per full tensor, not free for each chunk.
        shared=cuts.nbytes+f.nbytes+(rules.nbytes if mode.startswith('grammar') else 0)
        for start in range(0,len(raw),chunk):
            a=raw[start:start+chunk];base_data,b=serialize(a,['rans_zero_scale'],{'rans_zero_scale':f},chunk=len(a));base_records.append(base_data)
            p=prepare(a,cuts,f);data,r=encode_prepared(p,cuts,f,mode,rules);assert np.array_equal(decode(data),a)
            tree_records.append(data);membership+=r['membership_bytes'];residual+=r['residual_bytes'];nt+=1;del data,p
        base_bundle=bundle(base_records,21,8192);tree_bundle=bundle(tree_records,29,shared)
        base_bytes=len(base_bundle);tree_bytes=len(tree_bundle)
        entry={'name':name,'source_bytes':raw.nbytes,'chunk_blocks':chunk,'chunks':nt,'baseline_bytes':base_bytes,'tree_bytes':tree_bytes,
           'baseline_saving_pct':100*(1-base_bytes/raw.nbytes),'tree_saving_pct':100*(1-tree_bytes/raw.nbytes),'membership_bytes':membership,'residual_bytes':residual,'bit_exact':True,
           'accounting':'Complete in-memory BND1 bundles, shared models, real offsets, and exact reconstruction of every already-verified component stream.'}
        report['full_validation'].append(entry);save();print('WEIGHT_TREE_FULL',entry,flush=True)
        del base_records,tree_records,base_bundle,tree_bundle
    report['status']='completed';save();print('WEIGHT_TREE_COMPLETE',flush=True)

if __name__=='__main__':run()
