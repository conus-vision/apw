"""Bounded local search optimizing the actual numeric-group byte cost."""
import json,time
import numpy as np
from search_channel_groups import ROOT,OUT,load_ffn,group_metrics,full_tensor_metrics,ffn_validation

def refine_exact(w,initial,b=32,proposals=2048):
    raw=np.ascontiguousarray(w).view(np.uint16)
    values=np.rint(w.astype(np.float64)*2**24).astype(np.int64)
    order=initial.copy().reshape(-1,b);rng=np.random.default_rng(20261229)
    def cost(ids):
        v=values[:,ids];res=(v-v.min(axis=1)[:,None]).astype(np.uint64)
        combined=np.bitwise_or.reduce(res,axis=1);low=combined&(~combined+np.uint64(1))
        shift=np.zeros(v.shape[0],np.uint64);nz=combined!=0
        shift[nz]=np.log2(low[nz].astype(np.float64)).astype(np.uint64)
        q=res.max(axis=1)>>shift
        width=np.zeros(v.shape[0],np.int64);width[nz]=np.floor(np.log2(q[nz].astype(np.float64))).astype(np.int64)+1
        width[np.any(raw[:,ids]==32768,axis=1)]=48
        return int(np.sum(1+np.minimum(3+(width*b+7)//8,2*b)))
    scores=np.array([cost(ids) for ids in order]);initial_cost=int(scores.sum());accepted=0
    for i in range(proposals):
        a=int(rng.integers(len(order)))
        c=(a+1)%len(order) if i%2==0 else int(rng.integers(len(order)-1))
        if c==a:c=len(order)-1
        ia=int(rng.integers(b));ic=int(rng.integers(b))
        order[a,ia],order[c,ic]=order[c,ic],order[a,ia]
        ca=cost(order[a]);cc=cost(order[c])
        if ca+cc<scores[a]+scores[c]:scores[a]=ca;scores[c]=cc;accepted+=1
        else:order[a,ia],order[c,ic]=order[c,ic],order[a,ia]
        if (i+1)%512==0:print('BYTE_SEARCH',i+1,'accepted',accepted,'saved',initial_cost-int(scores.sum()),flush=True)
    p=order.ravel();assert np.array_equal(np.sort(p),np.arange(w.shape[1]))
    return p,{'objective':'Numeric-base group stream bytes over all 4096 rows; constant row/header overhead excluded.',
              'proposals':proposals,'accepted':accepted,'initial_group_bytes':initial_cost,
              'final_group_bytes':int(scores.sum()),'saved_bytes':initial_cost-int(scores.sum())}

def run():
    weights=load_ffn(15);down=weights['ffn_down'];gate=weights['ffn_gate'];up=weights['ffn_up']
    report=json.loads((OUT/'channel_group_search_results.json').read_text())
    loaded=np.load(ROOT/'channel_group_permutations.npz');perms={k:loaded[k] for k in loaded.files};loaded.close()
    start=time.perf_counter();p,detail=refine_exact(down,np.arange(down.shape[1]))
    detail['seconds']=time.perf_counter()-start;report['exact_byte_local_search']=detail
    name='exact_numeric_bytes_all4096';perms[name]=p
    train=np.array(report['training_rows']);valid=np.array(report['held_out_rows'])
    report['screening'].append({'name':name,'fit_uses_all_rows':True,
        'train':group_metrics(down[train][:,p]),'held_out':group_metrics(down[valid][:,p]),
        'sorted_control_row':group_metrics(down[train[:1]][:,p]),
        'joint_train':group_metrics(np.concatenate([down[train],gate[:,train].T,up[:,train].T])[:,p])})
    full={'name':name,'fit_uses_all_rows':True,'down':full_tensor_metrics(down,p,1),
        'gate_hidden_contiguous':full_tensor_metrics(gate,p,0),'up_hidden_contiguous':full_tensor_metrics(up,p,0),
        'validation':ffn_validation(weights,p)}
    original=next(x for x in report['full_tensor'] if x['name']=='original')
    assert original['down']['numeric_base_bytes']-full['down']['numeric_base_bytes']==detail['saved_bytes']
    report['full_tensor'].append(full);report['full_validation_candidates'].append(name)
    report['status']='completed'
    np.savez_compressed(ROOT/'channel_group_permutations.npz',**perms)
    (OUT/'channel_group_search_results.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print('EXACT_BYTE_SEARCH',json.dumps(detail),flush=True)

if __name__=='__main__':run()
