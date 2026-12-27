"""Search function-preserving hidden-channel permutations for lossless groups.

All reorders are offline, with G'=PG, U'=PU, D'=DP^-1. Scores distinguish
training rows, disjoint validation rows, and complete tensors. No model writes.
"""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','4')
os.environ.setdefault('OMP_NUM_THREADS','4')
from pathlib import Path
import time,json,argparse
import numpy as np
import gguf
from delta_codec import ordered_keys

ROOT=Path(__file__).resolve().parent;OUT=ROOT.parent/'outputs'
MODEL=Path.home()/'.ollama/models/blobs/sha256-667b0c1932bc6ffc593ed1d03f895bf2dc8dc6df21db3042284a6f4416b06a29'

def load_ffn(layer=15):
    reader=gguf.GGUFReader(MODEL);weights={}
    for kind in ('ffn_gate','ffn_up','ffn_down'):
        t=next(t for t in reader.tensors if t.name==f'blk.{layer}.{kind}.weight')
        weights[kind]=gguf.quants.dequantize(t.data,t.tensor_type).astype(np.float16).reshape(int(t.shape[1]),int(t.shape[0]))
    return weights

def group_metrics(w,blocks=(16,32,64,128,256)):
    """Exact size accounting; no entropy estimate is called encoded bytes.

    Fixed group boundaries. A byte tag stores width (0..16 or 0..41) or raw.
    Code-base metadata: uint16 base; numeric-base: uint16 base + uint8 shift.
    Per-row uint64 byte offsets allow direct row access; group access scans tags.
    Whole-tensor raw fallback is separately accounted for.
    """
    assert w.ndim==2 and np.isfinite(w).all()
    raw=np.ascontiguousarray(w).view(np.uint16);r,c=raw.shape;n=raw.size
    keys=ordered_keys(raw).astype(np.int32)
    values=np.rint(w.astype(np.float64)*2**24).astype(np.int64)
    result=[]
    for b in blocks:
        if c%b:continue
        k=keys.reshape(-1,b);v=values.reshape(-1,b);ng=k.shape[0]
        code_span=k.max(axis=1)-k.min(axis=1)
        code_bits=np.ceil(np.log2(code_span.astype(np.float64)+1)).astype(np.int64)
        minv=v.min(axis=1)
        residual=(v-minv[:,None]).astype(np.uint64)
        combined=np.bitwise_or.reduce(residual,axis=1)
        low=combined & (~combined+np.uint64(1))
        shift=np.zeros(ng,np.uint64);nz=combined!=0
        shift[nz]=np.log2(low[nz].astype(np.float64)).astype(np.uint64)
        maxq=(v.max(axis=1)-minv).astype(np.uint64)>>shift
        numeric_bits=np.zeros(ng,np.int64)
        numeric_bits[nz]=np.floor(np.log2(maxq[nz].astype(np.float64))).astype(np.int64)+1
        # A conservative escape protects the bit identity of signed zero.
        negzero=np.any(raw.reshape(-1,b)==32768,axis=1)
        numeric_bits[negzero]=48
        code_payload=(code_bits*b+7)//8+2
        numeric_payload=(numeric_bits*b+7)//8+3
        raw_payload=2*b
        code_bytes=16+8*(r+1)+int(np.sum(1+np.minimum(code_payload,raw_payload)))
        numeric_bytes=16+8*(r+1)+int(np.sum(1+np.minimum(numeric_payload,raw_payload)))
        # Dictionary comparison retains code positions, so no permutation map.
        sk=np.sort(k,axis=1);unique=1+np.count_nonzero(sk[:,1:]!=sk[:,:-1],axis=1)
        dbits=np.ceil(np.log2(unique)).astype(np.int64)
        dictionary_bytes=16+8*(r+1)+int(np.sum(1+2*unique+(dbits*b+7)//8))
        normalized=np.std(w.astype(np.float32),axis=1).astype(np.float64)+1e-30
        span=(v.max(axis=1)-v.min(axis=1)).reshape(r,-1)/2**24
        result.append({'block':b,'n':n,'groups':ng,'code_base_bytes':code_bytes,'numeric_base_bytes':numeric_bytes,
            'dictionary_bytes':dictionary_bytes,'whole_tensor_raw_fallback_bytes':16+n*2,
            'best_numeric_bytes':min(numeric_bytes,16+n*2),'best_code_bytes':min(code_bytes,16+n*2),
            'code_base_bpw':code_bytes*8/n,'numeric_base_bpw':numeric_bytes*8/n,'dictionary_bpw':dictionary_bytes*8/n,
            'code_compressed_group_fraction':float(np.mean(code_payload<raw_payload)),
            'numeric_compressed_group_fraction':float(np.mean(numeric_payload<raw_payload)),
            'mean_numeric_residual_width_without_raw_fallback':float(numeric_bits.mean()),
            'mean_group_range':float(span.mean()),'mean_group_range_divided_by_row_std':float(np.mean(span/normalized[:,None])),
            'zero_range_group_fraction':float(np.mean(code_span==0))})
    return result

def hierarchical_order(features,leaf=32,method='two_means',seed=0):
    """Balanced recursive clustering: every leaf has exactly leaf channels."""
    rng=np.random.default_rng(seed);x=np.asarray(features,np.float32)
    def split(ids):
        if len(ids)<=leaf:return ids
        data=x[ids];groups=len(ids)//leaf;left=(groups//2)*leaf
        if method=='kd':
            axis=int(np.argmax(np.var(data,axis=0)));score=data[:,axis]
        elif method=='projection':
            direction=rng.normal(size=data.shape[1]).astype(np.float32)
            score=data@direction
        else:
            centered=data-data.mean(axis=0)
            anchor=int(np.argmax(np.sum(centered*centered,axis=1)))
            other=int(np.argmax(np.sum((data-data[anchor])**2,axis=1)))
            direction=data[anchor]-data[other]
            for _ in range(6):
                score=data@direction
                order=np.argsort(score,kind='stable')
                direction=data[order[left:]].mean(axis=0)-data[order[:left]].mean(axis=0)
            score=data@direction
        order=np.argsort(score,kind='stable')
        return np.r_[split(ids[order[:left]]),split(ids[order[left:]])]
    order=split(np.arange(len(x)))
    assert np.array_equal(np.sort(order),np.arange(len(x)))
    return order

def energy_order(features):
    return np.argsort(np.mean(features.astype(np.float64)**2,axis=1),kind='stable')

def coarse_group_order(features,unit=32):
    # Preserve existing Q4 neighborhoods, cluster entire groups of 32.
    f=features.reshape(-1,unit,features.shape[1])
    summary=np.concatenate([f.mean(axis=1),np.std(f,axis=1)],axis=1)
    p=hierarchical_order(summary,leaf=1,method='two_means')
    return (p[:,None]*unit+np.arange(unit)).ravel()

def local_group_refine(w,initial,block=32,passes=4,seed=0):
    """Accept swaps of whole channels only when a smooth group-range cost falls.

    Training objective is mean log2 numeric span on selected rows, not held-out
    bytes. Recomputing only two affected groups makes the search inexpensive.
    """
    rng=np.random.default_rng(seed);order=initial.copy().reshape(-1,block)
    def cost(ids):
        v=w[:,ids]
        return float(np.log2((v.max(axis=1)-v.min(axis=1)).astype(np.float64)+2**-24).sum())
    costs=np.array([cost(ids) for ids in order]);accepted=0;trials=0
    for _ in range(passes):
        for a in rng.permutation(len(order)):
            # Nearby clusters and a random group both receive proposals.
            for b in [(a+1)%len(order),int(rng.integers(len(order)))]:
                if a==b:continue
                for __ in range(4):
                    ia=int(rng.integers(block));ib=int(rng.integers(block));trials+=1
                    order[a,ia],order[b,ib]=order[b,ib],order[a,ia]
                    ca=cost(order[a]);cb=cost(order[b])
                    if ca+cb<costs[a]+costs[b]-1e-10:
                        costs[a]=ca;costs[b]=cb;accepted+=1
                    else:order[a,ia],order[b,ib]=order[b,ib],order[a,ia]
    return order.ravel(),{'proposals':trials,'accepted':accepted,'final_training_log_range_sum':float(costs.sum())}

def full_tensor_metrics(w,permutation,axis,block=32):
    totals={};rowcount=0;starttime=time.perf_counter()
    # Every logical storage row contains the same number of hidden channels.
    logical=w if axis==1 else w.T
    for start in range(0,logical.shape[0],64):
        part=logical[start:start+64,permutation]
        m=group_metrics(part,(block,))[0];rowcount+=part.shape[0]
        for k,v in m.items():
            if k.endswith('_bytes'):
                # Each chunk added its own header + terminal row offset.
                overhead=16 if k=='whole_tensor_raw_fallback_bytes' else 24
                if k.startswith('best_'):continue
                totals[k]=totals.get(k,0)+v-overhead
            elif k in ['n','groups']:totals[k]=totals.get(k,0)+v
            elif k.endswith('_fraction') or k.startswith('mean_'):
                totals[k]=totals.get(k,0)+v*m['groups']
    for k in list(totals):
        if k.endswith('_bytes'):totals[k]+=16 if k=='whole_tensor_raw_fallback_bytes' else 24
        elif k.endswith('_fraction') or k.startswith('mean_'):totals[k]/=totals['groups']
    totals['block']=block
    totals['best_numeric_bytes']=min(totals['numeric_base_bytes'],totals['whole_tensor_raw_fallback_bytes'])
    totals['best_code_bytes']=min(totals['code_base_bytes'],totals['whole_tensor_raw_fallback_bytes'])
    totals['wall_seconds']=time.perf_counter()-starttime
    return totals

def ffn_validation(weights,p):
    gate,up,down=[weights[k] for k in ('ffn_gate','ffn_up','ffn_down')]
    rng=np.random.default_rng(20261227);x=rng.normal(0,.1,(gate.shape[1],8))
    g=gate.astype(np.float64)@x;u=up.astype(np.float64)@x
    h=g/(1+np.exp(-g))*u;reference=down.astype(np.float64)@h
    # Explicitly form and evaluate the permuted real matrices, all channels.
    gp=gate[p].astype(np.float64)@x;upv=up[p].astype(np.float64)@x
    actual=down[:,p].astype(np.float64)@(gp/(1+np.exp(-gp))*upv)
    error=float(np.max(np.abs(reference-actual)))
    assert np.allclose(reference,actual,atol=1e-10,rtol=1e-10)
    inv=np.argsort(p)
    assert np.array_equal(gate[p][inv].view(np.uint16),gate.view(np.uint16))
    assert np.array_equal(up[p][inv].view(np.uint16),up.view(np.uint16))
    assert np.array_equal(down[:,p][:,inv].view(np.uint16),down.view(np.uint16))
    return {'inputs':8,'dtype':'FP64 validation','max_abs_output_difference':error,
            'allclose':True,'inverse_permutation_weight_bits_exact':True,'runtime_map_bytes':0}

def run():
    weights=load_ffn(15);gate,up,down=[weights[k] for k in ('ffn_gate','ffn_up','ffn_down')]
    rng=np.random.default_rng(20261227);indices=rng.permutation(down.shape[0])
    train=indices[:64];valid=indices[64:192]
    f=down[train].T.astype(np.float32)
    joint=np.concatenate([f,gate[:,train].astype(np.float32),up[:,train].astype(np.float32)],axis=1)
    normalized=joint/(np.std(joint,axis=0,keepdims=True)+1e-9)
    candidates={
        'original':np.arange(down.shape[1]),
        'random_control':rng.permutation(down.shape[1]),
        'one_row_sort_overfit_control':np.argsort(down[train[0]].astype(np.float32),kind='stable'),
        'channel_energy':energy_order(f),
        'balanced_kd_down64':hierarchical_order(f,method='kd'),
        'balanced_two_means_down64':hierarchical_order(f,method='two_means'),
        'balanced_projection_down64':hierarchical_order(f,method='projection',seed=17),
        'balanced_two_means_joint192':hierarchical_order(joint,method='two_means'),
        'balanced_two_means_joint192_normalized':hierarchical_order(normalized,method='two_means'),
        'preserve_groups32_cluster_groups':coarse_group_order(f),
    }
    refined,detail=local_group_refine(down[train].astype(np.float32),candidates['balanced_two_means_down64'])
    candidates['balanced_two_means_down64_refined']=refined
    report={'date':'2026-12-27','source':'Llama 3.1 8B Q4_K_M block 15, GGUF dequantized then rounded to FP16',
            'shape_down':list(down.shape),'training_rows':train.tolist(),'held_out_rows':valid.tolist(),
            'permutation_identity':'Gprime=G[p,:], Uprime=U[p,:], Dprime=D[:,p]',
            'refinement':detail,'screening':[],'full_tensor':[]}
    def save():
        (OUT/'channel_group_search_results.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
        np.savez_compressed(ROOT/'channel_group_permutations.npz',**candidates)
    save()
    for name,p in candidates.items():
        start=time.perf_counter()
        scores={'name':name,'train':group_metrics(down[train][:,p]),'held_out':group_metrics(down[valid][:,p]),
                'sorted_control_row':group_metrics(down[train[:1]][:,p]),
                'joint_train':group_metrics(np.concatenate([down[train],gate[:,train].T,up[:,train].T])[:,p]),
                'seconds':time.perf_counter()-start}
        report['screening'].append(scores);save()
        selected=next(x for x in scores['held_out'] if x['block']==32)
        print('SCREEN',name,'heldout',json.dumps(selected),flush=True)
    # Select on held-out numeric range, then confirm every row of all 3 tensors.
    scored=[(next(m for m in r['held_out'] if m['block']==32)['mean_group_range_divided_by_row_std'],r['name'])
            for r in report['screening'] if r['name'] not in ('original','random_control','one_row_sort_overfit_control')]
    chosen=['original','one_row_sort_overfit_control']+[name for _,name in sorted(scored)[:3]]
    report['full_validation_candidates']=chosen
    for name in chosen:
        p=candidates[name]
        record={'name':name,'down':full_tensor_metrics(down,p,1),
                'gate_hidden_contiguous':full_tensor_metrics(gate,p,0),
                'up_hidden_contiguous':full_tensor_metrics(up,p,0),
                'validation':ffn_validation(weights,p)}
        report['full_tensor'].append(record);save();print('FULL',json.dumps(record),flush=True)
    # Row-major G/U is invariant to a hidden-neuron permutation. Measure once.
    report['gate_up_row_major']={kind:full_tensor_metrics(weights[kind],np.arange(gate.shape[1]),1)
                                 for kind in ('ffn_gate','ffn_up')}
    report['status']='completed';save()
    print('SEARCH COMPLETE',flush=True)

if __name__=='__main__':run()
