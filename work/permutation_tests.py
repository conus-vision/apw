"""Function-preserving SwiGLU channel permutations, no runtime coordinate map.

These are search heuristics, not a claim of the globally optimal permutation.
"""
import json
from pathlib import Path
import numpy as np
import gguf
from delta_codec import prepare,sizes,ordered_keys,pack,unpack
from accel_codecs import local_dictionary,anchor_residual
from cuda_microbench import ROOT,OUT

MODEL=Path.home()/'.ollama/models/blobs/sha256-667b0c1932bc6ffc593ed1d03f895bf2dc8dc6df21db3042284a6f4416b06a29'

def delta_profile(raw):
    out=[]
    for b in (64,256,1024):
        base,delta,perm=prepare(raw,b)
        best=min((sizes(base,delta,perm,k) for k in (0,2,4,6,8,10,12)),key=lambda s:s['total_bytes'])
        out.append(best)
    return out

def direct_delta_profile(raw):
    records=[]
    for b in (64,256,1024):
        keys=ordered_keys(raw).reshape(-1,b).astype(np.int32)
        delta=np.zeros_like(keys);delta[:,1:]=np.diff(keys,axis=1)
        zigzag=np.where(delta>=0,delta*2,-delta*2-1).astype(np.uint32)
        options=[]
        for bits in (0,2,4,6,8,10,12,14,15,16,17):
            count=int(np.count_nonzero(zigzag>=(1<<bits)))
            # Exception records: uint16 local index + uint32 full zigzag delta.
            size=(raw.size*bits+7)//8+4+keys.shape[0]*2+(keys.shape[0]+1)*4+count*6
            options.append({'block':b,'bits':bits,'bytes':size,'bpw':size*8/raw.size,'exception_count':count})
        best=min(options,key=lambda s:s['bytes'])
        bits=best['bits'];packed=pack(zigzag&((1<<bits)-1),bits)
        restored=unpack(packed,bits,raw.size).reshape(keys.shape)
        exception=zigzag>=(1<<bits);restored[exception]=zigzag[exception]
        restored=restored.astype(np.int32)
        signed=np.where(restored&1,-((restored+1)//2),restored//2)
        recovered=np.cumsum(signed,axis=1,dtype=np.int32)+keys[:,0:1]
        assert np.array_equal(recovered,keys)
        best['map_bytes']=0;best['roundtrip_exact']=True
        records.append(best)
    return records

def run():
    reader=gguf.GGUFReader(MODEL)
    weights={}
    for kind in ('ffn_gate','ffn_up','ffn_down'):
        t=next(t for t in reader.tensors if t.name==f'blk.15.{kind}.weight')
        w=gguf.quants.dequantize(t.data,t.tensor_type).astype(np.float16).reshape(int(t.shape[1]),int(t.shape[0]))
        weights[kind]=w
    gate,up,down=(weights[k] for k in ('ffn_gate','ffn_up','ffn_down'))
    hidden=gate.shape[0]
    sample=down[::32].astype(np.float32)
    centered=sample-sample.mean(axis=1,keepdims=True)
    eig,U=np.linalg.eigh(centered@centered.T)
    scores=U[:,-4:].T@centered
    morton=np.zeros(hidden,np.uint32)
    for dim in range(4):
        rank=np.empty(hidden,np.uint32);rank[np.argsort(scores[dim])]=np.arange(hidden,dtype=np.uint32)
        q=rank*256//hidden
        for bit in range(8):morton|=((q>>bit)&1)<<(bit*4+dim)
    group_score=np.mean(np.abs(sample).reshape(sample.shape[0],-1,32),axis=(0,2))
    group_order=(np.argsort(group_score)[:,None]*32+np.arange(32)).ravel()
    permutations={
        'original':np.arange(hidden),
        'columns_by_mean':np.argsort(sample.mean(axis=0)),
        'columns_by_energy':np.argsort(np.mean(sample*sample,axis=0)),
        'columns_by_principal_component':np.argsort(scores[-1]),
        'columns_by_morton_four_components':np.argsort(morton,kind='stable'),
        'groups_of_32_by_magnitude':group_order,
        'random_control':np.random.default_rng(20261227).permutation(hidden),
    }
    # Verify the complete real SwiGLU block mathematically using FP64 products.
    # All real 4096 input/output channels and 14336 hidden channels participate.
    x=np.random.default_rng(77).normal(0,.1,gate.shape[1]).astype(np.float64)
    g=gate.astype(np.float64)@x
    u=up.astype(np.float64)@x
    h=(g/(1+np.exp(-g)))*u
    baseline=down.astype(np.float64)@h
    results=[]
    for name,p in permutations.items():
        changed=down[:,p]
        # gate' and up' are their original rows in order p; their dot products
        # are therefore g[p] and u[p]. Recompute explicit sampled rows as a check.
        assert np.allclose(gate[p[:32]].astype(np.float64)@x,g[p[:32]],rtol=1e-12,atol=1e-12)
        assert np.allclose(up[p[:32]].astype(np.float64)@x,u[p[:32]],rtol=1e-12,atol=1e-12)
        hp=(g[p]/(1+np.exp(-g[p])))*u[p]
        output=changed.astype(np.float64)@hp
        assert np.allclose(output,baseline,rtol=1e-10,atol=1e-10)
        raw=changed[::32].copy().view(np.uint16).ravel()
        record={'name':name,'max_abs_ffn_output_difference':float(np.max(np.abs(output-baseline))),
                'output_allclose':True,'runtime_coordinate_map_bytes':0,
                'sampled_down_weights':raw.size,
                'dictionary32':local_dictionary(raw,32,False),
                'anchor8':anchor_residual(raw,8,False),
                'direct_delta_no_map':direct_delta_profile(raw),
                'sorted_delta':delta_profile(raw),
                'gate_up_local_compression_note':'Rows are only permuted; per-row aligned local codec sizes are unchanged.'}
        results.append(record)
        print(json.dumps({'permutation':name,'ffn_error':record['max_abs_ffn_output_difference'],
                          'dictionary_bpw':record['dictionary32']['bpw'],
                          'direct_delta_no_map_bpw':[s['bpw'] for s in record['direct_delta_no_map']],
                          'delta_total_bpw':[s['total_bpw'] for s in record['sorted_delta']]}),flush=True)
    # Independently sorting every row needs row-specific input permutations.
    toy=np.array([[1.,100.],[100.,1.]])
    tx=np.array([2.,3.])
    sorted_toy=np.sort(toy,axis=1)
    example={'W':toy.tolist(),'x':tx.tolist(),'original_y':(toy@tx).tolist(),
             'independently_sorted_y_without_compensation':(sorted_toy@tx).tolist()}
    # A formula-defined permutation can be inverted without an explicit map,
    # but is not free to sort arbitrary data: odd multiplier over power-of-two.
    N=1024;multiplier=73;shift=19
    p=(np.arange(N)*multiplier+shift)%N
    inverse_multiplier=pow(multiplier,-1,N)
    recovered=((p-shift)*inverse_multiplier)%N
    assert np.array_equal(recovered,np.arange(N))
    report={'date':'2026-12-27','source':'real Llama 3.1 8B block 15 SwiGLU, GGUF-derived FP16',
            'shapes':{k:list(v.shape) for k,v in weights.items()},
            'identity':'down[:,p] @ (SiLU(gate[p,:] @ x) * (up[p,:] @ x)) = original output',
            'results':results,'independent_sort_counterexample':example,
            'formula_permutation':{'N':N,'multiplier':multiplier,'shift':shift,'inverse_multiplier':inverse_multiplier,'roundtrip_exact':True,
                                   'note':'Stores three small parameters but does not sort arbitrary weights.'},
            'limitations':['Heuristic permutation candidates, not global optimum.','Size profiles use 128 uniformly sampled rows of down; full FFN functional check uses every channel.','This FFN symmetry does not automatically authorize arbitrary permutations across attention, residual paths or RoPE.','No whole-model checkpoint conversion performed.']}
    (OUT/'permutation_experiments.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print('Saved permutation_experiments.json',flush=True)

if __name__=='__main__':run()
