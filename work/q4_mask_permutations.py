"""Quantization-preserving compensated neuron orders, evaluated on all FFN matrices."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','4')
os.environ.setdefault('OMP_NUM_THREADS','4')
import json,time
import numpy as np
import gguf
from scipy.cluster.hierarchy import linkage,leaves_list
from search_channel_groups import MODEL,OUT
import q4_combined_codec as old
import q4_peeling_masks as masks

def permute_down(raw,p,rows=4096):
    cols=len(p);blocks=cols//256
    macro=p.reshape(blocks,256)[:,0]//256
    assert np.array_equal(np.sort(macro),np.arange(blocks))
    expected=(macro[:,None,None]*256+np.arange(8)[None,:,None]*32)
    assert np.all(p.reshape(blocks,8,32)//32*32==expected)
    result=raw.reshape(rows,blocks,144)[:,macro,:].copy().reshape(-1,144)
    q=old.logical_codes(result).reshape(rows,cols//32,32)
    within=(p%32).reshape(1,cols//32,32)
    result[:,16:]=old.pack_codes(np.take_along_axis(q,within,axis=2))
    return result

def permute(raw,p,name):
    if name=='ffn_down':return permute_down(raw,p)
    return raw.reshape(len(p),16,144)[p].copy().reshape(-1,144)

def orders(down):
    # Legal transforms: whole 256-neuron superblocks and independent orders
    # within each original 32-neuron subgroup. Quantization grids never change.
    native=down.reshape(4096,56,144)
    sample_ids=np.linspace(0,4095,128,dtype=int)
    sample=gguf.quants.dequantize(native[sample_ids].reshape(-1,144),gguf.GGMLQuantizationType.Q4_K).reshape(128,14336)
    anchor=np.empty((448,32),np.int32);cluster=np.empty_like(anchor)
    for g in range(448):
        a=sample[:,g*32:(g+1)*32]
        anchor[g]=np.lexsort(tuple(a[i] for i in (3,2,1,0)))
        cluster[g]=leaves_list(linkage(a.T,method='average',metric='euclidean',optimal_ordering=True))
    q=old.logical_codes(down).reshape(4096,56,8,32)
    histogram=np.stack([(q==i).mean(axis=(0,2,3)) for i in range(16)],axis=1)
    macro=leaves_list(linkage(histogram,method='average',optimal_ordering=True))
    a=(np.arange(448)[:,None]*32+anchor).ravel()
    c=(np.arange(448)[:,None]*32+cluster).reshape(56,256)[macro].ravel()
    return {'original':np.arange(14336,dtype=np.int32),'anchor_lexicographic_within32':a,'cluster_within32_and_superblocks':c}

def run():
    reader=gguf.GGUFReader(MODEL);source={}
    for name in ('ffn_gate','ffn_up','ffn_down'):
        t=next(t for t in reader.tensors if t.name==f'blk.15.{name}.weight');source[name]=t.data.reshape(-1,144).copy()
    candidates=orders(source['ffn_down']);total=sum(a.nbytes for a in source.values())
    report={'status':'running','source_bytes':total,'source':'All gate/up/down weights of layer 15; native Q4_K',
       'scope':'Two heuristic compensated permutations; not an exhaustive optimum. Native Q4 quantization groups and all coefficients are preserved.',
       'permutations':[],
       'floating_point_note':'G and U rows and D columns share the permutation. This preserves the real-arithmetic SwiGLU function. Floating-point accumulation order can change, so identical inference output bits are not claimed.'}
    path=OUT/'q4_mask_permutation_results.json'
    def save():path.write_text(json.dumps(report,indent=2))
    for name,p in candidates.items():
        start=time.perf_counter();inv=np.argsort(p);entry={'name':name,'tensors':[],
          'runtime_coordinate_map_bytes_for_compensated_model':0,
          'optional_original_order_map_bytes':0 if name=='original' else p.astype('<u2').nbytes}
        for tensor,raw in source.items():
            changed=permute(raw,p,tensor)
            assert np.array_equal(permute(changed,inv,tensor),raw)
            f,_=old.model(changed,'rans_zero_scale')
            stream,baseline=old.serialize(changed,['rans_zero_scale'],{'rans_zero_scale':f},chunk=len(changed));del stream
            codes=masks.code_masks(changed,15,1,f)
            numeric=masks.numeric_masks(changed,(4,))['variants'][0]
            r={'tensor':tensor,'bit_exact_inverse_permutation':True,'direct':baseline,'code15_zstd':codes,'numeric4_zstd':numeric}
            entry['tensors'].append(r)
            print('PERM_TENSOR',name,tensor,'direct',baseline['bytes'],'code15',codes['bytes'],'numeric4',numeric['bytes'],flush=True)
            del changed
        entry['totals']={}
        for mode in ('direct','code15_zstd','numeric4_zstd'):
            size=sum(r[mode]['bytes'] for r in entry['tensors'])
            entry['totals'][mode]={'bytes':size,'saving_pct':100*(1-size/total),
                'with_original_order_map_bytes':size+entry['optional_original_order_map_bytes']}
        entry['seconds']=time.perf_counter()-start;report['permutations'].append(entry);save()
        print('PERM_DONE',name,entry['totals'],flush=True)
    report['status']='completed';save();print('PERMUTATIONS_COMPLETE',flush=True)

if __name__=='__main__':run()
