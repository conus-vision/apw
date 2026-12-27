"""Refine search using all known weights, not just a subset of rows."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','4')
os.environ.setdefault('OMP_NUM_THREADS','4')
import json,time
import numpy as np
from search_channel_groups import ROOT,OUT,load_ffn,hierarchical_order,energy_order,group_metrics,full_tensor_metrics,ffn_validation

def run():
    weights=load_ffn(15);gate,up,down=[weights[k] for k in ('ffn_gate','ffn_up','ffn_down')]
    report=json.loads((OUT/'channel_group_search_results.json').read_text())
    stored=np.load(ROOT/'channel_group_permutations.npz');candidates={k:stored[k] for k in stored.files};stored.close()
    report['status']='extending_full_weight_search'
    def save():
        (OUT/'channel_group_search_results.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
        np.savez_compressed(ROOT/'channel_group_permutations.npz',**candidates)
    f=down.T.astype(np.float32)
    pending={'energy_all4096':energy_order(f)}
    start=time.perf_counter();print('Clustering full down matrix, all 4096 coordinates',flush=True)
    pending['balanced_two_means_all4096']=hierarchical_order(f,method='two_means')
    report['full_coordinate_clustering_seconds']=time.perf_counter()-start
    del f
    # Every scalar weight contributes to a deterministic random projection.
    rng=np.random.default_rng(20261228)
    projection=rng.choice(np.array([-1.,1.],np.float32),size=(4096,64))/8
    print('Projecting all three full matrices',flush=True)
    feature=[]
    for tensor in (down.T,gate,up):
        projected=tensor.astype(np.float32)@projection
        projected/=np.std(projected)+1e-12
        feature.append(projected)
    pending['balanced_two_means_all_weights_projection192']=hierarchical_order(np.concatenate(feature,axis=1),method='two_means')
    for name,p in pending.items():
        candidates[name]=p
        # These are descriptive subsets; all rows participated in fitting.
        train=np.array(report['training_rows']);valid=np.array(report['held_out_rows'])
        scores={'name':name,'fit_uses_all_rows':True,'train':group_metrics(down[train][:,p]),
                'held_out':group_metrics(down[valid][:,p]),
                'sorted_control_row':group_metrics(down[train[:1]][:,p]),
                'joint_train':group_metrics(np.concatenate([down[train],gate[:,train].T,up[:,train].T])[:,p])}
        report['screening'].append(scores)
        record={'name':name,'fit_uses_all_rows':True,'down':full_tensor_metrics(down,p,1),
                'gate_hidden_contiguous':full_tensor_metrics(gate,p,0),
                'up_hidden_contiguous':full_tensor_metrics(up,p,0),
                'validation':ffn_validation(weights,p)}
        report['full_tensor'].append(record);report['full_validation_candidates'].append(name);save()
        print('FULL_ALL_ROWS',json.dumps(record),flush=True)
    report['status']='completed';save();print('Extended search complete',flush=True)

if __name__=='__main__':run()
