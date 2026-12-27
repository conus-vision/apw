"""MDL cuts of three matrix-distribution trees; all shared tables charged."""
import json,time
import numpy as np
from scipy.cluster.hierarchy import linkage
from search_channel_groups import OUT
from q4_profile_groups import normalize

def fit(counts,method):
    count=counts.shape[0];c=counts.astype(np.float64)
    globalmass=c.sum(axis=(0,2));globalmass/=globalmass.sum()
    probs=(c+.25)/(c.sum(axis=2,keepdims=True)+4)
    features=(np.sqrt(probs)*np.sqrt(globalmass)[None,:,None]).reshape(count,-1)
    z=linkage(features,method=method)
    aggregate=[x for x in c];members=[[i] for i in range(count)];children={}
    for i,row in enumerate(z):
        left,right=int(row[0]),int(row[1]);aggregate.append(aggregate[left]+aggregate[right]);members.append(members[left]+members[right]);children[count+i]=(left,right)
    best=[];cuts=[];freq=[];node_info=[]
    for node,a in enumerate(aggregate):
        f=normalize(a);freq.append(f);payload=float(np.sum(-a*np.log2(f.astype(np.float64)/4096)))/8
        merged=payload+f.nbytes
        if node<count:cost=merged;cut=[node]
        else:
            left,right=children[node];split=best[left]+best[right]
            cost=min(merged,split);cut=[node] if merged<=split else cuts[left]+cuts[right]
        best.append(cost);cuts.append(cut);node_info.append({'node':node,'members':len(members[node]),'merged_estimated_bytes':merged,'best_estimated_bytes':cost})
    selected=cuts[-1];models=np.stack([freq[i] for i in selected]);ids=np.empty(count,np.uint16)
    for group,node in enumerate(selected):ids[members[node]]=group
    return {'method':method,'groups':len(selected),'estimated_code_tables_membership_bytes':best[-1]+ids.nbytes,
       'frequency_table_bytes':models.nbytes,'membership_bytes':ids.nbytes,'clusters':[members[i] for i in selected],
       'scope':'Minimum MDL cut within this fixed hierarchy, using quantized-probability code-length estimates. Not a global optimum or a measured file size.'},models,ids

def run():
    stats=json.loads((OUT/'q4_global_statistics.json').read_text());counts=np.load(OUT/'q4_global_statistics_tables.npz')['counts']
    variants=[];best=None
    for method in ('average','complete','ward'):
        r,f,ids=fit(counts,method);variants.append(r);print('MATRIX_TREE',method,r['groups'],r['estimated_code_tables_membership_bytes'],flush=True)
        if best is None or r['estimated_code_tables_membership_bytes']<best[0]['estimated_code_tables_membership_bytes']:best=(r,f,ids)
    r,f,ids=best;np.savez_compressed(OUT/'q4_matrix_tree_tables.npz',models=f,model_ids=ids)
    report={'status':'completed','variants':variants,'selected':r,'tensor_names':[x['name'] for x in stats['tensors']]}
    (OUT/'q4_matrix_tree_results.json').write_text(json.dumps(report,indent=2));print('MATRIX_TREE_DONE',r['method'],r['groups'],flush=True)

if __name__=='__main__':run()
