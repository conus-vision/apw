"""Allocate native 256-weight groups with a byte-budget Lagrange multiplier."""
import json,time
import numpy as np
from speculative_full_model import ROOT,OUT,MODEL
from group_sensitivity_scores import CACHE

def run():
    manifest=json.loads((OUT/'group_sensitivity_manifest.json').read_text());tensors=manifest['tensors'];n=manifest['groups']
    previous=json.loads((OUT/'domain_compression_codec_results.json').read_text());rec=previous['records']
    from scipy.stats import spearmanr
    overlap=[]
    for t in tensors:
        a=np.load(CACHE/(t['name']+'.scores.npy'),mmap_mode='r')
        overlap.append(a[np.linspace(0,len(a)-1,4096,dtype=int),:3,1])
    overlap=np.concatenate(overlap);corr=spearmanr(overlap).statistic
    (OUT/'group_domain_overlap.json').write_text(json.dumps(dict(samples=len(overlap),domains=['programming','arithmetic','general_knowledge'],spearman_Q2_error=corr.tolist(),
      scope='Rank correlation of activation-based local Q2 error proxies on sampled groups; not a measurement of knowledge exclusivity.'),indent=2))
    raw_sizes=np.array([56,84,110,144],np.float32)
    costs=[56*.94]
    for typ in ('Q2_K','Q3_K','Q4_K'):
        costs.append(sum(rec[t['name']+'|'+typ]['methods']['context_rans']['bytes'] for t in tensors)/n)
    costs=np.array(costs,np.float32)+.25
    baseline=previous['profiles'][0]['methods']['hybrid']['bytes']
    fixed=baseline-sum(rec[t['name']+'|Q4_K']['methods']['hybrid']['bytes'] for t in tensors)+20000
    # Stream score files into compact arrays; do not keep every per-domain score in memory.
    score=np.empty((n,4),np.float32);fact=np.empty((n,4),np.float32);mse=np.empty((n,4),np.float32)
    cursor=0;layout=[]
    for t in tensors:
        a=np.load(CACHE/(t['name']+'.scores.npy'),mmap_mode='r');end=cursor+t['groups']
        score[cursor:end]=np.maximum(a[:,0,:],a[:,1,:]);fact[cursor:end]=a[:,2,:];mse[cursor:end]=a[:,3,:]
        layout.append(dict(**t,begin=cursor,end=end));cursor=end
    profiles=[]
    cases=[('protected08',.08,'protected'),('protected15',.15,'protected'),('protected22',.22,'protected'),('protected30',.30,'protected'),('domain_ratio30',.30,'domain_ratio'),('mse_control30',.30,'mse')]
    for name,target,mode in cases:
        if mode=='protected':s=score
        elif mode=='mse':s=mse
        else:s=score/(1+np.minimum(20,fact/(score+1e-30)))
        budget=(1-target)*MODEL.stat().st_size-fixed
        def choose(lam,keep=False):
            ids=np.argmin(s+lam*costs[None,:],axis=1).astype(np.uint8)
            counts=np.bincount(ids,minlength=4);size=float(np.dot(counts,costs.astype(np.float64)))
            return (size,ids,counts) if keep else size
        hi=float(np.mean(s[:,:3])/50);lo=0.
        while choose(hi)>budget:hi*=4
        for _ in range(17):
            mid=(lo+hi)/2
            if choose(mid)>budget:lo=mid
            else:hi=mid
        actual,ids,counts=choose(hi,True)
        np.save(CACHE/(name+'.ids.npy'),ids)
        entry=dict(name=name,mode=mode,planned_saving_pct=100*(1-(fixed+actual)/MODEL.stat().st_size),target_saving_pct=100*target,
                   group_counts=counts.tolist(),group_fractions=(counts/n).tolist(),lambda_value=hi,
                   protected_proxy_error=float(np.sum(score[np.arange(n),ids],dtype=np.float64)))
        profiles.append(entry);print('GROUP_PLAN',entry,flush=True)
    report=dict(profiles=profiles,layout=layout,costs_per_group=costs.tolist(),fixed_estimated_bytes=fixed,groups=n,
                note='Budget uses measured previous format-average compression plus selector allowance. These are planning estimates, not final measured sizes. Heldout answers were not consulted.')
    (OUT/'group_mixed_plans.json').write_text(json.dumps(report,indent=2))

if __name__=='__main__':run()
