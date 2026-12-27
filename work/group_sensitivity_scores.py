"""Per-group measured quantization errors weighted by protected-domain activations."""
import json,time,gc
import numpy as np,gguf
from speculative_full_model import MODEL,ROOT,OUT
from group_mixed_formats import ternary,values,NAMES,SIZES

CACHE=ROOT/'group_quant_cache';CACHE.mkdir(exist_ok=True)

def run_subset(names=None,worker=False):
    reader=gguf.GGUFReader(MODEL)
    with np.load(OUT/'group_activation_moments.npz') as f:mom={k:f[k] for k in f.files}
    tensors=[t for t in reader.tensors if t.name+'|input' in mom and (names is None or t.name in names)];manifest=[]
    for ti,t in enumerate(tensors):
        size=t.n_elements//256;cols=int(t.shape[0]);npb=cols//256
        sp=CACHE/(t.name+'.scores.npy');tp=CACHE/(t.name+'.T128.bin')
        manifest.append(dict(name=t.name,groups=size,cols=cols,rows=int(t.shape[1]),source_bytes=t.n_bytes))
        if sp.exists() and tp.exists():continue
        raw=np.asarray(t.data).reshape(-1,144)
        q2=np.memmap(ROOT/'domain_quant_cache'/f'{t.name}_Q2_K.bin',np.uint8,'r').reshape(-1,84)
        q3=np.memmap(ROOT/'domain_quant_cache'/f'{t.name}_Q3_K.bin',np.uint8,'r').reshape(-1,110)
        score=np.lib.format.open_memmap(sp.with_suffix('.partial.npy'),mode='w+',dtype=np.float32,shape=(size,4,4))
        inp=mom[t.name+'|input'].reshape(3,npb,256);factor=mom[t.name+'|row_factor'];energy=mom[t.name+'|output_energy']
        start=time.perf_counter()
        with tp.with_suffix('.partial').open('wb') as out:
            for begin in range(0,size,4096):
                end=min(size,begin+4096);r=raw[begin:end];tr=ternary(r);out.write(tr.tobytes());original=values(r,3).astype(np.float32)
                indices=np.arange(begin,end);xmom=inp[:,indices%npb,:]
                row_factor=factor[:,indices//npb]/energy[:,None]
                for k,a in enumerate((tr,q2[begin:end],q3[begin:end])):
                    diff=(values(a,k).astype(np.float32)-original)**2
                    errors=np.einsum('ij,dij->di',diff,xmom,optimize=True)*row_factor
                    score[begin:end,:3,k]=errors.T;score[begin:end,3,k]=diff.mean(axis=1)
                score[begin:end,:,3]=0
        score.flush();del score
        sp.with_suffix('.partial.npy').replace(sp);tp.with_suffix('.partial').replace(tp)
        gc.collect();print('GROUP_SCORES',ti+1,len(tensors),t.name,round(time.perf_counter()-start,2),flush=True)
    if worker:return manifest
    save_manifest(manifest)

def save_manifest(manifest):
    (OUT/'group_sensitivity_manifest.json').write_text(json.dumps(dict(tensors=manifest,groups=sum(x['groups'] for x in manifest),formats=NAMES,group_weights=256,ternary_scale_group=128,
      score='Factorized activation-weighted squared local FFN-output error per domain. Fourth score channel is unweighted weight MSE. Source and all alternatives rendered to FP16 for evaluation.'),indent=2))
    print('GROUP_SCORES_COMPLETE',flush=True)

def run():
    from concurrent.futures import ProcessPoolExecutor
    reader=gguf.GGUFReader(MODEL)
    with np.load(OUT/'group_activation_moments.npz') as f:names=[t.name for t in reader.tensors if t.name+'|input' in f.files]
    with ProcessPoolExecutor(max_workers=4) as pool:
        futures=[pool.submit(run_subset,names[i::4],True) for i in range(4)]
        results=[entry for future in futures for entry in future.result()]
    by={r['name']:r for r in results};save_manifest([by[n] for n in names])

if __name__=='__main__':run()
