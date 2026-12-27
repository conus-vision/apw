"""Compensated exact dyadic scaling and mixed-rule lossless weight storage."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','4')
os.environ.setdefault('OMP_NUM_THREADS','4')
from pathlib import Path
import json,time,zlib
import numpy as np
import gguf
import safetensors.numpy
from search_channel_groups import load_ffn,MODEL
from mixed_weight_rules import ROOT,OUT,process,templates_from_sample,edge_checks

def safe_exponents(up,down,desired):
    k=np.clip(desired,-6,6).astype(np.int8);adjustments=0
    while True:
        failed=np.zeros(len(k),bool)
        for e in np.unique(k):
            if not e:continue
            idx=np.flatnonzero(k==e)
            with np.errstate(over='ignore',under='ignore'):
                us=np.ldexp(up[idx].astype(np.float32),int(e)).astype(np.float16)
                ub=np.ldexp(us.astype(np.float32),-int(e)).astype(np.float16)
                ds=np.ldexp(down[:,idx].astype(np.float32),-int(e)).astype(np.float16)
                db=np.ldexp(ds.astype(np.float32),int(e)).astype(np.float16)
            bad=np.any(ub.view(np.uint16)!=up[idx].view(np.uint16),axis=1)
            bad|=np.any(db.view(np.uint16)!=down[:,idx].view(np.uint16),axis=0)
            bad|=~np.all(np.isfinite(us),axis=1)|~np.all(np.isfinite(ds),axis=0)
            failed[idx[bad]]=True
        if not failed.any():break
        adjustments+=int(failed.sum());k[failed]-=np.sign(k[failed]).astype(np.int8)
    return k,adjustments

def transform(up,down,k,sign):
    us=(np.ldexp(up.astype(np.float32),k[:,None])*sign[:,None]).astype(np.float16)
    ds=(np.ldexp(down.astype(np.float32),-k[None,:])*sign[None,:]).astype(np.float16)
    ub=(np.ldexp(us.astype(np.float32),-k[:,None])*sign[:,None]).astype(np.float16)
    db=(np.ldexp(ds.astype(np.float32),k[None,:])*sign[None,:]).astype(np.float16)
    assert np.array_equal(ub.view(np.uint16),up.view(np.uint16))
    assert np.array_equal(db.view(np.uint16),down.view(np.uint16))
    return us,ds

def variants(up,down):
    ur=np.sqrt(np.mean(up.astype(np.float64)**2,axis=1));dr=np.sqrt(np.mean(down.astype(np.float64)**2,axis=0))
    requests={
      'identity':np.zeros(len(ur)),
      'balance_rms':np.rint(.5*np.log2(dr/ur)),
      'normalize_up_rms':np.rint(np.log2(np.median(ur)/ur)),
      'normalize_down_rms':np.rint(np.log2(dr/np.median(dr))),
      'normalize_up_max':np.rint(np.log2(np.median(np.max(np.abs(up),axis=1))/np.max(np.abs(up),axis=1))),
      'balance_rms_sign':np.rint(.5*np.log2(dr/ur)),
    }
    results={}
    for name,wanted in requests.items():
        k,adjust=safe_exponents(up,down,wanted)
        sign=np.where(down.astype(np.float64).sum(axis=0)<0,-1,1).astype(np.int8) if name.endswith('_sign') else np.ones(len(k),np.int8)
        meta=0 if name=='identity' else len(k)+16
        results[name]={'k':k,'sign':sign,'metadata_bytes':meta,'adjustments_to_avoid_loss':adjust,
                       'changed_scale_channels':int(np.count_nonzero(k)),
                       'sign_flipped_channels':int(np.count_nonzero(sign==-1)),
                       'exponent_histogram':{str(int(e)):int(c) for e,c in zip(*np.unique(k,return_counts=True))}}
    return results

def function_check(gate,up,down,us,ds,x):
    out={}
    for dtype in (np.float32,np.float64):
        g=gate.astype(dtype)@x.astype(dtype);silu=g/(1+np.exp(-g))
        a=down.astype(dtype)@(silu*(up.astype(dtype)@x.astype(dtype)))
        b=ds.astype(dtype)@(silu*(us.astype(dtype)@x.astype(dtype)))
        error=float(np.max(np.abs(a-b)))
        out[np.dtype(dtype).name]={'max_abs_output_error':error,'bit_identical':bool(np.array_equal(a.view(np.uint32 if dtype==np.float32 else np.uint64),b.view(np.uint32 if dtype==np.float32 else np.uint64))),
                                 'allclose':bool(np.allclose(a,b,atol=1e-6 if dtype==np.float32 else 1e-11,rtol=1e-6 if dtype==np.float32 else 1e-11))}
        assert out[np.dtype(dtype).name]['allclose']
    return out

def sample_rows(w,n=32):
    indices=np.linspace(0,w.shape[0]-1,n,dtype=np.int64)
    return np.ascontiguousarray(w[indices])

def profile(w,b=32,layouts=(0,),templates=None,validate=False,grid=True,progress=False):
    return process(w.view(np.uint16),w.shape,b,layouts,templates,validate,grid,progress)

def run():
    weights=load_ffn(15);gate,up,down=[weights[k] for k in ('ffn_gate','ffn_up','ffn_down')]
    report={'date':'2026-12-27','source':'Llama 3.1 8B Q4_K_M block 15; dequantized then rounded to FP16',
       'source_fp16_bytes':sum(x.nbytes for x in weights.values()),'edge_checks':edge_checks(),
       'sampling':'32 uniformly spaced full rows from each tensor for initial selection; final sizes use every weight.',
       'screening':[],'scaling':[],'full':[],'status':'running'}
    def save():
        (OUT/'mixed_scaling_rules_results.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    samples={k:sample_rows(w) for k,w in weights.items()}
    for b in (16,32,64,128):
        entry={'block':b,'tensors':{}}
        for key,w in samples.items():entry['tensors'][key]=profile(w,b=b)
        entry['bytes']=sum(x['bytes'] for x in entry['tensors'].values());report['screening'].append(entry);save()
        print('BLOCK_SCREEN',b,entry['bytes'],flush=True)
    # Each tensor may independently choose its block size; header stores it.
    chosen={key:min(report['screening'],key=lambda e:e['tensors'][key]['bytes'])['block'] for key in weights}
    report['chosen_blocks']=chosen;save();print('CHOSEN_BLOCKS',chosen,flush=True)
    # Explicitly account for rule IDs and nonlocal template indices + data.
    experiments=[]
    for key,w in samples.items():
        b=chosen[key]
        no_grid=profile(w,b=b,grid=False)
        layouts=profile(w,b=b,layouts=(0,1,2,3,4))
        templates=templates_from_sample(w.view(np.uint16),b,16)
        remote=profile(w,b=b,templates=templates)
        experiments.append({'tensor':key,'without_affine_grid':no_grid,'procedural_layouts':layouts,'remote_templates':remote})
        print('NONLOCAL_SCREEN',key,'layouts',layouts['bytes'],'templates',remote['bytes'],flush=True)
    report['alternative_grouping']=experiments
    options=variants(up,down)
    x=np.random.default_rng(22).normal(0,.1,(4096,8))
    for name,v in options.items():
        us,ds=transform(up,down,v['k'],v['sign'])
        record={k:value for k,value in v.items() if k not in ('k','sign')}
        record['name']=name;record['original_weight_bits_recovered_by_inverse']=True
        record['function_validation']=function_check(gate,up,down,us,ds,x)
        record['up']=profile(sample_rows(us),b=chosen['ffn_up'])
        record['down']=profile(sample_rows(ds),b=chosen['ffn_down'])
        # Fractional estimates allocate global scale metadata to these sampled
        # rows proportionally; exact full metadata is included in final files.
        record['estimated_full_up_down_bytes']=record['up']['bytes']*up.size/record['up']['n']+record['down']['bytes']*down.size/record['down']['n']+v['metadata_bytes']
        report['scaling'].append(record);save()
        print('SCALING',name,'estimated_full_bytes',round(record['estimated_full_up_down_bytes']),
              'changed',v['changed_scale_channels'],'validation',record['function_validation'],flush=True)
        del us,ds
    best=min(report['scaling'],key=lambda r:r['estimated_full_up_down_bytes'])['name']
    # Also compare strongest normalization if all candidates tie or identity wins.
    alternatives=[r for r in report['scaling'] if r['name']!='identity']
    challenger=min(alternatives,key=lambda r:r['estimated_full_up_down_bytes'])['name']
    report['full_scaling_candidates']=list(dict.fromkeys(['identity',best,challenger]));save()
    for name in report['full_scaling_candidates']:
        v=options[name];us,ds=transform(up,down,v['k'],v['sign'])
        item={'name':name,'scale_metadata_bytes':v['metadata_bytes'],'tensors':{}}
        for key,w in [('ffn_gate',gate),('ffn_up',us),('ffn_down',ds)]:
            if key=='ffn_gate' and report['full']:
                item['tensors'][key]=report['full'][0]['tensors'][key];continue
            print('FULL_ENCODING',name,key,flush=True)
            item['tensors'][key]=profile(w,b=chosen[key],validate=True,progress=True)
            save()
        item['bytes']=sum(t['bytes'] for t in item['tensors'].values())+v['metadata_bytes']
        item['compression_ratio_to_fp16']=report['source_fp16_bytes']/item['bytes']
        report['full'].append(item);save();print('FULL_TOTAL',name,item['bytes'],flush=True)
        del us,ds
    # Control is not a quantized checkpoint; only lossless compression is tested.
    path=Path.home()/'.cache/huggingface/hub/models--sentence-transformers--all-MiniLM-L6-v2/blobs/53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db'
    tensors=safetensors.numpy.load_file(str(path));controls=[]
    for kind in ('intermediate.dense.weight','output.dense.weight'):
        w=tensors['encoder.layer.0.'+kind].astype(np.float16)
        entries=[profile(w,b=b) for b in (16,32,64,128)]
        best_control=min(entries,key=lambda e:e['bytes']);b=best_control['block']
        checked=profile(w,b=b,validate=True)
        controls.append({'tensor':kind,'original_bytes':w.nbytes,'candidates':entries,'best_validated':checked,
                         'procedural_layouts':profile(w,b=b,layouts=(0,1,2,3,4),validate=True),
                         'zlib_full_tensor_bytes':len(zlib.compress(w.view(np.uint16).tobytes(),6))})
        print('CONTROL',kind,checked['bytes'],checked['compression_ratio'],flush=True)
    report['MiniLM_fp32_rounded_to_fp16_control']=controls
    reader=gguf.GGUFReader(MODEL)
    report['native_tensors']=[{'name':t.name,'type':t.tensor_type.name,'bytes':t.n_bytes} for t in reader.tensors
                             if t.name in ['blk.15.ffn_gate.weight','blk.15.ffn_up.weight','blk.15.ffn_down.weight']]
    # Preserve exact transformation metadata, compactly one byte per channel.
    np.savez_compressed(ROOT/'mixed_rule_scale_candidates.npz',**{name:((v['k'].astype(np.int16)+16)|((v['sign']<0).astype(np.int16)<<7)).astype(np.uint8) for name,v in options.items()})
    report['status']='completed';save();print('EXPERIMENT COMPLETE',flush=True)

if __name__=='__main__':run()
