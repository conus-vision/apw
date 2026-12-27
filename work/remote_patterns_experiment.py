"""Resume interrupted tests and test nonlocal rules with complete accounting."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','4')
os.environ.setdefault('OMP_NUM_THREADS','4')
from pathlib import Path
import json,struct,time
import numpy as np
import safetensors.numpy
from scipy.spatial import cKDTree
from mixed_scale_experiment import load_ffn,transform,profile,sample_rows
from mixed_weight_rules import ROOT,OUT,analyze_blocks,choose,fp16keys,zigzag,unzig,bitwidth,pack,unpack
from delta_codec import ordered_keys,from_keys
from extend_mixed_rules import generic_stream,low_rank_tests
import remote_coefficient_codec as remote

def distant_templates(w,b=32):
    allblocks=w.reshape(-1,b);rng=np.random.default_rng(827)
    ix=rng.choice(len(allblocks),min(2304,len(allblocks)),replace=False)
    train=allblocks[ix[:256]].copy();test=allblocks[ix[256:]].copy()
    assert not set(ix[:256])&set(ix[256:])
    vals=test.astype(np.float64);keys=ordered_keys(test.view(np.uint16)).astype(np.int32)
    c=analyze_blocks(test.view(np.uint16));_,localcost=choose(c)
    localmean=vals.mean(axis=1);center=vals-localmean[:,None]
    normalized=center/np.maximum(np.linalg.norm(center,axis=1,keepdims=True),1e-30)
    results=[]
    for k in (16,64,256):
        t=train[:k].astype(np.float64);tc=t-t.mean(axis=1,keepdims=True)
        tn=tc/np.maximum(np.linalg.norm(tc,axis=1,keepdims=True),1e-30)
        # Search both signs; sign is absorbed into the stored coefficient.
        tree=cKDTree(np.r_[tn,-tn]);_,nearest=tree.query(normalized,k=1)
        index=(nearest%k).astype(np.uint16);template=t[index]
        dev=template-template.mean(axis=1,keepdims=True)
        s=(np.sum(center*dev,axis=1)/np.maximum(np.sum(dev*dev,axis=1),1e-30)).astype(np.float32)
        a=(localmean-s.astype(np.float64)*template.mean(axis=1)).astype(np.float32)
        pred=fp16keys(a.astype(np.float64)[:,None]+s.astype(np.float64)[:,None]*template)
        q=zigzag(keys-pred);width=bitwidth(q.max(axis=1))
        # Two-byte template id, two FP32 coefficients, width/tag byte, residual.
        cost=11+(width.astype(np.int64)*b+7)//8
        selected=cost<localcost
        stream=bytearray(struct.pack('<4sIII',b'TPL1',k,b,len(test)))
        stream.extend(train[:k].tobytes())
        for i in range(len(test)):
            stream.extend(struct.pack('<HffB',int(index[i]),float(a[i]),float(s[i]),int(width[i])))
            stream.extend(pack(q[i],int(width[i])))
        p=16+k*b*2;restored=[]
        templates=np.frombuffer(stream,'<f2',k*b,16).reshape(k,b).astype(np.float64)
        for i in range(len(test)):
            ind,aa,ss,ww=struct.unpack_from('<HffB',stream,p);p+=11
            size=(ww*b+7)//8;qq=unpack(stream[p:p+size],ww,b);p+=size
            pk=fp16keys(np.float64(aa)+np.float64(ss)*templates[ind])
            restored.append(from_keys((pk+unzig(qq)).astype(np.uint16)))
        assert p==len(stream) and np.array_equal(np.stack(restored),test.view(np.uint16))
        results.append({'templates':k,'template_bytes':k*b*2,'candidate_stream_bytes':len(stream),
                        'raw_test_bytes':test.nbytes,'baseline_local_payload_bytes':int(localcost.sum()),
                        'blocks_improved_before_dictionary_cost':int(selected.sum()),
                        'gross_saving_before_dictionary_cost':int(np.maximum(localcost-cost,0).sum()),
                        'median_residual_bits':float(np.median(width)),'bit_exact':True})
    return {'sample_blocks':len(test),'training_blocks':256,'block_size':b,'disjoint_training_and_test':True,'candidates':results}

def run(output=None):
    path=Path(output) if output else OUT/'remote_patterns_results.json'
    old=json.loads((OUT/'mixed_scaling_rules_results.json').read_text())
    report=json.loads(path.read_text()) if path.exists() else {'status':'running','source':old['source'],'baseline_full':old['full'][0],
      'environment':'Windows workspace access restored with valid C:\\workspace path; no privileged changes required.',
      'remote_tensors':{},'controls':[]}
    def save():path.write_text(json.dumps(report,indent=2),encoding='utf-8')
    weights=load_ffn(15);save()
    if 'nontrivial_scale_full' not in report:
        codes=np.load(ROOT/'mixed_rule_scale_candidates.npz')['normalize_up_rms']
        k=(codes.astype(np.int16)&127)-16;sign=np.where(codes&128,-1,1).astype(np.int8)
        up,down=transform(weights['ffn_up'],weights['ffn_down'],k,sign)
        record={'name':'normalize_up_rms','scale_metadata_bytes':len(codes)+16,'gate_bytes':old['full'][0]['tensors']['ffn_gate']['bytes'],'tensors':{}}
        for key,w in [('ffn_up',up),('ffn_down',down)]:
            print('SCALE_FULL',key,flush=True);record['tensors'][key]=profile(w,b=32,validate=True,progress=True)
        record['bytes']=record['gate_bytes']+record['scale_metadata_bytes']+sum(r['bytes'] for r in record['tensors'].values())
        report['nontrivial_scale_full']=record;save();del up,down
        print('SCALE_FULL_TOTAL',record['bytes'],flush=True)
    for name,w in weights.items():
        if name in report['remote_tensors']:continue
        print('GLOBAL_COEFFICIENTS',name,flush=True)
        result=remote.process(w)
        assert result['baseline_mixed_bytes']==old['full'][0]['tensors'][name]['bytes']
        report['remote_tensors'][name]=result;save()
        print('GLOBAL_RESULT',name,result['bytes'],result['coefficient_stream']['chosen'],flush=True)
    source=Path.home()/'.cache/huggingface/hub/models--sentence-transformers--all-MiniLM-L6-v2/blobs/53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db'
    minilm=safetensors.numpy.load_file(str(source))
    sources=[('llama_down_sample',sample_rows(weights['ffn_down'],64))]+[('minilm_'+key,minilm['encoder.layer.0.'+key].astype(np.float16)) for key in ('intermediate.dense.weight','output.dense.weight')]
    for name,w in sources:
        if name in [r['name'] for r in report['controls']]:continue
        rec={'name':name,'remote_affine_templates':distant_templates(w),
             'low_rank':low_rank_tests(w),
             'generic_codecs':[generic_stream(w.view(np.uint16),mode) for mode in ('raw_zlib','byte_shuffle_zlib','bitplane_zlib','exponent_zlib')]}
        report['controls'].append(rec);save();print('CONTROLS_DONE',name,flush=True)
    report['total_remote_bytes']=sum(r['bytes'] for r in report['remote_tensors'].values())
    report['total_baseline_chunk_zlib_bytes']=sum(r['baseline_chunk_zlib_bytes'] for r in report['remote_tensors'].values())
    report['status']='completed';save();print('COMPLETE',report['total_remote_bytes'],flush=True)

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--output')
    run(parser.parse_args().output)
