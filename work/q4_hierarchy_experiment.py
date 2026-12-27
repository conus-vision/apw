"""Hierarchy and deduplication: independent training and test blocks."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','4')
os.environ.setdefault('OMP_NUM_THREADS','4')
import json,time
import numpy as np
import gguf
from search_channel_groups import MODEL,OUT
from q4_hierarchy_codecs import train_grammar,grammar_encode,train_vq,vq_encode
from q4_combined_codec import model,serialize

def run():
    reader=gguf.GGUFReader(MODEL)
    t=next(t for t in reader.tensors if t.name=='blk.15.ffn_down.weight');allraw=t.data.reshape(-1,144)
    rng=np.random.default_rng(20261227);ids=rng.choice(len(allraw),12288,replace=False)
    train=allraw[ids[:4096]].copy();test=allraw[ids[4096:8192]].copy();held=allraw[ids[8192:]].copy()
    report={'status':'running','source':t.name,'train_blocks':len(train),'test_blocks':len(test),'holdout_blocks':len(held),
      'disjoint_training_and_test':True,'grammar':[],'vector_codebooks':[],'confirmation':[]}
    path=OUT/'q4_hierarchy_results.json'
    def save():path.write_text(json.dumps(report,indent=2))
    baseline_freq,_=model(train,'rans_zero_scale')
    _,baseline=serialize(test,['rans_zero_scale'],{'rans_zero_scale':baseline_freq})
    report['same_sample_baseline']=baseline;save();print('SAME_SAMPLE_BASELINE',baseline['bytes'],baseline['saving_pct'],flush=True)
    def enrich(m):
        m['saving_pct']=100*(1-m['bytes']/m['source_bytes'])
        m['variable_bytes']=m['bytes']-m['fixed_bytes']
        m['full_size_estimate']=m['variable_bytes']*len(allraw)/len(test)+m['fixed_bytes']
        m['estimate_note']='Extrapolation to choose a full test; not a measured full size.'
        return m
    models={};grammars={}
    for kind in (0,1,2):
        fullrules=train_grammar(train,kind)
        for nr in (32,64,128,240):
            rules=fullrules[:nr].copy();grammars[(kind,nr)]=rules
            for backend in ('zstd15','brotli8'):
                started=time.perf_counter();_,m=grammar_encode(test,kind,rules,backend);m=enrich(m);m['seconds']=time.perf_counter()-started
                report['grammar'].append(m);save();print('GRAMMAR',kind,nr,backend,m['bytes'],round(m['saving_pct'],3),flush=True)
    configs=[(g,k,1) for g in (4,8,16,32) for k in (16,64,256)]+[(g,16,2) for g in (8,16,32)]
    for g,k,s in configs:
        started=time.perf_counter();book=train_vq(train,g,k,s);models[(g,k,s)]=book
        _,m=vq_encode(test,book);m=enrich(m);m['seconds']=time.perf_counter()-started
        report['vector_codebooks'].append(m);save();print('VQ',g,k,s,m['bytes'],round(m['saving_pct'],3),'estimated_full',round(m['full_size_estimate']),flush=True)
    # Fresh holdout distinguishes selected gains from selection on one sample.
    bestg=min(report['grammar'],key=lambda r:r['full_size_estimate'])
    bestv=min(report['vector_codebooks'],key=lambda r:r['full_size_estimate'])
    for family,r in [('grammar',bestg),('vq',bestv)]:
        if family=='grammar':_,m=grammar_encode(held,r['kind'],grammars[(r['kind'],r['rules'])],r['backend'])
        else:_,m=vq_encode(held,models[(r['group'],r['codebook_size'],r['stages'])])
        m=enrich(m);m['family']=family;report['confirmation'].append(m);save()
        print('HOLDOUT',family,m['bytes'],m['full_size_estimate'],flush=True)
    # Confirm both winning new families on one whole tensor, even if worse.
    report['full']=[]
    for family,r in [('grammar',bestg),('vq',bestv)]:
        print('FULL_START',family,flush=True);started=time.perf_counter()
        if family=='grammar':_,m=grammar_encode(allraw,r['kind'],grammars[(r['kind'],r['rules'])],r['backend'])
        else:_,m=vq_encode(allraw,models[(r['group'],r['codebook_size'],r['stages'])])
        m['family']=family;m['seconds']=time.perf_counter()-started;m['saving_pct']=100*(1-m['bytes']/m['source_bytes'])
        report['full'].append(m);save();print('FULL_DONE',family,m['bytes'],m['saving_pct'],flush=True)
    report['status']='completed';save();print('COMPLETE',flush=True)

if __name__=='__main__':run()
