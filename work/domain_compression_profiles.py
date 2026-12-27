"""Reproducible nested quantization profiles; selection uses old calibration only."""
import json
import gguf
from speculative_full_model import MODEL, ROOT, OUT
from domain_native_quantize import cached_tensor, quantize
from domain_sensitive_experiment import score, evaluate, questions
from domain_quality_gate import assess_quality

PATH=OUT/'domain_compression_profiles.json'
_reader=None

def cache_one(pair):
    global _reader
    if _reader is None:_reader={t.name:t for t in gguf.GGUFReader(MODEL).tensors}
    name,bits=pair
    cached_tensor(_reader[name],bits)
    return name,bits

def build():
    old=json.loads((OUT/'domain_sensitive_results.json').read_text())
    reader=gguf.GGUFReader(MODEL)
    ranked=sorted([x for x in old['ablations'] if x['bits']==3],key=score)
    order=[6,7]+[int(x['regions'][0].split('_')[2])//4 for x in ranked if int(x['regions'][0].split('_')[2])//4 not in (6,7)]
    profiles=[dict(name='original',bits=None,selected=[])]
    for bits,count in [(3,8),(2,8),(2,16),(2,24),(3,32),(2,32)]:
        layers={i for band in order[:count//4] for i in range(band*4,band*4+4)}
        selected=[t.name for t in reader.tensors if t.tensor_type.name=='Q4_K' and '.ffn_' in t.name and int(t.name.split('.')[1]) in layers]
        profiles.append(dict(name=f'ffn{count}_q{bits}',bits=bits,layers=sorted(layers),selected=selected))
    profiles.append(dict(name='all_q4_to_q2_control',bits=2,selected=[t.name for t in reader.tensors if t.tensor_type.name=='Q4_K']))
    result=dict(source=str(MODEL),source_bytes=MODEL.stat().st_size,band_order=order,profiles=profiles,
                selection='First 8 layers retained from previous experiment; extensions ranked using Q3 calibration protected-domain sensitivity only. Q2 allocation is not optimized anew. All-Q4 is an aggressive non-domain-specific control.')
    PATH.write_text(json.dumps(result,indent=2))
    return result,reader

def prepare():
    result,reader=build();by_name={t.name:t for t in reader.tensors}
    needed=sorted({(name,p['bits']) for p in result['profiles'] for name in p['selected']})
    from concurrent.futures import ProcessPoolExecutor,as_completed
    with ProcessPoolExecutor(max_workers=4) as pool:
        futures=[pool.submit(cache_one,pair) for pair in needed]
        for i,f in enumerate(as_completed(futures)):
            name,bits=f.result()
            if i%10==0:print('CACHE',i,len(needed),name,bits,flush=True)
    print('PROFILE_CACHE_COMPLETE',len(needed),flush=True)

def quality():
    result=json.loads(PATH.read_text());reader=gguf.GGUFReader(MODEL)
    previous=json.loads((OUT/'domain_sensitive_results.json').read_text());baseline=previous['baseline']
    profile=json.loads((OUT/'domain_quantization_profile_strict.json').read_text())
    path=OUT/'domain_compression_quality.json'
    report=json.loads(path.read_text()) if path.exists() else dict(status='running',baseline=baseline,profiles={})
    report['profiles']['ffn8_q3']=previous['combined_profile']
    report['profiles']['ffn8_q2']=json.loads((OUT/'domain_precision_results.json').read_text())
    for p in result['profiles'][1:]:
        if p['name'] not in report['profiles']:
            q=quantize(reader,p['selected'],p['bits'],p['name'],ROOT/'domain_trial.gguf')
            e=evaluate(ROOT/'domain_trial.gguf','compression_'+p['name'],questions())
            e.update(quantization=q,bits=p['bits'],layers=p.get('layers'))
            report['profiles'][p['name']]=e
        e=report['profiles'][p['name']]
        e['quality_gate']=assess_quality(e,baseline,profile)
        path.write_text(json.dumps(report,indent=2))
        print('QUALITY_COMPLETE',p['name'],e['summary'],flush=True)
    report.update(status='completed',note='Development pilot reused from earlier experiments, not fresh independent validation. No complete semantic isolation is claimed.')
    path.write_text(json.dumps(report,indent=2))

if __name__=='__main__':
    import sys
    if '--quality' in sys.argv:quality()
    else:prepare()
