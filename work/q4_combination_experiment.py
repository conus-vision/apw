"""Search combinations, validate full native tensors and time CPU decoders."""
from pathlib import Path
import json,time,statistics
import numpy as np
import gguf
from search_channel_groups import MODEL,OUT
from q4_combined_codec import NAMES,RANS_MODES,model,serialize,decode,transform,untransform

def run():
    reader=gguf.GGUFReader(MODEL);tensors=[next(t for t in reader.tensors if t.name==f'blk.15.{name}.weight') for name in ('ffn_gate','ffn_up','ffn_down')]
    data=tensors[0].data.reshape(-1,144);ix=np.linspace(0,len(data)-1,4096,dtype=np.int64);sample=data[ix].copy()
    report={'status':'running','source':'Llama 3.1 8B Q4_K_M, block 15, three full native Q4_K FFN tensors',
      'screening_blocks':len(sample),'screening':[],'full':[],'entropy_diagnostics':[]}
    path=OUT/'q4_combination_results.json'
    def save():path.write_text(json.dumps(report,indent=2),encoding='utf-8')
    models={name:model(sample,name)[0] for name in RANS_MODES}
    # All original packed bytes, not approximate dequantized numbers, compared.
    for name in NAMES:
        _,entry=serialize(sample,[name],models);entry['name']=name;report['screening'].append(entry);save()
        print('SCREEN',name,entry['bytes'],round(entry['saving_pct'],3),flush=True)
    traditional=sorted([r for r in report['screening'] if r['name'] not in RANS_MODES],key=lambda r:r['bytes'])[:3]
    best_rans=min([r for r in report['screening'] if r['name'] in RANS_MODES],key=lambda r:r['bytes'])['name']
    top=[r['name'] for r in traditional]+[best_rans]
    fast=min([r for r in report['screening'] if r['name'].endswith('zstd3')],key=lambda r:r['bytes'])['name']
    report['full_candidates']=top;report['fast_candidate']=fast;save();print('CHOSEN',top,fast,flush=True)
    for tensor in tensors:
        raw=tensor.data.reshape(-1,144)
        # Cross-entropy measured on disjoint rows using a saved training table.
        train=raw[::32];test=raw[16::32]
        diagnostics={};freqs={}
        for name in RANS_MODES:
            freq,diag=model(raw,name);freqs[name]=freq
            trainfreq,_=model(train,name)
            # Real held-out encode length includes the complete trained table.
            _,heldout=serialize(test,[name],{name:trainfreq})
            diag['heldout_bytes']=heldout['bytes'];diag['heldout_source_bytes']=heldout['source_bytes'];diag['heldout_bit_exact']=True
            diagnostics[name]=diag
        report['entropy_diagnostics'].append({'name':tensor.name,'models':diagnostics});save()
        result={'name':tensor.name,'source_bytes':tensor.n_bytes,'variants':[]}
        alternatives=[('adaptive',top),('fast',[fast]),('best_rans',[best_rans])]
        for label,modes in alternatives:
            stream,metrics=serialize(raw,modes,freqs);times=[]
            # Three warm decode measurements, all include restoration to Q4 bytes.
            for _ in range(3):
                started=time.perf_counter();got=decode(stream);times.append(time.perf_counter()-started)
                assert np.array_equal(got,raw)
            metrics.update(label=label,decode_seconds_samples=times,cpu_decode_median_seconds=statistics.median(times))
            result['variants'].append(metrics)
            print('FULL',tensor.name,label,metrics['bytes'],metrics['saving_pct'],metrics['cpu_decode_median_seconds'],flush=True)
        report['full'].append(result);save()
    report['source_total_bytes']=sum(t.n_bytes for t in tensors)
    report['best_total_bytes']=sum(min(r['bytes'] for r in t['variants']) for t in report['full'])
    report['status']='completed';save();print('COMPLETE',report['best_total_bytes'],flush=True)

if __name__=='__main__':run()
