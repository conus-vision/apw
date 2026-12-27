"""Check larger context tables after amortizing their cost over full tensors."""
import json,time,statistics
import numpy as np
import gguf
from search_channel_groups import MODEL,OUT
from q4_combined_codec import model,serialize,decode

def run():
    path=OUT/'q4_combination_results.json';report=json.loads(path.read_text());reader=gguf.GGUFReader(MODEL)
    for result in report['full']:
        tensor=next(t for t in reader.tensors if t.name==result['name']);raw=tensor.data.reshape(-1,144)
        for name in ('rans_zero_scale','rans_zero_previous'):
            if name in [r['label'] for r in result['variants']]:continue
            freq,_=model(raw,name);stream,metrics=serialize(raw,[name],{name:freq});times=[]
            for _ in range(3):
                start=time.perf_counter();got=decode(stream);times.append(time.perf_counter()-start)
                assert np.array_equal(got,raw)
            metrics.update(label=name,decode_seconds_samples=times,cpu_decode_median_seconds=statistics.median(times))
            result['variants'].append(metrics)
            print('FULL_ADDITIONAL',result['name'],name,metrics['bytes'],metrics['saving_pct'],flush=True)
            path.write_text(json.dumps(report,indent=2))
    report['best_total_bytes']=sum(min(r['bytes'] for r in t['variants']) for t in report['full'])
    report['extended_contexts_completed']=True;path.write_text(json.dumps(report,indent=2))
    print('COMPLETE',report['best_total_bytes'],flush=True)

if __name__=='__main__':run()
