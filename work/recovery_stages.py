"""Separate native mixed representation size from subsequent entropy coding."""
import json
from speculative_full_model import OUT,MODEL

def run():
    plans=json.loads((OUT/'group_mixed_plans.json').read_text());sizes=json.loads((OUT/'group_mixed_sizes.json').read_text())
    source=MODEL.stat().st_size;n=plans['groups']
    result=dict(source_bytes=source,scope='Native mixed payload plus packed 2-bit selectors and original GGUF header; excludes small custom framing differences, so ratios are approximate. Entropy-coded sizes are actual full serialized byte counts.',profiles={})
    for p in plans['profiles']:
        native=source-n*144+sum(int(c)*b for c,b in zip(p['group_counts'],[56,84,110,144]))+(n+3)//4
        result['profiles'][p['name']]=dict(native_mixed_estimate_bytes=native,quantization_saving_pct=100*(1-native/source),
            codecs={m:dict(bytes=r['bytes'],additional_lossless_saving_pct=100*(1-r['bytes']/native),total_saving_pct=r['saving_pct']) for m,r in sizes['profiles'][p['name']]['methods'].items()})
    (OUT/'recovery_compression_stages.json').write_text(json.dumps(result,indent=2));return result

if __name__=='__main__':print(json.dumps(run()['profiles']['protected30'],indent=2))
