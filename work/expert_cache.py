"""Trace simulation and explicit resident-byte accounting, not a GPU benchmark."""
import json
from collections import OrderedDict
from speculative_full_model import OUT

def run():
    codec=json.loads((OUT/'expert_codec_results.json').read_text());assert codec['status']=='completed'
    records=codec['records'];n=len(records);cycles=8
    priority=sorted(range(n),key=lambda i:-records[i]['importance']);rows=[]
    for fraction in [.25,.5,.75]:
        capacity=round(n*fraction);pinned=set(priority[:capacity]);lru=OrderedDict();hits=[]
        for step in range(cycles):
            count=0
            for i in range(n):
                if i in lru:count+=1;lru.move_to_end(i)
                else:
                    if len(lru)==capacity:lru.popitem(last=False)
                    lru[i]=True
            hits.append(count)
        # At least one nonresident block must also be decoded for execution.
        native_cache=sum(records[i]['native_bytes'] for i in pinned)
        fp16_cache=sum(records[i]['fp16_bytes'] for i in pinned)
        transient_native=max(r['native_bytes'] for i,r in enumerate(records) if i not in pinned)
        transient_fp16=max(r['fp16_bytes'] for i,r in enumerate(records) if i not in pinned)
        base=codec['profiles'][f'expert_fast{int(fraction*100)}']['total_bytes']
        rows.append(dict(fraction=fraction,pinned_chunks=capacity,lru_hits_per_cycle=hits,
            lru_steady_hit_pct=100*sum(hits[1:])/((cycles-1)*n),pinned_steady_hit_pct=100*capacity/n,
            native_cache_bytes=native_cache,fp16_cache_bytes=fp16_cache,
            native_resident_lower_bound_bytes=base+native_cache+transient_native,
            fp16_resident_lower_bound_bytes=base+fp16_cache+transient_fp16,
            native_lower_bound_saving_pct=100*(1-(base+native_cache+transient_native)/codec['original_bytes']),
            fp16_lower_bound_saving_pct=100*(1-(base+fp16_cache+transient_fp16)/codec['original_bytes'])))
    report=dict(status='completed',assumption='One complete cyclic scan of all selected dense FFN chunks per token, eight tokens; no prefetch. Pinning caches fixed importance-ranked chunks. This is a synthetic access trace, not measured model accesses or MoE routing.',
        rows=rows,omitted='KV cache, activations, decode workspace, allocator alignment, unchanged-tensor working buffers, routing metadata and concurrent requests. Resident values are optimistic lower bounds only; no GPU-native mixed-format kernels implemented.',
        compressed_original_retained=True,recompression_needed_for_immutable_inference=False)
    (OUT/'expert_cache_results.json').write_text(json.dumps(report,indent=2));print('EXPERT_CACHE_COMPLETE',rows,flush=True)

if __name__=='__main__':run()
