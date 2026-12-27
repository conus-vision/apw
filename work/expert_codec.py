"""Full byte accounting and sampled CPU codec timings for the restored base.

Importance changes the codec, never which dense-model weights are evaluated.
All selected native byte streams and selectors are verified losslessly.
"""
import json,time,struct,zlib,statistics
from concurrent.futures import ThreadPoolExecutor,as_completed
import numpy as np,gguf,zstandard as zstd
from speculative_full_model import MODEL,ROOT,OUT
from group_sensitivity_scores import CACHE
from group_mixed_render import header,variant_arrays
from group_mixed_formats import encode_chunk,decode_chunk_native,pack_map,NAMES,SIZES
from mixed_quant_codec import encode_frame,decode_frame,FRAME

CHUNK=16384
METHODS=['raw_zstd3','planes_zstd9','planes_zstd19','context_rans']

def encode(parts,ids,method,models):
    if method!='planes_zstd19':return encode_chunk(parts,ids,method,models)
    packed=zstd.ZstdCompressor(level=3).compress(pack_map(ids));streams=[]
    for k in range(4):
        raw=np.ascontiguousarray(parts[k][ids==k]);n=len(raw)
        if not n:streams.append(b'');continue
        body=zstd.ZstdCompressor(level=19).compress(raw.T.copy().tobytes())
        if k==0:streams.append(struct.pack('<I',n)+body)
        else:
            original=raw.tobytes();tag=2
            if len(body)>=len(original):tag,body=0,original
            streams.append(FRAME.pack(tag,len(original),len(body),zlib.crc32(original))+body)
    return struct.pack('<4sI5I',b'GMC1',len(ids),len(packed),*map(len,streams))+packed+b''.join(streams)

def verify(blob,parts,ids,models):
    got,backids=decode_chunk_native(blob,models)
    assert np.array_equal(backids,ids)
    for k in range(4):assert np.array_equal(got[k],parts[k][ids==k])

def measure_tensor(t,local,scores,models):
    variants=variant_arrays(t);records=[]
    for b in range(0,len(local),CHUNK):
        ids=local[b:b+CHUNK];parts=[np.ascontiguousarray(a[b:b+CHUNK]) for a in variants]
        importance=float(np.maximum(scores[b:b+CHUNK,0,1],scores[b:b+CHUNK,1,1]).mean())
        item=dict(tensor=t.name,begin_group=b,groups=len(ids),importance=importance,
            native_bytes=int(np.sum(np.asarray(SIZES)[ids])),fp16_bytes=len(ids)*512,methods={})
        for method in METHODS:
            blob=encode(parts,ids,method,models);verify(blob,parts,ids,models)
            item['methods'][method]=dict(bytes=len(blob)+16,selector_bytes=struct.unpack_from('<I',blob,8)[0])
        records.append(item)
    return records

def benchmark(records,tensors,layout,ids,models):
    ordered=sorted(records,key=lambda x:(x['importance'],x['tensor'],x['begin_group']))
    chosen=[ordered[int(x*(len(ordered)-1))] for x in [0,.2,.4,.6,.8,1]];samples=[]
    for item in chosen:
        t=tensors[item['tensor']];b=item['begin_group'];l=layout[t.name]
        local=ids[l['begin']+b:l['begin']+b+item['groups']]
        parts=[np.ascontiguousarray(a[b:b+len(local)]) for a in variant_arrays(t)]
        entry=dict(tensor=t.name,begin_group=b,importance=item['importance'],native_bytes=item['native_bytes'],methods={})
        for method in METHODS:
            blob=encode(parts,local,method,models);verify(blob,parts,local,models)
            for _ in range(2):decode_chunk_native(blob,models)
            decode_times=[];encode_times=[]
            for _ in range(5):
                start=time.perf_counter();decoded=decode_chunk_native(blob,models);decode_times.append(time.perf_counter()-start)
            for _ in range(3):
                start=time.perf_counter();encoded=encode(parts,local,method,models);encode_times.append(time.perf_counter()-start)
                assert encoded==blob
            entry['methods'][method]=dict(bytes=len(blob)+16,decode_s=statistics.median(decode_times),encode_s=statistics.median(encode_times))
        samples.append(entry)
    native=sum(s['native_bytes'] for s in samples)
    summary={m:dict(decode_GB_s=native/sum(s['methods'][m]['decode_s'] for s in samples)/1e9,
        encode_GB_s=native/sum(s['methods'][m]['encode_s'] for s in samples)/1e9,
        sample_bytes=sum(s['methods'][m]['bytes'] for s in samples)) for m in METHODS}
    return dict(scope='Six deterministic importance-quantile mixed FFN chunks; serial CPU reference, medians after warmup. Not GPU speed, not tokens/s, no FP16 dequantization or GEMM.',samples=samples,summary=summary)

def run():
    # Training/native inference must finish before the CPU timing experiment.
    q=json.loads((OUT/'expert_quality.json').read_text());assert q['status']=='completed'
    start=time.perf_counter();plan=json.loads((OUT/'group_mixed_plans.json').read_text())
    layout={x['name']:x for x in plan['layout']};ids=np.load(CACHE/'teacher_restore.ids.npy',mmap_mode='r')
    reader=gguf.GGUFReader(MODEL);tensors={t.name:t for t in reader.tensors}
    previous=json.loads((OUT/'domain_compression_codec_results.json').read_text())['records']
    with np.load(OUT/'domain_compression_frequency_tables.npz') as f:models={k:f[k] for k in f.files}
    path=OUT/'expert_codec_results.json';report=dict(status='running',profile='teacher_restore',records=[])
    # Resume only complete tensor records from this deterministic measurement.
    if path.exists():
        old=json.loads(path.read_text());assert old['profile']=='teacher_restore';report=old
    done={x['tensor'] for x in report['records']}
    def save():path.write_text(json.dumps(report,indent=2))
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures=[]
        for name,l in layout.items():
            if name in done:continue
            scores=np.load(CACHE/(name+'.scores.npy'),mmap_mode='r')
            futures.append(pool.submit(measure_tensor,tensors[name],ids[l['begin']:l['end']],scores,models))
        for f in as_completed(futures):
            records=f.result();report['records'].extend(records);done.add(records[0]['tensor']);save()
            print('EXPERT_CODEC_TENSOR',len(done),len(layout),flush=True)
    records=report['records'];records.sort(key=lambda x:(list(layout).index(x['tensor']),x['begin_group']))
    ordered=sorted(records,key=lambda x:(-x['importance'],x['tensor'],x['begin_group']))
    rank={(r['tensor'],r['begin_group']):i for i,r in enumerate(ordered)}
    head,segments,renderbytes=header(reader,layout)
    hf=encode_frame(np.frombuffer(head,np.uint8).reshape(-1,1),'HEADER','raw_zstd3',{})
    assert decode_frame(hf,'HEADER',1,{}).tobytes()==head
    profiles={}
    cases=[('all_raw','raw_zstd3','raw_zstd3',None),('all_fast','planes_zstd9','planes_zstd9',None),
        ('slow_encode_fast_decode','planes_zstd19','planes_zstd9',None),('all_rans','context_rans','context_rans',None)]
    cases += [(f'expert_fast{p}','context_rans','planes_zstd9',p/100) for p in [25,50,75]]
    for name,selected_method,other_method,fraction in cases:
        selected_bytes=0;mapbytes=0;fastchunks=0;uses_rans=selected_method=='context_rans'
        for r in records:
            m=selected_method
            if fraction is not None and rank[(r['tensor'],r['begin_group'])]<round(len(records)*fraction):m='planes_zstd9';fastchunks+=1
            selected_bytes+=r['methods'][m]['bytes'];mapbytes+=r['methods'][m]['selector_bytes']
        otherbytes=sum(previous[t.name+'|'+t.tensor_type.name]['methods'][other_method]['bytes'] for t in reader.tensors if t.name not in layout)
        spec=dict(version=1,render_bytes=renderbytes,segments=segments,group_weights=256,ternary_scale_group=128,
            chunk_groups=CHUNK,models={k:v.tolist() for k,v in models.items()} if uses_rans else {},zero_fill_alignment_gaps=True)
        metadata=12+len(zstd.ZstdCompressor(level=9).compress(json.dumps(spec,separators=(',',':')).encode()))
        basebytes=selected_bytes+otherbytes+len(hf)+16+metadata
        adapter=(OUT/'expert_adapter_r8.gguf').stat().st_size
        profiles[name]=dict(base_bytes=basebytes,adapter_bytes=adapter,total_bytes=basebytes+adapter,
            saving_pct=100*(1-(basebytes+adapter)/MODEL.stat().st_size),selected_bytes=selected_bytes,other_bytes=otherbytes,
            metadata_bytes=metadata,selector_bytes=mapbytes,fast_selected_chunks=fastchunks,other_codec=other_method)
    report.update(profiles=profiles,original_bytes=MODEL.stat().st_size,all_selected_roundtrip=True,
        chunks=len(records),selected_native_bytes=sum(r['native_bytes'] for r in records),
        selected_fp16_bytes=sum(r['fp16_bytes'] for r in records),
        scope='Actual frame lengths plus original unchanged streams, header, selectors, rANS tables, indices and full uncompressed GGUF adapter. Unchanged streams reused from prior byte-exact tests. No compressed GPU runtime implemented.',
        importance='Mean maximum of code/math Q2 local activation error, independent of selected current precision; not semantic ownership or usage frequency.')
    save();report['benchmark']=benchmark(records,tensors,layout,ids,models)
    report['status']='completed';report['elapsed_s']=time.perf_counter()-start;save()
    print('EXPERT_CODECS_COMPLETE',profiles,report['benchmark']['summary'],flush=True)

if __name__=='__main__':run()
