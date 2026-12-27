"""Actual compressed lengths including selectors, tables, native metadata and offsets."""
import json,time,struct
from concurrent.futures import ThreadPoolExecutor,as_completed
import numpy as np,gguf,zstandard as zstd
from speculative_full_model import MODEL,ROOT,OUT
from group_mixed_render import header,variant_arrays
from group_sensitivity_scores import CACHE
from group_mixed_formats import encode_chunk,decode_chunk_native,values
from mixed_quant_codec import encode_frame,decode_frame

METHODS=['raw_zstd3','planes_zstd9','context_rans'];CHUNK=16384

def measure_tensor(t,local,models):
    variants=variant_arrays(t);result={m:dict(bytes=0,selector_bytes=0,frames=0) for m in METHODS}
    for begin in range(0,len(local),CHUNK):
        groupids=local[begin:begin+CHUNK];parts=[np.ascontiguousarray(a[begin:begin+CHUNK]) for a in variants]
        for method in METHODS:
            blob=encode_chunk(parts,groupids,method,models);got,backids=decode_chunk_native(blob,models)
            assert np.array_equal(backids,groupids)
            for k in range(4):assert np.array_equal(got[k],parts[k][groupids==k])
            item=result[method];item['bytes']+=len(blob)+16;item['selector_bytes']+=struct.unpack_from('<I',blob,8)[0];item['frames']+=1
    return result

def run(names=None):
    plan=json.loads((OUT/'group_mixed_plans.json').read_text());layout={r['name']:r for r in plan['layout']};reader=gguf.GGUFReader(MODEL)
    previous=json.loads((OUT/'domain_compression_codec_results.json').read_text())['records']
    with np.load(OUT/'domain_compression_frequency_tables.npz') as f:models={k:f[k] for k in f.files}
    path=OUT/'group_mixed_sizes.json';report=json.loads(path.read_text()) if path.exists() else dict(status='running',profiles={})
    if names is None:names=[p['name'] for p in plan['profiles']]
    for name in names:
        if name in report['profiles']:continue
        ids=np.load(CACHE/(name+'.ids.npy'),mmap_mode='r');head,segments,native=header(reader,layout)
        result=dict(methods={m:dict(bytes=0,selector_bytes=0,frames=1) for m in METHODS},evaluation_GGUF_bytes=native)
        start=time.perf_counter()
        for t,seg in zip(reader.tensors,segments):
            if t.name not in layout:
                for method in METHODS:
                    entry=previous[t.name+'|'+t.tensor_type.name]
                    result['methods'][method]['bytes']+=entry['methods'][method]['bytes']
                    result['methods'][method]['frames']+=entry['chunks']
                continue
        with ThreadPoolExecutor(max_workers=4) as pool:
            futures=[pool.submit(measure_tensor,t,ids[layout[t.name]['begin']:layout[t.name]['end']],models) for t in reader.tensors if t.name in layout]
            done=0
            for f in as_completed(futures):
                part=f.result();done+=1
                for method in METHODS:
                    for field in ('bytes','selector_bytes','frames'):result['methods'][method][field]+=part[method][field]
                (OUT/'group_measure_progress.json').write_text(json.dumps(dict(profile=name,completed_tensors=done,total=len(layout))))
        for method,item in result['methods'].items():
            spec=dict(version=1,render_bytes=native,segments=segments,group_weights=256,ternary_scale_group=128,
                chunk_groups=CHUNK,models={k:v.tolist() for k,v in models.items()} if method=='context_rans' else {},zero_fill_alignment_gaps=True)
            specbytes=zstd.ZstdCompressor(level=9).compress(json.dumps(spec,separators=(',',':')).encode())
            hf=encode_frame(np.frombuffer(head,np.uint8).reshape(-1,1),'HEADER','raw_zstd3',{})
            assert decode_frame(hf,'HEADER',1,{}).tobytes()==head
            item['metadata_bytes']=12+len(specbytes);item['bytes']+=item['metadata_bytes']+len(hf)+16
            item['saving_pct']=100*(1-item['bytes']/MODEL.stat().st_size)
        result['elapsed_s']=time.perf_counter()-start;report['profiles'][name]=result
        path.write_text(json.dumps(report,indent=2));print('GROUP_COMPRESSED',name,{m:r['saving_pct'] for m,r in result['methods'].items()},flush=True)
    report['status']='completed';report['scope']='Actual serialized group streams plus all unmodified tensor streams, header, models, group selectors and indices. Native quantization bytes and selectors decoded exactly for every group; deterministic FP16 rendering separately roundtrip-tested. Initial profiles additionally compared every decoded FP16 value. CPU reference only; expanded evaluation GGUF is not a memory-efficient runtime.'
    path.write_text(json.dumps(report,indent=2))

if __name__=='__main__':
    import sys
    run(sys.argv[1:] or None)
