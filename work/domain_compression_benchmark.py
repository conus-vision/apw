"""All-byte compression accounting for mixed GGUF profiles, with verified chunk decoding.

Repeated unchanged tensors are encoded once and reused in totals, never estimated.
Final streams consist of MXC1 + uint32 JSON size + zstd JSON + uint32 record count,
uint64[2] index entries (compressed/decoded offsets), then framed records.
The JSON describes GGUF segments, frequency tables and the original GGUF length.
"""
import json, struct, time, gc, lzma, hashlib
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import gguf
import zstandard as zstd
from speculative_full_model import MODEL, ROOT, OUT
from domain_compression_profiles import PATH
from domain_native_quantize import cached_tensor
from mixed_quant_codec import METHODS,SIZES,FRAME,INDEX_BYTES,plane,train,encode_frame,decode_frame,tests

CHUNK_BLOCKS=16384
RESULT=OUT/'domain_compression_codec_results.json'

def variants(reader,profiles):
    by={t.name:t for t in reader.tensors};items={}
    for t in reader.tensors:items[(t.name,t.tensor_type.name)]=(None,t)
    for p in profiles:
        for name in p['selected']:
            target=f"Q{p['bits']}_K";path=ROOT/'domain_quant_cache'/f'{name}_{target}.bin'
            items[(name,target)]=(path,by[name])
    return items

def array(item,typ):
    path,t=item;s=SIZES[typ]
    return (np.memmap(path,np.uint8,'r') if path else np.asarray(t.data).view(np.uint8)).reshape(-1,s)

def model_tables(items):
    models={}
    for typ in ('Q2_K','Q3_K','Q4_K'):
        samples=[]
        for (name,ty),item in items.items():
            if ty==typ:
                if item[0] is not None and not item[0].is_file():continue
                a=array(item,typ);idx=np.linspace(0,len(a)-1,min(128,len(a)),dtype=np.int64)
                samples.append(a[idx].copy())
        models[typ]=train(np.concatenate(samples),typ)
    return models

def screen(items,models):
    result=[]
    for typ in ('Q2_K','Q3_K','Q4_K','Q6_K'):
        relevant=[(key,item) for key,item in items.items() if key[1]==typ and (item[0] is None or item[0].is_file())]
        selected=np.linspace(0,len(relevant)-1,min(8,len(relevant)),dtype=int)
        samples=[]
        for i in selected:
            a=array(relevant[i][1],typ);start=max(0,len(a)//2-512);samples.append(a[start:start+1024].copy())
        raw=np.concatenate(samples);r=dict(type=typ,native_bytes=raw.nbytes,methods={})
        for method in METHODS[:-1]:
            t=time.perf_counter();frame=encode_frame(raw,typ,method,models);enc=time.perf_counter()-t
            t=time.perf_counter();got=decode_frame(frame,typ,raw.shape[1],models);dec=time.perf_counter()-t
            assert np.array_equal(raw,got)
            r['methods'][method]=dict(bytes=len(frame)+INDEX_BYTES,encode_s=enc,decode_s=dec)
        for kind in ('raw','planes','bits'):
            transformed=plane(raw,kind).tobytes();t=time.perf_counter();body=lzma.compress(transformed,preset=6);enc=time.perf_counter()-t
            t=time.perf_counter();back=lzma.decompress(body);got=plane(np.frombuffer(back,np.uint8).reshape(raw.shape),kind,True);dec=time.perf_counter()-t
            assert np.array_equal(raw,got)
            r['methods'][kind+'_lzma6']=dict(bytes=len(body)+FRAME.size+INDEX_BYTES,encode_s=enc,decode_s=dec)
        result.append(r);print('SCREEN',typ,r['native_bytes'],{k:v['bytes'] for k,v in r['methods'].items()},flush=True)
    (OUT/'domain_compression_codec_screen.json').write_text(json.dumps(result,indent=2))
    return result

def measured_tensor(raw,typ,models,pool):
    result=dict(native_bytes=raw.nbytes,chunks=0,methods={m:dict(bytes=0,selected_tags={}) for m in METHODS})
    for start in range(0,len(raw),CHUNK_BLOCKS):
        part=np.ascontiguousarray(raw[start:start+CHUNK_BLOCKS]);original=part.tobytes()
        def one(method):
            frame=encode_frame(part,typ,method,models)
            got=decode_frame(frame,typ,part.shape[1],models)
            assert got.tobytes()==original,(typ,method,start)
            return frame
        frames=list(pool.map(one,METHODS[:-1]));frames.append(min(frames,key=len))
        for method,frame in zip(METHODS,frames):
            r=result['methods'][method];r['bytes']+=len(frame)+INDEX_BYTES
            tag=str(frame[0]);r['selected_tags'][tag]=r['selected_tags'].get(tag,0)+1
        result['chunks']+=1
    return result

def header_and_segments(reader,p):
    with MODEL.open('rb') as f:header=bytearray(f.read(reader.data_offset))
    selected=set(p['selected']);cursor=0;segments=[]
    for t in reader.tensors:
        cursor=(cursor+31)//32*32
        typ=f"Q{p['bits']}_K" if t.name in selected else t.tensor_type.name
        size=t.n_elements//256*SIZES[typ] if t.name in selected else t.n_bytes
        code=int(getattr(gguf.GGMLQuantizationType,typ))
        pos=t.field.offset+8+len(t.name.encode())+4+8*len(t.shape)
        struct.pack_into('<IQ',header,pos,code,cursor)
        segments.append(dict(name=t.name,offset=reader.data_offset+cursor,bytes=int(size),type=typ,block=SIZES[typ]))
        cursor+=size
    if not selected:
        assert bytes(header)==MODEL.open('rb').read(reader.data_offset)
        assert reader.data_offset+cursor==MODEL.stat().st_size
        assert all(s['offset']==t.data_offset for s,t in zip(segments,reader.tensors))
    return bytes(header),segments,reader.data_offset+cursor

def totals(reader,profiles,records,models):
    results=[]
    for p in profiles:
        header,segments,native=header_and_segments(reader,p)
        pr=dict(name=p['name'],native_bytes=native,native_saving_pct=100*(1-native/MODEL.stat().st_size),methods={})
        # All alignment gaps are zero in this checkpoint and in newly rebuilt copies.
        with MODEL.open('rb') as f:
            previous=reader.data_offset
            for t in reader.tensors:
                f.seek(previous);assert not any(f.read(t.data_offset-previous));previous=t.data_offset+t.n_bytes
        for method in METHODS:
            used_models={k:v.tolist() for k,v in models.items() if k in {s['type'] for s in segments}} if method in ('hybrid','context_rans') else {}
            spec=dict(version=1,native_bytes=native,segments=segments,models=used_models,chunk_blocks=CHUNK_BLOCKS,zero_fill_gaps=True)
            spec_bytes=zstd.ZstdCompressor(level=9).compress(json.dumps(spec,separators=(',',':')).encode())
            assert json.loads(zstd.ZstdDecompressor().decompress(spec_bytes))==spec
            metadata_bytes=12+len(spec_bytes)
            hraw=np.frombuffer(header,np.uint8).reshape(-1,1)
            hm=method if method not in ('hybrid','context_rans') else 'raw_zstd3'
            hf=encode_frame(hraw,'HEADER',hm,{})
            assert decode_frame(hf,'HEADER',1,{}).tobytes()==header
            body_bytes=len(hf)+INDEX_BYTES;chunks=1;tags={}
            for seg in segments:
                entry=records[seg['name']+'|'+seg['type']];assert entry['native_bytes']==seg['bytes']
                body_bytes+=entry['methods'][method]['bytes'];chunks+=entry['chunks']
                for tag,n in entry['methods'][method]['selected_tags'].items():tags[tag]=tags.get(tag,0)+n
            total=metadata_bytes+body_bytes
            pr['methods'][method]=dict(bytes=total,metadata_bytes=metadata_bytes,chunk_count=chunks,
                saving_vs_original_pct=100*(1-total/MODEL.stat().st_size),lossless_stage_saving_pct=100*(1-total/native),selected_tags=tags)
        results.append(pr)
    for p in results:
        for method,value in p['methods'].items():
            value['saving_vs_compressed_original_pct']=100*(1-value['bytes']/results[0]['methods'][method]['bytes'])
    return results

def run():
    tests();config=json.loads(PATH.read_text());reader=gguf.GGUFReader(MODEL)
    items=variants(reader,config['profiles']);table_path=OUT/'domain_compression_frequency_tables.npz'
    if table_path.exists():
        with np.load(table_path) as saved:models={k:saved[k] for k in saved.files}
    else:
        models=model_tables(items)
        np.savez_compressed(table_path,**models)
    screen(items,models)
    report=json.loads(RESULT.read_text()) if RESULT.exists() else dict(status='running',records={})
    report.update(chunk_blocks=CHUNK_BLOCKS,methods=METHODS,source_bytes=MODEL.stat().st_size,
                  verification='Each complete frame of every algorithm is decoded and compared byte for byte; all original and converted tensor bytes are covered. Reused tensors are encoded once and their measured lengths reused. No entropy-only estimates.',
                  timing='Codec trials execute concurrently; full-run wall time is not a speed comparison. Screen timings are sequential CPU measurements.')
    with ThreadPoolExecutor(max_workers=6) as pool:
        for i,(key,item) in enumerate(items.items()):
            name,typ=key;k=name+'|'+typ
            if k in report['records']:continue
            started=time.perf_counter();raw=array(item,typ)
            r=measured_tensor(raw,typ,models,pool);r['wall_s']=time.perf_counter()-started
            report['records'][k]=r;del raw;gc.collect()
            RESULT.write_text(json.dumps(report,indent=2))
            print('FULL_CODEC',i+1,len(items),k,r['native_bytes'],round(r['wall_s'],2),flush=True)
    report['profiles']=totals(reader,config['profiles'],report['records'],models)
    report['status']='completed';RESULT.write_text(json.dumps(report,indent=2))
    print('COMPRESSION_COMPLETE',[(p['name'],p['methods']['hybrid']['saving_vs_original_pct']) for p in report['profiles']],flush=True)

if __name__=='__main__':run()
