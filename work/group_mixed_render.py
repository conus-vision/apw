"""Render mixed groups to a native FP16 GGUF for actual inference evaluation only.

The expanded GGUF is not the compressed artifact; compressed bytes are measured separately.
"""
import json,struct,time,gc
from concurrent.futures import ThreadPoolExecutor,as_completed
import numpy as np,gguf
from speculative_full_model import MODEL,ROOT,OUT
from group_sensitivity_scores import CACHE
from group_mixed_formats import values,SIZES

def header(reader,selected):
    with MODEL.open('rb') as f:head=bytearray(f.read(reader.data_offset))
    cursor=0;segments=[]
    for t in reader.tensors:
        cursor=(cursor+31)//32*32;changed=t.name in selected
        typ=gguf.GGMLQuantizationType.F16 if changed else t.tensor_type
        size=t.n_elements*2 if changed else t.n_bytes
        p=t.field.offset+8+len(t.name.encode())+4+8*len(t.shape)
        struct.pack_into('<IQ',head,p,int(typ),cursor)
        segments.append(dict(name=t.name,offset=reader.data_offset+cursor,bytes=size,type=typ.name,mixed=changed));cursor+=size
    return bytes(head),segments,reader.data_offset+cursor

def variant_arrays(t):
    return [np.memmap(CACHE/(t.name+'.T128.bin'),np.uint8,'r').reshape(-1,56),
            np.memmap(ROOT/'domain_quant_cache'/f'{t.name}_Q2_K.bin',np.uint8,'r').reshape(-1,84),
            np.memmap(ROOT/'domain_quant_cache'/f'{t.name}_Q3_K.bin',np.uint8,'r').reshape(-1,110),
            np.asarray(t.data).reshape(-1,144)]

def render(name,reference=False):
    plan=json.loads((OUT/'group_mixed_plans.json').read_text());layout={r['name']:r for r in plan['layout']}
    ids=None if reference else np.load(CACHE/(name+'.ids.npy'),mmap_mode='r')
    reader=gguf.GGUFReader(MODEL);head,segments,size=header(reader,layout);output=ROOT/'group_mixed_trial.gguf'
    assert output.resolve()!=MODEL.resolve();start=time.perf_counter();changed=0
    with output.open('wb') as dest,MODEL.open('rb') as src:
        dest.write(head);dest.truncate(size)
        for t,seg in zip(reader.tensors,segments):
            if t.name not in layout:
                dest.seek(seg['offset'])
                src.seek(t.data_offset);remain=t.n_bytes
                while remain:
                    data=src.read(min(remain,16*1024*1024));assert data;dest.write(data);remain-=len(data)
    # Each worker writes one disjoint, validated tensor interval in this owned file.
    def write_tensor(t,seg):
        item=layout[t.name]
        arrays=[None,None,None,np.asarray(t.data).reshape(-1,144)] if reference else variant_arrays(t)
        local=np.full(item['groups'],3,np.uint8) if reference else ids[item['begin']:item['end']]
        with output.open('r+b') as dest:
            dest.seek(seg['offset'])
            for begin in range(0,len(local),4096):
                selected=local[begin:begin+4096];result=np.empty((len(selected),256),'<f2')
                for k in range(4):
                    mask=selected==k
                    if mask.any():result[mask]=values(arrays[k][begin:begin+4096][mask],k)
                assert np.isfinite(result).all();dest.write(result.tobytes())
            assert dest.tell()==seg['offset']+seg['bytes']
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures=[pool.submit(write_tensor,t,seg) for t,seg in zip(reader.tensors,segments) if t.name in layout]
        for f in as_completed(futures):
            f.result();changed+=1
            (OUT/'group_render_progress.json').write_text(json.dumps(dict(profile=name,completed_tensors=changed,total=len(layout))))
    assert output.stat().st_size==size
    # Unchanged data equality, plus format checks for all modified tensors.
    check=gguf.GGUFReader(output)
    for src,t in zip(reader.tensors,check.tensors):
        if src.name not in layout:assert t.tensor_type==src.tensor_type and np.array_equal(t.data,src.data)
        else:assert t.tensor_type==gguf.GGMLQuantizationType.F16
    del check;gc.collect()
    result=dict(name=name,evaluation_GGUF_bytes=size,changed_tensors=changed,unselected_bit_exact=True,reference=reference,elapsed_s=time.perf_counter()-start)
    print('GROUP_RENDER',result,flush=True);return output,result
