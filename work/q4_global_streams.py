"""Stream every Q4_K tensor through personal/shared models with exact size accounting."""
import json,struct,time
import numpy as np
import gguf
from search_channel_groups import MODEL,OUT
from q4_combined_codec import encode_rans,decode_rans

def run(tree=False):
    stats=json.loads((OUT/'q4_global_statistics.json').read_text());tables=np.load(OUT/'q4_global_statistics_tables.npz')
    reader=gguf.GGUFReader(MODEL);tensors={t.name:t for t in reader.tensors};chunk=65536
    modes={'per_tensor':(tables['personal'],np.arange(len(stats['tensors']))),'per_family':(tables['family'],tables['family_ids'])}
    if tree:
        chosen=np.load(OUT/'q4_matrix_tree_tables.npz');modes={'matrix_tree':(chosen['models'],chosen['model_ids'])}
    work={name:{'payload_bytes':0,'offsets':[0],'tensors':[],'encode_seconds':0.,'decode_seconds':0.,'all_bytes_verified':True} for name in modes}
    report={'status':'running','source_bytes':stats['source_bytes'],'weights':stats['weights'],'tensor_count':len(stats['tensors']),
      'chunk_blocks':chunk,'scope':'All native Q4_K tensors only. Q6_K/F32 tensors and GGUF metadata are not in this denominator. Each stream part is serialized and decoded; the multi-GB concatenation is not retained.','results':{}}
    path=OUT/('q4_matrix_tree_stream_results.json' if tree else 'q4_global_stream_results.json');start=time.perf_counter()
    for ti,item in enumerate(stats['tensors']):
        raw=tensors[item['name']].data.reshape(-1,144)
        for name,(f,ids) in modes.items():
            work[name]['tensors'].append({'name':item['name'],'shape':item['shape'],'blocks':len(raw),'model_id':int(ids[ti]),'first_chunk':len(work[name]['offsets'])-1})
        for offset in range(0,len(raw),chunk):
            a=raw[offset:offset+chunk]
            for name,(f,ids) in modes.items():
                freq=np.ascontiguousarray(f[int(ids[ti])]);s=time.perf_counter();body=encode_rans(a,'rans_zero_scale',freq);work[name]['encode_seconds']+=time.perf_counter()-s
                # A byte marks compressed/native fallback; even this byte is charged.
                compressed=len(body)<a.nbytes;record=bytes([int(compressed)])+(body if compressed else a.tobytes())
                s=time.perf_counter();restored=decode_rans(record[1:],'rans_zero_scale',freq,len(a)) if compressed else np.frombuffer(record[1:],np.uint8).reshape(a.shape)
                work[name]['decode_seconds']+=time.perf_counter()-s;assert np.array_equal(restored,a)
                work[name]['payload_bytes']+=len(record);work[name]['offsets'].append(work[name]['payload_bytes'])
        if (ti+1)%8==0:print('GLOBAL_STREAMS',ti+1,'/',len(stats['tensors']),round(time.perf_counter()-start,1),flush=True)
    for name,(f,ids) in modes.items():
        w=work[name];directory={'format':'WQG1','chunk_blocks':chunk,'models':len(f),'model_shape':[256,16],'tensors':w['tensors'],'offsets':w['offsets']}
        encoded=json.dumps(directory,separators=(',',':')).encode();header=b'WQG1'+struct.pack('<I',len(encoded))+encoded+f.astype('<u2').tobytes()
        length=struct.unpack_from('<I',header,4)[0];decoded=json.loads(header[8:8+length]);assert decoded==directory
        assert np.array_equal(np.frombuffer(header,'<u2',offset=8+length).reshape(f.shape),f)
        size=len(header)+w['payload_bytes'];report['results'][name]={'bytes':size,'saving_pct':100*(1-size/stats['source_bytes']),
           'header_directory_tables_bytes':len(header),'probability_tables_bytes':f.nbytes,'payload_bytes':w['payload_bytes'],'chunks':len(w['offsets'])-1,
           'bit_exact':True,'encode_seconds_sum':w['encode_seconds'],'decode_seconds_sum':w['decode_seconds']}
    report['status']='completed';report['wall_seconds']=time.perf_counter()-start
    path.write_text(json.dumps(report,indent=2));print('GLOBAL_STREAMS_COMPLETE',report['results'],flush=True)

if __name__=='__main__':
    import sys
    run('--tree' in sys.argv)
