"""Exact histograms for every native Q4_K tensor; shared model diagnostics."""
import ctypes as ct,json,time
from pathlib import Path
import numpy as np
import gguf
from search_channel_groups import MODEL,OUT
from q4_combined_codec import logical_codes,context
from q4_profile_groups import normalize

ROOT=Path(__file__).resolve().parent
def run():
    lib=ct.CDLL(str(ROOT/'q4_global_counts.dll'))
    lib.q4_counts.argtypes=[ct.c_void_p,ct.c_void_p,ct.c_size_t,ct.c_void_p]
    reader=gguf.GGUFReader(MODEL);tensors=[t for t in reader.tensors if t.tensor_type.name=='Q4_K']
    counts=[];items=[];start=time.perf_counter()
    for t in tensors:
        a=t.data.reshape(-1,144);c=np.zeros((256,16),np.uint64)
        for j in range(0,len(a),32768):
            raw=a[j:j+32768];q=np.ascontiguousarray(logical_codes(raw).ravel());base=np.ascontiguousarray(context(raw[:,:16],'rans_zero_scale')[0].ravel())
            lib.q4_counts(q.ctypes.data,base.ctypes.data,len(q),c.ctypes.data)
        assert int(c.sum())==int(t.n_elements)
        counts.append(c);items.append({'name':t.name,'kind':t.name.split('.')[-2],'blocks':len(a),'source_bytes':int(a.nbytes),'shape':[int(x) for x in t.shape]})
        print('GLOBAL_COUNTS',len(items),'/',len(tensors),t.name,round(time.perf_counter()-start,1),flush=True)
    counts=np.stack(counts);families=sorted(set(x['kind'] for x in items));ids=np.array([families.index(x['kind']) for x in items],np.uint16)
    personal=np.stack([normalize(c.astype(np.float64)) for c in counts])
    family=np.stack([normalize(counts[ids==i].sum(axis=0).astype(np.float64)) for i in range(len(families))])
    universal=normalize(counts.sum(axis=0).astype(np.float64))
    np.savez_compressed(OUT/'q4_global_statistics_tables.npz',counts=counts,personal=personal,family=family,universal=universal,family_ids=ids)
    def score(f):
        result=float(np.sum(-counts.astype(np.float64)*np.log2(f.astype(np.float64)/4096)))
        assert 0<result<=12*int(counts.sum())
        return result
    modes=[('per_tensor',personal,personal.nbytes),('per_family',family[ids],family.nbytes),('universal',np.broadcast_to(universal,counts.shape),universal.nbytes)]
    report={'status':'completed','tensors':items,'families':families,'source_bytes':sum(x['source_bytes'] for x in items),
      'weights':int(counts.sum()),'seconds':time.perf_counter()-start,'diagnostics':[]}
    for name,f,table_bytes in modes:
        bits=score(f);report['diagnostics'].append({'name':name,'quantized_probability_cross_entropy_bits':bits,'bits_per_code':bits/int(counts.sum()),'table_bytes':table_bytes,
          'estimated_code_and_table_bytes':bits/8+table_bytes,'scope':'Model-family estimate only; excludes native metadata, stream headers, and coder rounding. Not a universal entropy bound.'})
    (OUT/'q4_global_statistics.json').write_text(json.dumps(report,indent=2));print('GLOBAL_STATS_DONE',report['diagnostics'],flush=True)

if __name__=='__main__':run()
