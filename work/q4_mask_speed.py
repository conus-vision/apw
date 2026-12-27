"""Steady-state CPU decoding of complete mask streams; no model inference."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','4')
os.environ.setdefault('OMP_NUM_THREADS','4')
import json,time,gc
import numpy as np
import gguf
from search_channel_groups import MODEL,OUT
import q4_combined_codec as old
import q4_peeling_masks as masks

def run():
    reader=gguf.GGUFReader(MODEL)
    t=next(t for t in reader.tensors if t.name=='blk.15.ffn_down.weight')
    raw=t.data.reshape(-1,144).copy()
    report={'status':'running','source':t.name,'source_bytes':raw.nbytes,'repetitions':3,
       'scope':'CPU complete native-byte restoration from already resident compressed bytes; no disk, transfer, model inference or GPU kernels.','results':[]}
    path=OUT/'q4_mask_speed_results.json'
    def save():path.write_text(json.dumps(report,indent=2))
    def measure(name,stream,decoder,details=None):
        # Encoding routines already do a full warmup roundtrip.
        durations=[]
        for _ in range(3):
            gc.collect();start=time.perf_counter();got=decoder(stream);elapsed=time.perf_counter()-start
            assert np.array_equal(got,raw);durations.append(elapsed);del got
        r={'name':name,'bytes':len(stream),'saving_pct':100*(1-len(stream)/raw.nbytes),
           'decode_seconds':durations,'median_seconds':float(np.median(durations)),'bit_exact':True}
        if details:r.update(details)
        report['results'].append(r);save();print('SPEED_DONE',r,flush=True)
    # A memory-copy reference is a lower-work comparison, not a complete Q4 inference baseline.
    data=raw.tobytes();times=[]
    for _ in range(5):
        start=time.perf_counter();a=np.frombuffer(data,np.uint8).reshape(raw.shape).copy();times.append(time.perf_counter()-start)
        assert np.array_equal(a,raw)
    report['native_memory_copy_median_seconds']=float(np.median(times));del data,a
    f,_=old.model(raw,'rans_zero_scale')
    stream,r=old.serialize(raw,['rans_zero_scale'],{'rans_zero_scale':f},chunk=len(raw))
    measure('direct_rans',stream,old.decode);del stream
    for kind,k in ((1,1),(1,15),(2,1),(2,15)):
        stream,r=masks.code_masks(raw,k,kind,f,return_stream=True)
        measure(f'code_masks_kind{kind}_k{k}',stream,masks.code_decode,{'groups':k,'mask_kind':r['kind']});del stream
    def numeric(stream,r):measure('numeric_masks_k'+str(r['groups_removed']),stream,masks.numeric_decode,{'groups':r['groups_removed'],'removed_values':r['removed_values']})
    masks.numeric_masks(raw,(1,4,32),on_stream=numeric)
    report['status']='completed';save();print('SPEED_COMPLETE',flush=True)

if __name__=='__main__':run()
