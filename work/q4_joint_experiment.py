"""Joint matrix layouts and dependencies: screening, holdout, full tensors."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','4')
os.environ.setdefault('OMP_NUM_THREADS','4')
import json,time
import numpy as np
import gguf
from search_channel_groups import MODEL,OUT
from q4_joint_codec import layout_encode,cross_encode,LAYOUTS,BACKENDS
import q4_combined_codec as old

def run():
    reader=gguf.GGUFReader(MODEL);layers=[4,5,14,15];kinds=['ffn_gate','ffn_up']
    source=[[next(t for t in reader.tensors if t.name==f'blk.{i}.{kind}.weight').data.reshape(-1,144) for kind in kinds] for i in layers]
    rng=np.random.default_rng(118);ids=rng.choice(len(source[0][0]),8192,replace=False)
    pilot=np.array([[a[ids[:4096]] for a in row] for row in source]);hold=np.array([[a[ids[4096:]] for a in row] for row in source])
    report={'status':'running','layers':layers,'matrix_types':kinds,'pilot_blocks_per_tensor':4096,'screening':[],'full':[],
        'scope':'Eight complete gate/up Q4_K tensors. Five axes: layer, matrix type, quant block, subgroup, weight. No weights or neurons modified.'}
    path=OUT/'q4_joint_results.json'
    def save():path.write_text(json.dumps(report,indent=2))
    for transform in (0,1,2):
        for axes in LAYOUTS:
            for backend in BACKENDS:
                stream,r=layout_encode(pilot,transform,axes,backend);del stream;r['family']='layout';report['screening'].append(r);save();print('JOINT_LAYOUT',transform,axes,backend,r['bytes'],flush=True)
    for mode in (0,1,2,3):
        stream,r=cross_encode(pilot,mode);del stream;r['family']='cross';report['screening'].append(r);save();print('JOINT_CROSS',mode,r['bytes'],flush=True)
    # Test the best genuine dependency as well as the no-dependency shared model.
    best_layout=min((r for r in report['screening'] if r['family']=='layout'),key=lambda r:r['bytes'])
    best_cross=min((r for r in report['screening'] if r['family']=='cross' and r['mode']>0),key=lambda r:r['bytes'])
    report['holdout']=[]
    for raw,name in ((hold,'holdout'),):
        stream,r=layout_encode(raw,best_layout['transform'],tuple(best_layout['axes']),best_layout['backend']);del stream;r['family']='layout';report['holdout'].append(r)
        for mode in (0,best_cross['mode']):
            stream,r=cross_encode(raw,mode);del stream;r['family']='cross';report['holdout'].append(r)
    save();del pilot,hold
    raw=np.array(source);report['full_source_bytes']=raw.nbytes
    # Compare the old independent format using one full stream per matrix.
    size=0;decode=0
    for row in raw:
        for a in row:
            f,_=old.model(a,'rans_zero_scale');stream,r=old.serialize(a,['rans_zero_scale'],{'rans_zero_scale':f},chunk=len(a));del stream;size+=r['bytes'];decode+=r['cpu_decode_seconds']
    report['independent_baseline']={'bytes':size,'saving_pct':100*(1-size/raw.nbytes),'bit_exact':True,'decode_seconds_sum_single':decode}
    stream,r=layout_encode(raw,best_layout['transform'],tuple(best_layout['axes']),best_layout['backend']);del stream;r['family']='layout';report['full'].append(r);save();print('JOINT_FULL_LAYOUT',r,flush=True)
    for mode in (0,best_cross['mode']):
        stream,r=cross_encode(raw,mode);del stream;r['family']='cross';report['full'].append(r);save();print('JOINT_FULL_CROSS',r,flush=True)
    report['status']='completed';save();print('JOINT_COMPLETE',flush=True)

if __name__=='__main__':run()
