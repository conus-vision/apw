"""Joint coordinate grouping/reordering and exact prediction, full native tensors."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','4')
os.environ.setdefault('OMP_NUM_THREADS','4')
import gc,json,time
import numpy as np
import gguf
from search_channel_groups import MODEL,OUT
from q4_coordinate_codec import (coords,base_context,hist,frequencies,region_ids,region_capacity,
    factor_counts,make_factor,serialize,jsonbytes,fit_point)
from q4_combined_codec import logical_codes


def labels(score,bins):
    order=np.argsort(score,kind='stable');out=np.empty(len(score),np.int32)
    out[order]=np.arange(len(score))*bins//len(score)
    return out.tolist()


def data_statistics(raw,rows,cols):
    counts=np.zeros((256,16),np.int64)
    for start in range(0,len(raw),16384):
        a=raw[start:start+16384];counts+=hist(logical_codes(a).ravel(),base_context(a),256)
    base=frequencies(counts);row_sum=np.zeros(rows);row_square=np.zeros(rows);col_sum=np.zeros(cols);col_square=np.zeros(cols)
    bpr=cols//256
    for r in range(0,rows,128):
        a=raw[r*bpr:min(rows,r+128)*bpr]
        z=(logical_codes(a).ravel().astype(np.int16)-base.argmax(axis=1)[base_context(a)]).reshape(-1,cols)
        row_sum[r:r+len(z)]=z.mean(axis=1);row_square[r:r+len(z)]=(z*z).mean(axis=1)
        col_sum+=z.sum(axis=0);col_square+=(z*z).sum(axis=0)
    return base,{'row_mean':row_sum,'row_variance':row_square-row_sum**2,
                 'col_mean':col_sum/rows,'col_variance':col_square/rows-(col_sum/rows)**2}


def definitions(stats):
    variants=[{'name':'geometric_tile4','region':'tile','bins':4}]
    for stat in ('mean','variance'):
        for bins in (4,16):
            maps={key:labels(stats[f'{key}_{stat}'],bins) for key in ('row','col')}
            variants.append({'name':f'grouped_{stat}{bins}','region':'mapped','bins':bins,'maps':maps})
    maps={key:(np.array(labels(stats[f'{key}_mean'],4))*4+np.array(labels(stats[f'{key}_variance'],4))).tolist() for key in ('row','col')}
    variants.append({'name':'grouped_mean_variance16','region':'mapped','bins':16,'maps':maps})
    return variants


def fit_models(raw,layout,base,variants):
    accum={v['name']:(np.zeros((v['bins']**2,16)),np.zeros((v['bins']**2,16))) for v in variants}
    for start in range(0,len(raw),16384):
        a=raw[start:start+16384];co=coords(layout,start,len(a));ctx=base_context(a);q=logical_codes(a).ravel()
        for v in variants:
            reg=region_ids(co,v['region'],v['bins'],v.get('maps'));observed,expected=factor_counts(q,ctx,reg,v['bins']**2,base)
            accum[v['name']][0][:]+=observed;accum[v['name']][1][:]+=expected
    return {v['name']:make_factor(base,v['region'],v['bins'],*accum[v['name']],4096,maps=v.get('maps')) for v in variants}


def smooth(spec,degree):
    import copy
    result=copy.deepcopy(spec);bins=spec['bins'];r,c=np.divmod(np.arange(bins*bins),bins)
    r=r*2/max(1,bins-1)-1;c=c*2/max(1,bins-1)-1
    x=[np.ones(len(r)),r,c]
    if degree==2:x.extend([r*r,r*c,c*c])
    coef=np.linalg.lstsq(np.column_stack(x),np.asarray(spec['factors'],np.float64),rcond=None)[0]
    result['factor_poly']=np.rint(coef).astype(np.int32).tolist();result['degree']=degree;del result['factors']
    return result


def run():
    reader=gguf.GGUFReader(MODEL);path=OUT/'q4_coordinate_reordering_results.json'
    report={'status':'running','scope':'Full native Q4 matrices. Formula parameters, class maps, real row permutations, metadata, and exact coded residues all serialized. Self-fit is allowed for a known file; no claim of independent prediction generalization.','matrices':[]}
    def save():path.write_text(json.dumps(report,indent=2))
    selected=None
    for name in ('blk.15.ffn_down.weight','blk.0.ffn_gate.weight','blk.31.ffn_gate.weight'):
        t=next(t for t in reader.tensors if t.name==name);raw=t.data.reshape(-1,144);rows,cols=int(t.shape[1]),int(t.shape[0]);layer=int(name.split('.')[1])
        layout={'segments':[{'name':name,'rows':rows,'cols':cols,'layer':layer,'family':0,'start':0,'count':len(raw)}]}
        base,stats=data_statistics(raw,rows,cols);variants=definitions(stats);models=fit_models(raw,layout,base,variants)
        for stat in ('mean','variance'):
            for degree in (1,2):models[f'grouped_{stat}_smooth{degree}']=smooth(models[f'grouped_{stat}16'],degree)
        entry={'name':name,'source_bytes':raw.nbytes,'weights':len(raw)*256,'results':[]};report['matrices'].append(entry)
        models['baseline_self_fit']={'kind':'baseline','base':base.tolist()}
        names=list(models) if selected is None else ['baseline_self_fit',selected,'geometric_tile4']
        for label in names:
            start=time.perf_counter();data,r=serialize(raw,layout,models[label]);r.update(name=label,seconds=time.perf_counter()-start)
            entry['results'].append(r);save();print('REORDER_FORMULA',name,label,r['bytes'],r['model_bytes'],flush=True);del data;gc.collect()
        if selected is None:
            selected=min((r for r in entry['results'] if r['name']!='baseline_self_fit'),key=lambda r:r['bytes'])['name']
            report['selected']=selected
            # True native-block row permutations, explicitly invertible after decoding.
            for stat in ('mean','variance'):
                order=np.argsort(stats[f'row_{stat}'],kind='stable');sorted_raw=raw.reshape(rows,cols//256,144)[order].reshape(-1,144)
                ordered_layout={'segments':layout['segments'],'restore_row_order':order.tolist()}
                label=f'row_sort_{stat}_baseline';data,r=serialize(sorted_raw,ordered_layout,models['baseline_self_fit'])
                r['name']=label;entry['results'].append(r);save();print('REORDER_FORMULA',name,label,r['bytes'],r['layout_bytes'],flush=True);del data
                if stat=='mean':
                    rng=np.random.default_rng(815);ids=np.sort(rng.choice(len(raw),2048,replace=False))
                    sampled=sorted_raw[ids];training_layout={'segments':[dict(layout['segments'][0],ids=ids.tolist())]};co=coords(training_layout,0,len(sampled))
                    for feature in ('linear','quadratic'):
                        spec=fit_point(sampled,co,base,feature,'global',1);label=f'row_sort_mean_point_{feature}'
                        data,r=serialize(sorted_raw,ordered_layout,spec);r['name']=label;entry['results'].append(r);save();print('REORDER_FORMULA',name,label,r['bytes'],r['layout_bytes'],flush=True);del data
                del sorted_raw;gc.collect()
        # Keep only codec models and aggregate statistics, not source weights.
        (OUT/(name.replace('.','_')+'_coordinate_models.json')).write_bytes(jsonbytes(models))
    report['status']='completed';save();print('REORDER_FORMULA_COMPLETE',selected,flush=True)


if __name__=='__main__':run()
