"""Coordinates -> local Q4 value-group prediction, with counted exact residuals."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','4')
os.environ.setdefault('OMP_NUM_THREADS','4')
import json,gc,time,re
import numpy as np
import gguf
from search_channel_groups import MODEL,OUT
from q4_coordinate_codec import (coords,base_context,hist,frequencies,fit_point,fit_factor,
    train_partition,serialize,predict,jsonbytes)
from q4_combined_codec import logical_codes


def sample(reader):
    tensors=[t for t in reader.tensors if t.tensor_type.name=='Q4_K']
    def kind(t):return re.sub(r'^blk\.\d+\.','',t.name)
    families=sorted(set(kind(t) for t in tensors));sizes=np.array([t.n_elements//256 for t in tensors])
    quota=16+np.rint((8192-16*len(tensors))*sizes/sizes.sum()).astype(int)
    rng=np.random.default_rng(92017);parts=[[],[],[]];layouts=[{'segments':[]} for _ in range(3)]
    for t,n in zip(tensors,quota):
        a=t.data.reshape(-1,144);ids=rng.choice(len(a),int(n)*3,replace=False);m=re.match(r'blk\.(\d+)\.',t.name)
        for j in range(3):
            index=np.sort(ids[j*n:(j+1)*n]);parts[j].append(a[index].copy())
            layouts[j]['segments'].append({'name':t.name,'rows':int(t.shape[1]),'cols':int(t.shape[0]),
                'family':families.index(kind(t)),'layer':int(m[1]) if m else -1,'ids':index.tolist()})
    return [np.concatenate(p) for p in parts],layouts


def run():
    reader=gguf.GGUFReader(MODEL);raws,layouts=sample(reader);train,test,held=raws
    trainco=coords(layouts[0],0,len(train));testco=coords(layouts[1],0,len(test))
    base=frequencies(hist(logical_codes(train).ravel(),base_context(train),256))
    report={'status':'running','scope':'193 native Q4_K tensors, all 32 layers; three disjoint random-block splits; coordinates and tensor metadata charged in each stream.',
            'blocks_per_split':len(train),'weights_per_split':len(train)*256,'screening':[],'holdout':[],
            'manifest':[dict(s,name=s['name'],ids_count=len(s['ids']),ids=None) for s in layouts[0]['segments']]}
    path=OUT/'q4_coordinate_results.json';models={}
    def save():path.write_text(json.dumps(report,indent=2))
    def evaluate(name,spec):
        start=time.perf_counter();data,r=serialize(test,layouts[1],spec)
        if spec['kind']=='point':
            pred=predict(testco,base_context(test),spec);r['exact_code_hit_pct']=100*float(np.mean(pred==logical_codes(test).ravel()))
        r.update(name=name,kind=spec['kind'],seconds=time.perf_counter()-start)
        models[name]=spec;report['screening'].append(r);save();print('COORDINATE',name,r['bytes'],r['model_bytes'],flush=True);del data;gc.collect()
    evaluate('baseline_train',{'kind':'baseline','base':base.tolist()})
    universal=np.load(OUT/'q4_global_statistics_tables.npz')['universal']
    evaluate('baseline_whole_model_table',{'kind':'baseline','base':universal.tolist()})
    for feature in ('linear','quadratic','walsh'):
        for region,bins in [('global',1),('family',1),('tile',2)]:
            evaluate(f'point_{feature}_{region}',fit_point(train,trainco,base,feature,region,bins))
    evaluate('point_coordinate_only_quadratic',fit_point(train,trainco,base,'quadratic','family',1,False))
    for region,bins in [('family',1),('layer',4),('row',4),('col',4),('tile',4),('row_mod',32),('col_mod',32),('tensor_row',4),('tensor_col',4),('tensor_tile',4)]:
        for strength in (256,4096):
            spec=fit_factor(train,trainco,base,region,bins,strength)
            evaluate(f'factor_{region}_{bins}_prior{strength}',spec)
    for target in ('class','magnitude'):
        for leaves in (8,32):
            tree=train_partition(train,trainco,base,leaves,target)
            evaluate(f'learned_tree_{target}_{leaves}',fit_factor(train,trainco,base,'tree',1,4096,tree))
    # Holdout confirms the best point formula and the best distribution formula.
    chosen=[]
    for kind in ('baseline','point','factor'):
        row=min((r for r in report['screening'] if r['kind']==kind),key=lambda r:r['bytes']);chosen.append(row['name'])
    for name in chosen:
        data,r=serialize(held,layouts[2],models[name]);r['name']=name;report['holdout'].append(r);save();del data
    selected=min((r for r in report['screening'] if r['kind']=='factor'),key=lambda r:r['bytes'])['name']
    report['selected_factor']=selected
    (OUT/'q4_coordinate_selected.json').write_bytes(jsonbytes(models[selected]))
    # Save paid models for all candidates to reproduce and inspect coefficients.
    (OUT/'q4_coordinate_models.json').write_bytes(jsonbytes(models))
    report['status']='completed';save();print('COORDINATE_COMPLETE',len(report['screening']),selected,flush=True)


if __name__=='__main__':run()
