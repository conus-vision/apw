import json,gc
import gguf
from search_channel_groups import MODEL,OUT
from q4_coordinate_codec import serialize_mixture

def run():
    reader=gguf.GGUFReader(MODEL);result={'status':'running','description':'Actual per-chunk choice of different formula families. All offered model parameters and one-byte selectors charged.','results':[]}
    path=OUT/'q4_coordinate_mixture_results.json'
    names=['baseline_self_fit','geometric_tile4','grouped_variance16','grouped_variance_smooth1','grouped_variance_smooth2']
    for name in ('blk.15.ffn_down.weight','blk.0.ffn_gate.weight','blk.31.ffn_gate.weight'):
        t=next(t for t in reader.tensors if t.name==name);raw=t.data.reshape(-1,144)
        models=json.loads((OUT/(name.replace('.','_')+'_coordinate_models.json')).read_text())
        loc={'segments':[{'name':name,'rows':int(t.shape[1]),'cols':int(t.shape[0]),'layer':int(name.split('.')[1]),'family':0,'start':0,'count':len(raw)}]}
        data,r=serialize_mixture(raw,loc,[models[n] for n in names]);r.update(name=name,offered=names);result['results'].append(r)
        path.write_text(json.dumps(result,indent=2));print('FORMULA_MIXTURE',name,r['bytes'],r['model_bytes'],r['selected_per_chunk'],flush=True);del data;gc.collect()
    result['status']='completed';path.write_text(json.dumps(result,indent=2))

if __name__=='__main__':run()
