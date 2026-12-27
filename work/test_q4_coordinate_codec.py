import json
import numpy as np
import gguf
from search_channel_groups import MODEL,OUT
from q4_coordinate_codec import *

def run():
    reader=gguf.GGUFReader(MODEL);t=next(t for t in reader.tensors if t.name=='blk.15.ffn_down.weight')
    raw=t.data.reshape(-1,144)[:19].copy()
    layout={'segments':[{'name':t.name,'rows':int(t.shape[1]),'cols':int(t.shape[0]),'layer':15,'family':0,'start':0,'count':len(raw)}]}
    co=coords(layout,0,len(raw));base=frequencies(hist(logical_codes(raw).ravel(),base_context(raw),256))
    specs=[{'kind':'baseline','base':base.tolist()},fit_point(raw,co,base,'linear','global'),
           fit_point(raw,co,base,'walsh','global'),fit_factor(raw,co,base,'col_mod',8)]
    cases=0
    for spec in specs:
        for chunk in (1,7,19):
            encoded,r=serialize(raw,layout,spec,chunk);assert np.array_equal(decode(encoded),raw);cases+=1
    # A real formula hidden by a paid random row permutation: positive control.
    rows,cols=64,1024;n=rows*cols//256
    toy=np.tile(raw[:1],(n,1));loc={'segments':[{'name':'synthetic','rows':rows,'cols':cols,'layer':0,'family':0,'start':0,'count':n}]}
    uniform=np.full((256,16),256,np.uint16)
    spec={'kind':'point','base':uniform.tolist(),'features':'linear','region':'global','bins':1,'centered':False,'coeff':[[32768,0,16384,8192]]}
    pred=predict(coords(loc,0,n),base_context(toy),spec);toy[:,16:]=pack_codes(pred)
    residual_freq=np.zeros((256,16),np.uint16);residual_freq[:,0]=4096;spec['resfreq']=residual_freq.tolist()
    order=np.random.default_rng(843).permutation(rows);loc['restore_row_order']=order.tolist()
    original=toy.reshape(rows,cols//256,144)[np.argsort(order)].reshape(-1,144)
    encoded,positive=serialize(toy,loc,spec,chunk=33);assert np.array_equal(decode(encoded),original);cases+=1
    assert positive['saving_pct']>90
    # Integer probability-polynomial coefficients and paid coarse maps.
    poly={'kind':'factor','base':uniform.tolist(),'region':'mapped','bins':2,'degree':2,
          'maps':{'row':(np.arange(rows)%2).tolist(),'col':(np.arange(cols)%2).tolist()},
          'factor_poly':np.tile(np.array([4096,250,100,50,-25,15])[:,None],(1,16)).tolist()}
    encoded,r=serialize(toy,loc,poly,chunk=17);assert np.array_equal(decode(encoded),original);cases+=1
    encoded,r=serialize_mixture(toy,loc,[spec,poly],chunk=17);assert np.array_equal(decode(encoded),original);cases+=1
    out={'status':'passed','roundtrips':cases,'synthetic_positive_control':positive,'includes':'Coordinate reconstruction across chunk boundaries; fixed-point formulas; probability polynomials; paid row permutations and class maps; all model and layout parameters parsed from stream.'}
    (OUT/'q4_coordinate_edge_tests.json').write_text(json.dumps(out,indent=2));print(out)

if __name__=='__main__':run()
