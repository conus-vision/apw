"""Exact Q4_K coordinate predictors; all integer models and layouts serialized."""
import json, struct
import numpy as np
from q4_combined_codec import logical_codes, pack_codes, expanded, shrink, context, compress, decompress
from q4_weight_tree import dyn_encode, dyn_decode, normalize


def jsonbytes(value):
    return json.dumps(value, separators=(',', ':'), sort_keys=True).encode()


def coords(layout, start, count):
    """Positions come only from the paid layout; no original weights are consulted."""
    out = {k: [] for k in ('tensor','family','layer','row','col','rn','cn')}
    offset = 0
    for tid, s in enumerate(layout['segments']):
        total = len(s['ids']) if 'ids' in s else s['count']
        lo, hi = max(start-offset, 0), min(start+count-offset, total)
        if lo < hi:
            ids = np.array(s['ids'][lo:hi], np.int64) if 'ids' in s else np.arange(s.get('start',0)+lo,s.get('start',0)+hi,dtype=np.int64)
            pos = (ids[:,None]*256+np.arange(256)).ravel()
            row, col = pos//s['cols'], pos%s['cols']
            n = len(pos)
            for k, v in [('tensor',tid),('family',s['family']),('layer',s['layer']+1)]:
                out[k].append(np.full(n,v,np.int32))
            out['row'].append(row.astype(np.int32));out['col'].append(col.astype(np.int32))
            out['rn'].append((row*2048//max(1,s['rows']-1)-1024).astype(np.int32))
            out['cn'].append((col*2048//max(1,s['cols']-1)-1024).astype(np.int32))
        offset += total
    assert sum(len(a) for a in out['row']) == count*256
    return {k:np.concatenate(v) for k,v in out.items()}


def base_context(raw):
    return np.repeat(context(raw[:,:16],'rans_zero_scale')[0].ravel(),32).astype(np.uint32)


def frequencies(counts, prior=None, strength=0):
    counts=np.asarray(counts,np.float64)
    if prior is None:mass=counts+.5
    else:mass=counts+np.asarray(prior,np.float64)/4096*strength+.5
    return normalize(mass)


def hist(q, ctx, nc):
    return np.bincount(ctx.astype(np.int64)*16+q,minlength=nc*16).reshape(nc,16)


def features(co, name):
    n=len(co['row']);r=co['rn'].astype(np.int64);c=co['cn'].astype(np.int64);l=co['layer'].astype(np.int64)*64-1024
    result=[np.full(n,1024,np.int64),l,r,c]
    if name=='quadratic':result += [l*l//1024,r*r//1024,c*c//1024,l*r//1024,l*c//1024,r*c//1024]
    if name=='walsh':
        for key in ('layer','row','col'):
            for bit in range(8):result.append((((co[key]>>bit)&1)*2048-1024).astype(np.int64))
    return result


def region_ids(co, kind, bins, maps=None, tree=None):
    r=np.minimum((co['rn']+1024)*bins//2049,bins-1)
    c=np.minimum((co['cn']+1024)*bins//2049,bins-1)
    l=np.minimum(co['layer']*bins//33,bins-1)
    if kind=='global':return np.zeros(len(r),np.int32)
    if kind=='family':return co['family']
    if kind=='layer':return co['family']*bins+l
    if kind=='row':return co['family']*bins+r
    if kind=='col':return co['family']*bins+c
    if kind=='tile':return (co['family']*bins+r)*bins+c
    if kind=='row_mod':return co['family']*bins+co['row']%bins
    if kind=='col_mod':return co['family']*bins+co['col']%bins
    if kind=='tensor_row':return co['tensor']*bins+r
    if kind=='tensor_col':return co['tensor']*bins+c
    if kind=='tensor_tile':return (co['tensor']*bins+r)*bins+c
    if kind=='mapped':
        rm=np.asarray(maps['row'],np.int32);cm=np.asarray(maps['col'],np.int32)
        return rm[co['row']]*bins+cm[co['col']]
    if kind=='tree':
        x=tree_features(co);nodes=np.zeros(len(r),np.int32)
        left=np.array(tree['left'],np.int32);right=np.array(tree['right'],np.int32)
        feature=np.array(tree['feature'],np.int32);threshold=np.array(tree['threshold'],np.int32);leaf=np.array(tree['leaf'],np.int32)
        while True:
            active=np.flatnonzero(left[nodes]>=0)
            if not len(active):break
            at=nodes[active];take=x[active,feature[at]]<=threshold[at]
            nodes[active]=np.where(take,left[at],right[at])
        return leaf[nodes]
    raise ValueError(kind)


def tree_features(co):
    return np.column_stack([co['family'],co['layer'],co['rn'],co['cn'],co['row']%32,co['col']%32,co['row']%256,co['col']%256]).astype(np.int32)


def region_capacity(co, kind, bins, tree=None):
    if kind=='global':return 1
    if kind=='tree':return max(tree['leaf'])+1
    if kind=='mapped':return bins*bins
    n=int(co['tensor' if kind.startswith('tensor') else 'family'].max())+1
    return n*(1 if kind=='family' else bins*bins if 'tile' in kind else bins)


def predict(co, ctx, spec):
    f=np.asarray(spec['base'],np.uint16);mode=f.argmax(axis=1).astype(np.int64)
    if spec['kind'] in ('baseline','factor'):return np.zeros(len(ctx),np.uint8)
    reg=region_ids(co,spec['region'],spec['bins'],spec.get('maps'),spec.get('tree'))
    coef=np.asarray(spec['coeff'],np.int32);s=np.zeros(len(ctx),np.int64)
    for j,x in enumerate(features(co,spec['features'])):s+=x*coef[reg,j]
    p=(s+1024*2048)//(1024*4096)
    if spec.get('centered',True):p+=mode[ctx]
    return np.clip(p,0,15).astype(np.uint8)


def coding_tables(co, ctx, spec):
    if spec['kind']!='factor':return ctx,np.asarray(spec.get('resfreq',spec['base']),np.uint16)
    reg=region_ids(co,spec['region'],spec['bins'],spec.get('maps'),spec.get('tree'))
    f=np.asarray(spec['base'],np.uint16);correction=factor_values(spec)
    modes=f.argmax(axis=1);r=(np.arange(16)[None,:]-modes[:,None])%16
    mass=f[None,:,:].astype(np.float64)*correction[:,r]
    freq=normalize(mass.reshape(-1,16))
    return (reg.astype(np.uint32)*256+ctx),freq


def factor_values(spec):
    if 'factor_poly' not in spec:return np.asarray(spec['factors'],np.uint16)
    bins=spec['bins'];r,c=np.divmod(np.arange(bins*bins,dtype=np.int64),bins)
    r=r*2048//max(1,bins-1)-1024;c=c*2048//max(1,bins-1)-1024
    x=[np.full(len(r),1024,np.int64),r,c]
    if spec['degree']==2:x.extend([r*r//1024,r*c//1024,c*c//1024])
    coef=np.asarray(spec['factor_poly'],np.int64)
    return (np.column_stack(x)@coef//1024).clip(16,65535).astype(np.uint16)


def restore_rows(raw,layout):
    if 'restore_row_order' not in layout:return raw
    assert len(layout['segments'])==1
    cols=layout['segments'][0]['cols'];order=np.array(layout['restore_row_order'],np.int64)
    return raw.reshape(len(order),cols//256,144)[np.argsort(order)].reshape(-1,144)


def fit_point(raw, co, base, feature='linear', region='family', bins=1, centered=True):
    q=logical_codes(raw).ravel();ctx=base_context(raw)
    rng=np.random.default_rng(7361);ids=np.sort(rng.choice(len(q),min(len(q),300000),replace=False))
    small={k:v[ids] for k,v in co.items()};reg=region_ids(small,region,bins)
    nreg=region_capacity(co,region,bins)
    x=np.column_stack(features(small,feature)).astype(np.float64)/1024
    y=q[ids].astype(np.float64)
    if centered:y-=base.argmax(axis=1)[ctx[ids]]
    coef=np.zeros((nreg,x.shape[1]),np.int32)
    for g in range(nreg):
        at=reg==g
        if at.sum()>=4*x.shape[1]:
            c=np.linalg.solve(x[at].T@x[at]+np.eye(x.shape[1])*.01,x[at].T@y[at])
            coef[g]=np.rint(c*4096).clip(-2**30,2**30).astype(np.int32)
    spec={'kind':'point','base':base.tolist(),'features':feature,'region':region,'bins':bins,'centered':centered,'coeff':coef.tolist()}
    pred=predict(co,ctx,spec);res=(q-pred)&15
    spec['resfreq']=frequencies(hist(res,ctx,256)).tolist()
    return spec


def factor_counts(q,ctx,reg,nreg,base):
    modes=base.argmax(axis=1);r=(q.astype(np.int32)-modes[ctx])&15
    observed=hist(r,reg,nreg).astype(np.float64)
    pop=np.bincount(reg.astype(np.int64)*256+ctx,minlength=nreg*256).reshape(nreg,256)
    # Rotate each native Q4 distribution around its most likely code.
    rotated=np.take_along_axis(base,(np.arange(16)[None,:]+modes[:,None])%16,axis=1)
    expected=pop@rotated.astype(np.float64)/4096
    return observed,expected


def make_factor(base,region,bins,observed,expected,strength=256,maps=None,tree=None):
    factors=np.rint((observed+strength/16)/(expected+strength/16)*4096).clip(16,65535).astype(np.uint16)
    spec={'kind':'factor','base':base.tolist(),'region':region,'bins':bins,'factors':factors.tolist(),'strength':strength}
    if maps is not None:spec['maps']=maps
    if tree is not None:spec['tree']=tree
    return spec


def fit_factor(raw,co,base,region,bins,strength=256,tree=None):
    q=logical_codes(raw).ravel();ctx=base_context(raw);reg=region_ids(co,region,bins,tree=tree)
    observed,expected=factor_counts(q,ctx,reg,region_capacity(co,region,bins,tree),base)
    return make_factor(base,region,bins,observed,expected,strength,tree=tree)


def train_partition(raw,co,base,leaves,target='class'):
    from sklearn.tree import DecisionTreeClassifier,DecisionTreeRegressor
    q=logical_codes(raw).ravel();ctx=base_context(raw);rng=np.random.default_rng(7362)
    ids=np.sort(rng.choice(len(q),min(len(q),400000),replace=False));x=tree_features({k:v[ids] for k,v in co.items()})
    y=q[ids].astype(np.int32)-base.argmax(axis=1)[ctx[ids]]
    if target=='class':model=DecisionTreeClassifier(max_leaf_nodes=leaves,min_samples_leaf=2048,random_state=17);y=(y+16)%16
    else:model=DecisionTreeRegressor(max_leaf_nodes=leaves,min_samples_leaf=2048,random_state=17);y=np.abs(y)
    model.fit(x,y);t=model.tree_;leaf=np.full(t.node_count,-1,np.int32);leaf[t.children_left<0]=np.arange(np.sum(t.children_left<0))
    return {'left':t.children_left.tolist(),'right':t.children_right.tolist(),'feature':t.feature.tolist(),
            'threshold':np.floor(t.threshold).astype(np.int32).tolist(),'leaf':leaf.tolist()}


def part_encode(raw,co,spec):
    ctx=base_context(raw);pred=predict(co,ctx,spec);q=logical_codes(raw).ravel();res=(q-pred)&15
    c,f=coding_tables(co,ctx,spec);body=dyn_encode(res,c,f)
    md=compress(expanded(raw[:,:16]).T.copy().tobytes(),'zstd15')
    return struct.pack('<I',len(md))+md+body


def part_decode(data,co,spec,n):
    ms=struct.unpack_from('<I',data)[0]
    meta=shrink(np.frombuffer(decompress(data[4:4+ms],'zstd15'),np.uint8).reshape(20,n).T.copy())
    raw=np.c_[meta,np.zeros((n,128),np.uint8)];ctx=base_context(raw);pred=predict(co,ctx,spec);c,f=coding_tables(co,ctx,spec)
    res=dyn_decode(data[4+ms:],c,f);q=(res+pred)&15
    return np.c_[meta,pack_codes(q)]


def serialize(raw,layout,spec,chunk=16384):
    model=compress(jsonbytes(spec),'zstd15');loc=compress(jsonbytes(layout),'zstd15');parts=[]
    for start in range(0,len(raw),chunk):
        a=raw[start:start+chunk];co=coords(layout,start,len(a));body=part_encode(a,co,spec)
        assert np.array_equal(part_decode(body,co,spec,len(a)),a)
        parts.append(body)
    offsets=np.r_[0,np.cumsum([len(p) for p in parts])].astype('<u8').tobytes()
    stream=struct.pack('<4sIIII',b'QCP1',len(raw),chunk,len(loc),len(model))+loc+model+offsets+b''.join(parts)
    # Parse paid metadata, then independently rebuild coordinates and predictions.
    assert np.array_equal(decode(stream),restore_rows(raw,layout))
    return stream,{'bytes':len(stream),'source_bytes':raw.nbytes,'saving_pct':100*(1-len(stream)/raw.nbytes),
                  'layout_bytes':len(loc),'model_bytes':len(model),'header_offsets_bytes':20+len(offsets),
                  'parts_bytes':sum(len(p) for p in parts),'bit_exact':True}


def decode(stream):
    magic,n,chunk,ls,ms=struct.unpack_from('<4sIIII',stream);assert magic in (b'QCP1',b'QCM1');p=20
    layout=json.loads(decompress(stream[p:p+ls],'zstd15'));p+=ls
    spec=json.loads(decompress(stream[p:p+ms],'zstd15'));p+=ms
    count=(n+chunk-1)//chunk;off=np.frombuffer(stream,'<u8',count+1,p);p+=8*(count+1);result=[]
    for j in range(count):
        nn=min(chunk,n-j*chunk);co=coords(layout,j*chunk,nn)
        part=stream[p+int(off[j]):p+int(off[j+1])]
        chosen=spec
        if magic==b'QCM1':chosen=spec[part[0]];part=part[1:]
        result.append(part_decode(part,co,chosen,nn))
    assert p+int(off[-1])==len(stream)
    return restore_rows(np.concatenate(result),layout)


def serialize_mixture(raw,layout,specs,chunk=16384):
    """Choose the actual cheapest formula per chunk; charge all offered models."""
    assert 1<=len(specs)<=255
    model=compress(jsonbytes(specs),'zstd15');loc=compress(jsonbytes(layout),'zstd15');parts=[];chosen=[]
    for start in range(0,len(raw),chunk):
        a=raw[start:start+chunk];co=coords(layout,start,len(a))
        options=[part_encode(a,co,s) for s in specs]
        k=min(range(len(options)),key=lambda i:len(options[i]));parts.append(bytes([k])+options[k]);chosen.append(k)
    offsets=np.r_[0,np.cumsum([len(p) for p in parts])].astype('<u8').tobytes()
    stream=struct.pack('<4sIIII',b'QCM1',len(raw),chunk,len(loc),len(model))+loc+model+offsets+b''.join(parts)
    assert np.array_equal(decode(stream),restore_rows(raw,layout))
    return stream,{'bytes':len(stream),'source_bytes':raw.nbytes,'saving_pct':100*(1-len(stream)/raw.nbytes),
       'layout_bytes':len(loc),'model_bytes':len(model),'header_offsets_bytes':20+len(offsets),'parts_bytes':sum(len(p) for p in parts),
       'selected_per_chunk':chosen,'selection_bytes':len(chosen),'bit_exact':True}
