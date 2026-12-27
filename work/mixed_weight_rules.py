"""Lossless mixed-rule FP16 codec with exact serialized byte accounting.

Block modes: raw, constant, integer-code base, exact numeric base, linear/
quadratic predictors, adjacent differences, shared remote templates, local
dictionary, affine quantization grid with exact corrections, exponent table,
numeric linear predictor, and fitted affine grid with exact corrections.
"""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','4')
os.environ.setdefault('OMP_NUM_THREADS','4')
import json,struct,time
from pathlib import Path
import numpy as np
from delta_codec import ordered_keys,from_keys

ROOT=Path(__file__).resolve().parent;OUT=ROOT.parent/'outputs'
MODES={0:'raw16',1:'constant',2:'key_base',3:'numeric_base',4:'linear_code',5:'quadratic_code',
       6:'adjacent_delta',7:'shared_template',8:'local_dictionary',9:'endpoint_grid',
       10:'exponent_dictionary',11:'linear_numeric',14:'fitted_affine_grid'}
CHUNK=65536;TILE=256

def bitwidth(v):
    return np.ceil(np.log2(np.asarray(v,dtype=np.float64)+1)).astype(np.uint8)

def zigzag(x):
    return np.where(x>=0,2*x,-2*x-1).astype(np.uint32)

def unzig(x):
    x=x.astype(np.int32);return np.where(x&1,-((x+1)//2),x//2)

def pack(v,b):
    v=np.asarray(v,np.uint32).ravel()
    if b==0:return b''
    bits=((v[:,None]>>np.arange(b,dtype=np.uint32))&1).astype(np.uint8)
    return np.packbits(bits.ravel(),bitorder='little').tobytes()

def unpack(data,b,n):
    if b==0:return np.zeros(n,np.uint32)
    bits=np.unpackbits(np.frombuffer(data,np.uint8),bitorder='little')[:n*b].reshape(n,b)
    return (bits.astype(np.uint32)<<np.arange(b,dtype=np.uint32)).sum(axis=1,dtype=np.uint32)

def layout_order(code):
    i=np.arange(TILE)
    if code==0:return i
    if code==1:return i.reshape(-1,2).T.ravel()
    if code==2:return i.reshape(-1,8).T.ravel()
    if code==3:return i.reshape(16,16).T.ravel()
    if code==4:
        result=np.zeros(TILE,np.int64)
        for bit in range(8):result|=((i>>bit)&1)<<(7-bit)
        return result
    raise ValueError(code)

def linear_key_prediction(first,last,b):
    j=np.arange(b,dtype=np.int64)
    return (first[:,None].astype(np.int64)+(last-first).astype(np.int64)[:,None]*j//(b-1)).astype(np.int32)

def quadratic_key_prediction(a,c,z,b):
    j=np.arange(b,dtype=np.int64);m=b//2;e=b-1
    # Integer rational Lagrange polynomial; one common positive denominator.
    den=m*e*(e-m)
    num=a.astype(np.int64)[:,None]*(j-m)*(j-e)*(e-m)
    num-=c.astype(np.int64)[:,None]*j*(j-e)*e
    num+=z.astype(np.int64)[:,None]*j*(j-m)*m
    return np.clip(num//den,0,65535).astype(np.int32)

def fp16keys(v):
    with np.errstate(over='ignore',invalid='ignore'):
        return ordered_keys(v.astype(np.float16).view(np.uint16)).astype(np.int32)

def analyze_blocks(raw,templates=None,grid=True):
    """Return costs including the one-byte mode/width tag for every candidate."""
    raw=np.ascontiguousarray(raw,np.uint16);g,b=raw.shape
    key=ordered_keys(raw).astype(np.int32)
    val=raw.view(np.float16).astype(np.float64)
    finite=np.isfinite(val).all(axis=1)
    cand={}
    def add(mode,width,params,q,extra=0,valid=None):
        width=np.asarray(width,np.uint8)
        if width.ndim==0:width=np.full(g,int(width),np.uint8)
        cost=1+np.asarray(extra,dtype=np.int64)+(width.astype(np.int64)*b+7)//8
        cost=np.broadcast_to(cost,(g,)).copy()
        good=width<=15
        if valid is not None:good &= valid
        cost[~good]=10**12
        cand[mode]={'cost':cost,'width':width,'params':params,'q':q}
    cand[0]={'cost':np.full(g,1+2*b,np.int64),'width':np.zeros(g,np.uint8),'params':raw,'q':None}
    add(1,0,raw[:,0],None,extra=2,valid=np.all(raw==raw[:,0:1],axis=1))
    minimum=key.min(axis=1);q=(key-minimum[:,None]).astype(np.uint32)
    add(2,bitwidth(q.max(axis=1)),minimum.astype(np.uint16),q,extra=2)
    # Exact numeric base in units 2^-24; non-finite values take raw fallback.
    v=np.rint(np.where(np.isfinite(val),val,0)*2**24).astype(np.int64)
    imin=v.argmin(axis=1);minimum_v=v[np.arange(g),imin]
    dif=(v-minimum_v[:,None]).astype(np.uint64)
    combined=np.bitwise_or.reduce(dif,axis=1);low=combined&(~combined+np.uint64(1))
    shift=np.zeros(g,np.uint8);nz=combined!=0
    shift[nz]=np.log2(low[nz].astype(np.float64)).astype(np.uint8)
    q64=dif>>shift[:,None].astype(np.uint64)
    add(3,bitwidth(q64.max(axis=1)),(raw[np.arange(g),imin],shift),q64.astype(np.uint32),extra=3,
        valid=finite & ~np.any(raw==32768,axis=1))
    pred=linear_key_prediction(key[:,0],key[:,-1],b);q=zigzag(key-pred)
    add(4,bitwidth(q.max(axis=1)),np.stack([key[:,0],key[:,-1]],axis=1).astype(np.uint16),q,extra=4)
    pred=quadratic_key_prediction(key[:,0],key[:,b//2],key[:,-1],b);q=zigzag(key-pred)
    add(5,bitwidth(q.max(axis=1)),np.stack([key[:,0],key[:,b//2],key[:,-1]],axis=1).astype(np.uint16),q,extra=6)
    delta=np.zeros_like(key);delta[:,1:]=np.diff(key,axis=1);q=zigzag(delta)
    add(6,bitwidth(q.max(axis=1)),key[:,0].astype(np.uint16),q,extra=2)
    # Shared templates are stored explicitly in the global header. One byte
    # per chosen block identifies a distant pattern; no coordinate map.
    if templates is not None and len(templates):
        tk=ordered_keys(templates).astype(np.int32)
        bestcost=np.full(g,10**12,np.int64);bestidx=np.zeros(g,np.uint8)
        bestq=np.zeros((g,b),np.uint32);bestwidth=np.zeros(g,np.uint8)
        for idx,t in enumerate(tk):
            qq=zigzag(key-t);ww=bitwidth(qq.max(axis=1));cc=2+(ww.astype(np.int64)*b+7)//8
            improve=(ww<=15)&(cc<bestcost)
            bestcost[improve]=cc[improve];bestidx[improve]=idx;bestq[improve]=qq[improve];bestwidth[improve]=ww[improve]
        cand[7]={'cost':bestcost,'width':bestwidth,'params':bestidx,'q':bestq}
    order=np.argsort(key,axis=1,kind='stable');sk=np.take_along_axis(key,order,axis=1)
    first=np.ones((g,b),bool);first[:,1:]=sk[:,1:]!=sk[:,:-1]
    count=first.sum(axis=1).astype(np.uint16);width=bitwidth(count-1)
    rank=np.cumsum(first,axis=1,dtype=np.uint32)-1;codes=np.empty_like(rank)
    np.put_along_axis(codes,order,rank,axis=1)
    add(8,width,(count,sk,first),codes,extra=1+2*count.astype(np.int64))
    # Separately encode exponent vocabulary; sign+mantissa remain exact.
    exponent=(raw>>10)&31;eo=np.argsort(exponent,axis=1,kind='stable');se=np.take_along_axis(exponent,eo,axis=1)
    ef=np.ones((g,b),bool);ef[:,1:]=se[:,1:]!=se[:,:-1]
    ec=ef.sum(axis=1).astype(np.uint8);ew=bitwidth(ec.astype(np.int32)-1)
    rank=np.cumsum(ef,axis=1,dtype=np.uint32)-1;codes=np.empty_like(rank);np.put_along_axis(codes,eo,rank,axis=1)
    lowbits=(raw&1023).astype(np.uint32)|(((raw>>15)&1).astype(np.uint32)<<10)
    cq=lowbits|(codes<<11)
    cand[10]={'cost':2+ec.astype(np.int64)+((11+ew.astype(np.int64))*b+7)//8,
              'width':ew,'params':(ec,se,ef),'q':cq}
    j=np.arange(b,dtype=np.float64)/(b-1)
    pred=fp16keys(val[:,0:1]+(val[:,-1:]-val[:,0:1])*j);q=zigzag(key-pred)
    add(11,bitwidth(q.max(axis=1)),raw[:,[0,-1]],q,extra=4,valid=finite)
    if grid:
        lo=val.min(axis=1);hi=val.max(axis=1);span=hi-lo
        sv=np.take_along_axis(val,order,axis=1);gap=np.diff(sv,axis=1)
        gap=np.where(gap>0,gap,np.inf).min(axis=1)
        estimate=np.clip(np.rint(np.divide(span,gap,out=np.ones(g),where=np.isfinite(gap))),1,31).astype(np.int32)
        normalized=np.divide(val-lo[:,None],span[:,None],out=np.zeros_like(val),where=span[:,None]>0)
        best={mode:{'cost':np.full(g,10**12,np.int64),'width':np.zeros(g,np.uint8),
                    'q':np.zeros((g,b),np.uint32),'indices':np.zeros((g,b),np.uint32),
                    'L':np.ones(g,np.uint8),'a':np.zeros(g,np.float32),'s':np.zeros(g,np.float32)} for mode in (9,14)}
        for levels in (estimate,np.clip(estimate-1,1,31),np.clip(estimate+1,1,31),np.full(g,7),np.full(g,15)):
            qi=np.clip(np.rint(normalized*levels[:,None]),0,levels[:,None]).astype(np.uint32)
            qb=bitwidth(levels);qbytes=(qb.astype(np.int64)*b+7)//8
            prediction=lo[:,None]+span[:,None]*(qi.astype(np.float64)/levels[:,None])
            qq=zigzag(key-fp16keys(prediction));ww=bitwidth(qq.max(axis=1))
            cost=6+qbytes+(ww.astype(np.int64)*b+7)//8
            better=finite&(ww<=15)&(cost<best[9]['cost'])
            for field,array in [('cost',cost),('width',ww),('q',qq),('indices',qi),('L',levels)]:best[9][field][better]=array[better]
            # Least-squares affine parameters are stored as FP32; corrections
            # are measured after that exact parameter rounding.
            qf=qi.astype(np.float64);qm=qf.mean(axis=1);vm=val.mean(axis=1)
            dev=qf-qm[:,None];den=np.sum(dev*dev,axis=1)
            slope=np.divide(np.sum(dev*(val-vm[:,None]),axis=1),den,out=np.zeros(g),where=den>0).astype(np.float32)
            intercept=(vm-slope.astype(np.float64)*qm).astype(np.float32)
            prediction=intercept.astype(np.float64)[:,None]+slope.astype(np.float64)[:,None]*qf
            qq=zigzag(key-fp16keys(prediction));ww=bitwidth(qq.max(axis=1))
            cost=10+qbytes+(ww.astype(np.int64)*b+7)//8
            better=finite&(ww<=15)&(cost<best[14]['cost'])
            for field,array in [('cost',cost),('width',ww),('q',qq),('indices',qi),('L',levels),('a',intercept),('s',slope)]:best[14][field][better]=array[better]
        # Refine the best grid inside FP16 rounding intervals. This finds
        # affine parameters that can reproduce more values exactly, instead
        # of merely minimizing squared floating-point fitting error.
        if b<=64:
            chosen=best[14];qf=chosen['indices'].astype(np.float64)
            with np.errstate(over='ignore',invalid='ignore',divide='ignore'):
                before=np.nextafter(raw.view(np.float16),np.float16(-np.inf)).astype(np.float64)
                after=np.nextafter(raw.view(np.float16),np.float16(np.inf)).astype(np.float64)
                lower=(before+val)*.5;upper=(after+val)*.5
                smin=np.full(g,-np.inf);smax=np.full(g,np.inf)
                for j in range(b):
                    dq=qf[:,j:j+1]-qf;good=dq>0
                    lows=np.divide(lower[:,j:j+1]-upper,dq,out=np.full_like(qf,-np.inf),where=good)
                    highs=np.divide(upper[:,j:j+1]-lower,dq,out=np.full_like(qf,np.inf),where=good)
                    smin=np.maximum(smin,lows.max(axis=1));smax=np.minimum(smax,highs.min(axis=1))
                slope=((smin+smax)*.5).astype(np.float32)
                amin=np.max(lower-slope.astype(np.float64)[:,None]*qf,axis=1)
                amax=np.min(upper-slope.astype(np.float64)[:,None]*qf,axis=1)
                intercept=((amin+amax)*.5).astype(np.float32)
                pred=intercept.astype(np.float64)[:,None]+slope.astype(np.float64)[:,None]*qf
                qq=zigzag(key-fp16keys(pred));ww=bitwidth(qq.max(axis=1))
                cost=10+(bitwidth(chosen['L']).astype(np.int64)*b+7)//8+(ww.astype(np.int64)*b+7)//8
                better=finite&np.isfinite(slope)&np.isfinite(intercept)&(smin<=smax)&(amin<=amax)&(ww<=15)&(cost<chosen['cost'])
            for field,array in [('cost',cost),('width',ww),('q',qq),('a',intercept),('s',slope)]:chosen[field][better]=array[better]
        for mode in (9,14):
            d=best[mode]
            if mode==9:d['params']=(lo.astype(np.float16).view(np.uint16),hi.astype(np.float16).view(np.uint16),d['L'],d['indices'])
            else:d['params']=(d['a'],d['s'],d['L'],d['indices'])
            cand[mode]={'cost':d['cost'],'width':d['width'],'params':d['params'],'q':d['q']}
    return cand

def choose(candidates):
    modes=sorted(candidates);cost=np.stack([candidates[m]['cost'] for m in modes])
    ix=np.argmin(cost,axis=0);selected=np.array(modes,np.uint8)[ix]
    width=np.zeros(len(ix),np.uint8)
    for m in modes:mask=selected==m;width[mask]=candidates[m]['width'][mask]
    return (selected<<4)|width,cost[ix,np.arange(len(ix))]

def prepare_chunk(raw,b,layouts=(0,),templates=None,grid=True):
    tiles=np.asarray(raw,np.uint16).reshape(-1,TILE);ng=TILE//b
    if len(layouts)==1:
        code=layouts[0];arranged=tiles[:,layout_order(code)].reshape(-1,b)
        candidates=analyze_blocks(arranged,templates,grid);tags,costs=choose(candidates)
        return arranged,np.full(len(tiles),code,np.uint8),tags,candidates,costs
    best=np.full(tiles.shape[0],10**15,np.int64);choice=np.zeros(tiles.shape[0],np.uint8)
    for code in layouts:
        arranged=tiles[:,layout_order(code)].reshape(-1,b)
        candidates=analyze_blocks(arranged,templates,grid);_,cost=choose(candidates)
        tilecost=cost.reshape(-1,ng).sum(axis=1)
        better=tilecost<best;best[better]=tilecost[better];choice[better]=code
    arranged=np.empty_like(tiles)
    for code in layouts:
        mask=choice==code;arranged[mask]=tiles[mask][:,layout_order(code)]
    candidates=analyze_blocks(arranged.reshape(-1,b),templates,grid)
    tags,costs=choose(candidates)
    return arranged.reshape(-1,b),choice,tags,candidates,costs

def encode_payload(raw,tags,candidates,b):
    output=bytearray(tags.tobytes())
    for tag in np.unique(tags):
        mode=int(tag)>>4;width=int(tag)&15;idx=np.flatnonzero(tags==tag);d=candidates[mode]
        params=d['params'];q=None if d['q'] is None else d['q'][idx]
        if mode==0:output.extend(raw[idx].astype('<u2').tobytes());continue
        if mode==1:output.extend(params[idx].astype('<u2').tobytes());continue
        if mode in (2,4,5,6,11):output.extend(params[idx].astype('<u2').tobytes())
        elif mode==3:
            output.extend(params[0][idx].astype('<u2').tobytes());output.extend(params[1][idx].tobytes())
        elif mode==7:output.extend(params[idx].tobytes())
        elif mode in (8,10):
            count,sorted_values,first=params
            output.extend(count[idx].astype(np.uint8).tobytes())
            dictionary=sorted_values[idx][first[idx]]
            output.extend(dictionary.astype('<u2' if mode==8 else 'u1').tobytes())
            if mode==10:width+=11
        elif mode in (9,14):
            a,z,L,indices=params
            dt='<u2' if mode==9 else '<f4'
            output.extend(a[idx].astype(dt).tobytes());output.extend(z[idx].astype(dt).tobytes())
            output.extend(L[idx].tobytes())
            local_L=L[idx];local_indices=indices[idx]
            for lev in np.unique(local_L):
                mask=local_L==lev;output.extend(pack(local_indices[mask],int(lev).bit_length()))
        else:raise ValueError(mode)
        output.extend(pack(q,width))
    expected=int(sum(candidates[int(t)>>4]['cost'][i] for i,t in enumerate(tags)))
    assert len(output)==expected,(len(output),expected)
    return bytes(output)

def decode_payload(data,b,ngroups,templates=None):
    tags=np.frombuffer(data,np.uint8,count=ngroups);p=ngroups;out=np.empty((ngroups,b),np.uint16)
    def take(dtype,count):
        nonlocal p
        a=np.frombuffer(data,dtype,count=count,offset=p);p+=a.nbytes;return a
    def takeq(width,count):
        nonlocal p
        size=(width*count+7)//8;a=unpack(data[p:p+size],width,count);p+=size;return a
    for tag in np.unique(tags):
        mode=int(tag)>>4;width=int(tag)&15;idx=np.flatnonzero(tags==tag);g=len(idx)
        if mode==0:out[idx]=take('<u2',g*b).reshape(g,b);continue
        if mode==1:out[idx]=take('<u2',g)[:,None];continue
        if mode==2:base=take('<u2',g).astype(np.int32)
        elif mode==3:base=take('<u2',g);shift=take('u1',g)
        elif mode in (4,11):params=take('<u2',g*2).reshape(g,2)
        elif mode==5:params=take('<u2',g*3).reshape(g,3)
        elif mode==6:base=take('<u2',g).astype(np.int32)
        elif mode==7:reference=take('u1',g)
        elif mode in (8,10):
            counts=take('u1',g).astype(np.int64);offsets=np.r_[0,np.cumsum(counts)]
            dictionary=take('<u2' if mode==8 else 'u1',int(offsets[-1]))
            if mode==10:width+=11
        elif mode in (9,14):
            a=take('<u2' if mode==9 else '<f4',g);z=take('<u2' if mode==9 else '<f4',g);L=take('u1',g)
            qi=np.empty((g,b),np.uint32)
            for lev in np.unique(L):
                mask=L==lev;qi[mask]=takeq(int(lev).bit_length(),int(mask.sum())*b).reshape(-1,b)
        else:raise ValueError(mode)
        q=takeq(width,g*b).reshape(g,b)
        if mode==2:keys=base[:,None]+q.astype(np.int32)
        elif mode==3:
            v=np.rint(base.view(np.float16).astype(np.float64)*2**24).astype(np.int64)
            numbers=(v[:,None]+(q.astype(np.int64)<<shift[:,None].astype(np.int64))).astype(np.float64)/2**24
            out[idx]=numbers.astype(np.float16).view(np.uint16);continue
        elif mode==4:keys=linear_key_prediction(params[:,0].astype(np.int32),params[:,1].astype(np.int32),b)+unzig(q)
        elif mode==5:keys=quadratic_key_prediction(params[:,0],params[:,1],params[:,2],b)+unzig(q)
        elif mode==6:keys=base[:,None]+np.cumsum(unzig(q),axis=1,dtype=np.int32)
        elif mode==7:keys=ordered_keys(templates[reference]).astype(np.int32)+unzig(q)
        elif mode==8:keys=dictionary[offsets[:-1,None]+q].astype(np.int32)
        elif mode==9:
            lo=a.view(np.float16).astype(np.float64);hi=z.view(np.float16).astype(np.float64)
            keys=fp16keys(lo[:,None]+(hi-lo)[:,None]*(qi.astype(np.float64)/L[:,None]))+unzig(q)
        elif mode==10:
            exponent=dictionary[offsets[:-1,None]+(q>>11)].astype(np.uint16)
            out[idx]=(q&1023).astype(np.uint16)|(((q>>10)&1).astype(np.uint16)<<15)|(exponent<<10);continue
        elif mode==11:
            vv=params.view(np.float16).astype(np.float64);j=np.arange(b,dtype=np.float64)/(b-1)
            keys=fp16keys(vv[:,0:1]+(vv[:,1:2]-vv[:,0:1])*j)+unzig(q)
        elif mode==14:keys=fp16keys(a.astype(np.float64)[:,None]+z.astype(np.float64)[:,None]*qi)+unzig(q)
        assert np.all((keys>=0)&(keys<=65535))
        out[idx]=from_keys(keys.astype(np.uint16))
    assert p==len(data),(p,len(data))
    return out

def decode_file(data):
    magic,rows,cols,b,has_layout,k=struct.unpack_from('<4sIIHBB',data)
    assert magic==b'MWR1';n=rows*cols;nt=(n+CHUNK-1)//CHUNK
    templates=np.frombuffer(data,'<u2',count=k*b,offset=16).reshape(k,b)
    pos=16+k*b*2;offsets=np.frombuffer(data,'<u8',count=nt+1,offset=pos);origin=pos+8*(nt+1)
    out=np.empty(n,np.uint16)
    for c in range(nt):
        start=c*CHUNK;nv=min(CHUNK,n-start);body=data[origin+int(offsets[c]):origin+int(offsets[c+1])]
        if has_layout:layout=np.frombuffer(body,'u1',count=nv//TILE);body=body[nv//TILE:]
        else:layout=np.zeros(nv//TILE,np.uint8)
        restored=decode_payload(body,b,nv//b,templates).reshape(-1,TILE);original=np.empty_like(restored)
        for code in np.unique(layout):
            mask=layout==code;original[mask]=restored[mask][:,np.argsort(layout_order(int(code)))]
        out[start:start+nv]=original.ravel()
    assert origin+int(offsets[-1])==len(data)
    return out.reshape(rows,cols)

def process(raw,shape,b=32,layouts=(0,),templates=None,validate=False,grid=True,progress=False):
    """Analyze every scalar; optionally materialize/decode every encoded chunk.

    File: 16-byte header, stored templates, 64-bit chunk offsets, chunk data.
    Each optional layout id costs one byte per 256 weights. Chunk offsets also
    account for the complete terminal entry. No uncounted permutation indices.
    """
    raw=np.ascontiguousarray(raw,np.uint16).ravel();n=raw.size
    assert n%TILE==0 and TILE%b==0 and b<=128
    if templates is None:templates=np.empty((0,b),np.uint16)
    assert templates.shape[1]==b and len(templates)<=255
    nt=(n+CHUNK-1)//CHUNK;global_bytes=16+templates.nbytes+8*(nt+1)
    use_layout=len(layouts)>1;size=global_bytes;modecounts={};layoutcounts={};chunks=[]
    t0=time.perf_counter()
    for start in range(0,n,CHUNK):
        original=raw[start:start+CHUNK]
        arranged,choice,tags,candidates,costs=prepare_chunk(original,b,layouts,templates,grid)
        chunkbytes=int(costs.sum())+(len(choice) if use_layout else 0);size+=chunkbytes
        for tag,count in zip(*np.unique(tags,return_counts=True)):
            name=MODES[int(tag)>>4];modecounts[name]=modecounts.get(name,0)+int(count)
        for code,count in zip(*np.unique(choice,return_counts=True)):layoutcounts[str(int(code))]=layoutcounts.get(str(int(code)),0)+int(count)
        if validate:
            payload=encode_payload(arranged,tags,candidates,b)
            data=(choice.tobytes() if use_layout else b'')+payload
            assert len(data)==chunkbytes
            if use_layout:
                gotlayout=np.frombuffer(data,np.uint8,count=len(choice));body=data[len(choice):]
            else:gotlayout=np.zeros(len(choice),np.uint8);body=data
            decoded=decode_payload(body,b,len(tags),templates).reshape(-1,TILE)
            original_order=np.empty_like(decoded)
            for code in np.unique(gotlayout):
                mask=gotlayout==code;inverse=np.argsort(layout_order(int(code)));original_order[mask]=decoded[mask][:,inverse]
            assert np.array_equal(original_order.ravel(),original)
            chunks.append(data)
        if progress and (start//CHUNK+1)%128==0:
            print('CODEC_PROGRESS',start//CHUNK+1,'/',nt,'chunks',round(time.perf_counter()-t0,1),'seconds',flush=True)
    if validate:
        head=struct.pack('<4sIIHBB',b'MWR1',shape[0],shape[1],b,int(use_layout),len(templates))
        offsets=np.r_[0,np.cumsum([len(x) for x in chunks],dtype=np.uint64)].astype('<u8')
        filebytes=head+templates.astype('<u2').tobytes()+offsets.tobytes()+b''.join(chunks)
        assert len(filebytes)==size
        assert np.array_equal(decode_file(filebytes).ravel(),raw)
    return {'bytes':size,'bpw':size*8/n,'compression_ratio':n*2/size,'n':n,'shape':list(shape),
            'block':b,'layouts':list(layouts),'template_count':len(templates),'global_metadata_bytes':global_bytes,
            'layout_map_bytes':n//TILE if use_layout else 0,'mode_groups':modecounts,'layout_tiles':layoutcounts,
            'all_chunks_serialized_and_bit_exact':bool(validate),'seconds':time.perf_counter()-t0}

def templates_from_sample(raw,b,k=16):
    """Learn patterns from nonadjacent locations, store every prototype byte."""
    from sklearn.cluster import KMeans
    blocks=raw.reshape(-1,b);rng=np.random.default_rng(20261227)
    sample=blocks[rng.choice(len(blocks),min(2048,len(blocks)),replace=False)].view(np.float16).astype(np.float32)
    km=KMeans(n_clusters=min(k,len(sample)),n_init=1,max_iter=25,random_state=20261227).fit(sample)
    return km.cluster_centers_.astype(np.float16).view(np.uint16)

def edge_checks():
    rng=np.random.default_rng(20261227)
    fixtures=[np.zeros((256,),np.uint16),np.arange(256,dtype=np.float16).view(np.uint16),
       np.square(np.linspace(-.1,.1,256)).astype(np.float16).view(np.uint16),
       rng.normal(0,.03,256).astype(np.float16).view(np.uint16),
       np.tile(np.array([0,32768,1,32769,31743,64511,15360,48128],np.uint16),32)]
    checks=0
    for raw in fixtures:
        for b in (16,32,64,128):
            with np.errstate(over='ignore',invalid='ignore',divide='ignore'):
                process(raw,(1,256),b=b,layouts=(0,1,2,3,4),templates=raw.reshape(-1,b)[:2],validate=True)
            checks+=1
    forced={}
    raw=np.concatenate(fixtures).reshape(-1,32);templates=raw[:8]
    with np.errstate(over='ignore',invalid='ignore',divide='ignore'):
        candidates=analyze_blocks(raw,templates)
    for mode,d in candidates.items():
        tags=np.zeros(len(raw),np.uint8);valid=d['cost']<10**12
        tags[valid]=(mode<<4)|d['width'][valid]
        payload=encode_payload(raw,tags,candidates,32)
        assert np.array_equal(decode_payload(payload,32,len(raw),templates),raw)
        forced[MODES[mode]]=int(valid.sum())
    return {'roundtrip_cases':checks,'forced_modes':forced,'passed':True}

if __name__=='__main__':print(edge_checks())
