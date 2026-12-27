"""Global numeric-value groups, implicit local Q4 candidates, nested exact residues."""
from pathlib import Path
import ctypes as ct
import struct,time,math
from functools import lru_cache
import numpy as np
import gguf
from q4_combined_codec import logical_codes,pack_codes,expanded,shrink,fields,context,compress,decompress
from q4_peeling_masks import packed4,unpacked4
from q4_hierarchy_codecs import grammar_dll

ROOT=Path(__file__).resolve().parent
_lib=ct.CDLL(str(ROOT/'q4_dynamic_rans.dll'))
_lib.dynamic_encode.argtypes=[ct.c_void_p,ct.c_void_p,ct.c_size_t,ct.c_void_p,ct.c_void_p,ct.c_void_p,ct.c_size_t];_lib.dynamic_encode.restype=ct.c_size_t
_lib.dynamic_decode.argtypes=[ct.c_void_p,ct.c_size_t,ct.c_void_p,ct.c_size_t,ct.c_void_p,ct.c_void_p,ct.c_void_p];_lib.dynamic_decode.restype=ct.c_size_t
_lib.radix_encode.argtypes=[ct.c_void_p,ct.c_void_p,ct.c_void_p,ct.c_size_t,ct.c_void_p,ct.c_size_t];_lib.radix_encode.restype=ct.c_size_t
_lib.radix_decode.argtypes=[ct.c_void_p,ct.c_size_t,ct.c_void_p,ct.c_void_p,ct.c_size_t,ct.c_void_p];_lib.radix_decode.restype=ct.c_size_t
MODES=['conditional','packed_zstd','byte_zstd','delta_zstd','delta2_zstd','grammar_zstd','grammar_brotli','radix_zstd','adaptive']

def keys(values):
    a=np.asarray(values,np.float32).view(np.uint32)
    return np.where(a&np.uint32(0x80000000),~a,a^np.uint32(0x80000000)).astype(np.uint32)

def grid(meta):
    sc,m=fields(meta);d=np.ascontiguousarray(meta[:,:2]).view('<f2').astype(np.float32);dm=np.ascontiguousarray(meta[:,2:4]).view('<f2').astype(np.float32)
    a=(d*sc.astype(np.float32)).ravel();b=(dm*m.astype(np.float32)).ravel()
    assert np.all(a>=0) and np.isfinite(a).all() and np.isfinite(b).all()
    return a[:,None]*np.arange(16,dtype=np.float32)[None,:]-b[:,None]

def cdf(f):return np.ascontiguousarray(np.c_[np.zeros(len(f),np.uint32),np.cumsum(f,axis=1)[:,:-1]],np.uint16)
def dyn_encode(q,ctx,f):
    q=np.ascontiguousarray(q,np.uint8);ctx=np.ascontiguousarray(ctx,np.uint32);f=np.ascontiguousarray(f,np.uint16);c=cdf(f);out=np.empty(len(q)*2+64,np.uint8)
    n=_lib.dynamic_encode(q.ctypes.data,ctx.ctypes.data,len(q),f.ctypes.data,c.ctypes.data,out.ctypes.data,len(out));assert n>=4
    return out[:n].tobytes()
def dyn_decode(data,ctx,f):
    a=np.frombuffer(data,np.uint8);ctx=np.ascontiguousarray(ctx,np.uint32);f=np.ascontiguousarray(f,np.uint16);c=cdf(f);q=np.empty(len(ctx),np.uint8)
    used=_lib.dynamic_decode(a.ctypes.data,len(a),ctx.ctypes.data,len(q),f.ctypes.data,c.ctypes.data,q.ctypes.data);assert used==len(a)
    return q

def normalize(mass):
    mass=np.asarray(mass,np.float64);used=mass>0;k=used.sum(axis=1);assert np.all(k>0)
    x=mass/mass.sum(axis=1,keepdims=True)*(4096-k[:,None]);floor=np.floor(x);f=(floor+used).astype(np.uint16)
    remaining=4096-f.sum(axis=1);order=np.argsort(-(x-floor),axis=1,kind='stable');rank=np.empty(order.shape,np.uint8)
    np.put_along_axis(rank,order,np.broadcast_to(np.arange(16,dtype=np.uint8),order.shape),axis=1)
    f+=(rank<remaining[:,None]).astype(np.uint16);assert np.all(f.sum(axis=1)==4096) and np.all(f[~used]==0)
    return f

@lru_cache(maxsize=32)
def formula_thresholds(spec):
    _,groups,degree,*control=spec
    assert groups>=2 and degree>=1 and len(control)==degree+1 and list(control)==sorted(control)
    denominator=groups**degree
    return np.array([sum(math.comb(degree,j)*int(control[j])*(groups-k)**(degree-j)*k**j for j in range(degree+1))//denominator for k in range(1,groups)],np.uint32)

def geometry(meta,cuts,f):
    g=grid(meta);b=keys(g);assert np.all(b[:,1:]>=b[:,:-1])
    if len(cuts)==2 and int(cuts[0])==0xffffffff:
        bits=int(cuts[1]);assert 1<=bits<=32;leaf=b>>np.uint32(32-bits)
    elif len(cuts)>=5 and int(cuts[0])==0xfffffffe:
        boundaries=formula_thresholds(tuple(int(x) for x in cuts));leaf=np.searchsorted(boundaries,b,side='right').astype(np.uint32)
    else:leaf=np.searchsorted(cuts,b,side='right').astype(np.uint32)
    startflag=np.c_[np.ones(len(leaf),bool),leaf[:,1:]!=leaf[:,:-1]]
    ranks=(np.cumsum(startflag,axis=1)-1).astype(np.uint8);start=np.maximum.accumulate(np.where(startflag,np.arange(16),0),axis=1).astype(np.uint8)
    endflag=np.c_[leaf[:,:-1]!=leaf[:,1:],np.ones(len(leaf),bool)]
    end=np.minimum.accumulate(np.where(endflag,np.arange(16)+1,16)[:,::-1],axis=1)[:,::-1].astype(np.uint8);width=end-start
    first=np.zeros(leaf.shape,np.uint8);rr=np.broadcast_to(np.arange(len(leaf))[:,None],leaf.shape);qq=np.broadcast_to(np.arange(16,dtype=np.uint8),leaf.shape)
    first[rr[startflag],ranks[startflag]]=qq[startflag]
    base=context(meta,'rans_zero_scale')[0].ravel();fq=f[base]
    fl=np.zeros(fq.shape,np.uint16);np.add.at(fl,(rr,ranks),fq)
    assert np.all(fl.sum(axis=1)==4096)
    return {'leaf':leaf,'ranks':ranks,'first':first,'width':width,'fq':fq,'fl':fl,'values':g}

def plan_membership(local,geo):
    group=np.arange(len(local),dtype=np.uint32)//32;first=geo['first'][group,local];width=geo['width'][group,first];leaf=geo['leaf'][group,first]
    amb=np.flatnonzero(width>1).astype(np.uint32);groupkey=leaf[amb].astype(np.uint64)*16+width[amb]-1
    order=np.argsort(groupkey,kind='stable');positions=amb[order];sortedkeys=groupkey[order]
    return {'group':group,'first':first,'width':width,'leaf':leaf,'positions':positions,'sortkeys':sortedkeys}

def conditional_model(geo,plan):
    pos=plan['positions'];key=plan['group'][pos].astype(np.uint64)*16+plan['first'][pos]
    unique,ctx=np.unique(key,return_inverse=True);groups=unique//16;start=(unique%16).astype(np.uint8);width=geo['width'][groups,start]
    offsets=start[:,None]+np.arange(16,dtype=np.uint8)[None,:];mass=geo['fq'][groups[:,None],offsets.clip(0,15)].copy();mass[np.arange(16)[None,:]>=width[:,None]]=0
    return np.ascontiguousarray(ctx,np.uint32),normalize(mass)

def transformed(values,plan,mode,inverse=False):
    a=values.copy();p=plan['sortkeys'];starts=np.r_[True,p[1:]!=p[:-1]] if len(p) else np.zeros(0,bool)
    if not inverse:
        if mode in ('delta_zstd','delta2_zstd'):
            prev=np.r_[np.uint8(0),a[:-1]];prev[starts]=0
            if mode=='delta_zstd':a=(a-prev)&15
            else:
                prev2=np.r_[np.zeros(min(2,len(a)),np.uint8),a[:-2]];valid2=~starts & ~np.r_[True,starts[:-1]];prev2[~valid2]=0;a=(a-2*prev+prev2)&15
        return a
    # Predictor resets are known from group membership, so no reset map is stored.
    if mode in ('delta_zstd','delta2_zstd'):
        boundaries=np.r_[np.flatnonzero(starts),len(a)]
        for begin,end in zip(boundaries[:-1],boundaries[1:]):
            v=np.cumsum(a[begin:end],dtype=np.uint64)&15
            if mode=='delta2_zstd':v=np.cumsum(v,dtype=np.uint64)&15
            a[begin:end]=v.astype(np.uint8)
    return a

def radix_layout(plan):
    key=plan['sortkeys'];unique,runs=np.unique(key,return_counts=True)
    return (unique%16+1).astype(np.uint8),runs.astype(np.uint32)

def adaptive_encode(values,plan):
    from q4_repeat_inventory import pack_ids
    bases,runs=radix_layout(plan);out=[];p=0
    for m,n in zip(bases,runs):
        n=int(n);m=int(m);a=values[p:p+n];p+=n;b=(m-1).bit_length()
        options=[bytes([0])+packed4(a),bytes([8])+pack_ids(a,b)]
        if np.all(a==a[0]):options.append(bytes([1,int(a[0])]))
        if n>=2:
            step=(int(a[1])-int(a[0]))&15
            if np.array_equal(a,(int(a[0])+step*np.arange(n))&15):options.append(bytes([2,int(a[0])|(step<<4)]))
        for period in (2,4,8,16,32):
            if n>=2*period and np.array_equal(a,np.resize(a[:period],n)):
                options.append(bytes([3,period])+packed4(a[:period]));break
        common=int(np.bincount(a,minlength=16).argmax());bad=a!=common
        exception=bytes([4,common])+np.packbits(bad,bitorder='little').tobytes()+packed4(a[bad]);options.append(exception)
        if n>=64:
            for tag,data in ((5,packed4(a)),(6,packed4((a-np.r_[np.uint8(0),a[:-1]])&15)),(7,a.tobytes())):
                z=compress(data,'zstd15');options.append(bytes([tag])+struct.pack('<I',len(z))+z)
        out.append(min(options,key=len))
    assert p==len(values)
    return compress(b''.join(out),'zstd15')

def adaptive_decode(data,plan):
    from q4_repeat_inventory import unpack_ids
    body=decompress(data,'zstd15');bases,runs=radix_layout(plan);out=np.empty(len(plan['positions']),np.uint8);p=0;pos=0
    for m,n in zip(bases,runs):
        n=int(n);m=int(m);tag=body[p];p+=1
        if tag==0:size=(n+1)//2;a=unpacked4(body[p:p+size],n);p+=size
        elif tag==8:
            bits=(m-1).bit_length();size=(n*bits+7)//8;a=unpack_ids(body[p:p+size],n,bits).astype(np.uint8);p+=size
        elif tag==1:a=np.full(n,body[p],np.uint8);p+=1
        elif tag==2:
            start=body[p]&15;step=body[p]>>4;p+=1;a=((start+step*np.arange(n))&15).astype(np.uint8)
        elif tag==3:
            period=body[p];p+=1;size=(period+1)//2;a=np.resize(unpacked4(body[p:p+size],period),n);p+=size
        elif tag==4:
            common=body[p];p+=1;size=(n+7)//8;bad=np.unpackbits(np.frombuffer(body,np.uint8,size,p),bitorder='little')[:n].astype(bool);p+=size
            count=int(bad.sum());size=(count+1)//2;a=np.full(n,common,np.uint8);a[bad]=unpacked4(body[p:p+size],count);p+=size
        elif tag in (5,6,7):
            size=struct.unpack_from('<I',body,p)[0];p+=4;data=decompress(body[p:p+size],'zstd15');p+=size
            a=np.frombuffer(data,np.uint8) if tag==7 else unpacked4(data,n)
            if tag==6:a=(np.cumsum(a,dtype=np.uint64)&15).astype(np.uint8)
        else:raise ValueError(tag)
        assert len(a)==n and np.all(a<m);out[pos:pos+n]=a;pos+=n
    assert p==len(body) and pos==len(out);return out

def residue_encode(values,plan,geo,mode,rules):
    if not len(values):return b''
    if mode=='adaptive':return adaptive_encode(values,plan)
    if mode=='conditional':
        ctx,f=conditional_model(geo,plan);return dyn_encode(values,ctx,f)
    if mode=='radix_zstd':
        bases,runs=radix_layout(plan);out=np.empty(len(values)+8*len(runs)+64,np.uint8)
        n=_lib.radix_encode(values.ctypes.data,bases.ctypes.data,runs.ctypes.data,len(runs),out.ctypes.data,len(out));assert n>0
        return compress(out[:n].tobytes(),'zstd15')
    if mode.startswith('grammar'):
        tokens=np.empty(len(values),np.uint8);n=grammar_dll().grammar_encode(values.ctypes.data,len(values),rules.ctypes.data,len(rules),tokens.ctypes.data);assert n>0
        return compress(tokens[:n].tobytes(),'brotli8' if mode=='grammar_brotli' else 'zstd15')
    a=transformed(values,plan,mode)
    return compress(a.tobytes() if mode=='byte_zstd' else packed4(a),'zstd15')

def residue_decode(data,plan,geo,mode,rules):
    n=len(plan['positions'])
    if not n:assert not data;return np.zeros(0,np.uint8)
    if mode=='adaptive':return adaptive_decode(data,plan)
    if mode=='conditional':
        ctx,f=conditional_model(geo,plan);return dyn_decode(data,ctx,f)
    if mode=='radix_zstd':
        a=np.frombuffer(decompress(data,'zstd15'),np.uint8);bases,runs=radix_layout(plan);out=np.empty(n,np.uint8)
        used=_lib.radix_decode(a.ctypes.data,len(a),bases.ctypes.data,runs.ctypes.data,len(runs),out.ctypes.data);assert used==len(a);return out
    if mode.startswith('grammar'):
        a=np.frombuffer(decompress(data,'brotli8' if mode=='grammar_brotli' else 'zstd15'),np.uint8);out=np.empty(n,np.uint8)
        used=grammar_dll().grammar_decode(a.ctypes.data,len(a),rules.ctypes.data,len(rules),out.ctypes.data,n);assert used==n;return out
    a=decompress(data,'zstd15');values=np.frombuffer(a,np.uint8).copy() if mode=='byte_zstd' else unpacked4(a,n)
    assert len(values)==n;return transformed(values,plan,mode,True)

def prepare(raw,cuts,f,verify_values=False):
    meta=raw[:,:16];geo=geometry(meta,cuts,f);q=logical_codes(raw).ravel();group=np.arange(len(q),dtype=np.uint32)//32
    if verify_values:
        actual=gguf.quants.dequantize(raw,gguf.GGMLQuantizationType.Q4_K).ravel()
        assert np.array_equal(geo['values'][group,q].view(np.uint32),actual.view(np.uint32))
    local=geo['ranks'][group,q];membership=dyn_encode(local,group,geo['fl']);plan=plan_membership(local,geo)
    values=(q[plan['positions']]-plan['first'][plan['positions']]).astype(np.uint8)
    md=compress(expanded(meta).T.copy().tobytes(),'zstd15')
    return {'n':len(raw),'geo':geo,'plan':plan,'values':values,'membership':membership,'metadata':md}

def train_rules(prepared,maxrules=128):
    values=prepared['values'];rules=np.empty((maxrules,2),np.uint8)
    if not len(values):return rules[:0]
    n=grammar_dll().grammar_train(values.ctypes.data,len(values),maxrules,rules.ctypes.data);return rules[:n].copy()

def encode_prepared(prepared,cuts,f,mode,rules):
    p=prepared;rules=rules if mode.startswith('grammar') else np.empty((0,2),np.uint8)
    body=residue_encode(p['values'],p['plan'],p['geo'],mode,rules)
    head=struct.pack('<4sIBIIIII',b'GWT1',p['n'],MODES.index(mode),len(cuts),len(rules),len(p['metadata']),len(p['membership']),len(body))
    stream=head+cuts.astype('<u4').tobytes()+f.astype('<u2').tobytes()+rules.tobytes()+p['metadata']+p['membership']+body
    implicit=len(cuts)==2 and int(cuts[0])==0xffffffff
    polynomial=len(cuts)>=5 and int(cuts[0])==0xfffffffe
    return stream,{'bytes':len(stream),'source_bytes':p['n']*144,'saving_pct':100*(1-len(stream)/(p['n']*144)),
      'groups':int(np.unique(p['plan']['leaf']).size) if implicit or polynomial else len(cuts)+1,'tree_kind':'implicit_fp32_prefix' if implicit else 'integer_polynomial' if polynomial else 'learned_numeric_intervals',
      'mode':mode,'tree_threshold_bytes':cuts.nbytes,'probability_table_bytes':f.nbytes,'rule_bytes':rules.nbytes,'metadata_bytes':len(p['metadata']),
      'membership_bytes':len(p['membership']),'residual_bytes':len(body),'nontrivial_residuals':len(p['values']),'weights':p['n']*256}

def decode(stream):
    magic,n,mode,ncuts,nrules,ms,ls,rs=struct.unpack_from('<4sIBIIIII',stream);assert magic==b'GWT1';p=29
    cuts=np.frombuffer(stream,'<u4',ncuts,p).copy();p+=cuts.nbytes;f=np.frombuffer(stream,'<u2',4096,p).reshape(256,16).copy();p+=8192
    rules=np.frombuffer(stream,np.uint8,nrules*2,p).reshape(nrules,2).copy();p+=rules.nbytes
    meta=shrink(np.frombuffer(decompress(stream[p:p+ms],'zstd15'),np.uint8).reshape(20,n).T.copy());p+=ms
    geo=geometry(meta,cuts,f);group=np.arange(n*256,dtype=np.uint32)//32
    local=dyn_decode(stream[p:p+ls],group,geo['fl']);p+=ls;plan=plan_membership(local,geo)
    values=residue_decode(stream[p:p+rs],plan,geo,MODES[mode],rules);p+=rs;assert p==len(stream)
    q=plan['first'].copy();q[plan['positions']]+=values;assert np.all(values<plan['width'][plan['positions']])
    return np.c_[meta,pack_codes(q)]
