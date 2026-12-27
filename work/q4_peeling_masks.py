"""User's sequential shrinking masks, for codes and exact numeric values."""
import struct,json,time
import numpy as np
import gguf
from search_channel_groups import MODEL,OUT
from q4_combined_codec import logical_codes,pack_codes,expanded,shrink,context,fields,model,compress,decompress
from q4_hierarchy_codecs import encode_symbols,decode_symbols,frequencies

def bitmap(a):return np.packbits(a,bitorder='little').tobytes()
def unbitmap(data,n):return np.unpackbits(np.frombuffer(data,np.uint8),bitorder='little')[:n].astype(bool)
def packed4(a):
    a=np.asarray(a,np.uint8).ravel()
    if len(a)%2:a=np.r_[a,np.uint8(0)]
    return (a[::2]|(a[1::2]<<4)).tobytes()
def unpacked4(data,n):
    a=np.frombuffer(data,np.uint8);out=np.empty(len(a)*2,np.uint8);out[::2]=a&15;out[1::2]=a>>4;return out[:n]
def metadata(data,n):return shrink(np.frombuffer(decompress(data,'zstd15'),np.uint8).reshape(20,n).T.copy())
def base(meta):return context(meta,'rans_zero_scale')[0].ravel()
def norm(mass):
    mass=np.asarray(mass,np.float64);used=mass>0;out=np.zeros(mass.shape,np.uint16)
    for i,row in enumerate(mass):
        inds=np.flatnonzero(used[i]);k=len(inds);x=row[inds]/row[inds].sum()*(4096-k);v=np.floor(x).astype(np.int32)+1
        order=np.argsort(-(x-np.floor(x)),kind='stable');v[order[:4096-int(v.sum())]]+=1;out[i,inds]=v
    return out
def subset(f,order):
    a=np.zeros(f.shape,np.float64);a[:,order]=f[:,order];return norm(a)
def binary(f,value,others):
    a=np.zeros(f.shape,np.float64);a[:,0]=f[:,value];a[:,1]=f[:,others].sum(axis=1);return norm(a)

def code_decode(stream):
    magic,n,k,kind,ms=struct.unpack_from('<4sIBBI',stream);assert magic==b'PCM1';p=14
    order=np.frombuffer(stream,np.uint8,16,p);p+=16
    f=np.frombuffer(stream,'<u2',4096,p).reshape(256,16).copy();p+=8192
    meta=metadata(stream[p:p+ms],n);p+=ms;ctx=base(meta);positions=np.arange(n*256,dtype=np.uint32);q=np.empty(n*256,np.uint8)
    for i in range(k):
        size=struct.unpack_from('<I',stream,p)[0];p+=4;data=stream[p:p+size];p+=size
        if kind==2:keep=decode_symbols(data,ctx[positions//32],binary(f,int(order[i]),order[i+1:])).astype(bool)
        else:keep=unbitmap(data if kind==0 else decompress(data,'zstd15'),len(positions))
        q[positions[~keep]]=order[i];positions=positions[keep]
    if k==15:q[positions]=order[15];assert p==len(stream)
    else:q[positions]=decode_symbols(stream[p:],ctx[positions//32],subset(f,order[k:]))
    return np.c_[meta,pack_codes(q)]

def code_masks(raw,k,kind,f,return_stream=False):
    q=logical_codes(raw).ravel();ctx=base(raw[:,:16]);counts=np.bincount(q,minlength=16)
    order=np.argsort(-counts,kind='stable').astype(np.uint8);positions=np.arange(len(q),dtype=np.uint32)
    md=compress(expanded(raw[:,:16]).T.copy().tobytes(),'zstd15')
    out=bytearray(struct.pack('<4sIBBI',b'PCM1',len(raw),k,kind,len(md))+order.tobytes()+f.tobytes()+md)
    total_raw=0;total_compressed=0;lengths=[]
    for i in range(k):
        keep=q[positions]!=order[i];packed=bitmap(keep);total_raw+=len(packed);lengths.append(len(keep))
        if kind==0:data=packed
        elif kind==1:data=compress(packed,'zstd15')
        else:data=encode_symbols(keep.astype(np.uint8),ctx[positions//32],binary(f,int(order[i]),order[i+1:]))
        out.extend(struct.pack('<I',len(data))+data);total_compressed+=len(data);positions=positions[keep]
    if k<15:out.extend(encode_symbols(q[positions],ctx[positions//32],subset(f,order[k:])))
    stream=bytes(out);assert np.array_equal(code_decode(stream),raw)
    result={'groups_removed':k,'kind':['raw_bitmaps','zstd_bitmaps','conditional_rans_masks'][kind],
       'bytes':len(stream),'source_bytes':raw.nbytes,'saving_pct':100*(1-len(stream)/raw.nbytes),
       'mask_lengths_bits':lengths,'raw_mask_bytes':total_raw,'encoded_mask_bytes':total_compressed,
       'remaining_codes':len(positions),'code_order':order.tolist(),'bit_exact':True}
    return (stream,result) if return_stream else result

def coeffs(meta):
    sc,m=fields(meta);d=np.ascontiguousarray(meta[:,:2]).view('<f2').astype(np.float32);dm=np.ascontiguousarray(meta[:,2:4]).view('<f2').astype(np.float32)
    return (d*sc).ravel(),(dm*m).ravel()
def predict(value,positions,a,b):
    v=np.array([value],np.uint32).view(np.float32)[0].astype(np.float64);i=positions//32
    r=np.divide(v+b[i].astype(np.float64),a[i].astype(np.float64),out=np.zeros(len(i)),where=a[i]!=0)
    return np.rint(r).clip(0,15).astype(np.uint8)

def numeric_decode(stream):
    magic,n,k,ms=struct.unpack_from('<4sIII',stream);assert magic==b'PNM1';p=16
    f=np.frombuffer(stream,'<u2',4096,p).reshape(256,16).copy();p+=8192
    meta=metadata(stream[p:p+ms],n);p+=ms;a,b=coeffs(meta);ctx=base(meta)
    positions=np.arange(n*256,dtype=np.uint32);q=np.empty(n*256,np.uint8)
    for _ in range(k):
        v,size,exceptions=struct.unpack_from('<IIB',stream,p);p+=9
        keep=unbitmap(decompress(stream[p:p+size],'zstd15'),len(positions));p+=size
        chosen=positions[~keep];pred=predict(v,chosen,a,b)
        if exceptions:
            es=struct.unpack_from('<I',stream,p)[0];p+=4;bad=unbitmap(decompress(stream[p:p+es],'zstd15'),len(chosen));p+=es
            nb=int(bad.sum());pred[bad]=unpacked4(stream[p:p+(nb+1)//2],nb);p+=(nb+1)//2
        q[chosen]=pred;positions=positions[keep]
    q[positions]=decode_symbols(stream[p:],ctx[positions//32],f)
    return np.c_[meta,pack_codes(q)]

def numeric_masks(raw,snapshots=(1,4,16,32),on_stream=None):
    values=gguf.quants.dequantize(raw,gguf.GGMLQuantizationType.Q4_K).astype(np.float32).view(np.uint32).ravel()
    distinct,counts=np.unique(values,return_counts=True);rank=np.argsort(-counts,kind='stable');groups=distinct[rank[:max(snapshots)]]
    stats={'distinct_values':len(distinct),'groups_with_repetitions':int(np.count_nonzero(counts>1)),
           'singleton_groups':int(np.count_nonzero(counts==1)),'top_groups':[{'bits':int(distinct[i]),'value':float(distinct[i:i+1].view(np.float32)[0]),'count':int(counts[i])} for i in rank[:16]],
           'variants':[]}
    q=logical_codes(raw).ravel();ctx=base(raw[:,:16]);a,b=coeffs(raw[:,:16]);positions=np.arange(len(q),dtype=np.uint32)
    md=compress(expanded(raw[:,:16]).T.copy().tobytes(),'zstd15');parts=[];maskbytes=0;plainbytes=0;exception_total=0
    for i,v in enumerate(groups,1):
        keep=values[positions]!=v;selected=positions[~keep];packed=bitmap(keep);plainbytes+=len(packed)
        data=compress(packed,'zstd15');maskbytes+=len(data)
        pred=predict(int(v),selected,a,b);bad=pred!=q[selected];nb=int(bad.sum());exception_total+=nb
        part=struct.pack('<IIB',int(v),len(data),int(nb>0))+data
        if nb:
            ex=compress(bitmap(bad),'zstd15');part+=struct.pack('<I',len(ex))+ex+packed4(q[selected][bad])
        parts.append(part);positions=positions[keep]
        if i in snapshots:
            f=frequencies(q[positions],ctx[positions//32],256)
            stream=struct.pack('<4sIII',b'PNM1',len(raw),i,len(md))+f.tobytes()+md+b''.join(parts)+encode_symbols(q[positions],ctx[positions//32],f)
            assert np.array_equal(numeric_decode(stream),raw)
            r={'groups_removed':i,'bytes':len(stream),'source_bytes':raw.nbytes,'saving_pct':100*(1-len(stream)/raw.nbytes),
               'raw_mask_bytes':plainbytes,'compressed_mask_bytes':maskbytes,'removed_values':len(q)-len(positions),
               'exception_codes':exception_total,'bit_exact':True}
            stats['variants'].append(r);print('NUMERIC_MASK',r,flush=True)
            if on_stream is not None:on_stream(stream,r)
    # Raw shrinking masks for every scalar group, without allocating them.
    sorted_counts=counts[rank].astype(np.uint64);remaining=np.uint64(len(q))-np.r_[np.uint64(0),np.cumsum(sorted_counts[:-1],dtype=np.uint64)]
    stats['all_numeric_groups_raw_shrinking_mask_bits']=int(remaining[:-1].sum(dtype=np.uint64))
    stats['raw_mask_total_scope']='Exact count for this sequential raw-mask scheme; last group implicit. Not an entropy bound.'
    return stats

def run():
    reader=gguf.GGUFReader(MODEL);t=next(t for t in reader.tensors if t.name=='blk.15.ffn_down.weight');raw=t.data.reshape(-1,144)
    f,_=model(raw,'rans_zero_scale');result={'status':'running','source':t.name,'source_bytes':raw.nbytes,'code_masks':[]}
    path=OUT/'q4_peeling_masks_results.json'
    def save():path.write_text(json.dumps(result,indent=2))
    for kind in (0,1,2):
        for k in (1,4,8,15):
            r=code_masks(raw,k,kind,f);result['code_masks'].append(r);save();print('CODE_MASK',kind,k,r['bytes'],r['saving_pct'],flush=True)
    result['numeric_masks']=numeric_masks(raw);result['status']='completed';save();print('MASKS_COMPLETE',flush=True)

if __name__=='__main__':run()
