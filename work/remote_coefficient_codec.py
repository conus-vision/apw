"""Exact global coefficient streams plus independently coded matrix chunks.

Original MWR1 block payloads are parsed, coefficients are moved into a global
stream, then reinserted byte for byte by the decoder. No model weights are saved.
"""
import struct,zlib,time
import numpy as np
from mixed_weight_rules import CHUNK,analyze_blocks,choose,encode_payload,decode_payload,pack,unpack

def transcode(data,b,ng,pairs=None):
    tags=np.frombuffer(data,np.uint8,count=ng);p=ng;out=bytearray(tags.tobytes());collected=[];ci=0
    def copy(n):
        nonlocal p
        part=data[p:p+n];assert len(part)==n;out.extend(part);p+=n;return part
    for tag in np.unique(tags):
        m=int(tag)>>4;w=int(tag)&15;g=int(np.count_nonzero(tags==tag))
        if m==0:copy(g*b*2);continue
        if m==1:copy(g*2);continue
        if m in (2,6):copy(g*2)
        elif m in (4,11):copy(g*4)
        elif m==5:copy(g*6)
        elif m==3:copy(g*3)
        elif m==7:copy(g)
        elif m in (8,10):
            count=np.frombuffer(copy(g),np.uint8).astype(np.int64)
            copy(int(count.sum())*(2 if m==8 else 1))
            if m==10:w+=11
        elif m in (9,14):
            if m==9:copy(g*4)
            elif pairs is None:
                a=np.frombuffer(data,'<u4',g,p);p+=g*4
                s=np.frombuffer(data,'<u4',g,p);p+=g*4
                collected.append(np.stack([a,s],axis=1))
            else:
                ps=pairs[ci:ci+g];ci+=g;assert len(ps)==g
                out.extend(ps[:,0].astype('<u4').tobytes());out.extend(ps[:,1].astype('<u4').tobytes())
            levels=np.frombuffer(copy(g),np.uint8)
            for lev in np.unique(levels):copy((int(lev).bit_length()*b*int(np.count_nonzero(levels==lev))+7)//8)
        else:raise ValueError(m)
        copy((g*b*w+7)//8)
    assert p==len(data)
    if pairs is None:return bytes(out),np.concatenate(collected) if collected else np.empty((0,2),np.uint32)
    return bytes(out),ci

def byte_shuffle(raw,width):return np.frombuffer(raw,np.uint8).reshape(-1,width).T.copy().tobytes()
def unshuffle(raw,width):return np.frombuffer(raw,np.uint8).reshape(width,-1).T.copy().tobytes()

def coefficient_candidates(pairs):
    pairs=np.ascontiguousarray(pairs,dtype='<u4');n=len(pairs);raw=pairs.tobytes();entries=[]
    def add(name,blob,decode):
        restored=decode(blob)
        assert restored==raw
        entries.append((name,blob))
    add('raw',b'\x00'+raw,lambda d:d[1:])
    if n==0:
        return b'\x00',{'pairs':0,'unique_pairs':0,'repeated_occurrences':0,
          'unique_intercepts':0,'unique_slopes':0,'raw_bytes':0,
          'candidates':[{'name':'raw','bytes':1,'bit_exact':True}],'chosen':'raw','chosen_bytes':1}
    add('zlib_pairs',b'\x01'+zlib.compress(raw,9),lambda d:zlib.decompress(d[1:]))
    add('zlib_byteplanes',b'\x02'+zlib.compress(byte_shuffle(raw,8),9),lambda d:unshuffle(zlib.decompress(d[1:]),8))
    delta=np.empty_like(pairs);delta[0]=pairs[0];delta[1:]=pairs[1:]^pairs[:-1]
    add('zlib_xor_byteplanes',b'\x03'+zlib.compress(byte_shuffle(delta.tobytes(),8),9),
        lambda d:np.bitwise_xor.accumulate(np.frombuffer(unshuffle(zlib.decompress(d[1:]),8),'<u4').reshape(-1,2),axis=0).astype('<u4').tobytes())
    values,inv,counts=np.unique(pairs.view('<u8').ravel(),return_inverse=True,return_counts=True)
    for threshold in (2,3,4,8,16,32):
        chosen=counts>=threshold;dictionary=values[chosen];u=len(dictionary)
        if not u:continue
        width=(u-1).bit_length();flag=chosen[inv];nref=int(flag.sum())
        mp=np.full(len(values),-1,np.int64);mp[chosen]=np.arange(u)
        refs=mp[inv[flag]].astype(np.uint32);literal=pairs[~flag]
        blob=b'\x04'+struct.pack('<IIII',n,u,nref,width)+dictionary.astype('<u8').tobytes()+np.packbits(flag,bitorder='little').tobytes()+pack(refs,width)+literal.tobytes()
        add('repeated_pairs_min_'+str(threshold),blob,decode_coefficients)
    # A shared vocabulary for each coefficient field (independent of distance).
    blob=bytearray(b'\x05'+struct.pack('<I',n));unique_fields=[]
    for field in range(2):
        v,ix=np.unique(pairs[:,field],return_inverse=True);width=(len(v)-1).bit_length();unique_fields.append(len(v))
        blob.extend(struct.pack('<II',len(v),width));blob.extend(v.astype('<u4').tobytes());blob.extend(pack(ix,width))
    add('separate_field_dictionaries',bytes(blob),decode_coefficients)
    compressed=b'\x06'+zlib.compress(bytes(blob),9)
    add('field_dictionaries_then_zlib',compressed,decode_coefficients)
    chosen=min(entries,key=lambda r:len(r[1]))
    stats={'pairs':n,'unique_pairs':len(values),'repeated_occurrences':int(np.sum(counts-1)),
           'unique_intercepts':unique_fields[0],'unique_slopes':unique_fields[1],
           'raw_bytes':len(raw),'candidates':[{'name':name,'bytes':len(data),'bit_exact':True} for name,data in entries],
           'chosen':chosen[0],'chosen_bytes':len(chosen[1])}
    return chosen[1],stats

def decode_coefficients(d):
    mode=d[0]
    if mode==0:return d[1:]
    if mode==1:return zlib.decompress(d[1:])
    if mode==2:return unshuffle(zlib.decompress(d[1:]),8)
    if mode==3:
        delta=np.frombuffer(unshuffle(zlib.decompress(d[1:]),8),'<u4').reshape(-1,2)
        return np.bitwise_xor.accumulate(delta,axis=0).astype('<u4').tobytes()
    if mode==4:
        n,u,nref,w=struct.unpack_from('<IIII',d,1);p=17
        dic=np.frombuffer(d,'<u8',u,p);p+=8*u
        flags=np.unpackbits(np.frombuffer(d,np.uint8,(n+7)//8,p),bitorder='little')[:n].astype(bool);p+=(n+7)//8
        size=(nref*w+7)//8;ix=unpack(d[p:p+size],w,nref);p+=size
        literal=np.frombuffer(d,'<u8',n-nref,p);p+=8*(n-nref)
        a=np.empty(n,'<u8');a[flags]=dic[ix];a[~flags]=literal;assert p==len(d)
        return a.tobytes()
    if mode==5:
        n=struct.unpack_from('<I',d,1)[0];p=5;a=np.empty((n,2),'<u4')
        for col in range(2):
            u,w=struct.unpack_from('<II',d,p);p+=8;dic=np.frombuffer(d,'<u4',u,p);p+=4*u
            size=(w*n+7)//8;ix=unpack(d[p:p+size],w,n);p+=size;a[:,col]=dic[ix]
        assert p==len(d);return a.tobytes()
    if mode==6:return decode_coefficients(zlib.decompress(d[1:]))
    raise ValueError(mode)

def wrapped_chunk(data):
    options=[b'\x00'+data,b'\x01'+zlib.compress(data,6)]
    return min(options,key=len)
def unwrap_chunk(data):return data[1:] if data[0]==0 else zlib.decompress(data[1:])

def decode_file(data):
    magic,rows,cols,b,npairs,clen=struct.unpack_from('<4sIIHQQ',data)
    assert magic==b'RMC1';n=rows*cols;nt=(n+CHUNK-1)//CHUNK;p=30
    offsets=np.frombuffer(data,'<u8',nt+1,p);p+=8*(nt+1)
    pairs=np.frombuffer(decode_coefficients(data[p:p+clen]),'<u4').reshape(-1,2);p+=clen
    assert len(pairs)==npairs;out=np.empty(n,np.uint16);ci=0
    for i in range(nt):
        nv=min(CHUNK,n-i*CHUNK);body=unwrap_chunk(data[p+int(offsets[i]):p+int(offsets[i+1])])
        restored,count=transcode(body,b,nv//b,pairs[ci:]);ci+=count
        out[i*CHUNK:i*CHUNK+nv]=decode_payload(restored,b,nv//b).ravel()
    assert ci==len(pairs) and p+int(offsets[-1])==len(data)
    return out.reshape(rows,cols)

def process(w,b=32):
    raw=w.view(np.uint16).ravel();nt=(len(raw)+CHUNK-1)//CHUNK
    pairs=[];chunks=[];raw_sizes=[];baseline_zlib=[];t0=time.perf_counter()
    for start in range(0,len(raw),CHUNK):
        block=raw[start:start+CHUNK].reshape(-1,b)
        c=analyze_blocks(block);tags,cost=choose(c);payload=encode_payload(block,tags,c,b)
        assert len(payload)==int(cost.sum())
        body,coeff=transcode(payload,b,len(block))
        restored,count=transcode(body,b,len(block),coeff)
        assert restored==payload and count==len(coeff)
        pairs.append(coeff);chunks.append(wrapped_chunk(body));raw_sizes.append(len(payload));baseline_zlib.append(len(wrapped_chunk(payload)))
        if len(chunks)%128==0:print('REMOTE_CODEC',len(chunks),'/',nt,'seconds',round(time.perf_counter()-t0,1),flush=True)
    coeff,stats=coefficient_candidates(np.concatenate(pairs))
    head=struct.pack('<4sIIHQQ',b'RMC1',w.shape[0],w.shape[1],b,stats['pairs'],len(coeff))
    offsets=np.r_[0,np.cumsum([len(c) for c in chunks])].astype('<u8').tobytes()
    stream=head+offsets+coeff+b''.join(chunks)
    tdecode=time.perf_counter();decoded=decode_file(stream)
    assert np.array_equal(decoded.view(np.uint16),w.view(np.uint16))
    decode_seconds=time.perf_counter()-tdecode
    return {'shape':list(w.shape),'weights':w.size,'fp16_bytes':w.nbytes,'bytes':len(stream),
            'baseline_mixed_bytes':16+8*(nt+1)+sum(raw_sizes),
            'baseline_chunk_zlib_bytes':16+8*(nt+1)+sum(baseline_zlib),
            'coefficient_stream':stats,'chunk_bytes':sum(map(len,chunks)),
            'header_and_offsets_bytes':len(head)+len(offsets),'bit_exact_full_tensor':True,
            'cpu_decode_seconds_single_run':decode_seconds,'total_seconds':time.perf_counter()-t0}
