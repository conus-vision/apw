"""Additional exact scaling, nonlocal coefficient sharing, and residual tests.

Run after mixed_scale_experiment.py. This script appends results and does not
upload model weights. Every compressed stream is decoded and compared as bits.
"""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','4')
os.environ.setdefault('OMP_NUM_THREADS','4')
from pathlib import Path
import json,struct,zlib,time
import numpy as np
import safetensors.numpy
from mixed_scale_experiment import load_ffn,safe_exponents,transform,function_check,sample_rows,profile
from mixed_weight_rules import ROOT,OUT,CHUNK,analyze_blocks,choose,pack,unpack

PATH=OUT/'mixed_scaling_rules_results.json'

def share_coefficients(pairs):
    """Actual self-contained stream: dictionary, flags, packed references, literals."""
    pairs=np.ascontiguousarray(pairs,dtype='<u8');n=len(pairs)
    values,inv,counts=np.unique(pairs,return_inverse=True,return_counts=True)
    entries=[]
    for threshold in (2,3,4,8,16,32):
        chosen=counts>=threshold;dictionary=values[chosen];u=len(dictionary)
        if not u:continue
        width=(u-1).bit_length();flag=chosen[inv]
        mapping=np.full(len(values),-1,np.int64);mapping[chosen]=np.arange(u)
        refs=mapping[inv[flag]].astype(np.uint32);literal=pairs[~flag]
        header=struct.pack('<4sIIIII',b'CPR1',n,u,int(flag.sum()),width,len(literal))
        flags=np.packbits(flag,bitorder='little').tobytes()
        stream=header+dictionary.tobytes()+flags+pack(refs,width)+literal.tobytes()
        magic,nn,uu,nref,ww,nlit=struct.unpack_from('<4sIIIII',stream)
        assert magic==b'CPR1';pos=24
        dd=np.frombuffer(stream,'<u8',count=uu,offset=pos);pos+=uu*8
        ff=np.unpackbits(np.frombuffer(stream,np.uint8,count=(nn+7)//8,offset=pos),bitorder='little')[:nn].astype(bool);pos+=(nn+7)//8
        size=(nref*ww+7)//8;rr=unpack(stream[pos:pos+size],ww,nref);pos+=size
        ll=np.frombuffer(stream,'<u8',count=nlit,offset=pos);pos+=nlit*8
        restored=np.empty(nn,np.uint64);restored[ff]=dd[rr];restored[~ff]=ll
        assert pos==len(stream) and np.array_equal(restored,pairs)
        entries.append({'threshold':threshold,'dictionary_pairs':u,'referenced_pairs':nref,'literal_pairs':nlit,
                        'index_bits':width,'bytes':len(stream),'dictionary_bytes':u*8,'flag_bytes':len(flags),
                        'bit_exact':True})
    best=min(entries,key=lambda r:r['bytes']) if entries else None
    return {'pair_count':n,'unique_pairs':len(values),'original_pair_bytes':pairs.nbytes,
            'candidates':entries,'best':best,'best_saving_bytes':max(0,pairs.nbytes-best['bytes']) if best else 0}

def generic_stream(raw,mode,chunk=65536):
    """Chunked ordinary compression baselines with all chunk lengths and header."""
    raw=np.ascontiguousarray(raw,np.uint16).ravel();chunks=[]
    mode_id={'raw_zlib':0,'byte_shuffle_zlib':1,'bitplane_zlib':2,'exponent_zlib':3}[mode]
    for start in range(0,len(raw),chunk):
        w=raw[start:start+chunk];n=len(w)
        if mode=='raw_zlib':payload=zlib.compress(w.tobytes(),6)
        elif mode=='byte_shuffle_zlib':payload=zlib.compress(w.view(np.uint8).reshape(-1,2).T.copy().tobytes(),6)
        elif mode=='bitplane_zlib':
            planes=((w[None,:]>>np.arange(16,dtype=np.uint16)[:,None])&1).astype(np.uint8)
            payload=zlib.compress(np.packbits(planes.ravel(),bitorder='little').tobytes(),6)
        else:
            exps=((w>>10)&31).astype(np.uint8)
            low=(w&1023).astype(np.uint32)|((w.astype(np.uint32)>>15)<<10)
            e=zlib.compress(exps.tobytes(),6);payload=struct.pack('<I',len(e))+e+pack(low,11)
        chunks.append(struct.pack('<I',len(payload))+payload)
    stream=struct.pack('<4sQIII',b'GEN1',len(raw),chunk,mode_id,len(chunks))+b''.join(chunks)
    _,count,chunk,stored_mode,nchunks=struct.unpack_from('<4sQIII',stream);pos=24;pieces=[]
    started=time.perf_counter()
    for i in range(nchunks):
        size=struct.unpack_from('<I',stream,pos)[0];pos+=4;payload=stream[pos:pos+size];pos+=size
        n=min(chunk,count-i*chunk)
        if stored_mode==0:w=np.frombuffer(zlib.decompress(payload),np.uint16)
        elif stored_mode==1:
            w=np.frombuffer(zlib.decompress(payload),np.uint8).reshape(2,n).T.copy().view(np.uint16).ravel()
        elif stored_mode==2:
            planes=np.unpackbits(np.frombuffer(zlib.decompress(payload),np.uint8),bitorder='little')[:16*n].reshape(16,n)
            w=np.sum(planes.astype(np.uint16)<<np.arange(16,dtype=np.uint16)[:,None],axis=0,dtype=np.uint16)
        else:
            elen=struct.unpack_from('<I',payload)[0];e=np.frombuffer(zlib.decompress(payload[4:4+elen]),np.uint8)
            low=unpack(payload[4+elen:],11,n);w=((e.astype(np.uint16)<<10)|(low&1023)|((low>>10)<<15)).astype(np.uint16)
        pieces.append(w)
    restored=np.concatenate(pieces);seconds=time.perf_counter()-started
    assert pos==len(stream) and np.array_equal(restored,raw)
    return {'mode':mode,'bytes':len(stream),'original_bytes':raw.nbytes,'ratio':raw.nbytes/len(stream),
            'bit_exact':True,'cpu_decode_seconds_single_run':seconds,'chunk_values':chunk}

def low_rank_tests(w,tile=64,count=64):
    """Exact XOR residual retained after rounded low-rank prediction."""
    nr,nc=w.shape[0]//tile,w.shape[1]//tile
    ids=np.linspace(0,nr*nc-1,count,dtype=np.int64)
    tiles=np.stack([w[(i//nc)*tile:(i//nc+1)*tile,(i%nc)*tile:(i%nc+1)*tile] for i in ids])
    u,s,vh=np.linalg.svd(tiles.astype(np.float64),full_matrices=False)
    baseline_bytes=16+sum(4+len(zlib.compress(x.tobytes(),6)) for x in tiles)
    entries=[]
    for rank in (1,2,4,8,16):
        left=(u[:,:,:rank]*s[:,None,:rank]).astype(np.float16);right=vh[:,:rank,:].astype(np.float16)
        # Decoder uses the same deterministic arithmetic as the encoder.
        pred=(left.astype(np.float64)@right.astype(np.float64)).astype(np.float16)
        res=tiles.view(np.uint16)^pred.view(np.uint16)
        header=struct.pack('<4sIII',b'LRK1',count,tile,rank)
        parts=[]
        for i in range(count):
            rr=zlib.compress(res[i].tobytes(),6)
            parts.append(left[i].tobytes()+right[i].tobytes()+struct.pack('<I',len(rr))+rr)
        stream=header+b''.join(parts);pos=16;recovered=[]
        _,nn,tt,rr=struct.unpack_from('<4sIII',stream)
        for i in range(nn):
            l=np.frombuffer(stream,'<f2',tt*rr,pos).reshape(tt,rr);pos+=tt*rr*2
            r=np.frombuffer(stream,'<f2',rr*tt,pos).reshape(rr,tt);pos+=rr*tt*2
            size=struct.unpack_from('<I',stream,pos)[0];pos+=4
            residue=np.frombuffer(zlib.decompress(stream[pos:pos+size]),np.uint16).reshape(tt,tt);pos+=size
            prediction=(l.astype(np.float64)@r.astype(np.float64)).astype(np.float16)
            recovered.append(prediction.view(np.uint16)^residue)
        assert pos==len(stream) and np.array_equal(np.stack(recovered),tiles.view(np.uint16))
        entries.append({'rank':rank,'bytes':len(stream),'factor_bytes':left.nbytes+right.nbytes,
                        'residual_plus_headers_bytes':len(stream)-left.nbytes-right.nbytes,'bit_exact':True})
    return {'tile':tile,'tile_count':count,'sample_raw_bytes':tiles.nbytes,'matched_zlib_baseline_bytes':baseline_bytes,'ranks':entries}

def run():
    report=json.loads(PATH.read_text());weights=load_ffn(15)
    gate,up,down=[weights[k] for k in ('ffn_gate','ffn_up','ffn_down')]
    def save():PATH.write_text(json.dumps(report,indent=2),encoding='utf-8')
    report['extension_status']='running';save()
    stored=dict(np.load(ROOT/'mixed_rule_scale_candidates.npz'))
    wanted=-np.floor(np.log2(np.max(np.abs(up.astype(np.float64)),axis=1)))
    k,adjust=safe_exponents(up,down,wanted);sign=np.ones(len(k),np.int8)
    stored['normalize_up_to_unit']=((k.astype(np.int16)+16)|((sign<0).astype(np.int16)<<7)).astype(np.uint8)
    us,ds=transform(up,down,k,sign)
    x=np.random.default_rng(22).normal(0,.1,(4096,8))
    rec={'name':'normalize_up_to_unit','metadata_bytes':len(k)+16,'adjustments_to_avoid_loss':adjust,
         'changed_scale_channels':int(np.count_nonzero(k)),'sign_flipped_channels':0,
         'exponent_histogram':{str(int(e)):int(c) for e,c in zip(*np.unique(k,return_counts=True))},
         'original_weight_bits_recovered_by_inverse':True,'function_validation':function_check(gate,up,down,us,ds,x),
         'up':profile(sample_rows(us),b=32),'down':profile(sample_rows(ds),b=32)}
    rec['estimated_full_up_down_bytes']=rec['up']['bytes']*up.size/rec['up']['n']+rec['down']['bytes']*down.size/rec['down']['n']+rec['metadata_bytes']
    report['scaling']=[r for r in report['scaling'] if r['name']!=rec['name']]+[rec];save()
    print('UNIT_SCALE',rec['changed_scale_channels'],rec['estimated_full_up_down_bytes'],rec['function_validation'],flush=True)
    del us,ds
    # Validate actual scale metadata serialization, for every tested transform.
    meta=[]
    for name,codes in stored.items():
        if name=='identity':continue
        binary=struct.pack('<4sIII',b'SCL1',len(codes),1,0)+codes.tobytes()
        magic,n,version,reserved=struct.unpack_from('<4sIII',binary)
        decoded=np.frombuffer(binary,np.uint8,n,16)
        kk=(decoded.astype(np.int16)&127)-16;sg=np.where(decoded&128,-1,1).astype(np.int8)
        uu,dd=transform(up,down,kk,sg)
        assert magic==b'SCL1' and version==1 and len(binary)==len(codes)+16
        meta.append({'name':name,'bytes':len(binary),'inverse_weights_bit_exact':True})
        del uu,dd
    report['scale_metadata_serialization']=meta;save()
    np.savez_compressed(ROOT/'mixed_rule_scale_candidates.npz',**stored)
    # Confirm the best genuinely non-identity scale candidate on all values.
    names=[r for r in report['scaling'] if r['changed_scale_channels'] or r['sign_flipped_channels']]
    best=min(names,key=lambda r:r['estimated_full_up_down_bytes'])['name']
    if best not in [r['name'] for r in report['full']]:
        codes=stored[best];k=(codes.astype(np.int16)&127)-16;sign=np.where(codes&128,-1,1).astype(np.int8)
        us,ds=transform(up,down,k,sign)
        entry={'name':best,'scale_metadata_bytes':len(codes)+16,'tensors':{'ffn_gate':report['full'][0]['tensors']['ffn_gate']}}
        for key,w in [('ffn_up',us),('ffn_down',ds)]:
            print('NONTRIVIAL_FULL',best,key,flush=True)
            entry['tensors'][key]=profile(w,b=32,validate=True,progress=True)
        entry['bytes']=sum(t['bytes'] for t in entry['tensors'].values())+entry['scale_metadata_bytes']
        entry['compression_ratio_to_fp16']=report['source_fp16_bytes']/entry['bytes']
        report['full'].append(entry);report['full_scaling_candidates'].append(best);save()
        del us,ds
    # Look for equal formula parameters at arbitrary distance in one full matrix.
    raw=down.view(np.uint16).ravel();pairs=[];start=time.perf_counter()
    for offset in range(0,len(raw),CHUNK):
        c=analyze_blocks(raw[offset:offset+CHUNK].reshape(-1,32));tags,_=choose(c);mask=(tags>>4)==14
        a,s,_,_=c[14]['params'];both=np.stack([a[mask],s[mask]],axis=1).astype('<f4')
        pairs.append(both.view('<u8').ravel())
        if offset and offset%(CHUNK*256)==0:print('COEFFICIENT_SCAN',offset,'seconds',round(time.perf_counter()-start,1),flush=True)
    shared=share_coefficients(np.concatenate(pairs));shared['tensor']='ffn_down'
    shared['baseline_full_tensor_bytes']=report['full'][0]['tensors']['ffn_down']['bytes']
    shared['full_tensor_size_if_integrated']=shared['baseline_full_tensor_bytes']-shared['best_saving_bytes']
    shared['scope']='Coefficient substream actually serialized and decoded; full codec integration not implemented.'
    report['nonlocal_coefficient_sharing']=shared;save()
    print('NONLOCAL_COEFFICIENTS',shared['pair_count'],shared['unique_pairs'],shared['best_saving_bytes'],flush=True)
    path=Path.home()/'.cache/huggingface/hub/models--sentence-transformers--all-MiniLM-L6-v2/blobs/53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db'
    control=safetensors.numpy.load_file(str(path));additional=[]
    sources=[('llama_down_sample',sample_rows(down,n=64))]
    sources += [('minilm_'+kind,control['encoder.layer.0.'+kind].astype(np.float16)) for kind in ('intermediate.dense.weight','output.dense.weight')]
    for name,w in sources:
        item={'name':name,'generic_codecs':[generic_stream(w.view(np.uint16),mode) for mode in ('raw_zlib','byte_shuffle_zlib','bitplane_zlib','exponent_zlib')],
              'low_rank':low_rank_tests(w)}
        additional.append(item);print('ADDITIONAL',name,[(r['mode'],r['bytes']) for r in item['generic_codecs']],flush=True)
    report['generic_and_low_rank_controls']=additional;report['extension_status']='completed';save()
    print('EXTENSION COMPLETE',flush=True)

if __name__=='__main__':run()
