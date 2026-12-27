"""Exact original-order codecs; no coordinate permutation is stored."""
from pathlib import Path
import json
import numpy as np
from delta_codec import ordered_keys, from_keys, pack, unpack

ROOT=Path(__file__).resolve().parent
OUT=ROOT.parent/'outputs'

def local_dictionary(raw,block,materialize=True):
    keys=ordered_keys(raw).reshape(-1,block)
    perm=np.argsort(keys,axis=1,kind='stable')
    sorted_keys=np.take_along_axis(keys,perm,axis=1)
    first=np.ones(sorted_keys.shape,bool)
    first[:,1:]=sorted_keys[:,1:]!=sorted_keys[:,:-1]
    counts=first.sum(axis=1)
    bits=int(int(counts.max()-1).bit_length())
    offsets=np.concatenate(([0],np.cumsum(counts))).astype(np.uint32)
    values=from_keys(sorted_keys[first])
    total=(raw.size*bits+7)//8+4+offsets.nbytes+values.nbytes
    stats={'kind':'local_dictionary','block':block,'bits':bits,'n':raw.size,
           'unique_per_block_mean':float(counts.mean()),'unique_per_block_max':int(counts.max()),
           'codebook_bytes':values.nbytes,'offset_bytes':offsets.nbytes,'bytes':total,'bpw':total*8/raw.size}
    if not materialize:return stats
    ranks=np.cumsum(first,axis=1,dtype=np.uint32)-1
    codes=np.empty_like(ranks)
    np.put_along_axis(codes,perm,ranks,axis=1)
    return {'codes':pack(codes,bits),'values':values,'offsets':offsets,'stats':stats}

def decode_local(obj):
    s=obj['stats'];codes=unpack(obj['codes'],s['bits'],s['n'])
    group=np.arange(s['n'])//s['block']
    return obj['values'][obj['offsets'][group]+codes]

def anchor_residual(raw,low_bits,materialize=True):
    keys=ordered_keys(raw)
    anchors,inverse=np.unique(keys>>low_bits,return_inverse=True)
    anchor_bits=int(int(anchors.size-1).bit_length())
    bits=low_bits+anchor_bits
    bases=(anchors.astype(np.uint32)<<low_bits).astype(np.uint16)
    total=(raw.size*bits+7)//8+4+bases.nbytes
    stats={'kind':'anchor_residual','low_bits':low_bits,'anchor_bits':anchor_bits,
           'anchor_count':int(anchors.size),'bits':bits,'n':raw.size,'bytes':total,'bpw':total*8/raw.size}
    if not materialize:return stats
    codes=(inverse.astype(np.uint32)<<low_bits)|(keys & ((1<<low_bits)-1))
    return {'codes':pack(codes,bits),'bases':bases,'stats':stats}

def decode_anchor(obj):
    s=obj['stats'];codes=unpack(obj['codes'],s['bits'],s['n'])
    return from_keys(obj['bases'][codes>>s['low_bits']]+(codes&((1<<s['low_bits'])-1)))

def profile(raw,name):
    stats=[local_dictionary(raw,b,False) for b in (16,32,64,128,256)]
    stats += [anchor_residual(raw,b,False) for b in (4,6,8,10,12)]
    print(name,json.dumps(stats),flush=True)
    return {'name':name,'n':raw.size,'candidates':stats}

def run():
    real=np.load(ROOT/'llama_q_fp16_bits.npy')
    sample=real[:1048576]
    results=[profile(sample,'Llama GGUF-derived FP16; first 1M weights')]
    synthetic=np.random.default_rng(20261227).normal(0,.02,1048576).astype(np.float16).view(np.uint16)
    results.append(profile(synthetic,'Synthetic Gaussian FP16 control; not a trained LLM'))
    # Safetensors is read directly from the existing local cache.
    import safetensors.numpy
    mini=Path.home()/'.cache/huggingface/hub/models--sentence-transformers--all-MiniLM-L6-v2/blobs/53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db'
    tensors=safetensors.numpy.load_file(str(mini))
    selected=[(k,v) for k,v in tensors.items() if v.ndim==2 and 'encoder.layer.0.' in k and v.size>=100000]
    control=np.concatenate([v.ravel() for k,v in selected]).astype(np.float16).view(np.uint16)
    control=control[:control.size//256*256]
    results.append(profile(control,'MiniLM original FP32 checkpoint rounded to FP16; non-GGUF control'))
    validation=[]
    for raw in (sample,synthetic,control):
        for block in (16,32,64,128,256):
            obj=local_dictionary(raw,block)
            assert np.array_equal(raw,decode_local(obj))
        for bits in (4,6,8,10,12):
            obj=anchor_residual(raw,bits)
            assert np.array_equal(raw,decode_anchor(obj))
        validation.append({'n':raw.size,'all_roundtrips_exact':True})
    full=[]
    for block in (16,32,64,128,256):
        full.append(local_dictionary(real,block,False))
    for bits in (4,6,8,10,12):
        full.append(anchor_residual(real,bits,False))
    report={'profiles':results,'validation':validation,'full_matrix_candidates':full,
            'MiniLM_tensor_names':[k for k,v in selected],
            'note':'No coordinate map; original order is preserved. These codecs preserve FP16 bits exactly. FP16 preprocessing is not exact preservation of the source FP32/GGUF.'}
    (OUT/'original_order_codec_analysis.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print('Saved original_order_codec_analysis.json',flush=True)

if __name__=='__main__':run()
