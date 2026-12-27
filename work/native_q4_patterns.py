"""Lossless native Q4_K compression; all quantization bytes retained exactly."""
from pathlib import Path
import json,struct,zlib,time
import numpy as np
import gguf
from search_channel_groups import MODEL,OUT
MODES=['raw_zlib','block_byteplanes_zlib','metadata_and_huffman_nibbles','metadata_and_zlib_nibbles',
       'metadata_and_code_bitplanes','metadata_and_gray_bitplanes']

def entropy(data):
    z=zlib.compressobj(9,zlib.DEFLATED,15,8,zlib.Z_HUFFMAN_ONLY)
    return z.compress(data)+z.flush()

def trial(raw,mode,chunk_blocks=4096):
    blocks=np.ascontiguousarray(raw,np.uint8).reshape(-1,144);parts=[]
    for start in range(0,len(blocks),chunk_blocks):
        chunk=blocks[start:start+chunk_blocks]
        if mode==0:body=zlib.compress(chunk.tobytes(),6)
        elif mode==1:body=zlib.compress(chunk.T.copy().tobytes(),6)
        else:
            # A Q4_K block is 16 metadata bytes followed by 128 packed code bytes.
            meta=zlib.compress(chunk[:,:16].T.copy().tobytes(),9)
            q=chunk[:,16:].ravel();nibbles=np.r_[q&15,q>>4].astype(np.uint8)
            if mode>=4:
                transformed=nibbles^(nibbles>>1) if mode==5 else nibbles
                planes=((transformed[None,:]>>np.arange(4,dtype=np.uint8)[:,None])&1).astype(np.uint8)
                codes=zlib.compress(np.packbits(planes.ravel(),bitorder='little').tobytes(),6)
            else:codes=entropy(nibbles.tobytes()) if mode==2 else zlib.compress(nibbles.tobytes(),6)
            body=struct.pack('<I',len(meta))+meta+codes
        parts.append(struct.pack('<I',len(body))+body)
    stream=struct.pack('<4sIII',b'NQ41',len(blocks),chunk_blocks,mode)+b''.join(parts)
    magic,n,chunkblocks,kind=struct.unpack_from('<4sIII',stream);assert magic==b'NQ41'
    p=16;recovered=[];t0=time.perf_counter()
    for start in range(0,n,chunkblocks):
        size=struct.unpack_from('<I',stream,p)[0];p+=4;body=stream[p:p+size];p+=size
        count=min(chunkblocks,n-start)
        if kind==0:c=np.frombuffer(zlib.decompress(body),np.uint8).reshape(count,144)
        elif kind==1:c=np.frombuffer(zlib.decompress(body),np.uint8).reshape(144,count).T.copy()
        else:
            size=struct.unpack_from('<I',body)[0]
            meta=np.frombuffer(zlib.decompress(body[4:4+size]),np.uint8).reshape(16,count).T
            nib=np.frombuffer(zlib.decompress(body[4+size:]),np.uint8)
            if kind>=4:
                planes=np.unpackbits(nib,bitorder='little').reshape(4,count*256)
                nib=np.sum(planes.astype(np.uint8)<<np.arange(4,dtype=np.uint8)[:,None],axis=0,dtype=np.uint8)
                if kind==5:nib=nib^(nib>>1)^(nib>>2)^(nib>>3)
            q=(nib[:len(nib)//2]|(nib[len(nib)//2:]<<4)).reshape(count,128)
            c=np.c_[meta,q]
        recovered.append(c)
    decoded=np.concatenate(recovered)
    assert p==len(stream) and np.array_equal(decoded,blocks)
    return {'mode':MODES[mode],
            'bytes':len(stream),'source_bytes':blocks.nbytes,'ratio':blocks.nbytes/len(stream),
            'source_q4_bytes_bit_exact':True,'cpu_decode_seconds_single_run':time.perf_counter()-t0,
            'chunk_blocks':chunkblocks,'length_fields_bytes_per_chunk':8 if mode>=2 else 4}

def run(output=None):
    reader=gguf.GGUFReader(MODEL);path=Path(output) if output else OUT/'native_q4_patterns_results.json'
    result=json.loads(path.read_text()) if path.exists() else {'source':'Original Q4_K bytes, no dequantization and no precision conversion','tensors':[]}
    for name in ('ffn_gate','ffn_up','ffn_down'):
        t=next(t for t in reader.tensors if t.name==f'blk.15.{name}.weight')
        assert t.tensor_type.name=='Q4_K' and t.n_bytes%144==0
        existing=next((r for r in result['tensors'] if r['name']==name),None)
        entries=[] if existing is None else existing['candidates']
        for mode in range(len(MODES)):
            if MODES[mode] not in [r['mode'] for r in entries]:entries.append(trial(t.data,mode))
        if existing is None:result['tensors'].append({'name':name,'source_bytes':t.n_bytes,'candidates':entries})
        print(name,[(r['mode'],r['bytes']) for r in entries],flush=True)
        path.write_text(json.dumps(result,indent=2))
    result['status']='completed'
    result['source_total_bytes']=sum(r['source_bytes'] for r in result['tensors'])
    result['best_total_bytes']=sum(min(r['bytes'] for r in item['candidates']) for item in result['tensors'])
    path.write_text(json.dumps(result,indent=2))
    print('NATIVE_DONE',result['best_total_bytes'],flush=True)

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--output')
    run(parser.parse_args().output)
