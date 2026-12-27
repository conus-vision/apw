"""Count exact repetitions and serialize full dictionary references faithfully."""
from pathlib import Path
import struct,json,time
import numpy as np
import gguf
from search_channel_groups import MODEL,OUT
from q4_combined_codec import logical_codes
from mixed_weight_rules import pack,unpack

def pack_ids(ids,bits):
    return b''.join(pack(ids[i:i+65536],bits) for i in range(0,len(ids),65536))
def unpack_ids(data,n,bits):
    out=np.empty(n,np.uint32);p=0
    for i in range(0,n,65536):
        count=min(65536,n-i);size=(count*bits+7)//8
        out[i:i+count]=unpack(data[p:p+size],bits,count);p+=size
    assert p==len(data);return out

def dedup(raw):
    a=np.ascontiguousarray(raw,np.uint8);n,b=a.shape
    dtype={1:'u1',2:'<u2',4:'<u4',8:'<u8'}.get(b,f'V{b}')
    keys=a.view(dtype).ravel();values,ids,counts=np.unique(keys,return_inverse=True,return_counts=True)
    width=(len(values)-1).bit_length();table=values.tobytes();indices=pack_ids(ids,width)
    stream=struct.pack('<4sIIQQ',b'DUP1',b,width,n,len(values))+table+indices
    magic,bb,ww,nn,uu=struct.unpack_from('<4sIIQQ',stream);p=28
    dictionary=np.frombuffer(stream,np.uint8,uu*bb,p).reshape(uu,bb);p+=uu*bb
    decoded_ids=unpack_ids(stream[p:],nn,ww)
    assert magic==b'DUP1' and np.array_equal(dictionary[decoded_ids],a)
    return {'source_bytes':a.nbytes,'groups':n,'bytes_per_group':b,'unique_groups':len(values),
            'repeat_occurrences':int(np.sum(counts-1)),'max_frequency':int(counts.max()),
            'reference_bits':width,'dictionary_bytes':len(table),'reference_bytes':len(indices),
            'serialized_bytes':len(stream),'bit_exact':True}

def run():
    reader=gguf.GGUFReader(MODEL);result={'status':'running','tensors':[]}
    for name in ('ffn_gate','ffn_up','ffn_down'):
        t=next(t for t in reader.tensors if t.name==f'blk.15.{name}.weight');raw=t.data.reshape(-1,144)
        print('COUNTING',name,flush=True);q=logical_codes(raw).ravel();entry={'name':name,'source_bytes':t.n_bytes,'code_patterns':[]}
        for group in (4,8,16,32):
            blocks=q.reshape(-1,group);packed=blocks[:,::2]|(blocks[:,1::2]<<4)
            r=dedup(packed);r['weights_per_pattern']=group;entry['code_patterns'].append(r)
            print('EXACT_CODE_PATTERNS',name,group,r['unique_groups'],r['groups'],r['serialized_bytes'],flush=True)
        entry['native_blocks']=dedup(raw);entry['metadata']=dedup(raw[:,:16])
        # A scalar dictionary alternative for actually equal dequantized FP32 values.
        v=gguf.quants.dequantize(t.data,t.tensor_type).astype(np.float32).view(np.uint32).ravel()
        values,counts=np.unique(v,return_counts=True);bits=(len(values)-1).bit_length()
        probabilities=counts.astype(np.float64)/len(v)
        entry['exact_fp32_values']={'count':len(v),'unique_values':len(values),'fixed_reference_bits':bits,
          'dictionary_bytes':len(values)*4,'fixed_reference_bytes':(len(v)*bits+7)//8,
          'marginal_entropy_bits':float(np.sum(-probabilities*np.log2(probabilities))),
          'scope':'Counts and accounting for a simple global dictionary; not a universal compression bound.'}
        result['tensors'].append(entry);(OUT/'q4_repeat_inventory.json').write_text(json.dumps(result,indent=2));print('DONE',name,entry['exact_fp32_values'],flush=True)
    result['status']='completed';(OUT/'q4_repeat_inventory.json').write_text(json.dumps(result,indent=2))

if __name__=='__main__':run()
