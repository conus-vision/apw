"""Validate actual group streams, and test an independently trained control."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','4')
os.environ.setdefault('OMP_NUM_THREADS','4')
import json,struct
from pathlib import Path
import numpy as np
import safetensors.numpy
from scipy.special import erf
from search_channel_groups import ROOT,OUT,load_ffn,group_metrics,hierarchical_order,energy_order
from delta_codec import ordered_keys,from_keys

def pack_numbers(v,width):
    word=0
    for i,x in enumerate(v):word|=int(x)<<(i*width)
    return word.to_bytes((len(v)*width+7)//8,'little')

def unpack_numbers(data,width,n):
    word=int.from_bytes(data,'little');mask=(1<<width)-1
    return np.array([(word>>(i*width))&mask for i in range(n)],np.uint64)

def encode(w,b=32,numeric=False):
    raw=np.ascontiguousarray(w).view(np.uint16);rows,cols=raw.shape
    assert cols%b==0 and np.isfinite(w).all()
    records=bytearray();offsets=[]
    for row in raw:
        offsets.append(len(records))
        for chunk in row.reshape(-1,b):
            if numeric:
                v=np.rint(chunk.view(np.float16).astype(np.float64)*2**24).astype(np.int64)
                minimum=int(v.min());base=int(chunk[int(np.argmin(v))])
                dif=(v-minimum).astype(np.uint64);combined=int(np.bitwise_or.reduce(dif))
                shift=(combined&-combined).bit_length()-1 if combined else 0
                q=dif>>shift;width=int(q.max()).bit_length()
                payload=struct.pack('<HB',base,shift)+pack_numbers(q,width)
                raw_mode=np.any(chunk==32768) or len(payload)>=b*2
            else:
                key=ordered_keys(chunk).astype(np.uint32);base=int(key.min());q=key-base
                width=int(q.max()).bit_length();payload=struct.pack('<H',base)+pack_numbers(q,width)
                raw_mode=len(payload)>=b*2
            if raw_mode:records.append(255);records.extend(chunk.astype('<u2').tobytes())
            else:records.append(width);records.extend(payload)
    offsets.append(len(records))
    return struct.pack('<4sIII',b'NCG1' if numeric else b'KCG1',rows,cols,b)+np.array(offsets,'<u8').tobytes()+records

def decode(data):
    magic,rows,cols,b=struct.unpack_from('<4sIII',data);numeric=magic==b'NCG1'
    assert magic in (b'NCG1',b'KCG1')
    offsets=np.frombuffer(data,'<u8',count=rows+1,offset=16)
    origin=16+8*(rows+1);out=np.empty((rows,cols),np.uint16)
    for row in range(rows):
        p=origin+int(offsets[row])
        for start in range(0,cols,b):
            width=data[p];p+=1
            if width==255:
                out[row,start:start+b]=np.frombuffer(data,'<u2',count=b,offset=p);p+=b*2;continue
            base=struct.unpack_from('<H',data,p)[0];p+=2
            if numeric:shift=data[p];p+=1
            size=(b*width+7)//8;q=unpack_numbers(data[p:p+size],width,b);p+=size
            if numeric:
                basenum=np.array([base],np.uint16).view(np.float16).astype(np.float64)[0]
                values=basenum+q.astype(np.float64)*2.**(shift-24)
                decoded=values.astype(np.float16).view(np.uint16);decoded[q==0]=base
            else:decoded=from_keys((base+q).astype(np.uint16))
            out[row,start:start+b]=decoded
        assert p==origin+int(offsets[row+1])
    assert origin+int(offsets[-1])==len(data)
    return out

def test_streams(weights,permutations):
    rows=[];down=weights['ffn_down'];rng=np.random.default_rng(91)
    fixtures=[('original',down[[0,67,1024,4095]]),
              ('reordered_full_clustering',down[[0,67,1024,4095]][:,permutations['balanced_two_means_all4096']]),
              ('numerically_sorted_control',np.sort(down[[0,67,1024,4095]],axis=1)),
              ('constant_groups',np.repeat(np.array([[0.,-.02,.03,1.]],np.float16),32,axis=1)),
              ('signed_zero_and_extremes',np.tile(np.array([0,32768,1,32769,31743,64511,15360,48128],np.uint16),16).reshape(1,-1).view(np.float16))]
    for name,w in fixtures:
        for b in (16,32,64,128):
            if w.shape[1]%b:continue
            metrics=group_metrics(w,(b,))[0]
            for numeric in (False,True):
                encoded=encode(w,b,numeric);restored=decode(encoded)
                assert np.array_equal(restored,w.view(np.uint16)),(name,b,numeric)
                expected=metrics['numeric_base_bytes' if numeric else 'code_base_bytes']
                assert len(encoded)==expected,(name,b,numeric,len(encoded),expected)
                rows.append({'fixture':name,'block':b,'numeric':numeric,'encoded_bytes':len(encoded),
                             'size_formula_exact':True,'restored_weight_bits_exact':True})
    return rows

def mini_control():
    path=Path.home()/'.cache/huggingface/hub/models--sentence-transformers--all-MiniLM-L6-v2/blobs/53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db'
    t=safetensors.numpy.load_file(str(path));prefix='encoder.layer.0.'
    up=t[prefix+'intermediate.dense.weight'].astype(np.float16)
    down=t[prefix+'output.dense.weight'].astype(np.float16)
    bias=t[prefix+'intermediate.dense.bias'].astype(np.float16)
    outbias=t[prefix+'output.dense.bias'].astype(np.float16)
    candidates={'original':np.arange(down.shape[1]),
        'random_control':np.random.default_rng(1).permutation(down.shape[1]),
        'one_row_sort':np.argsort(down[0].astype(np.float32),kind='stable'),
        'energy_all':energy_order(down.T),
        'balanced_two_means_all':hierarchical_order(down.T.astype(np.float32),method='two_means'),
        'balanced_two_means_joint':hierarchical_order(np.concatenate([down.T,up],axis=1).astype(np.float32),method='two_means')}
    x=np.random.default_rng(15).normal(0,.1,(up.shape[1],8))
    def gelu(v):return .5*v*(1+erf(v/np.sqrt(2)))
    target=down.astype(np.float64)@gelu(up.astype(np.float64)@x+bias[:,None])+outbias[:,None]
    rows=[]
    for name,p in candidates.items():
        actual=down[:,p].astype(np.float64)@gelu(up[p].astype(np.float64)@x+bias[p,None])+outbias[:,None]
        assert np.allclose(actual,target,atol=1e-10,rtol=1e-10)
        rows.append({'name':name,'down':group_metrics(down[:,p]),'up_hidden_contiguous':group_metrics(up[p].T),
                     'max_abs_ffn_error':float(np.max(np.abs(actual-target)))})
    return {'source':'MiniLM FP32 safetensors rounded to FP16, layer 0; biases also permuted',
            'shapes':{'up':list(up.shape),'down':list(down.shape)},'candidates':rows,
            'up_row_major_baseline':group_metrics(up),'inputs_validated':8}

def run():
    w=load_ffn(15);p=np.load(ROOT/'channel_group_permutations.npz')
    report={'stream_roundtrips':test_streams(w,p),'MiniLM_control':mini_control()}
    (OUT/'channel_group_search_validation.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print('Stream checks',len(report['stream_roundtrips']),flush=True)
    for r in report['MiniLM_control']['candidates']:
        m=next(x for x in r['down'] if x['block']==32)
        print('MINILM',r['name'],'numeric_bpw',m['numeric_base_bpw'],'code_bpw',m['code_base_bpw'],
              'range',m['mean_group_range_divided_by_row_std'],'ffn_error',r['max_abs_ffn_error'],flush=True)

if __name__=='__main__':run()
