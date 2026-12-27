"""Shape/causality edge cases and a positive inter-layer correlation control."""
import json
import numpy as np
import gguf
from search_channel_groups import MODEL,OUT
from q4_joint_codec import layout_encode,cross_encode,LAYOUTS

def run():
    reader=gguf.GGUFReader(MODEL)
    a=next(t for t in reader.tensors if t.name=='blk.4.ffn_gate.weight').data.reshape(-1,144)
    b=next(t for t in reader.tensors if t.name=='blk.4.ffn_up.weight').data.reshape(-1,144)
    fixtures=[a[:1].copy().reshape(1,1,1,144),np.array([[a[:2],b[:2]],[a[2:4],b[2:4]]])]
    checked=0
    for raw in fixtures:
        for transform in (0,1,2):
            for axes in LAYOUTS:
                _,r=layout_encode(raw,transform,axes,'zstd15');assert r['bit_exact'];checked+=1
        for mode in (0,1,2,3):
            _,r=cross_encode(raw,mode);assert r['bit_exact'];checked+=1
    positive=np.repeat(np.array([[a[:4096],b[:4096]]]),4,axis=0)
    _,independent=cross_encode(positive,0);_,dependent=cross_encode(positive,2)
    assert dependent['bytes']<independent['bytes']*.65
    result={'status':'passed','edge_roundtrips':checked,'synthetic_positive_control':{'source':'Two real tensors copied into four layers; explicitly synthetic, not a real model result.','shared_independent':independent,'previous_layer':dependent}}
    (OUT/'q4_joint_edge_tests.json').write_text(json.dumps(result,indent=2));print('JOINT_EDGE_PASS',checked,independent['bytes'],dependent['bytes'],flush=True)

if __name__=='__main__':run()
