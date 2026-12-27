"""Exact transform and entropy roundtrips including rare symbols and edge data."""
import json
import numpy as np
from q4_combined_codec import TRANSFORMS,RANS_MODES,transform,untransform,model,serialize,decode
from search_channel_groups import OUT

def run():
    rng=np.random.default_rng(721)
    random=rng.integers(0,256,(256,144),dtype=np.uint8)
    # Keep FP16 metadata finite; leave all six-bit coefficients and codes random.
    random[:,:4]=np.array([0,60,0,60],np.uint8)
    fixtures=[np.zeros((256,144),np.uint8),random,random.copy()]
    fixtures[2][:,16:]=255
    checks=[]
    for raw in fixtures:
        for t in TRANSFORMS:
            assert np.array_equal(untransform(transform(raw,t),t,len(raw)),raw)
        models={m:model(raw,m)[0] for m in RANS_MODES}
        for m in RANS_MODES:
            _,r=serialize(raw,[m],models,chunk=64);assert r['bit_exact'];checks.append(m)
        _,r=serialize(raw,['raw+zstd3','context_sorted+zstd3']+RANS_MODES,models,chunk=64)
        assert r['bit_exact'];checks.append('adaptive')
    result={'passed':True,'transform_roundtrips':len(fixtures)*len(TRANSFORMS),'serialized_roundtrips':len(checks),'fixtures':len(fixtures)}
    (OUT/'q4_combination_validation.json').write_text(json.dumps(result,indent=2));print(result)

if __name__=='__main__':run()
