"""Functional exactness tests for the nonlocal coefficient format."""
import json
import numpy as np
from mixed_weight_rules import analyze_blocks,encode_payload,decode_payload,MODES
from remote_coefficient_codec import transcode,coefficient_candidates,decode_coefficients,process

def run():
    rng=np.random.default_rng(123)
    raw=np.r_[np.zeros(256,np.float16),np.arange(256,dtype=np.float16),
              rng.normal(0,.03,256).astype(np.float16),
              (rng.integers(0,16,256)*.001234-.007777).astype(np.float16)].view(np.uint16).reshape(-1,32)
    candidates=analyze_blocks(raw);checked={}
    for mode,c in candidates.items():
        valid=c['cost']<10**12;tags=np.zeros(len(raw),np.uint8)
        tags[valid]=(mode<<4)|c['width'][valid]
        payload=encode_payload(raw,tags,candidates,32)
        stripped,pairs=transcode(payload,32,len(raw))
        stream,stats=coefficient_candidates(pairs)
        restored_pairs=np.frombuffer(decode_coefficients(stream),'<u4').reshape(-1,2)
        rebuilt,count=transcode(stripped,32,len(raw),restored_pairs)
        assert count==len(pairs) and rebuilt==payload
        assert np.array_equal(decode_payload(rebuilt,32,len(raw)),raw)
        checked[MODES[mode]]=int(valid.sum())
    for pairs in [np.empty((0,2),np.uint32),np.zeros((32,2),np.uint32),
                  np.tile(np.array([[1,2],[3,4]],np.uint32),(128,1)),
                  rng.integers(0,2**32,(200,2),dtype=np.uint32)]:
        data,_=coefficient_candidates(pairs)
        assert decode_coefficients(data)==pairs.astype('<u4').tobytes()
    fixtures=[process(np.zeros((8,32),np.float16)),process(raw.view(np.float16))]
    result={'forced_modes':checked,'coefficient_fixtures':4,'whole_file_fixtures':len(fixtures),'passed':True}
    print(result)
    from pathlib import Path
    (Path(__file__).resolve().parent.parent/'outputs'/'remote_codec_validation.json').write_text(json.dumps(result,indent=2))

if __name__=='__main__':run()
