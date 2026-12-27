"""Check transpose and fused quantized matrix-vector math independently."""
import json
import numpy as np
from vram_driver import GPU,I
from vram_pack import load,make_layout
from group_mixed_render import variant_arrays
from group_mixed_formats import values
from speculative_full_model import OUT

reader,layout,ids=load();t=next(t for t in reader.tensors if t.name in layout)
parts=[np.asarray(a[:2048]).copy() for a in variant_arrays(t)];rng=np.random.default_rng(118)
local=rng.integers(0,4,2048,dtype=np.uint8);raw,maps,ranks,spec,planes=make_layout(parts,local);g=GPU()
try:
 rp=g.upload(raw,'plane');mp=g.upload(maps,'map');ap=g.upload(ranks,'rank');sp=g.upload(spec,'spec');op=g.malloc(raw.nbytes,'native')
 g.launch('unplane',(16,1,4),256,rp,op,sp);got=g.read(op,(raw.nbytes,),np.uint8)
 expected=np.concatenate([parts[k][local==k].ravel() for k in range(4)]);assert np.array_equal(got,expected)
 w=np.empty((2048,256),np.float16)
 for k in range(4):w[local==k]=values(parts[k][local==k],k)
 w=w.reshape(128,4096);x=rng.normal(size=4096).astype(np.float16);xp=g.upload(x,'x');yp=g.malloc(128*4,'y')
 g.launch('gemv_native',16,256,op,mp,ap,sp,0,xp,yp,I(4096),I(128));actual=g.read(yp,(128,));ref=w.astype(np.float64)@x.astype(np.float64)
 err=float(np.max(np.abs(actual-ref)));assert np.allclose(actual,ref,atol=2e-5,rtol=2e-4),err
 result=dict(status='passed',unplane_exact=True,fused_max_abs_error=err);(OUT/'vram_fused_kernel_test.json').write_text(json.dumps(result,indent=2));print(result,flush=True)
finally:g.close()
