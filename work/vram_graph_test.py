import json,time
from vram_graph_model import GraphModel
from speculative_full_model import OUT

r=json.loads((OUT/'recovery_tokens.json').read_text())['reference'][0];m=GraphModel('mixed_ans')
try:
 start=time.perf_counter();m.prepare('base');build=time.perf_counter()-start
 start=time.perf_counter();token=m.prompt(r['tokens'],'base');prefill=time.perf_counter()-start
 assert token==r['native_top'][0]['id'],(token,r['native_top'][0]['id'])
 start=time.perf_counter()
 for _ in range(8):token=m.step(token)
 result=dict(status='passed',first_token_match=True,build_s=build,prefill_s=prefill,decode_tps=8/(time.perf_counter()-start),memory=m.snapshot())
 assert result['memory']['weight_upload_bytes_since_ready']==0
 (OUT/'vram_graph_validation.json').write_text(json.dumps(result,indent=2));print('VRAM_GRAPH_TEST',result,flush=True)
finally:m.close()
