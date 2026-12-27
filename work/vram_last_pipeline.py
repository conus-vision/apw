import json,time
from speculative_full_model import OUT
from vram_pipeline import launch

if __name__=='__main__':
 while True:
  p=OUT/'vram_runs/mixed_ans_native256_graph.json'
  if p.exists() and json.loads(p.read_text()).get('status')=='completed':break
  time.sleep(3)
 launch('vram_profile_quality.py')
 launch('vram_native_benchmark.py')
 (OUT/'vram_completed.json').write_text(json.dumps(dict(status='completed')))
