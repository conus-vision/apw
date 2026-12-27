import json,time
from speculative_full_model import OUT
from vram_pipeline import launch

if __name__=='__main__':
 while True:
  path=OUT/'vram_runs/mixed_ans_fp16256.json'
  if path.exists() and json.loads(path.read_text()).get('status')=='completed':break
  time.sleep(3)
 launch('vram_graph_test.py')
 for mode,cache,mib in [('original','none',0),('mixed_native','none',0),('mixed_ans','none',0),('mixed_ans_4k','none',0),('mixed_ans','native',256)]:
  path=OUT/'vram_runs'/f'{mode}_{cache}{mib}_graph.json'
  if path.exists() and json.loads(path.read_text()).get('status')=='completed':continue
  launch('vram_benchmark.py',['--mode',mode,'--cache',cache,'--mib',str(mib),'--graph'])
