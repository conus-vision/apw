import json,os
from llama_vram_test import run
from speculative_full_model import OUT,MODEL
from domain_sensitive_experiment import correct_answer
os.environ['GGML_CUDA_GRAPH_CACHE_LIMIT']='1'
cfg=json.loads((OUT/'llama_vram_v2_quality_fast_config.json').read_text());cfg.update(model=str(MODEL),adapters=[])
p=OUT/'llama_vram_v2_quality_original_config.json';p.write_text(json.dumps(cfg));result=run('original',config=p,tag='v2_quality_original')
questions=json.loads((OUT/'expert_switch_dataset.json').read_text())['questions'];records=[]
for q,r in zip(questions,result['runs']):records.append(dict(id=q['id'],domain=q['domain'],correct=correct_answer(q,r['text'].strip()),response=r['text'].strip()))
summary={d:dict(n=64,correct=sum(r['correct'] for r in records if r['domain']==d)) for d in ['programming','arithmetic']}
(OUT/'llama_vram_v2_original_quality_summary.json').write_text(json.dumps(dict(summary=summary,records=records),indent=2));print('ORIGINAL_QUALITY',summary,flush=True)
