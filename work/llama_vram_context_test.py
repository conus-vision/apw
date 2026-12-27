"""Additional bounded-cache check with a larger KV allocation and prefill."""
import json,os
from llama_vram_test import run
from speculative_full_model import OUT
from vram_tokenizer import tokenizer,chat_prompt

os.environ['GGML_CUDA_GRAPH_CACHE_LIMIT']='4'
tok=tokenizer();task='Review this requirement and write Python code:\n'+('The input is a list of integers. Preserve the input order.\n'*16)+'Return the unique positive values.'
ids=tok.encode(chat_prompt(task),add_special_tokens=False).ids
assert 128<len(ids)<=256,len(ids)
for mode in ['original','native']:
 cfg=json.loads((OUT/f'llama_vram_config_bounded_{mode}.json').read_text())
 cfg.update(context=4096,new_tokens=128,requests=[dict(id='context4096',profile=0,tokens=ids)])
 path=OUT/f'llama_vram_context4096_{mode}.json';path.write_text(json.dumps(cfg))
 run(mode,config=path,tag='context4096_'+mode)
