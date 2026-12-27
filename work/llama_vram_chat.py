"""Sequential task profiles in one real llama.cpp CUDA process (Windows/RTX 4090)."""
import argparse,json,os,re,subprocess,sys
from pathlib import Path
from speculative_full_model import ROOT,OUT,MODEL
from llama_vram_test import environment
from llama_vram_integrity import verify_source,verify_packets
from vram_tokenizer import tokenizer,chat_prompt

PROFILES={'programming':0,'arithmetic':1,'base':2}

def choose(task,requested):
 if requested!='auto':return requested
 if re.search(r'python|javascript|typescript|\bcode\b|program|def |class |\u043a\u043e\u0434|\u043f\u0440\u043e\u0433\u0440\u0430\u043c|\u0444\u0443\u043d\u043a\u0446',task,re.I):return 'programming'
 if re.search(r'calculat|solve|percent|math|equation|\d\s*[+*/=]|\u043c\u0430\u0442\u0435\u043c|\u043f\u0440\u043e\u0446\u0435\u043d\u0442|\u0432\u044b\u0447\u0438\u0441\u043b|\u0440\u0435\u0448\u0438',task,re.I):return 'arithmetic'
 return 'base'

def main():
 p=argparse.ArgumentParser(description=__doc__)
 g=p.add_mutually_exclusive_group(required=True)
 g.add_argument('--task');g.add_argument('--tasks-json',type=Path,help='JSON list of {task, profile} entries')
 p.add_argument('--profile',choices=['auto',*PROFILES],default='auto')
 p.add_argument('--codec',choices=['packed','ans16384'],default='packed')
 p.add_argument('--tokens',type=int,default=128)
 p.add_argument('--context',type=int,default=512)
 p.add_argument('--graph-cache',type=int,choices=range(1,65),default=1)
 p.add_argument('--compute-mode',choices=['fast','exact'],default='fast',help='Fast Q8 activations, or packed arithmetic matching the expanded F16 reference')
 p.add_argument('--fp16',action='store_true',help='Slower FP16 reference arithmetic')
 a=p.parse_args()
 if a.tokens<1 or a.context<32:p.error('tokens/context must be positive')
 mode='native' if a.codec=='packed' else a.codec
 verify_source();verify_packets(mode)
 tasks=json.loads(a.tasks_json.read_text(encoding='utf8')) if a.tasks_json else [dict(task=a.task,profile=a.profile)]
 if not isinstance(tasks,list) or not tasks:p.error('Provide a nonempty task list')
 tok=tokenizer();requests=[];profiles=[]
 for i,item in enumerate(tasks):
  task=item['task'];requested=item.get('profile',a.profile)
  if requested not in ['auto',*PROFILES]:p.error('Invalid task profile')
  profile=choose(task,requested);ids=tok.encode(chat_prompt(task),add_special_tokens=False).ids
  if len(ids)+a.tokens>a.context:p.error('A request exceeds context; increase --context')
  requests.append(dict(id=str(i),profile=PROFILES[profile],tokens=ids));profiles.append(profile)
 profiles_dir=Path(os.environ.get('APW_PROFILE_DIR',str(OUT)))
 cfg=dict(model=str(MODEL),context=a.context,batch=max(256,max(len(r['tokens']) for r in requests)),ubatch=128,new_tokens=a.tokens,stop_eos=True,warm_tokens=32,
          adapters=[str(profiles_dir/'recovery_adapter_r8.gguf'),str(profiles_dir/'expert_adapter_r8.gguf')],requests=requests)
 config=OUT/'llama_vram_chat_config.json';result=OUT/'llama_vram_chat_result.json';log=ROOT/'llama_vram_chat.log'
 config.write_text(json.dumps(cfg,indent=2));env=environment(mode);env['GGML_CUDA_GRAPH_CACHE_LIMIT']=str(a.graph_cache)
 env['GGML_CUDA_VRAM_PREFILL']='stock';env['GGML_CUDA_VRAM_DECODE']='stock-warp' if a.compute_mode=='exact' else 'q8'
 if a.fp16:env['GGML_CUDA_VRAM_FP16']='1'
 with log.open('wb') as f:
  r=subprocess.run([str(ROOT/'llama-vram-build/bin/llama-vram-runner.exe'),str(config),str(result)],env=env,stdout=f,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
 if r.returncode:raise RuntimeError(log.read_text(errors='replace')[-4000:])
 for profile,row in zip(profiles,json.loads(result.read_text())['runs']):
  print(f'[{profile}] {row["text"]}\n{row["tokens_per_second"]:.1f} token/s; {row["memory"]["local_used"]/1e9:.3f} GB VRAM\n')
 print('Measurements:',result)

if __name__=='__main__':main()
