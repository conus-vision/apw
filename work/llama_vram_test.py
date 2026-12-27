"""Launch the compiled llama.cpp runner with fixed local profiles."""
import argparse,json,os,subprocess,time
from pathlib import Path
from speculative_full_model import ROOT,OUT,MODEL
from vram_tokenizer import tokenizer,chat_prompt
TASKS={'programming':'Write a Python function that returns the sum of the squares of a list of numbers. Explain how it works.',
       'arithmetic':'Explain how to calculate 15 percent of 240, then show a second example with different numbers.'}

def environment(mode):
 env=os.environ.copy();cuda=Path('C:/AI/qwen38-local/tools/cuda-13.2');binpath=ROOT/'llama-vram-build/bin'
 paths=[str(binpath),str(cuda/'bin'),str(cuda/'bin/x64'),str(Path.home()/'AppData/Local/Programs/Ollama/lib/ollama/cuda_v12')]
 env['PATH']=';'.join(paths)+';'+env['PATH'];env.pop('GGML_BACKEND_PATH',None)
 for k in ['GGML_CUDA_VRAM_DIR','GGML_CUDA_VRAM_FP16']:env.pop(k,None)
 if mode!='original':env['GGML_CUDA_VRAM_DIR']=str(Path(env.get('APW_ASSET_WORK',str(ROOT)))/('llama_vram_'+mode))
 return env

def run(mode='native',tokens=64,trials=2,fp16=False,config=None,tag=None):
 tok=tokenizer();requests=[]
 for trial in range(trials):
  for i,d in enumerate(['programming','arithmetic'] if trial%2==0 else ['arithmetic','programming']):requests.append(dict(id=f'{trial}_{d}',profile=int(d=='arithmetic'),tokens=tok.encode(chat_prompt(TASKS[d]),add_special_tokens=False).ids))
 profiles=Path(os.environ.get('APW_PROFILE_DIR',str(OUT)))
 cfg=dict(model=str(MODEL),context=512,new_tokens=tokens,stop_eos=False,adapters=[] if mode=='original' else [str(profiles/'recovery_adapter_r8.gguf'),str(profiles/'expert_adapter_r8.gguf')],requests=requests)
 if config:
  cfg=json.loads(Path(config).read_text())
  def relocate(v):
   if isinstance(v,dict):return {k:relocate(x) for k,x in v.items()}
   if isinstance(v,list):return [relocate(x) for x in v]
   if isinstance(v,str) and v=='${APW_MODEL}':return str(MODEL)
   if isinstance(v,str) and v.startswith('${APW_WORK}/'):return str(Path(os.environ.get('APW_ASSET_WORK',str(ROOT)))/v[12:])
   if isinstance(v,str) and v.startswith('${APW_PROFILES}/'):return str(profiles/v[16:])
   if isinstance(v,str) and v.startswith('${APW_ROOT}/'):return str(ROOT.parent/v[12:])
   return v
  cfg=relocate(cfg)
 tag=tag or (mode+('_fp16' if fp16 else ''));cpath=OUT/f'llama_vram_config_{tag}.json';result=OUT/f'llama_vram_run_{tag}.json';cpath.write_text(json.dumps(cfg,indent=2))
 env=environment(mode)
 if fp16:env['GGML_CUDA_VRAM_FP16']='1'
 with (ROOT/f'llama_vram_run_{tag}.log').open('wb') as log:
  p=subprocess.run([str(ROOT/'llama-vram-build/bin/llama-vram-runner.exe'),str(cpath),str(result)],env=env,stdout=log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
 if p.returncode:raise RuntimeError(f'Runner failed {p.returncode}: '+(ROOT/f'llama_vram_run_{tag}.log').read_text(errors='replace')[-3500:])
 r=json.loads(result.read_text());print('LLAMA_VRAM_COMPLETE',tag,[(x['id'],x['tokens_per_second'],x['memory']['local_used'],x['text'][:45]) for x in r['runs']],flush=True)
 return r

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--mode',default='native');p.add_argument('--tokens',type=int,default=64);p.add_argument('--trials',type=int,default=2);p.add_argument('--fp16',action='store_true');p.add_argument('--config');p.add_argument('--tag');a=p.parse_args();run(a.mode,a.tokens,a.trials,a.fp16,a.config,a.tag)
