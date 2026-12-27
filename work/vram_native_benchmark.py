"""Practical baseline: installed llama.cpp, original Q4, all weights in CUDA."""
import json,time,subprocess,os,statistics
from recovery_native import AdapterServer
from speculative_full_model import ROOT,OUT,MODEL,EXE,free_port,request
from vram_benchmark import TASKS
from vram_tokenizer import tokenizer,chat_prompt
from vram_windows_memory import query

class Native(AdapterServer):
 def __enter__(self):
  self.port=free_port();self.logpath=ROOT/'vram_native_server.log';self.log=self.logpath.open('wb')
  backend=EXE.parent/'cuda_v12';env=os.environ.copy();env['GGML_BACKEND_PATH']=str(backend/'ggml-cuda.dll');env['PATH']=str(backend)+';'+env['PATH']
  self.args=[str(EXE),'--model',str(self.model),'--host','127.0.0.1','--port',str(self.port),'--gpu-layers','99','--threads','8','--threads-batch','8',
   '--ctx-size','512','--parallel','1','--batch-size','256','--ubatch-size','128','--cache-type-k','f32','--cache-type-v','f32','--flash-attn','off',
   '--override-tensor','token_embd.weight=CUDA0','--no-warmup','--verbose']
  self.proc=subprocess.Popen(self.args,env=env,stdout=self.log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
  try:
   deadline=time.monotonic()+120
   while time.monotonic()<deadline:
    if self.proc.poll() is not None:raise RuntimeError(self.logpath.read_text(errors='replace')[-3000:])
    try:
     if request(self.port,'/health',timeout=1).get('status')=='ok':return self
    except (OSError,TimeoutError):pass
    time.sleep(.25)
   raise TimeoutError('Native baseline startup')
  except BaseException:self.__exit__(None,None,None);raise

def run():
 tok=tokenizer();runs=[]
 with Native(MODEL,'vram_native') as server:
  request(server.port,'/completion',{'prompt':[128000,2028,374,264],'n_predict':4,'temperature':0,'cache_prompt':False,'ignore_eos':True})
  for trial in range(2):
   for domain in (['programming','arithmetic'] if trial==0 else ['arithmetic','programming']):
    ids=tok.encode(chat_prompt(TASKS[domain]),add_special_tokens=False).ids
    stamp=time.perf_counter();r=request(server.port,'/completion',{'prompt':ids,'n_predict':24,'temperature':0,'seed':619,'cache_prompt':False,'ignore_eos':True},timeout=120)
    elapsed=time.perf_counter()-stamp;assert r['tokens_evaluated']==len(ids)
    timings=r['timings'];assert timings['predicted_n']==24,timings
    memory=query(server.proc.pid)
    runs.append(dict(trial=trial,domain=domain,timings=timings,text=r['content'],wall_s=elapsed,memory=memory));print('NATIVE_BENCH',domain,timings['predicted_per_second'],memory.get('dedicated_bytes'),flush=True)
  log=server.logpath.read_text(errors='replace');evidence=[s for s in log.splitlines() if any(x in s for x in ['offloaded','model buffer size','KV buffer size','compute buffer size','token_embd.weight'])]
  assert any('offloaded 33/33' in s for s in evidence),'Full layer GPU placement not confirmed'
  assert any('CUDA0 model buffer' in s for s in evidence),'CUDA weights buffer not confirmed'
  result=dict(status='completed',configuration=server.args,runs=runs,median_decode_tps=statistics.median(r['timings']['predicted_per_second'] for r in runs),
   peak_dedicated_bytes=max((r['memory']['dedicated_bytes'] for r in runs if r['memory']['status']=='ok'),default=None),peak_shared_bytes=max((r['memory']['shared_bytes'] for r in runs if r['memory']['status']=='ok'),default=None),evidence=evidence,
   scope='Installed optimized runtime, all layers and token embedding requested on CUDA; context 512, FP32 K/V like the prototype, no flash attention. Prefill is batched in native runtime and serial in prototype.')
 (OUT/'vram_native_baseline.json').write_text(json.dumps(result,indent=2));print('NATIVE_BENCH_COMPLETE',result['median_decode_tps'],result['peak_dedicated_bytes'],flush=True)

if __name__=='__main__':run()
