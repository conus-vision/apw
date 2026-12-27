"""Run GPU checks/measurements sequentially, one fresh process per configuration."""
import subprocess,sys,json
from speculative_full_model import ROOT,OUT

def launch(name,args=[]):
 tag=(name.replace('.py','')+'_'+'_'.join(args).replace('--','')).replace('/','_').replace('\\','_').replace(':','_')
 with (ROOT/(tag+'.log')).open('wb') as log:
  subprocess.run([sys.executable,'-X','utf8',str(ROOT/name),*args],check=True,creationflags=subprocess.CREATE_NO_WINDOW,stdout=log,stderr=subprocess.STDOUT)
 print('VRAM_PHASE_DONE',tag,flush=True)

if __name__=='__main__':
 launch('vram_pack.py',['mixed_ans_4k'])
 launch('vram_validate.py')
 for mode,cache,mib in [('original','none',0),('mixed_native','none',0),('mixed_ans','none',0),('mixed_ans_4k','none',0),('mixed_ans','native',256),('mixed_ans','fp16',256)]:
  path=OUT/'vram_runs'/f'{mode}_{cache}{mib}.json'
  if path.exists() and json.loads(path.read_text()).get('status')=='completed':continue
  launch('vram_benchmark.py',['--mode',mode,'--cache',cache,'--mib',str(mib)])
