"""Run GPU phases sequentially; leave CPU codec benchmarks until training ends."""
import json,time,subprocess,sys
from speculative_full_model import ROOT,OUT

if __name__=='__main__':
    while True:
        p=OUT/'expert_restoration.json'
        if p.exists() and json.loads(p.read_text()).get('render_completed'):break
        time.sleep(2)
    for name in ['expert_train.py','expert_native.py']:
        with (ROOT/(name+'.log')).open('wb') as log:
            subprocess.run([sys.executable,'-X','utf8',str(ROOT/name)],check=True,creationflags=subprocess.CREATE_NO_WINDOW,stdout=log,stderr=subprocess.STDOUT)
        print('EXPERT_PHASE_FINISHED',name,flush=True)
