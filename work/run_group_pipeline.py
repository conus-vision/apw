"""Run dependent stages; quality and size trials are independent after allocation."""
import subprocess,sys,time
from concurrent.futures import ThreadPoolExecutor
from speculative_full_model import ROOT,OUT

def stage(name):
    print('STAGE_START',name,flush=True)
    with (ROOT/(name+'.log')).open('ab') as log:
        subprocess.run([sys.executable,'-X','utf8',str(ROOT/name)],check=True,creationflags=subprocess.CREATE_NO_WINDOW,stdout=log,stderr=subprocess.STDOUT)
    print('STAGE_COMPLETE',name,flush=True)

if __name__=='__main__':
    while not (OUT/'group_sensitivity_manifest.json').exists():time.sleep(1)
    if '--resume' not in sys.argv:
        stage('group_lossless_benchmark.py')
        stage('group_mixed_plan.py')
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures=[pool.submit(stage,n) for n in ['group_mixed_experiment.py','group_mixed_measure.py']]
        for f in futures:f.result()
    print('GROUP_PIPELINE_COMPLETE',flush=True)
