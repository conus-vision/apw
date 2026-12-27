"""Real full-model prompt-lookup speculative decoding, separate from custom codec.

Starts two owned localhost llama.cpp servers, uses the existing local GGUF,
and stops only those processes in finally. No model downloads or settings edits.
"""
import json,subprocess,time,urllib.request,urllib.error,socket,os,argparse
from pathlib import Path

ROOT=Path(__file__).resolve().parent
OUT=ROOT.parent/'outputs'
EXE=Path.home()/'AppData/Local/Programs/Ollama/lib/ollama/llama-server.exe'
MODEL=Path(os.environ.get('APW_MODEL',str(Path.home()/'.ollama/models/blobs/sha256-667b0c1932bc6ffc593ed1d03f895bf2dc8dc6df21db3042284a6f4416b06a29')))

def request(port,path,body=None,timeout=60):
    data=None if body is None else json.dumps(body).encode()
    req=urllib.request.Request(f'http://127.0.0.1:{port}{path}',data=data,
                               headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(req,timeout=timeout) as r:return json.load(r)

def free_port():
    with socket.socket() as s:
        s.bind(('127.0.0.1',0));return s.getsockname()[1]

def run(gpu_layers=4,tag='hybrid4'):
    processes=[];logs=[];servers={};samples=[]
    env=os.environ.copy()
    backend=EXE.parent/'cuda_v12'/'ggml-cuda.dll'
    env['GGML_BACKEND_PATH']=str(backend)
    env['PATH']=str(backend.parent)+';'+env['PATH']
    device_check=subprocess.run([str(EXE),'--list-devices'],env=env,capture_output=True,text=True,
                                timeout=30,creationflags=subprocess.CREATE_NO_WINDOW)
    if 'CUDA0' not in device_check.stdout+device_check.stderr:
        raise RuntimeError('CUDA backend unavailable: '+device_check.stdout+device_check.stderr)
    report={'date':'2026-12-27','model':'local Llama 3.1 8B Q4_K_M','runtime':str(EXE),
            'gpu_layers_requested':gpu_layers,'backend_check':device_check.stdout+device_check.stderr,
            'backend_library':str(backend),'cpu_threads':8,'context':1024,
            'speculative_method':'ngram-simple prompt lookup, N=4, M=8; no separate neural draft model',
            'important':'Unmodified full-model llama.cpp runtime; custom delta codec is NOT integrated.',
            'samples':samples}
    def save(): (OUT/f'full_model_speculation_{tag}_results.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    try:
        for mode in ('none','ngram-simple'):
            port=free_port();logpath=ROOT/f'spec_server_{tag}_{mode}.log'
            log=logpath.open('wb');logs.append(log)
            args=[str(EXE),'--model',str(MODEL),'--host','127.0.0.1','--port',str(port),
                  '--gpu-layers',str(gpu_layers),'--threads','8','--threads-batch','8','--ctx-size','1024',
                  '--parallel','1','--batch-size','256','--ubatch-size','128',
                  '--spec-type',mode,'--spec-ngram-simple-size-n','4','--spec-ngram-simple-size-m','8',
                  '--spec-ngram-simple-min-hits','1','--no-warmup','--verbose']
            proc=subprocess.Popen(args,env=env,stdout=log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
            processes.append(proc);servers[mode]=port
            print('Starting owned test server',mode,'PID',proc.pid,flush=True)
            deadline=time.monotonic()+60
            while True:
                if proc.poll() is not None:
                    raise RuntimeError(f'{mode} exited {proc.returncode}: '+logpath.read_text(errors='replace')[-3000:])
                try:
                    health=request(port,'/health',timeout=1)
                    if health.get('status')=='ok':break
                except (urllib.error.URLError,TimeoutError):pass
                if time.monotonic()>deadline:raise TimeoutError(f'{mode} did not become ready')
                time.sleep(.25)
            request(port,'/completion',{'prompt':'The answer to two plus two is','n_predict':4,'temperature':0,'seed':20261227,'cache_prompt':False})
            logtext=logpath.read_text(errors='replace')
            evidence=[line for line in logtext.splitlines() if any(word in line.lower() for word in ['offload','cuda0','cuda_host','cuda buffer','cuda compute'])]
            report.setdefault('backend_log_evidence',{})[mode]=evidence
            if 'no usable GPU found' in logtext or not any('offloaded' in line for line in evidence):
                raise RuntimeError('Actual CUDA layer offload not confirmed in log')
            print('Ready and warmed:',mode,flush=True)
        prompts={
            'repetitive_positive_control':('Continue the repeating sequence without explanation.\n'+
                'alpha beta gamma delta epsilon zeta eta theta.\n'*12+'alpha beta gamma'),
            'ordinary_explanation':('<|start_header_id|>user<|end_header_id|>\n\n'
                'Explain why a computer can have enough system RAM but still run out of GPU memory. '
                'Use clear English and give a practical example.<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n')
        }
        for trial in range(3):
            for case,prompt in prompts.items():
                order=['none','ngram-simple'] if trial%2==0 else ['ngram-simple','none']
                for mode in order:
                    body={'prompt':prompt,'n_predict':64,'temperature':0,'seed':20261227,
                          'cache_prompt':False,'stream':False,'ignore_eos':True}
                    start=time.perf_counter();response=request(servers[mode],'/completion',body,timeout=120)
                    row={'trial':trial,'case':case,'mode':mode,'wall_seconds':time.perf_counter()-start,
                         'content':response.get('content'),'timings':response.get('timings'),
                         'tokens_predicted':response.get('tokens_predicted'),'tokens_evaluated':response.get('tokens_evaluated'),
                         'stop_type':response.get('stop_type'),'generation_settings':response.get('generation_settings')}
                    samples.append(row);save()
                    print('SPEC',json.dumps({k:v for k,v in row.items() if k not in ('content','generation_settings')}),flush=True)
        report['paired_output_identical']={case:all(
            next(r['content'] for r in samples if r['case']==case and r['trial']==trial and r['mode']=='none')==
            next(r['content'] for r in samples if r['case']==case and r['trial']==trial and r['mode']=='ngram-simple')
            for trial in range(3)) for case in prompts}
        report['status']='completed';save()
    except Exception as e:
        report['status']='blocked_or_failed';report['error']=repr(e);save();print('SPEC ERROR',repr(e),flush=True)
    finally:
        for proc in processes:
            if proc.poll() is None:
                proc.terminate()
                try:proc.wait(timeout=10)
                except subprocess.TimeoutExpired:proc.kill();proc.wait(timeout=5)
        for log in logs:log.close()
        report['owned_servers_stopped']=all(p.poll() is not None for p in processes);save()
        print('Owned test servers stopped',flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--gpu-layers',type=int,default=4)
    parser.add_argument('--tag',default='hybrid4');args=parser.parse_args();run(args.gpu_layers,args.tag)
