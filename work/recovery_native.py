"""Export learned FP16 adapters and test them through native llama.cpp LoRA."""
import json,os,time,subprocess,hashlib
from pathlib import Path
import numpy as np,gguf
from speculative_full_model import ROOT,OUT,MODEL,EXE,request,free_port
from domain_quantization_pilot import Server
from domain_prompt_check import prompt
from domain_sensitive_experiment import correct_answer

class AdapterServer(Server):
    def __init__(self,model,tag,adapter=None):super().__init__(model,tag);self.adapter=adapter
    def __enter__(self):
        self.port=free_port();self.logpath=ROOT/f'domain_server_{self.tag}.log';self.log=self.logpath.open('wb')
        env=os.environ.copy();backend=EXE.parent/'cuda_v12';env['GGML_BACKEND_PATH']=str(backend/'ggml-cuda.dll');env['PATH']=str(backend)+';'+env['PATH']
        args=[str(EXE),'--model',str(self.model),'--host','127.0.0.1','--port',str(self.port),'--gpu-layers','99',
              '--threads','8','--threads-batch','8','--ctx-size','1024','--parallel','1','--batch-size','256','--ubatch-size','128','--no-warmup']
        if self.adapter:args+=['--lora',str(self.adapter)]
        self.proc=subprocess.Popen(args,env=env,stdout=self.log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
        try:
            deadline=time.monotonic()+120
            while time.monotonic()<deadline:
                if self.proc.poll() is not None:raise RuntimeError(self.logpath.read_text(errors='replace')[-3000:])
                try:
                    if request(self.port,'/health',timeout=1).get('status')=='ok':return self
                except (OSError,TimeoutError):pass
                time.sleep(.25)
            raise TimeoutError('Owned adapter server did not become ready')
        except BaseException:self.__exit__(None,None,None);raise

def export_adapter(npz_path,output_name='recovery_adapter_r8.gguf'):
    data=np.load(npz_path);meta=json.loads(data['metadata_json'].tobytes());path=OUT/output_name
    writer=gguf.GGUFWriter(path,'llama');writer.add_type(gguf.GGUFType.ADAPTER)
    writer.add_string('adapter.type','lora');writer.add_float32('adapter.lora.alpha',float(meta['alpha']))
    writer.add_name(meta['base']+'_code_math_recovery_rank8')
    writer.add_string('recovery.base_profile',meta['base']);writer.add_uint32('recovery.training_step',meta['step'])
    for name,key in sorted(meta['names'].items()):
        writer.add_tensor(name+'.lora_a',np.ascontiguousarray(data[key+'_A']))
        writer.add_tensor(name+'.lora_b',np.ascontiguousarray(data[key+'_B']))
    writer.write_header_to_file();writer.write_kv_data_to_file();writer.write_tensors_to_file();writer.close()
    check=gguf.GGUFReader(path)
    for t in check.tensors:
        base,suffix=t.name.rsplit('.',1);key=meta['names'][base]+('_A' if suffix=='lora_a' else '_B')
        assert np.array_equal(t.data,data[key])
    assert len(check.tensors)==160
    return path,meta

def evaluation(model,tag,data,adapter=None):
    answers=[];start=time.perf_counter()
    with AdapterServer(model,tag,adapter) as server:
        for q in data:
            tokens=request(server.port,'/tokenize',{'content':prompt(q),'add_special':False,'parse_special':True})['tokens']
            assert tokens[0]==128000 and tokens[1]!=128000
            r=request(server.port,'/completion',{'prompt':tokens,'n_predict':48,'temperature':0,'seed':619,'cache_prompt':False,'stream':False},timeout=120)
            assert r['tokens_evaluated']==len(tokens)
            text=r['content'].strip();answers.append(dict(id=q['id'],domain=q['domain'],cohort=q['cohort'],response=text,correct=correct_answer(q,text),timings=r.get('timings',{})))
            if len(answers)%32==0:print('RECOVERY_NATIVE_EVAL',tag,len(answers),flush=True)
    summary={c:{d:dict(correct=sum(x['correct'] for x in answers if x['cohort']==c and x['domain']==d),n=sum(x['cohort']==c and x['domain']==d for x in answers)) for d in ['programming','arithmetic','general_knowledge']} for c in sorted({q['cohort'] for q in data})}
    return dict(tag=tag,answers=answers,summary=summary,owned_server_stopped=True,elapsed_s=time.perf_counter()-start)

def run():
    training=json.loads((OUT/'recovery_training.json').read_text());assert training['status']=='completed'
    assert training['selected_adapter'],'No adapter improved the predeclared dev criterion'
    if Path(training['selected_adapter']).exists():
        adapter,meta=export_adapter(training['selected_adapter'])
    else:
        # Delivered experiments include the portable GGUF adapter, not every training checkpoint.
        adapter=OUT/'recovery_adapter_r8.gguf';assert adapter.exists()
        reader=gguf.GGUFReader(adapter)
        alpha=float(reader.fields['adapter.lora.alpha'].contents())
        step=int(reader.fields['recovery.training_step'].contents())
        meta=dict(rank=int(alpha),alpha=alpha,scaling=1.,base='protected30',step=step,
            validation_answer_nll=training['selected_dev_nll'],loaded_from_portable_gguf=True)
    data=[]
    for q in json.loads((OUT/'recovery_dataset.json').read_text())['questions']:
        if q['split'] in ['dev','test']:data.append(dict(q,cohort='development' if q['split']=='dev' else 'fresh_test'))
    data += [dict(q,cohort='previous_heldout') for q in json.loads((OUT/'group_quant_questions.json').read_text()) if q['split']=='heldout']
    path=OUT/'recovery_quality.json';result=json.loads(path.read_text()) if path.exists() else dict(status='running',profiles={},selection=meta,
        policy='Original protected questions must remain correct; improvements elsewhere do not erase regressions. Fresh test and old heldout are not used for adapter selection.')
    base=ROOT/'recovery_base_protected30.gguf'
    if not base.exists():base=ROOT/'group_mixed_trial.gguf'
    for name,model,lora in [('original',MODEL,None),('mixed30',base,None),('recovered',base,adapter)]:
        if name not in result['profiles']:
            result['profiles'][name]=evaluation(model,'recovery_'+name,data,lora);path.write_text(json.dumps(result,indent=2))
        print('RECOVERY_NATIVE_COMPLETE',name,result['profiles'][name]['summary'],flush=True)
    ref={r['id']:r for r in result['profiles']['original']['answers']}
    for name,e in result['profiles'].items():
        e['paired']={cohort:{domain:dict(lost=sum(ref[x['id']]['correct'] and not x['correct'] for x in e['answers'] if x['cohort']==cohort and x['domain']==domain),gained=sum(not ref[x['id']]['correct'] and x['correct'] for x in e['answers'] if x['cohort']==cohort and x['domain']==domain)) for domain in ['programming','arithmetic','general_knowledge']} for cohort in e['summary']}
    recovered=result['profiles']['recovered'];original=result['profiles']['original']
    protected_cohorts=['fresh_test','previous_heldout'];protected_domains=['programming','arithmetic']
    aggregate=all(recovered['summary'][c][d]['correct']>=original['summary'][c][d]['correct'] for c in protected_cohorts for d in protected_domains)
    zero_lost=all(recovered['paired'][c][d]['lost']==0 for c in protected_cohorts for d in protected_domains)
    facts_drop=(original['summary']['previous_heldout']['general_knowledge']['correct']-recovered['summary']['previous_heldout']['general_knowledge']['correct'])/32
    result['recovery_assessment']=dict(aggregate_protected_accuracy_restored_on_both_sets=aggregate,zero_protected_regressions_on_both_sets=zero_lost,
        general_knowledge_accuracy_drop=facts_drop,general_knowledge_within_previous_25pp_budget=facts_drop<=.25,
        strict_pass=zero_lost and facts_drop<=.25,scope='These fixed short-answer tests only; not a certification of an entire knowledge domain.')
    result['status']='completed';path.write_text(json.dumps(result,indent=2));print('RECOVERY_ALL_EVALUATED',flush=True)

if __name__=='__main__':run()
