"""Pilot task-sensitive mixed Q3/Q4/Q6 allocation, with disjoint held-out tasks."""
import json,re,math,gc
import numpy as np
import gguf
from domain_quantization_pilot import questions,prompt as choice_prompt,Server,request,MODEL,ROOT,OUT
from domain_prompt_check import prompt as free_prompt,normalize
from domain_native_quantize import quantize
from domain_quality_gate import assess_quality

DOMAINS=('programming','arithmetic','general_knowledge')


def correct_answer(q,text):
    answer=q['choices']['ABCD'.index(q['answer'])]
    if q['domain']=='arithmetic':
        numbers=re.findall(r'-?\d+(?:\.\d+)?',text)
        return bool(numbers) and float(numbers[-1])==float(answer)
    if q['domain']=='general_knowledge':
        value=text.strip().rstrip('.').lower();value=re.sub(r'\s*\([^)]*\)','',value)
        value=re.sub(r'^(the|a|an)\s+','',value);value=re.sub(r'\s+ocean$','',value)
        return normalize(value)==normalize(answer)
    text=re.sub(r'^```(?:python)?\s*','',text.strip());text=re.sub(r'\s*```$','',text)
    return normalize(text)==normalize(answer)


def evaluate(model,tag,data):
    rows=[]
    with Server(model,tag) as server:
        for q in data:
            common={'temperature':0,'seed':619,'cache_prompt':False,'stream':False}
            response=request(server.port,'/completion',dict(common,prompt=free_prompt(q),n_predict=32),timeout=120)
            text=response['content'].strip()
            choice=request(server.port,'/completion',dict(common,prompt=choice_prompt(q),n_predict=1,n_probs=128,post_sampling_probs=False,
                           grammar='root ::= "A" | "B" | "C" | "D"'),timeout=120)
            top=choice['completion_probabilities'][0]['top_logprobs'];logp={p['token']:p['logprob'] for p in top}
            prob=np.exp(np.array([logp.get(a,-60) for a in 'ABCD']));prob/=prob.sum()
            rows.append({'id':q['id'],'domain':q['domain'],'split':q['split'],'response':text,
                         'correct':correct_answer(q,text),'choice_probabilities':prob.tolist()})
            if len(rows)%32==0:print('DOMAIN',tag,len(rows),flush=True)
    summary={d:{split:{'correct':sum(r['correct'] for r in rows if r['domain']==d and r['split']==split),
                       'n':sum(r['domain']==d and r['split']==split for r in rows)} for split in ('calibration','heldout')} for d in DOMAINS}
    return {'tag':tag,'file_bytes':model.stat().st_size,'answers':rows,'summary':summary,'owned_server_stopped':True}


def sensitivity(result,baseline):
    reference={r['id']:r for r in baseline['answers']};out={}
    for d in DOMAINS:
        rows=[r for r in result['answers'] if r['domain']==d and r['split']=='calibration'];js=[]
        for r in rows:
            p=np.array(r['choice_probabilities']);q=np.array(reference[r['id']]['choice_probabilities']);m=(p+q)/2
            js.append(.5*np.sum(p*np.log(p/m))+.5*np.sum(q*np.log(q/m)))
        out[d]={'accuracy_drop':sum(reference[r['id']]['correct']-r['correct'] for r in rows)/len(rows),
                'mean_choice_js_nats':float(np.mean(js)),'lost_baseline_correct':sum(reference[r['id']]['correct'] and not r['correct'] for r in rows),'n':len(rows)}
    return out


def score(entry,profile=None):
    s=entry['sensitivity']
    protected=('programming','arithmetic') if profile is None else profile['protected_domains']
    return sum(max(0,s[d]['accuracy_drop'])*3+s[d]['mean_choice_js_nats'] for d in protected)


def run(profile_path=None):
    data=questions();(OUT/'domain_quantization_questions.json').write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')
    profile={'version':1,'name':'protect_programming_relax_knowledge','protected_domains':['programming','arithmetic'],
             'relaxed_domains':['general_knowledge'],'requested_quantization':'Q3_K','alternative_test':'Q2_K',
             'maximum_calibration_accuracy_drop':{'programming':0.0,'arithmetic':0.0,'general_knowledge':0.25},
             'note':'Bits belong to shared tensor regions, not exclusively to knowledge domains. Requested precision is an allocation preference, subject to cross-domain calibration and holdout validation.'}
    if profile_path is not None:profile.update(json.loads(open(profile_path,encoding='utf-8').read()))
    assert set(profile['protected_domains']+profile['relaxed_domains'])<=set(DOMAINS)
    bits={'Q3_K':3,'Q2_K':2}[profile['requested_quantization']]
    other_bits=2 if bits==3 else 3
    (OUT/'domain_quantization_profile.json').write_text(json.dumps(profile,indent=2))
    path=OUT/'domain_sensitive_results.json';report={'status':'running','profile':profile,'ablations':[],
       'limitations':'Small hand-authored pilot: 32 questions per domain, split 16 calibration/16 heldout. Existing Q4_K_M checkpoint is requantized; no FP16 source available. Accuracy changes are not proofs about an entire knowledge domain.'}
    def save():path.write_text(json.dumps(report,indent=2))
    baseline=evaluate(MODEL,'sensitive_baseline',data);report['baseline']=baseline;save();print('DOMAIN_BASELINE_CORRECTED',baseline['summary'],flush=True)
    reader=gguf.GGUFReader(MODEL);groups={}
    for band in range(8):
        groups[f'ffn_layers_{4*band}_{4*band+3}']={t.name for t in reader.tensors if t.tensor_type.name=='Q4_K' and '.ffn_' in t.name and 4*band<=int(t.name.split('.')[1])<4*band+4}
    output=ROOT/'domain_trial.gguf';calibration=[q for q in data if q['split']=='calibration']
    for tag,selected in groups.items():
        quant=quantize(reader,selected,bits,tag,output);entry=evaluate(output,tag,calibration)
        entry.update(quantization=quant,bits=bits,regions=[tag]);entry['sensitivity']=sensitivity(entry,baseline)
        report['ablations'].append(entry);save();print('DOMAIN_ABLATION',tag,quant['saving_pct'],entry['sensitivity'],flush=True)
    ranked=sorted(report['ablations'],key=lambda e:score(e,profile));best=ranked[0];tag=best['regions'][0]
    alternative_tag=tag+f'_q{other_bits}'
    quant=quantize(reader,groups[tag],other_bits,alternative_tag,output);entry=evaluate(output,alternative_tag,calibration)
    entry.update(quantization=quant,bits=other_bits,regions=[tag]);entry['sensitivity']=sensitivity(entry,baseline)
    report['ablations'].append(entry);save();print('DOMAIN_Q2',entry['sensitivity'],flush=True)
    eligible=[r for r in ranked if all(r['sensitivity'][d]['accuracy_drop']<=profile['maximum_calibration_accuracy_drop'][d] for d in DOMAINS)
              and all(r['sensitivity'][d]['lost_baseline_correct']<=profile.get('maximum_protected_regressions',1000000) for d in profile['protected_domains'])]
    chosen=eligible[:2] if eligible else ranked[:1]
    report['calibration_budget_passed']=bool(eligible)
    selected=set().union(*(groups[r['regions'][0]] for r in chosen));tags=[r['regions'][0] for r in chosen]
    quant=quantize(reader,selected,bits,'combined_profile',output);entry=evaluate(output,'combined_profile',data)
    entry.update(quantization=quant,bits=bits,regions=tags);entry['sensitivity']=sensitivity(entry,baseline)
    entry['quality_gate']=assess_quality(entry,baseline,profile);report['combined_profile']=entry;save()
    # A same-count alternative, selected without consulting held-out answers.
    control=ranked[-len(chosen):];control_names=set().union(*(groups[r['regions'][0]] for r in control))
    quant=quantize(reader,control_names,bits,'comparison_profile',output);entry=evaluate(output,'comparison_profile',data)
    entry.update(quantization=quant,bits=bits,regions=[r['regions'][0] for r in control]);entry['sensitivity']=sensitivity(entry,baseline)
    report['comparison_profile']=entry;report['comparison_note']='Same number of four-layer FFN regions; actual weight count and file size can differ. Regions chosen by high protected-domain calibration sensitivity, never by heldout results.'
    report['status']='completed';report['all_owned_servers_stopped']=True;save();print('DOMAIN_SENSITIVE_COMPLETE',tags,flush=True)


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--profile');p.add_argument('--list-domains',action='store_true');args=p.parse_args()
    if args.list_domains:print(json.dumps({'domains':DOMAINS,'requested_quantization':['Q3_K','Q2_K'],'preservation':'Listed protected domains retain explicit quality budgets; precision is assigned to shared tensors after calibration.'},indent=2))
    else:run(args.profile)
