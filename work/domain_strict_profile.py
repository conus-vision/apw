"""Use calibration-only regression guards; report that heldout was reused in development."""
import json
import gguf
from domain_sensitive_experiment import evaluate,sensitivity,score,questions,DOMAINS
from domain_native_quantize import quantize
from domain_quality_gate import assess_quality
from speculative_full_model import MODEL,ROOT,OUT

def transitions(result,baseline):
    ref={r['id']:r for r in baseline['answers']};out={}
    for d in DOMAINS:
        out[d]={}
        for split in ('calibration','heldout'):
            rows=[r for r in result['answers'] if r['domain']==d and r['split']==split]
            out[d][split]={'lost':sum(ref[r['id']]['correct'] and not r['correct'] for r in rows),
                           'gained':sum(not ref[r['id']]['correct'] and r['correct'] for r in rows)}
    return out

def run():
    parent=json.loads((OUT/'domain_sensitive_results.json').read_text());baseline=parent['baseline'];profile=parent['profile'].copy()
    profile.update(name='protect_programming_regression_guard',maximum_protected_regressions=0)
    candidates=[]
    for a in parent['ablations']:
        if a['bits']!=3:continue
        s=sensitivity(a,baseline)
        if all(s[d]['lost_baseline_correct']==0 for d in profile['protected_domains']):candidates.append(a)
    chosen=sorted(candidates,key=lambda r:score(r,profile))[:2];assert chosen
    names=set(t['name'] for a in chosen for t in a['quantization']['selected_tensors'])
    reader=gguf.GGUFReader(MODEL);output=ROOT/'domain_trial.gguf';q=quantize(reader,names,3,'strict_profile',output)
    result=evaluate(output,'strict_profile',questions());result.update(status='completed',quantization=q,bits=3,regions=[r['regions'][0] for r in chosen],
      profile=profile,selection='Regions chosen only from existing calibration results, with zero lost previously-correct protected examples. Heldout questions have already been seen during development; this is not a fresh benchmark.')
    result['sensitivity']=sensitivity(result,baseline);result['transitions']=transitions(result,baseline)
    result['quality_gate']=assess_quality(result,baseline,profile)
    result['original_q3_transitions']=transitions(parent['combined_profile'],baseline)
    result['q2_transitions']=transitions(json.loads((OUT/'domain_precision_results.json').read_text()),baseline)
    (OUT/'domain_strict_profile_results.json').write_text(json.dumps(result,indent=2))
    (OUT/'domain_quantization_profile_strict.json').write_text(json.dumps(profile,indent=2))
    print('STRICT_PROFILE_COMPLETE',result['regions'],q['saving_pct'],result['summary'],result['transitions'],flush=True)

if __name__=='__main__':run()
