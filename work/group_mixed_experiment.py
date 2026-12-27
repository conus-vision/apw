"""Calibrate mixed-group profiles, freeze selections, then run fresh heldout tasks."""
import json
from speculative_full_model import ROOT,OUT
from group_mixed_render import render
from group_quality import evaluate
from group_quant_questions import dataset
from domain_quality_gate import assess_quality

POLICY=dict(protected_domains=['programming','arithmetic'],maximum_protected_regressions=0,
            maximum_calibration_accuracy_drop={'programming':0,'arithmetic':0,'general_knowledge':.25})

def run():
    plans=json.loads((OUT/'group_mixed_plans.json').read_text());data=dataset();cal=[q for q in data if q['split']=='calibration'];held=[q for q in data if q['split']=='heldout']
    baseline=json.loads((OUT/'group_quality_baseline.json').read_text());path=OUT/'group_mixed_quality.json'
    report=json.loads(path.read_text()) if path.exists() else dict(status='running',baseline=baseline,policy=POLICY,calibration={},heldout={})
    def save():path.write_text(json.dumps(report,indent=2))
    if 'fp16_render_control' not in report:
        model,build=render('fp16_reference',True);e=evaluate(model,'group_fp16_control',data);e['render']=build
        e['quality_gate']=assess_quality(e,baseline,POLICY);report['fp16_render_control']=e;save()
    for p in plans['profiles']:
        name=p['name']
        if name in report['calibration']:continue
        model,build=render(name);e=evaluate(model,'group_'+name,cal);e['render']=build
        e['quality_gate']=assess_quality(e,baseline,POLICY)
        e['gate_vs_render_control']=assess_quality(e,report['fp16_render_control'],POLICY)
        report['calibration'][name]=e;save();print('GROUP_CALIBRATION_COMPLETE',name,e['quality_gate'],flush=True)
    # The fresh split is untouched until these choices are recorded.
    candidates=[p for p in plans['profiles'] if report['calibration'][p['name']]['quality_gate']['accepted_by_config'] and report['calibration'][p['name']]['gate_vs_render_control']['accepted_by_config']]
    selected=max(candidates,key=lambda p:p['planned_saving_pct'])['name'] if candidates else None
    # Always expose the predeclared protected 30% target; if none passes, expose the gentlest planned profile too.
    test_names=list(dict.fromkeys(['protected30',selected or 'protected08']))
    report['selection_frozen_before_heldout']=dict(selected=selected,eligible=[p['name'] for p in candidates],heldout_profiles=test_names)
    save()
    for name in test_names:
        if name in report['heldout']:continue
        model,build=render(name);e=evaluate(model,'group_fresh_'+name,held);e['render']=build
        e['quality_gate']=assess_quality(e,baseline,POLICY);e['gate_vs_render_control']=assess_quality(e,report['fp16_render_control'],POLICY)
        report['heldout'][name]=e;save();print('GROUP_HELDOUT_COMPLETE',name,e['quality_gate'],flush=True)
    report['status']='completed';save();print('GROUP_EXPERIMENT_COMPLETE',selected,flush=True)

if __name__=='__main__':run()
