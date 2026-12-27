"""Evaluate precision restoration alone and restoration plus teacher distillation."""
import json
from pathlib import Path
import gguf
from speculative_full_model import OUT,ROOT
from recovery_native import export_adapter,evaluation

def run():
    training=json.loads((OUT/'expert_training.json').read_text());assert training['status']=='completed'
    assert training['selected_adapter'],'No teacher adapter passed the predeclared dev-loss criterion'
    if Path(training['selected_adapter']).exists():
        adapter,meta=export_adapter(training['selected_adapter'],'expert_adapter_r8.gguf')
    else:
        adapter=OUT/'expert_adapter_r8.gguf';assert adapter.exists()
        reader=gguf.GGUFReader(adapter)
        assert reader.fields['recovery.base_profile'].contents()=='teacher_restore'
        meta=dict(base='teacher_restore',rank=8,loaded_from_portable_gguf=True,
            step=int(reader.fields['recovery.training_step'].contents()),validation_answer_nll=training['selected_dev_nll'])
    data=[]
    for q in json.loads((OUT/'recovery_dataset.json').read_text())['questions']:
        if q['split'] in ['dev','test']:data.append(dict(q,cohort='development' if q['split']=='dev' else 'fresh_test'))
    data += [dict(q,cohort='previous_heldout') for q in json.loads((OUT/'group_quant_questions.json').read_text()) if q['split']=='heldout']
    path=OUT/'expert_quality.json';result=json.loads(path.read_text()) if path.exists() else dict(status='running',profiles={},selection=meta)
    for name,lora in [('restored_only',None),('restored_distilled',adapter)]:
        if name not in result['profiles']:
            result['profiles'][name]=evaluation(ROOT/'group_mixed_trial.gguf','expert_'+name,data,lora);path.write_text(json.dumps(result,indent=2))
        print('EXPERT_NATIVE_COMPLETE',name,result['profiles'][name]['summary'],flush=True)
    original=json.loads((OUT/'recovery_quality.json').read_text())['profiles']['original'];ref={x['id']:x for x in original['answers']}
    for name,e in result['profiles'].items():
        e['paired']={c:{d:dict(lost=sum(ref[x['id']]['correct'] and not x['correct'] for x in e['answers'] if x['cohort']==c and x['domain']==d),gained=sum(not ref[x['id']]['correct'] and x['correct'] for x in e['answers'] if x['cohort']==c and x['domain']==d)) for d in ['programming','arithmetic','general_knowledge']} for c in e['summary']}
    result['status']='completed';path.write_text(json.dumps(result,indent=2));print('EXPERT_ALL_EVALUATED',flush=True)

if __name__=='__main__':run()
