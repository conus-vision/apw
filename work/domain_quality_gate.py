"""Quality budgets cannot silently hide regressions behind newly-correct answers."""
import json
from pathlib import Path
OUT=Path(__file__).resolve().parent.parent/'outputs'

def assess_quality(candidate,baseline,profile):
    original={r['id']:r for r in baseline['answers']};metrics={};violations=[];protected_regressions=0
    for d,budget in profile['maximum_calibration_accuracy_drop'].items():
        metrics[d]={}
        for split in ('calibration','heldout'):
            rows=[r for r in candidate['answers'] if r['domain']==d and r['split']==split]
            if not rows:continue
            lost=sum(original[r['id']]['correct'] and not r['correct'] for r in rows)
            gained=sum(not original[r['id']]['correct'] and r['correct'] for r in rows)
            drop=(lost-gained)/len(rows);metrics[d][split]={'n':len(rows),'lost':lost,'gained':gained,'accuracy_drop':drop}
            if drop>budget:violations.append(f'{d}/{split}: accuracy drop {drop} > {budget}')
            if d in profile['protected_domains']:
                protected_regressions+=lost
                if lost>profile.get('maximum_protected_regressions',1000000):violations.append(f'{d}/{split}: {lost} protected regressions')
    return {'accepted_by_config':not violations,'violations':violations,'metrics':metrics,
            'protected_regressions_total':protected_regressions,'zero_protected_regressions':protected_regressions==0,
            'scope':'Only the supplied questions. Does not certify an entire knowledge domain.'}

def run():
    # Regression test: equal accuracy must fail a zero-regression protection policy.
    b={'answers':[{'id':'a','domain':'code','split':'heldout','correct':True},{'id':'b','domain':'code','split':'heldout','correct':False}]}
    c={'answers':[dict(r,correct=not r['correct']) for r in b['answers']]}
    p={'protected_domains':['code'],'maximum_calibration_accuracy_drop':{'code':0},'maximum_protected_regressions':0}
    assert not assess_quality(c,b,p)['accepted_by_config']
    assert assess_quality(b,b,p)['accepted_by_config']
    parent=json.loads((OUT/'domain_sensitive_results.json').read_text());strict=json.loads((OUT/'domain_strict_profile_results.json').read_text())
    aggressive=json.loads((OUT/'domain_precision_results.json').read_text())
    policy=dict(parent['profile'],maximum_protected_regressions=0)
    result={'status':'completed','policy':policy,'regression_test_passed':True,'profiles':{}}
    for name,r in [('Q3_original',parent['combined_profile']),('Q2_same_regions',aggressive),('Q3_strict_selection',strict)]:
        result['profiles'][name]=assess_quality(r,parent['baseline'],policy)
    (OUT/'domain_quality_gate_results.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))

if __name__=='__main__':run()
