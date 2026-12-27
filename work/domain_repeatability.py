"""Repeat the unchanged baseline before interpreting one-answer changes."""
import json
import numpy as np
from domain_sensitive_experiment import evaluate,questions
from speculative_full_model import MODEL,OUT

def run():
    original=json.loads((OUT/'domain_sensitive_results.json').read_text())['baseline']
    repeat=evaluate(MODEL,'baseline_repeat',questions())
    a={r['id']:r for r in original['answers']};changed=[];maxdiff=0
    for r in repeat['answers']:
        b=a[r['id']]
        if r['correct']!=b['correct']:changed.append(r['id'])
        maxdiff=max(maxdiff,float(np.max(np.abs(np.array(r['choice_probabilities'])-b['choice_probabilities']))))
    out={'status':'completed','same_correctness_for_all_questions':not changed,'changed_correctness_ids':changed,
         'max_choice_probability_difference':maxdiff,'summary':repeat['summary'],'answers':repeat['answers']}
    (OUT/'domain_repeatability_results.json').write_text(json.dumps(out,indent=2));print('BASELINE_REPEATABILITY',not changed,maxdiff,flush=True)

if __name__=='__main__':run()
