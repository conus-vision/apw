"""Independent heldout evaluation of Q2 on the already-selected Q3 region set."""
import json
import gguf
from domain_sensitive_experiment import evaluate,sensitivity,questions
from domain_native_quantize import quantize
from speculative_full_model import MODEL,ROOT,OUT

def run():
    parent=json.loads((OUT/'domain_sensitive_results.json').read_text());assert parent['status']=='completed'
    selected={t['name'] for t in parent['combined_profile']['quantization']['selected_tensors']}
    reader=gguf.GGUFReader(MODEL);output=ROOT/'domain_trial.gguf'
    q=quantize(reader,selected,2,'combined_profile_q2',output)
    result=evaluate(output,'combined_profile_q2',questions());result.update(quantization=q,bits=2,regions=parent['combined_profile']['regions'])
    result['sensitivity']=sensitivity(result,parent['baseline'])
    result['status']='completed';result['selection']='Same regions selected on Q3 calibration; no new region selection using heldout questions.'
    (OUT/'domain_precision_results.json').write_text(json.dumps(result,indent=2));print('DOMAIN_PRECISION_COMPLETE',result['summary'],q['saving_pct'],flush=True)

if __name__=='__main__':run()
