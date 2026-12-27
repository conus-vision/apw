"""Re-evaluate the pre-existing uniform Q2/Q3 FFN controls under the corrected prompt protocol."""
import json,time
import gguf
from speculative_full_model import MODEL,ROOT,OUT
from domain_native_quantize import quantize
from group_quality import evaluate
from group_quant_questions import dataset
from group_mixed_experiment import POLICY
from domain_quality_gate import assess_quality

def run():
    # A single owned model on the GPU at a time.
    while True:
        try:ready=json.loads((OUT/'group_mixed_quality.json').read_text())['status']=='completed'
        except (ValueError,FileNotFoundError):ready=False
        if ready:break
        time.sleep(1)
    baseline=json.loads((OUT/'group_quality_baseline.json').read_text());reader=gguf.GGUFReader(MODEL)
    selected={t.name for t in reader.tensors if t.tensor_type.name=='Q4_K' and '.ffn_' in t.name}
    path=OUT/'group_uniform_controls.json';report=json.loads(path.read_text()) if path.exists() else dict(status='running',profiles={})
    for bits in (3,2):
        name=f'uniform_ffn_q{bits}'
        if name in report['profiles']:continue
        build=quantize(reader,selected,bits,name,ROOT/'domain_trial.gguf')
        result=evaluate(ROOT/'domain_trial.gguf','group_'+name,dataset());result['quantization']=build
        result['quality_gate']=assess_quality(result,baseline,POLICY);report['profiles'][name]=result
        path.write_text(json.dumps(report,indent=2));print('UNIFORM_CONTROL',name,result['summary'],flush=True)
    report['status']='completed';report['selection']='Fixed pre-existing controls; no selection or tuning using fresh heldout results.'
    path.write_text(json.dumps(report,indent=2))

if __name__=='__main__':run()
