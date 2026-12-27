"""Freeze a user-labelled domain policy, then evaluate unseen numeric instances.

This tests profile choice/quality, not an in-VRAM decompression implementation.
All earlier test results were already known; this new set is frozen only after
the policy is fixed from development scores, and is never used for retuning.
"""
import json,random,io,contextlib,time,hashlib,struct
import numpy as np,gguf,zstandard as zstd
from speculative_full_model import ROOT,OUT,MODEL
from recovery_native import evaluation
from mixed_quant_codec import encode_frame,decode_frame

def freeze():
    p=OUT/'expert_switch_config.json'
    first=json.loads((OUT/'recovery_quality.json').read_text())['profiles']
    second=json.loads((OUT/'expert_quality.json').read_text())['profiles']
    candidates={'recovered':first['recovered'],'restored_distilled':second['restored_distilled']}
    selection={d:max(candidates,key=lambda k:candidates[k]['summary']['development'][d]['correct']) for d in ['programming','arithmetic']}
    config=dict(version=1,policy=selection,selection_basis='Maximum domain development accuracy among the two learned adapters; no per-question choice.',
        domain_labels='Explicit task labels supplied by benchmark/user; no learned router.',seed=92429,per_domain=64,
        note='Exploratory additional experiment after earlier test results were visible. This final new set is generated after policy freeze and not used for retuning.')
    if p.exists():assert json.loads(p.read_text())==config
    else:p.write_text(json.dumps(config,indent=2))
    return config

def dataset(config):
    path=OUT/'expert_switch_dataset.json'
    if path.exists():return json.loads(path.read_text())['questions']
    old=json.loads((OUT/'recovery_dataset.json').read_text())['questions']+json.loads((OUT/'group_quant_questions.json').read_text())
    seen={q['question'] for q in old};rows=[];rng=random.Random(config['seed'])
    for domain in ['programming','arithmetic']:
        done=0;attempts=0
        while done<config['per_domain']:
            attempts+=1;assert attempts<10000
            a=rng.randrange(2,40);b=rng.randrange(2,14);c=rng.randrange(1,12);family=done%16
            if domain=='programming':
                code=[f'a=list(range({a})); print(a[-{c}:])',
                    f'print(sum(x for x in range({a}) if x % {b} == 0))',
                    f'd={{x:x*x for x in range({a+b})}}; print(d[{a-1}])',
                    f'a=[{a},{a+1},{a+2}]; b=list(a); b.pop(); print(len(a), len(b))',
                    f'print({a+10} // {b}, {a+10} % {b})',
                    f'print("{chr(97+c)}abca".replace("a", "x", {b}))',
                    f'print(len(set([{a},{a+1},{a},{a+c},{a+1}])))',
                    f'print([x+{a} for x in range({c})])',
                    f'a=[{a},{b}]; b=a; b.append({c}); print(len(a))',
                    f'print([{a},{b},{c},{a+1},{b+1}][1:4:2])',
                    f'print({a} + {b} * {c})',f'print(sorted([{a},{b},{c}]))',
                    f'print(tuple(x*{b} for x in range({c})))',f'print("{chr(97+c)}xy" * {b%3+1})',
                    f'a=[{a},{b},{c}]; print(a.pop(), len(a))',f'd={{"x":{a},"y":{b}}}; print(d.get("z", {c}))'][family]
                capture=io.StringIO()
                with contextlib.redirect_stdout(capture):exec(code,{'__builtins__':__builtins__})
                question='What does this Python 3 code print?\n'+code;answer=capture.getvalue().strip()
            else:
                amount=20*a;percent=5*b;change=a+c
                question,answer=[(f'What is {percent} percent of {amount}?',amount*percent//100),
                    (f'A vehicle travels at {6*a} kilometers per hour for {b} hours. How many kilometers does it travel?',6*a*b),
                    (f'One notebook costs {a} dollars. You buy {c} notebooks and pay with {a*c+change} dollars. How many dollars of change do you get?',change),
                    (f'A recipe uses {a} eggs for one cake. How many eggs are needed for {b} cakes?',a*b),
                    (f'Calculate {a} + {b} * {c}.',a+b*c),(f'Calculate ({a} + {b}) * {c}.',(a+b)*c),
                    (f'Solve for x: {b} * x + {c} = {b*a+c}.',a),
                    (f'What is the area of a rectangle with sides {a} and {b}?',a*b),(f'What is {a} squared?',a*a),
                    (f'Divide {a*b} by {b}.',a),(f'There are {a*b} apples shared equally among {b} people. How many apples does each person get?',a),
                    (f'A box contains {a} pencils. How many pencils are in {b} boxes?',a*b),
                    (f'Calculate {a+b+c} - {b} - {c}.',a),(f'What is the perimeter of a rectangle with sides {a} and {b}?',2*(a+b)),
                    (f'Calculate {a*b} + {c}.',a*b+c),(f'What is half of {2*a}?',a)][family]
            if question in seen:continue
            seen.add(question);rows.append(dict(id=f'switch_final_{domain}_{done}',split='final_test',cohort='final_test',domain=domain,
                family=family,question=question,choices=[str(answer),'unused1','unused2','unused3'],answer='A'));done+=1
    assert len(rows)==128
    result=dict(config=config,questions=rows,exact_text_disjoint=True,
        scope='Same 16 synthetic families with unused questions and wider numeric ranges; not an independent real-world benchmark.')
    path.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8');return rows

def budget(config):
    restoration=json.loads((OUT/'expert_restoration.json').read_text());plan=json.loads((OUT/'group_mixed_plans.json').read_text())
    layout={r['name']:r for r in plan['layout']};ids=np.load(ROOT/'group_quant_cache/protected30.ids.npy',mmap_mode='r')
    tensors={t.name:t for t in gguf.GGUFReader(MODEL).tensors}
    with np.load(OUT/'domain_compression_frequency_tables.npz') as f:models={k:f[k] for k in f.files}
    methods=['raw_zstd3','planes_zstd9','context_rans'];counts={m:0 for m in methods};segments=[]
    for item in restoration['chosen']:
        t=tensors[item['tensor']];b=item['begin_group'];e=item['end_group'];l=layout[t.name]
        local=ids[l['begin']+b:l['begin']+e];mask=local!=3
        raw=np.ascontiguousarray(np.asarray(t.data).reshape(-1,144)[b:e][mask])
        segments.append(dict(tensor=t.name,begin_group=b,end_group=e,patch_groups=len(raw),format='Q4_K',positions='base selector != Q4_K'))
        for method in methods:
            blob=encode_frame(raw,'Q4_K',method,models);back=decode_frame(blob,'Q4_K',144,models);assert np.array_equal(back,raw)
            counts[method]+=len(blob)+16
    spec=json.dumps(dict(version=1,segments=segments,policy=config['policy'],mask_from_existing_selector=True),separators=(',',':')).encode()
    metadata=12+len(zstd.ZstdCompressor(level=9).compress(spec))
    bases=json.loads((OUT/'group_mixed_sizes.json').read_text())['profiles']['protected30']['methods']
    adapterbytes=sum((OUT/n).stat().st_size for n in ['recovery_adapter_r8.gguf','expert_adapter_r8.gguf'])
    profiles={}
    for method in methods:
        patch=counts[method]+metadata;total=bases[method]['bytes']+patch+adapterbytes
        profiles[method]=dict(base_bytes=bases[method]['bytes'],patch_bytes=patch,two_adapter_bytes=adapterbytes,total_bytes=total,saving_pct=100*(1-total/MODEL.stat().st_size))
    result=dict(status='completed',profiles=profiles,segments=segments,roundtrip_exact=True,
        scope='One shared protected30 base, original-Q4 replacement bytes for changed positions in eight chunks, patch metadata/index and both full GGUF adapters. rANS uses existing base frequency tables. No duplicate full model charged or required by this representation; active runtime cache and KV still additional. Actual evaluation uses separate expanded GGUF files and reloads servers.')
    (OUT/'expert_switch_budget.json').write_text(json.dumps(result,indent=2));return result

def run():
    config=freeze();data=dataset(config)
    while True:
        p=OUT/'expert_cache_results.json'
        if p.exists() and json.loads(p.read_text()).get('status')=='completed':break
        time.sleep(2)
    path=OUT/'expert_switch_quality.json';result=json.loads(path.read_text()) if path.exists() else dict(status='running',config=config,profiles={})
    def save():path.write_text(json.dumps(result,indent=2))
    if 'original' not in result['profiles']:
        result['profiles']['original']=evaluation(MODEL,'switch_original',data);save()
    for domain,profile in config['policy'].items():
        if domain in result['profiles']:continue
        base=ROOT/('recovery_base_protected30.gguf' if profile=='recovered' else 'group_mixed_trial.gguf')
        adapter=OUT/('recovery_adapter_r8.gguf' if profile=='recovered' else 'expert_adapter_r8.gguf')
        result['profiles'][domain]=evaluation(base,'switch_'+domain,[q for q in data if q['domain']==domain],adapter);save()
    ref={a['id']:a for a in result['profiles']['original']['answers']};scores={}
    for domain in config['policy']:
        answers=result['profiles'][domain]['answers'];n=len(answers)
        scores[domain]=dict(n=n,original_correct=sum(ref[a['id']]['correct'] for a in answers),switched_correct=sum(a['correct'] for a in answers),
            lost=sum(ref[a['id']]['correct'] and not a['correct'] for a in answers),gained=sum(not ref[a['id']]['correct'] and a['correct'] for a in answers))
    result.update(status='completed',summary=scores,strict_zero_regressions=all(x['lost']==0 for x in scores.values()),
        aggregate_both_domains_restored=all(x['switched_correct']>=x['original_correct'] for x in scores.values()),
        dataset_sha256=hashlib.sha256((OUT/'expert_switch_dataset.json').read_bytes()).hexdigest(),
        execution='Actual native generation with task-labelled profiles; base/server reload per domain, no measured dynamic GPU decompression or router.')
    save();sizes=budget(config);print('EXPERT_SWITCH_COMPLETE',scores,sizes['profiles'],flush=True)

if __name__=='__main__':run()
