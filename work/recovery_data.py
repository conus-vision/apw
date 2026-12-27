"""Freeze synthetic exact-answer SFT/dev/test splits before adapter training."""
import json,random,io,contextlib,hashlib
from speculative_full_model import OUT,ROOT,request
from domain_quantization_pilot import Server
from domain_prompt_check import prompt

PATH=OUT/'recovery_dataset.json'

def build():
    if PATH.exists():return json.loads(PATH.read_text())
    old=json.loads((OUT/'group_quant_questions.json').read_text())
    seen={q['question'] for q in old};data=[]
    def add(split,domain,question,answer,family):
        if question in seen:return False
        seen.add(question);data.append(dict(id=f'recovery_{split}_{domain}_{len(data)}',split=split,domain=domain,
            family=family,question=question,choices=[str(answer),'unused1','unused2','unused3'],answer='A'));return True
    for split,count,seed in [('train',192,81017),('dev',32,81018),('test',48,81019)]:
        rng=random.Random(seed)
        for domain in ['programming','arithmetic']:
            done=0;attempts=0
            while done<count:
                attempts+=1
                assert attempts<30000,(split,domain,done)
                a=rng.randrange(2,24);b=rng.randrange(2,11);c=rng.randrange(1,8);family=done%16
                if domain=='programming':
                    templates=[
                        f'a=list(range({a})); print(a[-{c}:])',
                        f'print(sum(x for x in range({a}) if x % {b} == 0))',
                        f'd={{x:x*x for x in range({a+b})}}; print(d[{a-1}])',
                        f'a=[{a},{a+1},{a+2}]; b=list(a); b.pop(); print(len(a), len(b))',
                        f'print({a+10} // {b}, {a+10} % {b})',
                        f'print("{chr(97+c)}abca".replace("a", "x", {b}))',
                        f'print(len(set([{a},{a+1},{a},{a+c},{a+1}])))',
                        f'print([x+{a} for x in range({c})])',
                        f'a=[{a},{b}]; b=a; b.append({c}); print(len(a))',
                        f'print([{a},{b},{c},{a+1},{b+1}][1:4:2])',
                        f'print({a} + {b} * {c})',
                        f'print(sorted([{a},{b},{c}]))',
                        f'print(tuple(x*{b} for x in range({c})))',
                        f'print("{chr(97+c)}xy" * {b%3+1})',
                        f'a=[{a},{b},{c}]; print(a.pop(), len(a))',
                        f'd={{"x":{a},"y":{b}}}; print(d.get("z", {c}))']
                    code=templates[family];out=io.StringIO()
                    with contextlib.redirect_stdout(out):exec(code,{'__builtins__':__builtins__})
                    ok=add(split,domain,'What does this Python 3 code print?\n'+code,out.getvalue().strip(),family)
                else:
                    amount=20*a;percent=5*b;change=a+c;speed=6*a;hours=b;price=a;count_items=c
                    pairs=[
                        (f'What is {percent} percent of {amount}?',amount*percent//100),
                        (f'A vehicle travels at {speed} kilometers per hour for {hours} hours. How many kilometers does it travel?',speed*hours),
                        (f'One notebook costs {price} dollars. You buy {count_items} notebooks and pay with {price*count_items+change} dollars. How many dollars of change do you get?',change),
                        (f'A recipe uses {a} eggs for one cake. How many eggs are needed for {b} cakes?',a*b),
                        (f'Calculate {a} + {b} * {c}.',a+b*c),
                        (f'Calculate ({a} + {b}) * {c}.',(a+b)*c),
                        (f'Solve for x: {b} * x + {c} = {b*a+c}.',a),
                        (f'What is the area of a rectangle with sides {a} and {b}?',a*b),
                        (f'What is {a} squared?',a*a),
                        (f'Divide {a*b} by {b}.',a),
                        (f'There are {a*b} apples shared equally among {b} people. How many apples does each person get?',a),
                        (f'A box contains {a} pencils. How many pencils are in {b} boxes?',a*b),
                        (f'Calculate {a+b+c} - {b} - {c}.',a),
                        (f'What is the perimeter of a rectangle with sides {a} and {b}?',2*(a+b)),
                        (f'Calculate {a*b} + {c}.',a*b+c),
                        (f'What is half of {2*a}?',a)]
                    question,answer=pairs[family];ok=add(split,domain,question,answer,family)
                done+=int(ok)
    result=dict(version=1,seed_policy='Fixed independent seeds; exact question text disjoint from all previous questions and across splits.',
        method='Synthetic Python outputs are executed locally; arithmetic answers are constructed. English exact short answers. Same template families span splits with different inputs: in-distribution pilot, not a broad capability benchmark.',questions=data)
    assert len(data)==544 and len({q['question'] for q in data})==len(data)
    PATH.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8');return result

def tokenize():
    data=build();path=OUT/'recovery_tokens.json'
    if path.exists():return json.loads(path.read_text())
    rows=[];reference=[]
    with Server(ROOT/'group_mixed_trial.gguf','recovery_tokenizer') as server:
        for q in data['questions']:
            answer=q['choices'][0]
            prefix=request(server.port,'/tokenize',{'content':prompt(q),'add_special':False,'parse_special':True})['tokens']
            suffix=request(server.port,'/tokenize',{'content':answer+'<|eot_id|>','add_special':False,'parse_special':True})['tokens']
            combined=request(server.port,'/tokenize',{'content':prompt(q)+answer+'<|eot_id|>','add_special':False,'parse_special':True})['tokens']
            assert combined==prefix+suffix and prefix[0]==128000 and prefix[1]!=128000
            rows.append(dict(id=q['id'],split=q['split'],domain=q['domain'],tokens=combined,prefix_length=len(prefix)))
            if q['split']=='dev' and len(reference)<16:
                r=request(server.port,'/completion',{'prompt':prefix,'n_predict':1,'temperature':0,'cache_prompt':False,'n_probs':5,'post_sampling_probs':False})
                assert r['tokens_evaluated']==len(prefix)
                reference.append(dict(id=q['id'],tokens=prefix,native_top=r['completion_probabilities'][0]['top_logprobs']))
            if len(rows)%128==0:print('RECOVERY_TOKENIZED',len(rows),flush=True)
    result=dict(rows=rows,reference=reference,max_tokens=max(len(r['tokens']) for r in rows),dataset_sha256=hashlib.sha256(PATH.read_bytes()).hexdigest())
    path.write_text(json.dumps(result,indent=2));print('RECOVERY_DATA_READY',len(rows),result['max_tokens'],flush=True);return result

if __name__=='__main__':tokenize()
