import json,re
from domain_quantization_pilot import questions,Server,MODEL,OUT,request

def prompt(q):
    text=q['question']+'\nGive only the exact answer/output, without explanation.'
    return '<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n'+text+'<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n'

def normalize(text):
    return re.sub(r'\s+','',text.strip().strip('`').strip().strip('\"\'').rstrip('.').lower())

def run():
    data=questions();rows=[]
    with Server(MODEL,'free_answer_check') as server:
        for q in data:
            r=request(server.port,'/completion',{'prompt':prompt(q),'n_predict':32,'temperature':0,'seed':619,'cache_prompt':False,'stream':False},timeout=120)
            text=r['content'].strip();expected=q['choices']['ABCD'.index(q['answer'])]
            rows.append({'id':q['id'],'domain':q['domain'],'split':q['split'],'response':text,'expected':expected,'correct':normalize(text)==normalize(expected)})
    out={'method':'Free exact short answer, no forced multiple-choice letter. Strict normalized scoring.','answers':rows,
         'summary':{d:sum(r['correct'] for r in rows if r['domain']==d) for d in ('programming','general_knowledge','arithmetic')}}
    (OUT/'domain_prompt_check_results.json').write_text(json.dumps(out,indent=2));print(out['summary'])

if __name__=='__main__':run()
