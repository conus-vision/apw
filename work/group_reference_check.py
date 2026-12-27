import json
from domain_quantization_pilot import Server,questions
from domain_prompt_check import prompt
from speculative_full_model import MODEL,OUT,request

def run():
    q=questions()[0];text=prompt(q);results=[]
    with Server(MODEL,'group_reference_check') as server:
        for add in (False,True):
            tok=request(server.port,'/tokenize',{'content':text,'add_special':add,'parse_special':True})['tokens']
            for istext in (False,True):
                r=request(server.port,'/completion',{'prompt':text if istext else tok,'n_predict':1,'temperature':0,'cache_prompt':False,'n_probs':20,'post_sampling_probs':False})
                entry=dict(add_special=add,text_prompt=istext,tokens=tok,response=r)
                results.append(entry);print('REFERENCE',add,istext,len(tok),r['content'],r.get('tokens_evaluated'),r['completion_probabilities'][0]['top_logprobs'][:3],flush=True)
    (OUT/'group_reference_check.json').write_text(json.dumps(results,indent=2))

if __name__=='__main__':run()
