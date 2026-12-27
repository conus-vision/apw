"""Owned localhost inference and selective native requantization of a copied GGUF."""
import os,json,subprocess,time,math,random,re,gc
from pathlib import Path
import numpy as np
import gguf
from speculative_full_model import request,free_port,EXE,MODEL,ROOT,OUT


def questions():
    data=[];rng=random.Random(1129)
    def add(domain,text,correct,others):
        choices=[str(correct)]+list(map(str,others));assert len(set(choices))==4
        rng.shuffle(choices);i=sum(q['domain']==domain for q in data)
        data.append({'id':f'{domain}_{i}','domain':domain,'split':'calibration' if (i//4)%2==0 else 'heldout',
                     'question':text,'choices':choices,'answer':'ABCD'[choices.index(str(correct))]})
    examples=[
      ("a=[1,2]; b=a; b.append(3); print(len(a))",'3',['2','1','Error']),
      ("print([0,1,2,3,4][1:4:2])",'[1, 3]',['[1, 2, 3]','[0, 2]','[2, 4]']),
      ("print(-7 // 3)",'-3',['-2','2','-4']),
      ("print(2 ** 3 ** 2)",'512',['64','256','36']),
      ("print(len({1, True, 1.0}))",'1',['2','3','Error']),
      ("print(bool([]), bool([0]))",'False True',['False False','True True','True False']),
      ("print(sum(i*i for i in range(4)))",'14',['6','9','30']),
      ("x=[[0]]*3; x[0][0]=7; print(x[2][0])",'7',['0','3','Error']),
      ("print('abcde'[::-2])",'eca',['edcba','ace','ec']),
      ("d={'a':1}; print(d.get('b',9))",'9',['None','1','Error']),
      ("print(len(list(zip([1,2,3],[4,5]))))",'2',['3','5','Error']),
      ("print(5 & 3)",'1',['7','2','8']),
      ("print(1 << 3)",'8',['3','4','16']),
      ("print(sorted([3,1,2], reverse=True))",'[3, 2, 1]',['[1, 2, 3]','[3, 1, 2]','None']),
      ("print([i for i in range(6) if i%2])",'[1, 3, 5]',['[0, 2, 4]','[1, 2, 3]','[3, 5]']),
      ("print(3 < 4 < 5)",'True',['False','1 < 5','Error']),
      ("a=[1,2]; print(a.append(3))",'None',['[1, 2, 3]','3','True']),
      ("print('xy' * 3)",'xyxyxy',['xy3','xxxyyy','Error']),
      ("f=[lambda: i for i in range(3)]; print(f[0]())",'2',['0','1','Error']),
      ("print(tuple(range(2,7,2)))",'(2, 4, 6)',['(2, 3, 4, 5, 6)','(2, 4)','(2, 4, 6, 8)']),
      ("print({**{'x':1}, **{'x':2}}['x'])",'2',['1','[1, 2]','Error']),
      ("a=[1,2,3]; b=a[:]; b[0]=8; print(a[0])",'1',['8','3','Error']),
      ("print(10 % -3)",'-2',['1','-1','2']),
      ("print(not 0 and 5 or 9)",'5',['True','9','0']),
      ("print(len('a\\nb'))",'3',['2','4','5']),
      ("print([1,2,3].index(2))",'1',['2','0','3']),
      ("print(list(reversed([1,2])))",'[2, 1]',['[1, 2]','None','[2]']),
      ("print(sum([True, False, True]))",'2',['True','1','3']),
      ("print('banana'.count('an'))",'2',['1','3','0']),
      ("print(list(dict.fromkeys([2,1,2,3])))",'[2, 1, 3]',['[1, 2, 3]','[2, 1, 2, 3]','[3, 1, 2]']),
      ("print(divmod(17,5))",'(3, 2)',['(2, 3)','(3, 5)','3.4']),
      ("print(max(['a','bbb','cc'], key=len))",'bbb',['a','cc','3']),
    ]
    for code,correct,others in examples:add('programming','What does this Python 3 code print?\n'+code,correct,others)
    facts=[
      ('Which planet is closest to the Sun?','Mercury',['Venus','Mars','Earth']),
      ('What is the capital of Australia?','Canberra',['Sydney','Melbourne','Perth']),
      ('Who wrote Pride and Prejudice?','Jane Austen',['Charlotte Bronte','George Eliot','Virginia Woolf']),
      ('Which element has the chemical symbol Fe?','Iron',['Fluorine','Francium','Fermium']),
      ('In which year did the first crewed Moon landing occur?','1969',['1961','1972','1957']),
      ('Which ocean is largest by surface area?','Pacific',['Atlantic','Indian','Arctic']),
      ('What is the capital of Canada?','Ottawa',['Toronto','Vancouver','Montreal']),
      ('Who painted Guernica?','Pablo Picasso',['Salvador Dali','Claude Monet','Vincent van Gogh']),
      ('Which organ produces insulin?','Pancreas',['Liver','Kidney','Spleen']),
      ('Which country contains the ancient city of Petra?','Jordan',['Egypt','Greece','Turkey']),
      ('Who formulated the laws of planetary motion?','Johannes Kepler',['Isaac Newton','Galileo Galilei','Nicolaus Copernicus']),
      ('What is the currency of Japan?','Yen',['Won','Yuan','Baht']),
      ('Which language is primarily spoken in Brazil?','Portuguese',['Spanish','French','Italian']),
      ('What is the atomic number of carbon?','6',['8','12','14']),
      ('Which civilization built Machu Picchu?','Inca',['Maya','Aztec','Olmec']),
      ('Who wrote The Trial?','Franz Kafka',['Albert Camus','Thomas Mann','Hermann Hesse']),
      ('Which gas makes up most of Earth\'s atmosphere?','Nitrogen',['Oxygen','Carbon dioxide','Argon']),
      ('What is the capital of Mongolia?','Ulaanbaatar',['Astana','Bishkek','Tashkent']),
      ('Which scientist discovered penicillin?','Alexander Fleming',['Louis Pasteur','Robert Koch','Joseph Lister']),
      ('Which river runs through Baghdad?','Tigris',['Euphrates','Nile','Jordan']),
      ('Who composed The Four Seasons?','Antonio Vivaldi',['Johann Sebastian Bach','Wolfgang Mozart','Ludwig van Beethoven']),
      ('What is the SI unit of electrical resistance?','Ohm',['Volt','Ampere','Watt']),
      ('In which country is the Atacama Desert primarily located?','Chile',['Peru','Argentina','Bolivia']),
      ('Who wrote One Hundred Years of Solitude?','Gabriel Garcia Marquez',['Jorge Luis Borges','Mario Vargas Llosa','Julio Cortazar']),
      ('Which vitamin can human skin synthesize using sunlight?','Vitamin D',['Vitamin C','Vitamin B12','Vitamin K']),
      ('Which city hosted the first modern Olympic Games in 1896?','Athens',['Paris','London','Rome']),
      ('What is the largest moon of Saturn?','Titan',['Europa','Ganymede','Triton']),
      ('Who developed the first widely used periodic table?','Dmitri Mendeleev',['Niels Bohr','Ernest Rutherford','John Dalton']),
      ('What is the capital of Kenya?','Nairobi',['Kampala','Kigali','Lusaka']),
      ('Which treaty formally ended World War I between Germany and the Allied Powers?','Treaty of Versailles',['Treaty of Paris','Treaty of Vienna','Treaty of Utrecht']),
      ('Which metal is liquid near 20 degrees Celsius?','Mercury',['Aluminium','Copper','Lead']),
      ('What is the main structural carbohydrate in plant cell walls?','Cellulose',['Starch','Glycogen','Chitin']),
    ]
    for item in facts:add('general_knowledge',*item)
    for i in range(32):
        a=11+i*3;b=3+i%7
        if i%4==0:text=f'What is {a} times {b}?';ans=a*b
        elif i%4==1:text=f'A box has {a} red balls and {b} blue balls. After removing 4 red balls, how many balls remain?';ans=a+b-4
        elif i%4==2:text=f'Solve for x: {b}x + 7 = {a*b+7}.';ans=a
        else:text=f'What is the sum of the integers from 1 through {b+5}?';ans=(b+5)*(b+6)//2
        add('arithmetic',text,ans,[ans+1,ans-b,ans+b+2])
    return data


def prompt(q):
    text=q['question']+'\n'+'\n'.join(f'{c}. {a}' for c,a in zip('ABCD',q['choices']))+'\nReply with only the letter A, B, C, or D.'
    return '<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n'+text+'<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n'


class Server:
    def __init__(self,model,tag):self.model=model;self.tag=tag
    def __enter__(self):
        self.port=free_port();self.logpath=ROOT/f'domain_server_{self.tag}.log';self.log=self.logpath.open('wb')
        env=os.environ.copy();backend=EXE.parent/'cuda_v12';env['GGML_BACKEND_PATH']=str(backend/'ggml-cuda.dll');env['PATH']=str(backend)+';'+env['PATH']
        args=[str(EXE),'--model',str(self.model),'--host','127.0.0.1','--port',str(self.port),'--gpu-layers','99',
              '--threads','8','--threads-batch','8','--ctx-size','1024','--parallel','1','--batch-size','256','--ubatch-size','128','--no-warmup']
        self.proc=subprocess.Popen(args,env=env,stdout=self.log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
        try:
            deadline=time.monotonic()+120
            while time.monotonic()<deadline:
                if self.proc.poll() is not None:raise RuntimeError(self.logpath.read_text(errors='replace')[-2500:])
                try:
                    if request(self.port,'/health',timeout=1).get('status')=='ok':return self
                except (OSError,TimeoutError):pass
                time.sleep(.25)
            raise TimeoutError('Owned server did not become ready')
        except BaseException:
            self.__exit__(None,None,None);raise
    def __exit__(self,*args):
        if self.proc.poll() is None:
            self.proc.terminate()
            try:self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:self.proc.kill();self.proc.wait(timeout=5)
        self.log.close()


def evaluate(model,tag,data,probabilities=False):
    rows=[]
    with Server(model,tag) as server:
        for q in data:
            body={'prompt':prompt(q),'n_predict':1,'temperature':0,'seed':619,'cache_prompt':False,
                  'grammar':'root ::= "A" | "B" | "C" | "D"','stream':False}
            if probabilities:body.update(n_probs=128,post_sampling_probs=False)
            result=request(server.port,'/completion',body,timeout=120);answer=result.get('content','').strip()
            row={'id':q['id'],'domain':q['domain'],'split':q['split'],'answer':answer,'expected':q['answer'],'correct':answer==q['answer']}
            if probabilities:row['probabilities']=result.get('completion_probabilities')
            rows.append(row)
            if len(rows)%16==0:print('DOMAIN_EVAL',tag,len(rows),flush=True)
    summary={}
    for domain in sorted(set(q['domain'] for q in data)):
        summary[domain]={}
        for split in ('calibration','heldout'):
            at=[r for r in rows if r['domain']==domain and r['split']==split]
            if at:summary[domain][split]={'correct':sum(r['correct'] for r in at),'n':len(at),'accuracy':sum(r['correct'] for r in at)/len(at)}
    return {'tag':tag,'file_bytes':Path(model).stat().st_size,'answers':rows,'summary':summary,'server_stopped':True}


def quantize(reader,selected,bits,tag,output):
    # The CLI conversion route was rejected because it also changed unselected tensors.
    from domain_native_quantize import quantize as exact_scope_quantize
    return exact_scope_quantize(reader,selected,bits,tag,output)


def run_baseline():
    data=questions();(OUT/'domain_quantization_questions.json').write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')
    result=evaluate(MODEL,'baseline',data,probabilities=True)
    (OUT/'domain_baseline_results.json').write_text(json.dumps(result,indent=2));print('DOMAIN_BASELINE',result['summary'],flush=True)


if __name__=='__main__':run_baseline()
