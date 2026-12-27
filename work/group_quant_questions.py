"""Freeze fresh heldout questions before mixed group candidate evaluation."""
import json,io,contextlib
from domain_quantization_pilot import questions
from speculative_full_model import OUT

def dataset():
    path=OUT/'group_quant_questions.json'
    if path.exists():return json.loads(path.read_text())
    data=[q for q in questions() if q['split']=='calibration']
    def add(domain,text,answer):
        i=sum(q['id'].startswith('fresh_'+domain) for q in data)
        data.append(dict(id=f'fresh_{domain}_{i}',domain=domain,split='heldout',question=text,choices=[str(answer),'unused1','unused2','unused3'],answer='A'))
    codes=[]
    for k in range(2,6):
        codes.extend([
          f'a=list(range({k+4})); print(a[-3:])',
          f'print(sum(x for x in range({k+6}) if x % 3 == 0))',
          f'd={{x:x*x for x in range({k})}}; print(d[{k-1}])',
          f'a=[{k},{k+1},{k+2}]; b=list(a); b.pop(); print(len(a), len(b))',
          f'print({k+8} // 3, {k+8} % 3)',
          f'print("abca".replace("a", "x", {k-1}))',
          f'print(len(set([{k},{k+1},{k},{k+2},{k+1}])))',
          f'print([x+{k} for x in range(3)])'])
    for code in codes:
        out=io.StringIO()
        with contextlib.redirect_stdout(out):exec(code,{'__builtins__':__builtins__})
        add('programming','What does this Python 3 code print?\n'+code,out.getvalue().strip())
    for i in range(8):
        x=120+20*i;p=10+5*(i%3)
        add('arithmetic',f'What is {p} percent of {x}?',x*p//100 if x*p%100==0 else x*p/100)
        speed=30+6*i;hours=2+i%3
        add('arithmetic',f'A vehicle travels at {speed} kilometers per hour for {hours} hours. How many kilometers does it travel?',speed*hours)
        count=3+i;cost=7+i
        add('arithmetic',f'One notebook costs {cost} dollars. You buy {count} notebooks and pay with {cost*count+19} dollars. How many dollars of change do you get?',19)
        ratio=4+i;times=3+i%4
        add('arithmetic',f'A recipe uses {ratio} eggs for one cake. How many eggs are needed for {times} cakes?',ratio*times)
    facts=[('What is the capital of Norway?','Oslo'),('What is the capital of Vietnam?','Hanoi'),('Which element has the chemical symbol W?','Tungsten'),
      ('Who wrote Frankenstein?','Mary Shelley'),('In which year was the Battle of Hastings?','1066'),('What is the capital of Portugal?','Lisbon'),
      ('Which planet has the Great Red Spot?','Jupiter'),('What is the chemical symbol for gold?','Au'),('Who wrote The Odyssey?','Homer'),
      ('What is the largest bone in the human body?','Femur'),('What is the capital of Iceland?','Reykjavik'),('Which element has atomic number 1?','Hydrogen'),
      ('Who painted The Starry Night?','Vincent van Gogh'),('Which country is home to the city of Kyoto?','Japan'),('What is the capital of Argentina?','Buenos Aires'),
      ('What is the SI unit of frequency?','Hertz'),('Who wrote The Old Man and the Sea?','Ernest Hemingway'),('In which year did the Berlin Wall fall?','1989'),
      ('Which country contains the city of Alexandria on the Mediterranean coast?','Egypt'),('What is the capital of Thailand?','Bangkok'),
      ('What is the chemical symbol for silver?','Ag'),('What is the largest planet in the Solar System?','Jupiter'),('Who wrote The Hobbit?','J. R. R. Tolkien'),
      ('What is the capital of Peru?','Lima'),('What is the square root of 144?','12'),('What is the chemical symbol for sodium?','Na'),
      ('What is the capital of New Zealand?','Wellington'),('Who wrote Hamlet?','William Shakespeare'),('What is the capital of South Korea?','Seoul'),
      ('What is the hardest mineral on the Mohs scale?','Diamond'),('Which country has the city of Barcelona?','Spain'),('Who wrote The Stranger?','Albert Camus')]
    for text,answer in facts:add('general_knowledge',text,answer)
    assert len(data)==144 and len({q['id'] for q in data})==144
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8');return data

if __name__=='__main__':print('FROZEN_QUESTIONS',len(dataset()))
