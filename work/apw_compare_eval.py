"""Local comparison runner. Build a separate executable. Each model/phase records a completion marker."""
import random, statistics, sqlite3, math
from tokenizers import Tokenizer
from apw_compare_build import LAB, G, W, P, BIN, MODEL, load, save, sha, environment, PRESETS, sys, subprocess, time, np, gguf

OUT=LAB/'measure'
EXE=LAB/'compare.exe'
TOK=P/'research/snapshot/work/vram_pack/tokenizer.json'
SUITE=G/'outputs/apw_compare_questions.json'
APW=dict(plain='ffn80_q3im_q6q4',mix850='q6_to_q4_only',mix700='q6_to_q4_only',uniform='ffn80_q2im',ffn3='ffn80_q3im')
TAGS=['ref','stock',*PRESETS,*APW,'catalog_IQ3_M','catalog_Q3_K_M','catalog_bf16','aligned_bf16']

def compile_runner(short=False):
    src=(W/'apw_controls_runner.cpp').read_text('utf-8-sig')
    anchor='std::vector<llama_token> answer;'
    assert src.count(anchor)==1
    src=src.replace(anchor,'''if (cfg.contains("choice_ids")) {
                std::vector<float> vals;
                for (int id : cfg.at("choice_ids").get<std::vector<int>>()) {
                    if (id < 0 || id >= nv) throw std::runtime_error("Bad choice");
                    vals.push_back(logits[id]);
                }
                result["runs"].push_back({{"id",request["id"]},{"choices",vals},{"greedy",token}});
                continue;
            }
            '''+anchor)
    if short:
        src=src.replace('{"tokens", answer},','{"tokens", answer}, {"ended", stop && llama_vocab_is_eog(vocab, token)},')
        src=src.replace('            save();\n            std::cout << "CTRL_RUN', '            std::cout << "CTRL_RUN')
        assert '"ended"' in src
    stem='short' if short else 'compare'
    (LAB/(stem+'.cpp')).write_text(src,encoding='utf8')
    build=(W/'apw_v04_fa_build.cmd').read_text().splitlines()
    cmd='\n'.join(['@echo off', 'cd /d "'+str(G)+'"',build[3],build[4],*build[build.index('cl /nologo /O2 /EHsc /std:c++17 /MD ^'):]])
    cmd=cmd.replace(r'work\apw-v04-fa-build\apw_controls_runner_fa.obj',str(LAB/'compare.obj')).replace(
        r'work\apw-v04-fa-build\bin\apw-controls-runner-fa.exe',str(EXE)).replace(r'work\apw_controls_runner.cpp',str(LAB/'compare.cpp'))
    assert str(EXE) in cmd and 'cmake' not in cmd
    (LAB/'build.cmd').write_text(cmd.replace('compare.',stem+'.')+'\n')
    subprocess.run(['cmd.exe','/d','/c',str(LAB/'build.cmd')],cwd=LAB,timeout=90,check=True)

def questions():
    rng=random.Random(78031)
    items=[]
    db=sqlite3.connect(':memory:')
    db.execute('create table t(x integer)')
    for domain in ['SQL','Python','Arithmetic','Ordering']:
        keys=list(range(4))*32
        rng.shuffle(keys)
        for i,key in enumerate(keys):
            k=i%4
            vals=rng.sample(range(1,17),6)
            a,b,c,d,e,f=vals
            if domain=='SQL':
                arr=[a,b,c,None,a,d,e]
                db.execute('delete from t')
                db.executemany('insert into t values (?)',[(v,) for v in arr])
                query=['SELECT COUNT(DISTINCT x) FROM t WHERE x < '+str(f),
                       'SELECT SUM(x) FROM t WHERE x >= '+str(b),
                       'SELECT COUNT(*) FROM t WHERE x IS NULL OR x > '+str(c),
                       'SELECT MAX(x) FROM t WHERE x <= '+str(d)][k]
                q='The only column of t is x (integer). Its rows are '+', '.join('NULL' if v is None else str(v) for v in arr)+'. What does this SQL return?\n'+query
                ans=db.execute(query).fetchone()[0]
            elif domain=='Python':
                exp=['sum(v[1:4])','v[-2] + v[0]','len([x for x in v if x % 2 == 0])','sorted(v)[2]'][k]
                q=f'In Python 3, v = {vals}. What is the value of {exp}?'
                ans=[sum(vals[1:4]),e+a,sum(x%2==0 for x in vals),sorted(vals)[2]][k]
            elif domain=='Arithmetic':
                exp=[f'{a} + {b} * {c}',f'({a} + {b}) * {c}',f'{a*10+b} minus {c} plus {d}',f'the remainder of {a*10+b} divided by {c+2}'][k]
                q='What is '+exp+'?'
                ans=[a+b*c,(a+b)*c,a*10+b-c+d,(a*10+b)%(c+2)][k]
            else:
                names=rng.sample('Anna Ben Chen Dora Eve Finn Greg Hana Ivan Jane Kai Luis Mona Noah Omar Pia'.split(),5)
                facts=[names[j]+' finished before '+names[j+1]+'.' for j in range(4)]
                rng.shuffle(facts)
                q=' '.join(facts)+' Who finished '+['first','second','third','last'][k]+' among these five?'
                ans=names[[0,1,2,4][k]]
            if domain=='Ordering':
                choices=rng.sample([v for v in names if v!=ans],3)
            else:
                choices=rng.sample([j for j in range(max(0,ans-3),ans+4) if j!=ans],3)
            choices.insert(key,ans)
            assert choices[key]==ans and len(set(choices))==4
            items.append(dict(id=f'{domain}_{i:03}',domain=domain,question=q,options=choices,key='ABCD'[key]))
    assert len(set(v['question'] for v in items))==len(items)
    rng.shuffle(items)
    return items

def config(tag,phase,model):
    tok=Tokenizer.from_file(str(TOK))
    enc=lambda s:tok.encode(s,add_special_tokens=False).ids
    speed=phase in ('speed','repeat')
    kv='f32' if tag=='ref' else 'q8_0'
    req=[]
    cfg=dict(model=str(model),adapters=[],context=8192 if speed else 512,batch=1536 if speed else 512,ubatch=512 if speed else 256,
         type_k=kv,type_v=kv,flash_attn='off' if tag=='ref' else 'on',warm_tokens=8,requests=req,teacher_force=phase=='tf',
         new_tokens=128 if speed else 1,stop_eos=False)
    prose=enc(load(G/'outputs/apw_v03_eval_dataset.json')['diverse_prose'])
    if speed:
        for i in range(5):req.append(dict(id=f'decode_{i}',profile=2,tokens=[128000]+prose[:1023]))
    elif phase=='tf':
        for offset in [0,384,768,1152]:
            ids=prose[offset:offset+383]
            assert len(ids)==383
            row=dict(id=f'prose_{offset}',profile=2,tokens=[128000]+ids[:255],target_tokens=ids[255:],save_logits=str(OUT/f'{tag}-{offset}.bin'))
            if tag!='ref':row.update(ref_logits=str(OUT/f'ref-{offset}.bin'))
            req.append(row)
    elif phase in ('quiz','short'):
        if phase=='quiz':cfg.update(choice_ids=[enc(c)[0] for c in 'ABCD'])
        else:cfg.update(stop_eos=True,new_tokens=6)
        for item in load(SUITE):
            body=item['question']+'\n'+'\n'.join(f'{c}. {v}' for c,v in zip('ABCD',item['options']))+'\nAnswer with just the letter A, B, C or D.'
            if phase=='short':
                form='name' if item['domain']=='Ordering' else 'integer'
                body=item['question']+'\nReply with only the '+form+', without punctuation or explanation.'
            ids=[128000,128006]+enc('user')+[128007]+enc('\n\n'+body)+[128009,128006]+enc('assistant')+[128007]+enc('\n\n')
            req.append(dict(id=item['id'],profile=2,tokens=ids))
    else:raise ValueError(phase)
    return cfg

def validate_catalog(model,tag):
    src=gguf.GGUFReader(MODEL,mode='r')
    test=gguf.GGUFReader(model,mode='r')
    expected={x.name:tuple(x.shape) for x in src.tensors}
    assert len(expected)==len(src.tensors)==292
    if tag=='catalog_bf16':
        assert model.stat().st_size==16068891296
        assert expected.pop('rope_freqs.weight')==(64,)
        assert test.fields['tokenizer.ggml.pre'].contents()=='smaug-bpe'
    if tag.endswith('bf16'):
        assert all(x.tensor_type.name==('BF16' if len(x.shape)==2 else 'F32') for x in test.tensors)
    assert len(test.tensors)==len(expected) and {x.name:tuple(x.shape) for x in test.tensors}==expected
    for k in ['general.architecture','llama.block_count','llama.embedding_length','llama.rope.freq_base',
              'llama.rope.dimension_count','tokenizer.ggml.bos_token_id','tokenizer.ggml.eos_token_id']:
        assert src.fields[k].contents()==test.fields[k].contents(),k
    for k in ['tokenizer.ggml.tokens','tokenizer.ggml.merges','tokenizer.ggml.token_type']:
        a,b=src.fields[k],test.fields[k]
        assert len(a.data)==len(b.data) and all(bytes(a.parts[i])==bytes(b.parts[j]) for i,j in zip(a.data,b.data)),k
    if tag=='aligned_bf16':
        rope=lambda g:next(t for t in g.tensors if t.name=='rope_freqs.weight').data
        assert np.array_equal(rope(src),rope(test))
        assert test.fields['tokenizer.ggml.pre'].contents()==src.fields['tokenizer.ggml.pre'].contents()

def compare(tag,phase):
    assert tag in TAGS
    mark=OUT/f'{tag}-{phase}.json'
    if mark.exists():return
    model=MODEL if tag in ['ref','stock'] else LAB/'apw'/(APW[tag]+'.gguf') if tag in APW else LAB/(tag+'.gguf')
    if not model.exists() or (tag in PRESETS and not (LAB/(tag+'.json')).exists()) or (tag in APW and not (LAB/'apw.json').exists()):
        print('Awaiting build or download',tag,flush=True)
        return
    if tag.startswith('catalog_') or tag=='aligned_bf16':validate_catalog(model,tag)
    cfg=config(tag,phase,model)
    root=OUT/f'{tag}-{phase}-{time.time_ns()}'
    root.mkdir()
    save(root/'config.json',cfg)
    env=environment(BIN)
    mix=tag.startswith('mix')
    if mix:env.update(GGML_CUDA_VRAM_DIR=str(LAB/'apw'/('apw_v04_'+tag)),GGML_CUDA_VRAM_PREFILL='stock',GGML_CUDA_VRAM_DECODE='q8')
    gpu=list(map(int,subprocess.check_output(['nvidia-smi','--query-gpu=memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True,timeout=15).splitlines()[0].split(',')))
    if gpu[0]<(18100 if tag.endswith('bf16') else 7950):raise RuntimeError(('Insufficient headroom',tag,gpu))
    runner=LAB/'short.exe' if phase=='short' else EXE
    with (root/'run.log').open('xb') as f:
        rc=subprocess.run([str(runner),'config.json','raw.json'],cwd=root,env=env,stdout=f,stderr=subprocess.STDOUT,timeout=600)
    if rc.returncode:raise RuntimeError((root/'run.log').read_text(errors='replace')[-700:])
    raw=load(root/'raw.json')
    runs=raw['runs']
    assert raw['status']=='completed' and [v['id'] for v in runs]==[v['id'] for v in cfg['requests']]
    if phase in ('speed','repeat'):
        assert all(r['decode_steps']==127 for r in runs)
        value=statistics.median(r['tokens_per_second'] for r in runs)
    elif phase=='tf':
        value=statistics.mean(r['mean_nll'] for r in runs)
    elif phase=='short':
        value=sum(r['ended'] and r['text'].strip()==str(q['options']['ABCD'.index(q['key'])]) for r,q in zip(runs,load(SUITE)))
    else:
        value=sum('ABCD'[np.argmax(r['choices'])]==q['key'] for r,q in zip(runs,load(SUITE)))
    save(mark,dict(folder=root.name,gpu_before=gpu,exe=sha(runner),value=value))
    print(phase,tag,value,raw['continuous_vram']['continuous_peak_local'],flush=True)

if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    mode=sys.argv[1]
    if mode=='build':compile_runner()
    elif mode=='buildshort':compile_runner(True)
    elif mode=='questions':
        items=questions()
        save(SUITE,items)
    else:
        tags=sys.argv[2:] or TAGS.copy()
        random.Random(8021).shuffle(tags)
        if 'ref' in tags:tags.remove('ref');tags.insert(0,'ref')
        for phase in mode.split(','):
            for tag in tags:compare(tag,phase)
