"""Recompute scores and divergence from local raw data, export only public measurements."""
from apw_compare_eval import *
from functools import lru_cache
from collections import Counter
import json, hashlib

PUB=G/'outputs/apw_compare_results.json'
QUEST=load(SUITE)
DOMAINS=('SQL','Python','Arithmetic','Ordering')
OFFSETS=(0,384,768,1152)
LABELS={'ref':'Q4_K_M · F32 KV','stock':'Q4_K_M','plain':'APW GGUF','uniform':'FFN Q2im','ffn3':'FFN Q3im',
        'mix700':'APW mix700','mix850':'APW mix850','catalog_bf16':'Public BF16','aligned_bf16':'BF16 + RoPE','catalog_Q3_K_M':'Public Q3_K_M','catalog_IQ3_M':'Public IQ3_M'}
ORDER=['catalog_bf16','aligned_bf16','ref','stock','catalog_Q3_K_M','catalog_IQ3_M','Q3_K_M','IQ3_M','Q3_K_S','IQ3_XXS','IQ2_M','ffn3','plain','uniform','mix700','mix850']
assert set(TAGS)==set(ORDER) and len(QUEST)==512 and QUEST==questions()
assert all(Counter(q['key'] for q in QUEST if q['domain']==d)==dict.fromkeys('ABCD',32) for d in DOMAINS)
def distribution(vals):
    return dict(samples=vals,median=statistics.median(vals),minimum=min(vals),maximum=max(vals))

@lru_cache(maxsize=None)
def digest(f):return sha(f)

def model_info(tag,rehash):
    src=MODEL if tag in ['ref','stock'] else LAB/'apw'/(APW[tag]+'.gguf') if tag in APW else LAB/(tag+'.gguf')
    size=src.stat().st_size
    info=dict(file_bytes=size,disk_bytes=size)
    if rehash:info['sha256']=digest(src)
    if tag.startswith('mix'):
        root=LAB/'apw'/('apw_v04_'+tag)
        meta=load(root/'manifest.json')
        assert meta['no_t128'] and len(meta['records'])==80
        assert sum(meta['counts'].values())==18350080 and not meta['counts']['1']
        for entry in meta['records']:
            f=root/(entry['name']+'.lvw')
            assert f.stat().st_size==entry['bytes']
            if rehash:assert digest(f)==entry['sha256']
        assert meta['total_bytes']==sum(x['bytes'] for x in meta['records'])
        info.update(packet_manifest_sha256=digest(root/'manifest.json'),packet_bytes=meta['total_bytes'],groups=meta['counts'],
            disk_bytes=size+meta['total_bytes'],hypothetical_bytes_without_duplicates=size+meta['total_bytes']-2642411520)
    if tag in PRESETS and rehash:assert info['sha256']==load(LAB/(tag+'.json'))['sha256']
    if tag=='aligned_bf16':
        meta=load(LAB/'aligned_bf16.json')
        if rehash:assert info['sha256']==meta['sha256']
        info['alignment']=meta
    if tag=='catalog_bf16' and rehash:assert info['sha256']=='ac84ede971a0e3002acc627bdc9a249a1e7a7a4d76c590088ef15216ceb33e99'
    return src,info

def logp(x):
    x=x.astype('float64')
    assert np.isfinite(x).all()
    x-=x.max(1,keepdims=True)
    return x-np.log(np.exp(x).sum(1,keepdims=True))

def mem(tag,i):
    f=OUT/f'{tag}-{i}.bin'
    assert f.stat().st_size==128*128256*4
    return np.memmap(f,dtype='<f4',mode='r',shape=(128,128256))
def score(tf,tag,refs):
    stats=[]
    for i,row,ask in zip(OFFSETS,tf['runs'],tf['config']['requests']):
        assert ask['id']==row['id']==f'prose_{i}' and row['steps']==128
        targets=np.array(ask['target_tokens'])
        logits=mem(tag,i)
        ref_arrays={ref:mem(ref,i) for ref in refs}
        s=dict(nll=0.,kl={ref:0. for ref in refs},top1={ref:0 for ref in refs},offset=i,sha256=digest(OUT/f'{tag}-{i}.bin'))
        for j in range(0,128,16):
            curr=logp(logits[j:j+16])
            s['nll']-=float(curr[np.arange(16),targets[j:j+16]].sum())/128
            for ref,arr in ref_arrays.items():
                base=logp(arr[j:j+16])
                s['kl'][ref]+=float(np.sum(np.exp(base)*(base-curr)))/128
                s['top1'][ref]+=int(np.sum(base.argmax(1)==curr.argmax(1)))
        assert abs(s['nll']-row['mean_nll'])<1e-7
        assert abs(s['kl']['ref']-row.get('mean_kl',0))<1e-7 and s['top1']['ref']==row.get('top1_match',128)
        stats.append(s)
    return dict(windows=stats,mean_nll=statistics.mean(r['nll'] for r in stats),
                kl={key:statistics.mean(r['kl'][key] for r in stats) for key in refs},
                top1={key:sum(r['top1'][key] for r in stats) for key in refs})
def counts(outcomes,baseline):
    def by(ids):
        z=dict(correct=sum(outcomes[i] for i in ids),lost=sum(baseline[i] and not outcomes[i] for i in ids),
               gained=sum(outcomes[i] and not baseline[i] for i in ids))
        assert z['correct']==sum(baseline[i] for i in ids)+z['gained']-z['lost']
        return z
    return dict(**by(range(512)),by_domain={d:by([i for i,q in enumerate(QUEST) if q['domain']==d]) for d in DOMAINS},
                passed=''.join('1' if x else '0' for x in outcomes))
def summarize(tags,rehash=True):
    assert 'stock' in tags and 'ref' in tags
    refs=['ref','stock']+[k for k in ('catalog_bf16','aligned_bf16') if k in tags]
    base={}
    rows={}
    for tag in ['stock']+[t for t in tags if t!='stock']:
        model,r=model_info(tag,rehash)
        r.update(label=LABELS.get(tag,tag),runs={},source='BF16 with Q4 RoPE and BPE tag' if tag=='aligned_bf16' else 'catalog' if tag.startswith('catalog_') else
                 'llama.cpp from Q4' if tag in PRESETS else 'APW from Q4' if tag in APW else 'local Q4')
        for phase in ['repeat','tf','quiz','short']:
            mark=load(OUT/f'{tag}-{phase}.json')
            f=OUT/mark['folder']/'raw.json'
            raw=load(f)
            assert mark['exe']==digest(LAB/'short.exe' if phase=='short' else EXE)
            assert raw['config']==config(tag,phase,model)
            assert raw['status']=='completed' and [x['id'] for x in raw['runs']]==[q['id'] for q in raw['config']['requests']]
            assert raw['warmed']['sidecar_tensors']==(80 if tag.startswith('mix') else 0)
            runs=raw['runs']
            r['runs'][phase]=dict(raw_sha256=digest(f),gpu_before_mib_utilization=mark['gpu_before'])
            if phase=='repeat':
                assert all(x['decode_steps']==127 and abs(x['tokens_per_second']-127/x['decode_s'])<1e-8 for x in runs)
                r['speed']=distribution([x['tokens_per_second'] for x in runs])
                r['ttft_ms']=distribution([x['first_token_s']*1000 for x in runs])
                r['peak_bytes']=raw['continuous_vram']['continuous_peak_local']
                assert r['speed']['median']==mark['value']
            elif phase=='tf':r['teacher']=score(raw,tag,refs)
            else:
                if phase=='quiz':
                    opts=''.join('ABCD'[np.argmax(x['choices'])] for x in runs)
                    assert all(np.isfinite(x['choices']).all() for x in runs)
                    ok=[x==q['key'] for x,q in zip(opts,QUEST)]
                else:
                    ok=[x['ended'] and x['text'].strip()==str(q['options']['ABCD'.index(q['key'])]) for x,q in zip(runs,QUEST)]
                if tag=='stock':base[phase]=ok
                r[phase]=counts(ok,base[phase])
                assert r[phase]['correct']==mark['value']
                if phase=='quiz':r[phase].update(predictions=opts,letters=Counter(opts))
                else:r[phase].update(unfinished=sum(not x['ended'] for x in runs))
        print(tag,r['disk_bytes'],r['peak_bytes'],round(r['speed']['median'],1),round(r['ttft_ms']['median'],1),
              round(r['teacher']['kl']['ref'],4),r['short']['correct'],r['quiz']['correct'],flush=True)
        rows[tag]=r
    files=[EXE,LAB/'short.exe',BIN/'llama.dll',BIN/'ggml-cuda.dll',W/'apw_controls_runner.cpp',W/'apw_v04_experiment.py',
           TOK,LAB/'calibration/moments.bin',SUITE,G/'outputs/apw_v03_eval_dataset.json']
    if rehash and 'aligned_bf16' in rows and 'catalog_bf16' in rows:
        assert rows['aligned_bf16']['alignment']['source_sha256']==rows['catalog_bf16']['sha256']
    return dict(title='Adaptive Packed Weights · Comparison 01',author='Volodymyr Moskvin, Conus Vision · info@conus.vision',
            model='Llama 3.1 8B Instruct',gpu='RTX 4090',rehashed_weights=rehash,sha256={f.name:digest(f) for f in files},
            protocol=dict(peak='DXGI local peak bytes, context 8192',speed='5 x 1024 prompt + 128 greedy tokens, 127 timed steps',
              kv='Q8_0 with FA except ref (F32 without FA)',teacher='4 x 256 prefix + 128 forced steps, KL(reference || candidate) nats',
              short='6 token cap, EOG required, exact match after whitespace trim',quiz='highest first logit among A B C D',
              pairs='stock Q4_K_M, Q8_0 KV, FA on',mask='passed and predictions follow apw_compare_questions.json order'),
            rows={t:rows[t] for t in ORDER if t in rows})
if __name__=='__main__':
    subset='--partial' in sys.argv
    tags=[t for t in ORDER if not subset or all((OUT/f'{t}-{k}.json').exists() for k in ('repeat','tf','quiz','short'))]
    data=summarize(tags,rehash='--traces-only' not in sys.argv)
    dst=LAB/'cohort.json' if subset else PUB
    serialized=json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n'
    if '--check' in sys.argv:assert dst.read_text('utf8')==serialized
    else:dst.write_text(serialized,encoding='utf8')
