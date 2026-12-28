"""Make fresh comparison models from a local Q4_K_M. Windows, pinned llama.cpp C ABI only.
Run 'probe' -> 'native' and 'apw' in separate processes. No changes to v0.4 files.
"""
from pathlib import Path
import ast, ctypes as C, hashlib, json, os, subprocess, sys, time
import gguf
import numpy as np

W = Path(__file__).resolve().parent
G, P = W.parent, W.parent.parent
LAB = P/'research'/'comparison_01'
BIN = W/'apw-v04-fa-build'/'bin'
STUDIO = P/'runtime/windows-x64/bin'
MODEL = P/'models/Llama-3.1-8B-Instruct-Q4_K_M.gguf'
DRIVER = W/'apw_v04_experiment.py'
PRESETS = dict(Q3_K_S=11, IQ3_M=27, Q3_K_M=12, IQ3_XXS=23, IQ2_M=29)

def sha(f):
    with Path(f).open('rb') as h:return hashlib.file_digest(h,'sha256').hexdigest()

def load(f):return json.loads(f.read_text(encoding='utf-8-sig'))
def save(f,obj):
    with f.open('x',encoding='utf-8') as h:json.dump(obj,h,indent=2)

def environment(binary):
    env={k:v for k,v in os.environ.items() if not k.startswith('GGML_CUDA_VRAM') and k!='GGML_BACKEND_PATH'}
    cuda=Path(env.get('CUDA_PATH','C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.2'))
    env['PATH']=os.pathsep.join(map(str,[binary,cuda/'bin',cuda/'bin/x64',Path.home()/'AppData/Local/Programs/Ollama/lib/ollama/cuda_v12',env['PATH']]))
    env['GGML_CUDA_GRAPH_CACHE_LIMIT']='1'
    return env

def probe():
    out=LAB/'calibration'
    out.mkdir(parents=True)
    cal=next(ast.literal_eval(n.value) for n in ast.parse(DRIVER.read_text('utf8')).body if
             isinstance(n,ast.Assign) and getattr(n.targets[0],'id',None)=='CALIBRATION_EXAMPLES')
    source=gguf.GGUFReader(MODEL,mode='r')
    rows=[dict(name=t.name,shape=list(map(int,t.shape)),typ=int(t.tensor_type),size=int(t.n_bytes),absolute=int(t.data_offset),bits=3)
          for t in source.tensors if t.name.startswith('blk.') and len(t.shape)==2]
    assert len(rows)==224
    save(out/'config.json',dict(model=str(MODEL),examples=cal,matrices=rows,questions=[
        dict(id='dummy_0',domain='gen',question='What is 2+2?',expected='4',other='5')]))
    with (out/'probe.log').open('xb') as f:
        subprocess.run([str(STUDIO/'studio-probe.exe'),'config.json','result.json'],cwd=out,
            env=environment(STUDIO),stdout=f,stderr=subprocess.STDOUT,timeout=400,check=True)
    assert (out/'moments.bin').stat().st_size==sum(r['shape'][0] for r in rows)*4
    print('Activation moments',len(rows),sha(out/'moments.bin'),flush=True)

class Entry(C.Structure):
    _fields_=[('name',C.c_char_p),('data',C.c_void_p),('size',C.c_size_t)]
class Params(C.Structure):
    _fields_=[(k,C.c_int32) for k in ('nthread','ftype','output','embedding')]+[
        (k,C.c_bool) for k in ('allow_requantize','quantize_output_tensor','only_copy','pure','keep_split','dry_run')]+[
        ('imatrix',C.POINTER(Entry)),('kv',C.c_void_p),('tt',C.c_void_p),('prune',C.c_void_p),('max_buf',C.c_size_t)]

def quantize(tag):
    # The CLI calls llama_model_quantize with the same params. Refuse a different build.
    assert C.sizeof(Params)==64 and C.sizeof(Entry)==24 and Params.imatrix.offset==24
    assert sha(BIN/'llama.dll')=='38833e6dbb2719098ef46f51a11d05e45858a60d437f98041584a0b4146d5ca0'
    dirs=[os.add_dll_directory(str(d)) for d in (BIN,Path(os.environ.get('CUDA_PATH','C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.2'))/'bin/x64',Path.home()/'AppData/Local/Programs/Ollama/lib/ollama/cuda_v12') if d.is_dir()]
    lib=C.CDLL(str(BIN/'llama.dll'))
    lib.llama_model_quantize_default_params.restype=Params
    lib.llama_model_quantize.argtypes=[C.c_char_p,C.c_char_p,C.POINTER(Params)]
    lib.llama_model_quantize.restype=C.c_uint32
    rows=load(LAB/'calibration/config.json')['matrices']
    weights=np.fromfile(LAB/'calibration/moments.bin',dtype='<f4')
    assert len(rows)==224 and np.isfinite(weights).all() and (weights>0).all()
    entries=(Entry*(len(rows)+1))()
    at=0
    for i,row in enumerate(rows):
        size=row['shape'][0]
        entries[i]=Entry(row['name'].encode(),weights.ctypes.data+4*at,size)
        at+=size
    assert at==len(weights)
    params=lib.llama_model_quantize_default_params()
    assert params.quantize_output_tensor and not params.dry_run and not params.allow_requantize
    params.nthread=16
    params.allow_requantize=True
    params.ftype=PRESETS[tag]
    params.imatrix=entries
    dst=LAB/(tag+'.gguf')
    if dst.exists():raise FileExistsError(dst)
    rc=lib.llama_model_quantize(bytes(MODEL),bytes(dst),C.byref(params))
    if rc:raise RuntimeError(rc)
    reader=gguf.GGUFReader(dst,mode='r')
    assert len(reader.tensors)==292
    from collections import Counter
    save(LAB/(tag+'.json'),dict(bytes=dst.stat().st_size,types=Counter(t.tensor_type.name for t in reader.tensors),sha256=sha(dst)))

def native(tags):
    for tag in tags:
        if tag not in PRESETS:raise ValueError(tag)
        if (LAB/(tag+'.json')).exists():continue
        log=LAB/(tag+'-'+str(time.time_ns())+'.log')
        with log.open('xb') as f:
            rc=subprocess.run([sys.executable,'-B',str(Path(__file__).resolve()),'one',tag],cwd=LAB,env=environment(BIN),
                    timeout=1200,stdout=f,stderr=subprocess.STDOUT).returncode
        if rc:
            print(tag,'FAILED',rc,log.read_text(errors='replace')[-480:],flush=True)
            raise SystemExit(rc)
        print(tag,load(LAB/(tag+'.json')),flush=True)

def apw():
    # Redirect only the scratch directory. Do not run the old main or touch archived outputs.
    assert hashlib.sha256(DRIVER.read_text(encoding='utf8').encode()).hexdigest()=='ae15447d8da71f967a32914f22b39cabfa6b0174fa041e4f3bc81dbdfb566428'
    src=DRIVER.read_text(encoding='utf-8-sig')
    old='TMP = ASSETS / "v04_tmp"'
    assert src.count(old)==1
    tmp=LAB/'apw'
    if tmp.exists():raise FileExistsError(tmp)
    ns={'__file__':str(DRIVER),'__name__':'apw_comparison_build'}
    exec(compile(src.replace(old,'TMP = Path('+repr(str(tmp))+')'),str(DRIVER),'exec'),ns)
    # Reuse exactly the same per-column moments for the 80 eligible FFN tensors.
    rows=load(LAB/'calibration/config.json')['matrices']
    values=np.fromfile(LAB/'calibration/moments.bin',dtype='<f4')
    idx=0
    with (tmp/'moments.bin').open('xb') as f:
        for row in rows:
            stop=idx+row['shape'][0]
            if '.ffn_' in row['name'] and row['typ']==int(gguf.GGMLQuantizationType.Q4_K):
                values[idx:stop].tofile(f)
            idx=stop
    save(tmp/'v04_probe.result.json',load(LAB/'calibration/result.json'))
    models,packets=ns['prepare_all']()
    save(LAB/'apw.json',dict(models=models,packets=packets))

def align_bf16():
    """Add only the missing position factors and align the BPE tag in an isolated copy."""
    import struct
    from apw_compare_eval import validate_catalog
    src=LAB/'catalog_bf16.gguf'
    dst=LAB/'aligned_bf16.gguf'
    temp=dst.with_suffix('.partial')
    if dst.exists() or temp.exists():raise FileExistsError('Keep existing BF16 artifacts intact')
    validate_catalog(src,'catalog_bf16')
    g=gguf.GGUFReader(src,mode='r')
    q=gguf.GGUFReader(MODEL,mode='r')
    rope=next(t for t in q.tensors if t.name=='rope_freqs.weight')
    assert rope.tensor_type.name=='F32' and rope.n_bytes==256
    assert g.fields['GGUF.version'].contents()==3 and g.alignment==32
    last=g.tensors[-1].field
    used=int(last.offset)+sum(t.nbytes for t in last.parts)
    length=src.stat().st_size-int(g.data_offset)
    assert length%32==0 and 0<=g.data_offset-used<32
    rawhash=hashlib.sha256()
    newhash=hashlib.sha256()
    payload=hashlib.sha256()
    with src.open('rb') as old, temp.open('xb') as new:
        prefix=old.read(g.data_offset)
        rawhash.update(prefix)
        head=bytearray(prefix[:used])
        assert struct.unpack_from('<Q',head,8)==(291,)
        struct.pack_into('<Q',head,8,292)
        pre=g.fields['tokenizer.ggml.pre']
        i=pre.offset+sum(t.nbytes for t in pre.parts[:-1])
        assert head[i:i+9]==b'smaug-bpe'
        head[i:i+9]=b'llama-bpe'
        head.extend(b''.join(bytes(t) for t in rope.field.parts[:-1]))
        head.extend(struct.pack('<Q',length))
        head.extend(bytes((-len(head))%32))
        new.write(head)
        newhash.update(head)
        while chunk:=old.read(8<<20):
            rawhash.update(chunk)
            payload.update(chunk)
            newhash.update(chunk)
            new.write(chunk)
        assert rawhash.hexdigest()=='ac84ede971a0e3002acc627bdc9a249a1e7a7a4d76c590088ef15216ceb33e99'
        new.write(rope.data.tobytes())
        newhash.update(rope.data.tobytes())
    validate_catalog(temp,'aligned_bf16')
    check=gguf.GGUFReader(temp,mode='r')
    assert check.data_offset==len(head)
    for before,after in zip(g.tensors,check.tensors):
        assert (before.name,before.tensor_type,before.n_bytes)==(after.name,after.tensor_type,after.n_bytes)
        assert after.data_offset-check.data_offset==before.data_offset-g.data_offset
    del check,after
    temp.rename(dst)
    meta=dict(sha256=newhash.hexdigest(),source_sha256=rawhash.hexdigest(),payload_sha256=payload.hexdigest(),
              data_bytes=length,data_offset=len(head),rope_sha256=hashlib.sha256(rope.data.tobytes()).hexdigest())
    save(LAB/'aligned_bf16.json',meta)
    print(meta,flush=True)

if __name__=='__main__':
    LAB.mkdir(parents=True,exist_ok=True)
    cmd=sys.argv[1]
    if cmd=='probe':probe()
    elif cmd=='native':native(sys.argv[2:] or PRESETS)
    elif cmd=='one':quantize(sys.argv[2])
    elif cmd=='apw':apw()
    elif cmd=='align':align_bf16()
    else:raise ValueError(cmd)
