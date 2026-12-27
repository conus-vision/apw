"""Rebuild GGUF while copying every unselected tensor byte for byte."""
import ctypes as ct
import struct,gc,os
from pathlib import Path
import numpy as np
import gguf
from speculative_full_model import EXE,MODEL,ROOT

_dll_dirs=[]
if os.name=='nt':
    for directory in [ROOT/'quantizer',EXE.parent]:
        if directory.is_dir():_dll_dirs.append(os.add_dll_directory(str(directory)))
_lib=ct.CDLL(os.environ.get('LLAMA_VRAM_QUANTIZER_DLL',str(EXE.parent/'ggml-base.dll')))
_lib.ggml_quantize_chunk.argtypes=[ct.c_int,ct.c_void_p,ct.c_void_p,ct.c_int64,ct.c_int64,ct.c_int64,ct.c_void_p]
_lib.ggml_quantize_chunk.restype=ct.c_size_t
_lib.ggml_type_name.argtypes=[ct.c_int];_lib.ggml_type_name.restype=ct.c_char_p
_lib.ggml_type_size.argtypes=[ct.c_int];_lib.ggml_type_size.restype=ct.c_size_t


def cached_tensor(t,bits):
    target=gguf.GGMLQuantizationType.Q3_K if bits==3 else gguf.GGMLQuantizationType.Q2_K
    bs,size=gguf.GGML_QUANT_SIZES[target]
    assert _lib.ggml_type_name(int(target)).decode().lower()==target.name.lower()
    assert _lib.ggml_type_size(int(target))==size and bs==256
    cache=ROOT/'domain_quant_cache';cache.mkdir(exist_ok=True)
    path=cache/f'{t.name}_{target.name}.bin';expected=t.n_elements//bs*size
    if path.exists():assert path.stat().st_size==expected;return path,target
    # The cache is private to this fixed original checkpoint, never used for another.
    temp=path.with_suffix('.partial');cols=int(t.shape[0]);rows=int(t.shape[1])
    with temp.open('wb') as out:
        for row in range(0,rows,128):
            a=np.ascontiguousarray(gguf.quants.dequantize(t.data[row:row+128],t.tensor_type),np.float32)
            n=len(a);dest=np.empty(n*cols//bs*size,np.uint8)
            written=_lib.ggml_quantize_chunk(int(target),a.ctypes.data,dest.ctypes.data,0,n,cols,None)
            assert written==len(dest);out.write(dest.tobytes())
    assert temp.stat().st_size==expected;temp.replace(path)
    return path,target


def quantize(reader,selected,bits,tag,output):
    output=Path(output).resolve();assert output.parent==ROOT.resolve() and output!=MODEL.resolve()
    selected=set(selected);assert selected and all(n in {t.name for t in reader.tensors} for n in selected)
    cache={t.name:cached_tensor(t,bits) for t in reader.tensors if t.name in selected}
    with MODEL.open('rb') as source:header=bytearray(source.read(reader.data_offset))
    assert header[:4]==b'GGUF'
    cursor=0;plan=[]
    for t in reader.tensors:
        cursor=(cursor+31)//32*32
        path,typ=cache.get(t.name,(None,t.tensor_type));size=path.stat().st_size if path else t.n_bytes
        p=t.field.offset+8+len(t.name.encode())+4+8*len(t.shape)
        struct.pack_into('<IQ',header,p,int(typ),cursor);plan.append((t,path,typ,cursor,size));cursor+=size
    with output.open('wb') as dest,MODEL.open('rb') as source:
        dest.write(header)
        for t,path,typ,offset,size in plan:
            gap=reader.data_offset+offset-dest.tell();assert gap>=0;dest.write(bytes(gap))
            if path:
                with path.open('rb') as part:
                    while data:=part.read(16*1024*1024):dest.write(data)
            else:
                source.seek(t.data_offset);remaining=t.n_bytes
                while remaining:
                    data=source.read(min(remaining,16*1024*1024));assert data;dest.write(data);remaining-=len(data)
    converted=gguf.GGUFReader(output);other={t.name:t for t in converted.tensors};changed=[];unchanged=0
    for t in reader.tensors:
        got=other[t.name]
        if t.name not in selected:
            assert got.tensor_type==t.tensor_type and np.array_equal(got.data,t.data),t.name;unchanged+=1
        else:
            assert got.tensor_type==cache[t.name][1]
            # Verify format decoding and measure distortion on the first 128 rows.
            a=gguf.quants.dequantize(t.data[:128],t.tensor_type);b=gguf.quants.dequantize(got.data[:128],got.tensor_type)
            assert a.shape==b.shape and np.isfinite(b).all()
            changed.append({'name':t.name,'source_type':t.tensor_type.name,'target_type':got.tensor_type.name,
                            'source_bytes':t.n_bytes,'target_bytes':got.n_bytes,
                            'sample_relative_mse':float(np.mean((a-b)**2)/(np.mean(a*a)+1e-30))})
    del other,converted;gc.collect()
    return {'selected_tensors':changed,'unselected_tensors_bit_exact':unchanged,'file_bytes':output.stat().st_size,
            'source_file_bytes':MODEL.stat().st_size,'saving_pct':100*(1-output.stat().st_size/MODEL.stat().st_size)}
