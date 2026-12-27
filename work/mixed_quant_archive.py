"""Reference MXC1 container and indexed CPU block decoder. No GPU kernel yet."""
import io,json,struct,bisect
import numpy as np,zstandard as zstd
from mixed_quant_codec import METHODS,FRAME,encode_frame,decode_frame

INDEX=struct.Struct('<QQ')

def pack(header,segments,arrays,method,models,native_bytes,chunk_blocks=16384):
    used={k:v.tolist() for k,v in models.items() if k in {s['type'] for s in segments}} if method in ('hybrid','context_rans') else {}
    spec=dict(version=1,native_bytes=native_bytes,segments=segments,models=used,chunk_blocks=chunk_blocks,zero_fill_gaps=True)
    encoded_spec=zstd.ZstdCompressor(level=9).compress(json.dumps(spec,separators=(',',':')).encode())
    hm=method if method not in ('hybrid','context_rans') else 'raw_zstd3'
    frames=[(0,encode_frame(np.frombuffer(header,np.uint8).reshape(-1,1),'HEADER',hm,{}))]
    for segment,raw in zip(segments,arrays):
        assert raw.nbytes==segment['bytes'] and raw.shape[1]==segment['block']
        for begin in range(0,len(raw),chunk_blocks):
            part=raw[begin:begin+chunk_blocks]
            if method=='hybrid':frame=min((encode_frame(part,segment['type'],m,models) for m in METHODS[:-1]),key=len)
            else:frame=encode_frame(part,segment['type'],method,models)
            frames.append((segment['offset']+begin*segment['block'],frame))
    offsets=[];pos=0
    for decoded,frame in frames:offsets.append(INDEX.pack(pos,decoded));pos+=len(frame)
    return b'MXC1'+struct.pack('<I',len(encoded_spec))+encoded_spec+struct.pack('<I',len(frames))+b''.join(offsets)+b''.join(f for _,f in frames)

class Archive:
    def __init__(self,data):
        self.data=data;assert data[:4]==b'MXC1'
        size=struct.unpack_from('<I',data,4)[0];self.spec=json.loads(zstd.ZstdDecompressor().decompress(data[8:8+size]))
        count=struct.unpack_from('<I',data,8+size)[0];self.start=12+size+count*INDEX.size
        self.index=[INDEX.unpack_from(data,12+size+i*INDEX.size) for i in range(count)]
        self.models={k:np.array(v,np.uint16) for k,v in self.spec['models'].items()}
        self.positions=[s['offset'] for s in self.spec['segments']]
    def block(self,i):
        encoded,decoded=self.index[i];start=self.start+encoded
        end=self.start+self.index[i+1][0] if i+1<len(self.index) else len(self.data)
        if i==0:typ,s='HEADER',1
        else:
            seg=self.spec['segments'][bisect.bisect_right(self.positions,decoded)-1]
            typ,s=seg['type'],seg['block']
        return decoded,decode_frame(self.data[start:end],typ,s,self.models).tobytes()
    def restore(self):
        out=bytearray(self.spec['native_bytes']);last=0
        for i in range(len(self.index)):
            offset,data=self.block(i);assert offset>=last and offset+len(data)<=len(out)
            out[offset:offset+len(data)]=data;last=offset+len(data)
        return bytes(out)

def test():
    from speculative_full_model import MODEL,ROOT,OUT
    from domain_compression_benchmark import array
    import gguf
    by={t.name:t for t in gguf.GGUFReader(MODEL).tensors}
    with np.load(OUT/'domain_compression_frequency_tables.npz') as f:models={k:f[k] for k in f.files}
    segments=[];arrays=[];header=b'indexed native weight test';cursor=len(header)
    for typ in ('Q4_K','Q3_K','Q2_K','Q6_K'):
        name='blk.15.ffn_down.weight' if typ!='Q6_K' else 'blk.16.ffn_down.weight'
        path=ROOT/'domain_quant_cache'/f'{name}_{typ}.bin' if typ in ('Q2_K','Q3_K') else None
        raw=np.ascontiguousarray(array((path,by[name]),typ)[123:1148]);cursor=(cursor+31)//32*32
        segments.append(dict(name=name,offset=cursor,bytes=raw.nbytes,type=typ,block=raw.shape[1]));arrays.append(raw);cursor+=raw.nbytes
    expected=bytearray(cursor);expected[:len(header)]=header
    for s,a in zip(segments,arrays):expected[s['offset']:s['offset']+a.nbytes]=a.tobytes()
    rows=[]
    for method in METHODS:
        data=pack(header,segments,arrays,method,models,cursor,chunk_blocks=256)
        reader=Archive(data);assert reader.restore()==bytes(expected)
        for i in [len(reader.index)-1,1,len(reader.index)//2]:
            offset,decoded=reader.block(i);assert decoded==expected[offset:offset+len(decoded)]
        rows.append(dict(method=method,native_bytes=cursor,archive_bytes=len(data),blocks=len(reader.index),random_access_verified=True))
    (OUT/'domain_compression_archive_tests.json').write_text(json.dumps(dict(passed=True,rows=rows),indent=2))
    print('MXC1_ARCHIVE_ROUNDTRIPS_PASS',len(rows),flush=True)

if __name__=='__main__':test()
