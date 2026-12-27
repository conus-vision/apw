"""Balanced and Huffman group-mask trees over native 4-bit symbols."""
import heapq,struct,json,time,gc
import numpy as np
import gguf
from search_channel_groups import MODEL,OUT
from q4_combined_codec import logical_codes,pack_codes,expanded,compress,decompress,model
from q4_peeling_masks import metadata,base,bitmap,unbitmap,norm
from q4_hierarchy_codecs import encode_symbols,decode_symbols

def make_tree(counts,kind):
    nodes=[]
    if kind=='balanced':
        order=np.argsort(-counts,kind='stable')
        def build(codes):
            if len(codes)==1:return int(codes[0])
            m=len(codes)//2;left=build(codes[:m]);right=build(codes[m:]);node=16+len(nodes);nodes.append((left,right));return node
        root=build(order)
    else:
        heap=[(int(counts[i]),i) for i in range(16)];heapq.heapify(heap)
        while len(heap)>1:
            a,left=heapq.heappop(heap);b,right=heapq.heappop(heap);node=16+len(nodes);nodes.append((left,right));heapq.heappush(heap,(a+b,node))
        root=heap[0][1]
    return np.array(nodes,np.uint8),root

def leaves(nodes,node):
    if node<16:return [node]
    left,right=nodes[node-16];return leaves(nodes,int(left))+leaves(nodes,int(right))

def node_frequencies(f,nodes,node):
    left,right=nodes[node-16];a=np.zeros(f.shape,np.float64)
    a[:,0]=f[:,leaves(nodes,int(left))].sum(axis=1);a[:,1]=f[:,leaves(nodes,int(right))].sum(axis=1)
    return norm(a)

def decode(data):
    magic,n,kind,root,ms,nn=struct.unpack_from('<4sIBBII',data);assert magic==b'QTR1';p=18
    nodes=np.frombuffer(data,np.uint8,nn*2,p).reshape(nn,2);p+=nn*2
    if kind==2:f=np.frombuffer(data,'<u2',4096,p).reshape(256,16).copy();p+=8192
    meta=metadata(data[p:p+ms],n);p+=ms;ctx=base(meta);q=np.empty(n*256,np.uint8)
    def visit(node,positions):
        nonlocal p
        if node<16:q[positions]=node;return
        size=struct.unpack_from('<I',data,p)[0];p+=4;body=data[p:p+size];p+=size
        if kind==2:right=decode_symbols(body,ctx[positions//32],node_frequencies(f,nodes,node)).astype(bool)
        else:right=unbitmap(body if kind==0 else decompress(body,'zstd15'),len(positions))
        leftchild,rightchild=nodes[node-16]
        visit(int(leftchild),positions[~right]);visit(int(rightchild),positions[right])
    visit(root,np.arange(n*256,dtype=np.uint32));assert p==len(data)
    return np.c_[meta,pack_codes(q)]

def encode(raw,tree_kind,mask_kind):
    q=logical_codes(raw).ravel();ctx=base(raw[:,:16]);counts=np.bincount(q,minlength=16);nodes,root=make_tree(counts,tree_kind)
    f,_=model(raw,'rans_zero_scale');md=compress(expanded(raw[:,:16]).T.copy().tobytes(),'zstd15')
    head=struct.pack('<4sIBBII',b'QTR1',len(raw),mask_kind,root,len(md),len(nodes))+nodes.tobytes()+(f.tobytes() if mask_kind==2 else b'')+md
    parts=[];bit_count=0
    def visit(node,positions):
        nonlocal bit_count
        if node<16:return
        leftchild,rightchild=nodes[node-16];membership=np.zeros(16,bool);membership[leaves(nodes,int(rightchild))]=True;right=membership[q[positions]];bit_count+=len(right)
        if mask_kind==2:body=encode_symbols(right.astype(np.uint8),ctx[positions//32],node_frequencies(f,nodes,node))
        else:
            bits=bitmap(right);body=bits if mask_kind==0 else compress(bits,'zstd15')
        parts.append(struct.pack('<I',len(body))+body);visit(int(leftchild),positions[~right]);visit(int(rightchild),positions[right])
    visit(root,np.arange(len(q),dtype=np.uint32));stream=head+b''.join(parts)
    assert np.array_equal(decode(stream),raw)
    return stream,{'tree':tree_kind,'mask_kind':['raw','zstd15','conditional_rans'][mask_kind],'bytes':len(stream),'saving_pct':100*(1-len(stream)/raw.nbytes),
       'source_bytes':raw.nbytes,'raw_mask_bits':bit_count,'average_decisions_per_weight':bit_count/len(q),'tree_bytes':nodes.nbytes+1,'bit_exact':True}

def run():
    reader=gguf.GGUFReader(MODEL);t=next(t for t in reader.tensors if t.name=='blk.15.ffn_down.weight');raw=t.data.reshape(-1,144).copy()
    report={'status':'running','source':t.name,'results':[]};path=OUT/'q4_group_tree_results.json'
    for tree in ('balanced','huffman'):
        for kind in (0,1,2):
            stream,r=encode(raw,tree,kind);times=[]
            for _ in range(3):
                gc.collect();start=time.perf_counter();got=decode(stream);times.append(time.perf_counter()-start);assert np.array_equal(got,raw);del got
            r['decode_seconds']=times;r['median_seconds']=float(np.median(times));report['results'].append(r);path.write_text(json.dumps(report,indent=2));print('GROUP_TREE',r,flush=True);del stream
    report['status']='completed';path.write_text(json.dumps(report,indent=2));print('GROUP_TREE_COMPLETE',flush=True)

if __name__=='__main__':run()
