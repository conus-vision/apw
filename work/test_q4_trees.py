"""Degenerate symbol trees and positive controls for matrix-tree model costs."""
import json
import numpy as np
import gguf
from search_channel_groups import MODEL,OUT
from q4_group_tree import encode,make_tree,leaves
from q4_matrix_tree import fit

def run():
    reader=gguf.GGUFReader(MODEL);a=next(t for t in reader.tensors if t.name=='blk.15.ffn_down.weight').data.reshape(-1,144)[:2].copy()
    zero=a.copy();zero[:,16:]=0;high=a.copy();high[:,16:]=255;cases=0
    for raw in (a,zero,high):
        for tree in ('balanced','huffman'):
            for kind in (0,1,2):
                _,r=encode(raw,tree,kind);assert r['bit_exact'];cases+=1
    identical=np.zeros((4,256,16),np.uint64);identical[:,0,7]=1_000_000
    r,_,_=fit(identical,'ward');assert r['groups']==1
    different=np.zeros_like(identical)
    for i in range(4):different[i,0,i]=1_000_000
    r,_,_=fit(different,'ward');assert r['groups']==4
    result={'status':'passed','symbol_tree_roundtrips':cases,'matrix_tree_identical_groups':1,'matrix_tree_distinct_groups':4}
    (OUT/'q4_tree_edge_tests.json').write_text(json.dumps(result,indent=2));print('TREE_EDGE_PASS',result,flush=True)

if __name__=='__main__':run()
