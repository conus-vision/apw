"""Validate all GPU-decoded native bytes and both sets of precision patches."""
import json,time,argparse
import numpy as np,gguf
from vram_model import Model
from vram_driver import I
from vram_pack import PACK
from speculative_full_model import ROOT,OUT,MODEL
from group_mixed_formats import unpack_map,values,SIZES

def run(mode='mixed_ans',skip_reference=False):
 start=time.perf_counter();m=Model(mode,fused=False);g=m.g;report=dict(status='running',mode=mode,loaded=m.snapshot())
 native=json.loads((PACK/'mixed_native.json').read_text());source=np.memmap(PACK/'mixed_native.code.bin',np.uint8,'r');total=0
 try:
  for i,t in enumerate(m.tiles):
   ptr=m.native(i);got=g.read(ptr,(t['raw_bytes'],),np.uint8);n=native['tiles'][i]
   expected=source[n['code_offset']:n['code_offset']+n['raw_bytes']];assert np.array_equal(got,expected),i;total+=len(got)
   if i%128==0:print('VRAM_VALIDATE_BYTES',i,round(time.perf_counter()-start,1),flush=True)
  report['native_byte_roundtrip']=dict(tiles=len(m.tiles),bytes=total,exact=True)
  original={t.name:t for t in gguf.GGUFReader(MODEL).tensors};patches=[];m.profile='teacher_base'
  aux=np.memmap(PACK/'mixed_native.aux.bin',np.uint8,'r');chosen=json.loads((OUT/'expert_restoration.json').read_text())['chosen']
  for i,t in enumerate(m.tiles):
   if not t.get('has_patch'):continue
   ptr=m.weight(i);got=g.read(ptr,(t['rows'],t['k']),np.float16)
   n=native['tiles'][i];raw=source[n['code_offset']:n['code_offset']+n['raw_bytes']]
   spec=aux[n['spec_offset']:n['spec_offset']+48].copy().view(np.uint32);assert int(spec[9])==0xffffffff
   ids=unpack_map(aux[n['map_offset']:n['map_offset']+(n['groups']+3)//4].tobytes(),n['groups']);expected=np.empty((n['groups'],256),np.float16)
   for kind in range(4):
    count=int(spec[kind]);offset=int(spec[kind+4])
    if count:expected[ids==kind]=values(raw[offset:offset+count*SIZES[kind]].reshape(count,SIZES[kind]),kind)
   q4=np.asarray(original[t['tensor']].data).reshape(-1,144)
   for p in chosen:
    if p['tensor']!=t['tensor']:continue
    begin=max(p['begin_group'],t['group_start']);end=min(p['end_group'],t['group_start']+t['groups'])
    if begin<end:expected[begin-t['group_start']:end-t['group_start']]=values(q4[begin:end],3)
   expected=expected.reshape(t['rows'],t['k'])
   assert np.array_equal(got,expected),('patch',i,float(np.max(np.abs(got.astype(float)-expected))))
   patches.append(i)
  report['patch_tiles_exact']=patches
  checks=[]
  cases=[('base',json.loads((OUT/'recovery_tokens.json').read_text())['reference'][0]),
         ('teacher_base',json.loads((OUT/'expert_restoration.json').read_text())['reference'][0]),
         ('teacher_base',json.loads((OUT/'expert_restoration.json').read_text())['reference'][-1])]
  for profile,r in ([] if skip_reference else cases):
   stamp=time.perf_counter();logits=m.prompt(r['tokens'],profile,logits=True);order=np.argsort(logits)[-5:][::-1].tolist();expected=r['native_top'][0]['id']
   checks.append(dict(profile=profile,id=r['id'] if 'id' in r else '',ours=order,native=expected,top1=order[0]==expected,top5=expected in order,elapsed_s=time.perf_counter()-stamp))
   print('VRAM_REFERENCE',checks[-1],flush=True)
  report['reference_first_token']=checks;report['reference_skipped']=skip_reference;assert all(x['top1'] for x in checks),checks
  report.update(status='passed',elapsed_s=time.perf_counter()-start,after=m.snapshot())
  filename='vram_validation.json' if mode=='mixed_ans' else 'vram_validation_'+mode+'.json'
  (OUT/filename).write_text(json.dumps(report,indent=2));print('VRAM_VALIDATION_PASSED',mode,len(m.tiles),flush=True)
 finally:m.close()

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--mode',choices=['mixed_ans','mixed_ans_4k'],default='mixed_ans');p.add_argument('--skip-reference',action='store_true');a=p.parse_args();run(a.mode,a.skip_reference)
