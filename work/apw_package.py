"""Assemble a complete private APW archive and a separate publishable source folder."""
import re
import ast,gzip,hashlib,importlib.metadata,json,os,shutil,zipfile
from pathlib import Path
from speculative_full_model import ROOT,OUT,MODEL,EXE
from llama_vram_make_patch import run as make_patch
from apw_docs import main as docs,PACKAGE

REPO=PACKAGE/'github'
EXCLUDE_NAMES={'apw_package.log'}

def digest(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for data in iter(lambda:f.read(8*1024*1024),b''):h.update(data)
 return h.hexdigest()

def copy(source,destination):
 destination.parent.mkdir(parents=True,exist_ok=True)
 if destination.exists():
  if source.stat().st_size==destination.stat().st_size and digest(source)==digest(destination):return
  raise FileExistsError(f'Refusing to replace different package data: {destination}')
 with source.open('rb') as src,destination.open('xb') as dst:shutil.copyfileobj(src,dst,8*1024*1024)
 assert source.stat().st_size==destination.stat().st_size

def portable(v):
 if isinstance(v,dict):return {k:portable(x) for k,x in v.items()}
 if isinstance(v,list):return [portable(x) for x in v]
 if not isinstance(v,str):return v
 for n in ['recovery_adapter_r8.gguf','expert_adapter_r8.gguf']:
  if v==str(OUT/n):return '${APW_PROFILES}/'+n
 if v==str(MODEL):return '${APW_MODEL}'
 for source,replace in [(str(ROOT),'${APW_WORK}'),(str(ROOT.parent),'${APW_ROOT}')]:
  if v==source:return replace
  if v.startswith(source+os.sep):return replace+'/'+v[len(source)+1:].replace('\\','/')
 return re.sub(r'(?i)\b[A-Z]:[\\/]+Users[\\/]+[^\\/"\s]+', '\x24{USER_HOME}', v)

PUBLIC_EXCLUSIONS = {'llama_vram_chat_config.json', 'llama_vram_chat_result.json'}

def inventory(directory):
 for base,dirs,files in os.walk(directory):
  dirs[:]=sorted(d for d in dirs if d!='__pycache__')
  for name in sorted(files):
   if name not in EXCLUDE_NAMES:yield Path(base)/name

def main():
 make_patch();docs()
 # Archive every experiment file. Large derived weights are intentionally private.
 copied=0
 for folder in [ROOT,OUT]:
  for source in inventory(folder):
   target=PACKAGE/'research/snapshot'/folder.name/source.relative_to(folder)
   copy(source,target);copied+=source.stat().st_size
   if source.stat().st_size>200*1024*1024:print('ARCHIVED',source.name,source.stat().st_size,flush=True)
 print('SNAPSHOT_BYTES',copied,flush=True)
 modeldest=PACKAGE/'models/Llama-3.1-8B-Instruct-Q4_K_M.gguf';copy(MODEL,modeldest)
 assert digest(modeldest)=='667b0c1932bc6ffc593ed1d03f895bf2dc8dc6df21db3042284a6f4416b06a29'
 for name in ['recovery_adapter_r8.gguf','expert_adapter_r8.gguf']:copy(OUT/name,PACKAGE/'data/profiles'/name)
 for p in (ROOT/'llama-vram-build/bin').iterdir():
  if p.suffix.lower() in {'.dll','.exe'}:copy(p,PACKAGE/'runtime/windows-x64/bin'/p.name)
 copy(ROOT/'quantizer/ggml-base.dll',PACKAGE/'runtime/quantizer/ggml-base.dll')
 for name in ['libomp.dll','libc++.dll','libunwind.dll']:copy(EXE.parent/name,PACKAGE/'runtime/quantizer'/name)
 # All research scripts are retained; current entry points are documented separately.
 copy(ROOT.parent/'APW Studio.cmd',REPO/'APW Studio.cmd')
 for p in inventory(ROOT.parent/'studio'):
  if p.suffix in {'.py','.js','.css','.html','.cpp','.cmd'} or p.name in {'catalog.json','subjects.json','presets.json'}:
   copy(p,REPO/'studio'/p.relative_to(ROOT.parent/'studio'))
 for asset in ['skills/apw-studio/SKILL.md','skills/apw-studio/agents/openai.yaml',
               '.github/ISSUE_TEMPLATE/alpha-test.md','media/apw-studio.mp4','media/apw.vtt',
               'media/walkthrough.gif','media/social.png','media/poster.jpg']:
  copy(ROOT.parent/asset,REPO/asset)
 for p in ROOT.iterdir():
  if p.is_file() and p.suffix.lower() in {'.py','.cpp','.cu','.cuh','.h','.cmd','.ps1'}:
   if p.suffix=='.py':ast.parse(p.read_text(encoding='utf8'),filename=p.name)
   copy(p,REPO/'work'/p.name)
 for p in inventory(ROOT/'llama_vram_source_patch'):copy(p,REPO/'work/llama_vram_source_patch'/p.relative_to(ROOT/'llama_vram_source_patch'))
 copy(ROOT/'llama_vram_patch.diff',REPO/'patches/llama_vram.patch')
 copy(ROOT/'llama-vram/LICENSE',REPO/'licenses/LICENSE.llama.cpp')
 vendor=REPO/'vendor/llama_source.tar.gz';vendor.parent.mkdir(parents=True,exist_ok=True)
 with (ROOT/'llama_source.tar').open('rb') as source,vendor.open('wb') as f:
  with gzip.GzipFile(filename='',mode='wb',fileobj=f,mtime=0,compresslevel=6) as dest:shutil.copyfileobj(source,dest,8*1024*1024)
 outputs=REPO/'outputs';outputs.mkdir(exist_ok=True)
 for p in OUT.iterdir():
  if p.name in PUBLIC_EXCLUSIONS:continue
  if p.suffix=='.json':
   data=portable(json.loads(p.read_text(encoding='utf-8-sig')));(outputs/p.name).write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf8')
  elif p.suffix in {'.csv','.md'} and not p.name.lower().endswith('_ru.md'):
   text=p.read_text(encoding='utf-8-sig').replace(str(ROOT.parent),'${APW_ROOT}');(outputs/p.name).write_text(text,encoding='utf8')
 for p in OUT.glob('*.md'):copy(p,PACKAGE/'research/reports'/p.name)
 index='# Отчёты исследования\n\n'+''.join(f'- [{p.name}]({p.name})\n' for p in sorted(OUT.glob('*.md')))
 (PACKAGE/'research/reports/INDEX_RU.md').write_text(index,encoding='utf8')
 req='\n'.join(n+'=='+importlib.metadata.version(n) for n in ['numpy','gguf','tokenizers','zstandard','brotli'])+'\n'
 (REPO/'requirements.txt').write_text(req,encoding='utf8')
 source_manifest=[]
 for p in inventory(REPO):
  if p.name.lower().endswith('_ru.md') or p.name in PUBLIC_EXCLUSIONS:continue
  if p.stat().st_size>=100*1024*1024:raise ValueError('Oversize GitHub file: '+str(p))
  source_manifest.append(dict(path=p.relative_to(REPO).as_posix(),bytes=p.stat().st_size,sha256=digest(p)))
 (PACKAGE/'manifests').mkdir(exist_ok=True)
 (PACKAGE/'manifests/github_source_manifest.json').write_text(json.dumps(dict(files=source_manifest),indent=2))
 archive=PACKAGE/'APW_GitHub_Source.zip'
 with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
  for row in source_manifest:z.write(REPO/row['path'],'APW/github/'+row['path'])
 with zipfile.ZipFile(archive) as z:assert z.testzip() is None
 rows=[]
 for p in inventory(PACKAGE):
  if p==PACKAGE/'manifests/package_manifest.json':continue
  rows.append(dict(path=p.relative_to(PACKAGE).as_posix(),bytes=p.stat().st_size,sha256=digest(p)))
 report=dict(version='0.2.0-experimental',requested_destination='F:\\_APW',actual_destination=str(PACKAGE),destination_write_status='Access denied; complete staging package prepared',source_model_sha256=digest(modeldest),files=rows,total_bytes=sum(r['bytes'] for r in rows),notes=['All original experiment files in work and outputs archived, excluding __pycache__ and active package log.','Original source GGUF copied from the authorized local model store.','GitHub folder is prepared locally; no git init, commit, push or public publication.','Large model files and caches are outside the publishable github folder.'])
 (PACKAGE/'manifests/package_manifest.json').write_text(json.dumps(report,indent=2),encoding='utf8')
 print('APW_PACKAGE_READY',len(rows),report['total_bytes'],archive.stat().st_size,flush=True)

if __name__=='__main__':main()
