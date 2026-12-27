"""Package the private source, runtime, fixed profiles and measurement evidence."""
import ast,hashlib,importlib.metadata,json,zipfile
from pathlib import Path
from speculative_full_model import ROOT,OUT
from llama_vram_make_patch import run as make_patch
from llama_vram_report import run as report

def run():
 make_patch();report()
 archive=OUT/'llama_cpp_vram_experiment.zip';files={}
 with zipfile.ZipFile(OUT/'vram_dynamic_unpacking_experiment.zip') as old:
  for name in old.namelist():
   if name in ['README_VRAM.md','VRAM_MANIFEST.json']:continue
   local=ROOT.parent/name
   files[name]=local if local.is_file() else old.read(name)
 for pattern in ['llama_vram*.py','llama_vram*.cpp','llama_vram*.cmd','llama_vram_codec.dll','llama_vram_patch.diff']:
  for p in ROOT.glob(pattern):files[p.relative_to(ROOT.parent).as_posix()]=p
 for p in (ROOT/'llama_vram_source_patch').rglob('*'):
  if p.is_file():files[p.relative_to(ROOT.parent).as_posix()]=p
 for p in [ROOT/'llama_source.tar',ROOT/'quantizer/ggml-base.dll']:
  files[p.relative_to(ROOT.parent).as_posix()]=p
 for name in ['ggml-base.dll','ggml-cpu.dll','ggml-cuda.dll','ggml.dll','llama.dll','llama-vram-runner.exe','llama-common.dll','test-backend-ops.exe']:
  p=ROOT/'llama-vram-build/bin'/name;files[p.relative_to(ROOT.parent).as_posix()]=p
 for p in OUT.glob('llama_*.json'):
  files[p.relative_to(ROOT.parent).as_posix()]=p
 for p in [OUT/'llama_cpp_vram_results.csv',OUT/'llama_cpp_vram_report_ru.md']:
  files[p.relative_to(ROOT.parent).as_posix()]=p
 for name in ['llama_vram_backend_ops_release.log','llama_vram_build_release.log','llama_vram_runner_build_final.log','llama_vram_release_checks.log','llama_vram_context_test.log']:
  p=ROOT/name;files[p.relative_to(ROOT.parent).as_posix()]=p
 for mode in ['native','ans16384','ans4096','native_rows','ans16384_rows']:
  p=ROOT/('llama_vram_'+mode)/'manifest.json';files[p.relative_to(ROOT.parent).as_posix()]=p
 files['README_LLAMA_CPP_VRAM_RU.md']=(OUT/'llama_cpp_vram_report_ru.md')
 files['LICENSE.llama.cpp']=ROOT/'llama-vram/LICENSE'
 requirements='\n'.join(n+'=='+importlib.metadata.version(n) for n in ['numpy','gguf','tokenizers','zstandard','brotli'])+'\n'
 (OUT/'requirements_llama_vram.txt').write_text(requirements)
 files['requirements_llama_vram.txt']=requirements.encode()
 records=[]
 with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
  for name,item in sorted(files.items()):
   data=item.read_bytes() if isinstance(item,Path) else item
   if name.endswith('.py'):ast.parse(data.decode('utf8'),filename=name)
   z.writestr(name,data)
   records.append(dict(path=name,bytes=len(data),sha256=hashlib.sha256(data).hexdigest()))
  manifest=dict(status='completed',source_commit='27c54b4bbcefadedcec6397477cc2e866c1db716',
    source_model_sha256='667b0c1932bc6ffc593ed1d03f895bf2dc8dc6df21db3042284a6f4416b06a29',
    entrypoint='work/llama_vram_chat.py',prepare='work/llama_vram_prepare.py',files=records)
  z.writestr('LLAMA_CPP_VRAM_MANIFEST.json',json.dumps(manifest,indent=2))
 with zipfile.ZipFile(archive) as z:
  assert z.testzip() is None
  assert len(z.namelist())==len(set(z.namelist()))
  for row in records:
   assert hashlib.sha256(z.read(row['path'])).hexdigest()==row['sha256']
 result=dict(status='passed',archive_bytes=archive.stat().st_size,files=len(records)+1,sha256=hashlib.sha256(archive.read_bytes()).hexdigest())
 (OUT/'llama_cpp_vram_bundle_check.json').write_text(json.dumps(result,indent=2));print('LLAMA_CPP_VRAM_BUNDLE',result,flush=True)

if __name__=='__main__':run()
