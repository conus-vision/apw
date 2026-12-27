"""Restore pinned sources and stage the local Windows runtime; never fetch weights."""
import argparse,gzip,hashlib,json,shutil,subprocess,sys
from pathlib import Path

REPO=Path(__file__).resolve().parents[1]

def digest(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
 return h.hexdigest()

def copy_checked(source,destination):
 destination.parent.mkdir(parents=True,exist_ok=True)
 if destination.exists():
  if digest(source)!=digest(destination):raise FileExistsError(f'Refusing to overwrite a different file: {destination}')
  return
 shutil.copyfile(source,destination)
 if digest(source)!=digest(destination):raise ValueError(f'Copy mismatch: {destination}')

def main():
 p=argparse.ArgumentParser();p.add_argument('--archive-root',type=Path,default=REPO.parent);p.add_argument('--source-only',action='store_true');a=p.parse_args()
 manifest=json.loads((REPO/'work/llama_vram_source_patch/manifest.json').read_text());tar=REPO/'work/llama_source.tar'
 if not tar.exists():
  with gzip.open(REPO/'vendor/llama_source.tar.gz','rb') as src,tar.open('xb') as dst:shutil.copyfileobj(src,dst,8*1024*1024)
 if digest(tar)!=manifest['archive_sha256']:raise ValueError('Pinned source tar hash mismatch')
 subprocess.run([sys.executable,str(REPO/'work/llama_vram_restore_source.py')],cwd=REPO,check=True)
 if a.source_only:return
 archive=a.archive_root.resolve();runtime=archive/'runtime/windows-x64/bin'
 if not runtime.is_dir():raise FileNotFoundError('Source prepared. Local runtime missing: build with the documented MSVC/CUDA commands, or provide the full private APW package.')
 for f in runtime.iterdir():
  if f.suffix.lower() in {'.dll','.exe'}:copy_checked(f,REPO/'work/llama-vram-build/bin'/f.name)
 quantizer=archive/'runtime/quantizer'
 for f in quantizer.iterdir():
  if f.is_file():copy_checked(f,REPO/'work/quantizer'/f.name)
 print('Sources and runtime verified. Model weights remain outside github. Dot-source tools/env.ps1 before running.')

if __name__=='__main__':main()
