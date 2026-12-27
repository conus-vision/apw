"""Restore the pinned private source snapshot and its verified overlay."""
import hashlib,json,shutil,tarfile
from pathlib import Path

ROOT=Path(__file__).resolve().parent

def digest(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for b in iter(lambda:f.read(16*1024*1024),b''):h.update(b)
 return h.hexdigest()

def run():
 patch=ROOT/'llama_vram_source_patch';manifest=json.loads((patch/'manifest.json').read_text())
 archive=ROOT/'llama_source.tar';target=ROOT/'llama-vram'
 if digest(archive)!=manifest['archive_sha256']:raise ValueError('Source archive integrity failure')
 for item in manifest['files']:
  if digest(patch/item['path'])!=item['sha256']:raise ValueError('Patch integrity failure')
 if target.exists():
  if all((target/i['path']).is_file() and digest(target/i['path'])==i['sha256'] for i in manifest['files']):
   print('LLAMA_VRAM_SOURCE_ALREADY_READY');return
  raise FileExistsError('The source directory already exists with other contents; use a new extracted bundle directory')
 target.mkdir()
 with tarfile.open(archive) as f:f.extractall(target,filter='data')
 for item in manifest['files']:
  path=target/item['path']
  if item['base_sha256'] is not None:
   if digest(path)!=item['base_sha256']:raise ValueError('Base source mismatch: '+item['path'])
  elif path.exists():raise ValueError('Unexpected existing source: '+item['path'])
  path.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(patch/item['path'],path)
 print('LLAMA_VRAM_SOURCE_READY',manifest['source_commit'])

if __name__=='__main__':run()
