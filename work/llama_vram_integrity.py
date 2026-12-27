"""Fail closed if the fixed checkpoint or its private sidecars do not match."""
import hashlib,json,os
from pathlib import Path
from speculative_full_model import ROOT,MODEL

SOURCE_SHA256='667b0c1932bc6ffc593ed1d03f895bf2dc8dc6df21db3042284a6f4416b06a29'

def digest(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for data in iter(lambda:f.read(16*1024*1024),b''):h.update(data)
 return h.hexdigest()

def verify_source():
 if digest(MODEL)!=SOURCE_SHA256:raise ValueError('The fixed Llama 3.1 8B source GGUF does not match')

def verify_packets(mode):
 directory=Path(os.environ.get('APW_ASSET_WORK',str(ROOT)))/('llama_vram_'+mode)
 manifest=json.loads((directory/'manifest.json').read_text())
 if manifest['source_sha256']!=SOURCE_SHA256 or len(manifest['records'])!=80:
  raise ValueError('Wrong sidecar manifest')
 for record in manifest['records']:
  name=record['name']
  if '/' in name or '\\' in name or '..' in name:raise ValueError('Invalid tensor name')
  path=directory/(name+'.lvw')
  if path.stat().st_size!=record['bytes'] or digest(path)!=record['sha256']:
   raise ValueError('Sidecar integrity failure: '+name)
 if manifest['mode']!='native' and digest(directory/'tables.bin')!=manifest['tables_sha256']:
  raise ValueError('ANS tables do not match')
 return manifest
