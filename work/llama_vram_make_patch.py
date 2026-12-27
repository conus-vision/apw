"""Record the exact private llama.cpp changes against the archived commit."""
import difflib,hashlib,json,tarfile
from pathlib import Path
from llama_vram_restore_source import digest

ROOT=Path(__file__).resolve().parent
FILES=['ggml/src/ggml-cuda/vram.cuh','ggml/src/ggml-cuda/vram.cu','ggml/src/ggml-cuda/ggml-cuda.cu','ggml/src/ggml-backend.cpp','tests/test-backend-ops.cpp']

def run():
 target=ROOT/'llama_vram_source_patch';target.mkdir(exist_ok=True);records=[];diff=[]
 with tarfile.open(ROOT/'llama_source.tar') as archive:
  names=set(archive.getnames())
  for name in FILES:
   before=archive.extractfile(name).read() if name in names else b''
   after=(ROOT/'llama-vram'/name).read_bytes();path=target/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(after)
   records.append(dict(path=name,sha256=hashlib.sha256(after).hexdigest(),base_sha256=hashlib.sha256(before).hexdigest() if name in names else None))
   diff.extend(difflib.unified_diff(before.decode('utf8').splitlines(True),after.decode('utf8').splitlines(True),fromfile='a/'+name if before else '/dev/null',tofile='b/'+name))
 manifest=dict(source_commit='27c54b4bbcefadedcec6397477cc2e866c1db716',archive_sha256=digest(ROOT/'llama_source.tar'),files=records)
 (target/'manifest.json').write_text(json.dumps(manifest,indent=2));(ROOT/'llama_vram_patch.diff').write_text(''.join(diff),encoding='utf8',newline='\n')
 print('LLAMA_VRAM_PATCH',len(records))

if __name__=='__main__':run()
