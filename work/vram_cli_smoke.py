"""Exercise the actual public CLI with two tasks in one resident model."""
import json,subprocess,sys
from speculative_full_model import ROOT,OUT

if __name__=='__main__':
 args=[sys.executable,'-X','utf8',str(ROOT/'vram_chat.py'),'--tasks-json',str(OUT/'vram_demo_tasks.json'),'--codec','mixed_ans_4k','--tokens','2']
 r=subprocess.run(args,capture_output=True,text=True,encoding='utf8',check=True,creationflags=subprocess.CREATE_NO_WINDOW)
 rows=[json.loads(line) for line in r.stdout.splitlines() if line.startswith('{')]
 assert len(rows)==2 and [x['profile'] for x in rows]==['programming','arithmetic']
 assert all(x['memory']['weight_upload_bytes_since_ready']==0 for x in rows)
 (OUT/'vram_cli_smoke.json').write_text(json.dumps(dict(status='passed',runs=rows,scope='Two-token CLI smoke, not a quality test'),ensure_ascii=False,indent=2),encoding='utf8')
 print('VRAM_CLI_SMOKE_PASSED',[(x['profile'],x['text']) for x in rows],flush=True)
