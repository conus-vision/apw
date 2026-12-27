"""Read Windows per-process GPU memory counters without code injection."""
import subprocess,json,os

def query(pid=None):
 pid=os.getpid() if pid is None else int(pid)
 script="$samples = (Get-Counter -Counter '\\GPU Process Memory(*)\\Dedicated Usage','\\GPU Process Memory(*)\\Shared Usage').CounterSamples; @($samples | Where-Object { $_.InstanceName -like 'pid_"+str(pid)+"_*' } | Select-Object InstanceName,Path,CookedValue) | ConvertTo-Json -Compress"
 p=subprocess.run(['powershell.exe','-NoProfile','-Command',script],capture_output=True,text=True,creationflags=subprocess.CREATE_NO_WINDOW,timeout=20)
 if p.returncode:return dict(status='unavailable',error=p.stderr[-300:])
 if not p.stdout.strip():return dict(status='unavailable',reason='No matching process counter rows',pid=pid,stderr=p.stderr[-300:])
 rows=json.loads(p.stdout);rows=rows if isinstance(rows,list) else [rows]
 return dict(status='ok',pid=pid,dedicated_bytes=round(sum(r['CookedValue'] for r in rows if r['Path'].lower().endswith('dedicated usage'))),
  shared_bytes=round(sum(r['CookedValue'] for r in rows if r['Path'].lower().endswith('shared usage'))),rows=rows)
