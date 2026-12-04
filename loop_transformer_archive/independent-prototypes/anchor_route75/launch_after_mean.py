import json,time,subprocess,traceback
from pathlib import Path
P=Path(__file__).resolve().parent;M=P.parent/'anchor_compete75_mean';PY=str(P.parent/'.venv-gpu/bin/python')
def status(state,**kw):
 f=P/'WAIT_STATUS.tmp';f.write_text(json.dumps(dict(state=state,updated=time.time(),**kw),indent=2));f.replace(P/'WAIT_STATUS.json')
try:
 while True:
  s=json.loads((M/'STATUS.json').read_text())
  if s['stage']=='full' or s['state']=='full_evaluation_complete':
   status('not_launched_prioritize_promising_mean_candidate');break
  if s['state']=='pilot_complete_no_promotion':
   with (P/'logs/pipeline.log').open('w') as log:proc=subprocess.Popen([PY,str(P/'pipeline.py')],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
   (P/'PIPELINE_PID').write_text(str(proc.pid))
   # pipeline creates STATUS before the audit companion starts.
   while not (P/'STATUS.json').exists():
    if proc.poll() is not None:raise RuntimeError('Route pipeline exited before publishing status')
    time.sleep(1)
   with (P/'logs/finalize.log').open('w') as log:audit=subprocess.Popen([PY,str(P/'finalize_audit.py')],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
   (P/'AUDIT_PID').write_text(str(audit.pid));status('launched',pipeline_pid=proc.pid,audit_pid=audit.pid);break
  if s['state']=='error':raise RuntimeError('Mean candidate failed operationally; inspect its workers before allocating GPUs')
  f=Path('/proc')/(M/'PIPELINE_PID').read_text().strip()/'cmdline'
  if not f.exists() or b'pipeline.py' not in f.read_bytes():raise RuntimeError('Mean supervisor not live and no terminal status')
  status('waiting_for_mean_pilot',mean_counts=s.get('counts'));time.sleep(30)
except Exception:status('error',traceback=traceback.format_exc());raise
