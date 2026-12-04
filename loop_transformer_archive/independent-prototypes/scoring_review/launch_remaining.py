import json,subprocess,time,traceback
from pathlib import Path
P=Path(__file__).resolve().parent;PY=str(P.parent/'.venv-gpu/bin/python');jobs=[]
def status(state,**kw):(P/'STATUS.json').write_text(json.dumps(dict(state=state,updated=time.time(),**kw),indent=2))
try:
 status('waiting_inventory',inventory_pid=1756261)
 while not (P/'inventory.json').exists():
  f=Path('/proc/1756261/cmdline')
  if not f.exists() or b'inventory.py' not in f.read_bytes():raise RuntimeError('Inventory process stopped without report')
  time.sleep(5)
 for w in range(8):
  log=(P/f'code_review_{w}.log').open('w');proc=subprocess.Popen(['unshare','-Urn',PY,str(P/'review_code.py'),'--worker',str(w)],stdout=log,stderr=subprocess.STDOUT);jobs.append((proc,log,'code_'+str(w)))
 log=(P/'numeric_review.log').open('w');proc=subprocess.Popen([PY,str(P/'review_numeric.py')],stdout=log,stderr=subprocess.STDOUT);jobs.append((proc,log,'numeric'))
 status('reviewing',workers=[dict(pid=p.pid,task=t) for p,l,t in jobs])
 errors=[]
 for proc,log,task in jobs:
  rc=proc.wait();log.close()
  if rc:errors.append(dict(task=task,exit=rc))
 status('checks_finished' if not errors else 'error',errors=errors)
except Exception:
 (P/'review_error.txt').write_text(traceback.format_exc());status('error');raise
