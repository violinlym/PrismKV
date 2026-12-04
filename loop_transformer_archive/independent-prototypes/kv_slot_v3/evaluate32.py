import json,os,time,subprocess,traceback
from pathlib import Path
P=Path(__file__).resolve().parent;PY=str(P.parent/'.venv-gpu/bin/python');method='window4_axis_trained_slots96';jobs={};serial=0;errors=[]
def count():return len(list((P/'results/slots_pilot').glob('*_'+method+'.json')))
def status(state):
 (P/'STATUS.json').write_text(json.dumps(dict(state=state,completed=count(),expected=128,errors=errors,updated=time.time(),workers=[dict(slot=s,pid=p.pid) for s,(p,f) in jobs.items()]),indent=2))
try:
 while count()<128:
  for slot,(proc,log) in list(jobs.items()):
   rc=proc.poll()
   if rc is None:continue
   log.close();del jobs[slot]
   if rc:errors.append(dict(exit=rc,log=log.name))
  if errors:raise RuntimeError('Generation error: inspect log before restarting')
  for slot in range(32):
   if slot in jobs or 128-count()<=len(jobs):continue
   serial+=1;log=(P/'logs'/f'generate_{serial:03d}.log').open('w');proc=subprocess.Popen([PY,str(P/'run_slots_fast.py'),'--queue','--trained','--axis','--method','slots96'],env={**os.environ,'CUDA_VISIBLE_DEVICES':str(slot//4),'OMP_NUM_THREADS':'2','TOKENIZERS_PARALLELISM':'false'},stdout=log,stderr=subprocess.STDOUT);jobs[slot]=(proc,log)
  status('generating');time.sleep(20)
 for proc,log in jobs.values():proc.wait();log.close()
 jobs.clear();status('scoring');scorers=[]
 for w in range(8):
  log=(P/'logs'/f'score_{w}.log').open('w');proc=subprocess.Popen(['unshare','-Urn',PY,str(P/'score_code_exact.py'),'--worker',str(w),'--workers','8'],stdout=log,stderr=subprocess.STDOUT);scorers.append((proc,log))
 for proc,log in scorers:
  rc=proc.wait();log.close()
  if rc:raise RuntimeError(f'Scoring failed {log.name}')
 subprocess.run([PY,str(P/'summarize.py')],check=True);report=json.loads((P/'results/comparison.json').read_text());rows=[r for r in report['summary'] if r['method']==method];assert len(rows)==4 and all(r['scored']==32 for r in rows);status('complete')
except Exception:
 (P/'logs/error.txt').write_text(traceback.format_exc());status('error');raise
