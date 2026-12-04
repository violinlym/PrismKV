import json,os,time,subprocess,traceback
from pathlib import Path
P=Path(__file__).resolve().parent;PY=str(P.parent/'.venv-gpu/bin/python');methods=['attention_global64','attention_local64'];jobs={};serial=0;errors=[]
def counts():return {m:len(list((P/'results/slots_pilot').glob('*_'+m+'.json'))) for m in methods}
def status(state,**kw):
 (P/'STATUS.json').write_text(json.dumps(dict(state=state,counts=counts(),expected_per_method=256,errors=errors,updated=time.time(),workers=[dict(slot=s,pid=v[0].pid,method=v[1]) for s,v in jobs.items()],**kw),indent=2))
try:
 upstream=P.parent/'native_anchor64';pid=int((upstream/'PIPELINE_PID').read_text());status('queued_after_anchor64',upstream_pid=pid)
 while True:
  state=json.loads((upstream/'PIPELINE_STATUS.json').read_text())['stage']
  if state=='complete':break
  f=Path('/proc')/str(pid)/'cmdline'
  if state=='error' or not f.exists() or b'continue64.py' not in f.read_bytes():raise RuntimeError('Upstream pipeline stopped; inspect before launching queued benchmarks')
  time.sleep(20)
 while not all(n==256 for n in counts().values()):
  for slot,(proc,m,log) in list(jobs.items()):
   rc=proc.poll()
   if rc is None:continue
   log.close();del jobs[slot]
   if rc:errors.append(dict(method=m,exit=rc,log=log.name))
  if errors:raise RuntimeError('Generation failed')
  c=counts()
  for slot in range(32):
   if slot in jobs:continue
   active={m:sum(v[1]==m for v in jobs.values()) for m in methods};options=[m for m in methods if 256-c[m]>active[m]]
   if not options:continue
   m=max(options,key=lambda m:(256-c[m])/(1+active[m]));serial+=1;log=(P/'logs'/f'generate_{serial:03d}_{m}.log').open('w');proc=subprocess.Popen([PY,str(P/'run_attention.py'),'--queue','--method',m],env={**os.environ,'CUDA_VISIBLE_DEVICES':str(slot//4),'OMP_NUM_THREADS':'2','TOKENIZERS_PARALLELISM':'false'},stdout=log,stderr=subprocess.STDOUT);jobs[slot]=(proc,m,log)
  status('generating');time.sleep(20)
 for proc,m,log in jobs.values():proc.wait();log.close()
 jobs.clear();status('scoring');scorers=[]
 for w in range(8):
  log=(P/'logs'/f'score_{w}.log').open('w');proc=subprocess.Popen(['unshare','-Urn',PY,str(P/'score_code_exact.py'),'--worker',str(w),'--workers','8'],stdout=log,stderr=subprocess.STDOUT);scorers.append((proc,log))
 for proc,log in scorers:
  rc=proc.wait();log.close()
  if rc:raise RuntimeError(f'Scoring failed {log.name}')
 subprocess.run([PY,str(P/'summarize.py')],check=True);rows=[r for r in json.loads((P/'results/comparison.json').read_text())['summary'] if r['method'] in methods];assert len(rows)==8 and all(r['scored']==64 for r in rows);status('complete')
except Exception:
 (P/'logs/evaluation_error.txt').write_text(traceback.format_exc());status('error');raise
