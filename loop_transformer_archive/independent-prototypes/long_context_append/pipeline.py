import json,os,time,subprocess,traceback,hashlib,signal
from pathlib import Path
P=Path(__file__).resolve().parent;B=P.parent;PY=str(B/'.venv-gpu/bin/python');jobs={};serial=0;errors=[];disabled=set()
class AdoptedProcess:
 def __init__(self,record):
  self.pid=record['pid'];self.logpath=Path(record['log']);self.marker=self.logpath.stat().st_size;self.switch=record['method']=='full';self.stopping=False
 def poll(self):
  f=Path('/proc')/str(self.pid)/'cmdline'
  alive=f.exists() and b'run_long.py' in f.read_bytes()
  if alive and self.switch and not self.stopping and self.logpath.stat().st_size!=self.marker:
   tail=self.logpath.read_text().splitlines()[-1]
   if len(tail.split())>=5 and tail.split()[0].isdigit():
    os.kill(self.pid,signal.SIGTERM);self.stopping=True
  if alive:return None
  return 1 if 'Traceback (most recent call last)' in self.logpath.read_text() else 0
for record in json.loads((P/'ADOPTED_WORKERS.json').read_text()):
 jobs[record['gpu']]=(AdoptedProcess(record),record['suite'],record['method'],Path(record['log']).open('a'))
def status(state,**kw):
 tmp=P/'STATUS.tmp';tmp.write_text(json.dumps(dict(state=state,updated=time.time(),errors=errors,workers=[dict(gpu=g,pid=v[0].pid,suite=v[1],method=v[2]) for g,v in jobs.items()],**kw),indent=2));tmp.replace(P/'STATUS.json')
try:
 status('waiting_for_short_pilot_and_16k_check')
 while True:
  s=json.loads((B/'anchor_compete75/STATUS.json').read_text());screen=list((P/'screen16k').glob('*_anchor75.json'))
  if s['state'] in ['pilot_complete_no_promotion','full_evaluation_complete'] and screen:break
  if s['state']=='error':raise RuntimeError('Existing pilot failed; inspect first')
  f=Path('/proc')/(P/'SCREEN16K_PID').read_text().strip()/'cmdline'
  if not screen and (not f.exists() or b'run_long.py' not in f.read_bytes()):raise RuntimeError('16K screening ended without output')
  time.sleep(20)
 screen=json.loads(screen[0].read_text());assert screen['final_cache_bytes']+screen['final_metadata']<=screen['final_full_bytes']//4
 methods=['full','fts_exact','anchor75','anchor90'];suites=['longbench'];prepared_ruler=False
 while True:
  rs=json.loads((B/'ruler/PREPARE_STATUS.json').read_text())
  if rs['state']=='complete' and not prepared_ruler:
   subprocess.run([PY,str(B/'ruler/build_manifest.py')],check=True);suites.append('ruler');prepared_ruler=True
  for gpu,(proc,suite,m,log) in list(jobs.items()):
   rc=proc.poll()
   if rc is None:continue
   log.close();del jobs[gpu]
   if rc:errors.append(dict(suite=suite,method=m,log=log.name,exit=rc));disabled.add((suite,m))
  plans={}
  for suite in suites:
   root=B/suite;(root/'results').mkdir(exist_ok=True);n=len(json.loads((root/'manifest64.json').read_text()))
   for m in methods:plans[suite,m]=(n,len(list((root/'results').glob('*_'+m+'.json'))))
  if not jobs and all(done==n or key in disabled for key,(n,done) in plans.items()):
   if prepared_ruler or rs['state']=='error':break
  for gpu in range(8):
   if gpu in jobs:continue
   active={key:sum((v[1],v[2])==key for v in jobs.values()) for key in plans};options=[key for key,(n,done) in plans.items() if key not in disabled and n-done>active[key]]
   if not options:continue
   suite,m=max(options,key=lambda key:(plans[key][0]-plans[key][1])/(active[key]+1));root=B/suite;serial+=1;log=(P/'logs'/f'generate_{serial}_{suite}_{m}.log').open('w');proc=subprocess.Popen([PY,str(P/'run_long.py'),'--manifest',str(root/'manifest64.json'),'--output',str(root/'results'),'--method',m],stdout=log,stderr=subprocess.STDOUT,env={**os.environ,'CUDA_VISIBLE_DEVICES':str(gpu),'OMP_NUM_THREADS':'2','TOKENIZERS_PARALLELISM':'false'});jobs[gpu]=(proc,suite,m,log)
  status('generating',counts={str(k):v for k,v in plans.items()},ruler_preparation=rs['state']);time.sleep(20)
 for suite in suites:
  with (P/'logs'/f'score_{suite}.log').open('w') as log:subprocess.run([PY,str(P/'score_long.py'),'--suite',suite],stdout=log,stderr=subprocess.STDOUT,check=True)
 if not prepared_ruler:errors.append(dict(suite='ruler',error='data preparation failed; not evaluated'))
 status('complete' if not errors else 'incomplete')
except Exception:
 errors.append(dict(traceback=traceback.format_exc()));status('error');raise
