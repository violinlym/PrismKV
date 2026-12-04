import os,json,time,subprocess,traceback
from pathlib import Path
P=Path(__file__).resolve().parent;PY=str(P.parent/'.venv-gpu/bin/python')
METHODS={'full':('native_pilot','run_native_pilot.py'),'fts_exact':('native_pilot','run_exact_fts.py'),'latent_fts':('latent_pilot','run_latent_complete.py'),'conservative':('conservative_pilot','run_conservative_pilot.py')}
TOTAL=len(json.loads((P/'pilot_manifest.json').read_text()));slots={};attempts={};seq=0;started=time.time();errors=[]
def publish(state,counts):
 d=dict(state=state,started=started,updated=time.time(),total_per_method=TOTAL,completed=counts,total_completed=sum(counts.values()),total_expected=TOTAL*4,workers=[dict(slot=k,pid=v[0].pid,method=v[1]) for k,v in slots.items()],errors=errors)
 temp=P/'STATUS.tmp';temp.write_text(json.dumps(d,indent=2));temp.replace(P/'STATUS.json')
def count():return {m:len(list((P/'results'/folder).glob('*_'+m+'.json'))) for m,(folder,_) in METHODS.items()}
try:
 while True:
  counts=count()
  for slot,(proc,method,log) in list(slots.items()):
   code=proc.poll()
   if code is None:continue
   log.close();del slots[slot]
   if code:
    f=P/'claims'/f'worker_{proc.pid}.json';job=json.loads(f.read_text())['output'] if f.exists() else None
    errors.append(dict(pid=proc.pid,method=method,exit=code,job=job,log=log.name))
    if job:
     key=Path(job).name;attempts[key]=attempts.get(key,0)+1
     if attempts[key]>=2:(P/'claims'/(key+'.failed')).write_text(json.dumps(errors[-1]))
    elif sum(e['job'] is None for e in errors)>=3:raise RuntimeError('Repeated startup failures; see logs')
  failed={m:len(list((P/'claims').glob('*_'+m+'.json.failed'))) for m in METHODS}
  if sum(counts.values())==TOTAL*4:break
  for slot in range(32):
   if slot in slots:continue
   active={m:sum(v[1]==m for v in slots.values()) for m in METHODS}
   candidates=[m for m in METHODS if TOTAL-counts[m]-failed[m]>active[m]]
   if not candidates:continue
   # Keep all GPUs occupied; balance remaining work over current workers.
   method=max(candidates,key=lambda m:(TOTAL-counts[m]-failed[m])/(active[m]+1))
   gpu=slot//4;seq+=1;log=(P/'logs'/f'worker_{seq:04d}_gpu{gpu}_{method}.log').open('w')
   args=[PY,str(P/METHODS[method][1])]
   if method=='conservative':args+=['--all-tasks']
   env={**os.environ,'CUDA_VISIBLE_DEVICES':str(gpu),'TOKENIZERS_PARALLELISM':'false','OMP_NUM_THREADS':'2'}
   proc=subprocess.Popen(args,env=env,stdout=log,stderr=subprocess.STDOUT)
   slots[slot]=(proc,method,log)
  publish('generating',counts)
  if not slots:break
  time.sleep(30)
 for proc,_,log in slots.values():proc.wait();log.close()
 slots.clear();counts=count();publish('scoring',counts)
 scorers=[]
 for worker in range(8):
  log=(P/'logs'/f'score_{worker}.log').open('w')
  proc=subprocess.Popen(['unshare','-Urn',PY,str(P/'score_code_full.py'),'--worker',str(worker),'--workers','8'],stdout=log,stderr=subprocess.STDOUT);scorers.append((proc,log))
 for proc,log in scorers:
  code=proc.wait();log.close()
  if code:errors.append(dict(stage='scoring',exit=code,log=log.name))
 with (P/'logs/summary.log').open('w') as log:subprocess.run([PY,str(P/'summarize_full.py')],stdout=log,stderr=subprocess.STDOUT,check=True)
 report=json.loads((P/'results/comparison.json').read_text())
 complete=all(r['scored']==r['planned'] for r in report['summary']) and len(report['summary'])==16
 publish('complete' if complete else 'incomplete',counts)
except Exception:
 (P/'logs/supervisor_error.txt').write_text(traceback.format_exc());publish('error',count());raise
