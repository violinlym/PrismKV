import os,json,time,subprocess,traceback,collections
from pathlib import Path
P=Path(__file__).resolve().parent;C=P.parent/'attention_kv50';PY=str(P.parent/'.venv-gpu/bin/python')
spec={'full':(P,'native_pilot','run_native_pilot.py',2361),'fts_exact':(P,'native_pilot','run_exact_fts.py',2361),'attention_kv_plain':(C,'slots_pilot','run_attention.py',256),'attention_kv_window20':(C,'slots_pilot','run_attention.py',256)}
jobs={};errors=[];disabled=set();serial=0;started=time.time()
def counts():return {m:len(list((root/'results'/folder).glob('*_'+m+'.json'))) for m,(root,folder,_,_) in spec.items()}
def status(state):
 d=dict(state=state,counts=counts(),expected={m:v[3] for m,v in spec.items()},started=started,updated=time.time(),errors=errors,workers=[dict(slot=s,gpu=s//4,pid=v[0].pid,method=v[1]) for s,v in jobs.items()]);tmp=P/'COMBINED_STATUS.tmp';tmp.write_text(json.dumps(d,indent=2));tmp.replace(P/'COMBINED_STATUS.json')
try:
 while True:
  for slot,(proc,m,log) in list(jobs.items()):
   rc=proc.poll()
   if rc is None:continue
   log.close();del jobs[slot]
   if rc:errors.append(dict(method=m,exit=rc,log=log.name));disabled.add(m)
  c=counts()
  if all(c[m]==v[3] for m,v in spec.items()):break
  for slot in range(32):
   if slot in jobs:continue
   active=collections.Counter(v[1] for v in jobs.values());options=[m for m,v in spec.items() if m not in disabled and v[3]-c[m]>active[m]]
   if not options:continue
   preferred=[m for m in options if m.startswith('attention_kv')] if slot%4==3 else [m for m in options if not m.startswith('attention_kv')]
   options=preferred or options;m=max(options,key=lambda m:(spec[m][3]-c[m])/(active[m]+1));root,folder,script,total=spec[m]
   serial+=1;log=(P/'logs'/f'generate_{serial:04d}_gpu{slot//4}_{m}.log').open('w');args=[PY,str(root/script)]
   if m.startswith('attention_kv'):args+=['--queue','--method',m]
   env={**os.environ,'CUDA_VISIBLE_DEVICES':str(slot//4),'OMP_NUM_THREADS':'2','TOKENIZERS_PARALLELISM':'false'};proc=subprocess.Popen(args,env=env,stdout=log,stderr=subprocess.STDOUT);jobs[slot]=(proc,m,log)
  status('generating')
  if not jobs:break
  time.sleep(15)
 for proc,m,log in jobs.values():proc.wait();log.close()
 jobs.clear();status('scoring');scorers=[]
 for w in range(8):
  log=(P/'logs'/f'score_{w}.log').open('w');proc=subprocess.Popen(['unshare','-Urn',PY,str(P/'score_all_code.py'),'--worker',str(w),'--workers','8'],stdout=log,stderr=subprocess.STDOUT);scorers.append((proc,log))
 for proc,log in scorers:
  rc=proc.wait();log.close()
  if rc:errors.append(dict(stage='scoring',exit=rc,log=log.name))
 with (P/'logs/summary.log').open('w') as log:subprocess.run([PY,str(P/'summarize_reviewed.py')],stdout=log,stderr=subprocess.STDOUT,check=True)
 report=json.loads((P/'results/reviewed_comparison.json').read_text());status('complete' if not errors and all(r['scored']==r['planned'] for r in report['summary']) else 'incomplete')
except Exception:
 errors.append(dict(traceback=traceback.format_exc()));status('error');raise
