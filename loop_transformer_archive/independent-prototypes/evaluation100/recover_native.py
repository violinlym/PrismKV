import json,os,subprocess,time
from pathlib import Path
P=Path(__file__).resolve().parent
old=json.loads((P/'logs/native_pilot_pids.json').read_text()); jobs={};done=set()
def live(pid):
 try:return Path(f'/proc/{pid}/stat').read_text().split()[2]!='Z'
 except FileNotFoundError:return False
while len(done)<8:
 for g in range(8):
  if g in done:continue
  if g not in jobs:
   if live(old[str(g)]):continue
   stage=0
  else:
   stage,p,f=jobs[g]
   if p.poll() is None:continue
   f.close()
   if p.returncode:done.add(g);print('FAILED',g,stage,p.returncode,flush=True);continue
   stage+=1
   if stage==2:done.add(g);continue
  script='run_native_pilot.py' if stage==0 else 'run_exact_fts.py'
  f=(P/'logs'/f'recovery{g}_{stage}.log').open('w')
  p=subprocess.Popen([str(P/'.venv-gpu/bin/python'),str(P/script),'--worker',str(g)],env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(g),TOKENIZERS_PARALLELISM='false'),stdout=f,stderr=subprocess.STDOUT)
  jobs[g]=(stage,p,f);print('START',g,stage,p.pid,flush=True)
 time.sleep(3)
