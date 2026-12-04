import json,os,subprocess,time,traceback
from pathlib import Path
P=Path(__file__).resolve().parent
PYTHON=str(P.parent/'.venv-gpu/bin/python')
N=len(json.loads((P/'manifest64.json').read_text()))
status=P/'STATUS.json'
def count():return len(list((P/'results/slots_pilot').glob('*_anchor50.json')))
def publish(state,**kw):
 q=status.with_suffix('.tmp');q.write_text(json.dumps({'state':state,'completed':count(),'total':N,'updated':time.time(),**kw},indent=2));q.replace(status)
try:
 passno=0
 while count()<N:
  passno+=1;start=count();jobs=[]
  for gpu in range(8):
   log=(P/'logs'/f'pass{passno}_gpu{gpu}.log').open('w')
   env={**os.environ,'CUDA_VISIBLE_DEVICES':str(gpu),'OMP_NUM_THREADS':'2','TOKENIZERS_PARALLELISM':'false'}
   proc=subprocess.Popen([PYTHON,str(P/'run_sparse.py'),'--queue','--method','anchor50'],stdout=log,stderr=subprocess.STDOUT,env=env)
   jobs.append((gpu,proc,log))
  while any(proc.poll() is None for gpu,proc,log in jobs):
   publish('generating',passno=passno,workers=[{'gpu':gpu,'pid':proc.pid,'alive':proc.poll() is None} for gpu,proc,log in jobs]);time.sleep(20)
  errors=[]
  for gpu,proc,log in jobs:
   rc=proc.wait();log.close()
   if rc:errors.append({'gpu':gpu,'rc':rc,'log':log.name})
  if errors:raise RuntimeError(f'workers failed: {errors}')
  if count()==start:raise RuntimeError(f'no progress in pass {passno}: {start}/{N}')
 publish('scoring')
 with (P/'logs/summary.log').open('w') as log:
  subprocess.run([PYTHON,str(P/'summarize_candidates.py')],check=True,stdout=log,stderr=subprocess.STDOUT)
 publish('complete')
except Exception:
 (P/'logs/pipeline_error.txt').write_text(traceback.format_exc());publish('error');raise
