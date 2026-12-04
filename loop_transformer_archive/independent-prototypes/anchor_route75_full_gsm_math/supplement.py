import os,subprocess,json,time,traceback
from pathlib import Path
P=Path(__file__).resolve().parent;PY=str(P.parent/'.venv-gpu/bin/python');jobs=[]
try:
 for gpu in range(8):
  for lane in range(3):
   log=(P/'logs'/f'supp_gpu{gpu}_lane{lane}.log').open('w')
   env={**os.environ,'CUDA_VISIBLE_DEVICES':str(gpu),'OMP_NUM_THREADS':'1','TOKENIZERS_PARALLELISM':'false'}
   proc=subprocess.Popen([PY,str(P/'run_sparse.py'),'--queue','--method','anchor75'],stdout=log,stderr=subprocess.STDOUT,env=env)
   jobs.append((gpu,lane,proc,log))
 (P/'SUPPLEMENT_STATUS.json').write_text(json.dumps({'state':'running','workers':[{'gpu':g,'lane':l,'pid':p.pid} for g,l,p,f in jobs]},indent=2))
 errors=[]
 for gpu,lane,proc,log in jobs:
  rc=proc.wait();log.close()
  if rc:errors.append({'gpu':gpu,'lane':lane,'rc':rc})
 (P/'SUPPLEMENT_STATUS.json').write_text(json.dumps({'state':'complete' if not errors else 'error','errors':errors},indent=2))
except Exception:
 (P/'logs/supplement_error.txt').write_text(traceback.format_exc());raise
