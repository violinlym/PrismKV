from pathlib import Path
import subprocess,os,json
P=Path(__file__).resolve().parent
jobs=[]
for g in range(8):
 f=(P/'logs'/f'facility{g}.log').open('w')
 p=subprocess.Popen([str(P/'.venv-gpu/bin/python'),str(P/'run_facility_pilot.py'),'--worker',str(g)],env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(g),TOKENIZERS_PARALLELISM='false'),stdout=f,stderr=subprocess.STDOUT)
 jobs.append((g,p,f))
(P/'logs/facility_pids.json').write_text(json.dumps({g:p.pid for g,p,f in jobs}))
result={}
for g,p,f in jobs:result[g]=p.wait();f.close()
(P/'logs/facility_exit.json').write_text(json.dumps(result))
