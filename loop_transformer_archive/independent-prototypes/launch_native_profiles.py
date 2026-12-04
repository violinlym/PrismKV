import os,subprocess,time,json
from pathlib import Path
P=Path(__file__).resolve().parent
while not (P/'model/model.safetensors').exists():time.sleep(5)
workers=[]
for g in range(8):
 f=(P/'logs'/f'native_profile{g}.log').open('w')
 p=subprocess.Popen([str(P/'.venv-gpu/bin/python'),str(P/'profile_native.py'),'--worker',str(g)],env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(g),TOKENIZERS_PARALLELISM='false'),stdout=f,stderr=subprocess.STDOUT)
 workers.append((g,p,f))
(P/'logs/native_profile_pids.json').write_text(json.dumps({g:p.pid for g,p,f in workers}))
statuses={}
for g,p,f in workers:statuses[g]=p.wait();f.close()
(P/'logs/native_profile_exit.json').write_text(json.dumps(statuses))
