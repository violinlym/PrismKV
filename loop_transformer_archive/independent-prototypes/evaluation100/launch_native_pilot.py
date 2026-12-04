"""Wait for a fully published HF weight, run parity smoke, then eight workers."""
import os,subprocess,time,json
from pathlib import Path
P=Path(__file__).resolve().parent
py=str(P/'.venv-gpu/bin/python')
while not (P/'model/model.safetensors').exists():
 time.sleep(10)
env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',TOKENIZERS_PARALLELISM='false')
with (P/'logs/native_smoke.log').open('w') as f:
 subprocess.run([py,str(P/'run_native_pilot.py'),'--smoke','--workers','1'],env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
workers=[]
for gpu in range(8):
 f=(P/'logs'/f'native_worker{gpu}.log').open('w')
 env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),TOKENIZERS_PARALLELISM='false')
 p=subprocess.Popen([py,str(P/'run_native_pilot.py'),'--worker',str(gpu)],env=env,stdout=f,stderr=subprocess.STDOUT)
 workers.append((gpu,p,f))
(P/'logs/native_pilot_pids.json').write_text(json.dumps({g:p.pid for g,p,f in workers}))
statuses={}
for g,p,f in workers:statuses[g]=p.wait();f.close()
(P/'logs/native_pilot_exit.json').write_text(json.dumps(statuses))
