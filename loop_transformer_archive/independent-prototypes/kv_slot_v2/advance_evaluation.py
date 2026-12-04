import os,json,time,subprocess,traceback,statistics,hashlib
from pathlib import Path
P=Path(__file__).resolve().parent;PY=str(P.parent/'.venv-gpu/bin/python')
def status(stage,**kw):
 (P/'EVALUATION_STATUS.json').write_text(json.dumps(dict(stage=stage,updated=time.time(),**kw),indent=2))
try:
 status('profiling_version_gain')
 for batch in range(4):
  jobs=[]
  for g in range(8):
   w=batch*8+g;log=(P/'logs'/f'component_{w}.log').open('w');proc=subprocess.Popen([PY,str(P/'profile_components.py'),'--worker',str(w)],env={**os.environ,'CUDA_VISIBLE_DEVICES':str(g),'OMP_NUM_THREADS':'2'},stdout=log,stderr=subprocess.STDOUT);jobs.append((proc,log))
  for proc,log in jobs:
   rc=proc.wait();log.close()
   if rc:raise RuntimeError(f'profiling failed: {log.name}')
  status('profiling_version_gain',completed=(batch+1)*8,total=32)
 groups={(l,k):[] for l in range(24) for k in range(2)}
 for w in range(32):
  for row in json.loads((P/'results/component_profile'/f'{w}.json').read_text())['rows']:groups[row['layer'],row['kind']].append(row)
 ratios={key:max(0.,sum(r['actual_gain'] for r in rows))/max(1e-30,sum(r['proxy_sum'] for r in rows)) for key,rows in groups.items()}
 positive=[v for v in ratios.values() if v>0]
 if not positive:raise RuntimeError('No positive restoration gains; allocation calibration invalid')
 floor=statistics.median(positive)*.05;values={k:max(v,floor) for k,v in ratios.items()};scale=statistics.mean(values.values());weights=[[values[l,k]/scale for k in range(2)] for l in range(24)]
 (P/'calibration/axis_weights_exact.json').write_text(json.dumps(dict(weights=weights,definition='positive mean causal KL reduction / exact fine proxy sum; 5% positive median floor; mean normalized',sequences=16,uses_evaluation_answers=False),indent=2))
 files=['manifest32.json','slot_cache.py','slot_cache_exact.py','slot_cache_fast.py','run_slots.py','run_slots_fast.py','calibration/codec_trained.pt','calibration/axis_weights_exact.json']
 (P/'FROZEN32.json').write_text(json.dumps(dict(created=time.time(),files={f:hashlib.sha256((P/f).read_bytes()).hexdigest() for f in files},samples_per_dataset=32,cache_cap_with_directory=.25,control_source='../kv_slot_v1'),indent=2))
 status('benchmark_running')
 with (P/'logs/evaluate32.log').open('w') as log:subprocess.run([PY,str(P/'evaluate32_fast.py')],stdout=log,stderr=subprocess.STDOUT,check=True)
 status('benchmark_finished',result=str(P/'RESULT32.md'))
except Exception:
 (P/'logs/evaluation_pipeline_error.txt').write_text(traceback.format_exc());status('error');raise
