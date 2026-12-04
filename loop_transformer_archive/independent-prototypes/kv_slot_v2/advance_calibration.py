import os,json,time,subprocess,traceback
from pathlib import Path
P=Path(__file__).resolve().parent;PY=str(P.parent/'.venv-gpu/bin/python');start=time.time()
def status(stage,**kwargs):(P/'STATUS.json').write_text(json.dumps(dict(stage=stage,started=start,updated=time.time(),**kwargs),indent=2))
def parallel(script,label):
 jobs=[]
 for g in range(8):
  log=(P/'logs'/f'{label}_{g}.log').open('w');proc=subprocess.Popen([PY,str(P/script),'--worker',str(g)],env={**os.environ,'CUDA_VISIBLE_DEVICES':str(g),'OMP_NUM_THREADS':'2'},stdout=log,stderr=subprocess.STDOUT);jobs.append((proc,log))
 status(label,pids=[p.pid for p,_ in jobs])
 codes=[]
 for proc,log in jobs:codes.append(proc.wait());log.close()
 if any(codes):raise RuntimeError((label,codes))
try:
 parallel('profile_propagation.py','propagation')
 log=(P/'logs/distill.log').open('w');proc=subprocess.Popen([PY,'-m','torch.distributed.run','--standalone','--nproc_per_node=8',str(P/'distill_codec.py')],env={**os.environ,'OMP_NUM_THREADS':'2'},stdout=log,stderr=subprocess.STDOUT);status('distillation',pid=proc.pid);code=proc.wait();log.close()
 if code:raise RuntimeError(('distill',code))
 parallel('check_coverage_trained.py','coverage_trained')
 rows=[r for f in (P/'results').glob('coverage_trained_*.json') for r in json.loads(f.read_text())];assert len(rows)==16
 summary=[]
 for source in sorted({r['source'] for r in rows}):
  rs=[r for r in rows if r['source']==source];summary.append(dict(source=source,n=len(rs),mean_kl=sum(r['mean_kl'] for r in rs)/len(rs),K_error=sum(r['relative_K_error'] for r in rs)/len(rs),V_error=sum(r['relative_V_error'] for r in rs)/len(rs)))
 (P/'results/trained_coverage_summary.json').write_text(json.dumps(summary,indent=2));status('calibration_complete',summary=summary)
except Exception:
 (P/'logs/pipeline_error.txt').write_text(traceback.format_exc());status('error');raise
