import json, os, subprocess, traceback
from pathlib import Path
P=Path(__file__).resolve().parent
B=P.parent
PYTHON=str(B/'.venv-gpu/bin/python')
manifest=B/'ruler/manifest16k_32k.json'
out=B/'ruler/results'
methods=['full','fts_exact','anchor75','anchor90']
procs=[]
try:
    for gpu,method in enumerate(methods*2):
        log=(P/'logs'/f'resume16k32k_gpu{gpu}_{method}.log').open('w')
        env={**os.environ,'CUDA_VISIBLE_DEVICES':str(gpu),'OMP_NUM_THREADS':'2','TOKENIZERS_PARALLELISM':'false'}
        proc=subprocess.Popen([PYTHON,str(P/'run_long.py'),'--manifest',str(manifest),'--output',str(out),'--method',method],stdout=log,stderr=subprocess.STDOUT,env=env)
        procs.append((proc,log,gpu,method))
    status=P/'RULER_16K32K_STATUS.json'
    status.write_text(json.dumps({'state':'generating','manifest':str(manifest),'methods':methods,'workers':[{'gpu':g,'pid':p.pid,'method':m} for p,l,g,m in procs]},indent=2))
    errors=[]
    for proc,log,gpu,method in procs:
        rc=proc.wait();log.close()
        if rc: errors.append({'gpu':gpu,'method':method,'exit':rc})
    counts={m:len(list(out.glob(f'*_{m}.json'))) for m in methods}
    status.write_text(json.dumps({'state':'generation_complete' if not errors else 'generation_error','counts':counts,'errors':errors},indent=2))
    if errors: raise RuntimeError(errors)
except Exception:
    (P/'logs/resume16k32k_error.txt').write_text(traceback.format_exc())
    raise
