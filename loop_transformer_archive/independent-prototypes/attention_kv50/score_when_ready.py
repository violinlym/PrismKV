import time,json,subprocess
from pathlib import Path
P=Path(__file__).resolve().parent;PY=str(P.parent/'.venv-gpu/bin/python')
def status(state,**kw):(P/'SCORING_STATUS.json').write_text(json.dumps(dict(state=state,updated=time.time(),**kw),indent=2))
status('waiting_for_candidates')
while True:
 counts={m:len(list((P/'results/slots_pilot').glob('*_'+m+'.json'))) for m in ['attention_kv_plain','attention_kv_window20']}
 if all(n==256 for n in counts.values()):break
 upstream=json.loads((P.parent/'full_baselines_v2/COMBINED_STATUS.json').read_text())
 if any(e.get('method') in counts for e in upstream.get('errors',[])):status('generation_error');raise RuntimeError('Candidate generation failed')
 time.sleep(20)
status('scoring');jobs=[]
for w in range(8):
 log=(P/'logs'/f'early_score_{w}.log').open('w');proc=subprocess.Popen(['unshare','-Urn',PY,str(P/'score_candidates.py'),'--worker',str(w),'--workers','8'],stdout=log,stderr=subprocess.STDOUT);jobs.append((proc,log))
errors=[]
for proc,log in jobs:
 rc=proc.wait();log.close()
 if rc:errors.append(log.name)
if errors:status('error',logs=errors);raise RuntimeError(errors)
with (P/'logs/early_summary.log').open('w') as log:subprocess.run([PY,str(P/'summarize_candidates.py')],stdout=log,stderr=subprocess.STDOUT,check=True)
r=json.loads((P/'results/reviewed_comparison.json').read_text());assert len(r['summary'])==8 and all(x['scored']==64 for x in r['summary']);status('complete')
