import json,time,subprocess,traceback
from pathlib import Path
from import_results import import_from
P=Path(__file__).resolve().parent;A=P.parent/'native_anchor50';PY=str(P.parent/'.venv-gpu/bin/python')
def status(stage,**kw):(P/'PIPELINE_STATUS.json').write_text(json.dumps(dict(stage=stage,updated=time.time(),**kw),indent=2))
try:
 pid=int((A/'EVALUATION_PID').read_text());status('waiting_existing32',upstream_pid=pid)
 while True:
  proc=Path('/proc')/str(pid)/'cmdline';live=proc.exists() and b'evaluate32.py' in proc.read_bytes();state=json.loads((A/'STATUS.json').read_text())
  if state['state']=='complete':break
  if not live or state['state']=='error':raise RuntimeError('Upstream32 did not complete; preserve live workers and inspect before resuming')
  time.sleep(20)
 imported=import_from(A,'manifest32.json','slots_pilot',{'native_anchor50'});assert len(list((P/'results/slots_pilot').glob('*_native_anchor50.json')))==128
 status('running_added32',reused_candidate_outputs=128,baseline_outputs=512)
 with (P/'logs/evaluate64.log').open('w') as log:subprocess.run([PY,str(P/'evaluate64.py')],stdout=log,stderr=subprocess.STDOUT,check=True)
 status('complete')
except Exception:
 (P/'logs/pipeline_error.txt').write_text(traceback.format_exc());status('error');raise
