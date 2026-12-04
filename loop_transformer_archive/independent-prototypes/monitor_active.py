"""Read-only compact view of active experiment supervisors and workers."""
from pathlib import Path
import json,time
P=Path(__file__).resolve().parent
for name in ['long_context_append','anchor_compete75_mean','anchor_compete50','anchor_route75','anchor_route50']:
 root=P/name;f=root/'STATUS.json'
 if not f.exists():f=root/'WAIT_STATUS.json'
 if not f.exists():print(name,'no status');continue
 s=json.loads(f.read_text());workers=s.get('workers',[]);live=0
 for w in workers:
  path=Path('/proc')/str(w['pid'])/'cmdline'
  try:live+=bool(path.read_bytes())
  except FileNotFoundError:pass
 counts=s.get('counts',{})
 if name=='long_context_append':
  counts={suite:[sum(v[1] for k,v in counts.items() if suite in k),sum(v[0] for k,v in counts.items() if suite in k)] for suite in ['longbench','ruler']}
 pidfile=root/('PIPELINE_PID' if (root/'STATUS.json').exists() else 'LAUNCH_PID');alive=False
 if pidfile.exists():
  try:alive=bool((Path('/proc')/pidfile.read_text().strip()/'cmdline').read_bytes())
  except FileNotFoundError:pass
 out={'state':s['state'],'counts':counts,'workers':f'{live}/{len(workers)}','supervisor_live':alive,'status_age_s':round(time.time()-s['updated'])}
 if s.get('errors'):out['errors']=s['errors']
 print(name,json.dumps(out))
 if (root/'GATE.json').exists():print('gate', (root/'GATE.json').read_text())
