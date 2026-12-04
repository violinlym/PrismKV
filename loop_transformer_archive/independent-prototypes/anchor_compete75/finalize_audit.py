import json,time,subprocess,collections,traceback
from pathlib import Path
P=Path(__file__).resolve().parent;PY=str(P.parent/'.venv-gpu/bin/python');done=set()
def report(root):
 subprocess.run([PY,str(P/'audit_results.py'),'--root',str(root)],check=True,stdout=(root/'logs/final_audit.log').open('w'))
 candidate=json.loads((root/'results/reviewed_comparison.json').read_text());docs=json.loads((root/'manifest64.json').read_text());b=P.parent/'full_baselines_v2';base_docs=json.loads((b/'pilot_manifest.json').read_text());base_rows=json.loads((b/'results/reviewed_comparison.json').read_text())['rows'];lookup={(r['method'],base_docs[r['index']]['task'],str(base_docs[r['index']]['doc_id'])):r for r in base_rows if r['method'] in ['full','fts_exact']};paired=[]
 for method in sorted({r['method'] for r in candidate['rows']}):
  rr=[r for r in candidate['rows'] if r['method']==method];assert len(rr)==len(docs)
  for baseline in ['full','fts_exact']:
   for metric in ['correct','diagnostic_correct']:
    for task in sorted({d['task'] for d in docs}):
     pairs=collections.Counter()
     for r in rr:
      if r['task']!=task:continue
      d=docs[r['index']];ref=lookup[baseline,task,str(d['doc_id'])];pairs[(bool(r[metric]),bool(ref[metric]))]+=1
     paired.append(dict(method=method,baseline=baseline,metric=metric,task=task,both_correct=pairs[True,True],candidate_only=pairs[True,False],baseline_only=pairs[False,True],both_wrong=pairs[False,False]))
 (root/'results/paired_comparison.json').write_text(json.dumps(paired,indent=2))
try:
 while True:
  s=json.loads((P/'STATUS.json').read_text());targets=[P]
  if s['stage']=='full':targets.append(Path(s['root']))
  for root in targets:
   if root in done or not (root/'results/reviewed_comparison.json').exists():continue
   report(root);done.add(root)
  (P/'AUDIT_STATUS.json').write_text(json.dumps(dict(completed_roots=list(map(str,done)),pipeline_state=s['state'],updated=time.time()),indent=2))
  if s['state'] in ['error','pilot_complete_no_promotion','full_evaluation_complete']:break
  pid=int((P/'PIPELINE_PID').read_text());f=Path('/proc')/str(pid)/'cmdline'
  if not f.exists() or b'pipeline.py' not in f.read_bytes():raise RuntimeError('Pipeline no longer live without terminal status')
  time.sleep(30)
except Exception:
 (P/'logs/finalize_error.txt').write_text(traceback.format_exc());raise
