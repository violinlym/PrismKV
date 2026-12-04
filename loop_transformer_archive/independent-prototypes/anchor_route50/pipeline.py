import os,json,time,subprocess,hashlib,shutil,traceback
from pathlib import Path
P=Path(__file__).resolve().parent;PY=str(P.parent/'.venv-gpu/bin/python');jobs={};serial=0;stage='pilot'
def publish(state,root,methods):
 d=dict(state=state,stage=stage,updated=time.time(),root=str(root),counts={m:len(list((root/'results/slots_pilot').glob('*_'+m+'.json'))) for m in methods},workers=[dict(slot=k,pid=v[0].pid,method=v[1]) for k,v in jobs.items()]);tmp=P/'STATUS.tmp';tmp.write_text(json.dumps(d,indent=2));tmp.replace(P/'STATUS.json')
def evaluate(root,methods,total):
 global serial
 while True:
  for k,(proc,m,log) in list(jobs.items()):
   rc=proc.poll()
   if rc is None:continue
   log.close();del jobs[k]
   if rc:raise RuntimeError(f'Generation error {log.name}')
  counts={m:len(list((root/'results/slots_pilot').glob('*_'+m+'.json'))) for m in methods}
  if all(n==total for n in counts.values()):break
  for slot in range(4):
   if slot in jobs:continue
   active={m:sum(x[1]==m for x in jobs.values()) for m in methods};opts=[m for m in methods if total-counts[m]>active[m]]
   if not opts:continue
   m=max(opts,key=lambda m:(total-counts[m])/(active[m]+1));serial+=1;log=(root/'logs'/f'generate_{serial}_{m}.log').open('w');proc=subprocess.Popen([PY,str(root/'run_sparse.py'),'--queue','--method',m],stdout=log,stderr=subprocess.STDOUT,env={**os.environ,'CUDA_VISIBLE_DEVICES':str([2,3,6,7][slot]),'OMP_NUM_THREADS':'2','TOKENIZERS_PARALLELISM':'false'});jobs[slot]=(proc,m,log)
  publish('generating',root,methods);time.sleep(20)
 for proc,m,log in jobs.values():proc.wait();log.close()
 jobs.clear();publish('scoring',root,methods);scorers=[]
 for w in range(8):
  log=(root/'logs'/f'score_{w}.log').open('w');proc=subprocess.Popen(['unshare','-Urn',PY,str(root/'score_candidates.py'),'--worker',str(w),'--workers','8'],stdout=log,stderr=subprocess.STDOUT);scorers.append((proc,log))
 for proc,log in scorers:
  rc=proc.wait();log.close()
  if rc:raise RuntimeError(f'Scoring error {log.name}')
 subprocess.run([PY,str(root/'summarize_candidates.py')],check=True,stdout=(root/'logs/summary.log').open('w'))
 r=json.loads((root/'results/reviewed_comparison.json').read_text());assert all(x['planned']==x['scored'] for x in r['summary']);return r
try:
 methods=['anchor50'];r=evaluate(P,methods,256)
 base=P.parent/'full_baselines_v2';docs=json.loads((base/'pilot_manifest.json').read_text());small=json.loads((P/'manifest64.json').read_text());keys={(d['task'],str(d['doc_id'])) for d in small};br=json.loads((base/'results/reviewed_comparison.json').read_text())['rows'];fts=[x for x in br if x['method']=='fts_exact' and (docs[x['index']]['task'],str(docs[x['index']]['doc_id'])) in keys];assert len(fts)==256
 threshold={k:sum(x[k] for x in fts) for k in ['correct','diagnostic_correct']};candidates=[]
 for m in methods:
  rows=[x for x in r['rows'] if x['method']==m];totals={k:sum(x[k] for x in rows) for k in threshold};promising=all(totals[k]>threshold[k] for k in threshold)
  candidates.append(dict(method=m,totals=totals,promising=promising))
 (P/'GATE.json').write_text(json.dumps(dict(baseline=threshold,candidates=candidates,criterion='Strict and diagnostic totals both exceed same-64 FTS; screening only, not statistical significance'),indent=2))
 selected=[] # 50% diagnostic ablation; reserve automatic full promotion for 75% candidates
 if selected:
  winner=max(selected,key=lambda x:x['totals']['correct'])['method'];stage='full';Q=P.parent/(P.name+'_full');Q.mkdir(exist_ok=True)
  for d in ['logs','results/slots_pilot','results/smoke','results/oracle']:(Q/d).mkdir(parents=True,exist_ok=True)
  if not (Q/'model').exists():(Q/'model').symlink_to(P.parent/'model',target_is_directory=True)
  for f in ['sparse_cache.py','base_cache.py','route_gain.py','run_sparse.py','score_candidates.py','scorer_v2.py']:shutil.copy2(P/f,Q/f)
  shutil.copy2(base/'pilot_manifest.json',Q/'manifest64.json');shutil.copy2(base/'code_targets.json',Q/'code_targets.json')
  text=(P/'summarize_candidates.py').read_text().replace("['anchor50']",repr([winner]));(Q/'summarize_candidates.py').write_text(text)
  for f in (base/'results/oracle').glob('*.pkl'):shutil.copy2(f,Q/'results/oracle'/f.name)
  lookup={(d['task'],str(d['doc_id'])):i for i,d in enumerate(docs)}
  for f in (P/'results/slots_pilot').glob('*_'+winner+'.json'):
   x=json.loads(f.read_text());i=lookup[x['task'],str(x['doc_id'])];assert small[x['manifest_index']]==docs[i];x['manifest_index']=i;x['reuse_record']={'source':str(f),'sha256':hashlib.sha256(f.read_bytes()).hexdigest()};(Q/'results/slots_pilot'/f'{i:03d}_{winner}.json').write_text(json.dumps(x))
  (Q/'FROZEN.json').write_text(json.dumps({f:hashlib.sha256((Q/f).read_bytes()).hexdigest() for f in ['sparse_cache.py','run_sparse.py','manifest64.json','score_candidates.py','summarize_candidates.py']},indent=2));evaluate(Q,[winner],2361);publish('full_evaluation_complete',Q,[winner])
 else:publish('pilot_complete_no_promotion',P,methods)
except Exception:
 (P/'logs/pipeline_error.txt').write_text(traceback.format_exc());publish('error',P,['anchor50']);raise
