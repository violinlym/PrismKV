import json,sys,importlib.util,collections,argparse,hashlib,re,ast
from pathlib import Path
P=Path(__file__).resolve().parent;sys.path.insert(0,str(P/'vendor'));lb=P.parent/'longbench/upstream/LongBench';sys.path.insert(0,str(lb))
from metrics import qa_f1_score,rouge_zh_score,qa_f1_zh_score,rouge_score,classification_score,retrieval_score,retrieval_zh_score,count_score,code_sim_score
spec=importlib.util.spec_from_file_location('official_longbench_eval',lb/'eval.py');le=importlib.util.module_from_spec(spec);spec.loader.exec_module(le)
ap=argparse.ArgumentParser();ap.add_argument('--suite',choices=['longbench','ruler','ruler16k32k'],required=True);a=ap.parse_args();root=P.parent/'ruler';docs=json.loads((root/'manifest16k_32k.json').read_text()) if a.suite=='ruler16k32k' else json.loads((root/'manifest64.json').read_text());rows=[];seen=set();predictions={};references={}
if a.suite in ('ruler','ruler16k32k'):
 import yaml
 cfg=yaml.safe_load((root/'upstream/scripts/synthetic.yaml').read_text());spec=importlib.util.spec_from_file_location('ruler_metrics',root/'upstream/scripts/eval/synthetic/constants.py');rm=importlib.util.module_from_spec(spec);spec.loader.exec_module(rm)
 tree=ast.parse((root/'upstream/scripts/eval/evaluate.py').read_text());fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='postprocess_pred');ns={'re':re};exec(compile(ast.Module(body=[fn],type_ignores=[]),'<official postprocess_pred>','exec'),ns);postprocess=ns['postprocess_pred']
for f in (root/'results').glob('*.json'):
 d=json.loads(f.read_text());key=(d['method'],d['manifest_index']);
 if a.suite=='ruler16k32k' and d['manifest_index']>=len(docs):continue
 assert key not in seen,('duplicate',key);seen.add(key);doc=docs[d['manifest_index']];assert d['doc_id']==doc['doc_id'] and d['answers']==doc['answers'];assert d['manifest_sha256'] in {hashlib.sha256((root/'manifest64.json').read_bytes()).hexdigest(),hashlib.sha256((root/'manifest16k_32k.json').read_bytes()).hexdigest()}
 if d['method'].startswith('anchor'):
  assert d['final_cache_bytes']+d['final_metadata']<=d['final_full_bytes']//4
  assert d['initial_cache_bytes']+d['initial_metadata']<=d['initial_full_bytes']//4
 if a.suite=='longbench':
  pred=d['text']
  if doc['subtask'] in ['trec','triviaqa','samsum','lsht']:pred=pred.lstrip('\n').split('\n')[0]
  score=max(le.dataset2metric[doc['subtask']](pred,g,all_classes=doc['all_classes']) for g in doc['answers'])*100
 else:
  pred=postprocess(d['text'],cfg[doc['subtask']]);score=rm.TASKS[cfg[doc['subtask']]['task']]['metric_fn']([pred],[doc['answers']])
 predictions[key]=pred;references[key]=doc['answers']
 rows.append(dict(method=d['method'],task=doc['subtask'],length_band=doc.get('length_band'),index=d['manifest_index'],score=score,source=str(f),source_sha256=hashlib.sha256(f.read_bytes()).hexdigest()))
summary=[]
for m,band in sorted({(r['method'],r['length_band']) for r in rows},key=str):
 tasks={d['subtask'] for d in docs if d.get('length_band')==band};task_scores={};n=0
 for task in sorted(tasks):
  rr=[r for r in rows if r['method']==m and r['length_band']==band and r['task']==task];n+=len(rr)
  if rr and a.suite in ('ruler','ruler16k32k'):
   metric=rm.TASKS[cfg[task]['task']]['metric_fn'];mean=metric([predictions[(m,r['index'])] for r in rr],[references[(m,r['index'])] for r in rr])
  else:mean=round(sum(r['score'] for r in rr)/len(rr),2) if rr else None
  task_scores[task]={'n':len(rr),'mean':mean}
 complete=n==sum(d.get('length_band')==band for d in docs)
 summary.append(dict(method=m,length_band=band,scored=n,complete=complete,task_scores=task_scores,macro_score=sum(v['mean'] for v in task_scores.values())/len(tasks) if complete else None))
(root/('scored_results_16k32k.json' if a.suite=='ruler16k32k' else 'scored_results.json')).write_text(json.dumps(dict(summary=summary,rows=rows,metric='official task metric percent; equal task macro average; exploratory stratified pilot'),indent=2));print(json.dumps(summary,indent=2))
