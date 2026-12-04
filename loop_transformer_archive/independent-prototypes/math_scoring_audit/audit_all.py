import json, hashlib, collections
from pathlib import Path
from scorer_v2 import equivalent, extract_answer
from math_normalize import is_equiv, last_boxed_only_string, remove_boxed
P=Path(__file__).resolve().parent; B=P.parent
sources=[('independent_gain50','native_pilot'),('native_anchor64','slots_pilot'),('attention_bundles','slots_pilot'),('independent_gain50','slots_pilot'),('marginal_gain50','slots_pilot')]
rows=[]
for directory,folder in sources:
 for f in sorted((B/directory/'results'/folder).glob('*.json')):
  d=json.loads(f.read_text())
  if d.get('task')!='math500':continue
  box=last_boxed_only_string(d['text'])
  try: old=remove_boxed(box) if box else None
  except (AssertionError,TypeError): old=None
  new=extract_answer(d['text']); old_ok=old is not None and is_equiv(old,str(d['gold'])); new_ok=equivalent(new,str(d['gold']))
  rows.append(dict(method=d['method'],index=d['manifest_index'],gold=d['gold'],old_extracted=old,new_extracted=new,old_correct=old_ok,new_correct=new_ok,changed=old_ok!=new_ok,stop_reason=d['stop_reason'],source=str(f),source_sha256=hashlib.sha256(f.read_bytes()).hexdigest()))
summary=[]
for m in sorted({r['method'] for r in rows}):
 rr=[r for r in rows if r['method']==m];assert len({r['index'] for r in rr})==len(rr)
 summary.append(dict(method=m,scored=len(rr),expected=64,old_correct=sum(r['old_correct'] for r in rr),new_correct=sum(r['new_correct'] for r in rr),changed_indices=[r['index'] for r in rr if r['changed']]))
report=dict(scope='Conservative scorer correction applied identically to all methods; partial methods are not complete accuracy comparisons; original scores preserved',scorer_sha256=hashlib.sha256((P/'scorer_v2.py').read_bytes()).hexdigest(),summary=summary,rows=rows)
(P/'comparison_v2.json').write_text(json.dumps(report,indent=2));print(json.dumps(summary,indent=2))
