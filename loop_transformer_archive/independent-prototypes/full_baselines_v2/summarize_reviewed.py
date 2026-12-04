import json,re,hashlib,collections
from pathlib import Path
from decimal import Decimal,InvalidOperation
from scorer_v2 import extract_answer,equivalent
P=Path(__file__).resolve().parent
summary=[];rows=[];issues=[]
for root,folder,manifest,methods in [(P,'native_pilot','pilot_manifest.json',['full','fts_exact']),(P.parent/'attention_kv50','slots_pilot','manifest64.json',['attention_kv_plain','attention_kv_window20'])]:
 docs=json.loads((root/manifest).read_text())
 for method in methods:
  for i,d in enumerate(docs):
   f=root/'results'/folder/f'{i:03d}_{method}.json'
   if not f.exists():continue
   x=json.loads(f.read_text());assert (x['task'],x['doc_id'],x.get('gold'))==(d['task'],d['doc_id'],d.get('gold'))
   row={'method':method,'task':d['task'],'index':i,'source':str(f),'sha256':hashlib.sha256(f.read_bytes()).hexdigest()}
   if method.startswith('attention_kv'):
    assert x['context_coverage']==1.
    assert x['initial_cache_bytes']+x['initial_metadata']<=x['initial_full_bytes']//2
    assert x['final_cache_bytes']+x['final_metadata']<=x['final_full_bytes']//2
   if d['task']=='gsm8k':
    matches=re.findall(d['filter']['filter'][0]['regex_pattern'],x['text']);answer=matches[0] if matches else '[invalid]'
    def norm(s):
     if d['metric_kwargs'].get('ignore_case'):s=s.lower()
     for pat in d['metric_kwargs']['regexes_to_ignore']:s=re.sub(pat,'',s)
     return s
    correct=norm(answer)==norm(str(d['gold']));text=x['text'].split('\nQ:')[0];explicit=re.findall(r'(?:[Tt]he answer is|####)\s*\$?\s*(-?[\d,]+(?:\.\d+)?)',text);matches=explicit or re.findall(r'-?\d[\d,]*(?:\.\d+)?',text)
    answer2=matches[-1].replace(',','') if matches else None
    try:diagnostic=answer2 is not None and Decimal(answer2)==Decimal(str(d['gold']))
    except InvalidOperation:diagnostic=False
    row.update(answer=answer,diagnostic_answer=answer2,used_fallback=not bool(explicit))
   elif d['task']=='math500':
    answer=extract_answer(x['text']);correct=diagnostic=equivalent(answer,str(d['gold']));row['answer']=answer
   else:
    score=P/'results/code_scores'/(folder+'_'+f.name)
    if not score.exists():continue
    sc=json.loads(score.read_text());assert sc['source_sha256']==row['sha256'];correct=diagnostic=sc['correct']
   row.update(correct=correct,diagnostic_correct=diagnostic);rows.append(row)
  for task,count in collections.Counter(d['task'] for d in docs).items():
   rr=[r for r in rows if r['method']==method and r['task']==task]
   summary.append(dict(method=method,task=task,planned=count,scored=len(rr),correct=sum(r['correct'] for r in rr),diagnostic_correct=sum(r['diagnostic_correct'] for r in rr)))
(P/'results/reviewed_comparison.json').write_text(json.dumps({'summary':summary,'rows':rows,'issues':issues},indent=2));print(json.dumps(summary,indent=2))
