import json,re,csv,collections
from decimal import Decimal,InvalidOperation
from math_normalize import last_boxed_only_string,remove_boxed,is_equiv
from pathlib import Path
P=Path(__file__).resolve().parent
folders=['native_pilot','facility_pilot','heads_pilot','bytes_pilot','risk_pilot','recent_pilot','aligned_pilot','aligned_versions_pilot','functional_pilot','replay_pilot','latent_pilot','latent_versions_pilot','conservative_pilot']
rows=[]
for folder in folders:
 for f in sorted((P/'results'/folder).glob('*.json')):
  d=json.loads(f.read_text());score=None;rule='pending_code_scoring';answer=None
  if d['task'] in ['gsm8k','math500']:
   text=d['text'].split('\nQ:')[0]
   if d['task']=='gsm8k':
    matches=re.findall(r'(?:[Tt]he answer is|####)\s*\$?\s*(-?[\d,]+(?:\.\d+)?)',text);rule='explicit_numeric'
    if not matches:matches=re.findall(r'-?\d[\d,]*(?:\.\d+)?',text);rule='last_numeric_diagnostic'
   else:matches=re.findall(r'\\boxed\{\s*(-?[\d,]+(?:\.\d+)?)\s*\}',text);rule='boxed_numeric'
   answer=matches[-1].replace(',','') if matches else None
   try:score=answer is not None and Decimal(answer)==Decimal(str(d['gold']))
   except InvalidOperation:score=None
  if d['task']=='math500':
   boxed=last_boxed_only_string(d['text'])
   try:answer=remove_boxed(boxed) if boxed else None
   except (AssertionError,TypeError):answer=None
   score=answer is not None and is_equiv(answer,str(d['gold']));rule='harness_normalized_boxed'
  if d['task'] not in ['gsm8k','math500']:
   code=P/'results/code_scores'/(folder+'_'+f.name)
   if code.exists():score=json.loads(code.read_text())['correct'];rule='evalplus_0.3.1'
  ratio=(d['final_cache_bytes']+d.get('final_metadata',0))/d['final_full_bytes']
  rows.append(dict(method=d['method'],task=d['task'],index=d['manifest_index'],correct=score,extracted=answer,scoring=rule,cache_ratio=ratio,stop_reason=d['stop_reason'],tokens=len(d['generated_ids']),file=str(f)))
summary=[]
for key in sorted({(r['method'],r['task']) for r in rows}):
 group=[r for r in rows if (r['method'],r['task'])==key]
 summary.append(dict(method=key[0],task=key[1],correct=sum(r['correct'] is True for r in group),scored=sum(r['correct'] is not None for r in group),generated=len(group),planned=16,max_cache_ratio=max(r['cache_ratio'] for r in group)))
new_summary=[]
for key in sorted({(r['method'],r['task']) for r in rows}):
 group=[r for r in rows if (r['method'],r['task'])==key and r['index']>=16]
 new_summary.append(dict(method=key[0],task=key[1],correct=sum(r['correct'] is True for r in group),scored=sum(r['correct'] is not None for r in group),generated=len(group),planned=12))
out=dict(new_cohort_summary=new_summary,scope='Development pilot; GSM flexible numeric diagnostic, MATH harness normalized boxed extraction, EvalPlus 0.3.1; partial/terminated candidates are NOT complete benchmark evaluations',summary=summary,rows=rows)
(P/'results/comparison.json').write_text(json.dumps(out,indent=2))
with (P/'results/comparison.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
for r in summary:print(r['method'],r['task'],str(r['correct'])+'/'+str(r['scored']),'generated',r['generated'])
