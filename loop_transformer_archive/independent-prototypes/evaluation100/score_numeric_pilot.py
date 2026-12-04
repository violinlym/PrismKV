"""Pilot-only exact numeric extraction; not the frozen external official scorer."""
import json,re
from decimal import Decimal,InvalidOperation
from pathlib import Path
P=Path(__file__).resolve().parent
rows=[]
for path in sorted((P/'results/native_pilot').glob('*.json')):
 d=json.loads(path.read_text())
 if d['task'] not in ['gsm8k','math500']:continue
 text=d['text'];answer=None
 if d['task']=='gsm8k':
  matches=re.findall(r'(?:[Tt]he answer is|####)\s*\$?\s*(-?[\d,]+(?:\.\d+)?)',text)
 else:matches=re.findall(r'\\boxed\{\s*(-?[\d,]+(?:\.\d+)?)\s*\}',text)
 if matches:answer=matches[-1].replace(',','')
 try:correct=answer is not None and Decimal(answer)==Decimal(str(d['gold']).replace(',',''))
 except InvalidOperation:correct=None
 rows.append(dict(task=d['task'],index=d['manifest_index'],method=d['method'],gold=d['gold'],answer=answer,correct=correct,stop_reason=d['stop_reason'],generated_tokens=len(d['generated_ids'])))
summary={}
for row in rows:
 key=row['task']+'/'+row['method'];s=summary.setdefault(key,dict(correct=0,total=0,unparsed=0));s['total']+=1;s['correct']+=int(row['correct'] is True);s['unparsed']+=int(row['answer'] is None)
out=dict(scope='Provisional exact numeric pilot scorer; inspect unparsed answers; code tasks unscored',summary=summary,rows=rows)
(P/'results/numeric_pilot_scores.json').write_text(json.dumps(out,indent=2));print(json.dumps(summary,indent=2))
