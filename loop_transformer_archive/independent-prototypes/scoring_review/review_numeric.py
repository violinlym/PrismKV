import json, re, sys, collections
from decimal import Decimal, InvalidOperation
from pathlib import Path
P=Path(__file__).resolve().parent; B=P.parent
sys.path.insert(0,str(P/'vendor'))
sys.path.insert(0,str(B/'math_scoring_audit'))
from scorer_v2 import extract_answer, equivalent, normalize_wrapper
from math_verify import parse, verify, LatexExtractionConfig

manifest=json.loads((B/'marginal_gain50/manifest64.json').read_text())
records=json.loads((P/'inventory.json').read_text())['records']; rows=[]
for rec in records:
    if rec['task'] not in ('gsm8k','math500'):continue
    d=json.loads(Path(rec['source']).read_text()); doc=manifest[rec['index']]
    row=dict(rec)
    if rec['task']=='gsm8k':
        raw=d['text']; text=raw.split('\nQ:')[0]
        pattern=doc['filter']['filter'][0]['regex_pattern']
        matches=re.findall(pattern,raw);strict=matches[0] if matches else '[invalid]'
        def norm(s):
            s=s.lower() if doc['metric_kwargs'].get('ignore_case') else s
            for pat in doc['metric_kwargs']['regexes_to_ignore']:s=re.sub(pat,'',s)
            return s
        strict_ok=norm(strict)==norm(str(doc['gold']))
        explicit=re.findall(r'(?:[Tt]he answer is|####)\s*\$?\s*(-?[\d,]+(?:\.\d+)?)',text)
        matches=explicit or re.findall(r'-?\d[\d,]*(?:\.\d+)?',text)
        flexible=matches[-1].replace(',','') if matches else None
        try:flex_ok=flexible is not None and Decimal(flexible)==Decimal(str(doc['gold']))
        except InvalidOperation:flex_ok=False
        row.update(strict_correct=strict_ok, diagnostic_correct=flex_ok, strict_answer=strict,
                   diagnostic_answer=flexible, used_numeric_fallback=not bool(explicit),
                   needs_review=strict_ok!=flex_ok)
    else:
        answer=extract_answer(d['text']); corrected=equivalent(answer,str(doc['gold']))
        def math_parse(s):
            return parse('$'+normalize_wrapper(s)+'$',extraction_config=[LatexExtractionConfig()],fallback_mode='no_fallback',parsing_timeout=3)
        gold=math_parse(str(doc['gold'])); pred=math_parse(answer) if answer is not None else []
        symbolic=bool(gold and pred and verify(gold,pred,allow_set_relation_comp=True,timeout_seconds=3))
        row.update(answer=answer,gold=doc['gold'],corrected_correct=corrected,symbolic_correct=symbolic,
                   symbolic_gold=str(gold),symbolic_prediction=str(pred),needs_review=corrected!=symbolic)
    rows.append(row)
summary=[]
for method,task in sorted({(r['method'],r['task']) for r in rows}):
    rr=[r for r in rows if r['method']==method and r['task']==task]
    keys=['strict_correct','diagnostic_correct'] if task=='gsm8k' else ['corrected_correct','symbolic_correct']
    summary.append(dict(method=method,task=task,n=len(rr),**{k:sum(r[k] for r in rr) for k in keys},disagreements=sum(r['needs_review'] for r in rr)))
(P/'numeric_review.json').write_text(json.dumps(dict(summary=summary,rows=rows),indent=2))
print(json.dumps(summary,indent=2))
