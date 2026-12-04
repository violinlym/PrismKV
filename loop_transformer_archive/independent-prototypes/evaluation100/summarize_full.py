import json,re,csv,collections
from decimal import Decimal,InvalidOperation
from math_normalize import last_boxed_only_string,remove_boxed,is_equiv
from pathlib import Path
P=Path(__file__).resolve().parent
folders=['native_pilot','facility_pilot','heads_pilot','bytes_pilot','risk_pilot','recent_pilot','aligned_pilot','aligned_versions_pilot','functional_pilot','replay_pilot','latent_pilot','latent_versions_pilot','conservative_pilot']
docs=json.loads((P/'pilot_manifest.json').read_text())
counts=collections.Counter(d['task'] for d in docs)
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
 summary.append(dict(method=key[0],task=key[1],correct=sum(r['correct'] is True for r in group),scored=sum(r['correct'] is not None for r in group),generated=len(group),planned=counts[key[1]],max_cache_ratio=max(r['cache_ratio'] for r in group)))
new_summary=[]
for key in sorted({(r['method'],r['task']) for r in rows}):
 group=[r for r in rows if (r['method'],r['task'])==key and r['index']>=64]
 new_summary.append(dict(method=key[0],task=key[1],correct=sum(r['correct'] is True for r in group),scored=sum(r['correct'] is not None for r in group),generated=len(group),planned=counts[key[1]]-16))
out=dict(new_cohort_summary=new_summary,scope='100 sampled cases per dataset with frozen configuration; counts must equal planned before claiming completion; GSM flexible numeric diagnostic, MATH harness normalized boxed extraction, EvalPlus 0.3.1; partial/terminated candidates are NOT complete benchmark evaluations',summary=summary,rows=rows)
(P/'results/comparison.json').write_text(json.dumps(out,indent=2))
with (P/'results/comparison.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
for r in summary:print(r['method'],r['task'],str(r['correct'])+'/'+str(r['scored']),'generated',r['generated'])

lines=['# 每数据集 100 题固定配置评估','', '| 方法 | 数据集 | 正确 | 已评分 / 计划 | 最大常驻缓存比例 |','|---|---|---:|---:|---:|']
for r in summary:
 lines.append(f"| {r['method']} | {r['task']} | {r['correct']} | {r['scored']} / {r['planned']} | {r['max_cache_ratio']:.6f} |")
lines += ['', '原生 FTS 约 50% 缓存；latent_fts 是 25% 的同预算强基线。常驻缓存比例不是峰值显存。', 'GSM 使用此前的 flexible numeric diagnostic，MATH 使用 normalized boxed equivalence，代码使用 EvalPlus 0.3.1（HumanEval base / MBPP plus）。', 'MBPP 按官方函数反序列化测试输入；代码分数重新计算，不复用旧评分。', '新增样本分数、逐题结果及未完成计数见 results/comparison.json；所有数据集和方法全部评分后 STATUS.json 才标记 complete。']
(P/'RESULT.md').write_text('\n'.join(lines)+'\n')
