import json,time,subprocess,sys
from pathlib import Path
P=Path(__file__).resolve().parent
folders={'native_pilot':('full','fts_exact'),'latent_pilot':('latent_fts',),'conservative_pilot':('conservative',)}
def outputs():
 return [f for folder,methods in folders.items() for f in (P/'results'/folder).glob('*.json') if json.loads(f.read_text())['method'] in methods]
for _ in range(240):
 fs=outputs();print('completed',len(fs),'/ 256',flush=True)
 if len(fs)==256:break
 errors=[]
 for f in (P/'logs').glob('run*.log'):
  s=f.read_text()
  if 'Traceback (most recent call last)' in s:errors.append(str(f))
 if errors:raise RuntimeError(errors)
 time.sleep(30)
else:raise TimeoutError('Evaluation did not finish within two hours')
subprocess.run(['unshare','-Urn',sys.executable,str(P/'score_code_pilot.py')],check=True)
subprocess.run([sys.executable,str(P/'summarize.py')],check=True)
x=json.loads((P/'results/comparison.json').read_text())
assert len(x['summary'])==16 and all(r['scored']==16 for r in x['summary'])
assert all(r['scored']==12 for r in x['new_cohort_summary'])
lines=['# 64 题固定配置评估','', '每个数据集 16 题；原开发 4 题 + 新增 12 题。算法和校准参数冻结。', '', '| 方法 | 数据集 | 全部 16 题 | 新增 12 题 | 最大常驻比例 |','|---|---|---:|---:|---:|']
for r in x['summary']:
 n=next(n for n in x['new_cohort_summary'] if (n['method'],n['task'])==(r['method'],r['task']))
 lines.append(f"| {r['method']} | {r['task']} | {r['correct']}/16 | {n['correct']}/12 | {r['max_cache_ratio']:.6f} |")
lines += ['', '常驻比例不是峰值显存；FTS 使用原实现约 50% 的预算，latent_fts 才是 25% 的同预算对照。', '评分规则见 SCORING.json：GSM numeric diagnostic；MATH normalized boxed；EvalPlus 0.3.1。', '本实验不调参，也不把 16 题结果视为全量 benchmark 或统计意义上的近无损证明。']
(P/'RESULT.md').write_text('\n'.join(lines)+'\n')
print('COMPLETE',flush=True)
