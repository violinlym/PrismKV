import json,os,time,subprocess,traceback,hashlib
from pathlib import Path
P=Path(__file__).resolve().parent;PY=str(P.parent/'.venv-gpu/bin/python');methods={'exact_axis_trained_slots96':['--trained','--axis','--method','slots96'],'trained_codec128':['--trained','--method','codec128']};jobs={};serial=100;errors=[];started=time.time()

class ExistingProcess:
 def __init__(self,pid):self.pid=pid
 def poll(self):
  path=Path('/proc')/str(self.pid)
  if not path.exists():return 0
  try:
   if 'run_slots' not in (path/'cmdline').read_bytes().decode(errors='replace'):return 0
  except FileNotFoundError:return 0
  return None
 def wait(self):
  while self.poll() is None:time.sleep(1)
  return 0

for w in json.loads((P/'STATUS.json').read_text()).get('workers',[]):
 proc=ExistingProcess(w['pid'])
 path=Path('/proc')/str(w['pid'])/'cmdline'
 if path.exists() and 'run_slots' in path.read_bytes().decode(errors='replace'):
  jobs[w['slot']]=(proc,w['method'],(P/'logs'/f"adopted_{w['pid']}.log").open('a'))

def counts():
 return {m:len(list((P/'results/slots_pilot').glob('*_'+m+'.json'))) for m in methods}
def status(state):
 c=counts();data=dict(state=state,counts=c,expected_per_method=128,controls_reused=256,started=started,updated=time.time(),errors=errors,workers=[dict(slot=s,pid=v[0].pid,method=v[1]) for s,v in jobs.items()]);temp=P/'STATUS.tmp';temp.write_text(json.dumps(data,indent=2));temp.replace(P/'STATUS.json')
try:
 while True:
  for slot,(proc,m,log) in list(jobs.items()):
   rc=proc.poll()
   if rc is None:continue
   log.close();del jobs[slot]
   if rc:errors.append(dict(method=m,exit=rc,log=log.name))
  if len(errors)>2:raise RuntimeError('Repeated generation errors')
  c=counts()
  if all(n==128 for n in c.values()):break
  for slot in range(32):
   if slot in jobs:continue
   active={m:sum(v[1]==m for v in jobs.values()) for m in methods};available=[m for m in methods if 128-c[m]>active[m]]
   if not available:continue
   m=max(available,key=lambda m:(128-c[m])/(1+active[m]));serial+=1;log=(P/'logs'/f'fast_eval_{serial:03d}_{m}_gpu{slot//4}.log').open('w')
   proc=subprocess.Popen([PY,str(P/('run_slots_fast.py' if m=='exact_axis_trained_slots96' else 'run_slots.py')),'--queue']+methods[m],env={**os.environ,'CUDA_VISIBLE_DEVICES':str(slot//4),'OMP_NUM_THREADS':'2','TOKENIZERS_PARALLELISM':'false'},stdout=log,stderr=subprocess.STDOUT);jobs[slot]=(proc,m,log)
  status('generating');time.sleep(20)
 for proc,_,log in jobs.values():proc.wait();log.close()
 jobs.clear();status('scoring');scorers=[]
 for worker in range(8):
  log=(P/'logs'/f'score32_{worker}.log').open('w');proc=subprocess.Popen(['unshare','-Urn',PY,str(P/'score_code_exact.py'),'--worker',str(worker),'--workers','8'],stdout=log,stderr=subprocess.STDOUT);scorers.append((proc,log))
 for proc,log in scorers:
  rc=proc.wait();log.close()
  if rc:errors.append(dict(stage='scoring',exit=rc,log=log.name))
 with (P/'logs/summary32.log').open('w') as log:subprocess.run([PY,str(P/'summarize.py')],stdout=log,stderr=subprocess.STDOUT,check=True)
 report=json.loads((P/'results/comparison.json').read_text());selected=[r for r in report['summary'] if r['method'] in set(methods)|{'full','fts_exact'}];assert len(selected)==16
 complete=all(r['scored']==32 for r in selected)
 lines=['# 独立 K/V slot 原型：每数据集32题','', '| 方法 | GSM8K | MATH500 | MBPP+ | HumanEval | 总正确数 /128 |','|---|---:|---:|---:|---:|---:|']
 for m in ['full','fts_exact','trained_codec128','exact_axis_trained_slots96']:
  rs={r['task']:r for r in selected if r['method']==m};v=[rs[t]['correct'] for t in ['gsm8k','math500','mbpp_plus','humaneval']];lines.append('| '+m+' | '+' | '.join(map(str,v))+f' | {sum(v)} |')
 lines+=['','Complete: '+str(complete), 'FTS约50%常驻容量；均匀codec及独立slot候选≤25%。共享codec参数额外报告，不包含在随上下文增长的KV容量中。','这是BF16低秩基础码＋独立K/V残差slot；不是hidden-state backing，也不是全向量原生版本slot。','完整设计与局限见DESIGN.md；未证明速度提升，当前参考实现会重建历史KV。']
 (P/'RESULT32.md').write_text('\n'.join(lines)+'\n');status('complete' if complete else 'incomplete')
except Exception:
 (P/'logs/evaluate32_error.txt').write_text(traceback.format_exc());status('error');raise
