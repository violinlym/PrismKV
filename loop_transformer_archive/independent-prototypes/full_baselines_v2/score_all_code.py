"""Task-parallel EvalPlus scoring with official MBPP deserialization."""
import argparse,json,hashlib,pickle,traceback
from pathlib import Path
from evalplus.data.mbpp import mbpp_deserialize_inputs
from evalplus.sanitize import sanitize
from evalplus.evaluate import check_correctness
from evalplus.gen.util import trusted_exec
from evalplus.eval._special_oracle import MBPP_OUTPUT_NOT_NONE_TASKS
P=Path(__file__).resolve().parent

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--worker',type=int,default=0);ap.add_argument('--workers',type=int,default=8);a=ap.parse_args()
 targets=json.loads((P/'code_targets.json').read_text());files={}
 for root,folder in [(P,'native_pilot'),(P.parent/'attention_kv50','slots_pilot')]:
  for f in (root/'results'/folder).glob('*.json'):
   d=json.loads(f.read_text())
   if d['method'] not in {'full','fts_exact','attention_kv_plain','attention_kv_window20'}:continue
   if d['doc_id'] in targets:files.setdefault(d['doc_id'],[]).append((folder,f,d))
 out=P/'results/code_scores';out.mkdir(exist_ok=True);cache=P/'results/oracle';cache.mkdir(exist_ok=True)
 errors=[]
 for unit,task in enumerate(sorted(targets)):
  if unit%a.workers!=a.worker:continue
  pending=[x for x in files.get(task,[]) if not (out/(x[0]+'_'+x[1].name)).exists()]
  if not pending:continue
  try:
   t=targets[task];dataset='mbpp' if task.startswith('Mbpp') else 'humaneval'
   if dataset=='mbpp':
    for part in ['base','plus']:t[part+'_input']=mbpp_deserialize_inputs(task,t[part+'_input'])
   oracle_path=cache/(task.replace('/','_')+'.pkl')
   if oracle_path.exists():oracle=pickle.loads(oracle_path.read_bytes())
   else:
    oracle={}
    for part in (['base','plus'] if dataset=='mbpp' else ['base']):
     oracle[part],oracle[part+'_time']=trusted_exec(t['prompt']+t['canonical_solution'],t[part+'_input'],t['entry_point'],record_time=True,output_not_none=t['entry_point'] in MBPP_OUTPUT_NOT_NONE_TASKS)
    temp=oracle_path.with_suffix('.tmp');temp.write_bytes(pickle.dumps(oracle));temp.replace(oracle_path)
   for folder,f,d in pending:
    solution=sanitize(t['prompt']+d['text'],entrypoint=t['entry_point'])
    r=check_correctness(dataset,0,t,solution,oracle,base_only=dataset=='humaneval',fast_check=False,min_time_limit=1.,gt_time_limit_factor=4.)
    row=dict(task=task,method=d['method'],source=str(f),source_sha256=hashlib.sha256(f.read_bytes()).hexdigest(),scorer='evalplus 0.3.1; official MBPP deserialization; HumanEval base / MBPP plus',base=r['base'][0],plus=r.get('plus',['not_requested'])[0],solution=solution, oracle_sha256=hashlib.sha256(oracle_path.read_bytes()).hexdigest(), base_details=list(map(bool,r['base'][1])), plus_details=list(map(bool,r['plus'][1])) if dataset=='mbpp' else [], min_time_limit=1.,gt_time_limit_factor=4.)
    row['correct']=row['base']=='pass' and (dataset=='humaneval' or row['plus']=='pass')
    dest=out/(folder+'_'+f.name);temp=dest.with_suffix('.tmp');temp.write_text(json.dumps(row));temp.replace(dest)
    print(task,d['method'],row['correct'],flush=True)
  except Exception:errors.append(dict(task=task,error=traceback.format_exc()))
 (P/'logs'/f'scoring_errors_{a.worker}.json').write_text(json.dumps(errors,indent=2))
 if errors:raise RuntimeError(f'{len(errors)} scoring errors; inspect log')
if __name__=='__main__':main()
