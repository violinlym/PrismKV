"""EvalPlus 0.3.1 independent local scoring; differs from frozen 0.4.dev scorer."""
import json,hashlib,os
from pathlib import Path
from evalplus.sanitize import sanitize
from evalplus.evaluate import check_correctness
from evalplus.gen.util import trusted_exec
from evalplus.eval._special_oracle import MBPP_OUTPUT_NOT_NONE_TASKS
P=Path(__file__).resolve().parent

def main():
 targets=json.loads((P/'code_targets.json').read_text());oracle={}
 for task,t in targets.items():
  o={}
  for part in ['base','plus']:
   o[part],o[part+'_time']=trusted_exec(t['prompt']+t['canonical_solution'],t[part+'_input'],t['entry_point'],record_time=True,output_not_none=t['entry_point'] in MBPP_OUTPUT_NOT_NONE_TASKS)
  oracle[task]=o
 out=P/'results/code_scores';out.mkdir(exist_ok=True)
 for folder in ['native_pilot','facility_pilot','heads_pilot','bytes_pilot','risk_pilot','latent_pilot','conservative_pilot']:
  for f in sorted((P/'results'/folder).glob('*.json')):
   d=json.loads(f.read_text());task=d['doc_id']
   if task not in targets:continue
   dest=out/(folder+'_'+f.name)
   if dest.exists():continue
   t=targets[task];solution=sanitize(t['prompt']+d['text'],entrypoint=t['entry_point'])
   dataset='mbpp' if task.startswith('Mbpp') else 'humaneval'
   result=check_correctness(dataset,0,t,solution,oracle[task],base_only=(dataset=='humaneval'),fast_check=False,min_time_limit=1.,gt_time_limit_factor=4.)
   row=dict(task=task,method=d['method'],source=str(f),source_sha256=hashlib.sha256(f.read_bytes()).hexdigest(),scorer='evalplus 0.3.1; HumanEval base / MBPP plus',base=result['base'][0],plus=result.get('plus',['not_requested'])[0],solution=solution)
   row['correct']=row['base']=='pass' and (dataset=='humaneval' or row['plus']=='pass')
   dest.write_text(json.dumps(row,indent=2));print(task,d['method'],row['correct'],flush=True)
if __name__=='__main__':main()
