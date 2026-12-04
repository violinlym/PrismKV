import argparse, hashlib, json, pickle, traceback
from pathlib import Path
from evalplus.data.mbpp import mbpp_deserialize_inputs
from evalplus.evaluate import check_correctness
from evalplus.gen.util import trusted_exec
from evalplus.eval._special_oracle import MBPP_OUTPUT_NOT_NONE_TASKS

P=Path(__file__).resolve().parent; B=P.parent
ap=argparse.ArgumentParser();ap.add_argument('--worker',type=int,required=True);a=ap.parse_args()
targets=json.loads((B/'marginal_gain50/code_targets.json').read_text())
records=json.loads((P/'inventory.json').read_text())['records']
rows=[]; errors=[]
for unit,task in enumerate(sorted(targets)):
    if unit%8!=a.worker:continue
    t=targets[task];dataset='mbpp' if task.startswith('Mbpp') else 'humaneval'
    target_hash=hashlib.sha256(json.dumps(t,sort_keys=True).encode()).hexdigest()
    if dataset=='mbpp':
        for part in ['base','plus']:t[part+'_input']=mbpp_deserialize_inputs(task,t[part+'_input'])
    try:
        oracle={}
        for part in ['base','plus'] if dataset=='mbpp' else ['base']:
            oracle[part],oracle[part+'_time']=trusted_exec(t['prompt']+t['canonical_solution'],t[part+'_input'],t['entry_point'],record_time=True,output_not_none=t['entry_point'] in MBPP_OUTPUT_NOT_NONE_TASKS)
        (P/'fresh_oracles').mkdir(exist_ok=True)
        (P/'fresh_oracles'/(task.replace('/','_')+'.pkl')).write_bytes(pickle.dumps(oracle))
        for rec in [r for r in records if r['doc_id']==task]:
            old=json.loads(Path(rec['score_path']).read_text())
            result=check_correctness(dataset,0,t,old['solution'],oracle,base_only=dataset=='humaneval',fast_check=True,min_time_limit=1.,gt_time_limit_factor=4.)
            new=result['base'][0]=='pass' and (dataset=='humaneval' or result['plus'][0]=='pass')
            rows.append(dict(method=rec['method'],index=rec['index'],task=task,
                             old_correct=old['correct'],new_correct=new,base=result['base'][0],
                             plus=result.get('plus',['not_requested'])[0],changed=new!=old['correct'],
                             source_sha256=rec['source_sha256'],target_sha256=target_hash,
                             base_tests=len(t['base_input']),plus_tests=len(t['plus_input']) if dataset=='mbpp' else 0))
        print(task, 'reviewed', flush=True)
    except Exception:errors.append(dict(task=task,error=traceback.format_exc()))
    (P/f'code_review_{a.worker}.json').write_text(json.dumps(dict(rows=rows,errors=errors,complete=False),indent=2))
(P/f'code_review_{a.worker}.json').write_text(json.dumps(dict(rows=rows,errors=errors,complete=True),indent=2))
if errors:raise RuntimeError(errors)
