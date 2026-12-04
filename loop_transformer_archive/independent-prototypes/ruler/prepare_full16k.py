import subprocess,json,pathlib,hashlib
root=pathlib.Path('/tmp/loopkvproj/ruler')
py='/tmp/loopkvproj/.venv-gpu/bin/python'
script=root/'upstream/scripts/data/prepare.py'
tasks=['niah_single_1','niah_single_2','niah_single_3','niah_multikey_1','niah_multikey_2','niah_multikey_3','niah_multivalue','niah_multiquery','vt','cwe','fwe','qa_1','qa_2']
status=root/'FULL16K_PREP_STATUS.json';errs=[]
for i,t in enumerate(tasks):
 env={**__import__('os').environ,'PYTHONPATH':str(root/'vendor'),'NLTK_DATA':str(root/'nltk_data')};p=subprocess.run([py,str(script),'--save_dir',str(root/'full16k/data'),'--task',t,'--tokenizer_path','/tmp/loopkvproj/model','--tokenizer_type','hf','--max_seq_length','16384','--num_samples','100','--random_seed','20261115','--model_template_type','base'],env=env,stdout=open(root/f'full16k/prepare_{t}.log','w'),stderr=subprocess.STDOUT)
 f=root/'full16k/data'/t/'validation.jsonl';n=sum(1 for _ in f.open()) if f.exists() else 0
 if n!=100:errs.append({'task':t,'rc':p.returncode,'rows':n})
 status.write_text(json.dumps({'state':'preparing' if i+1<len(tasks) else ('error' if errs else 'complete' if n==100 else 'error'),'completed_tasks':i+1,'total_tasks':13,'last_task':t,'rows':n,'errors':errs},indent=2))
 if errs:break
