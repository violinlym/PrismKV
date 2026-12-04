import json,urllib.request,tarfile,zipfile,io,time,traceback,hashlib,random
from pathlib import Path
from transformers import AutoTokenizer
P=Path(__file__).resolve().parent

def status(state,**kw):(P/'PREPARE_STATUS.json').write_text(json.dumps(dict(state=state,updated=time.time(),**kw),indent=2))
try:
 status('downloading');dm=json.loads((P/'dataset_metadata.json').read_text());cm=json.loads((P/'code_metadata.json').read_text());rev=cm['sha'];up=P/('LongBench-'+rev)
 if not up.exists():
  raw=urllib.request.urlopen(f'https://codeload.github.com/THUDM/LongBench/tar.gz/{rev}',timeout=120).read();tarfile.open(fileobj=io.BytesIO(raw)).extractall(P,filter='data')
 if not (P/'upstream').exists():(P/'upstream').symlink_to(up.name,target_is_directory=True)
 if not (P/'data.zip').exists():
  with urllib.request.urlopen(f'https://huggingface.co/datasets/{dm["id"]}/resolve/{dm["sha"]}/data.zip',timeout=120) as r:
   with (P/'data.tmp').open('wb') as f:
    while chunk:=r.read(1024*1024):f.write(chunk)
  (P/'data.tmp').replace(P/'data.zip')
 code=up/'LongBench';prompts=json.loads((code/'config/dataset2prompt.json').read_text());limits=json.loads((code/'config/dataset2maxlen.json').read_text());tasks=['narrativeqa','qasper','multifieldqa_en','multifieldqa_zh','hotpotqa','2wikimqa','musique','dureader','gov_report','qmsum','multi_news','vcsum','trec','triviaqa','samsum','lsht','passage_count','passage_retrieval_en','passage_retrieval_zh','lcc','repobench-p'];tok=AutoTokenizer.from_pretrained(P.parent/'model',trust_remote_code=True,local_files_only=True);z=zipfile.ZipFile(P/'data.zip');manifest=[];audit=[]
 for ti,task in enumerate(tasks):
  status('tokenizing',task=task);names=[n for n in z.namelist() if n.endswith('/'+task+'.jsonl') or n==task+'.jsonl'];assert len(names)==1,names;rows=[json.loads(line) for line in z.read(names[0]).decode().splitlines()];eligible=[]
  for i,d in enumerate(rows):
   text=prompts[task].format(**d);ids=tok.encode(text,add_special_tokens=False);fits=len(ids)+limits[task]<=32768;audit.append(dict(task=task,index=i,id=d['_id'],input_tokens=len(ids),max_gen_toks=limits[task],eligible=fits))
   if fits:eligible.append(dict(task='longbench',subtask=task,doc_id=d['_id'],source_index=i,context=text,context_ids=ids,answers=d['answers'],all_classes=d['all_classes'],generation_kwargs={'max_gen_toks':limits[task],'until':[]},input_sha256=hashlib.sha256(text.encode()).hexdigest()))
  random.Random(20261115+ti).shuffle(eligible);count=4 if ti==0 else 3;assert len(eligible)>=count;manifest.extend(eligible[:count])
 assert len(manifest)==64;(P/'manifest64.json').write_text(json.dumps(manifest,ensure_ascii=False));(P/'length_audit.json').write_text(json.dumps(audit));(P/'FROZEN_DATA.json').write_text(json.dumps({'dataset_revision':dm['sha'],'code_revision':rev,'manifest_sha256':hashlib.sha256((P/'manifest64.json').read_bytes()).hexdigest(),'data_sha256':hashlib.sha256((P/'data.zip').read_bytes()).hexdigest(),'sampling':'64 total pilot cases stratified over all 21 v1 tasks; full prompt plus official generation reserve <=32768; no truncation','scoring':'official task metrics, report task-wise and macro average; small per-task sample is exploratory'},indent=2));status('complete',samples=64)
except Exception:status('error',traceback=traceback.format_exc());raise
