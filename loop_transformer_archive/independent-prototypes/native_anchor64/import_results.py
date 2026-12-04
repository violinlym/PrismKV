import json,hashlib
from pathlib import Path
P=Path(__file__).resolve().parent
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def import_from(source,manifest,folder,methods):
 docs=json.loads((P/'manifest64.json').read_text());lookup={(d['task'],str(d['doc_id'])):(i,d) for i,d in enumerate(docs)};old=json.loads((source/manifest).read_text());count=0
 for f in (source/'results'/folder).glob('*.json'):
  d=json.loads(f.read_text());key=d['task'],str(d['doc_id'])
  if d['method'] not in methods or key not in lookup:continue
  i,doc=lookup[key];origin=old[d['manifest_index']];assert (origin['task'],str(origin['doc_id']))==key
  assert origin['context_ids']==doc['context_ids'] and origin['generation_kwargs']==doc['generation_kwargs']
  dest=P/'results'/folder/f"{i:03d}_{d['method']}.json"
  if dest.exists():continue
  d['manifest_index']=i;d['reuse_record']=dict(source_path=str(f),source_sha256=sha(f),source_manifest=str(source/manifest),original_index=json.loads(f.read_text())['manifest_index']);dest.write_text(json.dumps(d,ensure_ascii=False));count+=1
  oldscore=source/'results/code_scores'/(folder+'_'+f.name)
  if oldscore.exists():
   score=json.loads(oldscore.read_text())
   if score.get('source_sha256')==sha(f) and 'official MBPP deserialization' in score.get('scorer',''):
    score['reused_score']=dict(path=str(oldscore),sha256=sha(oldscore));score['source']=str(dest);score['source_sha256']=sha(dest);(P/'results/code_scores'/(folder+'_'+dest.name)).write_text(json.dumps(score))
 return count
if __name__=='__main__':
 print('baseline imports',import_from(P.parent/'evaluation100','pilot_manifest.json','native_pilot',{'full','fts_exact'}))
