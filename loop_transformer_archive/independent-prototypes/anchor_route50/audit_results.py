"""Independent result audit; immutable generation sources are never modified."""
import json,hashlib,math,collections,argparse
from pathlib import Path
P=Path(__file__).resolve().parent
ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,default=P);args=ap.parse_args();root=args.root
F=786432;SLOT=4096;docs=json.loads((root/'manifest64.json').read_text());frozen=json.loads((root/'FROZEN.json').read_text());errors=[];rows=[]
for f in sorted((root/'results/slots_pilot').glob('*.json')):
 try:
  d=json.loads(f.read_text());i=d['manifest_index'];doc=docs[i];assert (d['task'],d['doc_id'],d.get('gold'))==(doc['task'],doc['doc_id'],doc.get('gold'))
  assert f.name==f'{i:03d}_{d["method"]}.json'
  assert d['prompt_tokens']==len(doc['context_ids']);assert len(d['generated_ids'])<=doc['generation_kwargs']['max_gen_toks']
  for name,h in d['source_hashes'].items():
   # Reused pilot records retain their original manifest provenance.
   checkroot=Path(d['reuse_record']['source']).parents[2] if 'reuse_record' in d else root
   assert hashlib.sha256((checkroot/name).read_bytes()).hexdigest()==h,(name,'source hash changed')
  if 'reuse_record' in d:assert hashlib.sha256(Path(d['reuse_record']['source']).read_bytes()).hexdigest()==d['reuse_record']['sha256']
  ratios=[]
  for phase,allocation in [('initial','prefill'),('final','final')]:
   full=d[phase+'_full_bytes'];assert full%F==0;n=full//F
   alloc=d['allocation_audit'].get(allocation,d['allocation_audit']['prefill']);roots=alloc['roots_by_layer'];counts=alloc['versions_by_layer_kind']
   assert len(roots)==len(counts)==24 and all(len(x)==2 for x in counts)
   assert all(0<r<=n for r in roots)
   assert all(roots[l]<=counts[l][k]<=4*roots[l] for l in range(24) for k in range(2))
   payload=sum(sum(x) for x in counts)*SLOT;metadata=66*24*n
   assert payload==d[phase+'_cache_bytes'];assert metadata==d[phase+'_metadata'];assert payload+metadata<=full//2
   coverage=sum(roots)/(24*n);assert coverage==1.;assert abs(coverage-alloc['coverage'])<1e-6
   ratios.append((payload+metadata)/full)
  assert abs(d['context_coverage']-coverage)<1e-6
  rows.append(dict(method=d['method'],index=i,task=d['task'],ratios=ratios,coverage=coverage,kv_different_masks=alloc['kv_different_masks']))
 except Exception as e:errors.append(dict(file=str(f),error=repr(e)))
for name,h in frozen.items():
 if hashlib.sha256((root/name).read_bytes()).hexdigest()!=h:errors.append(dict(file=name,error='frozen file changed'))
summary=[]
for m in sorted({r['method'] for r in rows}):
 rr=[r for r in rows if r['method']==m];summary.append(dict(method=m,audited=len(rr),expected=len(docs),bytask=dict(collections.Counter(r['task'] for r in rr)),max_ratio=max(max(r['ratios']) for r in rr),mean_coverage=sum(r['coverage'] for r in rr)/len(rr),mean_kv_mask_differences=sum(r['kv_different_masks'] for r in rr)/len(rr)))
out=dict(summary=summary,errors=errors,rows=rows);(root/'results/budget_audit.json').write_text(json.dumps(out,indent=2));print(json.dumps(dict(summary=summary,errors=errors),indent=2));assert not errors
