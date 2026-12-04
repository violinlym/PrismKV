import json,hashlib
from pathlib import Path
P=Path(__file__).resolve().parent;F=24*4*2*16*128*2
frozen=json.loads((P/'FROZEN64.json').read_text())['files'];assert all(hashlib.sha256((P/f).read_bytes()).hexdigest()==h for f,h in frozen.items());rows=[]
for f in (P/'results/slots_pilot').glob('*_native_anchor50.json'):
 d=json.loads(f.read_text());
 if 'reuse_record' in d:
  record=d['reuse_record'];assert hashlib.sha256(Path(record['source_path']).read_bytes()).hexdigest()==record['source_sha256']
 else:assert all(hashlib.sha256((P/name).read_bytes()).hexdigest()==h for name,h in d['source_hashes'].items())
 n=d['final_full_bytes']//F;a=d['allocation_audit'];extras=[x+y for x,y in zip(a['slots_by_kind'],a.get('decode_slots_by_kind',[0,0]))];payload=(24*2*16*n+sum(extras))*256;metadata=24*2*16*n
 assert payload==d['final_cache_bytes'];assert metadata==d['final_metadata'];assert payload+metadata<=n*F//2;assert d['initial_cache_bytes']+d['initial_metadata']<=d['initial_full_bytes']//2;assert d['context_coverage']==1.
 rows.append(dict(index=d['manifest_index'],task=d['task'],extra_K=extras[0],extra_V=extras[1],cache_ratio=(payload+metadata)/(n*F),prefill_groups_by_extra_count=a['groups_by_extra_count']))
report=dict(completed=len(rows),max_cache_ratio=max((r['cache_ratio'] for r in rows),default=None),scope='Native BF16 version payload and one-byte per-component bitmap; full token accessibility; no runtime speed claim',rows=rows);(P/'results/native_audit.json').write_text(json.dumps(report,indent=2));print({k:v for k,v in report.items() if k!='rows'})
