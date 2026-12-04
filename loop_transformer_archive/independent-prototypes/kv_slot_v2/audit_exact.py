"""Read-only checks of completed inference artifacts; no extra model executions."""
import json,hashlib,statistics
from pathlib import Path
P=Path(__file__).resolve().parent
frozen=json.loads((P/'FROZEN32.json').read_text())['files'];assert all(hashlib.sha256((P/f).read_bytes()).hexdigest()==h for f,h in frozen.items()),'Frozen artifact changed'
rows=[]
for f in (P/'results/slots_pilot').glob('*_exact_axis_trained_slots96.json'):
 d=json.loads(f.read_text());a=d['allocation_audit'];ratio=(d['final_cache_bytes']+d['final_metadata'])/d['final_full_bytes'];assert ratio<=.25 and d['context_coverage']==1.
 init=(d['initial_cache_bytes']+d['initial_metadata'])/d['initial_full_bytes'];assert init<=.25
 kinds=[x+y for x,y in zip(a['slots_by_kind'],a.get('decode_slots_by_kind',[0,0]))];layers=[sum(v) for v in a['slots_by_layer_kind']];total=sum(kinds)
 n=d['final_full_bytes']//(24*4*2*16*128*2);base_kind=24*16*n*(96*2+8);kb=base_kind+kinds[0]*64;vb=base_kind+kinds[1]*64
 assert kb+vb==d['final_cache_bytes']+d['final_metadata']
 rows.append(dict(index=d['manifest_index'],task=d['task'],cache_ratio=ratio,slots_K=kinds[0],slots_V=kinds[1],K_slot_fraction=kinds[0]/max(total,1),K_bytes=kb,V_bytes=vb,prefill_fine_fraction=a['fine_fraction'],layer_slot_cv=statistics.pstdev(layers)/statistics.mean(layers),shared_codec_bytes=d['shared_codec_bytes']))
report=dict(scope='Completed frozen candidate outputs only; not a speedup or accuracy claim',completed=len(rows),max_cache_ratio=max((r['cache_ratio'] for r in rows),default=None),sum_K_slots=sum(r['slots_K'] for r in rows),sum_V_slots=sum(r['slots_V'] for r in rows),mean_prefill_fine_fraction=statistics.mean(r['prefill_fine_fraction'] for r in rows) if rows else None,rows=rows)
(P/'results/allocation_audit_exact.json').write_text(json.dumps(report,indent=2));print(json.dumps({k:v for k,v in report.items() if k!='rows'}))
