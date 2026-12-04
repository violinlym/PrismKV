import json,statistics
from pathlib import Path
P=Path(__file__).resolve().parent;rows=[]
for f in (P/'results/slots_pilot').glob('*.json'):
 d=json.loads(f.read_text());a=d['allocation_audit'].get('final',d['allocation_audit']['prefill']);slots=a['versions_by_layer_kind'];k=sum(x[0] for x in slots);v=sum(x[1] for x in slots);layer=[sum(x) for x in slots];roots=sum(a['roots_by_layer']);n=d['final_full_bytes']//786432
 rows.append(dict(method=d['method'],index=d['manifest_index'],K_slots=k,V_slots=v,V_slot_fraction=v/(k+v),layer_max_to_mean=max(layer)/statistics.mean(layer),metadata_fraction_of_resident=d['final_metadata']/(d['final_metadata']+d['final_cache_bytes']),coverage=a['coverage'],kv_mask_disagreement_fraction=a['kv_different_masks']/(24*n),logical_retained_version_references_per_physical_slot=roots*8/(k+v)))
summary=[]
for m in sorted({r['method'] for r in rows}):
 rr=[r for r in rows if r['method']==m];keys=[k for k in rr[0] if k not in ['method','index','K_slots','V_slots']];summary.append(dict(method=m,n=len(rr),means={k:statistics.mean(r[k] for r in rr) for k in keys}))
(P/'results/allocation_profile.json').write_text(json.dumps(dict(scope='Partial completed generations; storage statistics, not measured compute imbalance or accelerator performance. Ratio of logical references to slots is potential reuse only.',summary=summary,rows=rows),indent=2));print(json.dumps(summary,indent=2))
