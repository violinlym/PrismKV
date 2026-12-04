"""Audit persisted result accounting; no inference or accuracy changes."""
import json,hashlib
from pathlib import Path
P=Path(__file__).resolve().parent;F=24*4*2*16*128*2
frozen=json.loads((P/'FROZEN32.json').read_text())['files']
assert all(hashlib.sha256((P/f).read_bytes()).hexdigest()==h for f,h in frozen.items())
rows=[]
for f in (P/'results/slots_pilot').glob('*_window4_axis_trained_slots96.json'):
 d=json.loads(f.read_text());assert all(hashlib.sha256((P/name).read_bytes()).hexdigest()==h for name,h in d['source_hashes'].items());assert d['codec_checkpoint_sha256']==frozen['calibration/codec_trained.pt']
 n=d['final_full_bytes']//F;prompt=d['prompt_tokens'];window=min(4,max(0,(prompt-1)//16));tail=min(window,n-prompt);archive=n-tail;a=d['allocation_audit'];slots=[x+y for x,y in zip(a['slots_by_kind'],a.get('decode_slots_by_kind',[0,0]))]
 payload=archive*24*2*16*96*2+sum(slots)*64+tail*F;directory=archive*24*2*16*8+8
 assert payload==d['final_cache_bytes'];assert directory==d['final_metadata'];assert payload+directory<=n*F//4;assert d['initial_cache_bytes']+d['initial_metadata']<=d['initial_full_bytes']//4;assert d['context_coverage']==1.
 rows.append(dict(index=d['manifest_index'],task=d['task'],window=window,exact_tail_tokens=tail,archive_tokens=archive,K_slots=slots[0],V_slots=slots[1],cache_ratio=(payload+directory)/(n*F),shared_codec_bytes=d['shared_codec_bytes']))
report=dict(scope='Completed window outputs; payload and directories independently reconstructed from token/slot counts; no peak-memory or speed claim',completed=len(rows),maximum_cache_ratio=max((r['cache_ratio'] for r in rows),default=None),rows=rows)
(P/'results/window_audit.json').write_text(json.dumps(report,indent=2));print({k:v for k,v in report.items() if k!='rows'})
