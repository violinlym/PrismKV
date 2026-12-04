import hashlib
import json
from pathlib import Path

P = Path(__file__).resolve().parent
frozen = json.loads((P / 'FROZEN64.json').read_text())['files']
for name, digest in frozen.items():
    assert hashlib.sha256((P / name).read_bytes()).hexdigest() == digest, name
manifest = json.loads((P / 'manifest64.json').read_text())
rows = []
for f in sorted((P / 'results/slots_pilot').glob('*_independent_gain50.json')):
    d = json.loads(f.read_text())
    assert d['source_hashes'] == frozen
    i = d['manifest_index']
    assert (d['task'], d['doc_id']) == (manifest[i]['task'], manifest[i]['doc_id'])
    assert d['context_coverage'] == 1 and d['shared_codec_bytes'] == 0
    a = d['allocation_audit']
    for phase in ('initial', 'final'):
        full = d[f'{phase}_full_bytes']
        assert full % 786432 == 0
        n = full // 786432
        allocation = a['prefill_high_by_layer_kind'] if phase == 'initial' else a.get('final_high_by_layer_kind', a['prefill_high_by_layer_kind'])
        high = sum(sum(pair) for pair in allocation)
        assert all(0 <= v <= n for pair in allocation for v in pair)
        payload = 48 * n * 4096 + high * 8192
        metadata = 48 * n * 5 + 24 * 4 * 16 * 4
        assert payload == d[f'{phase}_cache_bytes']
        assert metadata == d[f'{phase}_metadata']
        assert payload + metadata <= full // 2
    rows.append(dict(index=i, task=d['task'], ratio=(payload + metadata) / full,
                     final_extra_K=sum(pair[0] for pair in allocation) * 2,
                     final_extra_V=sum(pair[1] for pair in allocation) * 2))
report = dict(completed=len(rows), expected=256, max_ratio=max((r['ratio'] for r in rows), default=None), rows=rows)
(P / 'results/budget_audit.json').write_text(json.dumps(report, indent=2))
print({k: v for k, v in report.items() if k != 'rows'})
