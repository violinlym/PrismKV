"""Audit saved accounting and frozen provenance; not a peak-memory audit."""
import hashlib
import json
from pathlib import Path

P = Path(__file__).resolve().parent
F = 786432
BASE = 8192  # Native BF16 K+V, 16 heads, one loop, one layer/token.
EXTRA = 16384  # Two extra loops for a high-score layer/token.
frozen = json.loads((P / 'FROZEN64.json').read_text())['files']
for name, digest in frozen.items():
    assert hashlib.sha256((P / name).read_bytes()).hexdigest() == digest, name
manifest = json.loads((P / 'manifest64.json').read_text())
report = {}
for method in ('attention_global64', 'attention_local64'):
    rows = []
    for path in sorted((P / 'results/slots_pilot').glob(f'*_{method}.json')):
        d = json.loads(path.read_text())
        assert d['source_hashes'] == frozen
        i = d['manifest_index']
        assert d['task'] == manifest[i]['task'] and d['doc_id'] == manifest[i]['doc_id']
        assert d['context_coverage'] == 1 and d['shared_codec_bytes'] == 0
        counts = {}
        for phase in ('initial', 'final'):
            full = d[f'{phase}_full_bytes']
            assert full % F == 0
            n = full // F
            payload = d[f'{phase}_cache_bytes']
            metadata = d[f'{phase}_metadata']
            assert metadata == 24 * n * 5
            extra = payload - 24 * n * BASE
            assert extra >= 0 and extra % EXTRA == 0
            high = extra // EXTRA
            assert 0 <= high <= 24 * n
            assert payload + metadata <= full // 2
            counts[phase] = high
        assert counts['initial'] == sum(d['allocation_audit']['prefill_high_by_layer'])
        rows.append(dict(index=i, task=d['task'], high_groups=counts,
                         ratio=(d['final_cache_bytes'] + d['final_metadata']) / d['final_full_bytes']))
    report[method] = dict(completed=len(rows), expected=256,
                          max_ratio=max((r['ratio'] for r in rows), default=None), rows=rows)
out = P / 'results/budget_audit.json'
out.write_text(json.dumps(report, indent=2))
print(json.dumps({k: {a: b for a, b in v.items() if a != 'rows'} for k, v in report.items()}))
