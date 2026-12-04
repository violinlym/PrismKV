"""Snapshot per-layer allocations from completed anchor75 generation records."""
import csv
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

P = Path(__file__).resolve().parent
F = 786432
SLOT = 4096
records = []
for path in sorted((P / 'results/slots_pilot').glob('*_anchor75.json')):
    record = json.loads(path.read_text())
    assert record['method'] == 'anchor75'
    records.append(record)

rows = []
summary = []
for task in ('all', 'gsm8k', 'math500'):
    selected = [r for r in records if task == 'all' or r['task'] == task]
    if not selected:
        continue
    for phase, audit_name in (('initial', 'prefill'), ('final', 'final')):
        totals = defaultdict(float)
        for r in selected:
            n, rem = divmod(r[f'{phase}_full_bytes'], F)
            assert rem == 0
            audit = r['allocation_audit'][audit_name]
            roots = audit['roots_by_layer']
            slots = audit['versions_by_layer_kind']
            assert len(roots) == len(slots) == 24
            assert sum(k + v for k, v in slots) * SLOT == r[f'{phase}_cache_bytes']
            totals['tokens'] += n
            totals['payload'] += r[f'{phase}_cache_bytes']
            totals['metadata'] += r[f'{phase}_metadata']
            for layer in range(24):
                k, v = slots[layer]
                assert 0 <= roots[layer] <= n and roots[layer] <= min(k, v)
                totals[layer, 'roots'] += roots[layer]
                totals[layer, 'k'] += k
                totals[layer, 'v'] += v
        count = len(selected)
        tokens = totals['tokens']
        summary.append(dict(task=task, phase=phase, samples=count,
                            mean_tokens_per_sample=tokens / count,
                            payload_fraction_of_full=totals['payload'] / (tokens * F),
                            metadata_fraction_of_full=totals['metadata'] / (tokens * F)))
        for layer in range(24):
            roots = totals[layer, 'roots']
            k, v = totals[layer, 'k'], totals[layer, 'v']
            rows.append(dict(task=task, phase=phase, layer=layer,
                             samples=count, context_fraction=roots / tokens,
                             mean_context_tokens=roots / count,
                             k_versions_per_retained_token=k / roots if roots else 0,
                             v_versions_per_retained_token=v / roots if roots else 0,
                             k_slots_per_100_tokens=100 * k / tokens,
                             v_slots_per_100_tokens=100 * v / tokens,
                             mean_k_slots=k / count, mean_v_slots=v / count,
                             mean_total_slots=(k + v) / count))

report = dict(snapshot_utc=datetime.now(timezone.utc).isoformat(),
              source=str(P / 'results/slots_pilot'),
              total_completed=len(records),
              completed_by_task=dict(Counter(r['task'] for r in records)),
              summary=summary, rows=rows)
out = P / 'results/layer_allocation_profile'
out.with_suffix('.json').write_text(json.dumps(report, indent=2) + '\n')
with out.with_suffix('.csv').open('w', newline='') as stream:
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
print(json.dumps(dict(total_completed=report['total_completed'],
                      completed_by_task=report['completed_by_task'],
                      summary=summary), indent=2))
