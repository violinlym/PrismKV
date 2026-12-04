"""Aggregate exact version-count histograms from completed profiling records."""
import json
from collections import Counter
from pathlib import Path

P = Path(__file__).resolve().parent
records = [json.loads(path.read_text()) for path in sorted((P / 'results/slots_pilot').glob('*_anchor75.json'))]
F, SLOT = 786432, 4096
report = {'completed': len(records), 'by_task': dict(Counter(r['task'] for r in records)), 'rows': []}
for task in ('all', 'gsm8k', 'math500'):
    selected = [r for r in records if task == 'all' or r['task'] == task]
    if not selected:
        continue
    for phase, audit_name in (('initial', 'prefill'), ('final', 'final')):
        count = [[0] * 5 for _ in range(2)]
        tokens = 0
        for r in selected:
            n = r[f'{phase}_full_bytes'] // F
            assert n * F == r[f'{phase}_full_bytes']
            tokens += n * 24
            audit = r['allocation_audit'][audit_name]
            histogram = audit['version_histogram_by_layer_kind']
            for layer in range(24):
                for kind in range(2):
                    local = [histogram[str(i)][layer][kind] for i in range(5)]
                    assert sum(local) == n
                    assert sum(i * local[i] for i in range(5)) == audit['versions_by_layer_kind'][layer][kind]
                    for i, value in enumerate(local):
                        count[kind][i] += value
        assert sum(i * count[k][i] for k in range(2) for i in range(5)) * SLOT == sum(r[f'{phase}_cache_bytes'] for r in selected)
        for kind, name in enumerate(('K', 'V')):
            retained = sum(count[kind][1:])
            assert sum(count[kind]) == tokens
            report['rows'].append(dict(task=task, phase=phase, kind=name,
                                       samples=len(selected), token_layer_groups=tokens,
                                       retained_groups=retained,
                                       counts={str(i): count[kind][i] for i in range(5)},
                                       percentages_of_retained={str(i): 100 * count[kind][i] / retained for i in range(1, 5)},
                                       mean_versions_per_retained=sum(i * count[kind][i] for i in range(1, 5)) / retained))

(P / 'results/version_histogram_summary.json').write_text(json.dumps(report, indent=2) + '\n')
print(json.dumps(report, indent=2))
