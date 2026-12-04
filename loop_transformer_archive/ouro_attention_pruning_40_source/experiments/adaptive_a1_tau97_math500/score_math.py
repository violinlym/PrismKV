"""Full MATH500 scoring of tau97 against existing matched references."""
import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / 'adaptive_a1_tau90_full'
sys.path.insert(0, str(OLD))
from score_full import correct, load_full_reference, paired_bootstrap

docs = json.loads((HERE / 'manifest1819.json').read_text())
reference = load_full_reference(docs)
rows = []
methods = ('full', 'fts_exact', 'fixed75', 'adaptive90', 'adaptive95', 'adaptive97')
for i, doc in enumerate(docs):
    if doc['task'] != 'math500': continue
    for method in methods:
        if method == 'full':
            raw, path, old_index = reference[i]
        elif method == 'fts_exact':
            old_index = reference[i][2]
            path = Path('/home/manager/A_liyanmin/Project/Loop transformer/independent-prototypes/full_baselines_v2/results/native_pilot') / f'{old_index:03d}_fts_exact.json'
            raw = json.loads(path.read_text())
        else:
            base = HERE if method == 'adaptive97' else (HERE.parent / 'adaptive_a1_tau95_gsm8k' if method == 'adaptive95' else OLD)
            path = base / 'results' / 'formal' / f'{i:04d}_{method}.json'
            raw = json.loads(path.read_text())
            assert raw['manifest_index'] == i and raw['task'] == 'math500'
            assert raw['initial']['payload_fraction'] <= .25 + 1e-12
            assert raw['final']['payload_fraction'] <= .25 + 1e-12
            if method == 'adaptive97':
                assert min(raw['initial']['historical_attention_mass_coverage_by_layer']) >= .97 - 1e-6
        if str(raw['doc_id']) != str(doc['doc_id']): raise ValueError(f'Wrong item {path}')
        answer, passed = correct('math500', raw['text'], doc['gold'], doc)
        rows.append(dict(index=i, doc_id=doc['doc_id'], method=method,
                         correct=int(passed), answer=answer or '', gold=doc['gold'], path=str(path)))
assert len(rows) == 500 * len(methods)
with (HERE / 'math500_full_results.csv').open('w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=rows[0]); w.writeheader(); w.writerows(rows)
table = {m: {x['index']: x['correct'] for x in rows if x['method'] == m} for m in methods}
assert all(len(x) == 500 for x in table.values())
summary = {m: {'correct': sum(table[m].values()), 'items': 500,
               'accuracy': sum(table[m].values()) / 500} for m in methods}
rng = np.random.default_rng(20261116)
paired = {}
for other in ('fts_exact', 'fixed75', 'adaptive90', 'adaptive95'):
    delta, low, high, a_only, b_only, p = paired_bootstrap(
        [table[other][i] for i in sorted(table[other])],
        [table['adaptive97'][i] for i in sorted(table['adaptive97'])], rng)
    paired[other] = dict(delta_accuracy=delta, ci95_low=low, ci95_high=high,
                         adaptive97_only_correct=a_only, other_only_correct=b_only,
                         mcnemar_exact_p=p)
audit = [json.loads((HERE / 'results' / 'formal' / f'{i:04d}_adaptive97.json').read_text()) for i, d in enumerate(docs) if d['task'] == 'math500']
report = {'summary': summary, 'paired_adaptive97_minus': paired,
          'mean_initial_payload_fraction': float(np.mean([x['initial']['payload_fraction'] for x in audit])),
          'mean_final_payload_fraction': float(np.mean([x['final']['payload_fraction'] for x in audit])),
          'coverage_violation_layer_steps': sum(x['coverage_violation_layer_steps'] or 0 for x in audit),
          'root_resurrections': sum(x['root_resurrection_count'] for x in audit)}
(HERE / 'MATH500_REPORT.json').write_text(json.dumps(report, indent=2) + '\n')
print(json.dumps(report, indent=2))
