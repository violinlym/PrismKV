"""Check the per-task KV cap and score the six matched configurations."""
import hashlib
import json
from statistics import mean
import sys

from run_full import HERE, BUDGETS, THRESHOLDS, F
sys.path.insert(0, str(HERE.parent / 'adaptive_a1_tau90_full'))
from score_full import correct

manifest = HERE / 'manifest2197.json'
docs = json.loads(manifest.read_text())
manifest_hash = hashlib.sha256(manifest.read_bytes()).hexdigest()
report = {}
for task, budget in BUDGETS.items():
    report[task] = {}
    for method, tau in THRESHOLDS.items():
        rows = []
        for index, doc in enumerate(docs):
            if doc['task'] != task:
                continue
            path = HERE / 'results/formal' / f'{index:04d}_{method}.json'
            raw = json.loads(path.read_text())
            assert (raw['manifest_index'], raw['doc_id'], raw['method']) == (index, doc['doc_id'], method)
            assert raw['source_hashes']['manifest2197.json'] == manifest_hash
            assert raw['budget_violation_count'] == raw['root_resurrection_count'] == 0
            assert min(raw['initial']['historical_attention_mass_coverage_by_layer']) >= tau - 1e-6
            for stage in ('initial', 'final'):
                assert raw[stage]['payload_bytes'] <= raw[f'{stage}_full_bytes'] * budget // 10000
                if tau == 1.0:
                    assert raw[stage]['roots_by_layer'] == [raw[f'{stage}_full_bytes'] // F] * 24
            _, passed = correct(task, raw['text'], doc['gold'], doc)
            rows.append((bool(passed), raw))
        assert len(rows) == {'gsm8k': 1319, 'math500': 500}[task]
        report[task][method] = {
            'threshold': tau, 'payload_cap': budget / 10000, 'total': len(rows),
            'correct': sum(passed for passed, _ in rows),
            'accuracy': mean(passed for passed, _ in rows),
            'mean_final_payload': mean(raw['final']['payload_fraction'] for _, raw in rows),
            'mean_final_root_coverage': mean(sum(raw['final']['roots_by_layer']) /
                (24 * (raw['final_full_bytes'] // F)) for _, raw in rows),
        }
(HERE / 'REPORT.json').write_text(json.dumps(report, indent=2) + '\n')
print(json.dumps(report, indent=2))
