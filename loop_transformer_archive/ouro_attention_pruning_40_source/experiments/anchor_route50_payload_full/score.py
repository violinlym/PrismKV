"""Audit payload and root coverage, score math and reuse validated EvalPlus results."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys
from statistics import mean

root = Path(__file__).resolve().parent
sys.path.insert(0, str(root.parent / 'adaptive_a1_tau90_full'))
from score_full import correct

docs = json.loads((root / 'manifest2197.json').read_text())
groups = defaultdict(list)
for i, doc in enumerate(docs):
    name = f'{i:04d}_anchor_route50.json'
    path = root / 'results/formal' / name
    raw = path.read_bytes()
    row = json.loads(raw)
    task = doc['task']
    assert (row['manifest_index'], row['task'], row['doc_id']) == (i, task, doc['doc_id'])
    metrics = {}
    for stage in ('initial', 'final'):
        state = row[stage]
        full = row[f'{stage}_full_bytes']
        assert state['payload_bytes'] * 2 == full
        assert len(state['roots_by_layer']) == 24
        assert all(count * 786432 == full for count in state['roots_by_layer'])
        metrics[f'{stage}_metadata_fraction_of_full'] = state['metadata_bytes'] / full
    if task == 'mbpp_plus':
        prior = root.parent / 'anchor_route50_mbpp_full'
        score = json.loads((prior / 'results/code_scores' / name).read_text())
        assert score['source_sha256'] == hashlib.sha256(raw).hexdigest()
        passed = score['correct']
    else:
        _, passed = correct(task, row['text'], doc['gold'], doc)
    groups[task].append(dict(doc_id=doc['doc_id'], correct=bool(passed), **metrics))

report = {}
for task, expected in {'gsm8k': 1319, 'math500': 500, 'mbpp_plus': 378}.items():
    rows = groups[task]
    assert len(rows) == len({row['doc_id'] for row in rows}) == expected
    count = sum(row['correct'] for row in rows)
    report[task] = dict(correct=count, total=expected, accuracy=count / expected,
                        context_coverage=1.0, kv_payload_fraction=0.5,
                        metadata_fraction_of_full=mean(row['final_metadata_fraction_of_full'] for row in rows))
(root / 'per_sample.json').write_text(json.dumps(groups, indent=2) + '\n')
(root / 'REPORT.json').write_text(json.dumps(report, indent=2) + '\n')
print(json.dumps(report, indent=2))
