"""Score Qwen Full/H2O using the same frozen final-answer rules as Ouro."""
import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'adaptive_a1_tau90_full'))
from score_full import correct

docs = json.loads((HERE.parent / 'adaptive_a1_tau90_full' / 'manifest1819.json').read_text())
methods = ('full', 'h2o40', 'h2o50')
rows = []
for i, doc in enumerate(docs):
    for method in methods:
        path = HERE / 'results' / 'formal' / f'{i:04d}_{method}.json'
        if not path.exists(): raise FileNotFoundError(path)
        raw = json.loads(path.read_text())
        if (raw['manifest_index'], raw['task'], str(raw['doc_id'])) != (i, doc['task'], str(doc['doc_id'])):
            raise ValueError(f'Record mismatch: {path}')
        if raw['source_hashes']['manifest'] != __import__('hashlib').sha256(
                (HERE.parent / 'adaptive_a1_tau90_full' / 'manifest1819.json').read_bytes()).hexdigest():
            raise ValueError(f'Manifest hash mismatch: {path}')
        _, passed = correct(doc['task'], raw['text'], doc['gold'], doc)
        rows.append({'task': doc['task'], 'index': i, 'doc_id': doc['doc_id'],
                     'method': method, 'correct': int(passed),
                     'payload_fraction': raw['final']['payload_ratio']})
with (HERE / 'per_sample.csv').open('w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=rows[0]); w.writeheader(); w.writerows(rows)
summary = []
for task, count in (('gsm8k', 1319), ('math500', 500)):
    for method in methods:
        group = [x for x in rows if x['task'] == task and x['method'] == method]
        if len(group) != count: raise ValueError('Incomplete task')
        summary.append({'task': task, 'method': method, 'items': count,
                        'correct': sum(x['correct'] for x in group),
                        'accuracy': sum(x['correct'] for x in group) / count,
                        'mean_payload_fraction': sum(x['payload_fraction'] for x in group) / count})
with (HERE / 'accuracy_summary.csv').open('w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=summary[0]); w.writeheader(); w.writerows(summary)
print(json.dumps(summary, indent=2))
