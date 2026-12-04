"""Full GSM8K/MATH500 paired scoring for Qwen3.5-2B Full and H2O50."""
import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'adaptive_a1_tau90_full'))
from score_full import correct, paired_bootstrap

docs = json.loads((HERE.parent / 'adaptive_a1_tau90_full' / 'manifest1819.json').read_text())
rows = []
for i, doc in enumerate(docs):
    for method in ('full', 'h2o50'):
        path = HERE / 'results' / 'formal' / f'{i:04d}_{method}.json'
        raw = json.loads(path.read_text())
        assert (raw['manifest_index'], raw['task'], str(raw['doc_id'])) == (
            i, doc['task'], str(doc['doc_id']))
        assert raw['final_attention_kv_fraction'] <= (1 if method == 'full' else .5) + 1e-12
        answer, passed = correct(doc['task'], raw['text'], doc['gold'], doc)
        rows.append(dict(task=doc['task'], index=i, doc_id=doc['doc_id'], method=method,
                         correct=int(passed), answer=answer or '', gold=doc['gold'],
                         attention_kv_fraction=raw['final_attention_kv_fraction'], path=str(path)))
assert len(rows) == 1819 * 2
with (HERE / 'per_sample.csv').open('w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=rows[0]); w.writeheader(); w.writerows(rows)
summary = []
rng = np.random.default_rng(20261117)
for task, count in (('gsm8k', 1319), ('math500', 500)):
    table = {m: {x['index']: x for x in rows if x['task'] == task and x['method'] == m}
             for m in ('full', 'h2o50')}
    assert all(len(group) == count for group in table.values())
    for method, group in table.items():
        xs = list(group.values())
        summary.append(dict(task=task, method=method, items=count,
                            correct=sum(x['correct'] for x in xs),
                            accuracy=sum(x['correct'] for x in xs) / count,
                            mean_attention_kv_fraction=float(np.mean([x['attention_kv_fraction'] for x in xs]))))
    paired = paired_bootstrap([table['full'][i]['correct'] for i in sorted(table['full'])],
                              [table['h2o50'][i]['correct'] for i in sorted(table['h2o50'])], rng)
    print(task, 'H2O minus Full', paired, flush=True)
with (HERE / 'accuracy_summary.csv').open('w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=summary[0]); w.writeheader(); w.writerows(summary)
print(json.dumps(summary, indent=2))
