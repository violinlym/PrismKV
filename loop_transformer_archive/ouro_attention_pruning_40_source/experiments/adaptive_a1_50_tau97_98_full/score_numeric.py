"""Score GSM8K and MATH500 with their frozen paired reference rules."""
import csv
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / 'adaptive_a1_tau90_full'
sys.path.insert(0, str(OLD))
from score_full import correct

DOCS = json.loads((HERE / 'manifest2197.json').read_text())
assert len(DOCS) == 2197
MANIFEST_HASH = hashlib.sha256((HERE / 'manifest2197.json').read_bytes()).hexdigest()
REFERENCES = {
    'gsm8k': HERE.parent / 'adaptive_a1_tau95_gsm8k/gsm8k_full_results.csv',
    'math500': HERE.parent / 'adaptive_a1_tau97_math500/math500_full_results.csv',
}
rows = []
for task, source in REFERENCES.items():
    ref = {}
    for row in csv.DictReader(source.open()):
        if row['method'] in ('full', 'fts_exact', 'fixed75',
                             'adaptive95' if task == 'gsm8k' else 'adaptive97'):
            ref.setdefault(int(row['index']), {})[row['method']] = row
    expected = 1319 if task == 'gsm8k' else 500
    assert len(ref) == expected
    for i in sorted(ref):
        doc = DOCS[i]
        if doc['task'] != task:
            raise ValueError(f'Task mismatch at {i}')
        method = 'adaptive97_50' if task == 'gsm8k' else 'adaptive98_50'
        raw_path = HERE / 'results/formal' / f'{i:04d}_{method}.json'
        raw = json.loads(raw_path.read_text())
        if (raw['manifest_index'], raw['doc_id'], raw['task'], raw['method']) != (
                i, doc['doc_id'], task, method):
            raise ValueError(f'Output identity mismatch: {raw_path}')
        if raw['source_hashes']['manifest2197.json'] != MANIFEST_HASH:
            raise ValueError(f'Manifest hash mismatch: {raw_path}')
        if raw['initial']['payload_fraction'] > .5 + 1e-12 or raw['final']['payload_fraction'] > .5 + 1e-12:
            raise ValueError(f'KV budget violation: {raw_path}')
        floor = .97 if task == 'gsm8k' else .98
        if min(raw['initial']['historical_attention_mass_coverage_by_layer']) < floor - 1e-6:
            raise ValueError(f'Attention coverage violation: {raw_path}')
        _, passed = correct(task, raw['text'], doc['gold'], doc)
        row = {'index': i, 'task': task, 'doc_id': doc['doc_id'],
               'adaptive50_correct': int(passed),
               'initial_payload_fraction': raw['initial']['payload_fraction'],
               'final_payload_fraction': raw['final']['payload_fraction']}
        for name in ('full', 'fts_exact', 'fixed75'):
            old = ref[i][name]
            if str(old['doc_id']) != str(doc['doc_id']) or old['gold'] != doc['gold']:
                raise ValueError(f'Reference mismatch: {i} {name}')
            row[name + '_correct'] = int(old['correct'])
        old = ref[i]['adaptive95' if task == 'gsm8k' else 'adaptive97']
        row['adaptive75_correct'] = int(old['correct'])
        rows.append(row)

assert len(rows) == 1819
with (HERE / 'per_sample_numeric.csv').open('w', newline='') as stream:
    writer = csv.DictWriter(stream, fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)
for task in ('gsm8k', 'math500'):
    group = [x for x in rows if x['task'] == task]
    print(task, len(group), 'adaptive50', sum(x['adaptive50_correct'] for x in group), flush=True)
