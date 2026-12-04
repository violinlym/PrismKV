"""Audit the paired 50% benchmark and summarize all three tasks."""
import csv
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

HERE = Path(__file__).resolve().parent
DOCS = json.loads((HERE / 'manifest2197.json').read_text())
assert len(DOCS) == 2197
MANIFEST_HASH = hashlib.sha256((HERE / 'manifest2197.json').read_bytes()).hexdigest()


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def paired(reference, candidate, rng):
    delta = np.asarray(candidate, dtype=int) - np.asarray(reference, dtype=int)
    distribution = delta[rng.integers(0, len(delta), size=(10000, len(delta)))].mean(1)
    plus, minus = int((delta == 1).sum()), int((delta == -1).sum())
    return dict(delta_accuracy=float(delta.mean()),
                ci95=np.quantile(distribution, [.025, .975]).tolist(),
                adaptive50_only_correct=plus, reference_only_correct=minus,
                mcnemar_exact_p=float(binomtest(min(plus, minus), plus + minus, .5).pvalue))


numeric = list(csv.DictReader((HERE / 'per_sample_numeric.csv').open()))
assert len(numeric) == 1819
numeric_by_index = {int(x['index']): x for x in numeric}
assert len(numeric_by_index) == 1819

old_mbpp = HERE.parent / 'adaptive_a1_tau95_mbpp'
old_manifest = json.loads((old_mbpp / 'manifest378.json').read_text())
old_by_doc = {x['doc_id']: x for x in old_manifest}
old_scores = {}
for row in csv.DictReader((old_mbpp / 'per_sample.csv').open()):
    old_scores.setdefault(row['doc_id'], {})[row['method']] = row
assert len(old_scores) == 378

rows = []
records = {'gsm8k': [], 'math500': [], 'mbpp_plus': []}
for i, doc in enumerate(DOCS):
    task = doc['task']
    method = 'adaptive97_50' if task == 'math500' else 'adaptive95_50'
    source = HERE / 'results/formal' / f'{i:04d}_{method}.json'
    raw = json.loads(source.read_text())
    if (raw['manifest_index'], raw['doc_id'], raw['task'], raw['method']) != (
            i, doc['doc_id'], task, method):
        raise ValueError(f'Output identity mismatch: {source}')
    if raw['source_hashes']['manifest2197.json'] != MANIFEST_HASH:
        raise ValueError(f'Manifest hash mismatch: {source}')
    if raw['initial']['payload_fraction'] > .5 + 1e-12 or raw['final']['payload_fraction'] > .5 + 1e-12:
        raise ValueError(f'KV budget exceeded: {source}')
    if raw['budget_violation_count'] or raw['root_resurrection_count'] or raw['coverage_violation_layer_steps']:
        raise ValueError(f'Runtime audit failed: {source}')
    floor = .97 if task == 'math500' else .95
    if min(raw['initial']['historical_attention_mass_coverage_by_layer']) < floor - 1e-6:
        raise ValueError(f'Prefill attention coverage failed: {source}')
    records[task].append(raw)
    if task in ('gsm8k', 'math500'):
        old = numeric_by_index[i]
        if old['task'] != task or str(old['doc_id']) != str(doc['doc_id']):
            raise ValueError(f'Numeric score mismatch at {i}')
        correctness = {name: int(old[name + '_correct'])
                       for name in ('full', 'fts_exact', 'fixed75', 'adaptive75')}
        correctness['adaptive50'] = int(old['adaptive50_correct'])
    else:
        original = old_by_doc[doc['doc_id']]
        for key in ('context', 'context_ids', 'generation_kwargs', 'source_input_sha256'):
            if doc[key] != original[key]:
                raise ValueError(f'MBPP prompt mismatch: {doc["doc_id"]} {key}')
        previous = old_scores[doc['doc_id']]
        correctness = {}
        for label, old_method in (('full', 'full'), ('fts_exact', 'fts_exact'),
                                  ('fixed75', 'fixed75'), ('adaptive75', 'adaptive95')):
            prior = previous[old_method]
            prior_source, prior_score = Path(prior['source']), Path(prior['score_source'])
            if digest(prior_source) != json.loads(prior_score.read_text())['source_sha256']:
                raise ValueError(f'Stale MBPP reference: {prior_score}')
            correctness[label] = int(prior['correct'])
        score_path = HERE / 'results/code_scores' / source.name
        scored = json.loads(score_path.read_text())
        if scored['task'] != doc['doc_id'] or scored['source_sha256'] != digest(source):
            raise ValueError(f'Stale MBPP score: {score_path}')
        correctness['adaptive50'] = int(scored['correct'])
    rows.append(dict(index=i, task=task, doc_id=doc['doc_id'], method=method,
                     **{key + '_correct': value for key, value in correctness.items()},
                     initial_payload_fraction=raw['initial']['payload_fraction'],
                     final_payload_fraction=raw['final']['payload_fraction']))

assert len(rows) == 2197
with (HERE / 'per_sample.csv').open('w', newline='') as stream:
    writer = csv.DictWriter(stream, fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)

rng = np.random.default_rng(20261118)
report = {'method': 'Adaptive A1 + original A2 at 50% Full KV payload',
          'thresholds': {'gsm8k': .95, 'math500': .97, 'mbpp_plus': .95},
          'manifest_sha256': MANIFEST_HASH,
          'git_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=HERE, text=True).strip(),
          'tasks': {}}
for task, expected in (('gsm8k', 1319), ('math500', 500), ('mbpp_plus', 378)):
    group = [x for x in rows if x['task'] == task]
    assert len(group) == len(records[task]) == expected
    raw = records[task]
    table = {name: np.array([int(x[name + '_correct']) for x in group])
             for name in ('full', 'fts_exact', 'fixed75', 'adaptive75', 'adaptive50')}
    report['tasks'][task] = {
        'items': expected,
        'scores': {name: {'correct': int(values.sum()), 'accuracy': float(values.mean())}
                   for name, values in table.items()},
        'paired_adaptive50_minus': {name: paired(table[name], table['adaptive50'], rng)
                                    for name in ('full', 'fts_exact', 'fixed75', 'adaptive75')},
        'mean_initial_payload_fraction': float(np.mean([x['initial']['payload_fraction'] for x in raw])),
        'mean_final_payload_fraction': float(np.mean([x['final']['payload_fraction'] for x in raw])),
        'mean_initial_root_coverage': float(np.mean([
            sum(x['initial']['roots_by_layer']) / (24 * x['prompt_tokens']) for x in raw])),
        'mean_final_root_coverage': float(np.mean([
            sum(x['final']['roots_by_layer']) / (24 * (x['prompt_tokens'] + x['generated_tokens'] - 1))
            for x in raw])),
    }
(HERE / 'REPORT.json').write_text(json.dumps(report, indent=2) + '\n')
print(json.dumps(report, indent=2))
