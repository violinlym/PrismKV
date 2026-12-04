"""Official EvalPlus MBPP+ scoring and matched paired summary."""
import argparse
import csv
import hashlib
import json
import pickle
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = Path('/home/manager/A_liyanmin/Project/Loop transformer/independent-prototypes/full_baselines_v2')
DOCS = json.loads((HERE / 'manifest378.json').read_text())
assert len(DOCS) == len({x['doc_id'] for x in DOCS}) == 378
OUT = HERE / 'results' / 'code_scores'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def score(worker, workers):
    from evalplus.data.mbpp import mbpp_deserialize_inputs
    from evalplus.sanitize import sanitize
    from evalplus.evaluate import check_correctness

    targets = json.loads((BASE / 'code_targets.json').read_text())
    OUT.mkdir(parents=True, exist_ok=True)
    for i, doc in enumerate(DOCS):
        if i % workers != worker:
            continue
        task = doc['doc_id']
        target = targets[task].copy()
        for part in ('base', 'plus'):
            target[part + '_input'] = mbpp_deserialize_inputs(task, target[part + '_input'])
        oracle_path = BASE / 'results' / 'oracle' / (task.replace('/', '_') + '.pkl')
        oracle = pickle.loads(oracle_path.read_bytes())
        for method in ('fixed75', 'adaptive95'):
            source = HERE / 'results' / 'formal' / f'{i:04d}_{method}.json'
            dest = OUT / source.name
            if dest.is_file():
                old = json.loads(dest.read_text())
                if old['source_sha256'] == sha(source):
                    continue
            raw = json.loads(source.read_text())
            if (raw['method'], raw['task'], raw['doc_id'], raw['manifest_index']) != (
                    method, 'mbpp_plus', task, i):
                raise ValueError(f'Record mismatch: {source}')
            solution = sanitize(target['prompt'] + raw['text'], entrypoint=target['entry_point'])
            result = check_correctness('mbpp', 0, target, solution, oracle,
                                       base_only=False, fast_check=False,
                                       min_time_limit=1., gt_time_limit_factor=4.)
            row = dict(task=task, method=method, source=str(source),
                       source_sha256=sha(source), scorer='evalplus 0.3.1; official MBPP deserialization; MBPP plus',
                       base=result['base'][0], plus=result['plus'][0],
                       correct=result['base'][0] == 'pass' and result['plus'][0] == 'pass',
                       oracle_sha256=sha(oracle_path))
            temp = dest.with_suffix(f'.{worker}.tmp')
            temp.write_text(json.dumps(row))
            temp.replace(dest)
            print(i, task, method, row['correct'], flush=True)


def summarize():
    import numpy as np
    from scipy.stats import binomtest

    pilot = json.loads((BASE / 'pilot_manifest.json').read_text())
    lookup = {x['doc_id']: i for i, x in enumerate(pilot) if x['task'] == 'mbpp_plus'}
    rows = []
    for i, doc in enumerate(DOCS):
        old = pilot[lookup[doc['doc_id']]]
        for key in ('context', 'context_ids', 'generation_kwargs', 'source_input_sha256'):
            if doc[key] != old[key]:
                raise ValueError(f'Baseline prompt mismatch {doc["doc_id"]}: {key}')
        for method in ('full', 'fts_exact', 'fixed75', 'adaptive95'):
            if method in ('full', 'fts_exact'):
                old_i = lookup[doc['doc_id']]
                source = BASE / 'results' / 'native_pilot' / f'{old_i:03d}_{method}.json'
                score_path = BASE / 'results' / 'code_scores' / f'native_pilot_{old_i:03d}_{method}.json'
            else:
                source = HERE / 'results' / 'formal' / f'{i:04d}_{method}.json'
                score_path = OUT / source.name
            raw, scored = json.loads(source.read_text()), json.loads(score_path.read_text())
            if raw['doc_id'] != doc['doc_id'] or raw['method'] != method or scored['task'] != doc['doc_id']:
                raise ValueError(f'Identity mismatch: {source}')
            if scored['source_sha256'] != sha(source):
                raise ValueError(f'Score stale for {source}')
            if method in ('fixed75', 'adaptive95'):
                if raw['initial']['payload_fraction'] > .25 + 1e-12 or raw['final']['payload_fraction'] > .25 + 1e-12:
                    raise ValueError(f'KV budget exceeded: {source}')
            rows.append(dict(index=i, doc_id=doc['doc_id'], method=method,
                             correct=int(scored['correct']), source=str(source),
                             score_source=str(score_path)))
    with (HERE / 'per_sample.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    table = {m: np.array([x['correct'] for x in rows if x['method'] == m], dtype=int)
             for m in ('full', 'fts_exact', 'fixed75', 'adaptive95')}
    assert all(len(x) == 378 for x in table.values())
    rng = np.random.default_rng(20261117)
    paired = {}
    for other in ('full', 'fts_exact', 'fixed75'):
        delta = table['adaptive95'] - table[other]
        samples = delta[rng.integers(0, 378, size=(10000, 378))].mean(1)
        a_only, other_only = int((delta == 1).sum()), int((delta == -1).sum())
        paired[other] = dict(delta_accuracy=float(delta.mean()),
                             ci95=np.quantile(samples, [.025, .975]).tolist(),
                             adaptive95_only_correct=a_only,
                             other_only_correct=other_only,
                             mcnemar_exact_p=float(binomtest(min(a_only, other_only), a_only + other_only, .5).pvalue))
    report = {'items': 378,
              'summary': {m: {'correct': int(x.sum()), 'accuracy': float(x.mean())}
                          for m, x in table.items()},
              'paired_adaptive95_minus': paired,
              'prompt_manifest_sha256': sha(HERE / 'manifest378.json'),
              'scorer': 'EvalPlus 0.3.1 MBPP+ base and plus tests'}
    (HERE / 'REPORT.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--worker', type=int, default=0)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--summarize', action='store_true')
    args = parser.parse_args()
    if args.summarize:
        summarize()
    else:
        score(args.worker, args.workers)
