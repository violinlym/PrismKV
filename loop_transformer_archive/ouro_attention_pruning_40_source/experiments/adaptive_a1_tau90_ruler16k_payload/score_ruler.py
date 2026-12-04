"""Score frozen full 16K/32K runs with the official RULER task metrics."""
import ast
import collections
import hashlib
import importlib.util
import json
import re
from pathlib import Path

import yaml

P = Path(__file__).resolve().parent
RULER = Path('/home/manager/A_liyanmin/Project/Loop transformer/independent-prototypes/ruler')
REFERENCE = RULER / 'anchor_route_eval'
TASK_NAMES = ('adaptive90_50',)
config = yaml.safe_load((RULER / 'upstream/scripts/synthetic.yaml').read_text())
spec = importlib.util.spec_from_file_location(
    'ruler_metrics', RULER / 'upstream/scripts/eval/synthetic/constants.py')
metrics = importlib.util.module_from_spec(spec)
spec.loader.exec_module(metrics)
tree = ast.parse((RULER / 'upstream/scripts/eval/evaluate.py').read_text())
fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
          and n.name == 'postprocess_pred')
ns = {'re': re}
exec(compile(ast.Module(body=[fn], type_ignores=[]), '<official RULER postprocess>', 'exec'), ns)
postprocess = ns['postprocess_pred']


def score_band(label, manifest):
    docs = json.loads(manifest.read_text())
    assert len(docs) == 1300
    manifest_hash = hashlib.sha256(manifest.read_bytes()).hexdigest()
    selection = json.loads((REFERENCE / 'SELECTION_130.json').read_text())['bands'][label]
    assert selection['manifest_sha256'] == manifest_hash
    allowed = set(selection['indices'])
    assert len(allowed) == 130
    report = {}
    for method in TASK_NAMES:
        by_task = collections.defaultdict(list)
        errors = []
        coverage_violations = 0
        for path in sorted((P / 'results' / label).glob(f'*_{method}.json')):
            try:
                record = json.loads(path.read_text())
                i = record['manifest_index']
                if i not in allowed:
                    continue
                doc = docs[i]
                assert path.name == f'{i:04d}_{method}.json'
                assert record['method'] == method
                assert record['manifest_sha256'] == manifest_hash
                assert (record['doc_id'], record['answers'], record['subtask']) == (
                    doc['doc_id'], doc['answers'], doc['subtask'])
                assert record['prompt_tokens'] == len(doc['context_ids'])
                ratio = {'adaptive90_50': 2}.get(method)
                if ratio:
                    assert record['initial_cache_bytes'] * ratio == record['initial_full_bytes']
                    assert record['final_cache_bytes'] * ratio <= record['final_full_bytes']
                    assert record['root_resurrections'] == 0
                    assert min(record['initial_attention_mass_coverage_by_layer']) >= .90 - 1e-6
                pred = postprocess(record['text'], config[doc['subtask']])
                by_task[doc['subtask']].append((i, pred, doc['answers']))
                coverage_violations += record['coverage_violation_layer_steps']
            except Exception as exc:
                errors.append({'path': str(path), 'error': repr(exc)})
        task_scores = {}
        for task in sorted(config):
            rows = by_task[task]
            indices = [row[0] for row in rows]
            assert len(indices) == len(set(indices)), (method, label, task, 'duplicates')
            score = None
            if rows:
                fn = metrics.TASKS[config[task]['task']]['metric_fn']
                score = fn([row[1] for row in rows], [row[2] for row in rows])
            task_scores[task] = {'done': len(rows), 'planned': 10, 'score': score}
        complete = all(row['done'] == 10 for row in task_scores.values()) and not errors
        report[method] = {
            'done': sum(row['done'] for row in task_scores.values()),
            'planned': 130, 'complete': complete,
            'macro_score': sum(row['score'] for row in task_scores.values()) / 13 if complete else None,
            'coverage_violation_layer_steps': coverage_violations,
            'tasks': task_scores, 'errors': errors,
        }
    return report


if __name__ == '__main__':
    scores = score_band('16k', RULER / 'full16k/manifest_full16k.json')
    if not all(row['complete'] for row in scores.values()):
        raise RuntimeError(scores)
    report = {'16k': scores, 'threshold': 0.90, 'kv_payload_fraction': 0.5}
    fractions = []
    for path in sorted((P / 'results' / '16k').glob('*_adaptive90_50.json')):
        row = json.loads(path.read_text())
        fractions.append(row['final_cache_bytes'] / row['final_full_bytes'])
    report['final_payload_audit'] = {
        'below_cap': sum(value < 0.5 for value in fractions),
        'minimum': min(fractions),
        'mean': sum(fractions) / len(fractions),
    }
    (P / 'SCORE.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
