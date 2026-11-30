"""Unified frozen dataset loaders and official deterministic scorers for all 6 paper benchmarks.

Datasets (exact frozen manifests matching prior baselines):
  1. gsm8k     : 1,319 items (manifest2197.json, score_full.correct)
  2. math500   :   500 items (manifest2197.json, score_full.correct)
  3. mbpp_plus :   378 items (manifest378.json, EvalPlus 0.3.1 base + plus)
  4. ruler16k  :   130 items (full16k/manifest_full16k.json x SELECTION_130, official RULER metrics)
  5. ruler32k  :   130 items (full32k/manifest_full32k.json x SELECTION_130, official RULER metrics)
  6. longbench :    64 items (longbench/manifest64.json, official LongBench 21-task metrics)
"""
import ast
import collections
import importlib.util
import json
import pickle
import re
import sys
from pathlib import Path

import yaml

ROOT = Path('/home/manager/A_liyanmin/Project/Loop transformer')
IP = ROOT / 'independent-prototypes'
EXP = ROOT / 'ouro_attention_pruning_40_source/experiments'
MODEL_DIR = IP / 'model'
RESULTS_ROOT = Path(__file__).resolve().parent / 'results'
RESULTS_ROOT.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(EXP / 'adaptive_a1_tau90_full'))
from score_full import correct as score_math_gsm_correct


def load_dataset(name: str) -> list[dict]:
    """Return list of standardized items: {idx, doc_id, task, subtask, context_ids, max_gen, until, raw}."""
    if name in ('gsm8k', 'math500'):
        docs = json.loads((EXP / 'anchor_route50_payload_full/manifest2197.json').read_text())
        sub = [d for d in docs if d['task'] == name]
        return [dict(
            idx=i, doc_id=d['doc_id'], task=name, subtask=name,
            context_ids=d['context_ids'],
            max_gen=int(d['generation_kwargs']['max_gen_toks']),
            until=list(d['generation_kwargs'].get('until', [])),
            raw=d,
        ) for i, d in enumerate(sub)]

    if name == 'mbpp_plus':
        docs = json.loads((EXP / 'adaptive_a1_tau95_mbpp/manifest378.json').read_text())
        return [dict(
            idx=i, doc_id=d['doc_id'], task='mbpp_plus', subtask='mbpp_plus',
            context_ids=d['context_ids'],
            max_gen=int(d['generation_kwargs']['max_gen_toks']),
            until=list(d['generation_kwargs'].get('until', [])),
            raw=d,
        ) for i, d in enumerate(docs)]

    if name in ('ruler16k', 'ruler32k'):
        band = '16k' if name == 'ruler16k' else '32k'
        mpath = IP / f'ruler/full{band}/manifest_full{band}.json'
        docs = json.loads(mpath.read_text())
        sel = json.loads((IP / 'ruler/anchor_route_eval/SELECTION_130.json').read_text())['bands'][band]['indices']
        out = []
        for i, m_idx in enumerate(sel):
            d = docs[m_idx]
            out.append(dict(
                idx=i, manifest_index=m_idx, doc_id=d['doc_id'], task=name, subtask=d['subtask'],
                context_ids=d['context_ids'],
                max_gen=int(d['generation_kwargs']['max_gen_toks']),
                until=list(d['generation_kwargs'].get('until', [])),
                raw=d,
            ))
        return out

    if name == 'longbench':
        docs = json.loads((IP / 'longbench/manifest64.json').read_text())
        return [dict(
            idx=i, doc_id=d['doc_id'], task='longbench', subtask=d['subtask'],
            context_ids=d['context_ids'],
            max_gen=int(d['generation_kwargs']['max_gen_toks']),
            until=list(d['generation_kwargs'].get('until', [])),
            raw=d,
        ) for i, d in enumerate(docs)]

    raise ValueError(f'Unknown dataset: {name}')


def load_ruler_scorer():
    rdir = IP / 'ruler'
    config = yaml.safe_load((rdir / 'upstream/scripts/synthetic.yaml').read_text())
    spec = importlib.util.spec_from_file_location(
        'ruler_metrics', rdir / 'upstream/scripts/eval/synthetic/constants.py')
    metrics = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(metrics)
    tree = ast.parse((rdir / 'upstream/scripts/eval/evaluate.py').read_text())
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'postprocess_pred')
    ns = {'re': re}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), '<official RULER postprocess>', 'exec'), ns)
    return config, metrics, ns['postprocess_pred']


def load_longbench_scorer():
    lc = IP / 'long_context'
    lb = IP / 'longbench/upstream/LongBench'
    if str(lc / 'vendor') not in sys.path:
        sys.path.insert(0, str(lc / 'vendor'))
    if str(lb) not in sys.path:
        sys.path.insert(0, str(lb))
    spec = importlib.util.spec_from_file_location('official_longbench_eval', lb / 'eval.py')
    le = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(le)
    return le


def score_dataset_records(dataset_name: str, items: list[dict], records_by_idx: dict[int, dict]) -> dict:
    """Score completed records for one (dataset, method) pair using official deterministic metrics."""
    done = len(records_by_idx)
    total = len(items)
    if done == 0:
        return dict(done=0, total=total, score=None)

    if dataset_name in ('gsm8k', 'math500'):
        c = 0
        for item in items:
            rec = records_by_idx.get(item['idx'])
            if rec is None:
                continue
            d = item['raw']
            _, ok = score_math_gsm_correct(dataset_name, rec['text'], d['gold'], d)
            c += int(ok)
        return dict(done=done, total=total, correct=c, score=100.0 * c / done)

    if dataset_name in ('ruler16k', 'ruler32k'):
        config, metrics, postprocess = load_ruler_scorer()
        by_task = collections.defaultdict(list)
        for item in items:
            rec = records_by_idx.get(item['idx'])
            if rec is None:
                continue
            st = item['subtask']
            pred = postprocess(rec['text'], config[st])
            by_task[st].append((pred, item['raw']['answers']))
        t_scores = {}
        for st in sorted(config):
            if by_task[st]:
                fn = metrics.TASKS[config[st]['task']]['metric_fn']
                t_scores[st] = fn([x[0] for x in by_task[st]], [x[1] for x in by_task[st]])
        macro = sum(t_scores.values()) / len(t_scores) if t_scores else None
        return dict(done=done, total=total, score=macro, tasks=t_scores)

    if dataset_name == 'longbench':
        le = load_longbench_scorer()
        by_task = collections.defaultdict(list)
        for item in items:
            rec = records_by_idx.get(item['idx'])
            if rec is None:
                continue
            d = item['raw']
            st = d['subtask']
            pred = rec['text']
            if st in ('trec', 'triviaqa', 'samsum', 'lsht'):
                pred = pred.lstrip('\n').split('\n')[0]
            sc = max(le.dataset2metric[st](pred, g, all_classes=d['all_classes']) for g in d['answers']) * 100.0
            by_task[st].append(sc)
        t_scores = {st: round(sum(vals) / len(vals), 2) for st, vals in sorted(by_task.items())}
        macro = sum(t_scores.values()) / len(t_scores) if t_scores else None
        return dict(done=done, total=total, score=macro, tasks=t_scores)

    if dataset_name == 'mbpp_plus':
        # Check cached EvalPlus per-item scores
        c = 0
        scored = 0
        for item in items:
            rec = records_by_idx.get(item['idx'])
            if rec is None or 'mbpp_correct' not in rec:
                continue
            scored += 1
            c += int(bool(rec['mbpp_correct']))
        return dict(done=done, scored=scored, total=total, correct=c,
                    score=(100.0 * c / scored) if scored else None)

    raise ValueError(dataset_name)


def score_mbpp_records_inplace(method_dir: Path, items: list[dict], workers: int = 16):
    """Run official EvalPlus 0.3.1 base+plus tests in parallel on unscored MBPP+ record files."""
    from concurrent.futures import ProcessPoolExecutor
    to_score = []
    for item in items:
        p = method_dir / f"{item['idx']:04d}.json"
        if not p.exists():
            continue
        rec = json.loads(p.read_text())
        if 'mbpp_correct' not in rec:
            to_score.append((str(p), item['doc_id'], rec['text']))
    if not to_score:
        return
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for path_str, ok, base_st, plus_st in ex.map(_eval_one_mbpp, to_score):
            p = Path(path_str)
            rec = json.loads(p.read_text())
            rec['mbpp_correct'] = bool(ok)
            rec['mbpp_base'] = base_st
            rec['mbpp_plus'] = plus_st
            tmp = p.with_suffix('.tmp')
            tmp.write_text(json.dumps(rec, ensure_ascii=False))
            tmp.replace(p)


_MBPP_TARGETS = None


def _eval_one_mbpp(arg):
    global _MBPP_TARGETS
    from evalplus.data.mbpp import mbpp_deserialize_inputs
    from evalplus.evaluate import check_correctness
    from evalplus.sanitize import sanitize

    path_str, task_id, text = arg
    base = IP / 'full_baselines_v2'
    if _MBPP_TARGETS is None:
        _MBPP_TARGETS = json.loads((base / 'code_targets.json').read_text())
    target = _MBPP_TARGETS[task_id].copy()
    for part in ('base', 'plus'):
        target[part + '_input'] = mbpp_deserialize_inputs(task_id, target[part + '_input'])
    oracle = pickle.loads((base / 'results/oracle' / (task_id.replace('/', '_') + '.pkl')).read_bytes())
    solution = sanitize(target['prompt'] + text, entrypoint=target['entry_point'])
    res = check_correctness('mbpp', 0, target, solution, oracle,
                            base_only=False, fast_check=False,
                            min_time_limit=1.0, gt_time_limit_factor=4.0)
    ok = (res['base'][0] == 'pass') and (res['plus'][0] == 'pass')
    return path_str, ok, res['base'][0], res['plus'][0]
