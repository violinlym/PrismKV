"""Multi-GPU (8x A100) Pure-BF16 Accuracy Evaluation for Head-Granular A2KV (HeadA2KVEngine).

Compares Head-A2KV (Layer x Head x K/V 3D decoupled A1+A2, unified 256B vector slab) directly
against saved Full_KV and Uniform A2KV-50%/75% baselines on:
  - --suite gsm_math : GSM8K (N=200) + MATH500 (N=200) (exact score_full.correct)
  - --suite ruler16k : Official RULER-16K 130-item pilot (13 subtasks x 10, official RULER metrics)
"""
import argparse
import ast
import collections
import importlib.util
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import torch
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from a2kv_backbone import PackedOuroBackbone
from a2kv_head_engine import HeadA2KVEngine, extract_shared_head_prefill

ROOT = Path('/home/manager/A_liyanmin/Project/Loop transformer')
MODEL = ROOT / 'independent-prototypes/model'
EXP50 = ROOT / 'ouro_attention_pruning_40_source/experiments/anchor_route50_payload_full'
RULER = ROOT / 'independent-prototypes/ruler'
RESULTS = HERE / 'results'
RESULTS.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT / 'ouro_attention_pruning_40_source/experiments/adaptive_a1_tau90_full'))
from score_full import correct

# (arm_name, budget_ratio, adaptive_tau, recent_frac, recent_min, a1_sort, a2_weight, a2_peak_beta, obs_window, peak_pool_k)
ARMS_ALL = [
    ('Head50_t99', 0.50, 0.99, 0.05, 64, 'peak', 'mass_peak', 0.50, 64, 15),
    ('Head50_t98', 0.50, 0.98, 0.05, 64, 'peak', 'mass_peak', 0.50, 64, 15),
    ('Head50_t97', 0.50, 0.97, 0.05, 64, 'peak', 'mass_peak', 0.50, 64, 15),
    ('Head75_t99', 0.25, 0.99, 0.05, 64, 'peak', 'mass_peak', 0.50, 64, 15),
    ('Head75_t98', 0.25, 0.98, 0.05, 64, 'peak', 'mass_peak', 0.50, 64, 15),
    ('Head75_t95', 0.25, 0.95, 0.05, 64, 'peak', 'mass_peak', 0.50, 64, 15),
]


def load_ruler_scorer():
    config = yaml.safe_load((RULER / 'upstream/scripts/synthetic.yaml').read_text())
    spec = importlib.util.spec_from_file_location(
        'ruler_metrics', RULER / 'upstream/scripts/eval/synthetic/constants.py')
    metrics = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(metrics)
    tree = ast.parse((RULER / 'upstream/scripts/eval/evaluate.py').read_text())
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'postprocess_pred')
    ns = {'re': re}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), '<official RULER postprocess>', 'exec'), ns)
    return config, metrics, ns['postprocess_pred']


@torch.inference_mode()
def run_one_arm_from_shared(packed, tokenizer, eos, shared, max_gen, until,
                            br, tau, rec_frac, rec_min, a1_sort, a2_weight, beta, obs_w, pool_k):
    N = shared['N']
    eng = HeadA2KVEngine(
        packed, batch_size=1, max_len=N + max_gen + 4,
        budget_ratio=br, adaptive_tau=tau, recent_frac=rec_frac, recent_min=rec_min,
        a1_sort=a1_sort, a2_weight=a2_weight, a2_peak_beta=beta,
        obs_window=obs_w, peak_pool_k=pool_k,
        compress_interval=32, async_compress=True, stats_stride=4, omp_threads=16,
    )
    lg = eng.load_from_shared_prefill(shared)
    prefill_live = eng.avg_live_frac()
    use_graph = (max_gen > 128)
    tok = lg[:, -1].argmax(-1, keepdim=True)
    gen = []
    for step in range(max_gen):
        tid = int(tok.item())
        gen.append(tid)
        if tid in eos:
            break
        if until:
            txt = tokenizer.decode(gen, skip_special_tokens=False)
            if any(u in txt for u in until):
                break
        if step + 1 < max_gen:
            lg = eng.decode_step(tok, use_graph=use_graph)
            tok = lg[:, -1].argmax(-1, keepdim=True)
    end_live = eng.avg_live_frac()
    text = tokenizer.decode(gen, skip_special_tokens=True)
    eng.close()
    del eng
    torch.cuda.empty_cache()
    return text, prefill_live, end_live


@torch.inference_mode()
def run_worker(suite: str, worker_id: int, num_workers: int, n_gsm: int, n_math: int, arms):
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, trust_remote_code=True, local_files_only=True,
        dtype=torch.bfloat16, attn_implementation='sdpa',
    ).cuda().eval()
    packed = PackedOuroBackbone(model, free_unpacked=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True, local_files_only=True)
    eos = model.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, list) else [eos])
    obs_w = arms[0][8]

    if suite == 'gsm_math':
        docs = json.loads((EXP50 / 'manifest2197.json').read_text())
        gsm_docs = [d for d in docs if d['task'] == 'gsm8k'][:n_gsm]
        math_docs = [d for d in docs if d['task'] == 'math500'][:n_math]
        all_items = gsm_docs + math_docs
        my_items = [d for i, d in enumerate(all_items) if i % num_workers == worker_id]

        out_records = []
        for idx, doc in enumerate(my_items):
            ids = torch.tensor([doc['context_ids']], device='cuda')
            max_gen = doc['generation_kwargs']['max_gen_toks']
            until = doc['generation_kwargs']['until']
            shared = extract_shared_head_prefill(packed, ids, obs_window=obs_w, omp_threads=16)
            row = dict(task=doc['task'], doc_id=doc['doc_id'], results={}, prefill_live={}, end_live={})
            for name, br, tau, rec, rec_min, a1s, a2w, beta, ow, pk in arms:
                text, pl, el = run_one_arm_from_shared(packed, tokenizer, eos, shared, max_gen, until,
                                                       br, tau, rec, rec_min, a1s, a2w, beta, ow, pk)
                _, passed = correct(doc['task'], text, doc['gold'], doc)
                row['results'][name] = bool(passed)
                row['prefill_live'][name] = float(pl)
                row['end_live'][name] = float(el)
            del shared
            out_records.append(row)
            if (idx + 1) % 10 == 0 or (idx + 1) == len(my_items):
                print(f'  [W{worker_id}] head_a2kv gsm_math {idx + 1}/{len(my_items)} done', flush=True)
        (RESULTS / f'acc_head_a2kv_gsm_math_w{worker_id}.json').write_text(json.dumps(out_records))
        return

    # Official RULER-16K 130-item pilot
    docs = json.loads((RULER / 'full16k/manifest_full16k.json').read_text())
    sel = json.loads((RULER / 'anchor_route_eval/SELECTION_130.json').read_text())['bands']['16k']['indices']
    all_items = [(i, docs[i]) for i in sel]
    my_items = [x for k, x in enumerate(all_items) if k % num_workers == worker_id]

    out_records = []
    for idx, (m_idx, doc) in enumerate(my_items):
        ids = torch.tensor([doc['context_ids']], device='cuda')
        max_gen = doc['generation_kwargs']['max_gen_toks']
        until = doc['generation_kwargs'].get('until', [])
        shared = extract_shared_head_prefill(packed, ids, obs_window=obs_w, omp_threads=16)
        row = dict(manifest_index=m_idx, subtask=doc['subtask'], answers=doc['answers'],
                   texts={}, prefill_live={}, end_live={})
        for name, br, tau, rec, rec_min, a1s, a2w, beta, ow, pk in arms:
            text, pl, el = run_one_arm_from_shared(packed, tokenizer, eos, shared, max_gen, until,
                                                   br, tau, rec, rec_min, a1s, a2w, beta, ow, pk)
            row['texts'][name] = text
            row['prefill_live'][name] = float(pl)
            row['end_live'][name] = float(el)
        del shared
        out_records.append(row)
        print(f'  [W{worker_id}] head_a2kv ruler16k {idx + 1}/{len(my_items)} ({doc["subtask"]}) done', flush=True)
    (RESULTS / f'acc_head_a2kv_ruler16k_w{worker_id}.json').write_text(json.dumps(out_records))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--suite', choices=('gsm_math', 'ruler16k'), required=True)
    p.add_argument('--arms', type=str, default='', help='Comma-separated arm names (empty=all)')
    p.add_argument('--worker', type=int, default=-1)
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--n_gsm', type=int, default=200)
    p.add_argument('--n_math', type=int, default=200)
    args = p.parse_args()

    if args.arms:
        wanted = set(args.arms.split(','))
        arms = [a for a in ARMS_ALL if a[0] in wanted]
    else:
        arms = ARMS_ALL

    if args.worker >= 0:
        run_worker(args.suite, args.worker, args.workers, args.n_gsm, args.n_math, arms)
        return

    t0 = time.perf_counter()
    procs = []
    for w in range(args.workers):
        env = os.environ.copy()
        env['CUDA_VISIBLE_DEVICES'] = str(w)
        cmd = [sys.executable, __file__, '--suite', args.suite, '--worker', str(w),
               '--workers', str(args.workers), '--n_gsm', str(args.n_gsm), '--n_math', str(args.n_math)]
        if args.arms:
            cmd += ['--arms', args.arms]
        procs.append(subprocess.Popen(cmd, env=env))
    codes = [pr.wait() for pr in procs]
    if any(codes):
        raise RuntimeError(f'Worker failed: {codes}')

    elapsed = time.perf_counter() - t0
    if args.suite == 'gsm_math':
        all_rows = []
        for w in range(args.workers):
            all_rows.extend(json.loads((RESULTS / f'acc_head_a2kv_gsm_math_w{w}.json').read_text()))
        summary = {'elapsed_s': elapsed, 'tasks': {}}
        print(f'\n=== Head-A2KV Pure-BF16 Accuracy (GSM8K + MATH500, 8x A100, {elapsed:.1f}s) ===', flush=True)
        for task in ('gsm8k', 'math500'):
            sub = [r for r in all_rows if r['task'] == task]
            summary['tasks'][task] = {'n': len(sub), 'arms': {}}
            print(f'\nTask: {task} (N={len(sub)})', flush=True)
            for name, *_ in arms:
                c = sum(int(r['results'][name]) for r in sub)
                acc = 100.0 * c / len(sub)
                avg_pl = 100.0 * sum(r['prefill_live'][name] for r in sub) / len(sub)
                avg_el = 100.0 * sum(r['end_live'][name] for r in sub) / len(sub)
                summary['tasks'][task]['arms'][name] = {
                    'correct': c, 'total': len(sub), 'acc_pct': acc,
                    'prefill_live_pct': avg_pl, 'end_live_pct': avg_el,
                }
                print(f'  {name:14s}: {c:3d}/{len(sub)} ({acc:5.1f}%) | prefill_live={avg_pl:5.1f}% end_live={avg_el:5.1f}%', flush=True)
        (RESULTS / 'acc_head_a2kv_gsm_math.json').write_text(json.dumps(summary, indent=2))
        return

    config, metrics, postprocess = load_ruler_scorer()
    all_rows = []
    for w in range(args.workers):
        all_rows.extend(json.loads((RESULTS / f'acc_head_a2kv_ruler16k_w{w}.json').read_text()))
    summary = {'elapsed_s': elapsed, 'n': len(all_rows), 'arms': {}}
    print(f'\n=== Head-A2KV Pure-BF16 Accuracy (RULER-16K Official 130-item, 8x A100, {elapsed:.1f}s) ===', flush=True)
    for name, *_ in arms:
        by_task = collections.defaultdict(list)
        for r in all_rows:
            pred = postprocess(r['texts'][name], config[r['subtask']])
            by_task[r['subtask']].append((pred, r['answers']))
        t_scores = {}
        for st in sorted(config):
            fn = metrics.TASKS[config[st]['task']]['metric_fn']
            t_scores[st] = fn([x[0] for x in by_task[st]], [x[1] for x in by_task[st]])
        macro = sum(t_scores.values()) / len(t_scores)
        avg_pl = 100.0 * sum(r['prefill_live'][name] for r in all_rows) / len(all_rows)
        avg_el = 100.0 * sum(r['end_live'][name] for r in all_rows) / len(all_rows)
        summary['arms'][name] = {
            'macro_score': macro, 'prefill_live_pct': avg_pl, 'end_live_pct': avg_el, 'tasks': t_scores,
        }
        print(f'  {name:14s}: macro={macro:5.2f} (live={avg_pl:4.1f}%) | '
              f's1={t_scores["niah_single_1"]:5.1f} s2={t_scores["niah_single_2"]:5.1f} s3={t_scores["niah_single_3"]:5.1f} '
              f'mk2={t_scores["niah_multikey_2"]:4.1f} mq={t_scores["niah_multiquery"]:5.1f} '
              f'mv={t_scores["niah_multivalue"]:5.1f} qa1={t_scores["qa_1"]:4.1f} qa2={t_scores["qa_2"]:4.1f}', flush=True)
    (RESULTS / 'acc_head_a2kv_ruler16k.json').write_text(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
