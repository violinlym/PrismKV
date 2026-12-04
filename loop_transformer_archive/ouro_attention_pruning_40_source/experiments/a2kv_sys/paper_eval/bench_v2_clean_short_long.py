"""Clean 7-GPU Validation on BOTH Long (RULER-16K 130 + LongBench 64) AND Short (GSM8K-60, MATH500-60, MBPP+-60).

Uses fixed HeadA2KVv2AnchoredEngine (zero stale peak_acc/step_mass_delta leak!) and tests:
  - Clean v1 parity check (`v1_75_R3_rel_t98` on Short-60)
  - Shared-head anchor `ha23` vs K/V-independent anchor `kv_ha23` + Metric-Optimal Nearest-Resident routing!
  - tau in {0.98, 0.99, 0.995} at 75% AND tau=0.99 at 50%!
Runs LONG FIRST (~3 min) and prints Long results immediately before running Short (~10 min).
"""
import argparse
import gc
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
SYS_DIR = HERE.parent
sys.path.insert(0, str(SYS_DIR))
sys.path.insert(0, str(HERE))

from a2kv_backbone import NUM_HEADS, NUM_LAYERS, PackedOuroBackbone
from a2kv_head_v2_anchored import HeadA2KVv2AnchoredEngine
from a2kv_head_v2_engine import extract_shared_head_v2_prefill
from datasets import MODEL_DIR, _eval_one_mbpp, load_dataset, score_dataset_records

# (name, br, tau, anchor_mode, cost_mode, metric_nearest, sink)
LONG_ARMS = [
    ('v2_75_ha23_hn_t98',   0.25, 0.98,  'ha23',    'head_norm', False, 4),
    ('v2_75_ha23_hn_t99',   0.25, 0.99,  'ha23',    'head_norm', False, 4),
    ('v2_75_kv23_near_t98', 0.25, 0.98,  'kv_ha23', 'head_norm', True,  4),
    ('v2_75_kv23_near_t99', 0.25, 0.99,  'kv_ha23', 'head_norm', True,  4),
    ('v2_75_kv23_near_t995',0.25, 0.995, 'kv_ha23', 'head_norm', True,  4),
    ('v2_50_ha23_hn_t99',   0.50, 0.99,  'ha23',    'head_norm', False, 4),
    ('v2_50_kv23_near_t99', 0.50, 0.99,  'kv_ha23', 'head_norm', True,  4),
]

SHORT_ARMS = [
    ('v1_75_R3_rel_t98',    0.25, 0.98,  'R3',      'rel',       False, 0),
    ('v1_50_R3_rel_t99',    0.50, 0.99,  'R3',      'rel',       False, 0),
] + LONG_ARMS

FAST4_ARMS = [
    ('v2_75_ha23_hn_t99',   0.25, 0.99,  'ha23',    'head_norm', False, 4),
    ('v2_75_kv23_near_t99', 0.25, 0.99,  'kv_ha23', 'head_norm', True,  4),
    ('v2_50_ha23_hn_t99',   0.50, 0.99,  'ha23',    'head_norm', False, 4),
    ('v2_50_kv23_near_t99', 0.50, 0.99,  'kv_ha23', 'head_norm', True,  4),
]

FAST3_ARMS = [
    ('v2_75_kv23_near_t995', 0.25, 0.995, 'kv_ha23', 'head_norm', True,  4),
    ('v2_75_ha23_hn_t995',   0.25, 0.995, 'ha23',    'head_norm', False, 4),
    ('v2_50_R3_near_t99',    0.50, 0.99,  'R3',      'head_norm', True,  4),
    ('v2_50_R3_near_t995',   0.50, 0.995, 'R3',      'head_norm', True,  4),
]


def add_tok_norm(sh: dict):
    N = sh['N']
    lkv = sh['kv_src']
    tn = np.empty((NUM_LAYERS, NUM_HEADS, 2, N), dtype=np.float32)
    for l in range(NUM_LAYERS):
        ks = torch.stack([lkv[l][r][0] for r in range(4)], dim=1).float()
        vs = torch.stack([lkv[l][r][1] for r in range(4)], dim=1).float()
        x = torch.stack([ks, vs], dim=1)
        nrm = x.square().sum(-1).mean(dim=2)
        fl = nrm.mean(dim=-1, keepdim=True) * 1e-6 + 1e-12
        tn[l] = nrm.clamp_min(fl).cpu().numpy()
    sh['tok_norm'] = tn


@torch.inference_mode()
def run_worker(phase: str, worker_id: int, num_workers: int, n_short: int):
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_DIR, trust_remote_code=True, local_files_only=True,
        dtype=torch.bfloat16, attn_implementation='sdpa',
    ).cuda().eval()
    packed = PackedOuroBackbone(model, free_unpacked=True)
    tok = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True, local_files_only=True)
    eos = set(
        model.generation_config.eos_token_id
        if isinstance(model.generation_config.eos_token_id, list)
        else [model.generation_config.eos_token_id]
    )

    out_dir = HERE / f'results/v2_clean_{phase}'
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []

    if phase == 'long':
        for ds in ('ruler16k', 'longbench'):
            items = load_dataset(ds)
            my_items = [it for k, it in enumerate(items) if k % num_workers == worker_id]
            t_ds = time.perf_counter()
            for ii, it in enumerate(my_items):
                ids = torch.tensor([it['context_ids']], device='cuda')
                N = ids.shape[1]
                is_long = (N >= 1024)
                obs_w = 64 if is_long else None
                sh = extract_shared_head_v2_prefill(packed, ids, obs_window=obs_w, omp_threads=12)
                rec = dict(ds=ds, idx=it['idx'], doc_id=it['doc_id'], texts={}, lives={})
                for name, br, tau, anc, cm, near, sk in LONG_ARMS:
                    eng = HeadA2KVv2AnchoredEngine(
                        packed, batch_size=1, max_len=N + it['max_gen'] + 4,
                        budget_ratio=br, adaptive_tau=tau,
                        anchor_mode=anc, cost_mode=cm, metric_nearest=near,
                        recent_frac=0.05 if is_long else 0.20,
                        recent_min=64 if is_long else 16,
                        sink_tokens=sk,
                        a2_weight='mass_peak' if is_long else 'mass',
                        a2_peak_beta=0.50 if is_long else 0.0,
                        obs_window=obs_w,
                        peak_pool_k=15 if is_long else 1,
                        compress_interval=32, stats_stride=4, omp_threads=12,
                    )
                    lg = eng.load_from_shared_prefill(sh)
                    t = lg[:, -1].argmax(-1, keepdim=True)
                    gen = []
                    use_g = (it['max_gen'] > 128)
                    for step in range(it['max_gen']):
                        tid = int(t.item())
                        gen.append(tid)
                        if tid in eos:
                            break
                        if it['until']:
                            txt = tok.decode(gen, skip_special_tokens=False)
                            if any(u and u in txt for u in it['until']):
                                break
                        if step + 1 < it['max_gen']:
                            lg = eng.decode_step(t, use_graph=use_g)
                            t = lg[:, -1].argmax(-1, keepdim=True)
                    rec['texts'][name] = tok.decode(gen, skip_special_tokens=True)
                    rec['lives'][name] = round(100.0 * eng.avg_live_frac(), 1)
                    eng.close()
                    del eng
                del sh
                gc.collect()
                torch.cuda.empty_cache()
                rows.append(rec)
                if worker_id == 0 and ((ii + 1) % 5 == 0 or (ii + 1) == len(my_items)):
                    print(f'  [W0-long] {ds} {ii+1}/{len(my_items)} ({time.perf_counter()-t_ds:.1f}s)', flush=True)
            print(f'  [W{worker_id}-long] {ds} DONE ({len(my_items)} items, {time.perf_counter()-t_ds:.1f}s)', flush=True)
    else:
        arms_run = FAST3_ARMS if phase == 'fast3' else (FAST4_ARMS if phase == 'fast4' else SHORT_ARMS)
        eng = HeadA2KVv2AnchoredEngine(
            packed, batch_size=1, max_len=3072, budget_ratio=0.55,
            adaptive_tau=0.99, recent_frac=0.20, recent_min=16, sink_tokens=4,
            a2_weight='mass', a2_peak_beta=0.0, obs_window=None, peak_pool_k=1,
            compress_interval=32, stats_stride=4, omp_threads=8,
        )
        for ds in ('gsm8k', 'math500', 'mbpp_plus'):
            items = load_dataset(ds)[:n_short]
            my_items = [it for k, it in enumerate(items) if k % num_workers == worker_id]
            t_ds = time.perf_counter()
            for ii, it in enumerate(my_items):
                ids = torch.tensor([it['context_ids']], device='cuda')
                sh = extract_shared_head_v2_prefill(packed, ids, obs_window=None, omp_threads=8)
                if phase not in ('fast4', 'fast3'):
                    add_tok_norm(sh)
                rec = dict(ds=ds, idx=it['idx'], doc_id=it['doc_id'], texts={}, lives={})
                for name, br, tau, anc, cm, near, sk in arms_run:
                    eng.reset_for_arm(br, br, tau, anc, cm, near, sk)
                    lg = eng.load_from_shared_prefill(sh)
                    t = lg[:, -1].argmax(-1, keepdim=True)
                    gen = []
                    for step in range(it['max_gen']):
                        tid = int(t.item())
                        gen.append(tid)
                        if tid in eos:
                            break
                        if it['until']:
                            txt = tok.decode(gen, skip_special_tokens=False)
                            if any(u and u in txt for u in it['until']):
                                break
                        if step + 1 < it['max_gen']:
                            lg = eng.decode_step(t, use_graph=True)
                            t = lg[:, -1].argmax(-1, keepdim=True)
                    rec['texts'][name] = tok.decode(gen, skip_special_tokens=True)
                    rec['lives'][name] = round(100.0 * eng.avg_live_frac(), 1)
                del sh
                rows.append(rec)
                if worker_id == 0 and ((ii + 1) % 3 == 0 or (ii + 1) == len(my_items)):
                    print(f'  [W0-short] {ds} {ii+1}/{len(my_items)} ({time.perf_counter()-t_ds:.1f}s)', flush=True)
            print(f'  [W{worker_id}-short] {ds} DONE ({len(my_items)} items, {time.perf_counter()-t_ds:.1f}s)', flush=True)

    (out_dir / f'w{worker_id}.json').write_text(json.dumps(rows))


def run_phase(phase: str, glist: list[str], n_short: int):
    t0 = time.perf_counter()
    procs = []
    for w, gid in enumerate(glist):
        env = os.environ.copy()
        env['CUDA_VISIBLE_DEVICES'] = gid
        procs.append(subprocess.Popen(
            [sys.executable, __file__, '--phase', phase, '--n_short', str(n_short),
             '--worker', str(w), '--workers', str(len(glist))],
            env=env,
        ))
    codes = [p.wait() for p in procs]
    if any(codes):
        raise RuntimeError(f'{phase} worker failed: {codes}')

    all_rows = []
    for w in range(len(glist)):
        all_rows.extend(json.loads((HERE / f'results/v2_clean_{phase}/w{w}.json').read_text()))

    arms = LONG_ARMS if phase == 'long' else (FAST3_ARMS if phase == 'fast3' else (FAST4_ARMS if phase == 'fast4' else SHORT_ARMS))
    ds_list = ('ruler16k', 'longbench') if phase == 'long' else ('gsm8k', 'math500', 'mbpp_plus')
    scores = {name: {} for name, *_ in arms}
    lives = {name: {} for name, *_ in arms}
    print(f'\n=== CLEAN V2 [{phase.upper()}] RESULTS ({time.perf_counter()-t0:.1f}s) ===', flush=True)
    for ds in ds_list:
        items = load_dataset(ds) if phase == 'long' else load_dataset(ds)[:n_short]
        sub = [r for r in all_rows if r['ds'] == ds]
        print(f'\n--- {ds.upper()} (N={len(sub)}) ---', flush=True)
        for name, *_ in arms:
            if ds == 'mbpp_plus':
                tasks_eval = [(f'{r["idx"]}', r['doc_id'], r['texts'][name]) for r in sub]
                with ProcessPoolExecutor(max_workers=16) as ex:
                    res = list(ex.map(_eval_one_mbpp, tasks_eval))
                sc_val = 100.0 * sum(int(x[1]) for x in res) / len(res)
                extra = ''
            else:
                recs = {r['idx']: dict(text=r['texts'][name]) for r in sub}
                sc = score_dataset_records(ds, items, recs)
                sc_val = sc['score']
                extra = f' | NIAH-8={sc["niah_8"]:5.2f}' if 'niah_8' in sc else ''
            lv = sum(r['lives'][name] for r in sub) / len(sub)
            scores[name][ds] = round(sc_val, 2)
            lives[name][ds] = round(lv, 1)
            print(f'  {name:24s}: score={sc_val:6.2f}%{extra} | live={lv:5.1f}%', flush=True)
    (HERE / f'results/v2_clean_{phase}/SUMMARY.json').write_text(json.dumps(dict(scores=scores, lives=lives), indent=2))
    return scores, lives


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gpus', type=str, default='0,1,3,4,5,6,7')
    ap.add_argument('--phases', type=str, default='long,short')
    ap.add_argument('--phase', type=str, default='')
    ap.add_argument('--n_short', type=int, default=60)
    ap.add_argument('--worker', type=int, default=-1)
    ap.add_argument('--workers', type=int, default=7)
    args = ap.parse_args()
    if args.worker >= 0:
        run_worker(args.phase, args.worker, args.workers, args.n_short)
        return
    glist = [g.strip() for g in args.gpus.split(',') if g.strip()]
    for ph in [x.strip() for x in args.phases.split(',') if x.strip()]:
        run_phase(ph, glist * 2 if ph in ('fast4', 'fast3') else glist, args.n_short)


if __name__ == '__main__':
    main()
