"""Multi-GPU Pure-BF16 Evaluation & Tau-Sensitivity Runner for Ours: Head-A2KV (50% & 75%).

Supports:
  1. Full tau sensitivity sweep across BOTH 50% and 75% compression:
       - 50% (budget_ratio=0.50): head_a2kv_50_noa1 (tau=None), _t99, _t98, _t97, _t95
       - 75% (budget_ratio=0.25): head_a2kv_75_t99, _t98, _t97, _t95, _t90
  2. Exact per-item atomic JSON checkpointing under paper_eval/results/<dataset>/<arm>/0000.json
     so every item evaluated during sensitivity (e.g. gsm8k:200, math500:200, longbench, ruler16k)
     is 100% REUSED when running the winning tau on full datasets (ZERO duplicate work!).
  3. Unified length-based prefill scoring (ZERO task oracle):
       - N >= 1024 (long context): obs_window=64, peak_pool_k=15, recent_frac=0.05, recent_min=64,
                                   a1_sort='peak', a2_weight='mass_peak', a2_peak_beta=0.50
       - N <  1024 (short CoT/code): obs_window=None, peak_pool_k=1, recent_frac=0.20, recent_min=16,
                                     a1_sort='peak', a2_weight='mass', a2_peak_beta=0.00
     Notice: EVERY arm uses the EXACT SAME `tau` across ALL datasets (both short and long!).
  4. Shared prefill (`extract_shared_head_prefill` + `load_from_shared_prefill`) across all arms
     evaluated on the same item + CUDA Graph for max_gen > 128 -> maximum 8x A100 throughput!
"""
import argparse
import gc
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
SYS_DIR = HERE.parent
sys.path.insert(0, str(SYS_DIR))
sys.path.insert(0, str(HERE))

from a2kv_backbone import PackedOuroBackbone
from a2kv_head_engine import HeadA2KVEngine, extract_shared_head_prefill
from datasets import (
    MODEL_DIR,
    RESULTS_ROOT,
    load_dataset,
    score_dataset_records,
    score_mbpp_records_inplace,
)

LONG_THRESH = 1024


def _make_arm(br: float, tau: float | None):
    return dict(
        # (br, tau, rec_frac, rec_min, a1_sort, a2_weight, a2_peak_beta, obs_window, peak_pool_k)
        long=(br, tau, 0.05, 64, 'peak', 'mass_peak', 0.50, 64, 15),
        short=(br, tau, 0.20, 16, 'peak', 'mass', 0.00, None, 1),
    )


ARM_CONFIGS = {
    # 50% Compression (2x) tau sensitivity grid
    'head_a2kv_50_noa1': _make_arm(0.50, None),
    'head_a2kv_50_t99':  _make_arm(0.50, 0.99),
    'head_a2kv_50_t98':  _make_arm(0.50, 0.98),
    'head_a2kv_50_t97':  _make_arm(0.50, 0.97),
    'head_a2kv_50_t95':  _make_arm(0.50, 0.95),
    # 75% Compression (4x) tau sensitivity grid
    'head_a2kv_75_t99':  _make_arm(0.25, 0.99),
    'head_a2kv_75_t98':  _make_arm(0.25, 0.98),
    'head_a2kv_75_t97':  _make_arm(0.25, 0.97),
    'head_a2kv_75_t95':  _make_arm(0.25, 0.95),
    'head_a2kv_75_t90':  _make_arm(0.25, 0.90),
}


def parse_dataset_specs(spec_str: str) -> list[tuple[str, int | None]]:
    """Parse 'gsm8k:200,math500:200,longbench,ruler16k' -> [(name, limit_or_None), ...]."""
    out = []
    for part in spec_str.split(','):
        part = part.strip()
        if not part:
            continue
        if ':' in part:
            nm, lim = part.split(':', 1)
            out.append((nm.strip(), int(lim)))
        else:
            out.append((part, None))
    return out


@torch.inference_mode()
def run_one_arm_from_shared(
    packed: PackedOuroBackbone,
    tokenizer,
    eos: set[int],
    shared: dict,
    max_gen: int,
    until: list[str],
    cfg: tuple,
    omp_threads: int,
):
    br, tau, rec_frac, rec_min, a1_sort, a2_weight, beta, obs_w, pool_k = cfg
    N = shared['N']
    eng = HeadA2KVEngine(
        packed,
        batch_size=1,
        max_len=N + max_gen + 4,
        budget_ratio=br,
        adaptive_tau=tau,
        recent_frac=rec_frac,
        recent_min=rec_min,
        a1_sort=a1_sort,
        a2_weight=a2_weight,
        a2_peak_beta=beta,
        obs_window=obs_w,
        peak_pool_k=pool_k,
        compress_interval=32,
        async_compress=True,
        stats_stride=4,
        omp_threads=omp_threads,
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
            if any(u and u in txt for u in until):
                break
        if step + 1 < max_gen:
            lg = eng.decode_step(tok, use_graph=use_graph)
            tok = lg[:, -1].argmax(-1, keepdim=True)
    end_live = eng.avg_live_frac()
    text = tokenizer.decode(gen, skip_special_tokens=True)
    eng.close()
    del eng
    return text, gen, prefill_live, end_live


@torch.inference_mode()
def run_worker(ds_specs: list[tuple[str, int | None]], arms: list[str], worker_id: int, num_workers: int, omp_threads: int):
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_DIR, trust_remote_code=True, local_files_only=True,
        dtype=torch.bfloat16, attn_implementation='sdpa',
    ).cuda().eval()
    packed = PackedOuroBackbone(model, free_unpacked=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True, local_files_only=True)
    eos = model.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, list) else [eos])

    for ds, limit in ds_specs:
        items = load_dataset(ds)
        if limit is not None:
            items = items[:limit]
        my_items = [it for k, it in enumerate(items) if k % num_workers == worker_id]
        for arm in arms:
            (RESULTS_ROOT / ds / arm).mkdir(parents=True, exist_ok=True)

        done_local = 0
        for it in my_items:
            idx = it['idx']
            missing = [a for a in arms if not (RESULTS_ROOT / ds / a / f'{idx:04d}.json').exists()]
            if not missing:
                done_local += 1
                continue

            ids = torch.tensor([it['context_ids']], device='cuda')
            N = ids.shape[1]
            mode = 'long' if N >= LONG_THRESH else 'short'
            obs_w = ARM_CONFIGS[missing[0]][mode][7]
            t0 = time.perf_counter()
            shared = extract_shared_head_prefill(
                packed, ids, obs_window=obs_w, omp_threads=omp_threads,
            )

            for arm in missing:
                cfg = ARM_CONFIGS[arm][mode]
                assert cfg[7] == obs_w, f'Arm {arm} obs_w mismatch: {cfg[7]} vs {obs_w}'
                t_arm = time.perf_counter()
                text, gen, pl, el = run_one_arm_from_shared(
                    packed, tokenizer, eos, shared, it['max_gen'], it['until'], cfg, omp_threads,
                )
                rec = dict(
                    idx=idx, doc_id=it['doc_id'], task=it['task'], subtask=it['subtask'],
                    method=arm, mode=mode, prompt_tokens=N, gen_tokens=len(gen),
                    prefill_live_pct=round(100.0 * pl, 2), end_live_pct=round(100.0 * el, 2),
                    text=text, seconds=round(time.perf_counter() - t_arm, 3),
                    shared_seconds=round(time.perf_counter() - t0, 3),
                )
                dst = RESULTS_ROOT / ds / arm / f'{idx:04d}.json'
                tmp = dst.with_suffix('.tmp')
                tmp.write_text(json.dumps(rec, ensure_ascii=False))
                tmp.replace(dst)
                if N >= 4096:
                    torch.cuda.empty_cache()

            del shared
            if N >= 4096:
                gc.collect()
                torch.cuda.empty_cache()
            done_local += 1
            if done_local % 15 == 0 or done_local == len(my_items) or N >= 4096:
                print(
                    f'  [W{worker_id}] head_a2kv {ds} {done_local}/{len(my_items)} '
                    f'(N={N}, mode={mode}, arms={len(missing)}, {time.perf_counter() - t0:.1f}s)',
                    flush=True,
                )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--datasets', type=str, default='longbench,ruler32k,mbpp_plus,math500,gsm8k')
    ap.add_argument('--arms', type=str, default='head_a2kv_50_t99,head_a2kv_75_t98')
    ap.add_argument('--gpus', type=str, default='0,1,2,3,4,5,6,7')
    ap.add_argument('--omp_threads', type=int, default=16)
    ap.add_argument('--worker', type=int, default=-1)
    ap.add_argument('--workers', type=int, default=8)
    args = ap.parse_args()

    ds_specs = parse_dataset_specs(args.datasets)
    arms = [x.strip() for x in args.arms.split(',') if x.strip()]
    for a in arms:
        if a not in ARM_CONFIGS:
            raise ValueError(f'Unknown arm: {a}. Valid: {list(ARM_CONFIGS)}')

    if args.worker >= 0:
        run_worker(ds_specs, arms, args.worker, args.workers, args.omp_threads)
        return

    gpu_list = [g.strip() for g in args.gpus.split(',') if g.strip()]
    n_workers = len(gpu_list)
    omp_per_worker = min(args.omp_threads, max(4, 128 // max(1, n_workers)))
    t0 = time.perf_counter()
    procs = []
    for w, gid in enumerate(gpu_list):
        env = os.environ.copy()
        env['CUDA_VISIBLE_DEVICES'] = gid
        procs.append(subprocess.Popen(
            [sys.executable, __file__,
             '--datasets', args.datasets,
             '--arms', args.arms,
             '--omp_threads', str(omp_per_worker),
             '--worker', str(w),
             '--workers', str(n_workers)],
            env=env,
        ))
    codes = [p.wait() for p in procs]
    if any(codes):
        raise RuntimeError(f'Head-A2KV worker failed: {codes}')

    elapsed = time.perf_counter() - t0
    print(f'\n=== Head-A2KV Done ({elapsed:.1f}s) ===', flush=True)
    for ds, limit in ds_specs:
        items = load_dataset(ds)
        if limit is not None:
            items = items[:limit]
        for arm in arms:
            mdir = RESULTS_ROOT / ds / arm
            if ds == 'mbpp_plus':
                score_mbpp_records_inplace(mdir, items, workers=16)
            recs = {}
            for it in items:
                p = mdir / f"{it['idx']:04d}.json"
                if p.exists():
                    recs[it['idx']] = json.loads(p.read_text())
            sc = score_dataset_records(ds, items, recs)
            lives = [r.get('prefill_live_pct', 0.0) for r in recs.values() if 'prefill_live_pct' in r]
            elives = [r.get('end_live_pct', 0.0) for r in recs.values() if 'end_live_pct' in r]
            avg_pl = sum(lives) / len(lives) if lives else 0.0
            avg_el = sum(elives) / len(elives) if elives else 0.0
            print(
                f'  {ds:10s}({len(items):4d}) | {arm:18s} | done={sc["done"]}/{sc["total"]} | '
                f'score={sc["score"]:6.2f} | live={avg_pl:5.1f}%->{avg_el:5.1f}%',
                flush=True,
            )


if __name__ == '__main__':
    main()
