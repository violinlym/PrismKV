"""Extreme Lossless Haystack Compression Frontier Sweep (Pure BF16 Head-A2KV v3).

Evaluates Pure-BF16 Head-A2KV v3 (ZERO quantization, ZERO training) across extreme compression ratios
80% (5x) -> 85% (6.7x) -> 87.5% (8x) -> 90% (10x) -> 92.5% (13.3x) -> 95% (20x) -> 97.5% (40x)
strictly on long-context needle/haystack retrieval & reading benchmarks:
  - ruler16k (130), ruler32k (130), longbench (64), longbench_v2 (176) [and optional *_full]

High-Throughput Architecture:
  - Reuses ONE persistent bucketed `HeadA2KVv3Engine` (`b16k`, `b32k`) via `reset_for_arm()`
    across ALL 7 compression tiers AND ALL items (zero repeated GPU slab reallocations!)
  - Captures CUDA Graph ONCE per bucket (`use_graph=True` -> 6x faster decode on RULER-16K/32K!)
  - Supports `--workers_per_gpu 2` (overlapping CPU A1/A2 solves with GPU prefill/decode!)
"""
import argparse
import ctypes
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
from a2kv_engine import FULL_BYTES_PER_TOK
from a2kv_head_v2_engine import extract_shared_head_v2_prefill
from a2kv_head_v3 import HeadA2KVv3Engine
from datasets import (
    MODEL_DIR,
    RESULTS_ROOT,
    load_dataset as load_orig_dataset,
    score_dataset_records as score_orig_records,
)
from extended_datasets import build_manifest, load_extended_dataset, score_extended_records

ORIG_DATASETS = {'ruler16k', 'ruler32k', 'longbench'}

# Pure-BF16 Extreme Haystack Ladder: (arm_name, budget_ratio, adaptive_tau, recent_frac, recent_min)
EXTREME_ARMS = {
    'v3_80':  (0.200, 0.97, 0.05, 64),
    'v3_85':  (0.150, 0.95, 0.05, 64),
    'v3_875': (0.125, 0.93, 0.04, 64),
    'v3_90':  (0.100, 0.90, 0.03, 48),
    'v3_925': (0.075, 0.87, 0.025, 32),
    'v3_95':  (0.050, 0.82, 0.02, 32),
    'v3_975': (0.025, 0.75, 0.01, 16),
}
DEFAULT_ARMS = ['v3_80', 'v3_85', 'v3_875', 'v3_90', 'v3_925', 'v3_95', 'v3_975']

BUCKET_CAPS = {'b16k': 16896, 'b32k': 33280}
BUCKET_ORDER = ('b16k', 'b32k', 'b64k')

_LIBC = None
try:
    _LIBC = ctypes.CDLL('libc.so.6')
except Exception:
    _LIBC = None


def _trim_host():
    gc.collect()
    if _LIBC is not None:
        try:
            _LIBC.malloc_trim(0)
        except Exception:
            pass


def bucket_for_len(tot_len: int) -> str:
    if tot_len <= 16896:
        return 'b16k'
    if tot_len <= 33280:
        return 'b32k'
    return 'b64k'


def load_ds(name: str, lb2_mode: str = 'direct_tail') -> list[dict]:
    if name in ORIG_DATASETS:
        items = load_orig_dataset(name)
        for it in items:
            it.setdefault('tail_ids', [])
        return items
    items = load_extended_dataset(name, lb2_mode=lb2_mode)
    for it in items:
        it.setdefault('tail_ids', [])
    return items


def score_ds(name: str, items: list[dict], recs: dict[int, dict]) -> dict:
    if name in ORIG_DATASETS:
        return score_orig_records(name, items, recs)
    return score_extended_records(name, items, recs)


def _eval_arms_with_engine(
    eng: HeadA2KVv3Engine,
    sh: dict,
    it: dict,
    missing: list[str],
    ds: str,
    tokenizer,
    eos: set,
    device: torch.device,
    use_graph: bool,
):
    idx = it['idx']
    tail_ids = list(it.get('tail_ids', []))
    N = int(sh['N'])
    max_gen = int(it['max_gen'])
    until = list(it.get('until', []))

    for a in missing:
        t_a = time.perf_counter()
        br, tau, rfrac, rmin = EXTREME_ARMS[a]
        eng.compress_interval = 32
        eng.reset_for_arm(
            budget_ratio=br, prefill_budget_ratio=br,
            evict_mode='tau', global_live_cap=1.0, adaptive_tau=tau,
            l0_dual=True, l0_noev=False, l0_boost=1.0,
            paired_kv=False, vnest_kv=False, v_cent123_k1=False,
            anchor_mode='kv_ha23', use_loop_w=False, k_scale=1.0, l3_boost=1.0,
            metric_nearest=True, sink_tokens=4, recent_frac=rfrac, recent_min=rmin,
            a2_weight='mass_peak', a2_peak_beta=0.50, peak_pool_k=15, stats_stride=4,
        )
        lg = eng.load_from_shared_prefill(sh)
        pre_pld = eng.resident_kv_bytes() / float(FULL_BYTES_PER_TOK * N)
        pre_lv = eng.avg_live_frac()
        for tid_t in tail_ids:
            lg = eng.decode_step(torch.tensor([[tid_t]], device=device, dtype=torch.long), use_graph=use_graph)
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
        end_pld = eng.resident_kv_bytes() / float(FULL_BYTES_PER_TOK * max(1, eng.n))
        end_lv = eng.avg_live_frac()
        text = tokenizer.decode(gen, skip_special_tokens=True)
        rec = dict(
            idx=idx, doc_id=it['doc_id'], task=it['task'], subtask=it['subtask'],
            method=a, target_br=br, adaptive_tau=tau,
            prompt_tokens=N + len(tail_ids), gen_tokens=len(gen), text=text,
            actual_pre_payload=round(pre_pld, 5), actual_end_payload=round(end_pld, 5),
            prefill_live_pct=round(100.0 * pre_lv, 2), end_live_pct=round(100.0 * end_lv, 2),
            seconds=round(time.perf_counter() - t_a, 3),
        )
        dst = RESULTS_ROOT / ds / a / f'{idx:04d}.json'
        tmp = dst.with_suffix('.tmp')
        tmp.write_text(json.dumps(rec, ensure_ascii=False))
        tmp.replace(dst)


@torch.inference_mode()
def run_worker(
    datasets_list: list[str],
    arms: list[str],
    lb2_mode: str,
    worker_id: int,
    num_workers: int,
    omp_threads: int,
):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_DIR, trust_remote_code=True, local_files_only=True,
        dtype=torch.bfloat16, attn_implementation='sdpa',
    ).cuda().eval()
    packed = PackedOuroBackbone(model, free_unpacked=True)
    e = model.generation_config.eos_token_id
    eos = set(e if isinstance(e, list) else [e])
    device = packed.lm_head_w.device
    max_arm_br = max(EXTREME_ARMS[a][0] for a in arms)

    # Persistent bucketed engines across datasets (`b16k`, `b32k`) -> 1x CUDA Graph capture per bucket!
    pers_engines: dict[str, HeadA2KVv3Engine] = {}

    for ds in datasets_list:
        items = load_ds(ds, lb2_mode=lb2_mode)
        sorted_items = sorted(items, key=lambda it: -(len(it['context_ids']) + len(it.get('tail_ids', [])) + it['max_gen']))
        my_items = [it for k, it in enumerate(sorted_items) if k % num_workers == worker_id]
        for a in arms:
            (RESULTS_ROOT / ds / a).mkdir(parents=True, exist_ok=True)

        by_bucket: dict[str, list[dict]] = {b: [] for b in BUCKET_ORDER}
        for it in my_items:
            tot = len(it['context_ids']) + len(it.get('tail_ids', [])) + int(it['max_gen']) + 4
            by_bucket[bucket_for_len(tot)].append(it)

        done_local = 0
        t_ds = time.perf_counter()

        for bname in BUCKET_ORDER:
            bitems = by_bucket[bname]
            if not bitems:
                continue
            pending = []
            for it in bitems:
                idx = it['idx']
                miss = [a for a in arms if not (RESULTS_ROOT / ds / a / f'{idx:04d}.json').exists()]
                if miss:
                    pending.append((it, miss))
                else:
                    done_local += 1
            if not pending:
                continue

            # Free other bucket engines before allocating a bigger bucket (maximizes VRAM headroom for 2 workers/GPU!)
            for old_b in list(pers_engines.keys()):
                if old_b != bname:
                    pers_engines[old_b].close()
                    del pers_engines[old_b]
                    gc.collect()
                    torch.cuda.empty_cache()

            if bname in BUCKET_CAPS:
                if bname not in pers_engines:
                    pers_engines[bname] = HeadA2KVv3Engine(
                        packed, batch_size=1, max_len=BUCKET_CAPS[bname],
                        budget_ratio=max_arm_br, prefill_budget_ratio=max_arm_br,
                        evict_mode='tau', global_live_cap=1.0, adaptive_tau=0.97,
                        l0_dual=True, l0_noev=False, paired_kv=False,
                        anchor_mode='kv_ha23', use_loop_w=False, k_scale=1.0,
                        metric_nearest=True, recent_frac=0.05, recent_min=64,
                        sink_tokens=4, a2_weight='mass_peak', a2_peak_beta=0.50,
                        obs_window=64, peak_pool_k=15,
                        compress_interval=32, stats_stride=4, omp_threads=omp_threads,
                    )
                eng_b = pers_engines[bname]

                for it, miss in pending:
                    # Re-check missing in case of concurrent resume
                    idx = it['idx']
                    miss = [a for a in miss if not (RESULTS_ROOT / ds / a / f'{idx:04d}.json').exists()]
                    if not miss:
                        done_local += 1
                        continue
                    t0 = time.perf_counter()
                    ids = torch.tensor([it['context_ids']], device=device, dtype=torch.long)
                    N = ids.shape[1]
                    sh = extract_shared_head_v2_prefill(packed, ids, obs_window=64, omp_threads=omp_threads)
                    _eval_arms_with_engine(eng_b, sh, it, miss, ds, tokenizer, eos, device, use_graph=True)
                    del sh
                    done_local += 1
                    if worker_id == 0 or done_local == len(my_items):
                        print(
                            f'  [W{worker_id}] extreme-{bname} {ds} {done_local}/{len(my_items)} '
                            f'(N={N}, {len(miss)} arms, {time.perf_counter()-t0:.1f}s, elapsed={time.perf_counter()-t_ds:.0f}s)',
                            flush=True,
                        )
            else:
                # b64k (>32K): 1 engine per item reused across ALL missing arms via reset_for_arm()!
                for it, miss in pending:
                    idx = it['idx']
                    miss = [a for a in miss if not (RESULTS_ROOT / ds / a / f'{idx:04d}.json').exists()]
                    if not miss:
                        done_local += 1
                        continue
                    t0 = time.perf_counter()
                    ids = torch.tensor([it['context_ids']], device=device, dtype=torch.long)
                    tail_ids = list(it.get('tail_ids', []))
                    N = ids.shape[1]
                    tot_len = N + len(tail_ids) + int(it['max_gen']) + 4
                    sh = extract_shared_head_v2_prefill(packed, ids, obs_window=64, omp_threads=omp_threads)
                    max_m_br = max(EXTREME_ARMS[a][0] for a in miss)
                    eng64 = HeadA2KVv3Engine(
                        packed, batch_size=1, max_len=tot_len,
                        budget_ratio=max_m_br, prefill_budget_ratio=max_m_br,
                        evict_mode='tau', global_live_cap=1.0, adaptive_tau=0.97,
                        l0_dual=True, l0_noev=False, paired_kv=False,
                        anchor_mode='kv_ha23', use_loop_w=False, k_scale=1.0,
                        metric_nearest=True, recent_frac=0.05, recent_min=64,
                        sink_tokens=4, a2_weight='mass_peak', a2_peak_beta=0.50,
                        obs_window=64, peak_pool_k=15,
                        compress_interval=32, stats_stride=4, omp_threads=omp_threads,
                    )
                    _eval_arms_with_engine(
                        eng64, sh, it, miss, ds, tokenizer, eos, device,
                        use_graph=(int(it['max_gen']) > 64),
                    )
                    eng64.close()
                    del eng64, sh
                    _trim_host()
                    torch.cuda.empty_cache()
                    done_local += 1
                    if worker_id == 0 or done_local == len(my_items):
                        print(
                            f'  [W{worker_id}] extreme-b64k {ds} {done_local}/{len(my_items)} '
                            f'(N={N}, {len(miss)} arms, {time.perf_counter()-t0:.1f}s, elapsed={time.perf_counter()-t_ds:.0f}s)',
                            flush=True,
                        )

    for eng in pers_engines.values():
        eng.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--datasets', type=str, default='ruler16k,ruler32k,longbench,longbench_v2')
    ap.add_argument('--arms', type=str, default=','.join(DEFAULT_ARMS))
    ap.add_argument('--lb2_mode', type=str, default='direct_tail')
    ap.add_argument('--gpus', type=str, default='0,1,2,3,4,5,6,7')
    ap.add_argument('--workers_per_gpu', type=int, default=2)
    ap.add_argument('--omp_threads', type=int, default=8)
    ap.add_argument('--worker', type=int, default=-1)
    ap.add_argument('--workers', type=int, default=8)
    args = ap.parse_args()

    ds_list = [x.strip() for x in args.datasets.split(',') if x.strip()]
    arms = [x.strip() for x in args.arms.split(',') if x.strip()]
    if args.worker >= 0:
        run_worker(ds_list, arms, args.lb2_mode, args.worker, args.workers, args.omp_threads)
        return

    for ds in ds_list:
        if ds not in ORIG_DATASETS:
            build_manifest(ds, force=False, lb2_mode=args.lb2_mode)

    gpu_list = [g.strip() for g in args.gpus.split(',') if g.strip()]
    worker_gpus = [g for g in gpu_list for _ in range(args.workers_per_gpu)]
    n_workers = len(worker_gpus)
    omp_per_worker = min(args.omp_threads, max(2, 112 // max(1, n_workers)))
    t0 = time.perf_counter()
    procs = []
    for w, gid in enumerate(worker_gpus):
        env = os.environ.copy()
        env['CUDA_VISIBLE_DEVICES'] = gid
        env['OMP_NUM_THREADS'] = str(omp_per_worker)
        env['OPENBLAS_NUM_THREADS'] = '1'
        env['MKL_NUM_THREADS'] = '1'
        env['NUMEXPR_NUM_THREADS'] = '1'
        env['VECLIB_MAXIMUM_THREADS'] = '1'
        env['OMP_WAIT_POLICY'] = 'PASSIVE'
        env['GOMP_SPINCOUNT'] = '0'
        procs.append(subprocess.Popen(
            [sys.executable, __file__, '--datasets', args.datasets, '--arms', args.arms,
             '--lb2_mode', args.lb2_mode, '--omp_threads', str(omp_per_worker),
             '--worker', str(w), '--workers', str(n_workers)],
            env=env,
        ))
    codes = [p.wait() for p in procs]
    if any(codes):
        raise RuntimeError(f'Extreme haystack sweep failed: {codes}')

    print(f'\n=== Extreme Haystack Compression Sweep Done ({time.perf_counter()-t0:.1f}s) ===')
    out_summary = {}
    for ds in ds_list:
        items = load_ds(ds, lb2_mode=args.lb2_mode)
        out_summary[ds] = {}
        print(f'\n--- {ds} (N_items={len(items)}) ---')
        for a in ['full', 'head_a2kv_v3_50', 'head_a2kv_v3hc_75'] + arms:
            mdir = RESULTS_ROOT / ds / a
            if not mdir.exists():
                continue
            files = sorted(mdir.glob('*.json'))
            if not files:
                continue
            recs = {int(p.stem): json.loads(p.read_text()) for p in files}
            sc = score_ds(ds, items, recs)
            avg_pre = sum(float(r.get('actual_pre_payload', 1.0)) for r in recs.values()) / len(recs)
            avg_end = sum(float(r.get('actual_end_payload', 1.0)) for r in recs.values()) / len(recs)
            avg_lv = sum(float(r.get('end_live_pct', 100.0)) for r in recs.values()) / len(recs)
            comp_pct = 100.0 * (1.0 - avg_end)
            out_summary[ds][a] = dict(
                done=sc['done'], total=sc['total'], score=round(sc['score'], 2),
                pre_pld=round(avg_pre, 4), end_pld=round(avg_end, 4),
                comp_pct=round(comp_pct, 2), live_pct=round(avg_lv, 2),
            )
            print(
                f'  {a:18s} | {sc["done"]:4d}/{sc["total"]:<4d} | score={sc["score"]:6.2f} | '
                f'end_pld={avg_end:.4f} ({comp_pct:5.1f}% comp, {1.0/max(avg_end,1e-4):4.1f}x) | live={avg_lv:5.1f}%'
            )
    sp = HERE / 'EXTREME_HAYSTACK_FRONTIER.json'
    sp.write_text(json.dumps(out_summary, indent=2) + '\n')
    print(f'\nSaved -> {sp}')


if __name__ == '__main__':
    main()
