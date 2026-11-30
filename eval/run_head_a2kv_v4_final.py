"""Unified Zero-Branch Unrestricted-Anchor Asymmetric K>V Production Runner (`Head-A2KV v4`).

Evaluates ONE SINGLE FROZEN ZERO-BRANCH `HeadA2KVv4JointEngine` configuration across ALL benchmarks
and ALL compression targets / protocols in a single shared-prefill pass:
  1. `head_a2kv_v4_50` : Pure BF16 50% (2x) compression (`pre_br=0.50, dec_br=0.50`)
  2. `head_a2kv_v4_75` : Pure BF16 75% (4x) compression (`pre_br=0.25, dec_br=0.25`)
  3. `fl_v4_champ`     : Protocol A 1:1 per-request endpoint byte-matched vs FlashLoop (`pre_br=fl_pre, dec_br=fl_fin`)
  4. `loopkv_v4_champ` : Protocol B 1:1 per-request endpoint byte-matched vs LoopKV-M (`pre_br=lkv_pre, dec_br=lkv_fin`)

STRICT ZERO-BRANCH INVARIANTS:
  - ZERO `if N >= 1024` / `is_long` branch
  - ZERO `if br < 0.30` branch
  - ZERO `{2, 3}` anchor range restriction (`restrict_23=False` -> a_K, a_V in {0, 1, 2, 3}!)
  - ZERO `l0_dual` hard-coding or two-stage `adaptive_tau` heuristic
  - Exact Shift-Invariant Query-Projected On-Manifold Key (`k_centroid=False`)
  - Exact Voronoi Weighted Centroid Value (`v_centroid=True`) -> unlocks B_K > B_V!
"""
import argparse
import gc
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
SYS_DIR = HERE.parent
sys.path.insert(0, str(SYS_DIR))
sys.path.insert(0, str(HERE))

from a2kv_backbone import PackedOuroBackbone
from a2kv_engine import FULL_BYTES_PER_TOK
from a2kv_v4_k0_ops import (
    HeadA2KVv4BatchedEngine,
    HeadA2KVv4JointEngine,
    _POPCOUNT_LUT,
    extract_shared_v4j_prefill,
)
from datasets import (
    IP,
    MODEL_DIR,
    RESULTS_ROOT,
    load_dataset as load_orig_dataset,
    score_dataset_records as score_orig_records,
    score_mbpp_records_inplace,
)
from extended_datasets import load_extended_dataset, score_extended_records
from run_head_a2kv_flashloop_matched import build_flash_endpoints_map

ORIG_DATASETS = {'gsm8k', 'math500', 'mbpp_plus', 'ruler16k', 'ruler32k', 'longbench'}
DEFAULT_ARMS = ('head_a2kv_v4_50', 'head_a2kv_v4_75', 'fl_v4_champ', 'loopkv_v4_champ')


def load_any_dataset(ds: str) -> list[dict]:
    if ds in ORIG_DATASETS:
        return load_orig_dataset(ds)
    return load_extended_dataset(ds, lb2_mode='direct_tail')


def score_any_dataset(ds: str, items: list[dict], recs: dict[int, dict]) -> dict:
    if ds in ORIG_DATASETS:
        return score_orig_records(ds, items, recs)
    return score_extended_records(ds, items, recs)


def load_flash_map_any(ds: str, items: list[dict], results_root: Path) -> dict[int, tuple[float, float]]:
    if ds in ORIG_DATASETS and results_root == RESULTS_ROOT:
        return build_flash_endpoints_map(ds, items)
    out = {}
    fdir = results_root / ds / 'flashloop'
    for it in items:
        p = fdir / f"{it['idx']:04d}.json"
        if p.exists():
            r = json.loads(p.read_text())
            out[it['idx']] = (min(1.0, float(r['flash_pre_br'])), min(1.0, float(r['flash_fin_br'])))
    return out


def load_loopkv_map_any(ds: str, items: list[dict], results_root: Path) -> dict[int, tuple[float, float]]:
    out = {}
    ldir = results_root / ds / 'loopkv_m'
    for it in items:
        p = ldir / f"{it['idx']:04d}.json"
        if p.exists():
            r = json.loads(p.read_text())
            out[it['idx']] = (min(1.0, float(r['loopkv_pre_br'])), min(1.0, float(r['loopkv_fin_br'])))
    return out


def frozen_v4_kwargs(args) -> dict:
    return dict(
        k_weight_mode='mass',
        k_scale_mode='head_norm',
        k_scale=float(args.k_scale),
        k_centroid=False,
        v_centroid=True,
        restrict_23=False,
        allow_evict=True,
        evict_additive=int(args.evict_additive),
        evict_c=float(args.evict_c),
        evict_c2=float(args.evict_c2),
        evict_pk_support_gamma=float(args.evict_pk_support_gamma),
        evict_pk_c=float(args.evict_pk_c),
        evict_peak_beta=0.0,
        evict_raw_pk=0.0,
        peak_beta=float(args.peak_beta),
        loop_depth_gamma=float(args.loop_depth_gamma),
        peak_pool_k=int(args.peak_pool_k),
        sink_tokens=int(args.sink_tokens),
        recent_frac=float(args.recent_frac),
        recent_min=int(args.recent_min),
    )


_FIXED_COMP_ARMS = {
    'head_a2kv_v4_50': 0.500,
    'head_a2kv_v4_75': 0.250,
    'head_a2kv_v4_80': 0.200,
    'head_a2kv_v4_825': 0.175,
    'head_a2kv_v4_85': 0.150,
    'head_a2kv_v4_875': 0.125,
    'head_a2kv_v4_90': 0.100,
    'head_a2kv_v4_925': 0.075,
}


def _arm_budgets(arm: str, idx: int, fl_map: dict, lkv_map: dict) -> tuple[float, float]:
    if arm in _FIXED_COMP_ARMS:
        b = _FIXED_COMP_ARMS[arm]
        return b, b
    if arm == 'fl_v4_champ':
        return fl_map[idx]
    if arm == 'loopkv_v4_champ':
        return lkv_map[idx]
    raise ValueError(f'Unknown arm: {arm}')


@torch.inference_mode()
def run_worker(ds: str, arms: list[str], args, worker_id: int, num_workers: int, omp_threads: int):
    torch.set_num_threads(max(1, min(2, omp_threads)))
    torch.backends.cuda.matmul.allow_tf32 = False
    results_root = Path(args.results_root)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_DIR, trust_remote_code=True, local_files_only=True,
        dtype=torch.bfloat16, attn_implementation='sdpa',
    ).cuda().eval()
    packed = PackedOuroBackbone(model, free_unpacked=True)
    eos = model.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, list) else [eos])

    items = load_any_dataset(ds)
    fl_map = load_flash_map_any(ds, items, results_root) if 'fl_v4_champ' in arms else {}
    lkv_map = load_loopkv_map_any(ds, items, results_root) if 'loopkv_v4_champ' in arms else {}
    for arm in arms:
        (results_root / ds / arm).mkdir(parents=True, exist_ok=True)

    # Sort descending by expected total length (using reference gen_tokens if available for zero-straggler batching!)
    ref_v3_dir = results_root / ds / 'head_a2kv_v3hc_75'
    def _sort_key(it):
        p = ref_v3_dir / f"{it['idx']:04d}.json"
        if p.exists():
            try:
                g = int(json.loads(p.read_text()).get('gen_tokens', int(it['max_gen'])))
            except Exception:
                g = int(it['max_gen'])
        else:
            g = int(it['max_gen'])
        return -(len(it['context_ids']) + len(it.get('tail_ids', [])) + g)

    items_sorted = sorted(items, key=_sort_key)
    my_items = [it for k, it in enumerate(items_sorted) if k % num_workers == worker_id]
    v4_kw = frozen_v4_kwargs(args)
    prefill_kw = dict(
        obs_window=int(args.obs_window),
        omp_threads=omp_threads,
        compute_qproj=False,
        obs_decay_tau=float(args.obs_decay_tau),
        obs_decay_bg=float(args.obs_decay_bg),
        obs_unit_mean=bool(int(args.obs_unit_mean)),
        obs_pk_pow=float(args.obs_pk_pow),
    )

    BATCH_CAP = 3072
    B_SHORT = int(args.batch_short)
    pending_short = []
    pending_long = []
    for it in my_items:
        idx = it['idx']
        missing = []
        for arm in arms:
            if (results_root / ds / arm / f'{idx:04d}.json').exists():
                continue
            if arm == 'fl_v4_champ' and idx not in fl_map:
                continue
            if arm == 'loopkv_v4_champ' and idx not in lkv_map:
                continue
            missing.append(arm)
        if not missing:
            continue
        tot_need = len(it['context_ids']) + len(it.get('tail_ids', [])) + int(it['max_gen']) + 16
        if B_SHORT > 1 and (not it.get('tail_ids')) and tot_need <= BATCH_CAP:
            pending_short.append((it, missing))
        else:
            pending_long.append((it, missing))

    t_ds = time.perf_counter()

    # 1. Native Multi-Batch CUDA Graph path for short/reasoning datasets (3x-5x faster!)
    if pending_short:
        eb = HeadA2KVv4BatchedEngine(
            packed, batch_size=B_SHORT, max_len=BATCH_CAP, slab_ratio_cap=1.0,
            compress_interval=32, stats_stride=1, omp_threads=omp_threads, **v4_kw,
        )
        done_b = 0
        for b0 in range(0, len(pending_short), B_SHORT):
            chunk = pending_short[b0:b0 + B_SHORT]
            t0 = time.perf_counter()
            shs = [
                extract_shared_v4j_prefill(
                    packed, torch.tensor([it['context_ids']], device='cuda', dtype=torch.long), **prefill_kw,
                )
                for it, _ in chunk
            ]
            for arm in arms:
                sub = [bi for bi, (_, ms) in enumerate(chunk) if arm in ms]
                if not sub:
                    continue
                t_a = time.perf_counter()
                sub_shs = [shs[bi] for bi in sub]
                sub_its = [chunk[bi][0] for bi in sub]
                brs = [_arm_budgets(arm, it['idx'], fl_map, lkv_map) for it in sub_its]
                pre_l = [x[0] for x in brs]
                fin_l = [x[1] for x in brs]
                mg_l = [int(it['max_gen']) for it in sub_its]
                un_l = [list(it.get('until', [])) for it in sub_its]
                outs = eb.generate_batch_from_shared(sub_shs, pre_l, fin_l, mg_l, un_l, tokenizer, eos)
                per_sec = round((time.perf_counter() - t_a) / max(1, len(sub)), 3)
                for it, o, (pre_br, dec_br) in zip(sub_its, outs, brs):
                    idx = it['idx']
                    pre_st = o['pre_stats']
                    rec = dict(
                        idx=idx,
                        doc_id=it['doc_id'],
                        task=it.get('task', ds),
                        subtask=it.get('subtask', ds),
                        method=arm,
                        mode='unified_v4_zero_branch',
                        prompt_tokens=len(it['context_ids']),
                        gen_tokens=len(o['gen']),
                        text=tokenizer.decode(o['gen'], skip_special_tokens=True),
                        target_pre_br=round(pre_br, 5),
                        target_fin_br=round(dec_br, 5),
                        actual_pre_payload=round(o['pre_pld'], 5),
                        actual_end_payload=round(o['end_pld'], 5),
                        prefill_live_pct=round(o['pre_live'], 2),
                        end_live_pct=round(o['end_live'], 2),
                        pre_k_pct=pre_st['k_pct'],
                        pre_v_pct=pre_st['v_pct'],
                        end_k_pct=o['end_k_pct'],
                        end_v_pct=o['end_v_pct'],
                        end_extra_k_pct=o['end_extra_k_pct'],
                        anc_k_hist=pre_st['anc_k_hist'],
                        anc_v_hist=pre_st['anc_v_hist'],
                        anc_diff_pct=pre_st['anc_diff_pct'],
                        seconds=per_sec,
                    )
                    if arm == 'fl_v4_champ':
                        rec['flash_pre_br'] = round(pre_br, 5)
                        rec['flash_fin_br'] = round(dec_br, 5)
                    elif arm == 'loopkv_v4_champ':
                        rec['loopkv_pre_br'] = round(pre_br, 5)
                        rec['loopkv_fin_br'] = round(dec_br, 5)
                    dst = results_root / ds / arm / f'{idx:04d}.json'
                    tmp = dst.with_suffix(f'.w{worker_id}.tmp')
                    tmp.write_text(json.dumps(rec, ensure_ascii=False))
                    tmp.replace(dst)
            del shs
            done_b += len(chunk)
            if (worker_id == 0 and (done_b % (B_SHORT * 2) < B_SHORT or done_b == len(pending_short))) or done_b == len(pending_short):
                print(
                    f'  [W{worker_id:02d}] v4-batched(B={len(chunk)}) {ds} {done_b}/{len(pending_short)} '
                    f'(batch={time.perf_counter()-t0:.1f}s, elapsed={time.perf_counter()-t_ds:.0f}s)',
                    flush=True,
                )
        eb.close()
        del eb
        torch.cuda.empty_cache()

    # 2. Long-context path (reuses ONE engine & CUDA Graph across all 4 arms per item!)
    done_l = 0
    for it, missing in pending_long:
        idx = it['idx']
        ids = torch.tensor([it['context_ids']], device='cuda', dtype=torch.long)
        tail_ids = list(it.get('tail_ids', []))
        N = ids.shape[1]
        max_gen = int(it['max_gen'])
        until = list(it.get('until', []))
        total_need = N + len(tail_ids) + max_gen + 8
        t0 = time.perf_counter()

        shared = extract_shared_v4j_prefill(packed, ids, **prefill_kw)
        max_slab_br = max(max(_arm_budgets(a, idx, fl_map, lkv_map)) for a in missing)
        eng = HeadA2KVv4JointEngine(
            packed, max_len=total_need, budget_ratio=max_slab_br, prefill_budget_ratio=max_slab_br,
            slab_ratio_cap=min(1.0, max_slab_br + 0.02), compress_interval=32, stats_stride=1,
            omp_threads=omp_threads, **v4_kw,
        )
        use_graph = (len(tail_ids) + max_gen >= 32)

        for arm in missing:
            pre_br, dec_br = _arm_budgets(arm, idx, fl_map, lkv_map)
            t_a = time.perf_counter()
            eng.reset_for_arm(
                budget_ratio=dec_br, prefill_budget_ratio=pre_br,
                compress_interval=32, stats_stride=1, omp_threads=omp_threads, **v4_kw,
            )
            lg = eng.load_from_shared_prefill(shared)
            pre_st = dict(eng.last_stats)
            full_bpt = float(packed.full_bytes_per_tok)
            pre_payload = eng.resident_kv_bytes() / float(full_bpt * N)
            pre_live = 100.0 * eng.avg_live_frac()

            for tid_t in tail_ids:
                tk_t = torch.tensor([[int(tid_t)]], device='cuda', dtype=torch.long)
                lg = eng.decode_step(tk_t, use_graph=use_graph)

            tok = lg[:, -1].argmax(-1, keepdim=True)
            gen = []
            for step in range(max_gen):
                tid = int(tok.item())
                gen.append(tid)
                if tid in eos:
                    break
                if until:
                    txt_chk = tokenizer.decode(gen[-24:], skip_special_tokens=False)
                    if any(u and u in txt_chk for u in until):
                        break
                if step + 1 < max_gen:
                    lg = eng.decode_step(tok, use_graph=use_graph)
                    tok = lg[:, -1].argmax(-1, keepdim=True)

            eng.flush_pending()
            end_payload = eng.resident_kv_bytes() / float(full_bpt * max(1, eng.n))
            end_live = 100.0 * eng.avg_live_frac()
            end_mask = eng.state['mask']
            end_k_slots = int(_POPCOUNT_LUT[end_mask[:, :, 0, :]].sum())
            end_v_slots = int(_POPCOUNT_LUT[end_mask[:, :, 1, :]].sum())
            end_live_n = int((end_mask[:, :, 0, :] != 0).sum())
            end_ex_k = max(0, end_k_slots - end_live_n)
            end_ex_v = max(0, end_v_slots - end_live_n)
            end_k_pct = round(100.0 * end_k_slots / max(1, end_k_slots + end_v_slots), 1)
            end_v_pct = round(100.0 * end_v_slots / max(1, end_k_slots + end_v_slots), 1)
            end_extra_k_pct = round(100.0 * end_ex_k / max(1, end_ex_k + end_ex_v), 1)

            text = tokenizer.decode(gen, skip_special_tokens=True)
            rec = dict(
                idx=idx,
                doc_id=it['doc_id'],
                task=it.get('task', ds),
                subtask=it.get('subtask', ds),
                method=arm,
                mode='unified_v4_zero_branch',
                prompt_tokens=N,
                gen_tokens=len(gen),
                text=text,
                target_pre_br=round(pre_br, 5),
                target_fin_br=round(dec_br, 5),
                actual_pre_payload=round(pre_payload, 5),
                actual_end_payload=round(end_payload, 5),
                prefill_live_pct=round(pre_live, 2),
                end_live_pct=round(end_live, 2),
                pre_k_pct=pre_st['k_pct'],
                pre_v_pct=pre_st['v_pct'],
                end_k_pct=end_k_pct,
                end_v_pct=end_v_pct,
                end_extra_k_pct=end_extra_k_pct,
                anc_k_hist=pre_st['anc_k_hist'],
                anc_v_hist=pre_st['anc_v_hist'],
                anc_diff_pct=pre_st['anc_diff_pct'],
                seconds=round(time.perf_counter() - t_a, 3),
            )
            if arm == 'fl_v4_champ':
                rec['flash_pre_br'] = round(pre_br, 5)
                rec['flash_fin_br'] = round(dec_br, 5)
            elif arm == 'loopkv_v4_champ':
                rec['loopkv_pre_br'] = round(pre_br, 5)
                rec['loopkv_fin_br'] = round(dec_br, 5)

            dst = results_root / ds / arm / f'{idx:04d}.json'
            tmp = dst.with_suffix(f'.w{worker_id}.tmp')
            tmp.write_text(json.dumps(rec, ensure_ascii=False))
            tmp.replace(dst)

        eng.close()
        del eng, shared
        if N >= 4096:
            gc.collect()
            torch.cuda.empty_cache()
        done_l += 1
        if worker_id == 0 or done_l == len(pending_long):
            print(
                f'  [W{worker_id:02d}] v4-long {ds} {done_l}/{len(pending_long)} '
                f'(N={N}, item={time.perf_counter()-t0:.1f}s, elapsed={time.perf_counter()-t_ds:.0f}s)',
                flush=True,
            )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--datasets', type=str, default='gsm8k,math500,mbpp_plus,longbench,ruler16k,ruler32k')
    ap.add_argument('--arms', type=str, default=','.join(DEFAULT_ARMS))
    ap.add_argument('--gpus', type=str, default='0,1,2,3,4,5,6,7')
    ap.add_argument('--wpg_short', type=int, default=1)
    ap.add_argument('--wpg_long', type=int, default=1)
    ap.add_argument('--batch_short', type=int, default=12)
    ap.add_argument('--results_root', type=str, default=str(RESULTS_ROOT))
    # Frozen Unified Zero-Branch Head-A2KV v4 Hyperparameters (SP_G10_C64: Support-Normalized Peak + Harmonic Soft-Min + Voronoi Centroid V)
    ap.add_argument('--k_scale', type=float, default=3.5)
    ap.add_argument('--evict_additive', type=int, default=3)
    ap.add_argument('--evict_c', type=float, default=0.0)
    ap.add_argument('--evict_c2', type=float, default=2.0)
    ap.add_argument('--evict_pk_support_gamma', type=float, default=1.0)
    ap.add_argument('--evict_pk_c', type=float, default=64.0)
    ap.add_argument('--peak_beta', type=float, default=0.15)
    ap.add_argument('--loop_depth_gamma', type=float, default=0.0)
    ap.add_argument('--peak_pool_k', type=int, default=15)
    ap.add_argument('--obs_window', type=int, default=512)
    ap.add_argument('--obs_decay_tau', type=float, default=64.0)
    ap.add_argument('--obs_decay_bg', type=float, default=0.15)
    ap.add_argument('--obs_unit_mean', type=int, default=1)
    ap.add_argument('--obs_pk_pow', type=float, default=0.50)
    ap.add_argument('--sink_tokens', type=int, default=4)
    ap.add_argument('--recent_frac', type=float, default=0.05)
    ap.add_argument('--recent_min', type=int, default=16)
    ap.add_argument('--omp_threads', type=int, default=12)
    # Worker flags
    ap.add_argument('--ds', type=str, default='')
    ap.add_argument('--worker', type=int, default=-1)
    ap.add_argument('--workers', type=int, default=8)
    args = ap.parse_args()

    arms = [x.strip() for x in args.arms.split(',') if x.strip()]
    if args.worker >= 0:
        run_worker(args.ds, arms, args, args.worker, args.workers, args.omp_threads)
        return

    ds_list = [x.strip() for x in args.datasets.split(',') if x.strip()]
    gpu_list = [g.strip() for g in args.gpus.split(',') if g.strip()]
    results_root = Path(args.results_root)
    t_all = time.perf_counter()

    for ds in ds_list:
        t_ds = time.perf_counter()
        is_heavy_vram = ds in ('ruler16k', 'ruler32k', 'longbench', 'longbench_v2', 'ruler16k_full', 'ruler32k_full', 'longbench_v1_full')
        wpg = args.wpg_long if is_heavy_vram else args.wpg_short
        wgpus = [g for g in gpu_list for _ in range(wpg)]
        n_workers = len(wgpus)
        omp_w = max(4, min(args.omp_threads, 128 // max(1, n_workers)))

        print(f'\n>>> [Head-A2KV v4 Unified] Starting {ds} across {n_workers} workers on GPUs {gpu_list} (k_scale={args.k_scale}, evict_c2={args.evict_c2})...', flush=True)
        procs = []
        for w, gid in enumerate(wgpus):
            env = os.environ.copy()
            env['CUDA_VISIBLE_DEVICES'] = gid
            env['OMP_NUM_THREADS'] = str(omp_w)
            env['OMP_WAIT_POLICY'] = 'PASSIVE'
            env['GOMP_SPINCOUNT'] = '0'
            env['OPENBLAS_NUM_THREADS'] = '1'
            env['MKL_NUM_THREADS'] = '1'
            procs.append(subprocess.Popen(
                [
                    sys.executable, __file__,
                    '--ds', ds, '--arms', ','.join(arms),
                    '--results_root', str(results_root),
                    '--batch_short', str(args.batch_short),
                    '--k_scale', str(args.k_scale), '--evict_additive', str(args.evict_additive),
                    '--evict_c', str(args.evict_c), '--evict_c2', str(args.evict_c2),
                    '--evict_pk_support_gamma', str(args.evict_pk_support_gamma), '--evict_pk_c', str(args.evict_pk_c),
                    '--peak_beta', str(args.peak_beta), '--loop_depth_gamma', str(args.loop_depth_gamma),
                    '--peak_pool_k', str(args.peak_pool_k),
                    '--obs_window', str(args.obs_window),
                    '--obs_decay_tau', str(args.obs_decay_tau), '--obs_decay_bg', str(args.obs_decay_bg),
                    '--obs_unit_mean', str(args.obs_unit_mean), '--obs_pk_pow', str(args.obs_pk_pow),
                    '--sink_tokens', str(args.sink_tokens),
                    '--recent_frac', str(args.recent_frac), '--recent_min', str(args.recent_min),
                    '--omp_threads', str(omp_w),
                    '--worker', str(w), '--workers', str(n_workers),
                ],
                env=env,
            ))
        codes = [p.wait() for p in procs]
        if any(codes):
            raise RuntimeError(f'Head-A2KV v4 worker failed on {ds}: {codes}')

        items = load_any_dataset(ds)
        if ds == 'mbpp_plus':
            for arm in arms:
                score_mbpp_records_inplace(results_root / ds / arm, items, workers=16)

        print(f'=== {ds.upper()} COMPLETED ({time.perf_counter()-t_ds:.1f}s) ===', flush=True)
        for arm in arms:
            mdir = results_root / ds / arm
            recs = {int(p.stem): json.loads(p.read_text()) for p in sorted(mdir.glob('*.json'))}
            if not recs:
                continue
            sc = score_any_dataset(ds, items, recs)
            ep = float(np.mean([r['actual_end_payload'] for r in recs.values()]))
            lv = float(np.mean([r['end_live_pct'] for r in recs.values()]))
            kp = float(np.mean([r['end_k_pct'] for r in recs.values()]))
            print(
                f'  {arm:18s} | {sc["done"]}/{sc["total"]} | score={sc["score"]:6.2f} '
                f'| end_pld={ep:.4f} | K:V={kp:.1f}%:{100-kp:.1f}% | live={lv:.1f}%',
                flush=True,
            )

    # Print Grand Orig-6 Summary if all 6 Orig datasets are present
    if set(ORIG_DATASETS).issubset(set(ds_list)) and results_root == RESULTS_ROOT:
        print(f'\n================ GRAND OURO-1.4B ORIG-6 UNIFIED V4 SUMMARY ({time.perf_counter()-t_all:.1f}s) ================', flush=True)
        summary_out = {'config': frozen_v4_kwargs(args), 'arms': {}}
        for arm in arms:
            scores, plds, kpcts, lives = [], [], [], []
            per_ds = {}
            for ds in ('gsm8k', 'math500', 'mbpp_plus', 'ruler16k', 'ruler32k', 'longbench'):
                items = load_orig_dataset(ds)
                mdir = results_root / ds / arm
                recs = {int(p.stem): json.loads(p.read_text()) for p in sorted(mdir.glob('*.json'))}
                sc = score_orig_records(ds, items, recs)
                ep = float(np.mean([r['actual_end_payload'] for r in recs.values()]))
                kp = float(np.mean([r['end_k_pct'] for r in recs.values()]))
                lv = float(np.mean([r['end_live_pct'] for r in recs.values()]))
                scores.append(sc['score']); plds.append(ep); kpcts.append(kp); lives.append(lv)
                per_ds[ds] = dict(score=round(sc['score'], 2), end_pld=round(ep, 4), k_pct=round(kp, 1), live_pct=round(lv, 1))
            avg_s = float(np.mean(scores))
            summary_out['arms'][arm] = dict(orig6_avg=round(avg_s, 2), avg_pld=round(float(np.mean(plds)), 4), avg_k_pct=round(float(np.mean(kpcts)), 1), datasets=per_ds)
            print(f'  {arm:18s} | ORIG-6 AVG = {avg_s:6.2f} | avg_pld={np.mean(plds):.4f} | avg K:V={np.mean(kpcts):.1f}%:{100-np.mean(kpcts):.1f}% | avg_live={np.mean(lives):.1f}%', flush=True)
        (HERE / 'V4_ORIG6_PRODUCTION_SUMMARY.json').write_text(json.dumps(summary_out, indent=2) + '\n')


if __name__ == '__main__':
    main()
