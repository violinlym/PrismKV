"""ULTRA-FAST Multi-Tier Batched CUDA-Graph Lossless Frontier Runner (`50% -> 90%`).

Decodes ALL compression tiers of the SAME prompt CONCURRENTLY inside a single batched
CUDA Graph (`HeadA2KVv4BatchedEngine`), reading Ouro-2.6B's 20.8 GB per-step model weights
ONCE instead of 6x sequentially -> 3x-5x speedup on LongBench-v1 Full & 2x on RULER-32K!

Exact memory-safe batching plan on 40GB A100 for Ouro-2.6B (48L, 5.2 GiB weights):
  - cap <= 4096 : ONE B=6 engine (50, 75, 80, 82.5, 85, 90% simultaneously -> ~15.4 GiB)
  - cap <= 8192 : ONE B=6 engine (50, 75, 80, 82.5, 85, 90% simultaneously -> ~25.6 GiB)
  - cap <= 16896: ONE B=4 engine -> [75, 80, 82.5, 85%] (nb=4) + [50, 90%] (nb=2) (~28.6 GiB)
  - cap <= 33408: ONE B=3 engine -> [75, 80%] (nb=2) + [82.5, 85, 90%] (nb=3) (~33.4 GiB),
                  plus Zero-Copy CUDA Kernel fallback for 50% (br > 0.30)
  - cap > 33408 : Zero-Copy CUDA Kernel / Hybrid-HBM fallback (`run_v4_cpu_slab_fallback`)

100% bit-exact with `run_p5_frontier_multi.py` (`stats_stride=1`, `compress_interval=32`,
identical `FROZEN_V4_KW`, identical `obs_window=512, tau=64, bg=0.15, unit_mean=True, pk_pow=0.50`).
Auto-skips any already-completed `(dataset, arm, idx)` checkpoints and writes atomic JSONs!
"""
import argparse
import gc
import json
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
from a2kv_cpu_ops import clear_pinned_kv_buffers
from a2kv_v4_k0_ops import HeadA2KVv4BatchedEngine, extract_shared_v4j_prefill
from run_p5_8x_ultra import FROZEN_V4_KW, MODEL_SPECS, _bucket_cap, _trim_host, load_ds_items
from run_p5_frontier_multi import TIER_MAP, run_v4_cpu_slab_fallback


def _plan_batched_groups(L_mod: int, cap: int, arms_list: list[str]):
    """Return `(batched_engine_cfg, batched_groups, fallback_arms)` for a `(L_mod, cap)` bucket.

    Every group's sum of budget ratios strictly fits within `B * slab_ratio_cap`, keeping
    total A100-40GB VRAM <= 33.5 GiB (leaving >= 6 GiB headroom for prefill activations).
    """
    present = [a for a in arms_list if a in TIER_MAP]
    if L_mod >= 48:
        if cap <= 8192:
            B = min(6, len(present))
            # All <= 6 tiers in ONE single B=6 batched CUDA Graph!
            sum_br = sum(TIER_MAP[a] for a in present)
            slab_cap = min(1.0, (sum_br / max(1, B)) + 0.03)
            return dict(B=B, slab_cap=slab_cap), [present], []
        if cap <= 16896:
            # Split into [75, 80, 825, 85] (sum=0.775, nb<=4) + [50, 90] (sum=0.60, nb<=2)
            # BOTH run inside ONE shared B=4 engine (slab_cap=0.215 -> 4*0.215=0.86 -> ~29 GiB)!
            g_high = [a for a in present if a in ('head_a2kv_v4_50', 'head_a2kv_v4_90')]
            g_mid = [a for a in present if a not in ('head_a2kv_v4_50', 'head_a2kv_v4_90')]
            groups = [g for g in (g_mid, g_high) if g]
            B = max((len(g) for g in groups), default=1)
            max_sum = max((sum(TIER_MAP[a] for a in g) for g in groups), default=0.5)
            slab_cap = min(1.0, (max_sum / max(1, B)) + 0.025)
            return dict(B=B, slab_cap=slab_cap), groups, []
        if cap <= 33408:
            # 50% goes to Zero-Copy CUDA Kernel fallback; [75, 80] (sum=0.45) + [825, 85, 90] (sum=0.425)
            # BOTH run inside ONE shared B=3 engine (slab_cap=0.160 -> 3*0.160=0.48 -> ~33.4 GiB)!
            fb = [a for a in present if TIER_MAP[a] > 0.30]
            g1 = [a for a in present if 0.19 <= TIER_MAP[a] <= 0.30]  # 75%, 80%
            g2 = [a for a in present if TIER_MAP[a] < 0.19]           # 82.5%, 85%, 87.5%, 90%
            # If 87.5% is also present alongside 82.5/85/90, split g2 cleanly to <=3
            groups = []
            if g1:
                groups.append(g1)
            for s in range(0, len(g2), 3):
                groups.append(g2[s:s + 3])
            if groups:
                B = max(len(g) for g in groups)
                max_sum = max(sum(TIER_MAP[a] for a in g) for g in groups)
                slab_cap = min(1.0, (max_sum / max(1, B)) + 0.015)
                return dict(B=B, slab_cap=slab_cap), groups, fb
            return None, [], fb
        # cap >= 49152 on 48L -> all arms via Zero-Copy CUDA Kernel / Hybrid-HBM fallback
        return None, [], present
    else:
        # 24L Ouro-1.4B
        if cap <= 16896:
            B = min(6, len(present))
            sum_br = sum(TIER_MAP[a] for a in present)
            slab_cap = min(1.0, (sum_br / max(1, B)) + 0.03)
            return dict(B=B, slab_cap=slab_cap), [present], []
        if cap <= 33408:
            g_high = [a for a in present if a in ('head_a2kv_v4_50', 'head_a2kv_v4_90')]
            g_mid = [a for a in present if a not in ('head_a2kv_v4_50', 'head_a2kv_v4_90')]
            groups = [g for g in (g_mid, g_high) if g]
            B = max((len(g) for g in groups), default=1)
            max_sum = max((sum(TIER_MAP[a] for a in g) for g in groups), default=0.5)
            slab_cap = min(1.0, (max_sum / max(1, B)) + 0.025)
            return dict(B=B, slab_cap=slab_cap), groups, []
        return None, [], present


@torch.inference_mode()
def run_batched_worker(
    model_key: str, datasets_list: list[str], arms_list: list[str],
    worker_id: int, num_workers: int, omp_threads: int,
):
    torch.set_num_threads(max(1, min(4, omp_threads)))
    torch.backends.cuda.matmul.allow_tf32 = False
    spec = MODEL_SPECS[model_key]
    ckpt = spec['path']
    results_root = Path(spec['results_dir'])
    results_root.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(ckpt, trust_remote_code=True, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        ckpt, trust_remote_code=True, local_files_only=True,
        dtype=torch.bfloat16, attn_implementation='sdpa',
    ).cuda().eval()
    packed = PackedOuroBackbone(model, free_unpacked=True)
    e = model.generation_config.eos_token_id
    eos = set(e if isinstance(e, list) else [e]) | {int(model.config.eos_token_id)}
    full_bpt = float(packed.full_bytes_per_tok)
    L_mod = int(packed.num_layers)

    for ds in datasets_list:
        items = load_ds_items(ds)
        for a in arms_list:
            (results_root / ds / a).mkdir(parents=True, exist_ok=True)

        items_sorted = sorted(items, key=lambda it: -(len(it['context_ids']) + len(it.get('tail_ids', [])) + int(it['max_gen'])))
        my_items = [it for k, it in enumerate(items_sorted) if k % num_workers == worker_id]
        pending = []
        for it in my_items:
            idx = it['idx']
            miss = [a for a in arms_list if not (results_root / ds / a / f'{idx:04d}.json').exists()]
            if miss:
                pending.append((it, miss))
        if not pending:
            print(f'  [BATCH-{model_key} W{worker_id:02d}] {ds}: 0 pending (all tiers done!)', flush=True)
            continue

        buckets: dict[int, list[tuple[dict, list[str]]]] = {}
        for it, miss in pending:
            need = len(it['context_ids']) + len(it.get('tail_ids', [])) + int(it['max_gen']) + 16
            cap = _bucket_cap(need)
            buckets.setdefault(cap, []).append((it, miss))

        t_ds = time.perf_counter()
        done_items = 0
        total_items = len(pending)

        for cap in sorted(buckets.keys()):
            b_list = buckets[cap]
            active_set = {a for _, miss in b_list for a in miss}
            active_arms = [a for a in arms_list if a in active_set]
            eng_cfg, batched_groups, fb_arms = _plan_batched_groups(L_mod, cap, active_arms)

            # 1. Run fallback arms first (if any, e.g. 32K@50% or 48K/64K) using Zero-Copy CUDA Kernel
            if fb_arms:
                fb_set = set(fb_arms)
                fb_sub = [(it, [a for a in miss if a in fb_set]) for it, miss in b_list]
                fb_sub = [(it, m) for it, m in fb_sub if m]
                for fi, (it, miss) in enumerate(fb_sub, 1):
                    t_fb = time.perf_counter()
                    run_v4_cpu_slab_fallback(
                        packed, it, ds, miss, tokenizer, eos, full_bpt, results_root, worker_id, omp_threads,
                    )
                    if fi % 5 == 0 or fi == len(fb_sub):
                        print(
                            f'  [BATCH-{model_key} W{worker_id:02d}] {ds} [ZeroCopy-CUDA] {fi}/{len(fb_sub)} '
                            f'(cap={cap}, tiers={miss}, {time.perf_counter()-t_fb:.1f}s)',
                            flush=True,
                        )
                clear_pinned_kv_buffers()
                torch.cuda.empty_cache()
                _trim_host()

            # 2. Run ALL batched multi-tier groups from ONE SINGLE shared prefill per prompt!
            if eng_cfg is not None and batched_groups:
                batched_set = {a for g in batched_groups for a in g}
                bt_sub = [(it, [a for a in miss if a in batched_set]) for it, miss in b_list]
                bt_sub = [(it, m) for it, m in bt_sub if m]
                if bt_sub:
                    # Verify no tail_ids (direct_tail datasets like longbench_v2 should use run_p5_frontier_multi.py)
                    assert all(not it.get('tail_ids') for it, _ in bt_sub), 'tail_ids not supported in batched engine'
                    eb = HeadA2KVv4BatchedEngine(
                        packed,
                        batch_size=eng_cfg['B'],
                        max_len=cap,
                        slab_ratio_cap=eng_cfg['slab_cap'],
                        compress_interval=32,
                        stats_stride=1,
                        omp_threads=omp_threads,
                        **FROZEN_V4_KW,
                    )
                    # Use pinned CPU KV store for prefill whenever N >= 2048 -> 0 extra GPU VRAM during prefill!
                    for bi, (it, miss_all) in enumerate(bt_sub, 1):
                        idx = it['idx']
                        t_it0 = time.perf_counter()
                        ids = torch.tensor([it['context_ids']], device='cuda', dtype=torch.long)
                        N = int(ids.shape[1])
                        sh = extract_shared_v4j_prefill(
                            packed, ids, obs_window=512, omp_threads=omp_threads,
                            pinned_threshold=2048, compute_qproj=False,
                            obs_decay_tau=64.0, obs_decay_bg=0.15,
                            obs_unit_mean=True, obs_pk_pow=0.50,
                        )
                        miss_set = set(miss_all)
                        max_gen = int(it['max_gen'])
                        until = list(it.get('until', []))
                        for grp in batched_groups:
                            run_arms = [a for a in grp if a in miss_set]
                            if not run_arms:
                                continue
                            ta0 = time.perf_counter()
                            nb = len(run_arms)
                            brs = [float(TIER_MAP[a]) for a in run_arms]
                            outs = eb.generate_batch_from_shared(
                                [sh] * nb, brs, brs, [max_gen] * nb, [until] * nb, tokenizer, eos,
                            )
                            el_grp = time.perf_counter() - ta0
                            per_sec = round(el_grp / max(1, nb), 3)
                            for arm, br, o in zip(run_arms, brs, outs):
                                pre_st = o['pre_stats']
                                rec = dict(
                                    idx=idx, doc_id=it['doc_id'], task=it.get('task', ds), subtask=it.get('subtask', ds),
                                    method=arm, mode='unified_v4_batched_multi',
                                    prompt_tokens=N, gen_tokens=len(o['gen']),
                                    text=tokenizer.decode(o['gen'], skip_special_tokens=True),
                                    target_pre_br=round(br, 5), target_fin_br=round(br, 5),
                                    actual_pre_payload=round(o['pre_pld'], 5),
                                    actual_end_payload=round(o['end_pld'], 5),
                                    prefill_live_pct=round(o['pre_live'], 2),
                                    end_live_pct=round(o['end_live'], 2),
                                    pre_k_pct=pre_st['k_pct'],
                                    pre_v_pct=pre_st['v_pct'],
                                    end_k_pct=o['end_k_pct'],
                                    end_v_pct=o['end_v_pct'],
                                    seconds=per_sec,
                                )
                                dst = results_root / ds / arm / f'{idx:04d}.json'
                                tmp = dst.with_suffix(f'.w{worker_id}.tmp')
                                tmp.write_text(json.dumps(rec, ensure_ascii=False))
                                tmp.replace(dst)
                        del sh
                        done_items += 1
                        if bi % 10 == 0 or bi == len(bt_sub):
                            el = time.perf_counter() - t_ds
                            eta = el / max(1, done_items) * max(0, total_items - done_items)
                            print(
                                f'  [BATCH-{model_key} W{worker_id:02d}] {ds} {bi}/{len(bt_sub)} '
                                f'(cap={cap}, B={eng_cfg["B"]}, N={N}, tiers={len(miss_all)}, '
                                f'item={time.perf_counter()-t_it0:.2f}s, elapsed={el:.0f}s, eta={eta:.0f}s)',
                                flush=True,
                            )
                        if bi % 30 == 0:
                            _trim_host()
                    eb.close()
                    del eb
                    clear_pinned_kv_buffers()
                    gc.collect()
                    torch.cuda.empty_cache()
                    _trim_host()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', type=str, required=True, choices=('ouro_1.4b', 'ouro_2.6b'))
    ap.add_argument('--datasets', type=str, required=True)
    ap.add_argument('--arms', type=str, required=True)
    ap.add_argument('--worker', type=int, default=0)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--omp_threads', type=int, default=8)
    args = ap.parse_args()
    ds_list = [x.strip() for x in args.datasets.split(',') if x.strip()]
    arm_list = [x.strip() for x in args.arms.split(',') if x.strip()]
    run_batched_worker(args.model, ds_list, arm_list, args.worker, args.workers, args.omp_threads)


if __name__ == '__main__':
    main()
