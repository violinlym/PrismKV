"""Multi-Batch Production Serving Benchmark for Unified Zero-Branch Pure-BF16 Head-A2KV v4 on Single A100-40GB.

Apples-to-apples native sm_80 BF16 CUDA + Fused Packed Backbone + CUDA Graph comparison:
  - Baseline : FullKVOuroFastEngine (100% BF16 KV, CUDA Graph, Split-K Flash-Decoding)
  - Ours (v4): HeadA2KVv4ServingEngine (B >= 1 concurrent requests, REAL zero-branch Head-A2KV v4
               On-Manifold K + Voronoi Weighted Centroid V + Exp32 Recency routing on REAL RULER-16K/32K/LBv2 prompts!)
               swept across 50% (2x), 75% (4x), 85% (6.7x), 90% (10x), 95% (20x)!

Outputs:
  - Max concurrency B_max on single A100-40GB (and multiplier vs Full KV)
  - Peak decode throughput (tok/s) & speedup vs Full KV
  - Single-request (B=1) and peak-batch TPOT (ms/tok)
  - Exact resident KV MB, routing metadata MB, peak GPU MB, avg_live_pct, and K:V asymmetric budget split!
"""
import argparse
import csv
import gc
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM

HERE = Path(__file__).resolve().parent
SYS_DIR = HERE.parent
sys.path.insert(0, str(SYS_DIR))
sys.path.insert(0, str(HERE))

from a2kv_backbone import HEAD_DIM, NUM_HEADS, NUM_LAYERS, NUM_LOOPS, PackedOuroBackbone, fused_rmsnorm
from a2kv_bf16_cuda_ops import recommend_bf16_splits
from a2kv_centroid_ops import build_anchored_head_routes_cpu_omp
from a2kv_extreme_engine import FullKVOuroFastEngine
from a2kv_head_cuda_ops import cuda_bf16_head_append_route, cuda_bf16_head_decode_attn
from a2kv_kernels import DecodeWorkspace
from a2kv_v4_k0_ops import HeadA2KVv4JointEngine, VEC_BYTES, extract_shared_v4j_prefill
from bench_v3_serving import HeadA2KVv3ServingEngine, bench_full_kv, cleanup, find_max_batch_and_sweep, stamp
from datasets import MODEL_DIR, load_dataset as load_orig_dataset
from extended_datasets import load_extended_dataset

_POPCOUNT_LUT = np.array([bin(i).count('1') for i in range(16)], dtype=np.int64)

# ZERO-BRANCH Head-A2KV v4 tiers — ONLY the single budget_ratio changes! Zero branch / tau tuning!
V4_TIERS = {
    'v4_50':  0.500,
    'v4_75':  0.250,
    'v4_80':  0.200,
    'v4_825': 0.175,
    'v4_85':  0.150,
    'v4_875': 0.125,
    'v4_90':  0.100,
    'v4_95':  0.050,
}


@torch.inference_mode()
def prepare_real_v4_profile_from_shared(packed: PackedOuroBackbone, sh: dict, prefill_ms: float, br: float, omp_threads: int) -> dict:
    """Run REAL frozen zero-branch Head-A2KV v4 (SP_G10_C64) solver from 1x shared prefill to get authentic routing & K>V split."""
    N = int(sh['N'])
    t0 = stamp()
    eng1 = HeadA2KVv4JointEngine(
        packed, max_len=N + 128, budget_ratio=br, slab_ratio_cap=0.05,
        k_weight_mode='mass', k_scale_mode='head_norm', k_scale=3.5,
        k_centroid=False, v_centroid=True, restrict_23=False,
        allow_evict=True, evict_additive=3, evict_c=0.0, evict_c2=2.0,
        evict_pk_support_gamma=1.0, evict_pk_c=64.0,
        peak_beta=0.15, peak_pool_k=15, sink_tokens=4, recent_frac=0.05, recent_min=16,
        compress_interval=32, stats_stride=4, omp_threads=omp_threads,
    )
    scale_lhk = eng1._build_scales(sh['norm2'], sh['q2_lr'], sh['resv2_lr'])
    avail = np.full((NUM_LAYERS, NUM_HEADS, 2, N), 15, dtype=np.uint8)
    eligible = np.ones((NUM_LAYERS, NUM_HEADS, N), dtype=np.uint8)
    chosen, anchor_lhk, peak_lh, _, _ = eng1._solve(
        sh['d6'], scale_lhk, sh['cov_lr'], sh['cov2_lr'], sh['peak_lr'],
        float(sh['cov_queries']), eligible, avail, None, budget_ratio_override=br,
    )
    t1 = stamp()
    k_slots = int(_POPCOUNT_LUT[chosen[:, :, 0, :]].sum())
    v_slots = int(_POPCOUNT_LUT[chosen[:, :, 1, :]].sum())
    k_pct = round(100.0 * k_slots / max(1, k_slots + v_slots), 1)
    eng1.close()
    del eng1
    cleanup()
    return dict(
        chosen=chosen, anchor=anchor_lhk, d6=sh['d6'], peak_lh=peak_lh,
        k_pct=k_pct, prefill_compress_ms_1=prefill_ms + (t1 - t0) * 1e3,
    )


class HeadA2KVv4ServingEngine(HeadA2KVv3ServingEngine):
    """Exact steady-state multi-batch CUDA-Graph serving engine for Head-A2KV v4.

    Tightens `cap_live` to `max_nl + compress_interval + 4` (exact steady-state window since
    periodic compression compacts every `compress_interval=32` decode steps), eliminating
    redundant decode-length padding in routing/stats tables for maximum A100-40GB concurrency!
    """

    def __init__(self, packed, batch_size, N, decode_steps, budget_ratio, chosen_1, anchor_1, d6_1, peak_lh_1,
                 compress_interval=32, stats_stride=4, omp_threads=16):
        # Exact OOB-safe steady-state padding window across decode_steps // compress_interval compaction cycles
        n_cyc = max(1, int(decode_steps) // max(1, int(compress_interval)))
        live_frac_ub = min(1.0, float((chosen_1[:, :, 0, :] != 0).mean()) + 0.05)
        steady_pad = min(int(decode_steps), int(compress_interval) + n_cyc * max(1, int(math.ceil(compress_interval * live_frac_ub))) + 6)
        super().__init__(
            packed, batch_size=batch_size, N=N, decode_steps=steady_pad, budget_ratio=budget_ratio,
            chosen_1=chosen_1, anchor_1=anchor_1, d6_1=d6_1, peak_lh_1=peak_lh_1,
            compress_interval=compress_interval, stats_stride=stats_stride, omp_threads=omp_threads,
        )
        self.decode_steps = int(decode_steps)


@torch.inference_mode()
def bench_v4_serving_batch(packed: PackedOuroBackbone, N: int, B: int, decode_steps: int, br: float, prof: dict, omp_threads: int) -> dict:
    cleanup()
    eng = HeadA2KVv4ServingEngine(
        packed, batch_size=B, N=N, decode_steps=decode_steps, budget_ratio=br,
        chosen_1=prof['chosen'], anchor_1=prof['anchor'], d6_1=prof['d6'], peak_lh_1=prof['peak_lh'],
        compress_interval=32, stats_stride=4, omp_threads=omp_threads,
    )
    eng.capture_decode_graph()
    tok = torch.ones((B, 1), device=packed.lm_head_w.device, dtype=torch.long)
    for _ in range(3):
        lg = eng.decode_step(tok)
        tok = lg[:, -1].argmax(-1, keepdim=True)
    t1 = stamp()
    for _ in range(decode_steps):
        lg = eng.decode_step(tok)
        tok = lg[:, -1].argmax(-1, keepdim=True)
    t2 = stamp()
    dec_s = t2 - t1
    res = dict(
        status='OK',
        prefill_ms=round(prof['prefill_compress_ms_1'] * B, 1),
        tpot_ms=round(dec_s * 1e3 / decode_steps, 3),
        decode_tok_s=round((B * decode_steps) / dec_s, 2),
        kv_mb=round(eng.resident_kv_bytes() / 1e6, 1),
        meta_mb=round(eng.gpu_metadata_bytes() / 1e6, 1),
        peak_mb=round(torch.cuda.max_memory_allocated() / 1e6, 1),
        avg_live_pct=round(eng.avg_live_pct_val, 2),
        k_pct=prof['k_pct'],
    )
    eng.close()
    del eng
    cleanup()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--contexts', type=str, default='4096,8192,16384,32768,65536')
    ap.add_argument('--tiers', type=str, default='v4_50,v4_75,v4_85,v4_90,v4_95')
    ap.add_argument('--decode_steps', type=int, default=95)
    ap.add_argument('--omp_threads', type=int, default=16)
    args = ap.parse_args()

    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_DIR, trust_remote_code=True, local_files_only=True,
        dtype=torch.bfloat16, attn_implementation='sdpa',
    ).cuda().eval()
    packed = PackedOuroBackbone(model, free_unpacked=True)

    r16 = load_orig_dataset('ruler16k')
    r32 = load_orig_dataset('ruler32k')
    lb2 = load_extended_dataset('longbench_v2', lb2_mode='direct_tail')
    p16 = next(x['context_ids'] for x in r16 if x['subtask'] == 'niah_single_1')
    p32 = next(x['context_ids'] for x in r32 if x['subtask'] == 'niah_single_1')
    p64 = max(lb2, key=lambda x: len(x['context_ids']))['context_ids']
    ctx_prompts = {
        4096:  p16[:4096],
        8192:  p16[:8192],
        16384: p16[:16384] if len(p16) >= 16384 else p32[:16384],
        32768: p32[:32768] if len(p32) >= 32768 else p64[:32768],
        65536: p64[:65000],
    }

    ctx_list = [int(x.strip()) for x in args.contexts.split(',') if x.strip()]
    tier_list = [x.strip() for x in args.tiers.split(',') if x.strip()]
    json_path = HERE / 'V4_SERVING_BENCHMARK.json'
    csv_path = HERE / 'V4_SERVING_BENCHMARK.csv'
    all_rows = []
    summary = {}

    for ctx in ctx_list:
        ids = torch.tensor([ctx_prompts[ctx]], device='cuda', dtype=torch.long)
        N = ids.shape[1]
        print(f'\n================ Head-A2KV v4 Serving: Context N={N} (target {ctx}) ================', flush=True)
        summary[str(ctx)] = {}

        if ctx <= 32768:
            f_rows = find_max_batch_and_sweep(lambda b: bench_full_kv(packed, ids, b, args.decode_steps), [1, 2, 4, 6, 8, 12, 16, 24])
        else:
            f_rows = []

        if f_rows:
            b1_f = f_rows[0][1]
            best_f_b, best_f = max(f_rows, key=lambda x: x[1]['decode_tok_s'])
            max_f_b = f_rows[-1][0]
            summary[str(ctx)]['full_kv'] = dict(b_max=max_f_b, best_b=best_f_b, **best_f, b1_tpot_ms=b1_f['tpot_ms'])
            for b, r in f_rows:
                all_rows.append(dict(context=ctx, N=N, method='Full_KV', batch=b, k_pct=50.0, **r))
            print(f'  Full_KV | B_max={max_f_b:2d} | peak={best_f["decode_tok_s"]:6.1f} tok/s (B={best_f_b:2d}, TPOT={best_f["tpot_ms"]:5.1f}ms) | B1_TPOT={b1_f["tpot_ms"]:5.1f}ms', flush=True)
        else:
            max_f_b, best_f = 0, None
            summary[str(ctx)]['full_kv'] = dict(b_max=0, status='OOM')
            print(f'  Full_KV | B=1 OOM (> 40 GiB A100)!', flush=True)

        t_sh0 = stamp()
        sh_ctx = extract_shared_v4j_prefill(
            packed, ids, obs_window=512, omp_threads=args.omp_threads,
            compute_qproj=False, obs_decay_tau=64.0, obs_decay_bg=0.15,
            obs_unit_mean=True, obs_pk_pow=0.50,
        )
        prefill_ms_ctx = (stamp() - t_sh0) * 1e3
        sh_ctx['kv_src'] = None
        cleanup()

        for tier in tier_list:
            br = V4_TIERS[tier]
            prof = prepare_real_v4_profile_from_shared(packed, sh_ctx, prefill_ms_ctx, br, args.omp_threads)
            v_rows = find_max_batch_and_sweep(
                lambda b, _br=br, _p=prof: bench_v4_serving_batch(packed, N, b, args.decode_steps, _br, _p, args.omp_threads),
                [1, 2, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 160, 192],
            )
            if not v_rows:
                print(f'  {tier:8s} | OOM at B=1', flush=True)
                continue
            b1_v = v_rows[0][1]
            best_v_b, best_v = max(v_rows, key=lambda x: x[1]['decode_tok_s'])
            max_v_b = v_rows[-1][0]
            conc_x = (max_v_b / max_f_b) if max_f_b > 0 else float('inf')
            tput_x = (best_v['decode_tok_s'] / best_f['decode_tok_s']) if best_f else float('inf')
            b1_x = (summary[str(ctx)]['full_kv']['b1_tpot_ms'] / b1_v['tpot_ms']) if best_f else float('inf')
            summary[str(ctx)][tier] = dict(
                b_max=max_v_b, best_b=best_v_b,
                conc_mult=round(conc_x, 2) if math.isfinite(conc_x) else None,
                tput_speedup=round(tput_x, 2) if math.isfinite(tput_x) else None,
                b1_speedup=round(b1_x, 2) if math.isfinite(b1_x) else None,
                b1_tpot_ms=b1_v['tpot_ms'], **best_v,
            )
            for b, r in v_rows:
                all_rows.append(dict(context=ctx, N=N, method=tier, batch=b, **r))
            cx_s = f'{conc_x:4.1f}x' if math.isfinite(conc_x) else ' inf '
            tx_s = f'{tput_x:4.2f}x' if math.isfinite(tput_x) else ' inf '
            print(
                f'  {tier:8s} | B_max={max_v_b:2d} ({cx_s}) | peak={best_v["decode_tok_s"]:6.1f} tok/s ({tx_s}, B={best_v_b:2d}, TPOT={best_v["tpot_ms"]:5.1f}ms) | '
                f'B1={b1_v["tpot_ms"]:5.1f}ms | K={best_v["k_pct"]:4.1f}% | live={best_v["avg_live_pct"]:4.1f}% | KV={best_v["kv_mb"]:6.1f}MB meta={best_v["meta_mb"]:5.1f}MB',
                flush=True,
            )
            del prof
            cleanup()
            json_path.write_text(json.dumps(summary, indent=2) + '\n')

        del sh_ctx
        cleanup()

    if all_rows:
        with open(csv_path, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
            w.writeheader()
            w.writerows(all_rows)
    json_path.write_text(json.dumps(summary, indent=2) + '\n')
    print(f'\nSaved -> {csv_path}\nSaved -> {json_path}')


if __name__ == '__main__':
    main()
