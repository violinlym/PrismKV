"""Parity Verification & End-to-End TTFT Benchmark for Pure-GPU CUDA PrismKV v4 Solver.

Compares on REAL RULER-16K/32K prompts (Ouro-1.4B, frozen SP_G10_C64):
  1. Exact numerical parity vs CPU OpenMP `HeadA2KVv4JointEngine`:
       - Per-head anchors `anchor_lhk`
       - Global dual masks `chosen [L, H, 2, N]`
       - K:V budget split, live fraction, total resident slots
       - Materialized BF16 K/V tensors (via `route_k/v` -> `kv_vec_slab`)
  2. Single-A100-40GB TTFT Prefill + Compression latency breakdown across 4K, 8K, 16K, 32K:
       - Baseline Full KV Prefill (pure SDPA forward, zero compression)
       - Legacy CPU OpenMP PrismKV v4 solver (D2H + CPU d6 + CPU convex-hull + CPU materialize + H2D)
       - Pure-GPU CUDA PrismKV v4 solver (ZERO D2H/H2D, 4-pass IEEE-754 Radix dual, fused GPU materialize)
"""
import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

HERE = Path(__file__).resolve().parent
SYS_DIR = HERE.parent
sys.path.insert(0, str(SYS_DIR))
sys.path.insert(0, str(HERE))

from a2kv_backbone import HEAD_DIM, NUM_HEADS, NUM_LAYERS, NUM_LOOPS, PackedOuroBackbone, fused_rmsnorm
from a2kv_engine import _apply_rope
from a2kv_v4_k0_ops import HeadA2KVv4JointEngine, extract_shared_v4j_prefill
from datasets import MODEL_DIR, load_dataset as load_orig_dataset
from prismkv_gpu_solver import PrismKVGPUSolverWorkspace, prefill_and_compress_v4_gpu


def stamp():
    torch.cuda.synchronize()
    return time.perf_counter()


def cleanup():
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()


@torch.inference_mode()
def bench_pure_full_prefill(packed: PackedOuroBackbone, input_ids: torch.Tensor) -> float:
    """Measure pure B=1 Full KV prefill (same PackedOuroBackbone + SDPA, zero compression overhead)."""
    B, N = input_ids.shape
    device = input_ids.device
    L = int(getattr(packed, 'num_layers', NUM_LAYERS))
    t0 = stamp()
    pos_ids = torch.arange(N, device=device).unsqueeze(0)
    hidden = packed.embed_tokens(input_ids)
    cos, sin = packed.rotary_emb(hidden, pos_ids)
    kv_keep = []
    for r in range(NUM_LOOPS):
        for l in range(L):
            q, k, v = packed.prefill_qkv(l, hidden)
            q, k = _apply_rope(q, k, cos, sin)
            o = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).contiguous()
            del q
            hidden = packed.prefill_post_attn(l, hidden, o)
            del o
            kv_keep.append((k, v))
        fused_rmsnorm(hidden, packed.final_norm_w, packed.eps, out=hidden)
    logits = torch.matmul(hidden[:, -1:, :], packed.lm_head_w.t())
    t1 = stamp()
    del kv_keep, hidden, cos, sin, logits
    cleanup()
    return (t1 - t0) * 1e3


@torch.inference_mode()
def verify_parity(packed: PackedOuroBackbone, ids: torch.Tensor, br_list=(0.50, 0.25, 0.175), omp_threads=16) -> dict:
    N = int(ids.shape[1])
    print(f'\n=== 1. Numerical Parity Verification (N={N}, frozen SP_G10_C64) ===', flush=True)
    t_cpu_pre0 = stamp()
    sh_cpu = extract_shared_v4j_prefill(
        packed, ids, obs_window=512, omp_threads=omp_threads,
        compute_qproj=False, obs_decay_tau=64.0, obs_decay_bg=0.15,
        obs_unit_mean=True, obs_pk_pow=0.50,
    )
    cpu_extract_ms = (stamp() - t_cpu_pre0) * 1e3

    parity_out = {}
    for br in br_list:
        t_c0 = stamp()
        eng = HeadA2KVv4JointEngine(
            packed, max_len=N + 64, budget_ratio=br, slab_ratio_cap=0.05,
            k_weight_mode='mass', k_scale_mode='head_norm', k_scale=3.5,
            k_centroid=False, v_centroid=True, restrict_23=False,
            allow_evict=True, evict_additive=3, evict_c=0.0, evict_c2=2.0,
            evict_pk_support_gamma=1.0, evict_pk_c=64.0,
            peak_beta=0.15, peak_pool_k=15, sink_tokens=4, recent_frac=0.05, recent_min=16,
            compress_interval=32, stats_stride=4, omp_threads=omp_threads,
        )
        eng.load_from_shared_prefill(sh_cpu)
        cpu_load_ms = (stamp() - t_c0) * 1e3
        cpu_chosen = eng.state['mask'].copy()
        cpu_anc = eng.state['anchor_lhk'].copy()
        cpu_nls = eng.state['nls'].copy()
        cpu_rk = eng.route_k[:, :, 0, :, :int(cpu_nls.max())].cpu().numpy()
        cpu_rv = eng.route_v[:, :, 0, :, :int(cpu_nls.max())].cpu().numpy()
        cpu_slab = eng._kv_vec_slab[:eng.vec_pool.used].cpu()
        cpu_stats = dict(eng.last_stats)
        eng.close()
        del eng
        cleanup()

        gpu_res = prefill_and_compress_v4_gpu(packed, ids, budget_ratio=br)
        gpu_chosen = gpu_res['chosen'].cpu().numpy()
        gpu_anc = gpu_res['anchor_lhk'].cpu().numpy()
        gpu_nls = gpu_res['nls'].cpu().numpy()
        gpu_rk = gpu_res['route_k'].cpu().numpy()
        gpu_rv = gpu_res['route_v'].cpu().numpy()
        gpu_slab = gpu_res['kv_vec_slab'].cpu()

        anc_match = 100.0 * float((cpu_anc == gpu_anc).mean())
        mask_match = 100.0 * float((cpu_chosen == gpu_chosen).mean())
        live_match = 100.0 * float(((cpu_chosen[:, :, 0, :] != 0) == (gpu_chosen[:, :, 0, :] != 0)).mean())

        # Check reconstructed K and V vectors on matched live positions (sample layer 0 & layer 12)
        max_k_diff = 0.0
        max_v_diff = 0.0
        for l_chk in (0, NUM_LAYERS // 2, NUM_LAYERS - 1):
            for h_chk in range(NUM_HEADS):
                if cpu_nls[l_chk, h_chk] == gpu_nls[l_chk, h_chk] and np.array_equal(cpu_chosen[l_chk, h_chk], gpu_chosen[l_chk, h_chk]):
                    nl = int(cpu_nls[l_chk, h_chk])
                    for r_chk in range(4):
                        c_k = cpu_slab[cpu_rk[l_chk, r_chk, h_chk, :nl]].float()
                        g_k = gpu_slab[gpu_rk[l_chk, r_chk, h_chk, :nl]].float()
                        c_v = cpu_slab[cpu_rv[l_chk, r_chk, h_chk, :nl]].float()
                        g_v = gpu_slab[gpu_rv[l_chk, r_chk, h_chk, :nl]].float()
                        dk = float((c_k - g_k).abs().max().item()) if nl > 0 else 0.0
                        dv = float((c_v - g_v).abs().max().item()) if nl > 0 else 0.0
                        if dk > max_k_diff:
                            max_k_diff = dk
                        if dv > max_v_diff:
                            max_v_diff = dv

        rec = dict(
            budget_ratio=br,
            anchor_exact_match_pct=round(anc_match, 4),
            mask_exact_match_pct=round(mask_match, 5),
            live_token_match_pct=round(live_match, 5),
            cpu_k_pct=cpu_stats['k_pct'],
            gpu_k_pct=gpu_res['k_pct'],
            cpu_total_vecs=int(cpu_stats['k_slots'] + cpu_stats['v_slots']),
            gpu_total_vecs=int(gpu_res['total_vecs']),
            max_reconstructed_k_abs_diff=round(max_k_diff, 6),
            max_reconstructed_v_abs_diff=round(max_v_diff, 6),
            cpu_total_ttft_ms=round(cpu_extract_ms + cpu_load_ms, 1),
            gpu_total_ttft_ms=gpu_res['timings']['total_ttft_ms'],
            gpu_timings=gpu_res['timings'],
        )
        parity_out[f'br_{br}'] = rec
        print(
            f"  br={br:.3f} | anc={anc_match:6.2f}% | mask={mask_match:8.4f}% | live={live_match:8.4f}% | "
            f"K%={cpu_stats['k_pct']} vs {gpu_res['k_pct']} | vecs={rec['cpu_total_vecs']} vs {rec['gpu_total_vecs']} | "
            f"max|dK|={max_k_diff:.5f} max|dV|={max_v_diff:.5f} | CPU={rec['cpu_total_ttft_ms']:.1f}ms -> GPU={rec['gpu_total_ttft_ms']:.1f}ms",
            flush=True,
        )
        del gpu_res, cpu_slab, gpu_slab
        cleanup()
    del sh_cpu
    cleanup()
    return parity_out


@torch.inference_mode()
def bench_ttft_scaling(packed: PackedOuroBackbone, ctx_prompts: dict, ctx_list, br=0.25, omp_threads=16) -> dict:
    print(f'\n=== 2. End-to-End TTFT Prefill + Compression Scaling (br={br}) ===', flush=True)
    results = {}
    for ctx in ctx_list:
        ids = torch.tensor([ctx_prompts[ctx]], device='cuda', dtype=torch.long)
        N = int(ids.shape[1])
        cleanup()

        # Warmup once on first ctx
        if ctx == ctx_list[0]:
            _ = bench_pure_full_prefill(packed, ids)
            _w = prefill_and_compress_v4_gpu(packed, ids, budget_ratio=br)
            del _w
            cleanup()

        # 1) Pure Full KV Prefill (warm steady-state)
        full_ms = bench_pure_full_prefill(packed, ids)

        # 2) Pure-GPU CUDA PrismKV v4 (warm steady-state with pre-allocated pool & workspace, matching serving!)
        L_m = int(getattr(packed, 'num_layers', NUM_LAYERS))
        ws_ctx = PrismKVGPUSolverWorkspace(L_m * NUM_HEADS * N, ids.device)
        slab_vecs = int(L_m * NUM_LOOPS * NUM_HEADS * 2 * N * br) + 256
        pre_slab = torch.empty((slab_vecs, HEAD_DIM), device=ids.device, dtype=torch.bfloat16)
        _w = prefill_and_compress_v4_gpu(packed, ids, budget_ratio=br, ws=ws_ctx, out_kv_vec_slab=pre_slab)
        del _w
        gpu_runs = []
        for _ in range(3):
            gr = prefill_and_compress_v4_gpu(packed, ids, budget_ratio=br, ws=ws_ctx, out_kv_vec_slab=pre_slab)
            gpu_runs.append(gr['timings'])
            k_pct = gr['k_pct']
            tot_v = gr['total_vecs']
            del gr
        del ws_ctx, pre_slab
        cleanup()
        gpu_t = {
            k: (round(sum(r[k] for r in gpu_runs) / len(gpu_runs), 2) if isinstance(gpu_runs[0][k], (int, float)) else gpu_runs[0][k])
            for k in gpu_runs[0].keys()
        }

        # 3) Legacy CPU OpenMP PrismKV v4 (1 run)
        cleanup()
        t_c0 = stamp()
        sh_cpu = extract_shared_v4j_prefill(
            packed, ids, obs_window=512, omp_threads=omp_threads,
            compute_qproj=False, obs_decay_tau=64.0, obs_decay_bg=0.15,
            obs_unit_mean=True, obs_pk_pow=0.50,
        )
        eng = HeadA2KVv4JointEngine(
            packed, max_len=N + 64, budget_ratio=br, slab_ratio_cap=0.05,
            k_weight_mode='mass', k_scale_mode='head_norm', k_scale=3.5,
            k_centroid=False, v_centroid=True, restrict_23=False,
            allow_evict=True, evict_additive=3, evict_c=0.0, evict_c2=2.0,
            evict_pk_support_gamma=1.0, evict_pk_c=64.0,
            peak_beta=0.15, peak_pool_k=15, sink_tokens=4, recent_frac=0.05, recent_min=16,
            compress_interval=32, stats_stride=4, omp_threads=omp_threads,
        )
        eng.load_from_shared_prefill(sh_cpu)
        cpu_ttft_ms = (stamp() - t_c0) * 1e3
        eng.close()
        del eng, sh_cpu
        cleanup()

        cpu_overhead_ms = max(0.0, cpu_ttft_ms - full_ms)
        gpu_overhead_ms = max(0.0, gpu_t['total_ttft_ms'] - full_ms)
        obs_overhead_ms = max(0.0, gpu_t['prefill_with_obs_ms'] - full_ms)
        comp_speedup = cpu_overhead_ms / max(gpu_overhead_ms, 1e-3)
        ttft_overhead_pct = 100.0 * gpu_overhead_ms / max(full_ms, 1e-3)

        rec = dict(
            context=ctx, N=N, budget_ratio=br,
            full_prefill_ms=round(full_ms, 2),
            cpu_ttft_ms=round(cpu_ttft_ms, 2),
            cpu_compress_overhead_ms=round(cpu_overhead_ms, 2),
            gpu_ttft_ms=gpu_t['total_ttft_ms'],
            gpu_compress_overhead_ms=round(gpu_overhead_ms, 2),
            gpu_obs_overhead_ms=round(obs_overhead_ms, 2),
            gpu_post_prefill_ms=gpu_t['total_compress_post_prefill_ms'],
            gpu_breakdown=gpu_t,
            compress_speedup_vs_cpu=round(comp_speedup, 1),
            ttft_overhead_pct_of_full=round(ttft_overhead_pct, 2),
            k_pct=k_pct, total_vecs=tot_v,
        )
        results[str(ctx)] = rec
        print(
            f"  N={N:5d} | Full={full_ms:7.1f}ms | CPU_TTFT={cpu_ttft_ms:8.1f}ms (+{cpu_overhead_ms:7.1f}ms) | "
            f"GPU_TTFT={gpu_t['total_ttft_ms']:7.1f}ms (+{gpu_overhead_ms:5.1f}ms = +{ttft_overhead_pct:4.1f}% | "
            f"obs={obs_overhead_ms:.1f} d6={gpu_t['d6_ms']:.1f} anc={gpu_t['weights_anc_ms']:.1f} "
            f"solve={gpu_t['solve_ms']:.1f} mat={gpu_t['materialize_ms']:.1f}) | Speedup={comp_speedup:5.1f}x!",
            flush=True,
        )
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--contexts', type=str, default='4096,8192,16384,32768')
    ap.add_argument('--br', type=float, default=0.25)
    ap.add_argument('--omp_threads', type=int, default=16)
    ap.add_argument('--skip_parity', action='store_true')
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
    p16 = next(x['context_ids'] for x in r16 if x['subtask'] == 'niah_single_1')
    p32 = next(x['context_ids'] for x in r32 if x['subtask'] == 'niah_single_1')
    ctx_prompts = {
        4096:  p16[:4096],
        8192:  p16[:8192],
        16384: p16[:16384] if len(p16) >= 16384 else p32[:16384],
        32768: p32[:32768],
    }

    out = {}
    if not args.skip_parity:
        ids4k = torch.tensor([ctx_prompts[4096]], device='cuda', dtype=torch.long)
        out['parity_4k'] = verify_parity(packed, ids4k, br_list=(0.50, 0.25, 0.175), omp_threads=args.omp_threads)

    ctx_list = [int(x.strip()) for x in args.contexts.split(',') if x.strip()]
    out['ttft_scaling'] = bench_ttft_scaling(packed, ctx_prompts, ctx_list, br=args.br, omp_threads=args.omp_threads)

    out_path = HERE / 'V4_GPU_TTFT_BENCHMARK.json'
    out_path.write_text(json.dumps(out, indent=2) + '\n')
    print(f'\nSaved -> {out_path}', flush=True)


if __name__ == '__main__':
    main()
