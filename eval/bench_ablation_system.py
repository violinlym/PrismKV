"""System & Throughput Ablation Suite (B1: Component Breakdown + B2: Overhead Breakdown) on Single A100-40GB.

B1. System Component Step-by-Step Breakdown (Ouro-1.4B, contexts 8K / 16K / 32K, br=0.175 [5.7x lossless] & br=0.25 [4x]):
  - Step 0: Full KV (100% BF16, native sm_80 CUDA + CUDA Graph)
  - Step 1: + Decoupled Layout (PrismKV unified slab + route tables, PyTorch gather/reconstruct + SDPA, Eager)
            -> VRAM drops & B_max jumps, but latency/throughput degrades severely without custom kernel!
  - Step 2: + Custom Dual-Indirection CUDA Attention Kernel (`liba2kv_head_cuda.so`, Eager, No CUDA Graph)
            -> Zero-copy bandwidth unlocked -> massive latency drop & throughput jump!
  - Step 3: + CUDA Graphs (Full PrismKV Production Serving Engine)
            -> Eliminates ~400 kernel launches/step -> final peak throughput & B=1 speedup!

B2. Exact Overhead Breakdown (Ouro-1.4B, contexts 4K / 8K / 16K / 32K):
  - Prefill Compression Overhead: Pure-GPU CUDA Solver (`prismkv_gpu_solver.cu`) vs Pure Full Prefill TTFT (ms & %)
  - Amortized Decode Recompression Overhead: Pure-GPU CUDA re-compression per Delta in {16, 32, 64, 128} steps (ms/tok & %)
  - Lookup Table Memory Overhead: Route index tables (`route_k + route_v`) & online stats as % of Full BF16 KV!
"""
import argparse
import gc
import json
import math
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
from a2kv_bf16_cuda_ops import recommend_bf16_splits
from a2kv_head_cuda_ops import cuda_bf16_head_append_route, cuda_bf16_head_decode_attn
from a2kv_v4_k0_ops import extract_shared_v4j_prefill
from bench_hw_systems_ouro import FullKVVarREngine, cleanup, run_engine_bench, stamp, sweep_batches_and_bmax
from bench_v4_gpu_verify import bench_pure_full_prefill
from bench_v4_serving import HeadA2KVv4ServingEngine, prepare_real_v4_profile_from_shared
from datasets import MODEL_DIR, load_dataset as load_orig_dataset
from prismkv_gpu_solver import (
    PrismKVGPUSolverWorkspace,
    cuda_compute_6pair_abs_layer_bf16,
    cuda_solve_v4_joint_k0,
    prefill_and_compress_v4_gpu,
)


class PyTorchGatherDecoupledEngine(HeadA2KVv4ServingEngine):
    """Step 1: PrismKV Decoupled Layout (exact same compressed slab + route_k/v) WITHOUT Custom CUDA Kernel or CUDA Graph.

    Falls back to PyTorch index gather (`slab[route_k]`, `slab[route_v]`) + `F.scaled_dot_product_attention` in Eager mode!
    """

    def capture_decode_graph(self):
        # Deliberately NO CUDA Graph in Step 1 (Eager mode!)
        self.live_max = int(self.live_len_attn.max().item())
        step_k = NUM_LAYERS * NUM_LOOPS * self.B * NUM_HEADS
        self.ring_slots = []
        for si in range(self.compress_interval):
            off = self.staging_base + si * 2 * step_k
            wk = torch.arange(off, off + step_k, device=self.device, dtype=torch.int32).view(NUM_LAYERS, NUM_LOOPS, self.B, NUM_HEADS)
            wv = torch.arange(off + step_k, off + 2 * step_k, device=self.device, dtype=torch.int32).view(NUM_LAYERS, NUM_LOOPS, self.B, NUM_HEADS)
            self.ring_slots.append((wk, wv))

    @torch.inference_mode()
    def decode_step(self, tok_ids: torch.Tensor) -> torch.Tensor:
        packed = self.packed
        self.static_tok.copy_(tok_ids)
        self.static_pos_ids.fill_(self.n)
        wk, wv = self.ring_slots[self.step_idx % self.compress_interval]
        hidden = packed.embed_tokens(self.static_tok).clone()
        cos, sin = packed.rotary_emb(hidden, self.static_pos_ids)
        L_live = min(self.live_max, self.cap_live)
        for r in range(NUM_LOOPS):
            for l in range(NUM_LAYERS):
                q, k, v = packed.decode_layer_pre_attn(l, hidden, cos, sin, self.bufs)
                # Write new vector to slab via PyTorch index copy + gather K/V from decoupled route tables!
                self._kv_vec_slab[wk[l, r].reshape(-1).long()] = k.reshape(-1, HEAD_DIM)
                self._kv_vec_slab[wv[l, r].reshape(-1).long()] = v.reshape(-1, HEAD_DIM)
                rk = self.route_k[l, r, :, :, :L_live].long()  # [B, H, L_live]
                rv = self.route_v[l, r, :, :, :L_live].long()
                k_mat = self._kv_vec_slab[rk]  # [B, H, L_live, D] — materializes K to HBM!
                v_mat = self._kv_vec_slab[rv]  # [B, H, L_live, D] — materializes V to HBM!
                o = F.scaled_dot_product_attention(q, k_mat, v_mat, scale=packed.scaling)
                hidden = packed.decode_layer_post_attn(l, hidden, o, self.bufs)
            fused_rmsnorm(hidden, packed.final_norm_w, packed.eps, out=hidden)
        self.n += 1
        self.step_idx += 1
        return torch.matmul(hidden, packed.lm_head_w.t())


class CustomKernelEagerEngine(HeadA2KVv4ServingEngine):
    """Step 2: PrismKV Decoupled Layout + Custom Dual-Indirection CUDA Attention Kernel (`liba2kv_head_cuda.so`), Eager (No Graph)."""

    def capture_decode_graph(self):
        # Deliberately NO CUDA Graph in Step 2 (Eager Python loop calling custom CUDA kernel!)
        step_k = NUM_LAYERS * NUM_LOOPS * self.B * NUM_HEADS
        self.ring_slots = []
        for si in range(self.compress_interval):
            off = self.staging_base + si * 2 * step_k
            wk = torch.arange(off, off + step_k, device=self.device, dtype=torch.int32).view(NUM_LAYERS, NUM_LOOPS, self.B, NUM_HEADS)
            wv = torch.arange(off + step_k, off + 2 * step_k, device=self.device, dtype=torch.int32).view(NUM_LAYERS, NUM_LOOPS, self.B, NUM_HEADS)
            self.ring_slots.append((wk, wv))

    @torch.inference_mode()
    def decode_step(self, tok_ids: torch.Tensor) -> torch.Tensor:
        self.static_tok.copy_(tok_ids)
        self.static_pos_ids.fill_(self.n)
        wk, wv = self.ring_slots[self.step_idx % self.compress_interval]
        self.static_write_k.copy_(wk)
        self.static_write_v.copy_(wv)
        do_stat = (self.step_idx % self.stats_stride) == 0
        lg = self._decode_body(record_stats=do_stat)
        self.n += 1
        self.step_idx += 1
        if (self.step_idx % self.compress_interval) == 0:
            self.step_mass_delta.zero_()
            target_add = max(1, int(round(self.compress_interval * (self.avg_live_pct_val / 100.0))))
            new_base = torch.clamp(self.live_len_write - (self.compress_interval - target_add), min=1, max=self.cap_live - 2)
            self.live_len_write.copy_(new_base)
            self.live_len_attn.copy_(new_base + 1)
        return lg


@torch.inference_mode()
def bench_b2_overhead(packed: PackedOuroBackbone, ctx_prompts: dict, ctx_list, br_list=(0.250, 0.175, 0.125)):
    """Measure exact B2 Overhead Breakdown: Prefill GPU compression, Amortized Decode Recompression (Delta=16..128), & Index Memory%."""
    out = {}
    for ctx in ctx_list:
        ids = torch.tensor([ctx_prompts[ctx]], device='cuda', dtype=torch.long)
        N = int(ids.shape[1])
        print(f'\n=== B2 Overhead Breakdown: N={N} ===', flush=True)
        # 1. Pure Full Prefill TTFT (warmup + avg of 3)
        _ = bench_pure_full_prefill(packed, ids)
        full_pre_ms = float(np.median([bench_pure_full_prefill(packed, ids) for _ in range(3)]))

        # 2. Pure-GPU CUDA Solver Prefill + Compression (warmup + avg of 3)
        entry = {'N': N, 'full_prefill_ms': round(full_pre_ms, 2), 'full_kv_mb': round(N * NUM_LAYERS * 4 * NUM_HEADS * 2 * HEAD_DIM * 2 / 1e6, 2), 'tiers': {}}
        for br in br_list:
            ws = PrismKVGPUSolverWorkspace(NUM_LAYERS * NUM_HEADS * N, device=ids.device)
            _w = prefill_and_compress_v4_gpu(packed, ids, budget_ratio=br, ws=ws)
            del _w
            torch.cuda.synchronize()
            timings_list = []
            max_nl = 0; mean_nl = 0.0; route_padded_bytes = 0; anc = None
            for _ri in range(3):
                r_cur = prefill_and_compress_v4_gpu(packed, ids, budget_ratio=br, ws=ws)
                timings_list.append(dict(r_cur['timings']))
                if _ri == 0:
                    max_nl = int(r_cur['nls'].max().item())
                    mean_nl = float(r_cur['nls'].float().mean().item())
                    route_padded_bytes = int(r_cur['route_k'].numel() * 4 + r_cur['route_v'].numel() * 4)
                    anc = r_cur['anchor_lhk'].clone().contiguous()
                del r_cur
                torch.cuda.synchronize()
            t_med = {k: round(float(np.median([t[k] for t in timings_list])), 3) for k in timings_list[0]}
            # Exact lookup table memory vs Full KV!
            full_kv_bytes = N * NUM_LAYERS * 4 * NUM_HEADS * 2 * HEAD_DIM * 2
            # Exact compact route index bytes (route_k + route_v int32 for live positions)
            route_compact_bytes = int(round(2 * NUM_LAYERS * 4 * NUM_HEADS * mean_nl * 4))
            # Decode-time recompression latency on GPU (incremental d6 for Delta new tokens + global 4-pass Radix dual!)
            recomp_ms_by_delta = {}
            max_n_cur = int(round(mean_nl)) + 128
            d6_live = torch.rand((NUM_LAYERS, NUM_HEADS, 2, max_n_cur, 6), device='cuda', dtype=torch.float32)
            scale_lhk = torch.ones((NUM_LAYERS, NUM_HEADS, 2), device='cuda', dtype=torch.float32)
            wK = torch.rand((NUM_LAYERS, NUM_HEADS, max_n_cur, 4), device='cuda', dtype=torch.float32)
            wV = torch.rand((NUM_LAYERS, NUM_HEADS, max_n_cur, 4), device='cuda', dtype=torch.float32)
            ev_c = torch.rand((NUM_LAYERS, NUM_HEADS, max_n_cur), device='cuda', dtype=torch.float32)

            for delta in (16, 32, 64, 128):
                n_cur = int(round(mean_nl)) + delta
                avail = torch.full((NUM_LAYERS, NUM_HEADS, 2, n_cur), 15, device='cuda', dtype=torch.uint8)
                elig = torch.ones((NUM_LAYERS, NUM_HEADS, n_cur), device='cuda', dtype=torch.uint8)
                recent_start = max(4, n_cur - max(16, int(math.ceil(0.05 * n_cur))))
                bud = int(math.floor(NUM_LAYERS * 4 * NUM_HEADS * 2 * N * br))
                # Incremental 6-pair L2^2 ONLY for the `delta` newly appended tokens across all L layers + Radix dual over `n_cur` live tokens!
                xs_k = [torch.randn((NUM_HEADS, delta, HEAD_DIM), device='cuda', dtype=torch.bfloat16) for _ in range(4)]
                xs_v = [torch.randn((NUM_HEADS, delta, HEAD_DIM), device='cuda', dtype=torch.bfloat16) for _ in range(4)]
                d6_tmp = torch.empty((NUM_HEADS, 2, delta, 6), device='cuda', dtype=torch.float32)
                n2_tmp = torch.zeros((NUM_HEADS, 2), device='cuda', dtype=torch.float64)
                d6_slice = d6_live[:, :, :, :n_cur, :].contiguous()
                wK_s = wK[:, :, :n_cur, :].contiguous()
                wV_s = wV[:, :, :n_cur, :].contiguous()
                ev_s = ev_c[:, :, :n_cur].contiguous()
                ws_d = PrismKVGPUSolverWorkspace(NUM_LAYERS * NUM_HEADS * n_cur, device=ids.device)
                # Warmup
                for _l in range(NUM_LAYERS):
                    cuda_compute_6pair_abs_layer_bf16(xs_k, d6_tmp, n2_tmp, kind=0, num_kinds=2)
                    cuda_compute_6pair_abs_layer_bf16(xs_v, d6_tmp, n2_tmp, kind=1, num_kinds=2)
                _ = cuda_solve_v4_joint_k0(d6_slice, scale_lhk, wK_s, wV_s, ev_s, anc, bud,
                                           sink_end=4, recent_start=recent_start, avail=avail, eligible=elig, ws=ws_d)
                torch.cuda.synchronize()
                t0 = stamp()
                for _ in range(5):
                    for _l in range(NUM_LAYERS):
                        cuda_compute_6pair_abs_layer_bf16(xs_k, d6_tmp, n2_tmp, kind=0, num_kinds=2)
                        cuda_compute_6pair_abs_layer_bf16(xs_v, d6_tmp, n2_tmp, kind=1, num_kinds=2)
                    _ = cuda_solve_v4_joint_k0(d6_slice, scale_lhk, wK_s, wV_s, ev_s, anc, bud,
                                               sink_end=4, recent_start=recent_start, avail=avail, eligible=elig, ws=ws_d)
                t1 = stamp()
                one_recomp_ms = (t1 - t0) * 1e3 / 5.0
                recomp_ms_by_delta[str(delta)] = dict(
                    one_recomp_ms=round(one_recomp_ms, 3),
                    amortized_ms_per_tok=round(one_recomp_ms / delta, 4),
                )
                del avail, elig, xs_k, xs_v, d6_tmp, n2_tmp, d6_slice, wK_s, wV_s, ev_s, ws_d

            del d6_live, wK, wV, ev_c, ws, anc
            cleanup()

            post_prefill_comp_ms = round(t_med['total_compress_post_prefill_ms'], 3)
            entry['tiers'][f'br_{br}'] = dict(
                budget_ratio=br,
                live_pct=round(100.0 * mean_nl / N, 2),
                full_prefill_ms=round(full_pre_ms, 2),
                gpu_total_ttft_ms=t_med['total_ttft_ms'],
                post_prefill_compress_ms=post_prefill_comp_ms,
                post_prefill_compress_pct_of_prefill=round(100.0 * post_prefill_comp_ms / full_pre_ms, 2),
                total_ttft_overhead_pct=round(100.0 * (t_med['total_ttft_ms'] - full_pre_ms) / full_pre_ms, 2),
                gpu_timings=t_med,
                route_compact_mb=round(route_compact_bytes / 1e6, 2),
                route_compact_pct_of_full_kv=round(100.0 * route_compact_bytes / full_kv_bytes, 3),
                route_padded_mb=round(route_padded_bytes / 1e6, 2),
                route_padded_pct_of_full_kv=round(100.0 * route_padded_bytes / full_kv_bytes, 3),
                decode_recomp_by_delta=recomp_ms_by_delta,
            )
            print(
                f"  br={br:.3f} (live={100*mean_nl/N:4.1f}%) | FullPre={full_pre_ms:6.1f}ms | PostPreComp={post_prefill_comp_ms:5.2f}ms ({100*post_prefill_comp_ms/full_pre_ms:4.2f}%) | "
                f"RouteIdx={route_compact_bytes/1e6:5.1f}MB ({100*route_compact_bytes/full_kv_bytes:.2f}% Full KV) | "
                f"Recomp(D=32)={recomp_ms_by_delta['32']['one_recomp_ms']:.2f}ms ({recomp_ms_by_delta['32']['amortized_ms_per_tok']:.3f}ms/tok)",
                flush=True,
            )
        out[str(ctx)] = entry
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out_json', type=str, required=True)
    ap.add_argument('--decode_steps', type=int, default=48)
    ap.add_argument('--skip_b1', action='store_true')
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

    out_p = Path(args.out_json)
    result = json.loads(out_p.read_text()) if (args.skip_b1 and out_p.exists()) else {'B1_component_breakdown': {}, 'B2_overhead_breakdown': {}}

    # ==================== B1: System Component Step-by-Step Breakdown ====================
    for ctx in ([] if args.skip_b1 else [8192, 16384, 32768]):
        ids = torch.tensor([ctx_prompts[ctx]], device='cuda', dtype=torch.long)
        N = int(ids.shape[1])
        print(f'\n================ B1 Component Breakdown: N={N} ================', flush=True)
        sh = extract_shared_v4j_prefill(
            packed, ids, obs_window=512, omp_threads=8,
            compute_qproj=False, obs_decay_tau=64.0, obs_decay_bg=0.15,
            obs_unit_mean=True, obs_pk_pow=0.50,
        )
        sh['kv_src'] = None
        cleanup()

        # Run at br=0.175 (5.7x strictly lossless long-ctx) AND br=0.250 (4.0x)
        ctx_out = {}
        # Step 0: Full KV
        cands_full = [1, 2, 4, 6, 8] if ctx == 8192 else ([1, 2, 3, 4] if ctx == 16384 else [1, 2])
        f_rows = sweep_batches_and_bmax(
            lambda b: run_engine_bench(lambda _b: FullKVVarREngine(packed, _b, N, args.decode_steps, NUM_LOOPS), b, args.decode_steps),
            cands_full, find_exact_bmax=True,
        )
        f_bmax = f_rows[-1][0]
        f_best_b, f_best = max(f_rows, key=lambda x: x[1]['decode_tok_s'])
        f_b1 = dict(f_rows)[1]
        ctx_out['step0_full_kv'] = dict(
            b_max=f_bmax, best_b=f_best_b, peak_tok_s=f_best['decode_tok_s'], peak_tpot_ms=f_best['tpot_ms'],
            b1_tpot_ms=f_b1['tpot_ms'], b1_tok_s=f_b1['decode_tok_s'], b1_kv_mb=f_b1['kv_mb'],
        )
        print(f"  Step 0 Full KV           | B_max={f_bmax:2d} | B1={f_b1['tpot_ms']:6.2f}ms ({f_b1['decode_tok_s']:5.1f} tok/s) | Peak={f_best['decode_tok_s']:6.1f} tok/s | KV={f_b1['kv_mb']:7.1f}MB", flush=True)

        for tier_name, br in [('br_0.25', 0.250), ('br_0.175', 0.175)]:
            prof = prepare_real_v4_profile_from_shared(packed, sh, 0.0, br, 8)
            cands_p = [1, 4, 8, 12, 16, 20, 24, 28, 32] if ctx == 8192 else ([1, 4, 8, 10, 12, 14, 16] if ctx == 16384 else [1, 2, 4, 5, 6, 7, 8])

            t_out = {}
            for step_key, cls in [
                ('step1_decoupled_pytorch_gather', PyTorchGatherDecoupledEngine),
                ('step2_custom_cuda_eager', CustomKernelEagerEngine),
                ('step3_custom_cuda_graph', HeadA2KVv4ServingEngine),
            ]:
                # For slow PyTorch gather step, measure B=1 and B_max (find B_max via quick 12-step timing!)
                ds_eff = 12 if step_key == 'step1_decoupled_pytorch_gather' else args.decode_steps
                rows = sweep_batches_and_bmax(
                    lambda b, _cls=cls, _ds=ds_eff: run_engine_bench(
                        lambda _b: _cls(
                            packed, batch_size=_b, N=N, decode_steps=_ds, budget_ratio=br,
                            chosen_1=prof['chosen'], anchor_1=prof['anchor'], d6_1=prof['d6'], peak_lh_1=prof['peak_lh'],
                            compress_interval=32, stats_stride=4, omp_threads=8,
                        ), b, _ds, k_pct=prof['k_pct'],
                    ),
                    cands_p, find_exact_bmax=True,
                )
                bmax = rows[-1][0]
                best_b, best = max(rows, key=lambda x: x[1]['decode_tok_s'])
                b1 = dict(rows)[1]
                t_out[step_key] = dict(
                    b_max=bmax, best_b=best_b, peak_tok_s=best['decode_tok_s'], peak_tpot_ms=best['tpot_ms'],
                    b1_tpot_ms=b1['tpot_ms'], b1_tok_s=b1['decode_tok_s'],
                    b1_kv_mb=b1['kv_mb'], b1_meta_mb=b1['meta_mb'],
                    speedup_peak_vs_full=round(best['decode_tok_s'] / f_best['decode_tok_s'], 2),
                    speedup_b1_vs_full=round(f_b1['tpot_ms'] / b1['tpot_ms'], 2),
                )
                print(
                    f"  [{tier_name}] {step_key:30s} | B_max={bmax:2d} | B1={b1['tpot_ms']:6.2f}ms ({f_b1['tpot_ms']/b1['tpot_ms']:.2f}x) | "
                    f"Peak={best['decode_tok_s']:6.1f} tok/s ({best['decode_tok_s']/f_best['decode_tok_s']:.2f}x) | KV={b1['kv_mb']:6.1f}MB",
                    flush=True,
                )
            ctx_out[tier_name] = t_out
            del prof
            cleanup()
        del sh
        cleanup()
        result['B1_component_breakdown'][str(ctx)] = ctx_out
        Path(args.out_json).write_text(json.dumps(result, indent=2) + '\n')

    # ==================== B2: Overhead Breakdown ====================
    result['B2_overhead_breakdown'] = bench_b2_overhead(packed, ctx_prompts, [4096, 8192, 16384, 32768])
    Path(args.out_json).write_text(json.dumps(result, indent=2) + '\n')
    print(f'\nDONE! Saved -> {args.out_json}', flush=True)


if __name__ == '__main__':
    main()
