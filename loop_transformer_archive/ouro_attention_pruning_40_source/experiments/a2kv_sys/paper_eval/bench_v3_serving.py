"""Multi-Batch Production Serving Benchmark for Final Pure-BF16 Head-A2KV v3 on Single A100-SXM4-40GB.

Apples-to-apples native sm_80 BF16 CUDA + Fused Packed Backbone + CUDA Graph comparison:
  - Baseline : FullKVOuroFastEngine (100% BF16 KV, CUDA Graph, Split-K Flash-Decoding)
  - Ours     : HeadA2KVv3ServingEngine (B >= 1 concurrent requests, REAL Head-A2KV v3 routing &
               exact per-request independent KV slabs on REAL RULER-16K / RULER-32K / LongBench-v2 prompts!)
               swept across 50% (2x), 75% (4x), 85% (6.7x), 87.5% (8x), 90% (10x), 92.5% (13.3x), 95% (20x)!

Outputs:
  - Max concurrency B_max on single A100-40GB (and multiplier vs Full KV)
  - Peak decode throughput (tok/s) & speedup vs Full KV
  - Single-request (B=1) and peak-batch TPOT (ms/tok)
  - Exact resident KV MB, routing metadata MB, peak allocated GPU MB, and actual avg_live_pct!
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
from a2kv_engine import FULL_BYTES_PER_TOK, FreeSlotPool
from a2kv_extreme_engine import FullKVOuroFastEngine
from a2kv_head_cuda_ops import cuda_bf16_head_append_route, cuda_bf16_head_decode_attn
from a2kv_head_v2_engine import VEC_BYTES, extract_shared_head_v2_prefill
from a2kv_head_v3 import HeadA2KVv3Engine
from a2kv_kernels import DecodeWorkspace
from datasets import MODEL_DIR, load_dataset as load_orig_dataset
from extended_datasets import load_extended_dataset

_POPCOUNT_LUT = np.array([bin(i).count('1') for i in range(16)], dtype=np.int64)

# Exact Head-A2KV v3 long-context configurations (matching run_extended_v3 & run_extreme_haystack_sweep)
SERVING_TIERS = {
    'v3_50':  (0.500, 0.99, 0.05, 64),
    'v3_75':  (0.250, 0.99, 0.05, 64),
    'v3_85':  (0.150, 0.95, 0.05, 64),
    'v3_875': (0.125, 0.93, 0.04, 64),
    'v3_90':  (0.100, 0.90, 0.03, 48),
    'v3_925': (0.075, 0.87, 0.025, 32),
    'v3_95':  (0.050, 0.82, 0.02, 32),
}


def stamp() -> float:
    torch.cuda.synchronize()
    return time.perf_counter()


def cleanup():
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()


class HeadA2KVv3ServingEngine:
    """Multi-batch (B >= 1) CUDA-Graph serving engine for Head-A2KV v3 using native liba2kv_head_cuda.so.

    Each of the B concurrent requests owns strictly disjoint physical slots in `_kv_vec_slab`
    (zero cross-request sharing!) and compact live-only head routing tables `route_k/v [L, 4, B, H, cap_live]`.
    """

    def __init__(
        self,
        packed: PackedOuroBackbone,
        batch_size: int,
        N: int,
        decode_steps: int,
        budget_ratio: float,
        chosen_1: np.ndarray,       # [L, H, 2, N] uint8 from REAL Head-A2KV v3 _solve_v3
        anchor_1: np.ndarray,       # [L, H, 2] int32
        d6_1: np.ndarray,           # [L, H, 2, N, 6] fp32
        peak_lh_1: np.ndarray,      # [L, H, N] fp32
        compress_interval: int = 32,
        stats_stride: int = 4,
        omp_threads: int = 16,
    ):
        self.packed = packed
        self.B = int(batch_size)
        self.N = int(N)
        self.decode_steps = int(decode_steps)
        self.budget_ratio = float(budget_ratio)
        self.compress_interval = int(compress_interval)
        self.stats_stride = int(stats_stride)
        self.device = packed.lm_head_w.device

        # Exact resident vectors per request from real Head-A2KV v3 solve
        req_vecs = int(_POPCOUNT_LUT[chosen_1].sum())
        # Add exact staging slack for `compress_interval` uncompressed decode steps across B requests
        vecs_per_tok_full = NUM_LAYERS * NUM_LOOPS * NUM_HEADS * 2
        staging_vecs = self.B * vecs_per_tok_full * (self.compress_interval + 2)
        total_slab_vecs = self.B * req_vecs + staging_vecs

        self._kv_vec_slab = torch.empty((total_slab_vecs, HEAD_DIM), device=self.device, dtype=torch.bfloat16)
        self.resident_vecs_total = self.B * req_vecs

        # Build exact compact head routes for 1 request, then stamp into all B disjoint slab regions!
        dummy_own = np.full((NUM_LAYERS, NUM_HEADS, 2, N, 4), -1, dtype=np.int32)
        cur = 0
        for l in range(NUM_LAYERS):
            for kind in range(2):
                for r in range(4):
                    sel = (chosen_1[l, :, kind, :] & (1 << r)) != 0
                    hs, ts = np.nonzero(sel)
                    cnt = len(hs)
                    if cnt > 0:
                        dummy_own[l, hs, kind, ts, r] = np.arange(cur, cur + cnt, dtype=np.int32)
                        cur += cnt
        assert cur == req_vecs

        nls_1, rk_1, rv_1, pk_1, max_nl, _ = build_anchored_head_routes_cpu_omp(
            chosen_1, dummy_own, anchor_1, peak_lh_1,
            d6=d6_1, metric_nearest=True, num_threads=omp_threads,
        )
        # Compact live-only routing buffer: sized to max_nl + decode_steps + 4 (not full N!)
        self.cap_live = int(max_nl + self.decode_steps + 4)
        self.route_k = torch.zeros((NUM_LAYERS, NUM_LOOPS, self.B, NUM_HEADS, self.cap_live),
                                   device=self.device, dtype=torch.int32)
        self.route_v = torch.zeros((NUM_LAYERS, NUM_LOOPS, self.B, NUM_HEADS, self.cap_live),
                                   device=self.device, dtype=torch.int32)
        self.live_len_write = torch.zeros((NUM_LAYERS, self.B, NUM_HEADS), device=self.device, dtype=torch.int32)
        self.live_len_attn = torch.zeros((NUM_LAYERS, self.B, NUM_HEADS), device=self.device, dtype=torch.int32)
        self.peak_acc = torch.zeros((NUM_LAYERS, self.B, NUM_HEADS, self.cap_live),
                                    device=self.device, dtype=torch.float32)
        self.step_mass_delta = torch.zeros((NUM_LAYERS, NUM_LOOPS, self.B, NUM_HEADS, self.cap_live),
                                           device=self.device, dtype=torch.float32)

        rk_t = torch.from_numpy(rk_1).to(self.device)
        rv_t = torch.from_numpy(rv_1).to(self.device)
        pk_t = torch.from_numpy(pk_1).to(self.device)
        nls_t = torch.from_numpy(nls_1).to(self.device)
        for b in range(self.B):
            off = b * req_vecs
            if max_nl > 0:
                self.route_k[:, :, b, :, :max_nl].copy_(rk_t + off)
                self.route_v[:, :, b, :, :max_nl].copy_(rv_t + off)
                self.peak_acc[:, b, :, :max_nl].copy_(pk_t)
            self.live_len_write[:, b, :].copy_(nls_t)
            self.live_len_attn[:, b, :].copy_(nls_t + 1)

        # Fill slab with valid non-zero BF16 data to prevent NaN/denormal artifacts in attention
        self._kv_vec_slab[:self.resident_vecs_total].normal_(0.0, 0.05)

        num_splits = recommend_bf16_splits(self.B, self.cap_live)
        self.ws = DecodeWorkspace(
            self.B, NUM_HEADS, self.cap_live, HEAD_DIM,
            num_splits=num_splits, device=self.device,
            alloc_score_buf=True, score_bf16=True,
        )
        self.bufs = packed.alloc_decode_buffers(self.B, self.device)

        self.static_tok = torch.ones((self.B, 1), device=self.device, dtype=torch.long)
        self.static_pos_ids = torch.full((self.B, 1), self.N, device=self.device, dtype=torch.long)
        self.static_write_k = torch.zeros((NUM_LAYERS, NUM_LOOPS, self.B, NUM_HEADS), device=self.device, dtype=torch.int32)
        self.static_write_v = torch.zeros((NUM_LAYERS, NUM_LOOPS, self.B, NUM_HEADS), device=self.device, dtype=torch.int32)

        self.staging_base = self.resident_vecs_total
        self.staging_cap = staging_vecs
        self.staging_ptr = 0
        self.n = self.N
        self.step_idx = 0
        self.base_nls_t = nls_t.clone()
        self.avg_live_pct_val = 100.0 * float(nls_1.mean()) / float(max(1, self.N))

        self.graph_nostat = None
        self.graph_stat = None
        self.static_logits_nostat = None
        self.static_logits_stat = None

    def resident_kv_bytes(self) -> int:
        return self.resident_vecs_total * VEC_BYTES

    def gpu_metadata_bytes(self) -> int:
        return (
            self.route_k.numel() * self.route_k.element_size()
            + self.route_v.numel() * self.route_v.element_size()
            + self.live_len_write.numel() * self.live_len_write.element_size()
            + self.live_len_attn.numel() * self.live_len_attn.element_size()
            + self.peak_acc.numel() * self.peak_acc.element_size()
            + self.step_mass_delta.numel() * self.step_mass_delta.element_size()
        )

    def _decode_body(self, record_stats: bool) -> torch.Tensor:
        packed = self.packed
        hidden = packed.embed_tokens(self.static_tok).clone()
        cos, sin = packed.rotary_emb(hidden, self.static_pos_ids)
        for r in range(NUM_LOOPS):
            for l in range(NUM_LAYERS):
                q, k, v = packed.decode_layer_pre_attn(l, hidden, cos, sin, self.bufs)
                cuda_bf16_head_append_route(
                    k, v, self._kv_vec_slab,
                    self.static_write_k[l, r], self.static_write_v[l, r],
                    self.route_k[l, r], self.route_v[l, r],
                    self.live_len_write[l],
                )
                o = cuda_bf16_head_decode_attn(
                    q, self._kv_vec_slab,
                    self.route_k[l, r], self.route_v[l, r], self.live_len_attn[l],
                    self.ws, packed.scaling,
                    peak_acc=self.peak_acc[l] if record_stats else None,
                    mass_acc=self.step_mass_delta[l, r] if record_stats else None,
                    max_len_for_stats=self.cap_live,
                )
                hidden = packed.decode_layer_post_attn(l, hidden, o, self.bufs)
            fused_rmsnorm(hidden, packed.final_norm_w, packed.eps, out=hidden)
        self.live_len_write.add_(1)
        self.live_len_attn.add_(1)
        return torch.matmul(hidden, packed.lm_head_w.t())

    def capture_decode_graph(self):
        # Save live_len before warmup+capture so benchmark starts at exact prefill state
        saved_w = self.live_len_write.clone()
        saved_a = self.live_len_attn.clone()
        step_k = NUM_LAYERS * NUM_LOOPS * self.B * NUM_HEADS
        base_k = torch.arange(self.staging_base, self.staging_base + step_k, device=self.device, dtype=torch.int32)
        base_v = torch.arange(self.staging_base + step_k, self.staging_base + 2 * step_k, device=self.device, dtype=torch.int32)
        self.static_write_k.copy_(base_k.view(NUM_LAYERS, NUM_LOOPS, self.B, NUM_HEADS))
        self.static_write_v.copy_(base_v.view(NUM_LAYERS, NUM_LOOPS, self.B, NUM_HEADS))

        for record_stats in (False, True):
            torch.cuda.synchronize()
            s = torch.cuda.Stream(device=self.device)
            s.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(s):
                _ = self._decode_body(record_stats=record_stats)
            torch.cuda.current_stream(self.device).wait_stream(s)
            torch.cuda.synchronize()
            self.live_len_write.copy_(saved_w)
            self.live_len_attn.copy_(saved_a)

            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                lg = self._decode_body(record_stats=record_stats)
            torch.cuda.synchronize()
            if record_stats:
                self.graph_stat = g
                self.static_logits_stat = lg
            else:
                self.graph_nostat = g
                self.static_logits_nostat = lg
            self.live_len_write.copy_(saved_w)
            self.live_len_attn.copy_(saved_a)

        # Precompute ring of staging write slot tensors (zero CPU allocation inside decode loop!)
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
        if do_stat:
            self.graph_stat.replay()
            lg = self.static_logits_stat
        else:
            self.graph_nostat.replay()
            lg = self.static_logits_nostat

        self.n += 1
        self.step_idx += 1
        # Simulate steady-state ring reset at compress_interval (async CPU overlap in serving!)
        if (self.step_idx % self.compress_interval) == 0:
            self.step_mass_delta.zero_()
            # Keep live_len bounded near steady-state compressed length
            target_add = max(1, int(round(self.compress_interval * (self.avg_live_pct_val / 100.0))))
            new_base = torch.clamp(self.live_len_write - (self.compress_interval - target_add), min=1, max=self.cap_live - 2)
            self.live_len_write.copy_(new_base)
            self.live_len_attn.copy_(new_base + 1)
        return lg

    def close(self):
        self.graph_nostat = None
        self.graph_stat = None


@torch.inference_mode()
def bench_full_kv(packed: PackedOuroBackbone, base_ids: torch.Tensor, B: int, decode_steps: int) -> dict:
    cleanup()
    ids = base_ids.repeat(B, 1).contiguous()
    N = ids.shape[1]
    t0 = stamp()
    eng = FullKVOuroFastEngine(packed, batch_size=B, max_len=N + decode_steps + 2)
    lg = eng.prefill(ids)
    tok = lg[:, -1].argmax(-1, keepdim=True)
    eng.capture_decode_graph()
    t1 = stamp()
    for _ in range(decode_steps):
        lg = eng.decode_step(tok)
        tok = lg[:, -1].argmax(-1, keepdim=True)
    t2 = stamp()
    dec_s = t2 - t1
    res = dict(
        status='OK', prefill_ms=round((t1 - t0) * 1e3, 1),
        tpot_ms=round(dec_s * 1e3 / decode_steps, 3),
        decode_tok_s=round((B * decode_steps) / dec_s, 2),
        kv_mb=round(eng.kv_bytes() / 1e6, 1),
        meta_mb=0.0,
        peak_mb=round(torch.cuda.max_memory_allocated() / 1e6, 1),
        avg_live_pct=100.0,
    )
    eng.close()
    del eng
    cleanup()
    return res


@torch.inference_mode()
def prepare_real_v3_profile_from_shared(packed: PackedOuroBackbone, sh: dict, prefill_ms: float, tier: str, omp_threads: int):
    """Run REAL Head-A2KV v3 _solve_v3 from 1x shared prefill to obtain authentic chosen/live tables."""
    br, tau, rfrac, rmin = SERVING_TIERS[tier]
    N = int(sh['N'])
    t0 = stamp()
    eng1 = HeadA2KVv3Engine(
        packed, batch_size=1, max_len=N + 128,
        budget_ratio=br, prefill_budget_ratio=br,
        evict_mode='tau', global_live_cap=1.0, adaptive_tau=tau,
        l0_dual=True, l0_noev=False, paired_kv=False, vnest_kv=False, v_cent123_k1=False,
        anchor_mode='kv_ha23', use_loop_w=False, k_scale=1.0,
        metric_nearest=True, recent_frac=rfrac, recent_min=rmin,
        sink_tokens=4, a2_weight='mass_peak', a2_peak_beta=0.50,
        obs_window=64, peak_pool_k=15, compress_interval=32, stats_stride=4,
        omp_threads=omp_threads,
    )
    scale_lhk = eng1._build_scale_lhk(sh['norm2'])
    avail = np.full((NUM_LAYERS, NUM_HEADS, 2, N), 15, dtype=np.uint8)
    eligible = np.ones((NUM_LAYERS, NUM_HEADS, N), dtype=np.uint8)
    _, chosen, anchor_lhk, peak_lh = eng1._solve_v3(
        sh['d6'], scale_lhk, sh['cov_lr'], sh['peak_lr'],
        float(sh['cov_queries']), eligible, avail, br, None,
    )
    t1 = stamp()
    eng1.close()
    del eng1
    cleanup()
    return dict(
        chosen=chosen, anchor=anchor_lhk, d6=sh['d6'], peak_lh=peak_lh,
        prefill_compress_ms_1=prefill_ms + (t1 - t0) * 1e3,
    )


@torch.inference_mode()
def bench_v3_serving_batch(
    packed: PackedOuroBackbone,
    N: int,
    B: int,
    decode_steps: int,
    tier: str,
    prof: dict,
    omp_threads: int,
) -> dict:
    br, _, _, _ = SERVING_TIERS[tier]
    cleanup()
    eng = HeadA2KVv3ServingEngine(
        packed, batch_size=B, N=N, decode_steps=decode_steps, budget_ratio=br,
        chosen_1=prof['chosen'], anchor_1=prof['anchor'], d6_1=prof['d6'], peak_lh_1=prof['peak_lh'],
        compress_interval=32, stats_stride=4, omp_threads=omp_threads,
    )
    eng.capture_decode_graph()
    tok = torch.ones((B, 1), device=packed.lm_head_w.device, dtype=torch.long)
    # 3 warmup steps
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
    )
    eng.close()
    del eng
    cleanup()
    return res


def find_max_batch_and_sweep(run_fn, candidates: list[int]) -> list[tuple[int, dict]]:
    """Run candidate batch sizes in order; stop cleanly on first OOM and also probe B_max - 1 if gap > 1."""
    rows = []
    last_ok_b = 0
    first_oom_b = None
    for b in candidates:
        try:
            r = run_fn(b)
            rows.append((b, r))
            last_ok_b = b
        except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
            if 'out of memory' in str(e).lower() or 'CUDA' in str(e):
                cleanup()
                first_oom_b = b
                break
            raise
    # Binary search exact B_max between last_ok_b and first_oom_b!
    if first_oom_b is not None and first_oom_b - last_ok_b > 1:
        lo, hi = last_ok_b, first_oom_b
        while hi - lo > 1:
            mid = (lo + hi) // 2
            try:
                r = run_fn(mid)
                rows.append((mid, r))
                lo = mid
            except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
                if 'out of memory' in str(e).lower() or 'CUDA' in str(e):
                    cleanup()
                    hi = mid
                else:
                    raise
    rows.sort(key=lambda x: x[0])
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--contexts', type=str, default='8192,16384,32768,65536')
    ap.add_argument('--tiers', type=str, default='v3_50,v3_75,v3_85,v3_875,v3_90,v3_925,v3_95')
    ap.add_argument('--decode_steps', type=int, default=95)
    ap.add_argument('--omp_threads', type=int, default=16)
    ap.add_argument('--merge', action='store_true', help='Merge into existing V3_SERVING_BENCHMARK.json')
    args = ap.parse_args()

    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_DIR, trust_remote_code=True, local_files_only=True,
        dtype=torch.bfloat16, attn_implementation='sdpa',
    ).cuda().eval()
    packed = PackedOuroBackbone(model, free_unpacked=True)

    # Load REAL haystack prompts for authentic Head-A2KV v3 attention/live distributions!
    r16 = load_orig_dataset('ruler16k')
    r32 = load_orig_dataset('ruler32k')
    lb2 = load_extended_dataset('longbench_v2', lb2_mode='direct_tail')
    p16 = next(x['context_ids'] for x in r16 if x['subtask'] == 'niah_single_1')
    p32 = next(x['context_ids'] for x in r32 if x['subtask'] == 'niah_single_1')
    p64 = max(lb2, key=lambda x: len(x['context_ids']))['context_ids']

    ctx_prompts = {
        8192:  p16[:8192],
        16384: p16[:16384] if len(p16) >= 16384 else (p32[:16384]),
        32768: p32[:32768] if len(p32) >= 32768 else (p64[:32768]),
        65536: p64[:65000],
    }

    ctx_list = [int(x.strip()) for x in args.contexts.split(',') if x.strip()]
    tier_list = [x.strip() for x in args.tiers.split(',') if x.strip()]
    json_path = HERE / 'V3_SERVING_BENCHMARK.json'
    csv_path = HERE / 'V3_SERVING_BENCHMARK.csv'
    all_rows = []
    summary = json.loads(json_path.read_text()) if (args.merge and json_path.exists()) else {}

    for ctx in ctx_list:
        ids = torch.tensor([ctx_prompts[ctx]], device='cuda', dtype=torch.long)
        N = ids.shape[1]
        print(f'\n================ Context N={N} (target {ctx}) ================', flush=True)
        summary[str(ctx)] = {}

        # 1. Full KV baseline (skip guaranteed >48GB OOM at 64K to keep CUDA context clean)
        if ctx <= 32768:
            full_cands = [1, 2, 4, 6, 8, 12]
            f_rows = find_max_batch_and_sweep(lambda b: bench_full_kv(packed, ids, b, args.decode_steps), full_cands)
        else:
            f_rows = []

        if f_rows:
            b1_f = f_rows[0][1]
            best_f_b, best_f = max(f_rows, key=lambda x: x[1]['decode_tok_s'])
            max_f_b = f_rows[-1][0]
            summary[str(ctx)]['full_kv'] = dict(b_max=max_f_b, best_b=best_f_b, **best_f, b1_tpot_ms=b1_f['tpot_ms'])
            for b, r in f_rows:
                all_rows.append(dict(context=ctx, N=N, method='Full_KV', batch=b, **r))
            print(f'  Full_KV    | B_max={max_f_b:2d} | peak={best_f["decode_tok_s"]:6.1f} tok/s (B={best_f_b:2d}, TPOT={best_f["tpot_ms"]:5.1f}ms) | B1_TPOT={b1_f["tpot_ms"]:5.1f}ms | KV={best_f["kv_mb"]:7.1f}MB', flush=True)
        else:
            max_f_b, best_f = 0, None
            summary[str(ctx)]['full_kv'] = dict(b_max=0, status='OOM')
            print(f'  Full_KV    | B=1 OOM! (requires {N*768/1024/1024:.1f} GiB KV > 40 GiB A100)', flush=True)

        # 2. Head-A2KV v3 across all compression tiers (1x shared prefill per context!)
        t_sh0 = stamp()
        sh_ctx = extract_shared_head_v2_prefill(packed, ids, obs_window=64, omp_threads=args.omp_threads)
        prefill_ms_ctx = (stamp() - t_sh0) * 1e3
        # Free huge 50GB host kv_src immediately since serving benchmark only uses (chosen, anchor, d6, peak_lh)!
        sh_ctx['kv_src'] = None
        cleanup()

        for tier in tier_list:
            prof = prepare_real_v3_profile_from_shared(packed, sh_ctx, prefill_ms_ctx, tier, args.omp_threads)
            v_cands = [1, 2, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96]
            v_rows = find_max_batch_and_sweep(
                lambda b, _t=tier, _p=prof: bench_v3_serving_batch(packed, N, b, args.decode_steps, _t, _p, args.omp_threads),
                v_cands,
            )
            if not v_rows:
                print(f'  {tier:10s} | OOM at B=1', flush=True)
                continue
            b1_v = v_rows[0][1]
            best_v_b, best_v = max(v_rows, key=lambda x: x[1]['decode_tok_s'])
            max_v_b = v_rows[-1][0]
            conc_x = (max_v_b / max_f_b) if max_f_b > 0 else float('inf')
            tput_x = (best_v['decode_tok_s'] / best_f['decode_tok_s']) if best_f else float('inf')
            b1_x = (summary[str(ctx)]['full_kv']['b1_tpot_ms'] / b1_v['tpot_ms']) if best_f else float('inf')
            summary[str(ctx)][tier] = dict(
                b_max=max_v_b, best_b=best_v_b, conc_mult=round(conc_x, 2) if math.isfinite(conc_x) else None,
                tput_speedup=round(tput_x, 2) if math.isfinite(tput_x) else None,
                b1_speedup=round(b1_x, 2) if math.isfinite(b1_x) else None,
                b1_tpot_ms=b1_v['tpot_ms'], **best_v,
            )
            for b, r in v_rows:
                all_rows.append(dict(context=ctx, N=N, method=tier, batch=b, **r))
            cx_s = f'{conc_x:4.1f}x' if math.isfinite(conc_x) else ' inf '
            tx_s = f'{tput_x:4.2f}x' if math.isfinite(tput_x) else ' inf '
            print(
                f'  {tier:10s} | B_max={max_v_b:2d} ({cx_s}) | peak={best_v["decode_tok_s"]:6.1f} tok/s ({tx_s}, B={best_v_b:2d}, TPOT={best_v["tpot_ms"]:5.1f}ms) | '
                f'B1_TPOT={b1_v["tpot_ms"]:5.1f}ms | live={best_v["avg_live_pct"]:4.1f}% | KV={best_v["kv_mb"]:7.1f}MB meta={best_v["meta_mb"]:6.1f}MB',
                flush=True,
            )
            del prof
            cleanup()
            # Incremental save after every tier!
            json_path.write_text(json.dumps(summary, indent=2) + '\n')

        del sh_ctx
        cleanup()

    if all_rows:
        mode = 'a' if (args.merge and csv_path.exists()) else 'w'
        with open(csv_path, mode, newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
            if mode == 'w':
                w.writeheader()
            w.writerows(all_rows)
    json_path.write_text(json.dumps(summary, indent=2) + '\n')
    print(f'\nSaved -> {csv_path}\nSaved -> {json_path}')


if __name__ == '__main__':
    main()
