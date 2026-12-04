"""ULTRA-FAST 100% Pure-GPU Multi-Tier Batched CUDA-Graph Engine & Batched Pure-GPU Fallback for PrismKV.

Eliminates ALL bottlenecks on Ouro-2.6B (48L x 4R = 192 layers/tok) with 100% math parity:
  1. `FastSpillPool` (Partial-Pinned Hybrid Host Pool):
       - Eliminates the all-or-nothing pinned-RAM cliff! Always pins the first `max_pin_gb` (e.g. 18 GiB/worker
         = 144 GiB across 8 GPUs out of 1 TiB RAM) for 25 GB/s hardware async DMA, and uses pageable RAM
         ONLY for overflow layers beyond `max_pin_gb`! Reuses buffers across items (zero page-fault churn!).
  2. `PrismKVMultiTierBatchedEngine` (Full 32-step online recompress, `4K / 8K / 16K`):
       - ONE shared Pure-GPU prefill (`extract_prefill_bundle`) per prompt across ALL compression tiers!
       - Packs `B` tiers simultaneously into ONE unified `_kv_vec_slab` (`B=6` at 4K/8K, `B=3` slim at 16K).
       - Each spilled layer transfers H2D ONCE per sub-batch (instead of once per tier).
       - Decodes ALL `B` tiers in lockstep inside ONE whole-step CUDA Graph (reads 20.8 GB weights 1x vs Bx!).
  3. `run_v4_pure_gpu_fallback` (Batched Pure-GPU + Whole-Step CUDA Graph for `24K / 32K / 49K / 65K`):
       - ZERO CPU OpenMP bottleneck! Uses exact `cuda_obs_stats_bf16` + `cuda_compute_6pair_abs_layer_bf16`
         + `build_weights_and_evict_gpu` + `cuda_select_anchors_v4j` + `cuda_solve_v4_joint_k0`
         + `cuda_materialize_and_route_layer_bf16`!
       - Automatically packs multiple tiers (`B=3` `[80,82.5,90]` + `B=2` `[75,85]` at 32K; `B=2` at 49K!)
         into ONE fused H2D materialize pass + ONE whole-step `B`-tier CUDA Graph decode!
       - Only 2 H2D passes + 2 decode passes for ALL 5 tiers `[75..90%]` of RULER-32K (~3x faster!!).
"""
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from a2kv_backbone import HEAD_DIM, NUM_HEADS, NUM_LAYERS, NUM_LOOPS, PackedOuroBackbone, fused_rmsnorm
from a2kv_bf16_cuda_ops import recommend_bf16_splits
from a2kv_engine import FreeSlotPool, _apply_rope
from a2kv_head_cuda_ops import cuda_bf16_head_append_route, cuda_bf16_head_decode_attn
from a2kv_kernels import DecodeWorkspace
from a2kv_v4_k0_ops import _PAIRS
from prismkv_gpu_solver import (
    PrismKVGPUSolverWorkspace,
    _get_popcount_lut,
    build_weights_and_evict_gpu,
    cuda_compute_6pair_abs_layer_bf16,
    cuda_materialize_and_route_layer_bf16,
    cuda_obs_stats_bf16,
    cuda_select_anchors_v4j,
    cuda_solve_v4_joint_k0,
)
from run_p5_8x_ultra import _BIT_OFF_LUT_CPU, _trim_host

VEC_BYTES = HEAD_DIM * 2


class FastSpillPool:
    """Partial-Pinned Hybrid Host Spill Pool (eliminates all-or-nothing pinned cliff & page-fault churn!).

    Pins up to `max_pin_gb` of host RAM (async 25 GB/s hardware DMA) and puts ONLY overflow layers
    into reusable pageable host RAM. Total pinned RAM per worker is strictly bounded <= `max_pin_gb`!
    """

    def __init__(self, max_pin_gb: float = 18.0):
        self.max_pin_bytes = int(max_pin_gb * (1024 ** 3))
        self.pin_buf = None
        self.pin_cap_l = 0
        self.pin_cap_n = 0
        self.page_buf = None
        self.page_cap_l = 0
        self.page_cap_n = 0
        self.cur_pin_l = 0

    def prepare(self, need_l: int, need_n: int):
        if need_l <= 0:
            self.cur_pin_l = 0
            return
        layer_bytes = 2 * NUM_LOOPS * NUM_HEADS * need_n * HEAD_DIM * 2
        want_pin_l = min(need_l, int(self.max_pin_bytes // max(1, layer_bytes)))
        want_page_l = max(0, need_l - want_pin_l)

        if want_pin_l > 0:
            # Reuse existing pinned buffer if it already has enough elements per layer and enough layers!
            if self.pin_buf is None or want_pin_l > self.pin_cap_l or need_n > self.pin_cap_n:
                self.pin_buf = None
                _trim_host()
                alloc_n = max(need_n, self.pin_cap_n)
                alloc_l = min(max(want_pin_l, self.pin_cap_l), int(self.max_pin_bytes // max(1, 2 * NUM_LOOPS * NUM_HEADS * alloc_n * HEAD_DIM * 2)))
                alloc_l = max(1, alloc_l)
                try:
                    self.pin_buf = torch.empty(
                        (alloc_l, 2, NUM_LOOPS, NUM_HEADS, alloc_n, HEAD_DIM),
                        dtype=torch.bfloat16, pin_memory=True,
                    )
                    self.pin_cap_l = alloc_l
                    self.pin_cap_n = alloc_n
                except RuntimeError:
                    self.pin_buf = None
                    self.pin_cap_l = 0
                    self.pin_cap_n = 0
            self.cur_pin_l = min(need_l, self.pin_cap_l) if (self.pin_buf is not None and self.pin_cap_n >= need_n) else 0
        else:
            self.cur_pin_l = 0

        want_page_l = max(0, need_l - self.cur_pin_l)
        if want_page_l > 0:
            if self.page_buf is None or want_page_l > self.page_cap_l or need_n > self.page_cap_n:
                self.page_buf = None
                _trim_host()
                self.page_cap_l = max(want_page_l, self.page_cap_l)
                self.page_cap_n = max(need_n, self.page_cap_n)
                self.page_buf = torch.empty(
                    (self.page_cap_l, 2, NUM_LOOPS, NUM_HEADS, self.page_cap_n, HEAD_DIM),
                    dtype=torch.bfloat16, pin_memory=False,
                )

    def layer_view(self, sl_idx: int, kind_idx: int, N: int) -> torch.Tensor:
        flat_elems = NUM_LOOPS * NUM_HEADS * N * HEAD_DIM
        if sl_idx < self.cur_pin_l:
            return self.pin_buf[sl_idx, kind_idx].view(-1)[:flat_elems].view(NUM_LOOPS, NUM_HEADS, N, HEAD_DIM)
        p_idx = sl_idx - self.cur_pin_l
        return self.page_buf[p_idx, kind_idx].view(-1)[:flat_elems].view(NUM_LOOPS, NUM_HEADS, N, HEAD_DIM)

    def clear(self):
        self.pin_buf = None
        self.page_buf = None
        self.pin_cap_l = self.pin_cap_n = 0
        self.page_cap_l = self.page_cap_n = 0
        self.cur_pin_l = 0
        _trim_host()


def _build_weights_chunked(
    cov_lr: torch.Tensor, cov2_lr: torch.Tensor, peak_lr: torch.Tensor,
    cov_q: float, chunk_layers: int = 4, **kw,
):
    """Exact bit-identical wrapper around `build_weights_and_evict_gpu` that chunks layers for long N."""
    L, _, H, N = cov_lr.shape
    if L * N <= 900_000:
        return build_weights_and_evict_gpu(cov_lr, cov2_lr, peak_lr, cov_q, **kw)
    device = cov_lr.device
    wK = torch.empty((L, H, N, NUM_LOOPS), device=device, dtype=torch.float32)
    wV = torch.empty((L, H, N, NUM_LOOPS), device=device, dtype=torch.float32)
    evict_cost = torch.empty((L, H, N), device=device, dtype=torch.float32)
    peak_lh = torch.empty((L, H, N), device=device, dtype=torch.float32)
    for l0 in range(0, L, chunk_layers):
        l1 = min(L, l0 + chunk_layers)
        wk_c, wv_c, ev_c, pk_c = build_weights_and_evict_gpu(
            cov_lr[l0:l1].contiguous(),
            cov2_lr[l0:l1].contiguous(),
            peak_lr[l0:l1].contiguous(),
            cov_q, **kw,
        )
        wK[l0:l1].copy_(wk_c)
        wV[l0:l1].copy_(wv_c)
        evict_cost[l0:l1].copy_(ev_c)
        peak_lh[l0:l1].copy_(pk_c)
        del wk_c, wv_c, ev_c, pk_c
    return wK, wV, evict_cost, peak_lh


def plan_tier_subbatches(arms: list[str], tier_map: dict[str, float], max_b: int, max_sum_br: float) -> list[list[str]]:
    """Exact minimum-bin packing of tiers (<=8 items) under `(max_b, max_sum_br)`."""
    ordered = sorted(arms, key=lambda a: -float(tier_map[a]))
    n = len(ordered)
    if n == 0:
        return []
    weights = [float(tier_map[a]) for a in ordered]

    def _can_pack(k_bins: int):
        bins: list[list[str]] = [[] for _ in range(k_bins)]
        sums = [0.0] * k_bins

        def _bt(idx: int) -> bool:
            if idx == n:
                return True
            w = weights[idx]
            a = ordered[idx]
            seen_states = set()
            for bi in range(k_bins):
                if len(bins[bi]) < max_b and sums[bi] + w <= max_sum_br + 1e-6:
                    st = (len(bins[bi]), round(sums[bi], 6))
                    if st in seen_states:
                        continue
                    seen_states.add(st)
                    bins[bi].append(a)
                    sums[bi] += w
                    if _bt(idx + 1):
                        return True
                    bins[bi].pop()
                    sums[bi] -= w
            return False

        if _bt(0):
            return [b for b in bins if b]
        return None

    min_bins = max(1, math.ceil(n / max(1, max_b)), math.ceil(sum(weights) / max(1e-6, max_sum_br) - 1e-6))
    for k in range(min_bins, n + 1):
        res = _can_pack(k)
        if res is not None:
            return res
    return [[a] for a in ordered]


class PrismKVMultiTierBatchedEngine:
    """100% Pure-GPU Multi-Tier Batched CUDA-Graph Engine with Full 32-Step Online Decode Recompression."""

    def __init__(
        self,
        packed: PackedOuroBackbone,
        batch_size: int,
        max_len: int,
        total_slab_ratio: float,
        compress_interval: int = 32,
        park_state: bool = False,
        **v4_kw,
    ):
        self.packed = packed
        self.B = int(batch_size)
        self.num_layers = int(getattr(packed, 'num_layers', NUM_LAYERS))
        L = self.num_layers
        H = NUM_HEADS
        self.device = packed.lm_head_w.device
        self.max_len = int(max_len)
        self.total_slab_ratio = float(total_slab_ratio)
        self.compress_interval = int(compress_interval)
        self.stats_stride = 1
        self.park_state = bool(park_state)

        self.k_weight_mode = v4_kw.pop('k_weight_mode', 'mass')
        self.k_scale_mode = v4_kw.pop('k_scale_mode', 'head_norm')
        self.k_scale = float(v4_kw.pop('k_scale', 3.5))
        self.k_centroid = bool(v4_kw.pop('k_centroid', False))
        self.v_centroid = bool(v4_kw.pop('v_centroid', True))
        self.restrict_23 = bool(v4_kw.pop('restrict_23', False))
        self.evict_c = float(v4_kw.pop('evict_c', 0.0))
        self.evict_c2 = float(v4_kw.pop('evict_c2', 2.0))
        self.evict_pk_support_gamma = float(v4_kw.pop('evict_pk_support_gamma', 1.0))
        self.evict_pk_c = float(v4_kw.pop('evict_pk_c', 64.0))
        self.peak_beta = float(v4_kw.pop('peak_beta', 0.15))
        self.loop_depth_gamma = float(v4_kw.pop('loop_depth_gamma', 0.0))
        self.peak_pool_k = int(v4_kw.pop('peak_pool_k', 15))
        self.allow_evict = bool(v4_kw.pop('allow_evict', True))
        self.evict_additive = int(v4_kw.pop('evict_additive', 3))
        self.sink_tokens = int(v4_kw.pop('sink_tokens', 4))
        self.recent_frac = float(v4_kw.pop('recent_frac', 0.05))
        self.recent_min = int(v4_kw.pop('recent_min', 16))

        vecs_per_tok_full = L * NUM_LOOPS * H * 2
        vecs_budget = int(math.floor(vecs_per_tok_full * max_len * self.total_slab_ratio))
        extra = self.B * vecs_per_tok_full * (self.compress_interval + 4) + 2 * self.B + 64
        self.max_vecs = vecs_budget + extra
        self._kv_vec_slab = torch.empty((self.max_vecs, HEAD_DIM), device=self.device, dtype=torch.bfloat16)
        self.vec_pool = FreeSlotPool(self.max_vecs)
        self._init_stack = np.arange(self.max_vecs - 1, -1, -1, dtype=np.int32)

        self.n_pad_slots = 2 * self.B
        self.pad_k_ids = np.arange(0, self.B, dtype=np.int32)
        self.pad_v_ids = np.arange(self.B, 2 * self.B, dtype=np.int32)
        self._kv_vec_slab[:self.n_pad_slots].zero_()

        self.route_k = torch.zeros((L, NUM_LOOPS, self.B, H, max_len), device=self.device, dtype=torch.int32)
        self.route_v = torch.zeros((L, NUM_LOOPS, self.B, H, max_len), device=self.device, dtype=torch.int32)
        self.live_len_write = torch.zeros((L, self.B, H), device=self.device, dtype=torch.int32)
        self.live_len_attn = torch.ones((L, self.B, H), device=self.device, dtype=torch.int32)
        self.peak_acc = torch.zeros((L, self.B, H, max_len), device=self.device, dtype=torch.float32)
        self.step_mass_delta = torch.zeros((L, NUM_LOOPS, self.B, H, max_len), device=self.device, dtype=torch.float32)

        self._tmp_rk = torch.empty((NUM_LOOPS, H, max_len), device=self.device, dtype=torch.int32)
        self._tmp_rv = torch.empty((NUM_LOOPS, H, max_len), device=self.device, dtype=torch.int32)

        num_splits = recommend_bf16_splits(self.B, max_len)
        self.ws = DecodeWorkspace(
            self.B, H, max_len, HEAD_DIM, num_splits=num_splits,
            device=self.device, alloc_score_buf=True, score_bf16=True,
        )
        self.bufs = packed.alloc_decode_buffers(self.B, self.device)

        self.static_tok = torch.zeros((self.B, 1), device=self.device, dtype=torch.long)
        self.static_pos_ids = torch.ones((self.B, 1), device=self.device, dtype=torch.long)
        self.static_write_k = torch.zeros((L, NUM_LOOPS, self.B, H), device=self.device, dtype=torch.int32)
        self.static_write_v = torch.zeros((L, NUM_LOOPS, self.B, H), device=self.device, dtype=torch.int32)

        self._pin_tok = torch.zeros((self.B, 1), dtype=torch.long, pin_memory=True)
        self._pin_pos = torch.ones((self.B, 1), dtype=torch.long, pin_memory=True)
        self._pin_wk = torch.zeros((L, NUM_LOOPS, self.B, H), dtype=torch.int32, pin_memory=True)
        self._pin_wv = torch.zeros((L, NUM_LOOPS, self.B, H), dtype=torch.int32, pin_memory=True)

        self.gpu_ws = PrismKVGPUSolverWorkspace(L * H * max_len, self.device)
        self._bit_off_lut = torch.from_numpy(_BIT_OFF_LUT_CPU).to(self.device)
        self._bits4 = torch.tensor([1, 2, 4, 8], device=self.device, dtype=torch.uint8)
        self._arange4 = torch.arange(4, device=self.device, dtype=torch.long)
        self._pop_lut = _get_popcount_lut(self.device)
        self._copy_stream = torch.cuda.Stream(device=self.device)
        self._spill_pool = FastSpillPool(max_pin_gb=24.0)
        self.last_k_gpu = 0

        self.graph_stat = None
        self.static_logits = None
        self.static_next_tok = None
        self._gstates = [None] * self.B
        self._req_br = [0.25] * self.B
        self._pending_write_slots = [[] for _ in range(self.B)]
        self._cur_bun = None
        self._capture_graph_once()

    def close(self):
        self.clear_batch_state()
        self.graph_stat = None
        self.static_logits = None
        self.static_next_tok = None
        self._spill_pool.clear()

    def clear_batch_state(self):
        self._gstates = [None] * self.B
        self._pending_write_slots = [[] for _ in range(self.B)]
        self._cur_bun = None

    def _decode_step_body(self):
        packed = self.packed
        L = self.num_layers
        hidden = packed.embed_tokens(self.static_tok).clone()
        cos, sin = packed.rotary_emb(hidden, self.static_pos_ids)
        for r in range(NUM_LOOPS):
            for l in range(L):
                q, k, v = packed.decode_layer_pre_attn(l, hidden, cos, sin, self.bufs)
                cuda_bf16_head_append_route(
                    k, v, self._kv_vec_slab,
                    self.static_write_k[l, r], self.static_write_v[l, r],
                    self.route_k[l, r], self.route_v[l, r], self.live_len_write[l],
                )
                o = cuda_bf16_head_decode_attn(
                    q, self._kv_vec_slab, self.route_k[l, r], self.route_v[l, r],
                    self.live_len_attn[l], self.ws, packed.scaling,
                    peak_acc=self.peak_acc[l],
                    mass_acc=self.step_mass_delta[l, r],
                    max_len_for_stats=self.max_len,
                )
                hidden = packed.decode_layer_post_attn(l, hidden, o, self.bufs)
            fused_rmsnorm(hidden, packed.final_norm_w, packed.eps, out=hidden)
        self.live_len_write.add_(1)
        self.live_len_attn.add_(1)
        lg = torch.matmul(hidden, packed.lm_head_w.t())
        return lg, lg[:, -1].argmax(dim=-1)

    @torch.inference_mode()
    def _capture_graph_once(self):
        if self.graph_stat is not None:
            return
        for b in range(self.B):
            self.static_write_k[:, :, b, :].fill_(int(self.pad_k_ids[b]))
            self.static_write_v[:, :, b, :].fill_(int(self.pad_v_ids[b]))
            self.route_k[:, :, b, :, 0].fill_(int(self.pad_k_ids[b]))
            self.route_v[:, :, b, :, 0].fill_(int(self.pad_v_ids[b]))
        self.static_tok.zero_()
        self.static_pos_ids.fill_(1)
        self.live_len_write.zero_()
        self.live_len_attn.fill_(1)
        self.peak_acc.zero_()
        self.step_mass_delta.zero_()

        torch.cuda.synchronize()
        s = torch.cuda.Stream(device=self.device)
        s.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(s):
            _ = self._decode_step_body()
        torch.cuda.current_stream(self.device).wait_stream(s)
        torch.cuda.synchronize()

        self.live_len_write.zero_()
        self.live_len_attn.fill_(1)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            lg, nt = self._decode_step_body()
        torch.cuda.synchronize()
        self.graph_stat = g
        self.static_logits = lg
        self.static_next_tok = nt

        self.live_len_write.zero_()
        self.live_len_attn.fill_(1)
        self.peak_acc.zero_()
        self.step_mass_delta.zero_()
        self._kv_vec_slab[:self.n_pad_slots].zero_()
        torch.cuda.synchronize()

    @torch.inference_mode()
    def extract_prefill_bundle(
        self,
        input_ids: torch.Tensor,
        obs_window: int = 512,
        obs_decay_tau: float = 64.0,
        obs_decay_bg: float = 0.15,
        obs_unit_mean: bool = True,
        obs_pk_pow: float = 0.50,
    ) -> dict:
        B_in, N = input_ids.shape
        assert B_in == 1
        packed = self.packed
        device = self.device
        L = self.num_layers
        H = NUM_HEADS

        self.clear_batch_state()

        cov_lr = torch.empty((L, NUM_LOOPS, H, N), device=device, dtype=torch.float64)
        cov2_lr = torch.empty((L, NUM_LOOPS, H, N), device=device, dtype=torch.float64)
        peak_lr = torch.empty((L, NUM_LOOPS, H, N), device=device, dtype=torch.float32)

        W_obs = min(int(obs_window), N)
        obs_start = N - W_obs
        max_c_by_mem = max(128, (134_217_728 // max(1, H * N * 2)) // 128 * 128)
        CHUNK_Q = min(512, W_obs, max_c_by_mem)
        lse_buf = torch.empty((H, CHUNK_Q), device=device, dtype=torch.float32)

        if obs_decay_tau > 0.0:
            q_age = torch.arange(W_obs - 1, -1, -1, device=device, dtype=torch.float32)
            omega_raw = torch.pow(2.0, -q_age / float(obs_decay_tau)) + float(obs_decay_bg)
            if obs_unit_mean:
                omega_all = (omega_raw / omega_raw.mean().clamp_min(1e-8)).contiguous()
                omega_pk = torch.pow((omega_raw / omega_raw.max().clamp_min(1e-8)).clamp_min(1e-8), float(obs_pk_pow)).contiguous()
                eff_obs_q = float(W_obs)
            else:
                omega_all = omega_raw.contiguous()
                omega_pk = (omega_raw if obs_pk_pow == 1.0 else torch.pow(omega_raw.clamp_min(1e-8), float(obs_pk_pow))).contiguous()
                eff_obs_q = float(omega_all.sum().item())
        else:
            omega_all = None
            omega_pk = None
            eff_obs_q = float(W_obs)

        free_os, _ = torch.cuda.mem_get_info(device)
        cached_free = max(0, torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device))
        true_free = free_os + cached_free

        layer_kv_bytes = NUM_LOOPS * 2 * H * N * HEAD_DIM * 2
        d6_bytes = L * H * 2 * N * 6 * 4
        weights_bytes = L * H * N * (4 * 4 * 2 + 4 * 2)
        if self.park_state:
            decode_state_bytes = int(0.8 * (1024 ** 3))
        else:
            decode_state_bytes = self.B * L * H * N * (4 * 8 * 2 + 4 * 4 + 2 * 4 * 4)
        act_bytes = max(int(0.8 * (1024 ** 3)), N * 2048 * 2 * 10)
        safety_bytes = int(3.5 * (1024 ** 3))

        avail_all_gpu = true_free - (d6_bytes + weights_bytes + decode_state_bytes + act_bytes + safety_bytes)
        if L * layer_kv_bytes <= avail_all_gpu:
            K_gpu = L
        else:
            avail_hybrid = avail_all_gpu - 2 * layer_kv_bytes
            K_gpu = max(0, min(L - 1, int(avail_hybrid // max(1, layer_kv_bytes))))
        self.last_k_gpu = K_gpu
        n_spill = L - K_gpu

        pos_ids = torch.arange(N, device=device).unsqueeze(0)
        hidden = packed.embed_tokens(input_ids)
        cos, sin = packed.rotary_emb(hidden, pos_ids)

        loop_kv = [[None] * NUM_LOOPS for _ in range(K_gpu)]
        if n_spill > 0:
            self._spill_pool.prepare(n_spill, N)
        compute_stream = torch.cuda.current_stream(device)
        copy_stream = self._copy_stream
        inflight_d2h = []
        flat_layer_elems = NUM_LOOPS * H * N * HEAD_DIM

        for r in range(NUM_LOOPS):
            for l in range(L):
                q, k, v = packed.prefill_qkv(l, hidden)
                q, k = _apply_rope(q, k, cos, sin)

                if l >= K_gpu:
                    if len(inflight_d2h) >= 2:
                        old_ev, _, _ = inflight_d2h.pop(0)
                        old_ev.synchronize()
                    ev_ready = torch.cuda.Event()
                    ev_ready.record(compute_stream)
                    k0_ref = k[0].contiguous()
                    v0_ref = v[0].contiguous()
                    k0_ref.record_stream(copy_stream)
                    v0_ref.record_stream(copy_stream)
                    sl = l - K_gpu
                    pk_dst = self._spill_pool.layer_view(sl, 0, N)[r]
                    pv_dst = self._spill_pool.layer_view(sl, 1, N)[r]
                    with torch.cuda.stream(copy_stream):
                        copy_stream.wait_event(ev_ready)
                        pk_dst.copy_(k0_ref, non_blocking=True)
                        pv_dst.copy_(v0_ref, non_blocking=True)
                        ev_done = torch.cuda.Event()
                        ev_done.record(copy_stream)
                    inflight_d2h.append((ev_done, k0_ref, v0_ref))

                o = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).contiguous()
                q0, k0 = q[0], k[0]
                for qs in range(obs_start, N, CHUNK_Q):
                    qe = min(qs + CHUNK_Q, N)
                    C = qe - qs
                    sc_bf16 = torch.matmul(q0[:, qs:qe, :], k0.transpose(-1, -2)).contiguous()
                    wq_c = omega_all[qs - obs_start:qe - obs_start] if omega_all is not None else None
                    wpk_c = omega_pk[qs - obs_start:qe - obs_start] if omega_pk is not None else None
                    cuda_obs_stats_bf16(
                        sc_bf16, lse_buf[:, :C], wq_c, wpk_c,
                        cov_lr[l, r], cov2_lr[l, r], peak_lr[l, r],
                        packed.scaling, qs, first_chunk=(qs == obs_start),
                    )
                del q
                hidden = packed.prefill_post_attn(l, hidden, o)
                del o
                if l < K_gpu:
                    loop_kv[l][r] = (k[0].contiguous(), v[0].contiguous())
                del k, v
            fused_rmsnorm(hidden, packed.final_norm_w, packed.eps, out=hidden)

        logits = torch.matmul(hidden[:, -1:, :], packed.lm_head_w.t())
        del hidden, cos, sin, lse_buf, omega_all, omega_pk

        for ev_done, _, _ in inflight_d2h:
            ev_done.synchronize()
        inflight_d2h.clear()

        d6 = torch.empty((L, H, 2, N, 6), device=device, dtype=torch.float32)
        norm2_acc = torch.zeros((L, H, 2), device=device, dtype=torch.float64)
        for l in range(K_gpu):
            cuda_compute_6pair_abs_layer_bf16([loop_kv[l][r][0] for r in range(4)], d6[l], norm2_acc[l], kind=0, num_kinds=2)
            cuda_compute_6pair_abs_layer_bf16([loop_kv[l][r][1] for r in range(4)], d6[l], norm2_acc[l], kind=1, num_kinds=2)

        if n_spill > 0:
            slab_flat = self._kv_vec_slab.view(-1)
            need_stage_elems = 4 * flat_layer_elems
            pad_elems = self.n_pad_slots * HEAD_DIM
            if slab_flat.numel() >= pad_elems + need_stage_elems:
                base_e = pad_elems
                stage_k = [
                    slab_flat[base_e : base_e + flat_layer_elems].view(NUM_LOOPS, H, N, HEAD_DIM),
                    slab_flat[base_e + flat_layer_elems : base_e + 2 * flat_layer_elems].view(NUM_LOOPS, H, N, HEAD_DIM),
                ]
                stage_v = [
                    slab_flat[base_e + 2 * flat_layer_elems : base_e + 3 * flat_layer_elems].view(NUM_LOOPS, H, N, HEAD_DIM),
                    slab_flat[base_e + 3 * flat_layer_elems : base_e + 4 * flat_layer_elems].view(NUM_LOOPS, H, N, HEAD_DIM),
                ]
                aliased_stage = True
            else:
                stage_k = [torch.empty((NUM_LOOPS, H, N, HEAD_DIM), device=device, dtype=torch.bfloat16) for _ in range(2)]
                stage_v = [torch.empty((NUM_LOOPS, H, N, HEAD_DIM), device=device, dtype=torch.bfloat16) for _ in range(2)]
                for _t in stage_k + stage_v:
                    _t.record_stream(copy_stream)
                aliased_stage = False

            copy_stream.wait_stream(compute_stream)
            ev_h2d = [torch.cuda.Event(), torch.cuda.Event()]
            ev_comp = [torch.cuda.Event(), torch.cuda.Event()]
            with torch.cuda.stream(copy_stream):
                stage_k[0].copy_(self._spill_pool.layer_view(0, 0, N), non_blocking=True)
                stage_v[0].copy_(self._spill_pool.layer_view(0, 1, N), non_blocking=True)
                ev_h2d[0].record(copy_stream)
            for sl in range(n_spill):
                cur = sl & 1
                nxt = cur ^ 1
                if sl + 1 < n_spill:
                    with torch.cuda.stream(copy_stream):
                        if sl >= 1:
                            copy_stream.wait_event(ev_comp[nxt])
                        stage_k[nxt].copy_(self._spill_pool.layer_view(sl + 1, 0, N), non_blocking=True)
                        stage_v[nxt].copy_(self._spill_pool.layer_view(sl + 1, 1, N), non_blocking=True)
                        ev_h2d[nxt].record(copy_stream)
                compute_stream.wait_event(ev_h2d[cur])
                l = K_gpu + sl
                cuda_compute_6pair_abs_layer_bf16([stage_k[cur][r] for r in range(4)], d6[l], norm2_acc[l], kind=0, num_kinds=2)
                cuda_compute_6pair_abs_layer_bf16([stage_v[cur][r] for r in range(4)], d6[l], norm2_acc[l], kind=1, num_kinds=2)
                ev_comp[cur].record(compute_stream)
            compute_stream.wait_stream(copy_stream)
            if not aliased_stage:
                del stage_k, stage_v

        norm2 = (norm2_acc / float(4 * N)).to(torch.float32)
        del norm2_acc
        scale_lhk = torch.empty((L, H, 2), device=device, dtype=torch.float32)
        scale_lhk[:, :, 0] = float(self.k_scale) / norm2[:, :, 0].clamp_min(1e-6)
        scale_lhk[:, :, 1] = 1.0 / norm2[:, :, 1].clamp_min(1e-6)
        del norm2

        wK, wV, evict_cost, peak_lh = _build_weights_chunked(
            cov_lr, cov2_lr, peak_lr, eff_obs_q,
            k_weight_mode=self.k_weight_mode,
            peak_beta=self.peak_beta,
            peak_pool_k=self.peak_pool_k,
            sink_tokens=self.sink_tokens,
            evict_c=self.evict_c,
            evict_c2=self.evict_c2,
            evict_pk_support_gamma=self.evict_pk_support_gamma,
            evict_pk_c=self.evict_pk_c,
            loop_depth_gamma=self.loop_depth_gamma,
        )
        anchor_lhk = cuda_select_anchors_v4j(d6, wK, wV, sink_end=self.sink_tokens, restrict_23=self.restrict_23)

        # Offload read-only bundle cov/cov2/peak to CPU for long N so they don't duplicate GPU state!
        if self.park_state or (L * N > 500_000):
            cov_lr_s = cov_lr.cpu()
            cov2_lr_s = cov2_lr.cpu()
            peak_lr_s = peak_lr.cpu()
            del cov_lr, cov2_lr, peak_lr
        else:
            cov_lr_s, cov2_lr_s, peak_lr_s = cov_lr, cov2_lr, peak_lr

        return dict(
            N=N, logits=logits, loop_kv=loop_kv, K_gpu=K_gpu, n_spill=n_spill,
            cov_lr=cov_lr_s, cov2_lr=cov2_lr_s, peak_lr=peak_lr_s, eff_obs_q=eff_obs_q,
            d6=d6, scale_lhk=scale_lhk, wK=wK, wV=wV, evict_cost=evict_cost,
            peak_lh=peak_lh, anchor_lhk=anchor_lhk,
        )

    @torch.inference_mode()
    def _merge_centroids_online_gpu(self, avail, chosen, dropped, own_raw, d6_all, w_kind, kind: int):
        av = avail[:, :, kind, :]
        ch = chosen[:, :, kind, :]
        merges = (ch != 0) & (dropped[:, :, kind, :] != 0)
        if not bool(merges.any().item()):
            return
        ls, hs, ts = torch.nonzero(merges, as_tuple=True)
        M = int(ls.numel())
        av_m = av[ls, hs, ts]
        ch_m = ch[ls, hs, ts]
        os4 = own_raw[ls, hs, kind, ts]
        dt = d6_all[ls, hs, kind, ts]
        wt = w_kind[ls, hs, ts]
        bits = self._bits4[None, :]
        avail_b = ((av_m[:, None] & bits) != 0) & (os4 >= 0)
        kept_b = ((ch_m[:, None] & bits) != 0) & (os4 >= 0)

        dmat = torch.zeros((M, 4, 4), device=self.device, dtype=torch.float32)
        for pi, (i_p, j_p) in enumerate(_PAIRS):
            dmat[:, i_p, j_p] = dt[:, pi]
            dmat[:, j_p, i_p] = dt[:, pi]

        old_owner = torch.where(avail_b[:, None, :], dmat, 1e38).argmin(dim=-1)
        w_cell = torch.zeros((M, 4), device=self.device, dtype=torch.float32)
        for r_old in range(4):
            w_cell[:, r_old] = torch.where(old_owner == r_old, wt, 0.0).sum(dim=-1)
        owner = torch.where(kept_b[:, None, :], dmat, 1e38).argmin(dim=-1)
        for j in range(4):
            mem = avail_b & (owner == j)
            sel = kept_b[:, j] & (mem.sum(dim=-1) >= 2)
            if not bool(sel.any().item()):
                continue
            mem_s = mem[sel]
            os_s = os4[sel]
            dst_s = os_s[:, j]
            wf = torch.where(mem_s, w_cell[sel] + 1e-8, 0.0)
            wf = wf / wf.sum(dim=-1, keepdim=True).clamp_min(1e-18)
            safe_src = torch.where(mem_s, os_s, dst_s[:, None]).long()
            vs = self._kv_vec_slab[safe_src].float()
            self._kv_vec_slab[dst_s.long()] = (vs * wf.unsqueeze(-1)).sum(dim=1).to(torch.bfloat16)

    @torch.inference_mode()
    def _compress_req_gpu(self, b: int):
        W = len(self._pending_write_slots[b])
        st = self._gstates[b]
        if W == 0 or st is None:
            return
        L = self.num_layers
        H = NUM_HEADS
        device = self.device
        old_n = st['n']
        new_n = old_n + W
        N0 = st['N0']
        anchor_lhk = st['anchor_lhk']

        new_slots = np.empty((L, H, 2, W, 4), dtype=np.int32)
        for ti, (nk, nv) in enumerate(self._pending_write_slots[b]):
            new_slots[:, :, 0, ti, :] = np.transpose(nk, (0, 2, 1))
            new_slots[:, :, 1, ti, :] = np.transpose(nv, (0, 2, 1))
        self._pending_write_slots[b].clear()

        new_slots_t = torch.from_numpy(new_slots).to(device, non_blocking=True)
        nv_flat = self._kv_vec_slab[new_slots_t.reshape(-1).long()].float().view(-1, 4, HEAD_DIM)
        d6_new = torch.stack([(nv_flat[:, j] - nv_flat[:, i]).square().sum(-1) for i, j in _PAIRS], dim=-1)
        st['d6_gen'][:, :, :, old_n - N0 : new_n - N0, :].copy_(d6_new.view(L, H, 2, W, 6))
        del nv_flat, d6_new

        max_len_now = int(self.live_len_write[:, b, :].max().item())
        md = self.step_mass_delta[:, :, b, :, :max_len_now] * (4.0 * float(self.stats_stride))
        pk = self.peak_acc[:, b, :, :max_len_now]
        self.step_mass_delta[:, :, b, :, :max_len_now].zero_()

        nls_old = st['nls']
        live_pos_old = st['live_pos']
        max_lp = live_pos_old.shape[-1]
        inv_W = 1.0 / max(float(W), 1.0)

        if self.park_state:
            cov_cur = st['cov_lr'][:, :, :, :new_n].to(device, non_blocking=False)
            cov2_cur = st['cov2_lr'][:, :, :, :new_n].to(device, non_blocking=False)
            peak_cur = st['peak_lr'][:, :, :, :new_n].to(device, non_blocking=False)
        else:
            cov_cur = st['cov_lr'][:, :, :, :new_n]
            cov2_cur = st['cov2_lr'][:, :, :, :new_n]
            peak_cur = st['peak_lr'][:, :, :, :new_n]

        if max_lp > 0:
            idx_k = torch.arange(max_lp, device=device, dtype=torch.int32)[None, None, :]
            valid = idx_k < nls_old[:, :, None]
            pos = torch.where(valid, live_pos_old, 0).long()
            pos4 = pos[:, None, :, :].expand(L, NUM_LOOPS, H, max_lp)
            dm_old = torch.where(valid[:, None, :, :], md[:, :, :, :max_lp].double(), 0.0)
            dm2_old = torch.minimum(dm_old, (dm_old * dm_old) * inv_W)
            cov_cur.scatter_add_(3, pos4, dm_old)
            cov2_cur.scatter_add_(3, pos4, dm2_old)
            pk_old = torch.where(valid, pk[:, :, :max_lp], -1.0)[:, None, :, :].expand(L, NUM_LOOPS, H, max_lp)
            peak_cur.scatter_reduce_(3, pos4, pk_old, reduce='amax', include_self=True)

        t_off = (nls_old[:, :, None] + torch.arange(W, device=device, dtype=torch.int32)[None, None, :]).long()
        dm_new = md.gather(3, t_off[:, None, :, :].expand(L, NUM_LOOPS, H, W)).double()
        pk_new = pk.gather(2, t_off)[:, None, :, :].expand(L, NUM_LOOPS, H, W)
        cov_cur[:, :, :, old_n:new_n].copy_(dm_new)
        cov2_cur[:, :, :, old_n:new_n].copy_(torch.minimum(dm_new, (dm_new * dm_new) * inv_W))
        peak_cur[:, :, :, old_n:new_n].copy_(pk_new)

        new_cov_q = st['cov_queries'] + float(W)
        wK, wV, evict_cost, peak_lh = _build_weights_chunked(
            cov_cur if cov_cur.is_contiguous() else cov_cur.contiguous(),
            cov2_cur if cov2_cur.is_contiguous() else cov2_cur.contiguous(),
            peak_cur if peak_cur.is_contiguous() else peak_cur.contiguous(),
            new_cov_q,
            k_weight_mode=self.k_weight_mode,
            peak_beta=self.peak_beta,
            peak_pool_k=self.peak_pool_k,
            sink_tokens=self.sink_tokens,
            evict_c=self.evict_c,
            evict_c2=self.evict_c2,
            evict_pk_support_gamma=self.evict_pk_support_gamma,
            evict_pk_c=self.evict_pk_c,
            loop_depth_gamma=self.loop_depth_gamma,
        )
        if self.park_state:
            st['cov_lr'][:, :, :, :new_n].copy_(cov_cur.cpu())
            st['cov2_lr'][:, :, :, :new_n].copy_(cov2_cur.cpu())
            st['peak_lr'][:, :, :, :new_n].copy_(peak_cur.cpu())
            del cov_cur, cov2_cur, peak_cur

        st['mask'][:, :, :, old_n:new_n].fill_(15)
        avail = st['mask'][:, :, :, :new_n].contiguous()
        eligible = (avail[:, :, 0, :] != 0).to(torch.uint8).contiguous()

        d6_cur = torch.cat((self._cur_bun['d6'], st['d6_gen'][:, :, :, :new_n - N0, :]), dim=3).contiguous()
        sink_end = min(new_n, max(0, int(self.sink_tokens)))
        recent = min(new_n, max(int(self.recent_min), math.ceil(float(self.recent_frac) * new_n)))
        recent_start = new_n - recent
        br_eff = min(1.0, max(0.0, float(self._req_br[b])))
        total_budget_vecs = int(math.floor(L * NUM_LOOPS * H * 2 * new_n * br_eff))

        chosen = cuda_solve_v4_joint_k0(
            d6_cur, st['scale_lhk'], wK, wV, evict_cost, anchor_lhk,
            total_budget_vecs=total_budget_vecs,
            sink_end=sink_end, recent_start=recent_start,
            avail=avail, eligible=eligible,
            k_centroid=self.k_centroid, v_centroid=self.v_centroid,
            allow_evict=self.allow_evict, evict_additive=self.evict_additive,
            ws=self.gpu_ws,
        )
        del evict_cost, eligible

        dropped = avail & (~chosen)
        if self.park_state:
            st['own_raw'][:, :, :, old_n:new_n, :].copy_(new_slots_t.cpu())
            del new_slots_t
            own_cur = st['own_raw'][:, :, :, :new_n, :].to(device, non_blocking=False)
        else:
            st['own_raw'][:, :, :, old_n:new_n, :].copy_(new_slots_t)
            del new_slots_t
            own_cur = st['own_raw'][:, :, :, :new_n, :]

        if self.k_centroid:
            self._merge_centroids_online_gpu(avail, chosen, dropped, own_cur, d6_cur, wK, 0)
        if self.v_centroid:
            self._merge_centroids_online_gpu(avail, chosen, dropped, own_cur, d6_cur, wV, 1)
        del wK, wV, avail

        drop_bits = ((dropped[..., None] & self._bits4) != 0) & (own_cur >= 0)
        if bool(drop_bits.any().item()):
            freed = own_cur[drop_bits].cpu().numpy()
            own_cur[drop_bits] = -1
            self.vec_pool.push(freed)
        del dropped, drop_bits

        live_flags = (chosen[:, :, 0, :] != 0)
        nls_new = live_flags.sum(dim=-1, dtype=torch.int32)
        max_nl = int(nls_new.max().item())
        live_idx = torch.cumsum(live_flags.to(torch.int32), dim=-1, dtype=torch.int32) - live_flags.to(torch.int32)

        self.peak_acc[:, b, :, :max_len_now].zero_()
        live_pos_new = torch.full((L, H, max(1, max_nl)), -1, device=device, dtype=torch.int32)
        if max_nl > 0:
            ls_i, hs_i, ts_i = torch.nonzero(live_flags, as_tuple=True)
            dst_p = live_idx[ls_i, hs_i, ts_i].long()
            live_pos_new[ls_i, hs_i, dst_p] = ts_i.to(torch.int32)
            self.peak_acc[ls_i, b, hs_i, dst_p] = peak_lh[ls_i, hs_i, ts_i]

            M_live = int(ls_i.numel())
            dmat = torch.empty((M_live, 4, 4), device=device, dtype=torch.float32)
            for kind, route_buf in ((0, self.route_k), (1, self.route_v)):
                m_l = chosen[ls_i, hs_i, kind, ts_i]
                dt_l = d6_cur[ls_i, hs_i, kind, ts_i]
                os_l = own_cur[ls_i, hs_i, kind, ts_i]
                kept_b = (m_l[:, None] & self._bits4[None, :]) != 0
                dmat.zero_()
                for pi, (i_p, j_p) in enumerate(_PAIRS):
                    dmat[:, i_p, j_p] = dt_l[:, pi]
                    dmat[:, j_p, i_p] = dt_l[:, pi]
                dmat[:, self._arange4, self._arange4] = -1.0
                owner = torch.where(kept_b[:, None, :], dmat, 1e38).argmin(dim=-1)
                routed = os_l.gather(1, owner)
                route_buf[ls_i[:, None], self._arange4[None, :], b, hs_i[:, None], dst_p[:, None]] = routed
            del dmat

        if self.park_state:
            st['own_raw'][:, :, :, :new_n, :].copy_(own_cur.cpu())
            del own_cur

        if max_len_now > max_nl:
            self.peak_acc[:, b, :, max_nl:max_len_now].zero_()
        self.live_len_write[:, b, :].copy_(nls_new)
        self.live_len_attn[:, b, :].copy_(nls_new + 1)

        st['mask'][:, :, :, :new_n].copy_(chosen)
        st['n'] = new_n
        st['cov_queries'] = new_cov_q
        st['live_pos'] = live_pos_new
        st['nls'] = nls_new
        del chosen, d6_cur, peak_lh, live_flags, live_idx

    @torch.inference_mode()
    def run_tiers_from_bundle(
        self,
        bun: dict,
        arms: list[str],
        tier_map: dict[str, float],
        tail_ids: list[int],
        max_gen: int,
        until: list[str],
        tokenizer,
        eos: set[int],
        full_bpt: float,
        is_last_batch: bool = False,
    ) -> list[dict]:
        nb = len(arms)
        assert 1 <= nb <= self.B
        t0 = time.perf_counter()
        self.clear_batch_state()
        self._cur_bun = bun

        N = bun['N']
        L = self.num_layers
        H = NUM_HEADS
        device = self.device
        max_gen_tot = len(tail_ids) + max_gen
        S_max = min(self.max_len, N + max_gen_tot + 4)
        compute_stream = torch.cuda.current_stream(device)
        copy_stream = self._copy_stream

        sink_end = min(N, max(0, int(self.sink_tokens)))
        recent = min(N, max(int(self.recent_min), math.ceil(float(self.recent_frac) * N)))
        recent_start = N - recent

        d6 = bun['d6']; wK = bun['wK']; wV = bun['wV']
        peak_lh = bun['peak_lh']; anchor_lhk = bun['anchor_lhk']
        K_gpu = bun['K_gpu']; n_spill = bun['n_spill']
        loop_kv = bun['loop_kv']

        chosen_list = []
        live_idx_list = []
        vec_off_list = []
        nls_list = []
        max_nl_list = []
        slab_base_list = []
        pre_stats_list = []
        pre_pld_list = []
        pre_live_list = []

        anc_cpu = anchor_lhk.cpu().numpy()
        anc_k_hist = [int((anc_cpu[:, :, 0] == r).sum()) for r in range(4)]
        anc_v_hist = [int((anc_cpu[:, :, 1] == r).sum()) for r in range(4)]
        anc_diff_pct = round(100.0 * float((anc_cpu[:, :, 0] != anc_cpu[:, :, 1]).mean()), 1)

        cur_slab_off = self.n_pad_slots
        for b, arm in enumerate(arms):
            br = float(tier_map[arm])
            self._req_br[b] = br
            br_eff = min(1.0, max(0.0, br))
            total_budget_vecs = int(math.floor(L * NUM_LOOPS * H * 2 * N * br_eff))
            chosen = cuda_solve_v4_joint_k0(
                d6, bun['scale_lhk'], wK, wV, bun['evict_cost'], anchor_lhk,
                total_budget_vecs=total_budget_vecs,
                sink_end=sink_end, recent_start=recent_start,
                k_centroid=self.k_centroid, v_centroid=self.v_centroid,
                allow_evict=self.allow_evict, evict_additive=self.evict_additive,
                ws=self.gpu_ws,
            )
            slot_counts = self._pop_lut[chosen.long()]
            live_flags = (chosen[:, :, 0, :] != 0).to(torch.int32)
            nls = live_flags.sum(dim=-1)
            max_nl = int(nls.max().item())
            total_vecs = int(slot_counts.sum().item())
            k_slots = int(slot_counts[:, :, 0, :].sum().item())
            v_slots = int(slot_counts[:, :, 1, :].sum().item())
            if cur_slab_off + total_vecs > self.max_vecs:
                raise RuntimeError(f'Batched slab overflow: {cur_slab_off + total_vecs} > max_vecs={self.max_vecs}')

            live_idx = torch.cumsum(live_flags, dim=-1, dtype=torch.int32) - live_flags
            flat_sc = slot_counts.reshape(-1)
            vec_off = (torch.cumsum(flat_sc, dim=0) - flat_sc).reshape(L, H, 2, N).contiguous()
            del slot_counts, flat_sc

            chosen_list.append(chosen)
            live_idx_list.append(live_idx)
            vec_off_list.append(vec_off)
            nls_list.append(nls)
            max_nl_list.append(max_nl)
            slab_base_list.append(cur_slab_off)
            cur_slab_off += total_vecs

            live_pct = round(100.0 * float(live_flags.float().mean().item()), 2)
            kp = round(100.0 * k_slots / max(1, k_slots + v_slots), 1)
            pre_stats_list.append(dict(
                k_pct=kp, v_pct=round(100.0 - kp, 1),
                anc_k_hist=anc_k_hist, anc_v_hist=anc_v_hist, anc_diff_pct=anc_diff_pct,
            ))
            pre_pld_list.append(float((k_slots + v_slots) * VEC_BYTES) / float(full_bpt * N))
            pre_live_list.append(live_pct)
            del live_flags

        self.peak_acc.zero_()
        self.step_mass_delta.zero_()
        self.live_len_write.zero_()
        self.live_len_attn.fill_(1)
        self._kv_vec_slab[:self.n_pad_slots].zero_()
        for b in range(self.B):
            self.route_k[:, :, b, :, 0].fill_(int(self.pad_k_ids[b]))
            self.route_v[:, :, b, :, 0].fill_(int(self.pad_v_ids[b]))

        def _mat_layer_all_lanes(l_idx: int, ks_l, vs_l):
            for b in range(nb):
                mnl_b = max_nl_list[b]
                if self.B == 1:
                    cuda_materialize_and_route_layer_bf16(
                        ks_l, vs_l, chosen_list[b][l_idx], d6[l_idx], wK[l_idx], wV[l_idx], peak_lh[l_idx],
                        anchor_lhk[l_idx], live_idx_list[b][l_idx], vec_off_list[b][l_idx],
                        slab_base_offset=slab_base_list[b],
                        kv_vec_slab=self._kv_vec_slab,
                        route_k_l=self.route_k[l_idx, :, 0], route_v_l=self.route_v[l_idx, :, 0],
                        peak_acc_l=self.peak_acc[l_idx, 0], live_pos_l=None,
                        k_centroid=self.k_centroid, v_centroid=self.v_centroid,
                    )
                else:
                    cuda_materialize_and_route_layer_bf16(
                        ks_l, vs_l, chosen_list[b][l_idx], d6[l_idx], wK[l_idx], wV[l_idx], peak_lh[l_idx],
                        anchor_lhk[l_idx], live_idx_list[b][l_idx], vec_off_list[b][l_idx],
                        slab_base_offset=slab_base_list[b],
                        kv_vec_slab=self._kv_vec_slab,
                        route_k_l=self._tmp_rk, route_v_l=self._tmp_rv,
                        peak_acc_l=self.peak_acc[l_idx, b], live_pos_l=None,
                        k_centroid=self.k_centroid, v_centroid=self.v_centroid,
                    )
                    if mnl_b > 0:
                        self.route_k[l_idx, :, b, :, :mnl_b].copy_(self._tmp_rk[:, :, :mnl_b])
                        self.route_v[l_idx, :, b, :, :mnl_b].copy_(self._tmp_rv[:, :, :mnl_b])

        for l in range(K_gpu):
            _mat_layer_all_lanes(l, [loop_kv[l][r][0] for r in range(4)], [loop_kv[l][r][1] for r in range(4)])
            if is_last_batch:
                loop_kv[l] = None

        if n_spill > 0:
            free_b, _ = torch.cuda.mem_get_info(device)
            cached_free = max(0, torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device))
            layer_kv_b = NUM_LOOPS * 2 * H * N * HEAD_DIM * 2
            use_dbl = ((free_b + cached_free) >= 2 * layer_kv_b + int(2.2 * (1024 ** 3)))
            if use_dbl:
                stage_k = [torch.empty((NUM_LOOPS, H, N, HEAD_DIM), device=device, dtype=torch.bfloat16) for _ in range(2)]
                stage_v = [torch.empty((NUM_LOOPS, H, N, HEAD_DIM), device=device, dtype=torch.bfloat16) for _ in range(2)]
                for _t in stage_k + stage_v:
                    _t.record_stream(copy_stream)
                copy_stream.wait_stream(compute_stream)
                ev_h2d = [torch.cuda.Event(), torch.cuda.Event()]
                ev_comp = [torch.cuda.Event(), torch.cuda.Event()]
                with torch.cuda.stream(copy_stream):
                    stage_k[0].copy_(self._spill_pool.layer_view(0, 0, N), non_blocking=True)
                    stage_v[0].copy_(self._spill_pool.layer_view(0, 1, N), non_blocking=True)
                    ev_h2d[0].record(copy_stream)
                for sl in range(n_spill):
                    cur = sl & 1
                    nxt = cur ^ 1
                    if sl + 1 < n_spill:
                        with torch.cuda.stream(copy_stream):
                            if sl >= 1:
                                copy_stream.wait_event(ev_comp[nxt])
                            stage_k[nxt].copy_(self._spill_pool.layer_view(sl + 1, 0, N), non_blocking=True)
                            stage_v[nxt].copy_(self._spill_pool.layer_view(sl + 1, 1, N), non_blocking=True)
                            ev_h2d[nxt].record(copy_stream)
                    compute_stream.wait_event(ev_h2d[cur])
                    l = K_gpu + sl
                    _mat_layer_all_lanes(l, [stage_k[cur][r] for r in range(4)], [stage_v[cur][r] for r in range(4)])
                    ev_comp[cur].record(compute_stream)
                compute_stream.wait_stream(copy_stream)
                del stage_k, stage_v
            else:
                sk1 = torch.empty((NUM_LOOPS, H, N, HEAD_DIM), device=device, dtype=torch.bfloat16)
                sv1 = torch.empty((NUM_LOOPS, H, N, HEAD_DIM), device=device, dtype=torch.bfloat16)
                for sl in range(n_spill):
                    sk1.copy_(self._spill_pool.layer_view(sl, 0, N), non_blocking=False)
                    sv1.copy_(self._spill_pool.layer_view(sl, 1, N), non_blocking=False)
                    l = K_gpu + sl
                    _mat_layer_all_lanes(l, [sk1[r] for r in range(4)], [sv1[r] for r in range(4)])
                del sk1, sv1

        if is_last_batch:
            bun['wK'] = bun['wV'] = bun['evict_cost'] = bun['peak_lh'] = None

        self.vec_pool.stack[:] = self._init_stack
        self.vec_pool.top = self.max_vecs - cur_slab_off

        for b in range(nb):
            chosen = chosen_list[b]
            live_idx = live_idx_list[b]
            vec_off = vec_off_list[b]
            nls = nls_list[b]
            max_nl = max_nl_list[b]
            sbase = slab_base_list[b]

            self.live_len_write[:, b, :].copy_(nls)
            self.live_len_attn[:, b, :].copy_(nls + 1)

            mask_g = torch.empty((L, H, 2, S_max), device=device, dtype=torch.uint8)
            mask_g[:, :, :, :N].copy_(chosen)
            d6_gen = torch.empty((L, H, 2, max(1, S_max - N), 6), device=device, dtype=torch.float32)

            if self.park_state:
                cov_s = torch.empty((L, NUM_LOOPS, H, S_max), dtype=torch.float64)
                cov_s[:, :, :, :N].copy_(bun['cov_lr'])
                cov2_s = torch.empty((L, NUM_LOOPS, H, S_max), dtype=torch.float64)
                cov2_s[:, :, :, :N].copy_(bun['cov2_lr'])
                peak_s = torch.empty((L, NUM_LOOPS, H, S_max), dtype=torch.float32)
                peak_s[:, :, :, :N].copy_(bun['peak_lr'])
                own_s = torch.full((L, H, 2, S_max, 4), -1, dtype=torch.int32)
                for l in range(L):
                    off_rl = self._bit_off_lut[chosen[l].long()].to(torch.int32)
                    vo_l = vec_off[l].to(torch.int32).unsqueeze(-1)
                    own_s[l, :, :, :N, :].copy_(torch.where(off_rl >= 0, sbase + vo_l + off_rl, -1).cpu())
            else:
                cov_s = torch.empty((L, NUM_LOOPS, H, S_max), device=device, dtype=torch.float64)
                cov_s[:, :, :, :N].copy_(bun['cov_lr'], non_blocking=True)
                cov2_s = torch.empty((L, NUM_LOOPS, H, S_max), device=device, dtype=torch.float64)
                cov2_s[:, :, :, :N].copy_(bun['cov2_lr'], non_blocking=True)
                peak_s = torch.empty((L, NUM_LOOPS, H, S_max), device=device, dtype=torch.float32)
                peak_s[:, :, :, :N].copy_(bun['peak_lr'], non_blocking=True)
                own_s = torch.full((L, H, 2, S_max, 4), -1, device=device, dtype=torch.int32)
                for l in range(L):
                    off_rl = self._bit_off_lut[chosen[l].long()].to(torch.int32)
                    vo_l = vec_off[l].to(torch.int32).unsqueeze(-1)
                    own_s[l, :, :, :N, :] = torch.where(off_rl >= 0, sbase + vo_l + off_rl, -1)

            live_pos_g = torch.full((L, H, max(1, max_nl)), -1, device=device, dtype=torch.int32)
            if max_nl > 0:
                live_f = (chosen[:, :, 0, :] != 0)
                ls_i, hs_i, ts_i = torch.nonzero(live_f, as_tuple=True)
                dst_p = live_idx[ls_i, hs_i, ts_i].long()
                live_pos_g[ls_i, hs_i, dst_p] = ts_i.to(torch.int32)
                del live_f

            self._gstates[b] = dict(
                n=N, N0=N, cov_queries=bun['eff_obs_q'], mask=mask_g, own_raw=own_s,
                anchor_lhk=anchor_lhk, cov_lr=cov_s, cov2_lr=cov2_s, peak_lr=peak_s,
                scale_lhk=bun['scale_lhk'], d6_gen=d6_gen, live_pos=live_pos_g, nls=nls,
            )
            chosen_list[b] = live_idx_list[b] = vec_off_list[b] = None

        del chosen_list, live_idx_list, vec_off_list, nls_list

        n_per_req = L * NUM_LOOPS * H
        cur_pos = np.ones(self.B, dtype=np.int64)
        cur_pos[:nb] = N
        cur_toks = np.zeros(self.B, dtype=np.int64)
        steps_since_comp = 0

        wk_np = self._pin_wk.numpy()
        wv_np = self._pin_wv.numpy()
        tok_np = self._pin_tok.numpy()
        pos_np = self._pin_pos.numpy()

        def _replay_one_step(active_mask: list[bool]) -> np.ndarray:
            for b in range(self.B):
                if b < nb and active_mask[b]:
                    sk = self.vec_pool.pop(n_per_req).reshape(L, NUM_LOOPS, H)
                    sv = self.vec_pool.pop(n_per_req).reshape(L, NUM_LOOPS, H)
                    wk_np[:, :, b, :] = sk
                    wv_np[:, :, b, :] = sv
                    self._pending_write_slots[b].append((sk, sv))
                else:
                    wk_np[:, :, b, :] = self.pad_k_ids[b]
                    wv_np[:, :, b, :] = self.pad_v_ids[b]
                    self.live_len_write[:, b, :].zero_()
                    self.live_len_attn[:, b, :].fill_(1)
            tok_np[:, 0] = cur_toks
            pos_np[:, 0] = cur_pos
            self.static_tok.copy_(self._pin_tok, non_blocking=True)
            self.static_pos_ids.copy_(self._pin_pos, non_blocking=True)
            self.static_write_k.copy_(self._pin_wk, non_blocking=True)
            self.static_write_v.copy_(self._pin_wv, non_blocking=True)
            self.graph_stat.replay()
            return self.static_next_tok.cpu().numpy()

        if tail_ids:
            all_active = [True] * nb
            next_toks = None
            for tid_t in tail_ids:
                cur_toks[:nb] = int(tid_t)
                next_toks = _replay_one_step(all_active)
                cur_pos[:nb] += 1
                steps_since_comp += 1
                if steps_since_comp >= self.compress_interval:
                    for b in range(nb):
                        self._compress_req_gpu(b)
                    steps_since_comp = 0
            cur_toks[:nb] = next_toks[:nb]
        else:
            first_tid = int(bun['logits'][:, -1].argmax(-1).item())
            cur_toks[:nb] = first_tid

        gens = [[] for _ in range(nb)]
        done = [False] * nb
        for b in range(nb):
            tid = int(cur_toks[b])
            gens[b].append(tid)
            if tid in eos or max_gen <= 1:
                done[b] = True
            elif until:
                txt_chk = tokenizer.decode(gens[b][-24:], skip_special_tokens=False)
                if any(u and u in txt_chk for u in until):
                    done[b] = True
            if done[b] and len(self._pending_write_slots[b]) > 0:
                self._compress_req_gpu(b)

        step_idx = 0
        while (not all(done)) and (step_idx + 1 < max_gen):
            active_m = [not done[b] for b in range(nb)]
            next_toks = _replay_one_step(active_m)
            step_idx += 1
            steps_since_comp += 1

            for b in range(nb):
                if done[b]:
                    continue
                cur_pos[b] += 1
                tid = int(next_toks[b])
                cur_toks[b] = tid
                gens[b].append(tid)
                if tid in eos or len(gens[b]) >= max_gen:
                    done[b] = True
                elif until:
                    txt_chk = tokenizer.decode(gens[b][-24:], skip_special_tokens=False)
                    if any(u and u in txt_chk for u in until):
                        done[b] = True
                if done[b] and len(self._pending_write_slots[b]) > 0:
                    self._compress_req_gpu(b)

            if steps_since_comp >= self.compress_interval:
                for b in range(nb):
                    if (not done[b]) and len(self._pending_write_slots[b]) > 0:
                        self._compress_req_gpu(b)
                steps_since_comp = 0

        elapsed = time.perf_counter() - t0
        outs = []
        for b, arm in enumerate(arms):
            if (not done[b]) and len(self._pending_write_slots[b]) > 0:
                self._compress_req_gpu(b)
            st = self._gstates[b]
            n_cur = st['n']
            end_mask = st['mask'][:, :, :, :n_cur]
            end_ks = int(self._pop_lut[end_mask[:, :, 0, :].long()].sum().item())
            end_vs = int(self._pop_lut[end_mask[:, :, 1, :].long()].sum().item())
            end_ln = int((end_mask[:, :, 0, :] != 0).sum().item())
            ex_k = max(0, end_ks - end_ln)
            ex_v = max(0, end_vs - end_ln)
            end_pld = float((end_ks + end_vs) * VEC_BYTES) / float(full_bpt * max(1, n_cur))
            end_live = 100.0 * float((end_mask[:, :, 0, :] != 0).float().mean().item())
            end_kp = round(100.0 * end_ks / max(1, end_ks + end_vs), 1)
            end_ekp = round(100.0 * ex_k / max(1, ex_k + ex_v), 1)
            outs.append(dict(
                arm=arm,
                br=float(tier_map[arm]),
                gen=gens[b],
                pre_payload=pre_pld_list[b],
                end_payload=end_pld,
                pre_live=pre_live_list[b],
                end_live=end_live,
                pre_stats=pre_stats_list[b],
                end_k_pct=end_kp,
                end_v_pct=round(100.0 - end_kp, 1),
                end_extra_k_pct=end_ekp,
                seconds=round(elapsed / nb, 3),
            ))

        self.clear_batch_state()
        return outs


@torch.inference_mode()
def run_v4_pure_gpu_fallback(
    packed: PackedOuroBackbone,
    it: dict,
    ds: str,
    miss_arms: list[str],
    tier_map: dict[str, float],
    tokenizer,
    eos: set[int],
    full_bpt: float,
    results_root: Path,
    worker_id: int,
    spill_pool: FastSpillPool,
    v4_kw: dict,
    max_batch_tiers: int = 3,
    verbose_timing: bool = False,
):
    """100% Pure-GPU Prefill + Exact GPU Solver + FUSED MULTI-TIER MATERIALIZE + BATCHED CUDA-GRAPH DECODE!

    Packs multiple compression tiers (`B=3` `[80,82.5,90]` + `B=2` `[75,85]` at 32K, `B=2` at 49K!)
    into ONE H2D materialize pass + ONE whole-step `B`-tier CUDA Graph -> 2.8x-4.5x faster than B=1!
    Falls back cleanly to Hybrid-HBM partial-slab ONLY when a single tier exceeds VRAM (e.g. 2.6B 65K@50%).
    """
    device = packed.lm_head_w.device
    L = int(packed.num_layers)
    H = NUM_HEADS
    ids = torch.tensor([it['context_ids']], device=device, dtype=torch.long)
    N = int(ids.shape[1])
    tail_ids = list(it.get('tail_ids', []))
    max_gen = int(it['max_gen'])
    until = list(it.get('until', []))
    t_stage0 = time.perf_counter()

    # 1. Pure-GPU Prefill + Fused CUDA Obs Stats + Partial-Pinned Async D2H
    cov_lr = torch.empty((L, NUM_LOOPS, H, N), device=device, dtype=torch.float64)
    cov2_lr = torch.empty((L, NUM_LOOPS, H, N), device=device, dtype=torch.float64)
    peak_lr = torch.empty((L, NUM_LOOPS, H, N), device=device, dtype=torch.float32)

    W_obs = min(512, N)
    obs_start = N - W_obs
    max_c_by_mem = max(128, (134_217_728 // max(1, H * N * 2)) // 128 * 128)
    CHUNK_Q = min(512, W_obs, max_c_by_mem)
    lse_buf = torch.empty((H, CHUNK_Q), device=device, dtype=torch.float32)

    q_age = torch.arange(W_obs - 1, -1, -1, device=device, dtype=torch.float32)
    omega_raw = torch.pow(2.0, -q_age / 64.0) + 0.15
    omega_all = (omega_raw / omega_raw.mean().clamp_min(1e-8)).contiguous()
    omega_pk = torch.pow((omega_raw / omega_raw.max().clamp_min(1e-8)).clamp_min(1e-8), 0.50).contiguous()
    eff_obs_q = float(W_obs)

    free_os, _ = torch.cuda.mem_get_info(device)
    cached_free = max(0, torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device))
    true_free = free_os + cached_free

    layer_kv_bytes = NUM_LOOPS * 2 * H * N * HEAD_DIM * 2
    d6_bytes = L * H * 2 * N * 6 * 4
    weights_bytes = L * H * N * (4 * 4 * 2 + 4 * 2)
    act_bytes = max(int(0.8 * (1024 ** 3)), N * 2048 * 2 * 10)
    full_kv_bytes = L * layer_kv_bytes

    # Decide K_gpu: keep GPU-resident layers when they leave room for batched slabs (~22-24 GiB);
    # for 32K/49K/65K heavy slabs, keep K_gpu = 0 so the full 33.5 GiB HBM fits B=3/B=2 slabs!
    est_target_slab = min(int(full_kv_bytes * sum(float(tier_map[a]) for a in miss_arms)), int(24.0 * (1024 ** 3)))
    avail_with_slab = true_free - (d6_bytes + weights_bytes + act_bytes + est_target_slab + int(3.5 * (1024 ** 3)))
    if avail_with_slab >= L * layer_kv_bytes:
        K_gpu = L
    elif avail_with_slab >= 4 * layer_kv_bytes:
        K_gpu = max(0, min(L - 1, int((avail_with_slab - 2 * layer_kv_bytes) // max(1, layer_kv_bytes))))
    else:
        K_gpu = 0
    n_spill = L - K_gpu

    pos_ids = torch.arange(N, device=device).unsqueeze(0)
    hidden = packed.embed_tokens(ids)
    cos, sin = packed.rotary_emb(hidden, pos_ids)

    loop_kv = [[None] * NUM_LOOPS for _ in range(K_gpu)]
    if n_spill > 0:
        spill_pool.prepare(n_spill, N)
    compute_stream = torch.cuda.current_stream(device)
    copy_stream = torch.cuda.Stream(device=device)
    inflight_d2h = []

    for r in range(NUM_LOOPS):
        for l in range(L):
            q, k, v = packed.prefill_qkv(l, hidden)
            q, k = _apply_rope(q, k, cos, sin)

            if l >= K_gpu:
                if len(inflight_d2h) >= 2:
                    old_ev, _, _ = inflight_d2h.pop(0)
                    old_ev.synchronize()
                ev_ready = torch.cuda.Event()
                ev_ready.record(compute_stream)
                k0_ref = k[0].contiguous()
                v0_ref = v[0].contiguous()
                k0_ref.record_stream(copy_stream)
                v0_ref.record_stream(copy_stream)
                sl = l - K_gpu
                pk_dst = spill_pool.layer_view(sl, 0, N)[r]
                pv_dst = spill_pool.layer_view(sl, 1, N)[r]
                with torch.cuda.stream(copy_stream):
                    copy_stream.wait_event(ev_ready)
                    pk_dst.copy_(k0_ref, non_blocking=True)
                    pv_dst.copy_(v0_ref, non_blocking=True)
                    ev_done = torch.cuda.Event()
                    ev_done.record(copy_stream)
                inflight_d2h.append((ev_done, k0_ref, v0_ref))

            o = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).contiguous()
            q0, k0 = q[0], k[0]
            for qs in range(obs_start, N, CHUNK_Q):
                qe = min(qs + CHUNK_Q, N)
                C = qe - qs
                sc_bf16 = torch.matmul(q0[:, qs:qe, :], k0.transpose(-1, -2)).contiguous()
                wq_c = omega_all[qs - obs_start:qe - obs_start]
                wpk_c = omega_pk[qs - obs_start:qe - obs_start]
                cuda_obs_stats_bf16(
                    sc_bf16, lse_buf[:, :C], wq_c, wpk_c,
                    cov_lr[l, r], cov2_lr[l, r], peak_lr[l, r],
                    packed.scaling, qs, first_chunk=(qs == obs_start),
                )
            del q
            hidden = packed.prefill_post_attn(l, hidden, o)
            del o
            if l < K_gpu:
                loop_kv[l][r] = (k[0].contiguous(), v[0].contiguous())
            del k, v
        fused_rmsnorm(hidden, packed.final_norm_w, packed.eps, out=hidden)

    prefill_logits = torch.matmul(hidden[:, -1:, :], packed.lm_head_w.t())
    del hidden, cos, sin, lse_buf, omega_all, omega_pk

    for ev_done, _, _ in inflight_d2h:
        ev_done.synchronize()
    inflight_d2h.clear()
    t_prefill = time.perf_counter() - t_stage0

    # 2. Pure-GPU 6-Pair Distances + Exact Weights + Anchors
    t_d6_0 = time.perf_counter()
    d6 = torch.empty((L, H, 2, N, 6), device=device, dtype=torch.float32)
    norm2_acc = torch.zeros((L, H, 2), device=device, dtype=torch.float64)
    for l in range(K_gpu):
        cuda_compute_6pair_abs_layer_bf16([loop_kv[l][r][0] for r in range(4)], d6[l], norm2_acc[l], kind=0, num_kinds=2)
        cuda_compute_6pair_abs_layer_bf16([loop_kv[l][r][1] for r in range(4)], d6[l], norm2_acc[l], kind=1, num_kinds=2)

    if n_spill > 0:
        stage_k = [torch.empty((NUM_LOOPS, H, N, HEAD_DIM), device=device, dtype=torch.bfloat16) for _ in range(2)]
        stage_v = [torch.empty((NUM_LOOPS, H, N, HEAD_DIM), device=device, dtype=torch.bfloat16) for _ in range(2)]
        for _t in stage_k + stage_v:
            _t.record_stream(copy_stream)
        copy_stream.wait_stream(compute_stream)
        ev_h2d = [torch.cuda.Event(), torch.cuda.Event()]
        ev_comp = [torch.cuda.Event(), torch.cuda.Event()]
        with torch.cuda.stream(copy_stream):
            stage_k[0].copy_(spill_pool.layer_view(0, 0, N), non_blocking=True)
            stage_v[0].copy_(spill_pool.layer_view(0, 1, N), non_blocking=True)
            ev_h2d[0].record(copy_stream)
        for sl in range(n_spill):
            cur = sl & 1
            nxt = cur ^ 1
            if sl + 1 < n_spill:
                with torch.cuda.stream(copy_stream):
                    if sl >= 1:
                        copy_stream.wait_event(ev_comp[nxt])
                    stage_k[nxt].copy_(spill_pool.layer_view(sl + 1, 0, N), non_blocking=True)
                    stage_v[nxt].copy_(spill_pool.layer_view(sl + 1, 1, N), non_blocking=True)
                    ev_h2d[nxt].record(copy_stream)
            compute_stream.wait_event(ev_h2d[cur])
            l = K_gpu + sl
            cuda_compute_6pair_abs_layer_bf16([stage_k[cur][r] for r in range(4)], d6[l], norm2_acc[l], kind=0, num_kinds=2)
            cuda_compute_6pair_abs_layer_bf16([stage_v[cur][r] for r in range(4)], d6[l], norm2_acc[l], kind=1, num_kinds=2)
            ev_comp[cur].record(compute_stream)
        compute_stream.wait_stream(copy_stream)
        del stage_k, stage_v

    norm2 = (norm2_acc / float(4 * N)).to(torch.float32)
    del norm2_acc
    scale_lhk = torch.empty((L, H, 2), device=device, dtype=torch.float32)
    scale_lhk[:, :, 0] = float(v4_kw.get('k_scale', 3.5)) / norm2[:, :, 0].clamp_min(1e-6)
    scale_lhk[:, :, 1] = 1.0 / norm2[:, :, 1].clamp_min(1e-6)
    del norm2

    wK, wV, evict_cost, peak_lh = _build_weights_chunked(
        cov_lr, cov2_lr, peak_lr, eff_obs_q,
        k_weight_mode=v4_kw.get('k_weight_mode', 'mass'),
        peak_beta=v4_kw.get('peak_beta', 0.15),
        peak_pool_k=v4_kw.get('peak_pool_k', 15),
        sink_tokens=v4_kw.get('sink_tokens', 4),
        evict_c=v4_kw.get('evict_c', 0.0),
        evict_c2=v4_kw.get('evict_c2', 2.0),
        evict_pk_support_gamma=v4_kw.get('evict_pk_support_gamma', 1.0),
        evict_pk_c=v4_kw.get('evict_pk_c', 64.0),
        loop_depth_gamma=v4_kw.get('loop_depth_gamma', 0.0),
    )
    del cov_lr, cov2_lr, peak_lr
    anchor_lhk = cuda_select_anchors_v4j(
        d6, wK, wV, sink_end=v4_kw.get('sink_tokens', 4), restrict_23=v4_kw.get('restrict_23', False),
    )

    anc_cpu = anchor_lhk.cpu().numpy()
    anc_k_hist = [int((anc_cpu[:, :, 0] == r).sum()) for r in range(4)]
    anc_v_hist = [int((anc_cpu[:, :, 1] == r).sum()) for r in range(4)]
    anc_diff_pct = round(100.0 * float((anc_cpu[:, :, 0] != anc_cpu[:, :, 1]).mean()), 1)

    sink_end = min(N, max(0, int(v4_kw.get('sink_tokens', 4))))
    recent = min(N, max(int(v4_kw.get('recent_min', 16)), math.ceil(float(v4_kw.get('recent_frac', 0.05)) * N)))
    recent_start = N - recent
    pop_lut = _get_popcount_lut(device)
    gpu_ws = PrismKVGPUSolverWorkspace(L * H * N, device)
    k_cent = bool(v4_kw.get('k_centroid', False))
    v_cent = bool(v4_kw.get('v_centroid', True))
    allow_evict = bool(v4_kw.get('allow_evict', True))
    evict_add = int(v4_kw.get('evict_additive', 3))

    # 3. Solve ALL tiers on GPU (~25 ms each!), then free solver workspace & evict_cost!
    solved_map = {}
    for arm in miss_arms:
        br = float(tier_map[arm])
        bud = int(math.floor(L * NUM_LOOPS * H * 2 * N * min(1.0, max(0.0, br))))
        chosen = cuda_solve_v4_joint_k0(
            d6, scale_lhk, wK, wV, evict_cost, anchor_lhk,
            total_budget_vecs=bud, sink_end=sink_end, recent_start=recent_start,
            k_centroid=k_cent, v_centroid=v_cent, allow_evict=allow_evict,
            evict_additive=evict_add, ws=gpu_ws,
        )
        solved_map[arm] = (br, chosen.cpu())
    del gpu_ws, evict_cost, scale_lhk
    torch.cuda.empty_cache()
    t_d6_solve = time.perf_counter() - t_d6_0

    max_steps_tot = len(tail_ids) + max_gen + 2
    n_step_l = L * NUM_LOOPS * H

    # Park d6/wK/wV/peak_lh on CPU so ALL ~33.5 GiB VRAM is free for Batched Multi-Tier HBM slabs!
    d6_host = d6.cpu(); wK_host = wK.cpu(); wV_host = wV.cpu(); pk_host = peak_lh.cpu()
    del d6, wK, wV, peak_lh
    torch.cuda.empty_cache()

    # 4. Pack tiers into optimal B-tier sub-batches that fit cleanly in HBM!
    free_avail_b, _ = torch.cuda.mem_get_info(device)
    # Leave ~3.2 GiB headroom (buffers, workspace, 1-layer H2D staging, graph private pool)
    usable_b = max(0, int(free_avail_b) - (layer_kv_bytes if n_spill > 0 else 0) - int(3.4 * (1024 ** 3)))
    # Approximate bytes per unit of budget_ratio (slab + routes + decode extra)
    route_per_tier_b = L * NUM_LOOPS * H * (N + max_steps_tot) * 4 * 2 + max_steps_tot * n_step_l * 2 * VEC_BYTES
    # Estimate max sum_br that fits safely with up to `max_batch_tiers` routes
    max_b_use = max(1, min(int(max_batch_tiers), len(miss_arms)))
    est_max_sum_br = max(0.0, (usable_b - max_b_use * route_per_tier_b) / max(1.0, float(full_kv_bytes)))
    if est_max_sum_br >= 0.25 and max_b_use > 1:
        sub_batches = plan_tier_subbatches(miss_arms, tier_map, max_b=max_b_use, max_sum_br=est_max_sum_br)
    else:
        sub_batches = [[a] for a in sorted(miss_arms, key=lambda x: -float(tier_map[x]))]

    t_sub_logs = []
    # Run lighter sub-batches first and heaviest (e.g. 50% Fast-Path 2) LAST so spill_pool can be freed before P2 decode!
    batch_queue = sorted(sub_batches, key=lambda b_arms: sum(float(tier_map[a]) for a in b_arms))
    while batch_queue:
        sub_arms = batch_queue.pop(0)
        t0 = time.perf_counter()
        nb = len(sub_arms)
        is_last_batch = (len(batch_queue) == 0)

        chosen_list = []
        live_idx_list = []
        vec_off_list = []
        nls_list = []
        mnl_list = []
        slab_base_list = []
        tier_meta = []
        layer_vec_counts_0 = None

        cur_off = 0
        for b_i, arm in enumerate(sub_arms):
            br, chosen_cpu = solved_map[arm]
            chosen = chosen_cpu.to(device, non_blocking=False)
            slot_counts = pop_lut[chosen.long()]
            live_flags = (chosen[:, :, 0, :] != 0).to(torch.int32)
            nls = live_flags.sum(dim=-1)
            mnl_b = int(nls.max().item())
            t_vecs = int(slot_counts.sum().item())
            pk_s = int(slot_counts[:, :, 0, :].sum().item())
            pv_s = int(slot_counts[:, :, 1, :].sum().item())
            live_idx = torch.cumsum(live_flags, dim=-1, dtype=torch.int32) - live_flags
            flat_sc = slot_counts.reshape(-1)
            vec_off = (torch.cumsum(flat_sc, dim=0) - flat_sc).reshape(L, H, 2, N).contiguous()
            if nb == 1:
                layer_vec_counts_0 = slot_counts.sum(dim=(1, 2, 3)).cpu().numpy()

            chosen_list.append(chosen)
            live_idx_list.append(live_idx)
            vec_off_list.append(vec_off)
            nls_list.append(nls)
            mnl_list.append(mnl_b)
            slab_base_list.append(cur_off)
            cur_off += t_vecs
            tier_meta.append(dict(
                arm=arm, br=br, total_vecs=t_vecs,
                pre_pld=float(t_vecs * VEC_BYTES) / float(full_bpt * N),
                pre_live=100.0 * float(live_flags.float().mean().item()),
                pre_kp=round(100.0 * pk_s / max(1, pk_s + pv_s), 1),
            ))
            del slot_counts, flat_sc, live_flags

        total_vecs_all = cur_off
        mnl_max = max(mnl_list) if mnl_list else 0
        cap_route = mnl_max + max_steps_tot + 2
        n_step_nb = L * NUM_LOOPS * nb * H
        extra_vecs_nb = max_steps_tot * n_step_nb * 2

        torch.cuda.empty_cache()
        free_b, _ = torch.cuda.mem_get_info(device)
        need_fast_b = (
            (total_vecs_all + extra_vecs_nb + 2 * n_step_nb) * VEC_BYTES
            + L * NUM_LOOPS * nb * H * cap_route * 4 * 2
            + (layer_kv_bytes if n_spill > 0 else 0)
        )
        use_fast_cuda = (mnl_max > 0 and total_vecs_all > 0 and need_fast_b <= max(0, int(free_b) - int(1.8 * (1024 ** 3))))

        if (not use_fast_cuda) and nb > 1:
            # Auto-split sub-batch cleanly if actual mnl/extra_vecs slightly exceeded VRAM estimate
            mid = max(1, nb // 2)
            batch_queue = [sub_arms[:mid], sub_arms[mid:]] + batch_queue
            del chosen_list, live_idx_list, vec_off_list, nls_list
            torch.cuda.empty_cache()
            continue

        if use_fast_cuda:
            vec_gpu = torch.empty((total_vecs_all + extra_vecs_nb + 2 * n_step_nb, HEAD_DIM), device=device, dtype=torch.bfloat16)
            rk_g = torch.zeros((L, NUM_LOOPS, nb, H, cap_route), device=device, dtype=torch.int32)
            rv_g = torch.zeros((L, NUM_LOOPS, nb, H, cap_route), device=device, dtype=torch.int32)
            tmp_rk = torch.empty((NUM_LOOPS, H, cap_route), device=device, dtype=torch.int32) if nb > 1 else None
            tmp_rv = torch.empty((NUM_LOOPS, H, cap_route), device=device, dtype=torch.int32) if nb > 1 else None

            def _mat_layer_fb(l_idx: int, ks_l, vs_l):
                d6_l = d6_host[l_idx].to(device, non_blocking=False)
                wk_l = wK_host[l_idx].to(device, non_blocking=False)
                wv_l = wV_host[l_idx].to(device, non_blocking=False)
                pk_l = pk_host[l_idx].to(device, non_blocking=False)
                for b_i in range(nb):
                    if nb == 1:
                        cuda_materialize_and_route_layer_bf16(
                            ks_l, vs_l, chosen_list[0][l_idx], d6_l, wk_l, wv_l, pk_l,
                            anchor_lhk[l_idx], live_idx_list[0][l_idx], vec_off_list[0][l_idx],
                            slab_base_offset=slab_base_list[0], kv_vec_slab=vec_gpu,
                            route_k_l=rk_g[l_idx, :, 0], route_v_l=rv_g[l_idx, :, 0],
                            peak_acc_l=None, live_pos_l=None,
                            k_centroid=k_cent, v_centroid=v_cent,
                        )
                    else:
                        cuda_materialize_and_route_layer_bf16(
                            ks_l, vs_l, chosen_list[b_i][l_idx], d6_l, wk_l, wv_l, pk_l,
                            anchor_lhk[l_idx], live_idx_list[b_i][l_idx], vec_off_list[b_i][l_idx],
                            slab_base_offset=slab_base_list[b_i], kv_vec_slab=vec_gpu,
                            route_k_l=tmp_rk, route_v_l=tmp_rv,
                            peak_acc_l=None, live_pos_l=None,
                            k_centroid=k_cent, v_centroid=v_cent,
                        )
                        mb = mnl_list[b_i]
                        if mb > 0:
                            rk_g[l_idx, :, b_i, :, :mb].copy_(tmp_rk[:, :, :mb])
                            rv_g[l_idx, :, b_i, :, :mb].copy_(tmp_rv[:, :, :mb])
                del d6_l, wk_l, wv_l, pk_l

            t_mat0 = time.perf_counter()
            for l in range(K_gpu):
                _mat_layer_fb(l, [loop_kv[l][r][0] for r in range(4)], [loop_kv[l][r][1] for r in range(4)])
                if is_last_batch:
                    loop_kv[l] = None

            if n_spill > 0:
                free_m, _ = torch.cuda.mem_get_info(device)
                use_dbl = (free_m >= 2 * layer_kv_bytes + int(1.6 * (1024 ** 3)))
                if use_dbl:
                    sk = [torch.empty((NUM_LOOPS, H, N, HEAD_DIM), device=device, dtype=torch.bfloat16) for _ in range(2)]
                    sv = [torch.empty((NUM_LOOPS, H, N, HEAD_DIM), device=device, dtype=torch.bfloat16) for _ in range(2)]
                    for _t in sk + sv:
                        _t.record_stream(copy_stream)
                    copy_stream.wait_stream(compute_stream)
                    ev_h2d = [torch.cuda.Event(), torch.cuda.Event()]
                    ev_comp = [torch.cuda.Event(), torch.cuda.Event()]
                    with torch.cuda.stream(copy_stream):
                        sk[0].copy_(spill_pool.layer_view(0, 0, N), non_blocking=True)
                        sv[0].copy_(spill_pool.layer_view(0, 1, N), non_blocking=True)
                        ev_h2d[0].record(copy_stream)
                    for sl in range(n_spill):
                        cur = sl & 1
                        nxt = cur ^ 1
                        if sl + 1 < n_spill:
                            with torch.cuda.stream(copy_stream):
                                if sl >= 1:
                                    copy_stream.wait_event(ev_comp[nxt])
                                sk[nxt].copy_(spill_pool.layer_view(sl + 1, 0, N), non_blocking=True)
                                sv[nxt].copy_(spill_pool.layer_view(sl + 1, 1, N), non_blocking=True)
                                ev_h2d[nxt].record(copy_stream)
                        compute_stream.wait_event(ev_h2d[cur])
                        l = K_gpu + sl
                        _mat_layer_fb(l, [sk[cur][r] for r in range(4)], [sv[cur][r] for r in range(4)])
                        ev_comp[cur].record(compute_stream)
                    compute_stream.wait_stream(copy_stream)
                    del sk, sv
                else:
                    sk1 = torch.empty((NUM_LOOPS, H, N, HEAD_DIM), device=device, dtype=torch.bfloat16)
                    sv1 = torch.empty((NUM_LOOPS, H, N, HEAD_DIM), device=device, dtype=torch.bfloat16)
                    for sl in range(n_spill):
                        sk1.copy_(spill_pool.layer_view(sl, 0, N), non_blocking=False)
                        sv1.copy_(spill_pool.layer_view(sl, 1, N), non_blocking=False)
                        l = K_gpu + sl
                        _mat_layer_fb(l, [sk1[r] for r in range(4)], [sv1[r] for r in range(4)])
                    del sk1, sv1
            t_mat = time.perf_counter() - t_mat0

            del chosen_list, live_idx_list, vec_off_list, tmp_rk, tmp_rv
            torch.cuda.empty_cache()

            t_dec0 = time.perf_counter()
            bufs_nb = packed.alloc_decode_buffers(nb, device)
            lw_g = torch.stack(nls_list, dim=1).to(torch.int32).contiguous()  # [L, nb, H]
            la_g = (lw_g + 1).contiguous()
            wk_g = (torch.arange(n_step_nb, device=device, dtype=torch.int32).view(L, NUM_LOOPS, nb, H) + total_vecs_all).contiguous()
            wv_g = (wk_g + n_step_nb).contiguous()
            ws_fb = DecodeWorkspace(
                nb, H, cap_route, HEAD_DIM, num_splits=recommend_bf16_splits(nb, cap_route),
                device=device, alloc_score_buf=False, score_bf16=True,
            )

            static_tok = torch.zeros((nb, 1), device=device, dtype=torch.long)
            static_pos = torch.full((nb, 1), N, device=device, dtype=torch.long)

            def _body_fb():
                h_d = packed.embed_tokens(static_tok).clone()
                c_d, s_d = packed.rotary_emb(h_d, static_pos)
                for r in range(NUM_LOOPS):
                    for l in range(L):
                        q, k, v = packed.decode_layer_pre_attn(l, h_d, c_d, s_d, bufs_nb)
                        cuda_bf16_head_append_route(
                            k, v, vec_gpu, wk_g[l, r], wv_g[l, r],
                            rk_g[l, r], rv_g[l, r], lw_g[l],
                        )
                        o = cuda_bf16_head_decode_attn(
                            q, vec_gpu, rk_g[l, r], rv_g[l, r],
                            la_g[l], ws_fb, packed.scaling,
                            peak_acc=None, mass_acc=None, max_len_for_stats=cap_route,
                        )
                        h_d = packed.decode_layer_post_attn(l, h_d, o, bufs_nb)
                    fused_rmsnorm(h_d, packed.final_norm_w, packed.eps, out=h_d)
                lw_g.add_(1)
                la_g.add_(1)
                wk_g.add_(2 * n_step_nb)
                wv_g.add_(2 * n_step_nb)
                lg_d = torch.matmul(h_d, packed.lm_head_w.t())
                return lg_d, lg_d[:, -1].argmax(dim=-1)

            use_graph_fb = (len(tail_ids) + max_gen >= 12)
            g_fb = None
            nt_out = None
            if use_graph_fb:
                lw_save = lw_g.clone(); la_save = la_g.clone()
                wk_save = wk_g.clone(); wv_save = wv_g.clone()
                scratch_base = total_vecs_all + extra_vecs_nb
                wk_g.copy_(torch.arange(n_step_nb, device=device, dtype=torch.int32).view(L, NUM_LOOPS, nb, H) + scratch_base)
                wv_g.copy_(wk_g + n_step_nb)
                torch.cuda.synchronize()
                s_cap = torch.cuda.Stream(device=device)
                s_cap.wait_stream(torch.cuda.current_stream(device))
                with torch.cuda.stream(s_cap):
                    _ = _body_fb()
                torch.cuda.current_stream(device).wait_stream(s_cap)
                torch.cuda.synchronize()
                lw_g.copy_(lw_save); la_g.copy_(la_save)
                wk_g.copy_(torch.arange(n_step_nb, device=device, dtype=torch.int32).view(L, NUM_LOOPS, nb, H) + scratch_base)
                wv_g.copy_(wk_g + n_step_nb)
                g_fb = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g_fb):
                    _, nt_out = _body_fb()
                torch.cuda.synchronize()
                lw_g.copy_(lw_save); la_g.copy_(la_save)
                wk_g.copy_(wk_save); wv_g.copy_(wv_save)
                del lw_save, la_save, wk_save, wv_save

            pos = N
            cur_toks = np.full(nb, int(prefill_logits[:, -1].argmax(-1).item()), dtype=np.int64)

            def _step_nb(toks_arr: np.ndarray) -> np.ndarray:
                nonlocal pos
                static_tok.copy_(torch.from_numpy(toks_arr).unsqueeze(1).to(device))
                static_pos.fill_(pos)
                pos += 1
                if g_fb is not None:
                    g_fb.replay()
                    return nt_out.cpu().numpy()
                _, nt_e = _body_fb()
                return nt_e.cpu().numpy()

            for tid_t in tail_ids:
                cur_toks[:] = int(tid_t)
                cur_toks = _step_nb(cur_toks)

            gens = [[] for _ in range(nb)]
            done = [False] * nb
            for b_i in range(nb):
                tid = int(cur_toks[b_i])
                gens[b_i].append(tid)
                if tid in eos or max_gen <= 1:
                    done[b_i] = True
                elif until:
                    txt_chk = tokenizer.decode(gens[b_i][-24:], skip_special_tokens=False)
                    if any(u and u in txt_chk for u in until):
                        done[b_i] = True

            for step in range(max_gen - 1):
                if all(done):
                    break
                next_t = _step_nb(cur_toks)
                for b_i in range(nb):
                    if done[b_i]:
                        continue
                    tid = int(next_t[b_i])
                    cur_toks[b_i] = tid
                    gens[b_i].append(tid)
                    if tid in eos or len(gens[b_i]) >= max_gen:
                        done[b_i] = True
                    elif until:
                        txt_chk = tokenizer.decode(gens[b_i][-24:], skip_special_tokens=False)
                        if any(u and u in txt_chk for u in until):
                            done[b_i] = True

            t_dec = time.perf_counter() - t_dec0
            t_sub_logs.append(f'B={nb}(mat={t_mat:.1f}s,dec={t_dec:.1f}s)')

            el_sub = time.perf_counter() - t0
            for b_i, tm in enumerate(tier_meta):
                rec = dict(
                    idx=it['idx'], doc_id=it['doc_id'], task=it.get('task', ds), subtask=it.get('subtask', ds),
                    method=tm['arm'], mode='unified_v4_pure_gpu_fallback_batched_graph',
                    prompt_tokens=N, gen_tokens=len(gens[b_i]),
                    text=tokenizer.decode(gens[b_i], skip_special_tokens=True),
                    target_pre_br=round(tm['br'], 5), target_fin_br=round(tm['br'], 5),
                    actual_pre_payload=round(tm['pre_pld'], 5), actual_end_payload=round(tm['pre_pld'], 5),
                    prefill_live_pct=round(tm['pre_live'], 2), end_live_pct=round(tm['pre_live'], 2),
                    pre_k_pct=tm['pre_kp'], pre_v_pct=round(100.0 - tm['pre_kp'], 1),
                    end_k_pct=tm['pre_kp'], end_v_pct=round(100.0 - tm['pre_kp'], 1),
                    anc_k_hist=anc_k_hist, anc_v_hist=anc_v_hist, anc_diff_pct=anc_diff_pct,
                    seconds=round(el_sub / nb, 3),
                )
                dst = results_root / ds / tm['arm'] / f'{it["idx"]:04d}.json'
                tmp = dst.with_suffix(f'.w{worker_id}.tmp')
                tmp.write_text(json.dumps(rec, ensure_ascii=False))
                tmp.replace(dst)

            del vec_gpu, rk_g, rv_g, lw_g, la_g, wk_g, wv_g, ws_fb, g_fb, nt_out, static_tok, static_pos, bufs_nb
            torch.cuda.empty_cache()

        else:
            # Fast-Path 2 (ONLY when even 1 tier > 35 GiB, e.g., 2.6B 65K@50%): Pure-GPU materialize -> Hybrid-HBM SDPA
            assert nb == 1
            tm = tier_meta[0]
            chosen = chosen_list[0]; live_idx = live_idx_list[0]; vec_off = vec_off_list[0]; nls = nls_list[0]
            mnl = mnl_list[0]; total_vecs = tm['total_vecs']
            vec_cpu = torch.empty((max(1, total_vecs), HEAD_DIM), dtype=torch.bfloat16)
            rk_l = torch.zeros((L, NUM_LOOPS, H, max(1, mnl)), dtype=torch.int64)
            rv_l = torch.zeros((L, NUM_LOOPS, H, max(1, mnl)), dtype=torch.int64)
            tmp_rk_l = torch.zeros((NUM_LOOPS, H, max(1, mnl)), device=device, dtype=torch.int32)
            tmp_rv_l = torch.zeros((NUM_LOOPS, H, max(1, mnl)), device=device, dtype=torch.int32)
            sk1 = torch.empty((NUM_LOOPS, H, N, HEAD_DIM), device=device, dtype=torch.bfloat16) if n_spill > 0 else None
            sv1 = torch.empty((NUM_LOOPS, H, N, HEAD_DIM), device=device, dtype=torch.bfloat16) if n_spill > 0 else None

            layer_offs = np.zeros(L + 1, dtype=np.int64)
            layer_offs[1:] = np.cumsum(layer_vec_counts_0)
            for l in range(L):
                cnt_l = int(layer_vec_counts_0[l])
                off_l = int(layer_offs[l])
                if cnt_l == 0:
                    continue
                if l < K_gpu:
                    ks_l = [loop_kv[l][r][0] for r in range(4)]
                    vs_l = [loop_kv[l][r][1] for r in range(4)]
                else:
                    sl = l - K_gpu
                    sk1.copy_(spill_pool.layer_view(sl, 0, N), non_blocking=False)
                    sv1.copy_(spill_pool.layer_view(sl, 1, N), non_blocking=False)
                    ks_l = [sk1[r] for r in range(4)]
                    vs_l = [sv1[r] for r in range(4)]
                d6_l = d6_host[l].to(device); wk_l = wK_host[l].to(device); wv_l = wV_host[l].to(device); pk_l = pk_host[l].to(device)
                vo_rel = vec_off[l] - off_l
                slab_l = torch.empty((cnt_l, HEAD_DIM), device=device, dtype=torch.bfloat16)
                tmp_rk_l.zero_(); tmp_rv_l.zero_()
                cuda_materialize_and_route_layer_bf16(
                    ks_l, vs_l, chosen[l], d6_l, wk_l, wv_l, pk_l,
                    anchor_lhk[l], live_idx[l], vo_rel,
                    slab_base_offset=0, kv_vec_slab=slab_l,
                    route_k_l=tmp_rk_l, route_v_l=tmp_rv_l,
                    peak_acc_l=None, live_pos_l=None,
                    k_centroid=k_cent, v_centroid=v_cent,
                )
                vec_cpu[off_l : off_l + cnt_l].copy_(slab_l.cpu())
                rk_l[l].copy_(tmp_rk_l.to(torch.int64).cpu() + off_l)
                rv_l[l].copy_(tmp_rv_l.to(torch.int64).cpu() + off_l)
                del slab_l, vo_rel, d6_l, wk_l, wv_l, pk_l
                if is_last_batch and l < K_gpu:
                    loop_kv[l] = None

            del chosen_list, live_idx_list, vec_off_list, tmp_rk_l, tmp_rv_l, sk1, sv1
            if is_last_batch:
                spill_pool.clear()
            torch.cuda.empty_cache()

            bufs1 = packed.alloc_decode_buffers(1, device)
            tail_k = [[torch.empty((H, max_steps_tot, HEAD_DIM), device=device, dtype=torch.bfloat16) for _ in range(L)] for _ in range(NUM_LOOPS)]
            tail_v = [[torch.empty((H, max_steps_tot, HEAD_DIM), device=device, dtype=torch.bfloat16) for _ in range(L)] for _ in range(NUM_LOOPS)]
            arange_nl = torch.arange(mnl, device=device).unsqueeze(0) if mnl > 0 else None
            nl_gpu = nls.to(device)

            free_b2, _ = torch.cuda.mem_get_info(device)
            budget_b = max(0, int(free_b2) - int(5.0 * (1024 ** 3)))
            k_gpu_slab = 0; split_vecs = 0
            if mnl > 0 and total_vecs > 0 and budget_b > 0:
                route_bytes_per_l = NUM_LOOPS * H * mnl * 8 * 2
                for l_cand in range(1, L + 1):
                    end_v = int(layer_offs[l_cand])
                    need_b = end_v * VEC_BYTES + l_cand * route_bytes_per_l
                    if need_b <= budget_b:
                        k_gpu_slab = l_cand; split_vecs = end_v
                    else:
                        break
            vec_gpu = vec_cpu[:split_vecs].to(device, non_blocking=False) if k_gpu_slab > 0 else None
            rk_g2 = rk_l[:k_gpu_slab].to(device, non_blocking=False) if k_gpu_slab > 0 else None
            rv_g2 = rv_l[:k_gpu_slab].to(device, non_blocking=False) if k_gpu_slab > 0 else None

            pos = N; dn = 0
            def _dec_step_p2(tid_in: int) -> int:
                nonlocal pos, dn
                tok_t = torch.tensor([[tid_in]], device=device, dtype=torch.long)
                pos_t = torch.tensor([[pos]], device=device, dtype=torch.long)
                h_d = packed.embed_tokens(tok_t).clone()
                c_d, s_d = packed.rotary_emb(h_d, pos_t)
                tot_k = mnl + dn + 1
                for r in range(NUM_LOOPS):
                    for l in range(L):
                        q, k, v = packed.decode_layer_pre_attn(l, h_d, c_d, s_d, bufs1)
                        tail_k[r][l][:, dn, :].copy_(k[0, :, 0, :])
                        tail_v[r][l][:, dn, :].copy_(v[0, :, 0, :])
                        if mnl > 0:
                            if l < k_gpu_slab:
                                k_pre = vec_gpu[rk_g2[l, r]]
                                v_pre = vec_gpu[rv_g2[l, r]]
                            else:
                                k_pre = vec_cpu[rk_l[l, r]].to(device, non_blocking=False)
                                v_pre = vec_cpu[rv_l[l, r]].to(device, non_blocking=False)
                            k_all = torch.cat((k_pre, tail_k[r][l][:, :dn + 1, :]), dim=1).unsqueeze(0)
                            v_all = torch.cat((v_pre, tail_v[r][l][:, :dn + 1, :]), dim=1).unsqueeze(0)
                            nl_t = nl_gpu[l].unsqueeze(1)
                            mask = torch.ones((1, H, 1, tot_k), device=device, dtype=torch.bool)
                            mask[0, :, 0, :mnl] = (arange_nl < nl_t)
                            o = F.scaled_dot_product_attention(q, k_all, v_all, attn_mask=mask, is_causal=False).transpose(1, 2).contiguous()
                            del k_pre, v_pre, k_all, v_all, mask
                        else:
                            o = F.scaled_dot_product_attention(
                                q, tail_k[r][l][:, :dn + 1, :].unsqueeze(0),
                                tail_v[r][l][:, :dn + 1, :].unsqueeze(0), is_causal=False,
                            ).transpose(1, 2).contiguous()
                        h_d = packed.decode_layer_post_attn(l, h_d, o, bufs1)
                    fused_rmsnorm(h_d, packed.final_norm_w, packed.eps, out=h_d)
                pos += 1; dn += 1
                lg_d = torch.matmul(h_d, packed.lm_head_w.t())
                return int(lg_d[:, -1].argmax(-1).item())

            tok_id = int(prefill_logits[:, -1].argmax(-1).item())
            for tid_t in tail_ids:
                tok_id = _dec_step_p2(int(tid_t))
            gen = []
            for step in range(max_gen):
                gen.append(tok_id)
                if tok_id in eos:
                    break
                if until:
                    txt_chk = tokenizer.decode(gen[-24:], skip_special_tokens=False)
                    if any(u and u in txt_chk for u in until):
                        break
                if step + 1 < max_gen:
                    tok_id = _dec_step_p2(tok_id)

            t_sub_logs.append(f'P2(tot={time.perf_counter()-t0:.1f}s)')
            rec = dict(
                idx=it['idx'], doc_id=it['doc_id'], task=it.get('task', ds), subtask=it.get('subtask', ds),
                method=tm['arm'], mode='unified_v4_pure_gpu_fallback_partial',
                prompt_tokens=N, gen_tokens=len(gen),
                text=tokenizer.decode(gen, skip_special_tokens=True),
                target_pre_br=round(tm['br'], 5), target_fin_br=round(tm['br'], 5),
                actual_pre_payload=round(tm['pre_pld'], 5), actual_end_payload=round(tm['pre_pld'], 5),
                prefill_live_pct=round(tm['pre_live'], 2), end_live_pct=round(tm['pre_live'], 2),
                pre_k_pct=tm['pre_kp'], pre_v_pct=round(100.0 - tm['pre_kp'], 1),
                end_k_pct=tm['pre_kp'], end_v_pct=round(100.0 - tm['pre_kp'], 1),
                anc_k_hist=anc_k_hist, anc_v_hist=anc_v_hist, anc_diff_pct=anc_diff_pct,
                seconds=round(time.perf_counter() - t0, 3),
            )
            dst = results_root / ds / tm['arm'] / f'{it["idx"]:04d}.json'
            tmp = dst.with_suffix(f'.w{worker_id}.tmp')
            tmp.write_text(json.dumps(rec, ensure_ascii=False))
            tmp.replace(dst)
            del vec_cpu, vec_gpu, rk_l, rv_l, rk_g2, rv_g2, tail_k, tail_v, arange_nl, nl_gpu, bufs1
            torch.cuda.empty_cache()

    if verbose_timing:
        print(
            f'    [FB-TIMING] N={N} K_gpu={K_gpu}/{L} pin_l={spill_pool.cur_pin_l}/{n_spill} '
            f'pre={t_prefill:.2f}s d6+sol={t_d6_solve:.2f}s subs={t_sub_logs} TOT={time.perf_counter()-t_stage0:.2f}s',
            flush=True,
        )

    del solved_map, prefill_logits, loop_kv, d6_host, wK_host, wV_host, pk_host
    torch.cuda.empty_cache()
    _trim_host()
