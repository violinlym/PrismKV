"""Head-Granular A2KV (Layer x Head x K/V 3D Decoupled) Pure-BF16 Inference Engine.

Zero quantization! Pure BF16 KV Sharing + Head-Granular Adaptive Root Pruning:
  - Unified 256B Single-Vector Slab Pool: KV_vec_slab [MAX_VECS, 128] BF16 shared dynamically
    across ALL 24 layers x 16 MHA heads x K/V -> local/sink heads automatically donate unused
    slots to retrieval heads with ZERO fragmentation!
  - Head-Granular Stage-1 (Head-A1): Per-(layer, head) cumulative attention mass coverage
    with configurable recent window (default 5%, min 32) and sorting score ('peak' or 'mass').
    Eliminates 16x head-averaging dilution of single-head retrieval needles!
  - Head-Granular Stage-2 (Head-A2): Exact global parallel radix-envelope solver across all
    L x H x 2 x N groups using per-head 6-pair squared relative residuals weighted by
    'mass' or 'mass_peak' (dimensionally matched mass + beta * peak / sum(peak)).
  - Native sm_80 BF16 CUDA Head-Granular 4-Way MLP Split-K Flash-Decoding + CUDA Graph!
"""
import math
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn.functional as F

from a2kv_backbone import (
    HEAD_DIM,
    NUM_HEADS,
    NUM_LAYERS,
    NUM_LOOPS,
    PackedOuroBackbone,
    fused_rmsnorm,
)
from a2kv_bf16_cuda_ops import recommend_bf16_splits
from a2kv_cpu_ops import (
    allocate_route_gain_fast,
    build_head_routes_cpu_omp,
    compute_6pair_head_cpu_omp,
    gather_selected_head_kv_cpu_omp,
    get_pinned_kv_buffers,
    head_a1_roots_cpu_omp,
)
from a2kv_engine import (
    FULL_BYTES_PER_TOK,
    FreeSlotPool,
    _apply_rope,
)
from a2kv_head_cuda_ops import (
    cuda_bf16_head_append_route,
    cuda_bf16_head_decode_attn,
    cuda_scatter_vec_slab,
    cuda_splice_pending_head_routes,
)
from a2kv_kernels import (
    DecodeWorkspace,
    a2kv_prefill_attn_with_stats,
)

VEC_BYTES = HEAD_DIM * 2  # 256 bytes per single-head BF16 vector
_PAIR_I = (0, 0, 0, 1, 1, 2)
_PAIR_J = (1, 2, 3, 2, 3, 3)
_BITS_4 = np.array([1, 2, 4, 8], dtype=np.uint8)

_PINNED_VEC_SCATTER_CACHE: dict[int, tuple] = {}
VEC_SCATTER_CHUNK = 131072  # 131072 * 256B = 32 MB/chunk


def _get_pinned_vec_scatter_buffers(chunk_vecs: int = VEC_SCATTER_CHUNK):
    if chunk_vecs not in _PINNED_VEC_SCATTER_CACHE:
        g0 = torch.empty((chunk_vecs, HEAD_DIM), dtype=torch.bfloat16, pin_memory=True)
        g1 = torch.empty((chunk_vecs, HEAD_DIM), dtype=torch.bfloat16, pin_memory=True)
        s0 = torch.empty((chunk_vecs,), dtype=torch.int32, pin_memory=True)
        s1 = torch.empty((chunk_vecs,), dtype=torch.int32, pin_memory=True)
        _PINNED_VEC_SCATTER_CACHE[chunk_vecs] = ((g0, g1), (s0, s1))
    return _PINNED_VEC_SCATTER_CACHE[chunk_vecs]


def _compute_6pair_head_batched(x: torch.Tensor) -> torch.Tensor:
    """x: [..., 4, W, D] bf16 -> [..., W, 6] float32 (exact per-head squared relative L2)."""
    xf = x.float()
    norm = xf[..., :3, :, :].square().sum(dim=-1)  # [..., 3, W]
    floor = norm.mean(dim=(-2, -1), keepdim=True) * 1e-6 + 1e-12  # [..., 1, 1]
    out = []
    for i, j in zip(_PAIR_I, _PAIR_J):
        diff_sq = (xf[..., j, :, :] - xf[..., i, :, :]).square().sum(dim=-1)  # [..., W]
        out.append(diff_sq / norm[..., i, :].clamp_min(floor[..., 0, :]))
    return torch.stack(out, dim=-1)


class HeadA2KVEngine:
    def __init__(
        self,
        packed: PackedOuroBackbone,
        batch_size: int,
        max_len: int,
        budget_ratio: float = 0.50,
        prefill_budget_ratio: float | None = None,
        adaptive_tau: float | None = 0.95,
        recent_frac: float = 0.05,
        recent_min: int = 32,
        a1_sort: str = 'peak',          # 'peak' or 'mass'
        a2_weight: str = 'mass',        # 'mass' or 'mass_peak'
        a2_peak_beta: float = 0.25,     # normalized peak weight when a2_weight == 'mass_peak'
        obs_window: int | None = None,  # None = all-query Pass2; int (e.g. 64) = obs-window W_obs + FA2
        peak_pool_k: int = 1,           # stateless 1D max-pool kernel on peak_h (e.g. 15) inside A1/A2
        compress_interval: int = 32,
        async_compress: bool = True,
        stats_stride: int = 4,
        omp_threads: int = 16,
        pinned_threshold: int = 2048,
    ):
        assert a1_sort in ('peak', 'mass')
        assert a2_weight in ('mass', 'mass_peak')
        self.packed = packed
        self.B = batch_size
        self.max_len = max_len
        self.budget_ratio = float(budget_ratio)
        self.prefill_budget_ratio = float(prefill_budget_ratio) if prefill_budget_ratio is not None else float(budget_ratio)
        self.adaptive_tau = adaptive_tau
        self.recent_frac = float(recent_frac)
        self.recent_min = int(recent_min)
        self.a1_sort = a1_sort
        self.a2_weight = a2_weight
        self.a2_peak_beta = float(a2_peak_beta)
        self.obs_window = obs_window
        self.peak_pool_k = int(peak_pool_k)
        self.compress_interval = int(compress_interval)
        self.async_compress = bool(async_compress)
        self.stats_stride = int(stats_stride)
        self.omp_threads = int(omp_threads)
        self.pinned_threshold = int(pinned_threshold)
        self.device = packed.lm_head_w.device

        # Exact tight unified 256B single-vector slab pool capacity
        vecs_per_tok_full = NUM_LAYERS * NUM_LOOPS * NUM_HEADS * 2  # 3072 vecs/tok = 768 KiB
        uncomp_toks = (compress_interval + 2) if async_compress else compress_interval
        slab_ratio = max(self.budget_ratio, self.prefill_budget_ratio)
        vecs_per_req_budget = int(math.floor(vecs_per_tok_full * max_len * slab_ratio))
        extra_staging_vecs = (
            int(math.ceil(vecs_per_tok_full * (1.0 - self.budget_ratio) * uncomp_toks))
            + vecs_per_tok_full * 2
        )
        self.max_vecs = batch_size * (vecs_per_req_budget + extra_staging_vecs)
        self._kv_vec_slab = torch.empty((self.max_vecs, HEAD_DIM), device=self.device, dtype=torch.bfloat16)
        self.vec_pool = FreeSlotPool(self.max_vecs)

        # Compact per-head live-only routing tables on GPU: [L, 4, B, H, max_len] int32
        self.route_k = torch.zeros((NUM_LAYERS, NUM_LOOPS, batch_size, NUM_HEADS, max_len),
                                   device=self.device, dtype=torch.int32)
        self.route_v = torch.zeros((NUM_LAYERS, NUM_LOOPS, batch_size, NUM_HEADS, max_len),
                                   device=self.device, dtype=torch.int32)
        self.live_len_write = torch.zeros((NUM_LAYERS, batch_size, NUM_HEADS),
                                          device=self.device, dtype=torch.int32)
        self.live_len_attn = torch.zeros((NUM_LAYERS, batch_size, NUM_HEADS),
                                         device=self.device, dtype=torch.int32)

        # Online per-head stats on GPU: [L, B, H, max_len] float32
        self.peak_acc = torch.zeros((NUM_LAYERS, batch_size, NUM_HEADS, max_len),
                                    device=self.device, dtype=torch.float32)
        self.step_mass_delta = torch.zeros((NUM_LAYERS, batch_size, NUM_HEADS, max_len),
                                           device=self.device, dtype=torch.float32)

        num_splits = recommend_bf16_splits(batch_size, max_len)
        self.ws = DecodeWorkspace(batch_size, NUM_HEADS, max_len, HEAD_DIM,
                                  num_splits=num_splits, device=self.device,
                                  alloc_score_buf=True, score_bf16=True)
        self.bufs = packed.alloc_decode_buffers(batch_size, self.device)

        self._executor = ThreadPoolExecutor(max_workers=2)
        self._bg_future = None
        self._copy_stream = torch.cuda.Stream(device=self.device)

        self.n = 0
        self.step_idx = 0
        self.steps_since_compress = 0
        self.pending_write_slots = []
        self.req_state = [None] * batch_size

        self.graph_nostat = None
        self.graph_stat = None
        self.static_tok = torch.zeros((batch_size, 1), device=self.device, dtype=torch.long)
        self.static_pos_ids = torch.zeros((batch_size, 1), device=self.device, dtype=torch.long)
        self.static_write_k = torch.zeros((NUM_LAYERS, NUM_LOOPS, batch_size, NUM_HEADS),
                                          device=self.device, dtype=torch.int32)
        self.static_write_v = torch.zeros((NUM_LAYERS, NUM_LOOPS, batch_size, NUM_HEADS),
                                          device=self.device, dtype=torch.int32)
        self._pin_wk = torch.empty((4, NUM_LAYERS, NUM_LOOPS, batch_size, NUM_HEADS),
                                   dtype=torch.int32, pin_memory=True)
        self._pin_wv = torch.empty((4, NUM_LAYERS, NUM_LOOPS, batch_size, NUM_HEADS),
                                   dtype=torch.int32, pin_memory=True)
        self._pin_events = [torch.cuda.Event() for _ in range(4)]
        self._pin_used = [False] * 4

    def close(self):
        if getattr(self, '_bg_future', None) is not None:
            self._bg_future.result()
            self._bg_future = None
        if getattr(self, '_executor', None) is not None:
            self._executor.shutdown(wait=False)
            self._executor = None

    def __del__(self):
        self.close()

    def resident_kv_bytes(self) -> int:
        return self.vec_pool.used * VEC_BYTES

    def avg_live_frac(self) -> float:
        if self.n <= 0:
            return 0.0
        return float(self.live_len_write.float().mean().item()) / float(self.n)

    def gpu_metadata_bytes(self) -> int:
        tensors = (self.route_k, self.route_v, self.live_len_write, self.live_len_attn,
                   self.peak_acc, self.step_mass_delta)
        return sum(t.numel() * t.element_size() for t in tensors)

    def _run_a1_a2_arrays(
        self,
        n: int,
        avail: np.ndarray,        # [L, H, 2, n] uint8
        peak_h: np.ndarray,       # [L, H, n] float32 (raw un-blurred peak!)
        mass_h: np.ndarray,       # [L, H, n] float32 (sum_t == 1.0 per head)
        cov_cum: np.ndarray,      # [L, H, n] float64
        residual_h: np.ndarray,   # [L, H, 2, n, 6] float32
        budget_ratio_override: float | None = None,
    ) -> np.ndarray:
        if self.peak_pool_k > 1 and n >= self.peak_pool_k:
            pad = self.peak_pool_k // 2
            pk_eff = F.max_pool1d(
                torch.from_numpy(peak_h), kernel_size=self.peak_pool_k, stride=1, padding=pad
            ).numpy()
            if pk_eff.shape[-1] != n:
                pk_eff = np.ascontiguousarray(pk_eff[..., :n])
        else:
            pk_eff = peak_h

        avail_k = np.ascontiguousarray(avail[:, :, 0, :], dtype=np.uint8)
        if self.adaptive_tau is None:
            roots = ((avail_k & 8) != 0).astype(np.uint8)
        else:
            recent = min(n, max(self.recent_min, math.ceil(self.recent_frac * n)))
            score_h = pk_eff if self.a1_sort == 'peak' else mass_h
            roots = head_a1_roots_cpu_omp(
                avail_k, score_h, cov_cum, recent, float(self.adaptive_tau),
                num_threads=self.omp_threads,
            )

        br = self.budget_ratio if budget_ratio_override is None else float(budget_ratio_override)
        total_budget_vecs = int(math.floor(NUM_LAYERS * NUM_LOOPS * NUM_HEADS * 2 * n * br))
        root_limit = total_budget_vecs // 2
        if int(roots.sum()) > root_limit:
            recent = min(n, max(self.recent_min, math.ceil(self.recent_frac * n)))
            prot = np.zeros_like(roots)
            prot[:, :, -recent:] = roots[:, :, -recent:]
            keep_extra = max(0, root_limit - int(prot.sum()))
            cand_mask = (roots != 0) & (prot == 0)
            cand_flat = np.flatnonzero(cand_mask.reshape(-1))
            if keep_extra > 0 and len(cand_flat) > 0:
                score_flat = (pk_eff if self.a1_sort == 'peak' else mass_h).reshape(-1)[cand_flat]
                if keep_extra < len(cand_flat):
                    top_idx = np.argpartition(-score_flat, keep_extra)[:keep_extra]
                    chosen_flat = cand_flat[top_idx]
                else:
                    chosen_flat = cand_flat
                prot.reshape(-1)[chosen_flat] = 1
            roots = prot
        root_vecs = int(roots.sum()) * 2
        free_extra = max(0, total_budget_vecs - root_vecs)

        if self.a2_weight == 'mass':
            w = mass_h
        else:
            # Normalized peak boost: keeps sum_t(w) == 1.0 + beta across every (l, h) and length N
            pk_sum = np.maximum(pk_eff.sum(axis=-1, keepdims=True), 1e-8)
            w = mass_h + (self.a2_peak_beta * (pk_eff / pk_sum)).astype(np.float32)

        costs = residual_h * w[:, :, None, :, None]
        live = np.ascontiguousarray(np.broadcast_to(roots[:, :, None, :], (NUM_LAYERS, NUM_HEADS, 2, n)))
        return allocate_route_gain_fast(costs, avail, live, free_extra, num_threads=self.omp_threads)

    def _prefill_gpu_short(self, input_ids: torch.Tensor) -> torch.Tensor:
        """GPU-resident head-granular prefill for short prompts (N < pinned_threshold)."""
        B, N = input_ids.shape
        packed = self.packed
        logits_list = []

        for b in range(B):
            ids_b = input_ids[b:b + 1]
            pos_ids = torch.arange(N, device=self.device).unsqueeze(0)
            hidden = packed.embed_tokens(ids_b)
            cos, sin = packed.rotary_emb(hidden, pos_ids)

            loop_kv = [[None] * NUM_LOOPS for _ in range(NUM_LAYERS)]
            peak_all = [None] * NUM_LAYERS
            cov_all = [None] * NUM_LAYERS

            W_obs = min(self.obs_window, N) if self.obs_window is not None else None
            causal_obs = None
            if W_obs is not None:
                q_pos = torch.arange(N - W_obs, N, device=self.device)[:, None]
                k_pos = torch.arange(N, device=self.device)[None, :]
                causal_obs = (k_pos <= q_pos).unsqueeze(0)

            for r in range(NUM_LOOPS):
                for l in range(NUM_LAYERS):
                    q, k, v = packed.prefill_qkv(l, hidden)
                    q, k = _apply_rope(q, k, cos, sin)

                    if W_obs is not None:
                        o = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).contiguous()
                        q_obs = q[0, :, -W_obs:, :]
                        sc = torch.matmul(q_obs, k[0].transpose(-1, -2)).float() * packed.scaling
                        sc.masked_fill_(~causal_obs, float('-inf'))
                        p = torch.softmax(sc, dim=-1)
                        cm_h = p.sum(dim=1).double() * 0.25
                        pk_h0 = p.amax(dim=1)
                        del q, q_obs, sc, p
                    else:
                        o, pk_h, mh = a2kv_prefill_attn_with_stats(
                            q, k, v, packed.scaling, need_peak=True, return_per_head=True,
                        )
                        del q
                        cm_h = mh[0].double() * 0.25
                        pk_h0 = pk_h[0]
                        del pk_h, mh

                    hidden = packed.prefill_post_attn(l, hidden, o)
                    del o

                    if r == 0:
                        peak_all[l] = pk_h0
                        cov_all[l] = cm_h
                    else:
                        peak_all[l] = torch.maximum(peak_all[l], pk_h0)
                        cov_all[l] = cov_all[l] + cm_h

                    loop_kv[l][r] = (k[0], v[0])  # each [H, N, D]
                    del k, v, pk_h0
                fused_rmsnorm(hidden, packed.final_norm_w, packed.eps, out=hidden)

            logits_list.append(torch.matmul(hidden[:, -1:, :], packed.lm_head_w.t()))
            del hidden, cos, sin

            residual_np = np.empty((NUM_LAYERS, NUM_HEADS, 2, N, 6), dtype=np.float32)
            for l in range(NUM_LAYERS):
                ks = torch.stack([loop_kv[l][r][0] for r in range(NUM_LOOPS)], dim=1)  # [H, 4, N, D]
                vs = torch.stack([loop_kv[l][r][1] for r in range(NUM_LOOPS)], dim=1)  # [H, 4, N, D]
                x_l = torch.stack([ks, vs], dim=1)  # [H, 2, 4, N, D]
                residual_np[l] = _compute_6pair_head_batched(x_l).cpu().numpy()
                del ks, vs, x_l

            cov_q = float(W_obs if W_obs is not None else N)
            peak_np = torch.stack(peak_all, dim=0).cpu().numpy()  # [L, H, N] fp32
            cov_cum_np = torch.stack(cov_all, dim=0).cpu().numpy()  # [L, H, N] fp64
            mass_np = (cov_cum_np / cov_q).astype(np.float32)
            avail_np = np.full((NUM_LAYERS, NUM_HEADS, 2, N), 15, dtype=np.uint8)
            chosen = self._run_a1_a2_arrays(
                N, avail_np, peak_np, mass_np, cov_cum_np, residual_np,
                budget_ratio_override=self.prefill_budget_ratio,
            )

            own_slots = np.full((NUM_LAYERS, NUM_HEADS, 2, N, 4), -1, dtype=np.int32)
            for l in range(NUM_LAYERS):
                for kind in range(2):
                    for r in range(NUM_LOOPS):
                        sel_hn = (chosen[l, :, kind, :] & (1 << r)) != 0  # [H, N]
                        hs, ts = np.nonzero(sel_hn)
                        cnt = len(hs)
                        if cnt == 0:
                            continue
                        sids = self.vec_pool.pop(cnt)
                        own_slots[l, hs, kind, ts, r] = sids
                        src = loop_kv[l][r][kind]  # [H, N, D]
                        h_t = torch.from_numpy(hs).to(self.device, dtype=torch.long)
                        t_t = torch.from_numpy(ts).to(self.device, dtype=torch.long)
                        s_t = torch.from_numpy(sids).to(self.device, dtype=torch.long)
                        self._kv_vec_slab[s_t] = src[h_t, t_t]
                        del h_t, t_t, s_t
                loop_kv[l] = None

            nls, rk_b, rv_b, pk_b, max_nl, live_pos = build_head_routes_cpu_omp(
                chosen, own_slots, peak_np, num_threads=self.omp_threads
            )
            if max_nl > 0:
                self.route_k[:, :, b, :, :max_nl].copy_(torch.from_numpy(rk_b), non_blocking=True)
                self.route_v[:, :, b, :, :max_nl].copy_(torch.from_numpy(rv_b), non_blocking=True)
                self.peak_acc[:, b, :, :max_nl].copy_(torch.from_numpy(pk_b), non_blocking=True)
                self.step_mass_delta[:, b, :, :max_nl].zero_()
            nls_t = torch.from_numpy(nls).to(self.device, non_blocking=True)
            self.live_len_write[:, b, :].copy_(nls_t)
            self.live_len_attn[:, b, :].copy_(nls_t + 1)

            live_pos_to_log = [
                [live_pos[l, h, :int(nls[l, h])].copy() for h in range(NUM_HEADS)]
                for l in range(NUM_LAYERS)
            ]
            self.req_state[b] = dict(
                n=N, cov_queries=cov_q, mask=chosen, peak=peak_np, mass=mass_np, cov_cum=cov_cum_np,
                residual=residual_np, own_slots=own_slots, live_pos_to_log=live_pos_to_log,
            )
            del loop_kv, peak_all, cov_all

        return torch.cat(logits_list, dim=0)

    def _prefill_pinned_stream(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Zero-OOM Pinned CPU Streaming Prefill for long contexts (N >= pinned_threshold)."""
        B, N = input_ids.shape
        packed = self.packed
        copy_stream = self._copy_stream
        compute_stream = torch.cuda.current_stream(self.device)

        pin_buf = get_pinned_kv_buffers(N, 1)[0]
        g_pins, s_pins = _get_pinned_vec_scatter_buffers(VEC_SCATTER_CHUNK)
        ev_kv_ready = torch.cuda.Event()
        ev_d2h_done = torch.cuda.Event()
        ev_h2d_done = [torch.cuda.Event(), torch.cuda.Event()]
        ev_scat_done = [torch.cuda.Event(), torch.cuda.Event()]

        W_obs = min(self.obs_window, N) if self.obs_window is not None else None
        causal_obs = None
        if W_obs is not None:
            q_pos = torch.arange(N - W_obs, N, device=self.device)[:, None]
            k_pos = torch.arange(N, device=self.device)[None, :]
            causal_obs = (k_pos <= q_pos).unsqueeze(0)

        logits_list = []
        for b in range(B):
            ids_b = input_ids[b:b + 1]
            pos_ids = torch.arange(N, device=self.device).unsqueeze(0)
            hidden = packed.embed_tokens(ids_b)
            cos, sin = packed.rotary_emb(hidden, pos_ids)

            peak_all = [None] * NUM_LAYERS
            cov_all = [None] * NUM_LAYERS

            for r in range(NUM_LOOPS):
                for l in range(NUM_LAYERS):
                    q, k, v = packed.prefill_qkv(l, hidden)
                    q, k = _apply_rope(q, k, cos, sin)

                    ev_kv_ready.record(compute_stream)
                    with torch.cuda.stream(copy_stream):
                        copy_stream.wait_event(ev_kv_ready)
                        pin_buf[l, 0, r].copy_(k[0], non_blocking=True)
                        pin_buf[l, 1, r].copy_(v[0], non_blocking=True)
                        ev_d2h_done.record(copy_stream)

                    if W_obs is not None:
                        o = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).contiguous()
                        q_obs = q[0, :, -W_obs:, :]
                        sc = torch.matmul(q_obs, k[0].transpose(-1, -2)).float() * packed.scaling
                        sc.masked_fill_(~causal_obs, float('-inf'))
                        p = torch.softmax(sc, dim=-1)
                        cm_h = p.sum(dim=1).double() * 0.25
                        pk_h0 = p.amax(dim=1)
                        del q, q_obs, sc, p
                    else:
                        o, pk_h, mh = a2kv_prefill_attn_with_stats(
                            q, k, v, packed.scaling, need_peak=True, return_per_head=True,
                        )
                        del q
                        cm_h = mh[0].double() * 0.25
                        pk_h0 = pk_h[0]
                        del pk_h, mh

                    hidden = packed.prefill_post_attn(l, hidden, o)
                    del o

                    ev_d2h_done.synchronize()
                    del k, v

                    if r == 0:
                        peak_all[l] = pk_h0
                        cov_all[l] = cm_h
                    else:
                        peak_all[l] = torch.maximum(peak_all[l], pk_h0)
                        cov_all[l] = cov_all[l] + cm_h
                    del pk_h0
                fused_rmsnorm(hidden, packed.final_norm_w, packed.eps, out=hidden)

            logits_list.append(torch.matmul(hidden[:, -1:, :], packed.lm_head_w.t()))
            del hidden, cos, sin

            cov_q = float(W_obs if W_obs is not None else N)
            peak_np = torch.stack(peak_all, dim=0).cpu().numpy()
            cov_cum_np = torch.stack(cov_all, dim=0).cpu().numpy()
            mass_np = (cov_cum_np / cov_q).astype(np.float32)
            del peak_all, cov_all

            residual_np = compute_6pair_head_cpu_omp(pin_buf, N, num_threads=self.omp_threads)
            avail_np = np.full((NUM_LAYERS, NUM_HEADS, 2, N), 15, dtype=np.uint8)
            chosen = self._run_a1_a2_arrays(
                N, avail_np, peak_np, mass_np, cov_cum_np, residual_np,
                budget_ratio_override=self.prefill_budget_ratio,
            )

            # Vectorized extraction of selected 256B vectors in [L, 2, 4, H, N] sequential order!
            sel_lhkrn = (chosen[:, :, :, None, :] & _BITS_4[None, None, None, :, None]) != 0
            sel_lkrhn = np.transpose(sel_lhkrn, (0, 2, 3, 1, 4))  # [L, 2, 4, H, N]
            flat_idx = np.flatnonzero(sel_lkrhn.reshape(-1))
            n_need = len(flat_idx)
            src_lkrh = (flat_idx // N).astype(np.int32)
            src_tok = (flat_idx % N).astype(np.int32)

            sids = self.vec_pool.pop(n_need)[::-1].copy() if n_need > 0 else np.empty(0, dtype=np.int32)
            own_lkrhn = np.full((NUM_LAYERS, 2, NUM_LOOPS, NUM_HEADS, N), -1, dtype=np.int32)
            if n_need > 0:
                own_lkrhn.reshape(-1)[flat_idx] = sids
            own_slots = np.ascontiguousarray(np.transpose(own_lkrhn, (0, 3, 1, 4, 2)))
            del sel_lhkrn, sel_lkrhn, flat_idx, own_lkrhn

            # Double-buffered OpenMP Gather + Fast Direct Contiguous DMA (or Scatter if fragmented)
            if n_need > 0:
                is_contig = (int(sids[-1]) - int(sids[0]) == n_need - 1) and bool(np.all(np.diff(sids) == 1))
                chunk_cap = min(VEC_SCATTER_CHUNK, n_need)
                used = [False, False]
                if is_contig:
                    s0 = int(sids[0])
                    for c_idx, start in enumerate(range(0, n_need, chunk_cap)):
                        cnt = min(chunk_cap, n_need - start)
                        buf = c_idx & 1
                        if used[buf]:
                            ev_h2d_done[buf].synchronize()
                        gather_selected_head_kv_cpu_omp(
                            pin_buf, g_pins[buf],
                            src_lkrh[start:start + cnt], src_tok[start:start + cnt],
                            num_threads=self.omp_threads,
                        )
                        with torch.cuda.stream(copy_stream):
                            self._kv_vec_slab[s0 + start:s0 + start + cnt].copy_(
                                g_pins[buf][:cnt], non_blocking=True
                            )
                            ev_h2d_done[buf].record(copy_stream)
                        used[buf] = True
                    nls, rk_b, rv_b, pk_b, max_nl, live_pos = build_head_routes_cpu_omp(
                        chosen, own_slots, peak_np, num_threads=self.omp_threads
                    )
                    for buf in (0, 1):
                        if used[buf]:
                            compute_stream.wait_event(ev_h2d_done[buf])
                            ev_h2d_done[buf].synchronize()
                else:
                    g_gpus = [
                        torch.empty((chunk_cap, HEAD_DIM), device=self.device, dtype=torch.bfloat16),
                        torch.empty((chunk_cap, HEAD_DIM), device=self.device, dtype=torch.bfloat16),
                    ]
                    s_gpus = [
                        torch.empty((chunk_cap,), device=self.device, dtype=torch.int32),
                        torch.empty((chunk_cap,), device=self.device, dtype=torch.int32),
                    ]
                    for c_idx, start in enumerate(range(0, n_need, chunk_cap)):
                        cnt = min(chunk_cap, n_need - start)
                        buf = c_idx & 1
                        if used[buf]:
                            ev_h2d_done[buf].synchronize()
                        gather_selected_head_kv_cpu_omp(
                            pin_buf, g_pins[buf],
                            src_lkrh[start:start + cnt], src_tok[start:start + cnt],
                            num_threads=self.omp_threads,
                        )
                        np.copyto(s_pins[buf].numpy()[:cnt], sids[start:start + cnt])
                        with torch.cuda.stream(copy_stream):
                            if used[buf]:
                                copy_stream.wait_event(ev_scat_done[buf])
                            g_gpus[buf][:cnt].copy_(g_pins[buf][:cnt], non_blocking=True)
                            s_gpus[buf][:cnt].copy_(s_pins[buf][:cnt], non_blocking=True)
                            ev_h2d_done[buf].record(copy_stream)
                        compute_stream.wait_event(ev_h2d_done[buf])
                        cuda_scatter_vec_slab(g_gpus[buf], s_gpus[buf], self._kv_vec_slab, cnt)
                        ev_scat_done[buf].record(compute_stream)
                        used[buf] = True
                    nls, rk_b, rv_b, pk_b, max_nl, live_pos = build_head_routes_cpu_omp(
                        chosen, own_slots, peak_np, num_threads=self.omp_threads
                    )
                    for buf in (0, 1):
                        if used[buf]:
                            ev_scat_done[buf].synchronize()
                    del g_gpus, s_gpus
            else:
                nls, rk_b, rv_b, pk_b, max_nl, live_pos = build_head_routes_cpu_omp(
                    chosen, own_slots, peak_np, num_threads=self.omp_threads
                )

            if max_nl > 0:
                self.route_k[:, :, b, :, :max_nl].copy_(torch.from_numpy(rk_b), non_blocking=True)
                self.route_v[:, :, b, :, :max_nl].copy_(torch.from_numpy(rv_b), non_blocking=True)
                self.peak_acc[:, b, :, :max_nl].copy_(torch.from_numpy(pk_b), non_blocking=True)
                self.step_mass_delta[:, b, :, :max_nl].zero_()
            nls_t = torch.from_numpy(nls).to(self.device, non_blocking=True)
            self.live_len_write[:, b, :].copy_(nls_t)
            self.live_len_attn[:, b, :].copy_(nls_t + 1)

            live_pos_to_log = [
                [live_pos[l, h, :int(nls[l, h])].copy() for h in range(NUM_HEADS)]
                for l in range(NUM_LAYERS)
            ]
            self.req_state[b] = dict(
                n=N, cov_queries=cov_q, mask=chosen, peak=peak_np, mass=mass_np, cov_cum=cov_cum_np,
                residual=residual_np, own_slots=own_slots, live_pos_to_log=live_pos_to_log,
            )

        torch.cuda.empty_cache()
        return torch.cat(logits_list, dim=0)

    @torch.inference_mode()
    def prefill(self, input_ids: torch.Tensor) -> torch.Tensor:
        B, N = input_ids.shape
        if N >= self.pinned_threshold:
            logits = self._prefill_pinned_stream(input_ids)
        else:
            logits = self._prefill_gpu_short(input_ids)
        self.n = N
        self.step_idx = 0
        self.steps_since_compress = 0
        self.pending_write_slots.clear()
        return logits

    @torch.inference_mode()
    def load_from_shared_prefill(self, shared: dict) -> torch.Tensor:
        """Load B=1 state from precomputed shared prefill bundle (exact 0-diff parity, 6x faster multi-arm eval!)."""
        assert self.B == 1
        N = shared['N']
        peak_np = shared['peak_np'].copy()
        cov_cum_np = shared['cov_cum_np'].copy()
        mass_np = shared['mass_np'].copy()
        residual_np = shared['residual_np'].copy()
        avail_np = np.full((NUM_LAYERS, NUM_HEADS, 2, N), 15, dtype=np.uint8)
        chosen = self._run_a1_a2_arrays(
            N, avail_np, peak_np, mass_np, cov_cum_np, residual_np,
            budget_ratio_override=self.prefill_budget_ratio,
        )

        if not shared['is_pinned']:
            loop_kv = shared['kv_src']
            own_slots = np.full((NUM_LAYERS, NUM_HEADS, 2, N, 4), -1, dtype=np.int32)
            for l in range(NUM_LAYERS):
                for kind in range(2):
                    for r in range(NUM_LOOPS):
                        sel_hn = (chosen[l, :, kind, :] & (1 << r)) != 0
                        hs, ts = np.nonzero(sel_hn)
                        cnt = len(hs)
                        if cnt == 0:
                            continue
                        sids = self.vec_pool.pop(cnt)
                        own_slots[l, hs, kind, ts, r] = sids
                        src = loop_kv[l][r][kind]
                        h_t = torch.from_numpy(hs).to(self.device, dtype=torch.long)
                        t_t = torch.from_numpy(ts).to(self.device, dtype=torch.long)
                        s_t = torch.from_numpy(sids).to(self.device, dtype=torch.long)
                        self._kv_vec_slab[s_t] = src[h_t, t_t]
            nls, rk_b, rv_b, pk_b, max_nl, live_pos = build_head_routes_cpu_omp(
                chosen, own_slots, peak_np, num_threads=self.omp_threads
            )
        else:
            pin_buf = shared['kv_src']
            copy_stream = self._copy_stream
            compute_stream = torch.cuda.current_stream(self.device)
            g_pins, s_pins = _get_pinned_vec_scatter_buffers(VEC_SCATTER_CHUNK)
            ev_h2d_done = [torch.cuda.Event(), torch.cuda.Event()]
            ev_scat_done = [torch.cuda.Event(), torch.cuda.Event()]

            sel_lhkrn = (chosen[:, :, :, None, :] & _BITS_4[None, None, None, :, None]) != 0
            sel_lkrhn = np.transpose(sel_lhkrn, (0, 2, 3, 1, 4))
            flat_idx = np.flatnonzero(sel_lkrhn.reshape(-1))
            n_need = len(flat_idx)
            src_lkrh = (flat_idx // N).astype(np.int32)
            src_tok = (flat_idx % N).astype(np.int32)

            sids = self.vec_pool.pop(n_need)[::-1].copy() if n_need > 0 else np.empty(0, dtype=np.int32)
            own_lkrhn = np.full((NUM_LAYERS, 2, NUM_LOOPS, NUM_HEADS, N), -1, dtype=np.int32)
            if n_need > 0:
                own_lkrhn.reshape(-1)[flat_idx] = sids
            own_slots = np.ascontiguousarray(np.transpose(own_lkrhn, (0, 3, 1, 4, 2)))
            del sel_lhkrn, sel_lkrhn, flat_idx, own_lkrhn

            if n_need > 0:
                is_contig = (int(sids[-1]) - int(sids[0]) == n_need - 1) and bool(np.all(np.diff(sids) == 1))
                chunk_cap = min(VEC_SCATTER_CHUNK, n_need)
                used = [False, False]
                if is_contig:
                    s0 = int(sids[0])
                    for c_idx, start in enumerate(range(0, n_need, chunk_cap)):
                        cnt = min(chunk_cap, n_need - start)
                        buf = c_idx & 1
                        if used[buf]:
                            ev_h2d_done[buf].synchronize()
                        gather_selected_head_kv_cpu_omp(
                            pin_buf, g_pins[buf],
                            src_lkrh[start:start + cnt], src_tok[start:start + cnt],
                            num_threads=self.omp_threads,
                        )
                        with torch.cuda.stream(copy_stream):
                            self._kv_vec_slab[s0 + start:s0 + start + cnt].copy_(
                                g_pins[buf][:cnt], non_blocking=True
                            )
                            ev_h2d_done[buf].record(copy_stream)
                        used[buf] = True
                    nls, rk_b, rv_b, pk_b, max_nl, live_pos = build_head_routes_cpu_omp(
                        chosen, own_slots, peak_np, num_threads=self.omp_threads
                    )
                    for buf in (0, 1):
                        if used[buf]:
                            compute_stream.wait_event(ev_h2d_done[buf])
                            ev_h2d_done[buf].synchronize()
                else:
                    g_gpus = [
                        torch.empty((chunk_cap, HEAD_DIM), device=self.device, dtype=torch.bfloat16),
                        torch.empty((chunk_cap, HEAD_DIM), device=self.device, dtype=torch.bfloat16),
                    ]
                    s_gpus = [
                        torch.empty((chunk_cap,), device=self.device, dtype=torch.int32),
                        torch.empty((chunk_cap,), device=self.device, dtype=torch.int32),
                    ]
                    for c_idx, start in enumerate(range(0, n_need, chunk_cap)):
                        cnt = min(chunk_cap, n_need - start)
                        buf = c_idx & 1
                        if used[buf]:
                            ev_h2d_done[buf].synchronize()
                        gather_selected_head_kv_cpu_omp(
                            pin_buf, g_pins[buf],
                            src_lkrh[start:start + cnt], src_tok[start:start + cnt],
                            num_threads=self.omp_threads,
                        )
                        np.copyto(s_pins[buf].numpy()[:cnt], sids[start:start + cnt])
                        with torch.cuda.stream(copy_stream):
                            if used[buf]:
                                copy_stream.wait_event(ev_scat_done[buf])
                            g_gpus[buf][:cnt].copy_(g_pins[buf][:cnt], non_blocking=True)
                            s_gpus[buf][:cnt].copy_(s_pins[buf][:cnt], non_blocking=True)
                            ev_h2d_done[buf].record(copy_stream)
                        compute_stream.wait_event(ev_h2d_done[buf])
                        cuda_scatter_vec_slab(g_gpus[buf], s_gpus[buf], self._kv_vec_slab, cnt)
                        ev_scat_done[buf].record(compute_stream)
                        used[buf] = True
                    nls, rk_b, rv_b, pk_b, max_nl, live_pos = build_head_routes_cpu_omp(
                        chosen, own_slots, peak_np, num_threads=self.omp_threads
                    )
                    for buf in (0, 1):
                        if used[buf]:
                            ev_scat_done[buf].synchronize()
                    del g_gpus, s_gpus
            else:
                nls, rk_b, rv_b, pk_b, max_nl, live_pos = build_head_routes_cpu_omp(
                    chosen, own_slots, peak_np, num_threads=self.omp_threads
                )

        if max_nl > 0:
            self.route_k[:, :, 0, :, :max_nl].copy_(torch.from_numpy(rk_b), non_blocking=True)
            self.route_v[:, :, 0, :, :max_nl].copy_(torch.from_numpy(rv_b), non_blocking=True)
            self.peak_acc[:, 0, :, :max_nl].copy_(torch.from_numpy(pk_b), non_blocking=True)
            self.step_mass_delta[:, 0, :, :max_nl].zero_()
        nls_t = torch.from_numpy(nls).to(self.device, non_blocking=True)
        self.live_len_write[:, 0, :].copy_(nls_t)
        self.live_len_attn[:, 0, :].copy_(nls_t + 1)
        live_pos_to_log = [
            [live_pos[l, h, :int(nls[l, h])].copy() for h in range(NUM_HEADS)]
            for l in range(NUM_LAYERS)
        ]
        self.req_state[0] = dict(
            n=N, cov_queries=float(shared.get('cov_queries', N)), mask=chosen,
            peak=peak_np, mass=mass_np, cov_cum=cov_cum_np,
            residual=residual_np, own_slots=own_slots, live_pos_to_log=live_pos_to_log,
        )
        self.n = N
        self.step_idx = 0
        self.steps_since_compress = 0
        self.pending_write_slots.clear()
        return shared['logits']

    def _decode_body(self, record_stats: bool):
        hidden = self.packed.embed_tokens(self.static_tok).clone()
        cos, sin = self.packed.rotary_emb(hidden, self.static_pos_ids)
        for r in range(NUM_LOOPS):
            for l in range(NUM_LAYERS):
                q, k, v = self.packed.decode_layer_pre_attn(l, hidden, cos, sin, self.bufs)
                pk_t = self.peak_acc[l] if record_stats else None
                ms_t = self.step_mass_delta[l] if record_stats else None

                cuda_bf16_head_append_route(
                    k, v, self._kv_vec_slab,
                    self.static_write_k[l, r], self.static_write_v[l, r],
                    self.route_k[l, r], self.route_v[l, r], self.live_len_write[l],
                )
                o = cuda_bf16_head_decode_attn(
                    q, self._kv_vec_slab, self.route_k[l, r], self.route_v[l, r],
                    self.live_len_attn[l], self.ws, self.packed.scaling,
                    peak_acc=pk_t, mass_acc=ms_t, max_len_for_stats=self.max_len,
                )
                hidden = self.packed.decode_layer_post_attn(l, hidden, o, self.bufs)
            fused_rmsnorm(hidden, self.packed.final_norm_w, self.packed.eps, out=hidden)
        self.live_len_write.add_(1)
        self.live_len_attn.add_(1)
        return torch.matmul(hidden, self.packed.lm_head_w.t())

    @torch.inference_mode()
    def capture_decode_graph(self):
        saved_w = self.live_len_write.clone()
        saved_a = self.live_len_attn.clone()
        saved_pk = self.peak_acc.clone()
        saved_md = self.step_mass_delta.clone()

        n_step = self.B * NUM_LAYERS * NUM_LOOPS * NUM_HEADS
        dk = self.vec_pool.pop(n_step)
        dv = self.vec_pool.pop(n_step)
        self.static_write_k.copy_(torch.from_numpy(dk.reshape(NUM_LAYERS, NUM_LOOPS, self.B, NUM_HEADS)))
        self.static_write_v.copy_(torch.from_numpy(dv.reshape(NUM_LAYERS, NUM_LOOPS, self.B, NUM_HEADS)))

        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(2):
                self.live_len_write.copy_(saved_w)
                self.live_len_attn.copy_(saved_a)
                _ = self._decode_body(record_stats=True)
                if self.stats_stride > 1:
                    self.live_len_write.copy_(saved_w)
                    self.live_len_attn.copy_(saved_a)
                    _ = self._decode_body(record_stats=False)
        torch.cuda.current_stream().wait_stream(s)

        self.live_len_write.copy_(saved_w)
        self.live_len_attn.copy_(saved_a)
        self.graph_stat = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph_stat):
            self.static_logits_stat = self._decode_body(record_stats=True)

        if self.stats_stride > 1:
            self.live_len_write.copy_(saved_w)
            self.live_len_attn.copy_(saved_a)
            self.graph_nostat = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph_nostat):
                self.static_logits_nostat = self._decode_body(record_stats=False)

        self.vec_pool.push(dk)
        self.vec_pool.push(dv)
        self.live_len_write.copy_(saved_w)
        self.live_len_attn.copy_(saved_a)
        self.peak_acc.copy_(saved_pk)
        self.step_mass_delta.copy_(saved_md)

    def _apply_bg_compression_if_ready(self, wait: bool = False):
        if self._bg_future is None:
            return
        if not wait and not self._bg_future.done():
            return
        freed_vecs, rk_bulk, rv_bulk, pk_bulk, nls_bulk, max_nl, W_bg = self._bg_future.result()
        self._bg_future = None

        if len(freed_vecs):
            self.vec_pool.push(freed_vecs)

        if max_nl > 0:
            self.route_k[:, :, :, :, :max_nl].copy_(torch.from_numpy(rk_bulk), non_blocking=True)
            self.route_v[:, :, :, :, :max_nl].copy_(torch.from_numpy(rv_bulk), non_blocking=True)
            self.peak_acc[:, :, :, :max_nl].copy_(torch.from_numpy(pk_bulk), non_blocking=True)
        if max_nl < self.max_len:
            self.peak_acc[:, :, :, max_nl:min(max_nl + W_bg + 8, self.max_len)].zero_()

        nls_gpu = torch.from_numpy(nls_bulk).to(self.device, non_blocking=True)
        extra_pending = len(self.pending_write_slots)
        if extra_pending > 0:
            pk_arr = np.ascontiguousarray(np.stack([x[0] for x in self.pending_write_slots], axis=-1))  # [L, R, B, H, P]
            pv_arr = np.ascontiguousarray(np.stack([x[1] for x in self.pending_write_slots], axis=-1))
            pk_gpu = torch.from_numpy(pk_arr).to(self.device, non_blocking=True)
            pv_gpu = torch.from_numpy(pv_arr).to(self.device, non_blocking=True)
            cuda_splice_pending_head_routes(self.route_k, self.route_v, self.peak_acc, pk_gpu, pv_gpu, nls_gpu)

        self.live_len_write.copy_(nls_gpu + extra_pending)
        self.live_len_attn.copy_(nls_gpu + extra_pending + 1)

    @torch.inference_mode()
    def _launch_compress_window(self):
        self._apply_bg_compression_if_ready(wait=True)

        W = self.steps_since_compress
        if W == 0:
            return
        self.steps_since_compress = 0

        pw_k = np.stack([x[0] for x in self.pending_write_slots], axis=0)  # [W, L, 4, B, H]
        pw_v = np.stack([x[1] for x in self.pending_write_slots], axis=0)
        self.pending_write_slots.clear()
        pw = np.stack([pw_k, pw_v], axis=2)              # [W, L, 2, 4, B, H]
        pw = np.transpose(pw, (4, 1, 5, 2, 3, 0))        # [B, L, H, 2, 4, W]

        pw_t = torch.from_numpy(np.ascontiguousarray(pw)).to(self.device, dtype=torch.long)
        res_gpu = torch.empty((self.B, NUM_LAYERS, NUM_HEADS, 2, W, 6),
                              device=self.device, dtype=torch.float32)
        for l in range(NUM_LAYERS):
            x = self._kv_vec_slab[pw_t[:, l]]  # [B, H, 2, 4, W, 128]
            res_gpu[:, l] = _compute_6pair_head_batched(x)
        new_res_all = res_gpu.cpu().numpy()

        cur_max_nl = min(self.n, self.max_len)
        peak_gpu = self.peak_acc[:, :, :, :cur_max_nl].cpu().numpy()
        delta_gpu_raw = self.step_mass_delta[:, :, :, :cur_max_nl].cpu().numpy()
        self.step_mass_delta[:, :, :, :cur_max_nl].zero_()
        stride_scale = float(self.stats_stride)

        def _bg_job():
            delta_gpu = delta_gpu_raw * stride_scale

            def _worker(b: int):
                st = self.req_state[b]
                old_n = st['n']
                new_n = old_n + W
                new_mask = np.concatenate(
                    [st['mask'], np.full((NUM_LAYERS, NUM_HEADS, 2, W), 15, dtype=np.uint8)], axis=3)
                new_own = np.concatenate(
                    [st['own_slots'], np.transpose(pw[b], (0, 1, 2, 4, 3))], axis=3)
                new_peak = np.concatenate(
                    [st['peak'], np.zeros((NUM_LAYERS, NUM_HEADS, W), dtype=np.float32)], axis=2)
                new_cov = np.concatenate(
                    [st['cov_cum'], np.zeros((NUM_LAYERS, NUM_HEADS, W), dtype=np.float64)], axis=2)
                new_residual = np.concatenate([st['residual'], new_res_all[b]], axis=3)

                appended_log = np.arange(old_n, new_n, dtype=np.int32)
                old_live = st['live_pos_to_log']
                for l in range(NUM_LAYERS):
                    for h in range(NUM_HEADS):
                        cur_live = np.concatenate([old_live[l][h], appended_log])
                        nl_cur = len(cur_live)
                        new_peak[l, h, cur_live] = np.maximum(
                            new_peak[l, h, cur_live], peak_gpu[l, b, h, :nl_cur])
                        new_cov[l, h, cur_live] += delta_gpu[l, b, h, :nl_cur].astype(np.float64)

                new_cov_q = float(st.get('cov_queries', old_n)) + float(W)
                new_mass = (new_cov / new_cov_q).astype(np.float32)
                chosen = self._run_a1_a2_arrays(new_n, new_mask, new_peak, new_mass, new_cov, new_residual)

                dropped = new_mask & (~chosen)
                f_list = []
                for r in range(NUM_LOOPS):
                    dm = (dropped & (1 << r)) != 0
                    if np.any(dm):
                        s = new_own[..., r][dm]
                        s = s[s >= 0]
                        if len(s):
                            f_list.append(s)
                        new_own[..., r][dm] = -1
                freed = np.concatenate(f_list) if f_list else np.empty(0, dtype=np.int32)

                nls, rk_b, rv_b, pk_b, max_nl_b, live_pos = build_head_routes_cpu_omp(
                    chosen, new_own, new_peak, num_threads=self.omp_threads
                )
                updated_live = [
                    [live_pos[l, h, :int(nls[l, h])].copy() for h in range(NUM_HEADS)]
                    for l in range(NUM_LAYERS)
                ]
                st['n'] = new_n
                st['cov_queries'] = new_cov_q
                st['mask'] = chosen
                st['own_slots'] = new_own
                st['peak'] = new_peak
                st['mass'] = new_mass
                st['cov_cum'] = new_cov
                st['residual'] = new_residual
                st['live_pos_to_log'] = updated_live
                return b, freed, rk_b, rv_b, pk_b, nls, max_nl_b

            res = [_worker(b) for b in range(self.B)]
            max_nl = max(int(item[6]) for item in res)
            rk_bulk = np.zeros((NUM_LAYERS, NUM_LOOPS, self.B, NUM_HEADS, max_nl), dtype=np.int32)
            rv_bulk = np.zeros((NUM_LAYERS, NUM_LOOPS, self.B, NUM_HEADS, max_nl), dtype=np.int32)
            pk_bulk = np.zeros((NUM_LAYERS, self.B, NUM_HEADS, max_nl), dtype=np.float32)
            nls_bulk = np.empty((NUM_LAYERS, self.B, NUM_HEADS), dtype=np.int32)
            all_f = []
            for b, fr, rk_b, rv_b, pk_b, nls, mnl in res:
                if len(fr):
                    all_f.append(fr)
                nls_bulk[:, b, :] = nls
                if mnl > 0:
                    rk_bulk[:, :, b, :, :mnl] = rk_b
                    rv_bulk[:, :, b, :, :mnl] = rv_b
                    pk_bulk[:, b, :, :mnl] = pk_b
            freed_all = np.concatenate(all_f) if all_f else np.empty(0, dtype=np.int32)
            return freed_all, rk_bulk, rv_bulk, pk_bulk, nls_bulk, max_nl, W

        if self.async_compress:
            self._bg_future = self._executor.submit(_bg_job)
        else:
            self._bg_future = self._executor.submit(_bg_job)
            self._apply_bg_compression_if_ready(wait=True)

    @torch.inference_mode()
    def decode_step(self, tok_ids: torch.Tensor, use_graph: bool = True) -> torch.Tensor:
        if use_graph and self.graph_stat is None:
            self.capture_decode_graph()

        n_step = self.B * NUM_LAYERS * NUM_LOOPS * NUM_HEADS
        if self.async_compress and self._bg_future is not None:
            if self._bg_future.done() or (self.vec_pool.free < n_step * 4):
                self._apply_bg_compression_if_ready(wait=True)

        nk = self.vec_pool.pop(n_step).reshape(NUM_LAYERS, NUM_LOOPS, self.B, NUM_HEADS)
        nv = self.vec_pool.pop(n_step).reshape(NUM_LAYERS, NUM_LOOPS, self.B, NUM_HEADS)
        self.pending_write_slots.append((nk, nv))

        self.static_tok.copy_(tok_ids)
        self.static_pos_ids.fill_(self.n)
        ring = self.step_idx & 3
        if self._pin_used[ring]:
            self._pin_events[ring].synchronize()
        self._pin_wk[ring].copy_(torch.from_numpy(nk))
        self._pin_wv[ring].copy_(torch.from_numpy(nv))
        self.static_write_k.copy_(self._pin_wk[ring], non_blocking=True)
        self.static_write_v.copy_(self._pin_wv[ring], non_blocking=True)
        self._pin_events[ring].record()
        self._pin_used[ring] = True

        do_stat = (self.stats_stride == 1) or ((self.step_idx % self.stats_stride) == 0)
        if not use_graph:
            logits = self._decode_body(record_stats=do_stat)
        elif do_stat or self.graph_nostat is None:
            self.graph_stat.replay()
            logits = self.static_logits_stat
        else:
            self.graph_nostat.replay()
            logits = self.static_logits_nostat

        self.n += 1
        self.step_idx += 1
        self.steps_since_compress += 1

        if self.steps_since_compress >= self.compress_interval:
            self._launch_compress_window()

        return logits


@torch.inference_mode()
def extract_shared_head_prefill(
    packed: PackedOuroBackbone,
    input_ids: torch.Tensor,
    obs_window: int | None = None,
    omp_threads: int = 16,
    pinned_threshold: int = 2048,
) -> dict:
    """Compute B=1 prefill KV + per-head peak/cov/mass + 6-pair residuals ONCE to share across eval arms.

    When obs_window is not None (e.g. 64), also stores both all-query stats (if needed) or pure obs-window stats.
    Actually if obs_window is an int, computes ONLY fast FA2 + obs_window stats (zero Pass2 overhead!).
    """
    B, N = input_ids.shape
    assert B == 1
    device = packed.lm_head_w.device
    pos_ids = torch.arange(N, device=device).unsqueeze(0)
    hidden = packed.embed_tokens(input_ids)
    cos, sin = packed.rotary_emb(hidden, pos_ids)

    W_obs = min(obs_window, N) if obs_window is not None else None
    causal_obs = None
    if W_obs is not None:
        q_pos = torch.arange(N - W_obs, N, device=device)[:, None]
        k_pos = torch.arange(N, device=device)[None, :]
        causal_obs = (k_pos <= q_pos).unsqueeze(0)

    is_pinned = (N >= pinned_threshold)
    peak_all = [None] * NUM_LAYERS
    cov_all = [None] * NUM_LAYERS

    if not is_pinned:
        loop_kv = [[None] * NUM_LOOPS for _ in range(NUM_LAYERS)]
        for r in range(NUM_LOOPS):
            for l in range(NUM_LAYERS):
                q, k, v = packed.prefill_qkv(l, hidden)
                q, k = _apply_rope(q, k, cos, sin)
                if W_obs is not None:
                    o = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).contiguous()
                    q_obs = q[0, :, -W_obs:, :]
                    sc = torch.matmul(q_obs, k[0].transpose(-1, -2)).float() * packed.scaling
                    sc.masked_fill_(~causal_obs, float('-inf'))
                    p = torch.softmax(sc, dim=-1)
                    cm_h = p.sum(dim=1).double() * 0.25
                    pk_h0 = p.amax(dim=1)
                    del q, q_obs, sc, p
                else:
                    o, pk_h, mh = a2kv_prefill_attn_with_stats(
                        q, k, v, packed.scaling, need_peak=True, return_per_head=True,
                    )
                    del q
                    cm_h = mh[0].double() * 0.25
                    pk_h0 = pk_h[0]
                    del pk_h, mh
                hidden = packed.prefill_post_attn(l, hidden, o)
                del o
                if r == 0:
                    peak_all[l], cov_all[l] = pk_h0, cm_h
                else:
                    peak_all[l] = torch.maximum(peak_all[l], pk_h0)
                    cov_all[l] = cov_all[l] + cm_h
                loop_kv[l][r] = (k[0], v[0])
                del k, v, pk_h0
            fused_rmsnorm(hidden, packed.final_norm_w, packed.eps, out=hidden)
        logits = torch.matmul(hidden[:, -1:, :], packed.lm_head_w.t())
        del hidden, cos, sin
        residual_np = np.empty((NUM_LAYERS, NUM_HEADS, 2, N, 6), dtype=np.float32)
        for l in range(NUM_LAYERS):
            ks = torch.stack([loop_kv[l][r][0] for r in range(NUM_LOOPS)], dim=1)
            vs = torch.stack([loop_kv[l][r][1] for r in range(NUM_LOOPS)], dim=1)
            x_l = torch.stack([ks, vs], dim=1)
            residual_np[l] = _compute_6pair_head_batched(x_l).cpu().numpy()
            del ks, vs, x_l
        kv_src = loop_kv
    else:
        copy_stream = torch.cuda.Stream(device=device)
        compute_stream = torch.cuda.current_stream(device)
        pin_buf = get_pinned_kv_buffers(N, 1)[0]
        ev_kv_ready = torch.cuda.Event()
        ev_d2h_done = torch.cuda.Event()
        for r in range(NUM_LOOPS):
            for l in range(NUM_LAYERS):
                q, k, v = packed.prefill_qkv(l, hidden)
                q, k = _apply_rope(q, k, cos, sin)
                ev_kv_ready.record(compute_stream)
                with torch.cuda.stream(copy_stream):
                    copy_stream.wait_event(ev_kv_ready)
                    pin_buf[l, 0, r].copy_(k[0], non_blocking=True)
                    pin_buf[l, 1, r].copy_(v[0], non_blocking=True)
                    ev_d2h_done.record(copy_stream)
                if W_obs is not None:
                    o = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).contiguous()
                    q_obs = q[0, :, -W_obs:, :]
                    sc = torch.matmul(q_obs, k[0].transpose(-1, -2)).float() * packed.scaling
                    sc.masked_fill_(~causal_obs, float('-inf'))
                    p = torch.softmax(sc, dim=-1)
                    cm_h = p.sum(dim=1).double() * 0.25
                    pk_h0 = p.amax(dim=1)
                    del q, q_obs, sc, p
                else:
                    o, pk_h, mh = a2kv_prefill_attn_with_stats(
                        q, k, v, packed.scaling, need_peak=True, return_per_head=True,
                    )
                    del q
                    cm_h = mh[0].double() * 0.25
                    pk_h0 = pk_h[0]
                    del pk_h, mh
                hidden = packed.prefill_post_attn(l, hidden, o)
                del o
                ev_d2h_done.synchronize()
                del k, v
                if r == 0:
                    peak_all[l], cov_all[l] = pk_h0, cm_h
                else:
                    peak_all[l] = torch.maximum(peak_all[l], pk_h0)
                    cov_all[l] = cov_all[l] + cm_h
                del pk_h0
            fused_rmsnorm(hidden, packed.final_norm_w, packed.eps, out=hidden)
        logits = torch.matmul(hidden[:, -1:, :], packed.lm_head_w.t())
        del hidden, cos, sin
        residual_np = compute_6pair_head_cpu_omp(pin_buf, N, num_threads=omp_threads)
        kv_src = pin_buf

    cov_q = float(W_obs if W_obs is not None else N)
    peak_np = torch.stack(peak_all, dim=0).cpu().numpy()
    cov_cum_np = torch.stack(cov_all, dim=0).cpu().numpy()
    mass_np = (cov_cum_np / cov_q).astype(np.float32)
    del peak_all, cov_all
    return dict(
        N=N, cov_queries=cov_q, is_pinned=is_pinned, kv_src=kv_src,
        peak_np=peak_np, mass_np=mass_np, cov_cum_np=cov_cum_np,
        residual_np=residual_np, logits=logits,
    )
