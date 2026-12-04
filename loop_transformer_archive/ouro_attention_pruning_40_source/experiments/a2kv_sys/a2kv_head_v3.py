"""Production Head-A2KV v3 Engine (Pure BF16, Zero Quantization, Zero Training):
  1. Bipartite Layer-0 Embedding-Boundary Dual Anchor (`{0, a_{0,h,k}}` on Layer 0; coherent `{a_{l,h,k}}` on L1..23)
  2. Exact Per-Loop Attention-Weighted Routing Cost `w_{l,h,r,t}` (both prefill AND online decode!)
  3. Asymmetric Value-over-Key Perturbation Scaling (`k_scale = 0.5`, reflecting 32x V-over-K sensitivity)
  4. Unified Regime-Adaptive Token Retention:
       - Short contexts with `br >= noev_br_thresh` (e.g. 50% & FlashLoop short `0.35-0.53`): ZERO eviction (`live=100%`)
       - Short contexts with `br < noev_br_thresh` (e.g. 75% `br=0.25`): Global Cross-Head Peak-Ranked Eviction (`global_live_cap`)
         or Head-A1 with Layer-0 protection (`l0_noev=True`)
       - Long contexts (`N >= 1024`): Head-A1 (`peak_pool_k=15`, `Sink(4)`, budget-aware `tau_long`) + `L0_dual` + Per-Loop `w4`
  5. Budget-Aware Coherent Anchor Law (`R3` when `br >= r3_br_thresh` / `avg_k >= 1.6`, `kv_ha23` otherwise)
  6. Full-Resolution Online Decode Stats (`stats_stride=1` on short prompts -> 100% decode spike capture!)
"""
import math
import numpy as np
import torch
import torch.nn.functional as F

from a2kv_backbone import HEAD_DIM, NUM_HEADS, NUM_LAYERS, NUM_LOOPS, PackedOuroBackbone
from a2kv_centroid_ops import (
    build_anchored_head_routes_cpu_omp,
    build_paired_head_routes_cpu_omp,
    head_a1_roots_sink_cpu_omp,
    materialize_anchored_pinned_cpu_omp,
    select_anchors_v3_cpu_omp,
    select_paired_anchors_v3_cpu_omp,
    solve_anchored_v3_cpu_omp,
    solve_paired_v3_cpu_omp,
    solve_vnest_v3_cpu_omp,
)
from a2kv_engine import FreeSlotPool
from a2kv_head_v2_engine import HeadA2KVv2Engine

_PAIRS = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
_POPCOUNT_LUT = np.array([bin(i).count('1') for i in range(16)], dtype=np.int64)


class HeadA2KVv3Engine(HeadA2KVv2Engine):
    """Production Head-A2KV v3 engine (persistent CUDA Graph + 16K/32K pinned prefill, Pure BF16)."""

    def __init__(
        self,
        packed: PackedOuroBackbone,
        batch_size: int = 1,
        max_len: int = 3072,
        budget_ratio: float = 0.25,
        prefill_budget_ratio: float | None = None,
        # Eviction mode: 'none' (100% live), 'global_peak' (global cross-head peak cap), 'tau' (Head-A1)
        evict_mode: str = 'global_peak',
        global_live_cap: float = 0.90,
        adaptive_tau: float | None = 0.99,
        l0_dual: bool = True,
        l0_noev: bool = True,
        l0_boost: float = 1.0,
        paired_kv: bool = True,
        vnest_kv: bool = False,
        v_cent123_k1: bool = False,
        anchor_mode: str = 'auto',   # 'auto' (R3 if br>=0.40 else kv_ha23), 'kv_ha23', 'R3', 'R2'
        r3_br_thresh: float = 0.40,
        use_loop_w: bool = True,
        k_scale: float = 0.5,
        l3_boost: float = 1.0,
        metric_nearest: bool = True,
        recent_frac: float = 0.05,
        recent_min: int = 4,
        sink_tokens: int = 4,
        a2_weight: str = 'mass',
        a2_peak_beta: float = 0.0,
        obs_window: int | None = None,
        peak_pool_k: int = 1,
        compress_interval: int = 32,
        stats_stride: int = 1,
        omp_threads: int = 16,
        pinned_threshold: int = 2048,
    ):
        super().__init__(
            packed, batch_size, max_len,
            budget_ratio=budget_ratio,
            prefill_budget_ratio=prefill_budget_ratio,
            adaptive_tau=adaptive_tau,
            recent_frac=recent_frac, recent_min=recent_min, sink_tokens=sink_tokens,
            a2_weight=a2_weight, a2_peak_beta=a2_peak_beta,
            obs_window=obs_window, peak_pool_k=peak_pool_k,
            compress_interval=compress_interval, stats_stride=stats_stride,
            omp_threads=omp_threads, pinned_threshold=pinned_threshold,
        )
        self.evict_mode = evict_mode
        self.global_live_cap = float(global_live_cap)
        self.l0_dual = bool(l0_dual)
        self.l0_noev = bool(l0_noev)
        self.l0_boost = float(l0_boost)
        self.paired_kv = bool(paired_kv)
        self.vnest_kv = bool(vnest_kv)
        self.v_cent123_k1 = bool(v_cent123_k1)
        self.anchor_mode = anchor_mode
        self.r3_br_thresh = float(r3_br_thresh)
        self.use_loop_w = bool(use_loop_w)
        self.k_scale = float(k_scale)
        self.l3_boost = float(l3_boost)
        self.metric_nearest = bool(metric_nearest)

    def reset_for_arm(
        self,
        budget_ratio: float,
        prefill_budget_ratio: float | None = None,
        evict_mode: str = 'global_peak',
        global_live_cap: float = 0.90,
        adaptive_tau: float | None = 0.99,
        l0_dual: bool = True,
        l0_noev: bool = True,
        l0_boost: float = 1.0,
        paired_kv: bool = True,
        vnest_kv: bool = False,
        v_cent123_k1: bool = False,
        anchor_mode: str = 'auto',
        r3_br_thresh: float = 0.40,
        use_loop_w: bool = True,
        k_scale: float = 0.5,
        l3_boost: float = 1.0,
        metric_nearest: bool = True,
        sink_tokens: int = 4,
        recent_frac: float = 0.05,
        recent_min: int = 4,
        a2_weight: str = 'mass',
        a2_peak_beta: float = 0.0,
        peak_pool_k: int = 1,
        stats_stride: int = 1,
    ):
        """Reset all mutable runtime state WITHOUT reallocating GPU buffers (keeps CUDA Graph valid!)."""
        self.budget_ratio = float(budget_ratio)
        self.prefill_budget_ratio = float(prefill_budget_ratio) if prefill_budget_ratio is not None else float(budget_ratio)
        self.evict_mode = evict_mode
        self.global_live_cap = float(global_live_cap)
        self.adaptive_tau = adaptive_tau
        self.l0_dual = bool(l0_dual)
        self.l0_noev = bool(l0_noev)
        self.l0_boost = float(l0_boost)
        self.paired_kv = bool(paired_kv)
        self.vnest_kv = bool(vnest_kv)
        self.v_cent123_k1 = bool(v_cent123_k1)
        self.anchor_mode = anchor_mode
        self.r3_br_thresh = float(r3_br_thresh)
        self.use_loop_w = bool(use_loop_w)
        self.k_scale = float(k_scale)
        self.l3_boost = float(l3_boost)
        self.metric_nearest = bool(metric_nearest)
        self.sink_tokens = int(sink_tokens)
        self.recent_frac = float(recent_frac)
        self.recent_min = int(recent_min)
        self.a2_weight = a2_weight
        self.a2_peak_beta = float(a2_peak_beta)
        self.peak_pool_k = int(peak_pool_k)
        self.stats_stride = int(stats_stride)

        self.vec_pool = FreeSlotPool(self.max_vecs)
        self.peak_acc.zero_()
        self.step_mass_delta.zero_()
        self.pending_write_slots.clear()
        self.n = 0
        self.step_idx = 0
        self.steps_since_compress = 0
        self.state = None

    def _effective_anchor_mode(self, br: float) -> str:
        if self.anchor_mode == 'auto':
            return 'R3' if br >= self.r3_br_thresh else 'kv_ha23'
        return self.anchor_mode

    def _build_scale_lhk(self, head_norm: np.ndarray) -> np.ndarray:
        sc = (1.0 / np.maximum(head_norm, 1e-6)).astype(np.float32)
        if self.k_scale != 1.0:
            sc[:, :, 0] *= self.k_scale
        if self.l0_boost != 1.0:
            sc[0] *= self.l0_boost
        return np.ascontiguousarray(sc)

    def _build_w_lhn4_and_peaks(self, cov_lr: np.ndarray, peak_lr: np.ndarray, cov_q: float):
        L, _, H, N = cov_lr.shape
        mass_lhn4 = np.transpose((cov_lr / max(cov_q, 1.0)).astype(np.float32), (0, 2, 3, 1))
        peak_lh = peak_lr.max(axis=1)  # [L, H, N]

        if self.peak_pool_k > 1 and N >= self.peak_pool_k:
            pad = self.peak_pool_k // 2
            pk_eff = F.max_pool1d(torch.from_numpy(peak_lh), kernel_size=self.peak_pool_k, stride=1, padding=pad).numpy()
            if pk_eff.shape[-1] != N:
                pk_eff = np.ascontiguousarray(pk_eff[..., :N])
            pk_lr_eff = F.max_pool1d(
                torch.from_numpy(peak_lr.reshape(L * 4, H, N)),
                kernel_size=self.peak_pool_k, stride=1, padding=pad,
            ).numpy().reshape(L, 4, H, N)
            if pk_lr_eff.shape[-1] != N:
                pk_lr_eff = np.ascontiguousarray(pk_lr_eff[..., :N])
        else:
            pk_eff = peak_lh
            pk_lr_eff = peak_lr

        if self.a2_weight == 'mass':
            w_lhn4 = np.ascontiguousarray(mass_lhn4)
            if not self.use_loop_w:
                w_mean = w_lhn4.mean(axis=-1, keepdims=True)
                w_lhn4 = np.ascontiguousarray(np.broadcast_to(w_mean, (L, H, N, 4)))
        elif not self.use_loop_w:
            # Exact v2 bit-for-bit parity on long contexts: use pooled max-across-loops peak_lh!
            mass_lh = mass_lhn4.mean(axis=-1)  # [L, H, N]
            pk_sum = np.maximum(pk_eff.sum(axis=-1, keepdims=True), 1e-8)
            w_lh = (mass_lh + (self.a2_peak_beta * (pk_eff / pk_sum)).astype(np.float32))
            w_lhn4 = np.ascontiguousarray(np.broadcast_to(w_lh[..., None], (L, H, N, 4)))
        else:
            pk_lhn4 = np.transpose(pk_lr_eff, (0, 2, 3, 1))
            pk_sum = np.maximum(pk_lhn4.sum(axis=2, keepdims=True), 1e-8)
            w_lhn4 = np.ascontiguousarray(mass_lhn4 + (self.a2_peak_beta * (pk_lhn4 / pk_sum)).astype(np.float32))

        return w_lhn4, pk_eff, peak_lh

    def _solve_v3(
        self,
        d6: np.ndarray,          # [L, H, 2, N, 6]
        scale_lhk: np.ndarray,   # [L, H, 2]
        cov_lr: np.ndarray,      # [L, 4, H, N]
        peak_lr: np.ndarray,     # [L, 4, H, N]
        cov_q: float,
        eligible: np.ndarray,    # [L, H, N] uint8
        avail: np.ndarray,       # [L, H, 2, N] uint8
        br: float,
        anchor_lhk: np.ndarray | None,
    ):
        L, H, _, N, _ = d6.shape
        w_lhn4, pk_eff, peak_lh = self._build_w_lhn4_and_peaks(cov_lr, peak_lr, cov_q)
        cov_cum_lh = cov_lr.sum(axis=1) * 0.25
        recent = min(N, max(self.recent_min, math.ceil(self.recent_frac * N)))
        sink_end = min(N, max(0, self.sink_tokens))

        # Step 1: Select live tokens (`roots`)
        if self.evict_mode == 'none' or br >= 0.95:
            roots = eligible.copy()
        elif self.evict_mode == 'tau':
            if self.adaptive_tau is None:
                roots = eligible.copy()
            else:
                roots = head_a1_roots_sink_cpu_omp(
                    eligible, pk_eff, cov_cum_lh, recent, self.sink_tokens,
                    float(self.adaptive_tau), num_threads=self.omp_threads,
                )
                if self.l0_noev:
                    roots[0] = eligible[0]
        elif self.evict_mode == 'global_peak':
            target_live = int(math.floor(L * H * N * self.global_live_cap))
            cur_el = int(eligible.sum())
            if cur_el <= target_live:
                roots = eligible.copy()
            else:
                prot = np.zeros((L, H, N), dtype=bool)
                if self.l0_noev:
                    prot[0] = (eligible[0] != 0)
                if sink_end > 0:
                    prot[:, :, :sink_end] |= (eligible[:, :, :sink_end] != 0)
                if recent > 0:
                    prot[:, :, N - recent:] |= (eligible[:, :, N - recent:] != 0)
                n_prot = int(prot.sum())
                roots = prot.astype(np.uint8)
                keep_extra = max(0, target_live - n_prot)
                cand = np.flatnonzero(((eligible != 0) & (~prot)).ravel())
                if keep_extra > 0 and len(cand) > 0:
                    if keep_extra < len(cand):
                        sc_c = pk_eff.ravel()[cand]
                        top = np.argpartition(-sc_c, keep_extra)[:keep_extra]
                        roots.ravel()[cand[top]] = 1
                    else:
                        roots.ravel()[cand] = 1
        else:
            raise ValueError(f'Unknown evict_mode: {self.evict_mode}')

        # Step 2: Strict budget compliance on base root vectors (L0_dual costs 4 vecs/tok; L1..23 costs 2 vecs/tok)
        total_budget_vecs = int(math.floor(L * 4 * H * 2 * N * br))
        l0_mult = 4 if self.l0_dual else 2
        used_root_vecs = int(roots[0].sum()) * l0_mult + int(roots[1:].sum()) * 2
        if used_root_vecs > total_budget_vecs:
            need_drop = (used_root_vecs - total_budget_vecs + 1) // 2
            prot = np.zeros((L, H, N), dtype=bool)
            if self.l0_noev:
                prot[0] = True
            if sink_end > 0:
                prot[:, :, :sink_end] = True
            if recent > 0:
                prot[:, :, N - recent:] = True
            cand = np.flatnonzero(((roots != 0) & (~prot)).ravel())
            if len(cand) >= need_drop:
                sc_c = pk_eff.ravel()[cand]
                drop_idx = cand[np.argpartition(sc_c, min(need_drop, len(cand) - 1))[:need_drop]]
                roots.ravel()[drop_idx] = 0
            else:
                # Drop all non-protected first, then trim remaining non-L0 protected, then L0 if extreme
                roots.ravel()[cand] = 0
                used_root_vecs = int(roots[0].sum()) * l0_mult + int(roots[1:].sum()) * 2
                if used_root_vecs > total_budget_vecs:
                    rem_drop = (used_root_vecs - total_budget_vecs + 1) // 2
                    cand2 = np.flatnonzero((roots[1:] != 0).ravel())
                    if len(cand2) > 0:
                        k_d = min(rem_drop, len(cand2))
                        sc2 = pk_eff[1:].ravel()[cand2]
                        drop2 = cand2[np.argpartition(sc2, min(k_d, len(cand2) - 1))[:k_d]]
                        roots[1:].ravel()[drop2] = 0
                    used_root_vecs = int(roots[0].sum()) * l0_mult + int(roots[1:].sum()) * 2
                    if used_root_vecs > total_budget_vecs:
                        rem_l0 = (used_root_vecs - total_budget_vecs + l0_mult - 1) // l0_mult
                        cand0 = np.flatnonzero((roots[0] != 0).ravel())
                        if len(cand0) > 0:
                            k_d = min(rem_l0, len(cand0))
                            sc0 = pk_eff[0].ravel()[cand0]
                            drop0 = cand0[np.argpartition(sc0, min(k_d, len(cand0) - 1))[:k_d]]
                            roots[0].ravel()[drop0] = 0

        # Step 3: Coherent per-head anchor selection (fixed for request lifetime after prefill!)
        if anchor_lhk is None:
            amode = self._effective_anchor_mode(br)
            if self.paired_kv or self.vnest_kv:
                anchor_lhk = select_paired_anchors_v3_cpu_omp(
                    d6, scale_lhk, w_lhn4,
                    anchor_mode=amode, l0_dual=self.l0_dual, l3_boost=self.l3_boost,
                    num_threads=self.omp_threads,
                )
            else:
                anchor_lhk = select_anchors_v3_cpu_omp(
                    d6, scale_lhk, w_lhn4,
                    anchor_mode=amode, l0_dual=self.l0_dual, l3_boost=self.l3_boost,
                    num_threads=self.omp_threads,
                )

        # Step 4: Exact global convex-hull A2 allocation (Value-Nested, Paired K-V, or Independent K/V!)
        if self.vnest_kv:
            chosen = solve_vnest_v3_cpu_omp(
                d6, scale_lhk, w_lhn4, avail, roots, anchor_lhk,
                total_budget_vecs=total_budget_vecs,
                l0_dual=self.l0_dual, l3_boost=self.l3_boost, metric_nearest=self.metric_nearest,
                num_threads=self.omp_threads,
            )
        elif self.paired_kv:
            chosen = solve_paired_v3_cpu_omp(
                d6, scale_lhk, w_lhn4, avail, roots, anchor_lhk,
                total_budget_vecs=total_budget_vecs,
                l0_dual=self.l0_dual, l3_boost=self.l3_boost, metric_nearest=self.metric_nearest,
                num_threads=self.omp_threads,
            )
        else:
            live = np.ascontiguousarray(np.broadcast_to(roots[:, :, None, :], (L, H, 2, N)))
            chosen = solve_anchored_v3_cpu_omp(
                d6, scale_lhk, w_lhn4, avail, live, anchor_lhk,
                total_budget_vecs=total_budget_vecs,
                l0_dual=self.l0_dual, l3_boost=self.l3_boost, metric_nearest=self.metric_nearest,
                num_threads=self.omp_threads,
            )
        return roots, chosen, anchor_lhk, peak_lh

    @torch.inference_mode()
    def load_from_shared_prefill(self, shared: dict) -> torch.Tensor:
        N = shared['N']
        # Zero-copy read-only views (HeadA2KVv3Engine never mutates these arrays in-place; saves 1.8GB/arm at 32K!)
        cov_lr = shared['cov_lr']            # [L, 4, H, N] fp64
        peak_lr = shared['peak_lr']          # [L, 4, H, N] fp32
        d6 = shared['d6']                    # [L, H, 2, N, 6] fp32
        head_norm = shared['norm2']          # [L, H, 2] fp32
        cov_q = float(shared['cov_queries'])
        scale_lhk = self._build_scale_lhk(head_norm)

        L = self.num_layers
        avail = np.full((L, NUM_HEADS, 2, N), 15, dtype=np.uint8)
        eligible = np.ones((L, NUM_HEADS, N), dtype=np.uint8)
        roots, chosen, anchor_lhk, peak_lh = self._solve_v3(
            d6, scale_lhk, cov_lr, peak_lr, cov_q,
            eligible, avail, self.prefill_budget_ratio, None,
        )

        if not shared['is_pinned']:
            lkv = shared['kv_src']
            own_raw = np.full((L, NUM_HEADS, 2, N, 4), -1, dtype=np.int32)
            for l in range(L):
                for kind in range(2):
                    for r in range(4):
                        sel = (chosen[l, :, kind, :] & (1 << r)) != 0
                        hs, ts = np.nonzero(sel)
                        if len(hs) == 0:
                            continue
                        sids = self.vec_pool.pop(len(hs))
                        own_raw[l, hs, kind, ts, r] = sids
                        self._kv_vec_slab[torch.from_numpy(sids).to(self.device, dtype=torch.long)] = lkv[l][r][kind][
                            torch.from_numpy(hs).to(self.device, dtype=torch.long),
                            torch.from_numpy(ts).to(self.device, dtype=torch.long),
                        ]
            # Optional Hybrid On-Manifold-K + Convergent-Centroid-V(1,2,3) for k=1 Value slots on L1..L-1!
            if self.v_cent123_k1:
                for l in range(1, L):
                    mV = chosen[l, :, 1, :]  # [H, N]
                    is_k1 = (_POPCOUNT_LUT[mV] == 1)
                    if not np.any(is_k1):
                        continue
                    hs, ts = np.nonzero(is_k1)
                    # Find which loop bit is set (anchor r_a)
                    sids_list = [own_raw[l, h, 1, t, int(anchor_lhk[l, h, 1])] for h, t in zip(hs, ts)]
                    dst_s = torch.tensor(sids_list, device=self.device, dtype=torch.long)
                    ht = torch.from_numpy(hs).to(self.device, dtype=torch.long)
                    tt = torch.from_numpy(ts).to(self.device, dtype=torch.long)
                    # cov_lr[l, 1:4, hs, ts] has shape [M, 3] (NumPy puts fancy-indexed axis 0 first!)
                    w123 = torch.from_numpy(np.ascontiguousarray(cov_lr[l, 1:4, hs, ts], dtype=np.float32)).to(self.device)  # [M, 3]
                    w123 = w123 + w123.sum(dim=-1, keepdim=True) * 1e-5 + 1e-8
                    w123 = w123 / w123.sum(dim=-1, keepdim=True)
                    v1 = lkv[l][1][1][ht, tt].float()
                    v2 = lkv[l][2][1][ht, tt].float()
                    v3 = lkv[l][3][1][ht, tt].float()
                    vc = (v1 * w123[:, 0:1] + v2 * w123[:, 1:2] + v3 * w123[:, 2:3]).to(torch.bfloat16)
                    self._kv_vec_slab[dst_s] = vc
        else:
            pin_buf = shared['kv_src']
            counts = _POPCOUNT_LUT[chosen].reshape(L * NUM_HEADS * 2, N).sum(axis=1)
            total_vecs = int(counts.sum())
            slice_offs = np.zeros(L * NUM_HEADS * 2, dtype=np.int64)
            if len(counts) > 1:
                slice_offs[1:] = np.cumsum(counts[:-1])
            all_sids = self.vec_pool.pop(total_vecs)[::-1].copy() if total_vecs > 0 else np.empty(0, dtype=np.int32)
            vec_cpu = torch.empty((total_vecs, HEAD_DIM), dtype=torch.bfloat16)
            own_raw = materialize_anchored_pinned_cpu_omp(
                pin_buf, chosen, all_sids, slice_offs, vec_cpu, num_threads=self.omp_threads
            )
            if total_vecs > 0:
                is_contig = (
                    (int(all_sids[-1]) - int(all_sids[0]) == total_vecs - 1)
                    and bool(np.all(np.diff(all_sids) == 1))
                )
                CHUNK = 262144
                if is_contig:
                    s0 = int(all_sids[0])
                    for s in range(0, total_vecs, CHUNK):
                        e = min(s + CHUNK, total_vecs)
                        self._kv_vec_slab[s0 + s:s0 + e].copy_(vec_cpu[s:e], non_blocking=False)
                else:
                    for s in range(0, total_vecs, CHUNK):
                        e = min(s + CHUNK, total_vecs)
                        dst_idx = torch.from_numpy(all_sids[s:e]).to(self.device, dtype=torch.long)
                        self._kv_vec_slab[dst_idx] = vec_cpu[s:e].to(self.device, non_blocking=True)
            del vec_cpu

        if self.paired_kv and not self.vnest_kv:
            nls, rk_b, rv_b, pk_b, max_nl, live_pos = build_paired_head_routes_cpu_omp(
                chosen, own_raw, anchor_lhk, d6, scale_lhk, peak_lh,
                metric_nearest=self.metric_nearest, num_threads=self.omp_threads,
            )
        else:
            nls, rk_b, rv_b, pk_b, max_nl, live_pos = build_anchored_head_routes_cpu_omp(
                chosen, own_raw, anchor_lhk, peak_lh,
                d6=d6 if self.metric_nearest else None,
                metric_nearest=self.metric_nearest,
                num_threads=self.omp_threads,
            )
        self.peak_acc.zero_()
        self.step_mass_delta.zero_()
        if max_nl > 0:
            self.route_k[:, :, 0, :, :max_nl].copy_(torch.from_numpy(rk_b), non_blocking=True)
            self.route_v[:, :, 0, :, :max_nl].copy_(torch.from_numpy(rv_b), non_blocking=True)
            self.peak_acc[:, 0, :, :max_nl].copy_(torch.from_numpy(pk_b), non_blocking=True)
        nls_t = torch.from_numpy(nls).to(self.device, non_blocking=True)
        self.live_len_write[:, 0, :].copy_(nls_t)
        self.live_len_attn[:, 0, :].copy_(nls_t + 1)

        self.state = dict(
            n=N, cov_queries=cov_q, mask=chosen, own_raw=own_raw, anchor_lhk=anchor_lhk,
            cov_lr=cov_lr, peak_lr=peak_lr, scale_lhk=scale_lhk, d6=d6,
            live_pos_to_log=[
                [live_pos[l, h, :int(nls[l, h])].copy() for h in range(NUM_HEADS)]
                for l in range(L)
            ],
        )
        self.n = N
        self.step_idx = 0
        self.steps_since_compress = 0
        self.pending_write_slots.clear()
        return shared['logits']

    @torch.inference_mode()
    def _compress_window(self):
        W = len(self.pending_write_slots)
        if W == 0:
            return
        L = self.num_layers
        st = self.state
        old_n = st['n']
        new_n = old_n + W
        old_live = st['live_pos_to_log']
        anchor_lhk = st['anchor_lhk']

        new_slots = np.empty((L, NUM_HEADS, 2, W, 4), dtype=np.int32)
        for ti, (nk, nv) in enumerate(self.pending_write_slots):
            new_slots[:, :, 0, ti, :] = np.transpose(nk[:, :, 0, :], (0, 2, 1))
            new_slots[:, :, 1, ti, :] = np.transpose(nv[:, :, 0, :], (0, 2, 1))
        self.pending_write_slots.clear()
        self.steps_since_compress = 0

        flat_s = torch.from_numpy(new_slots.reshape(-1)).to(self.device, dtype=torch.long)
        nv4 = self._kv_vec_slab[flat_s].view(-1, 4, HEAD_DIM).float()
        d6_new = torch.stack(
            [(nv4[:, j] - nv4[:, i]).square().sum(-1) for i, j in _PAIRS], dim=-1
        ).cpu().numpy().reshape(L, NUM_HEADS, 2, W, 6)
        del flat_s, nv4

        max_len_now = int(self.live_len_write.max().item())
        pk_snap = self.peak_acc[:, 0, :, :max_len_now].cpu().numpy()  # [L, H, max_len_now]
        # a2kv_head_cuda.cu multiplies each loop's attention weight by 0.25f -> undo 0.25f for exact per-loop mass!
        md_snap = self.step_mass_delta[:, :, 0, :, :max_len_now].cpu().numpy() * (4.0 * float(self.stats_stride))
        self.step_mass_delta[:, :, 0, :, :max_len_now].zero_()

        new_cov_q = st['cov_queries'] + float(W)
        new_cov_lr = np.empty((L, NUM_LOOPS, NUM_HEADS, new_n), dtype=np.float64)
        new_cov_lr[:, :, :, :old_n] = st['cov_lr']
        new_peak_lr = np.empty((L, NUM_LOOPS, NUM_HEADS, new_n), dtype=np.float32)
        new_peak_lr[:, :, :, :old_n] = st['peak_lr']

        for l in range(L):
            for h in range(NUM_HEADS):
                lp = old_live[l][h]
                nlo = len(lp)
                if nlo > 0:
                    for r in range(NUM_LOOPS):
                        new_cov_lr[l, r, h, lp] += md_snap[l, r, h, :nlo].astype(np.float64)
                        new_peak_lr[l, r, h, lp] = np.maximum(new_peak_lr[l, r, h, lp], pk_snap[l, h, :nlo])
                for r in range(NUM_LOOPS):
                    new_cov_lr[l, r, h, old_n:new_n] = md_snap[l, r, h, nlo:nlo + W].astype(np.float64)
                    new_peak_lr[l, r, h, old_n:new_n] = pk_snap[l, h, nlo:nlo + W]

        avail = np.full((L, NUM_HEADS, 2, new_n), 15, dtype=np.uint8)
        avail[:, :, :, :old_n] = st['mask']
        eligible = (avail[:, :, 0, :] != 0).astype(np.uint8)
        d6_all = np.concatenate((st['d6'], d6_new), axis=3)
        own_raw = np.concatenate((st['own_raw'], new_slots), axis=3)

        roots, chosen, _, peak_lh = self._solve_v3(
            d6_all, st['scale_lhk'], new_cov_lr, new_peak_lr, new_cov_q,
            eligible, avail, self.budget_ratio, anchor_lhk,
        )

        dropped = avail & (~chosen)
        # Before freeing dropped slots, update any newly k=1 Value slots on L1..23 to Convergent-Centroid-V(1,2,3)!
        if self.v_cent123_k1:
            # Find tokens on L1..23 whose Value JUST transitioned from k>=2 (in avail) to k==1 (in chosen)!
            avV = avail[1:, :, 1, :]
            chV = chosen[1:, :, 1, :]
            trans = (_POPCOUNT_LUT[avV] >= 2) & (_POPCOUNT_LUT[chV] == 1)
            if np.any(trans):
                ls_r, hs, ts = np.nonzero(trans)
                ls = ls_r + 1
                dst_list, s1_l, s2_l, s3_l, w1_l, w2_l, w3_l = [], [], [], [], [], [], []
                for l, h, t in zip(ls, hs, ts):
                    a = int(anchor_lhk[l, h, 1])
                    os4 = own_raw[l, h, 1, t]
                    dst = int(os4[a])
                    if dst < 0:
                        continue
                    # Use whichever of loops {1,2,3} are currently resident in avail!
                    av_t = int(avail[l, h, 1, t])
                    rs = [r for r in (1, 2, 3) if (av_t & (1 << r)) and os4[r] >= 0]
                    if len(rs) < 2:
                        continue
                    ws = [float(new_cov_lr[l, r, h, t]) + 1e-6 for r in rs]
                    wtot = sum(ws)
                    dst_list.append(dst)
                    s1_l.append(int(os4[rs[0]])); w1_l.append(ws[0] / wtot)
                    s2_l.append(int(os4[rs[1]])); w2_l.append(ws[1] / wtot)
                    if len(rs) == 3:
                        s3_l.append(int(os4[rs[2]])); w3_l.append(ws[2] / wtot)
                    else:
                        s3_l.append(int(os4[rs[0]])); w3_l.append(0.0)
                if dst_list:
                    dst_t = torch.tensor(dst_list, device=self.device, dtype=torch.long)
                    s1_t = torch.tensor(s1_l, device=self.device, dtype=torch.long)
                    s2_t = torch.tensor(s2_l, device=self.device, dtype=torch.long)
                    s3_t = torch.tensor(s3_l, device=self.device, dtype=torch.long)
                    w1_t = torch.tensor(w1_l, device=self.device, dtype=torch.float32).unsqueeze(-1)
                    w2_t = torch.tensor(w2_l, device=self.device, dtype=torch.float32).unsqueeze(-1)
                    w3_t = torch.tensor(w3_l, device=self.device, dtype=torch.float32).unsqueeze(-1)
                    vc = (
                        self._kv_vec_slab[s1_t].float() * w1_t
                        + self._kv_vec_slab[s2_t].float() * w2_t
                        + self._kv_vec_slab[s3_t].float() * w3_t
                    ).to(torch.bfloat16)
                    self._kv_vec_slab[dst_t] = vc
        f_list = []
        for r in range(4):
            dm = (dropped & (1 << r)) != 0
            if np.any(dm):
                s = own_raw[..., r][dm]
                s = s[s >= 0]
                if len(s):
                    f_list.append(s)
                own_raw[..., r][dm] = -1
        if f_list:
            self.vec_pool.push(np.concatenate(f_list))

        if self.paired_kv and not self.vnest_kv:
            nls, rk_b, rv_b, pk_b, max_nl, live_pos = build_paired_head_routes_cpu_omp(
                chosen, own_raw, anchor_lhk, d6_all, st['scale_lhk'], peak_lh,
                metric_nearest=self.metric_nearest, num_threads=self.omp_threads,
            )
        else:
            nls, rk_b, rv_b, pk_b, max_nl, live_pos = build_anchored_head_routes_cpu_omp(
                chosen, own_raw, anchor_lhk, peak_lh,
                d6=d6_all if self.metric_nearest else None,
                metric_nearest=self.metric_nearest,
                num_threads=self.omp_threads,
            )
        if max_nl > 0:
            self.route_k[:, :, 0, :, :max_nl].copy_(torch.from_numpy(rk_b), non_blocking=True)
            self.route_v[:, :, 0, :, :max_nl].copy_(torch.from_numpy(rv_b), non_blocking=True)
            self.peak_acc[:, 0, :, :max_nl].copy_(torch.from_numpy(pk_b), non_blocking=True)
        if max_len_now > max_nl:
            self.peak_acc[:, 0, :, max_nl:max_len_now].zero_()
        nls_t = torch.from_numpy(nls).to(self.device, non_blocking=True)
        self.live_len_write[:, 0, :].copy_(nls_t)
        self.live_len_attn[:, 0, :].copy_(nls_t + 1)

        st['n'] = new_n
        st['cov_queries'] = new_cov_q
        st['mask'] = chosen
        st['own_raw'] = own_raw
        st['cov_lr'] = new_cov_lr
        st['peak_lr'] = new_peak_lr
        st['d6'] = d6_all
        st['live_pos_to_log'] = [
            [live_pos[l, h, :int(nls[l, h])].copy() for h in range(NUM_HEADS)]
            for l in range(L)
        ]
