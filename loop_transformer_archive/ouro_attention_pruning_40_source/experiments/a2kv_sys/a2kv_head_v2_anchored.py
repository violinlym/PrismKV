"""Production Head-A2KV v2 Engine: Coherent Head-Adaptive Convergent Anchor Routing
with Metric-Optimal Nearest-Resident Assignment, Head-Normalized Output-Perturbation Cost,
and Mandatory Attention Sink Protection.

Pure BF16, ZERO KV quantization, ZERO training, exact on-manifold loop vectors,
unified 256B single-vector slab, native sm_80 CUDA Graph decode, and 16K/32K pinned prefill!
"""
import math
import numpy as np
import torch
import torch.nn.functional as F

from a2kv_backbone import HEAD_DIM, NUM_HEADS, NUM_LAYERS, NUM_LOOPS, PackedOuroBackbone
from a2kv_centroid_ops import (
    build_anchored_head_routes_cpu_omp,
    head_a1_roots_sink_cpu_omp,
    materialize_anchored_pinned_cpu_omp,
    solve_anchored_8masks_cpu_omp,
)
from a2kv_engine import FreeSlotPool
from a2kv_head_v2_engine import HeadA2KVv2Engine, extract_shared_head_v2_prefill

_PAIRS = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
_ANC_PAIRS = (
    (0, 1, 2),  # a=0
    (0, 3, 4),  # a=1
    (1, 3, 5),  # a=2
    (2, 4, 5),  # a=3
)
_POPCOUNT_LUT = np.array([bin(i).count('1') for i in range(16)], dtype=np.int64)


def select_coherent_anchors(
    d_sc: np.ndarray,        # [L, H, 2, N, 6] fp32
    w_lh: np.ndarray,        # [L, H, N] fp32
    anchor_mode: str = 'ha23',  # 'R3', 'R2', 'ha23', 'kv_ha23', 'ha0123', 'kv_ha0123'
    l3_boost: float = 1.0,
) -> np.ndarray:
    """Return anchor_lhk [L, H, 2] uint8 preserving 100% intra-head cross-token Key coherence."""
    L, H = w_lh.shape[:2]
    if anchor_mode == 'R3':
        return np.full((L, H, 2), 3, dtype=np.uint8)
    if anchor_mode == 'R2':
        return np.full((L, H, 2), 2, dtype=np.uint8)

    indep_kv = anchor_mode.startswith('kv_')
    cands = (2, 3) if '23' in anchor_mode else (0, 1, 2, 3)
    # Weighted 6-pair error summed over tokens N: [L, H, 2, 6]
    wd_lhk = (d_sc * w_lh[:, :, None, :, None]).sum(axis=3)

    if indep_kv:
        best_e = np.full((L, H, 2), 1e38, dtype=np.float64)
        best_a = np.full((L, H, 2), 3, dtype=np.uint8)
        for a in cands:
            p0, p1, p2 = _ANC_PAIRS[a]
            e = wd_lhk[:, :, :, p0] + wd_lhk[:, :, :, p1] + wd_lhk[:, :, :, p2] * (l3_boost if a != 3 else 1.0)
            upd = e < best_e
            best_e[upd] = e[upd]
            best_a[upd] = a
        return best_a

    # Shared across K & V per (l, h) head
    wd_lh = wd_lhk.sum(axis=2)  # [L, H, 6]
    best_e = np.full((L, H), 1e38, dtype=np.float64)
    best_a = np.full((L, H), 3, dtype=np.uint8)
    for a in cands:
        p0, p1, p2 = _ANC_PAIRS[a]
        e = wd_lh[:, :, p0] + wd_lh[:, :, p1] + wd_lh[:, :, p2] * (l3_boost if a != 3 else 1.0)
        upd = e < best_e
        best_e[upd] = e[upd]
        best_a[upd] = a
    return np.ascontiguousarray(np.broadcast_to(best_a[:, :, None], (L, H, 2)))


class HeadA2KVv2AnchoredEngine(HeadA2KVv2Engine):
    """Clean production Head-A2KV v2 engine (zero stale-stats leak, full 16K/32K pinned + CUDA Graph support)."""

    def __init__(
        self,
        packed: PackedOuroBackbone,
        batch_size: int = 1,
        max_len: int = 3072,
        budget_ratio: float = 0.25,
        prefill_budget_ratio: float | None = None,
        adaptive_tau: float | None = 0.99,
        anchor_mode: str = 'ha23',
        cost_mode: str = 'head_norm',
        metric_nearest: bool = False,
        l3_boost: float = 1.0,
        recent_frac: float = 0.20,
        recent_min: int = 16,
        sink_tokens: int = 4,
        a2_weight: str = 'mass',
        a2_peak_beta: float = 0.0,
        obs_window: int | None = None,
        peak_pool_k: int = 1,
        compress_interval: int = 32,
        stats_stride: int = 4,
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
        self.anchor_mode = anchor_mode
        self.cost_mode = cost_mode
        self.metric_nearest = bool(metric_nearest)
        self.l3_boost = float(l3_boost)

    def reset_for_arm(
        self,
        budget_ratio: float,
        prefill_budget_ratio: float | None = None,
        adaptive_tau: float | None = 0.99,
        anchor_mode: str = 'ha23',
        cost_mode: str = 'head_norm',
        metric_nearest: bool = False,
        sink_tokens: int = 4,
        l3_boost: float = 1.0,
        recent_frac: float | None = None,
        recent_min: int | None = None,
        a2_weight: str | None = None,
        a2_peak_beta: float | None = None,
        peak_pool_k: int | None = None,
    ):
        """Reset all mutable runtime state WITHOUT reallocating GPU buffers (keeps CUDA Graph valid!)."""
        self.budget_ratio = float(budget_ratio)
        self.prefill_budget_ratio = float(prefill_budget_ratio) if prefill_budget_ratio is not None else float(budget_ratio)
        self.adaptive_tau = adaptive_tau
        self.anchor_mode = anchor_mode
        self.cost_mode = cost_mode
        self.metric_nearest = bool(metric_nearest)
        self.sink_tokens = int(sink_tokens)
        self.l3_boost = float(l3_boost)
        if recent_frac is not None: self.recent_frac = float(recent_frac)
        if recent_min is not None: self.recent_min = int(recent_min)
        if a2_weight is not None: self.a2_weight = a2_weight
        if a2_peak_beta is not None: self.a2_peak_beta = float(a2_peak_beta)
        if peak_pool_k is not None: self.peak_pool_k = int(peak_pool_k)

        self.vec_pool = FreeSlotPool(self.max_vecs)
        self.peak_acc.zero_()
        self.step_mass_delta.zero_()
        self.pending_write_slots.clear()
        self.n = 0
        self.step_idx = 0
        self.steps_since_compress = 0
        self.state = None

    def _solve(
        self,
        d6: np.ndarray,
        tok_norm: np.ndarray | None,
        head_norm: np.ndarray,
        mass_lh: np.ndarray,
        peak_lh: np.ndarray,
        cov_cum_lh: np.ndarray,
        eligible: np.ndarray,
        avail: np.ndarray,
        br: float,
        anchor_lhk: np.ndarray | None,
    ):
        L, H, _, N, _ = d6.shape
        if self.peak_pool_k > 1 and N >= self.peak_pool_k:
            pad = self.peak_pool_k // 2
            pk_eff = F.max_pool1d(torch.from_numpy(peak_lh), kernel_size=self.peak_pool_k, stride=1, padding=pad).numpy()
            if pk_eff.shape[-1] != N:
                pk_eff = np.ascontiguousarray(pk_eff[..., :N])
        else:
            pk_eff = peak_lh

        if self.adaptive_tau is None or br >= 0.95:
            roots = eligible.copy()
        else:
            recent = min(N, max(self.recent_min, math.ceil(self.recent_frac * N)))
            roots = head_a1_roots_sink_cpu_omp(
                eligible, pk_eff, cov_cum_lh, recent, self.sink_tokens,
                float(self.adaptive_tau), num_threads=self.omp_threads,
            )

        total_budget_vecs = int(math.floor(L * 4 * H * 2 * N * br))
        root_vecs = int(roots.sum()) * 2
        if root_vecs > total_budget_vecs:
            # Strict budget enforcement (e.g., if FlashLoop Protocol A has br < 0.25)
            max_roots = total_budget_vecs // 2
            live_mask = (roots != 0)
            scores = pk_eff[live_mask]
            if len(scores) > max_roots:
                thresh = np.partition(scores, len(scores) - max_roots)[len(scores) - max_roots]
                keep = live_mask & (pk_eff > thresh)
                rem = max_roots - int(keep.sum())
                if rem > 0:
                    ties = np.flatnonzero((live_mask & (pk_eff == thresh)).ravel())[:rem]
                    keep.ravel()[ties] = True
                roots = keep.astype(np.uint8)
                root_vecs = int(roots.sum()) * 2

        free_extra = max(0, total_budget_vecs - root_vecs)

        if self.a2_weight == 'mass':
            w_lh = mass_lh
        else:
            pk_sum = np.maximum(pk_eff.sum(axis=-1, keepdims=True), 1e-8)
            w_lh = mass_lh + (self.a2_peak_beta * (pk_eff / pk_sum)).astype(np.float32)

        if self.cost_mode == 'rel':
            assert tok_norm is not None
            d_sc = d6 / np.maximum(tok_norm[..., None], 1e-12)
        else:
            d_sc = d6 / np.maximum(head_norm[:, :, :, None, None], 1e-6)

        if anchor_lhk is None:
            anchor_lhk = select_coherent_anchors(d_sc, w_lh, self.anchor_mode, self.l3_boost)

        d_scaled = np.ascontiguousarray(d_sc * w_lh[:, :, None, :, None], dtype=np.float32)
        live = np.ascontiguousarray(np.broadcast_to(roots[:, :, None, :], (L, H, 2, N)))
        chosen = solve_anchored_8masks_cpu_omp(
            d_scaled, avail, live, anchor_lhk, free_extra,
            l3_boost=self.l3_boost, metric_nearest=self.metric_nearest,
            num_threads=self.omp_threads,
        )
        return roots, chosen, anchor_lhk

    @torch.inference_mode()
    def load_from_shared_prefill(self, shared: dict) -> torch.Tensor:
        N = shared['N']
        cov_lr = shared['cov_lr']
        peak_lr = shared['peak_lr']
        d6 = shared['d6']
        head_norm = shared['norm2']
        tok_norm = shared.get('tok_norm', None)
        cov_q = float(shared['cov_queries'])
        cov_cum_lh = cov_lr.sum(axis=1) * 0.25
        mass_lh = (cov_cum_lh / max(cov_q, 1.0)).astype(np.float32)
        peak_lh = peak_lr.max(axis=1)

        avail = np.full((NUM_LAYERS, NUM_HEADS, 2, N), 15, dtype=np.uint8)
        eligible = np.ones((NUM_LAYERS, NUM_HEADS, N), dtype=np.uint8)
        roots, chosen, anchor_lhk = self._solve(
            d6, tok_norm, head_norm, mass_lh, peak_lh, cov_cum_lh,
            eligible, avail, self.prefill_budget_ratio, None,
        )

        if not shared['is_pinned']:
            lkv = shared['kv_src']
            own_raw = np.full((NUM_LAYERS, NUM_HEADS, 2, N, 4), -1, dtype=np.int32)
            for l in range(NUM_LAYERS):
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
        else:
            pin_buf = shared['kv_src']
            counts = _POPCOUNT_LUT[chosen].reshape(NUM_LAYERS * NUM_HEADS * 2, N).sum(axis=1)
            total_vecs = int(counts.sum())
            slice_offs = np.zeros(NUM_LAYERS * NUM_HEADS * 2, dtype=np.int64)
            if len(counts) > 1:
                slice_offs[1:] = np.cumsum(counts[:-1])
            all_sids = self.vec_pool.pop(total_vecs)
            vec_cpu = torch.empty((total_vecs, HEAD_DIM), dtype=torch.bfloat16)
            own_raw = materialize_anchored_pinned_cpu_omp(
                pin_buf, chosen, all_sids, slice_offs, vec_cpu, num_threads=self.omp_threads
            )
            # Copy materialized vectors to GPU slab in chunks
            CHUNK = 131072
            for s in range(0, total_vecs, CHUNK):
                e = min(s + CHUNK, total_vecs)
                dst_idx = torch.from_numpy(all_sids[s:e]).to(self.device, dtype=torch.long)
                self._kv_vec_slab[dst_idx] = vec_cpu[s:e].to(self.device, non_blocking=True)
            del vec_cpu

        nls, rk_b, rv_b, pk_b, max_nl, live_pos = build_anchored_head_routes_cpu_omp(
            chosen, own_raw, anchor_lhk, peak_lh,
            d6=d6 if self.metric_nearest else None,
            metric_nearest=self.metric_nearest,
            num_threads=self.omp_threads,
        )
        # ALWAYS zero full stats tensors before writing new request/arm (prevents stale state leak!)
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
            cov_cum_lh=cov_cum_lh, peak_lh=peak_lh, d6=d6.copy(),
            tok_norm=tok_norm.copy() if tok_norm is not None else None,
            head_norm=head_norm,
            live_pos_to_log=[
                [live_pos[l, h, :int(nls[l, h])].copy() for h in range(NUM_HEADS)]
                for l in range(NUM_LAYERS)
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
        st = self.state
        old_n = st['n']
        new_n = old_n + W
        old_live = st['live_pos_to_log']
        anchor_lhk = st['anchor_lhk']

        new_slots = np.empty((NUM_LAYERS, NUM_HEADS, 2, W, 4), dtype=np.int32)
        for ti, (nk, nv) in enumerate(self.pending_write_slots):
            new_slots[:, :, 0, ti, :] = np.transpose(nk[:, :, 0, :], (0, 2, 1))
            new_slots[:, :, 1, ti, :] = np.transpose(nv[:, :, 0, :], (0, 2, 1))
        self.pending_write_slots.clear()
        self.steps_since_compress = 0

        flat_s = torch.from_numpy(new_slots.reshape(-1)).to(self.device, dtype=torch.long)
        nv4 = self._kv_vec_slab[flat_s].view(-1, 4, HEAD_DIM).float()
        d6_new = torch.stack(
            [(nv4[:, j] - nv4[:, i]).square().sum(-1) for i, j in _PAIRS], dim=-1
        ).cpu().numpy().reshape(NUM_LAYERS, NUM_HEADS, 2, W, 6)
        tn_new = None
        if st['tok_norm'] is not None:
            tn_new = nv4.square().sum(-1).mean(-1).clamp_min(1e-6).cpu().numpy().reshape(NUM_LAYERS, NUM_HEADS, 2, W)
        del flat_s, nv4

        max_len_now = int(self.live_len_write.max().item())
        pk_snap = self.peak_acc[:, 0, :, :max_len_now].cpu().numpy()
        # Note: a2kv_head_cuda.cu already multiplies each loop's attention weight by 0.25f!
        # Summing over r=0..3 gives the exact 4-loop average per recorded step; multiply by stats_stride to match W steps.
        md_snap = self.step_mass_delta[:, :, 0, :, :max_len_now].sum(dim=1).cpu().numpy() * float(self.stats_stride)
        self.step_mass_delta[:, :, 0, :, :max_len_now].zero_()

        new_cov_q = st['cov_queries'] + float(W)
        new_cov = np.zeros((NUM_LAYERS, NUM_HEADS, new_n), dtype=np.float64)
        new_cov[:, :, :old_n] = st['cov_cum_lh']
        new_pk = np.zeros((NUM_LAYERS, NUM_HEADS, new_n), dtype=np.float32)
        new_pk[:, :, :old_n] = st['peak_lh']
        for l in range(NUM_LAYERS):
            for h in range(NUM_HEADS):
                lp = old_live[l][h]
                nlo = len(lp)
                if nlo > 0:
                    new_cov[l, h, lp] += md_snap[l, h, :nlo]
                    new_pk[l, h, lp] = np.maximum(new_pk[l, h, lp], pk_snap[l, h, :nlo])
                new_cov[l, h, old_n:new_n] = md_snap[l, h, nlo:nlo + W]
                new_pk[l, h, old_n:new_n] = pk_snap[l, h, nlo:nlo + W]

        avail = np.full((NUM_LAYERS, NUM_HEADS, 2, new_n), 15, dtype=np.uint8)
        avail[:, :, :, :old_n] = st['mask']
        anc_k_bit = (1 << anchor_lhk[:, :, 0:1]).astype(np.uint8)
        eligible = ((avail[:, :, 0, :] & anc_k_bit) != 0).astype(np.uint8)
        d6_all = np.concatenate((st['d6'], d6_new), axis=3)
        tn_all = np.concatenate((st['tok_norm'], tn_new), axis=3) if st['tok_norm'] is not None else None
        own_raw = np.concatenate((st['own_raw'], new_slots), axis=3)
        mass_lh = (new_cov / max(new_cov_q, 1.0)).astype(np.float32)

        roots, chosen, _ = self._solve(
            d6_all, tn_all, st['head_norm'], mass_lh, new_pk, new_cov,
            eligible, avail, self.budget_ratio, anchor_lhk,
        )
        dropped = avail & (~chosen)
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

        nls, rk_b, rv_b, pk_b, max_nl, live_pos = build_anchored_head_routes_cpu_omp(
            chosen, own_raw, anchor_lhk, new_pk,
            d6=d6_all if self.metric_nearest else None,
            metric_nearest=self.metric_nearest,
            num_threads=self.omp_threads,
        )
        if max_nl > 0:
            self.route_k[:, :, 0, :, :max_nl].copy_(torch.from_numpy(rk_b), non_blocking=True)
            self.route_v[:, :, 0, :, :max_nl].copy_(torch.from_numpy(rv_b), non_blocking=True)
            self.peak_acc[:, 0, :, :max_nl].copy_(torch.from_numpy(pk_b), non_blocking=True)
        # CRITICAL FIX: zero peak_acc in [max_nl .. max_len_now) so newly appended tokens start at 0!
        if max_len_now > max_nl:
            self.peak_acc[:, 0, :, max_nl:max_len_now].zero_()
        nls_t = torch.from_numpy(nls).to(self.device, non_blocking=True)
        self.live_len_write[:, 0, :].copy_(nls_t)
        self.live_len_attn[:, 0, :].copy_(nls_t + 1)

        st['n'] = new_n
        st['cov_queries'] = new_cov_q
        st['mask'] = chosen
        st['own_raw'] = own_raw
        st['cov_cum_lh'] = new_cov
        st['peak_lh'] = new_pk
        st['d6'] = d6_all
        st['tok_norm'] = tn_all
        st['live_pos_to_log'] = [
            [live_pos[l, h, :int(nls[l, h])].copy() for h in range(NUM_HEADS)]
            for l in range(NUM_LAYERS)
        ]
