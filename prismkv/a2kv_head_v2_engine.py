"""Head-A2KV v2: Pure-BF16 Training-Free KV Compression with:
  1. Optimal Bell(4)=15 Loop-Cluster Centroid A2 (Huygens-Steiner exact weighted MSE solver +
     associative in-place GPU cluster merging during decode -> ZERO CPU KV backup!)
  2. Per-Loop First-Order Output-Perturbation Cost (per-loop attention mass m[l,h,r,t],
     head-level output energy normalization 1/v^2 for V and q^2/d^2 or 1/k^2 for K)
  3. Attention Sink Protection (first `sink_tokens=4` tokens always protected alongside recent window)
  4. Native sm_80 BF16 CUDA Head-Granular 4-Way MLP Split-K Flash-Decoding + CUDA Graph!
"""
import math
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
from a2kv_centroid_ops import (
    PART_CLUSTERS,
    PART_K,
    build_direct_head_routes_cpu_omp,
    compute_6pair_abs_head_cpu_omp,
    head_a1_roots_sink_cpu_omp,
    materialize_centroids_pinned_cpu_omp,
    solve_centroid_15part_cpu_omp,
)
from a2kv_cpu_ops import get_pinned_kv_buffers
from a2kv_engine import FreeSlotPool, _apply_rope
from a2kv_head_cuda_ops import (
    cuda_bf16_head_append_route,
    cuda_bf16_head_decode_attn,
    cuda_splice_pending_head_routes,
)
from a2kv_kernels import DecodeWorkspace, a2kv_prefill_attn_with_stats

VEC_BYTES = HEAD_DIM * 2  # 256 bytes per single-head BF16 vector
_PAIR_I = (0, 0, 0, 1, 1, 2)
_PAIR_J = (1, 2, 3, 2, 3, 3)


def _compute_6pair_abs_gpu(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """x: [H, 2, 4, N, D] bf16 -> (d6 [H, 2, N, 6] fp32, norm2 [H, 2] fp32)."""
    xf = x.float()
    norm2 = xf.square().sum(dim=-1).mean(dim=(2, 3))  # [H, 2]
    out = []
    for i, j in zip(_PAIR_I, _PAIR_J):
        out.append((xf[:, :, j, :, :] - xf[:, :, i, :, :]).square().sum(dim=-1))
    return torch.stack(out, dim=-1), norm2


def _compute_6pair_abs_vectors(vecs4: torch.Tensor) -> np.ndarray:
    """vecs4: [M, 4, D] bf16 on GPU -> [M, 6] fp32 numpy."""
    xf = vecs4.float()
    out = []
    for i, j in zip(_PAIR_I, _PAIR_J):
        out.append((xf[:, j, :] - xf[:, i, :]).square().sum(dim=-1))
    return torch.stack(out, dim=-1).cpu().numpy()


class HeadA2KVv2Engine:
    def __init__(
        self,
        packed: PackedOuroBackbone,
        batch_size: int,
        max_len: int,
        budget_ratio: float = 0.25,
        prefill_budget_ratio: float | None = None,
        adaptive_tau: float | None = 0.98,
        recent_frac: float = 0.20,
        recent_min: int = 16,
        sink_tokens: int = 4,
        a1_sort: str = 'peak',
        a2_weight: str = 'mass',          # 'mass' or 'mass_peak'
        a2_peak_beta: float = 0.50,
        k_cost_mode: str = 'q_norm',      # 'q_norm' (exact q^2/d^2 nats^2) or 'head_norm' (1/k^2)
        k_scale: float = 1.0,             # relative weight of K vs V perturbation
        obs_window: int | None = None,
        peak_pool_k: int = 1,
        compress_interval: int = 32,
        stats_stride: int = 4,
        omp_threads: int = 16,
        pinned_threshold: int = 2048,
    ):
        assert batch_size == 1, 'HeadA2KVv2Engine currently targets B=1 eval & serving'
        assert a1_sort in ('peak', 'mass')
        assert a2_weight in ('mass', 'mass_peak')
        assert k_cost_mode in ('q_norm', 'head_norm')
        self.packed = packed
        self.num_layers = int(getattr(packed, 'num_layers', NUM_LAYERS))
        L = self.num_layers
        self.B = 1
        self.max_len = max_len
        self.budget_ratio = float(budget_ratio)
        self.prefill_budget_ratio = float(prefill_budget_ratio) if prefill_budget_ratio is not None else float(budget_ratio)
        self.adaptive_tau = adaptive_tau
        self.recent_frac = float(recent_frac)
        self.recent_min = int(recent_min)
        self.sink_tokens = int(sink_tokens)
        self.a1_sort = a1_sort
        self.a2_weight = a2_weight
        self.a2_peak_beta = float(a2_peak_beta)
        self.k_cost_mode = k_cost_mode
        self.k_scale = float(k_scale)
        self.obs_window = obs_window
        self.peak_pool_k = int(peak_pool_k)
        self.compress_interval = int(compress_interval)
        self.stats_stride = int(stats_stride)
        self.omp_threads = int(omp_threads)
        self.pinned_threshold = int(pinned_threshold)
        self.device = packed.lm_head_w.device

        # Exact tight unified 256B single-vector slab pool capacity
        vecs_per_tok_full = L * NUM_LOOPS * NUM_HEADS * 2  # 3072 (24L) or 6144 (48L) vecs/tok
        slab_ratio = max(self.budget_ratio, self.prefill_budget_ratio)
        vecs_per_req_budget = int(math.floor(vecs_per_tok_full * max_len * slab_ratio))
        extra_staging_vecs = (
            int(math.ceil(vecs_per_tok_full * (1.0 - self.budget_ratio) * (compress_interval + 2)))
            + vecs_per_tok_full * 2
        )
        self.max_vecs = vecs_per_req_budget + extra_staging_vecs
        self._kv_vec_slab = torch.empty((self.max_vecs, HEAD_DIM), device=self.device, dtype=torch.bfloat16)
        self.vec_pool = FreeSlotPool(self.max_vecs)

        # Compact per-head live-only routing tables on GPU: [L, 4, 1, H, max_len] int32
        self.route_k = torch.zeros((L, NUM_LOOPS, 1, NUM_HEADS, max_len),
                                   device=self.device, dtype=torch.int32)
        self.route_v = torch.zeros((L, NUM_LOOPS, 1, NUM_HEADS, max_len),
                                   device=self.device, dtype=torch.int32)
        self.live_len_write = torch.zeros((L, 1, NUM_HEADS), device=self.device, dtype=torch.int32)
        self.live_len_attn = torch.zeros((L, 1, NUM_HEADS), device=self.device, dtype=torch.int32)

        # Online PER-LOOP stats on GPU! (Zero CUDA kernel edits: pass step_mass_delta[l, r] directly!)
        self.peak_acc = torch.zeros((L, 1, NUM_HEADS, max_len), device=self.device, dtype=torch.float32)
        self.step_mass_delta = torch.zeros((L, NUM_LOOPS, 1, NUM_HEADS, max_len),
                                           device=self.device, dtype=torch.float32)

        num_splits = recommend_bf16_splits(1, max_len)
        self.ws = DecodeWorkspace(1, NUM_HEADS, max_len, HEAD_DIM,
                                  num_splits=num_splits, device=self.device,
                                  alloc_score_buf=True, score_bf16=True)
        self.bufs = packed.alloc_decode_buffers(1, self.device)

        self.n = 0
        self.step_idx = 0
        self.steps_since_compress = 0
        self.pending_write_slots = []
        self.state = None

        self.graph_nostat = None
        self.graph_stat = None
        self.static_tok = torch.zeros((1, 1), device=self.device, dtype=torch.long)
        self.static_pos_ids = torch.zeros((1, 1), device=self.device, dtype=torch.long)
        self.static_write_k = torch.zeros((L, NUM_LOOPS, 1, NUM_HEADS), device=self.device, dtype=torch.int32)
        self.static_write_v = torch.zeros((L, NUM_LOOPS, 1, NUM_HEADS), device=self.device, dtype=torch.int32)
        self._pin_wk = torch.empty((4, L, NUM_LOOPS, 1, NUM_HEADS), dtype=torch.int32, pin_memory=True)
        self._pin_wv = torch.empty((4, L, NUM_LOOPS, 1, NUM_HEADS), dtype=torch.int32, pin_memory=True)
        self._pin_events = [torch.cuda.Event() for _ in range(4)]
        self._pin_used = [False] * 4

    def close(self):
        pass

    def resident_kv_bytes(self) -> int:
        return self.vec_pool.used * VEC_BYTES

    def avg_live_frac(self) -> float:
        if self.n <= 0:
            return 0.0
        return float(self.live_len_write.float().mean().item()) / float(self.n)

    def _compute_scale_lhk(self, norm2: np.ndarray, q2_lr: np.ndarray) -> np.ndarray:
        """Compute head-level first-order output-perturbation scales [L, H, 2] fp32."""
        scale = np.empty((NUM_LAYERS, NUM_HEADS, 2), dtype=np.float32)
        # Value: exact dimensionless relative attention output variance (1 / mean ||V||^2)
        scale[:, :, 1] = 1.0 / np.maximum(norm2[:, :, 1], 1e-6)
        # Key: exact logit-variance (q^2 / d^2) or head-normalized absolute K energy (1 / mean ||K||^2)
        if self.k_cost_mode == 'q_norm':
            q2_lh = q2_lr.mean(axis=1)  # [L, H]
            scale[:, :, 0] = self.k_scale * q2_lh / float(HEAD_DIM * HEAD_DIM)
        else:
            scale[:, :, 0] = self.k_scale / np.maximum(norm2[:, :, 0], 1e-6)
        return scale

    def _build_w4(self, cov_lr: np.ndarray, peak_lr: np.ndarray, cov_q: float) -> tuple[np.ndarray, np.ndarray]:
        """Build per-loop A2 weights w4 [L, H, 2, N, 4] and pooled peak_lh [L, H, N]."""
        # cov_lr: [L, 4, H, N] fp64 -> mass_lr: [L, H, N, 4] fp32 (each loop sums to ~1.0 over N)
        mass_lhn4 = np.transpose((cov_lr / max(cov_q, 1.0)).astype(np.float32), (0, 2, 3, 1))
        peak_lh = peak_lr.max(axis=1)  # [L, H, N]
        if self.peak_pool_k > 1 and cov_lr.shape[-1] >= self.peak_pool_k:
            N = cov_lr.shape[-1]
            pad = self.peak_pool_k // 2
            pk_eff = F.max_pool1d(torch.from_numpy(peak_lh), kernel_size=self.peak_pool_k, stride=1, padding=pad).numpy()
            if pk_eff.shape[-1] != N:
                pk_eff = np.ascontiguousarray(pk_eff[..., :N])
            pk_lr_eff = F.max_pool1d(
                torch.from_numpy(peak_lr.reshape(NUM_LAYERS * NUM_LOOPS, NUM_HEADS, N)),
                kernel_size=self.peak_pool_k, stride=1, padding=pad,
            ).numpy().reshape(NUM_LAYERS, NUM_LOOPS, NUM_HEADS, N)
            if pk_lr_eff.shape[-1] != N:
                pk_lr_eff = np.ascontiguousarray(pk_lr_eff[..., :N])
        else:
            pk_eff = peak_lh
            pk_lr_eff = peak_lr

        if self.a2_weight == 'mass':
            w_lhn4 = np.ascontiguousarray(mass_lhn4)
        else:
            # Dimensionally matched per-loop normalized peak boost
            pk_lhn4 = np.transpose(pk_lr_eff, (0, 2, 3, 1))
            pk_sum = np.maximum(pk_lhn4.sum(axis=2, keepdims=True), 1e-8)
            w_lhn4 = np.ascontiguousarray(mass_lhn4 + (self.a2_peak_beta * (pk_lhn4 / pk_sum)).astype(np.float32))
        w4 = np.ascontiguousarray(np.broadcast_to(w_lhn4[:, :, None, :, :], (NUM_LAYERS, NUM_HEADS, 2, cov_lr.shape[-1], 4)))
        return w4, pk_eff

    def _solve_a1_a2(
        self,
        n: int,
        cur_pid: np.ndarray,       # [L, H, 2, n] uint8 (255=dead, 0..14=live)
        cov_lr: np.ndarray,        # [L, 4, H, n] fp64
        peak_lr: np.ndarray,       # [L, 4, H, n] fp32
        cov_q: float,
        d6: np.ndarray,            # [L, H, 2, n, 6] fp32
        scale_lhk: np.ndarray,     # [L, H, 2] fp32
        br_override: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        w4, pk_eff = self._build_w4(cov_lr, peak_lr, cov_q)
        eligible_lh = (cur_pid[:, :, 0, :] < 15).astype(np.uint8)
        cov_cum_lh = cov_lr.sum(axis=1) * 0.25  # [L, H, n] fp64

        if self.adaptive_tau is None:
            roots = eligible_lh.copy()
        else:
            recent = min(n, max(self.recent_min, math.ceil(self.recent_frac * n)))
            score_h = pk_eff if self.a1_sort == 'peak' else (cov_cum_lh / max(cov_q, 1.0)).astype(np.float32)
            roots = head_a1_roots_sink_cpu_omp(
                eligible_lh, score_h, cov_cum_lh, recent, self.sink_tokens, float(self.adaptive_tau),
                num_threads=self.omp_threads,
            )

        br = self.budget_ratio if br_override is None else float(br_override)
        total_budget_vecs = int(math.floor(NUM_LAYERS * NUM_LOOPS * NUM_HEADS * 2 * n * br))
        root_limit = total_budget_vecs // 2
        if int(roots.sum()) > root_limit:
            recent = min(n, max(self.recent_min, math.ceil(self.recent_frac * n)))
            sink_end = min(n, self.sink_tokens)
            prot = np.zeros_like(roots)
            prot[:, :, :sink_end] = roots[:, :, :sink_end]
            prot[:, :, -recent:] = roots[:, :, -recent:]
            keep_extra = max(0, root_limit - int(prot.sum()))
            cand_mask = (roots != 0) & (prot == 0)
            cand_flat = np.flatnonzero(cand_mask.reshape(-1))
            if keep_extra > 0 and len(cand_flat) > 0:
                score_flat = (pk_eff if self.a1_sort == 'peak' else (cov_cum_lh / max(cov_q, 1.0)).astype(np.float32)).reshape(-1)[cand_flat]
                if keep_extra < len(cand_flat):
                    top_idx = np.argpartition(-score_flat, keep_extra)[:keep_extra]
                    chosen_flat = cand_flat[top_idx]
                else:
                    chosen_flat = cand_flat
                prot.reshape(-1)[chosen_flat] = 1
            roots = prot

        root_vecs = int(roots.sum()) * 2
        free_extra = max(0, total_budget_vecs - root_vecs)
        live = np.ascontiguousarray(np.broadcast_to(roots[:, :, None, :], (NUM_LAYERS, NUM_HEADS, 2, n)))
        out_pid = solve_centroid_15part_cpu_omp(
            d6, w4, scale_lhk, cur_pid, live, free_extra, num_threads=self.omp_threads,
        )
        return out_pid, w4

    @torch.inference_mode()
    def load_from_shared_prefill(self, shared: dict) -> torch.Tensor:
        """Load B=1 state from precomputed shared v2 prefill bundle (0-diff exact, fast multi-arm eval!)."""
        N = shared['N']
        cov_lr = shared['cov_lr'].copy()     # [L, 4, H, N] fp64
        peak_lr = shared['peak_lr'].copy()   # [L, 4, H, N] fp32
        q2_lr = shared['q2_lr'].copy()       # [L, 4, H] fp32
        d6 = shared['d6'].copy()             # [L, H, 2, N, 6] fp32
        norm2 = shared['norm2'].copy()       # [L, H, 2] fp32
        cov_q = float(shared['cov_queries'])

        scale_lhk = self._compute_scale_lhk(norm2, q2_lr)
        cur_pid = np.full((NUM_LAYERS, NUM_HEADS, 2, N), 14, dtype=np.uint8)
        out_pid, w4 = self._solve_a1_a2(
            N, cur_pid, cov_lr, peak_lr, cov_q, d6, scale_lhk, br_override=self.prefill_budget_ratio
        )

        # Count vectors per (l, h, kind) and pop contiguous slot range
        used_k = np.where(out_pid < 15, PART_K[np.minimum(out_pid, 14)], 0)
        counts_lhk = used_k.reshape(NUM_LAYERS * NUM_HEADS * 2, N).sum(axis=-1).astype(np.int64)
        total_vecs = int(counts_lhk.sum())
        slice_offs = np.zeros(NUM_LAYERS * NUM_HEADS * 2, dtype=np.int64)
        slice_offs[1:] = np.cumsum(counts_lhk[:-1])

        sids = self.vec_pool.pop(total_vecs)[::-1].copy() if total_vecs > 0 else np.empty(0, dtype=np.int32)

        if shared['is_pinned']:
            pin_buf = shared['kv_src']
            vec_host = torch.empty((total_vecs, HEAD_DIM), dtype=torch.bfloat16) if total_vecs > 0 else torch.empty((0, HEAD_DIM), dtype=torch.bfloat16)
            own_slots = materialize_centroids_pinned_cpu_omp(
                pin_buf, out_pid, w4, sids, slice_offs, vec_host, num_threads=self.omp_threads
            )
            if total_vecs > 0:
                is_contig = (int(sids[-1]) - int(sids[0]) == total_vecs - 1) and bool(np.all(np.diff(sids) == 1))
                if is_contig:
                    s0 = int(sids[0])
                    # Stream H2D in 32MB chunks so we never allocate a giant temporary GPU tensor!
                    chunk = 131072
                    for st in range(0, total_vecs, chunk):
                        en = min(total_vecs, st + chunk)
                        self._kv_vec_slab[s0 + st:s0 + en].copy_(vec_host[st:en], non_blocking=False)
                else:
                    s_t = torch.from_numpy(sids).to(self.device, dtype=torch.long)
                    self._kv_vec_slab[s_t] = vec_host.to(self.device)
            del vec_host
        else:
            # Fast GPU materialization for short prompts (N < pinned_threshold): kv_src is [L][4] of (k,v) [H, N, D]
            loop_kv = shared['kv_src']
            own_slots = np.full((NUM_LAYERS, NUM_HEADS, 2, N, 4), -1, dtype=np.int32)
            # Vectorize per (l, kind) across all 15 partitions directly on GPU!
            for l in range(NUM_LAYERS):
                for kind in range(2):
                    # kv_4: [H, N, 4, D] bf16 on GPU
                    kv_4 = torch.stack([loop_kv[l][r][kind] for r in range(NUM_LOOPS)], dim=2)
                    pids_lk = out_pid[l, :, kind, :]  # [H, N]
                    w4_lk = w4[l, :, kind, :, :]      # [H, N, 4]
                    # Compute offsets within sids for this (l, kind)
                    for h in range(NUM_HEADS):
                        lhk = (l * NUM_HEADS + h) * 2 + kind
                        cnt_h = int(counts_lhk[lhk])
                        if cnt_h == 0:
                            continue
                        off0 = int(slice_offs[lhk])
                        sids_h = sids[off0:off0 + cnt_h]
                        p_h = pids_lk[h]
                        w_h = w4_lk[h]
                        w_sum = w_h.sum(axis=-1, keepdims=True)
                        wf_h = np.where(w_sum <= 1e-18, 0.25, w_h + w_sum * 1e-6).astype(np.float32)

                        # Build sparse weight matrix [cnt_h, 4] and token index [cnt_h] in one GPU gather!
                        tok_idx = np.empty(cnt_h, dtype=np.int64)
                        c_weights = np.zeros((cnt_h, 4), dtype=np.float32)
                        ptr = 0
                        live_ts = np.flatnonzero(p_h < 15)
                        for t in live_ts:
                            pid = int(p_h[t])
                            wt = wf_h[t]
                            for cmask in PART_CLUSTERS[pid]:
                                sid = int(sids_h[ptr])
                                tok_idx[ptr] = t
                                Wc = 0.0
                                for r in range(4):
                                    if cmask & (1 << r):
                                        Wc += wt[r]
                                        own_slots[l, h, kind, t, r] = sid
                                invW = 1.0 / Wc
                                for r in range(4):
                                    if cmask & (1 << r):
                                        c_weights[ptr, r] = wt[r] * invW
                                ptr += 1
                        t_t = torch.from_numpy(tok_idx).to(self.device)
                        cw_t = torch.from_numpy(c_weights).to(self.device)  # [cnt_h, 4]
                        src_v = kv_4[h, t_t].float()                        # [cnt_h, 4, D]
                        vecs_h = (src_v * cw_t.unsqueeze(-1)).sum(dim=1).to(torch.bfloat16)
                        s_t = torch.from_numpy(sids_h).to(self.device, dtype=torch.long)
                        self._kv_vec_slab[s_t] = vecs_h

        # Update d6 for merged pairs (zero distance within merged clusters so future coarsenings are exact!)
        self._zero_merged_d6_inplace(d6, out_pid)

        peak_lh = peak_lr.max(axis=1)
        nls, rk_b, rv_b, pk_b, max_nl, live_pos = build_direct_head_routes_cpu_omp(
            out_pid, own_slots, peak_lh, num_threads=self.omp_threads
        )
        if max_nl > 0:
            self.route_k[:, :, 0, :, :max_nl].copy_(torch.from_numpy(rk_b), non_blocking=True)
            self.route_v[:, :, 0, :, :max_nl].copy_(torch.from_numpy(rv_b), non_blocking=True)
            self.peak_acc[:, 0, :, :max_nl].copy_(torch.from_numpy(pk_b), non_blocking=True)
            self.step_mass_delta[:, :, 0, :, :max_nl].zero_()
        nls_t = torch.from_numpy(nls).to(self.device, non_blocking=True)
        self.live_len_write[:, 0, :].copy_(nls_t)
        self.live_len_attn[:, 0, :].copy_(nls_t + 1)

        live_pos_to_log = [
            [live_pos[l, h, :int(nls[l, h])].copy() for h in range(NUM_HEADS)]
            for l in range(NUM_LAYERS)
        ]
        # Store exact cluster weights [L, H, 2, N, 4] used when each token's centroids were formed
        self.state = dict(
            n=N, cov_queries=cov_q, pid=out_pid, w4_formed=w4,
            cov_lr=cov_lr, peak_lr=peak_lr, scale_lhk=scale_lhk,
            d6=d6, own_slots=own_slots, live_pos_to_log=live_pos_to_log,
        )
        self.n = N
        self.step_idx = 0
        self.steps_since_compress = 0
        self.pending_write_slots.clear()
        return shared['logits']

    @staticmethod
    def _zero_merged_d6_inplace(d6: np.ndarray, pids: np.ndarray):
        """Ensure pairwise distances inside already-merged clusters are 0.0 for exact future coarsening."""
        # Pairs: (0,1)->0, (0,2)->1, (0,3)->2, (1,2)->3, (1,3)->4, (2,3)->5
        for p in range(14):  # p=14 has no merged pairs
            m = (pids == p)
            if not np.any(m):
                continue
            for cmask in PART_CLUSTERS[p]:
                if (cmask & (cmask - 1)) == 0:
                    continue
                for idx, (i, j) in enumerate(zip(_PAIR_I, _PAIR_J)):
                    if (cmask & (1 << i)) and (cmask & (1 << j)):
                        d6[m, idx] = 0.0

    def _decode_body(self, record_stats: bool) -> torch.Tensor:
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
                    q, self._kv_vec_slab,
                    self.route_k[l, r], self.route_v[l, r], self.live_len_attn[l],
                    self.ws, packed.scaling,
                    peak_acc=self.peak_acc[l] if record_stats else None,
                    mass_acc=self.step_mass_delta[l, r] if record_stats else None,
                    max_len_for_stats=self.max_len,
                )
                hidden = packed.decode_layer_post_attn(l, hidden, o, self.bufs)
            fused_rmsnorm(hidden, packed.final_norm_w, packed.eps, out=hidden)
        self.live_len_write.add_(1)
        self.live_len_attn.add_(1)
        return torch.matmul(hidden, packed.lm_head_w.t())

    def capture_decode_graph(self):
        if self.graph_stat is not None:
            return
        save_lw = self.live_len_write.clone()
        save_la = self.live_len_attn.clone()
        save_pk = self.peak_acc.clone()
        save_md = self.step_mass_delta.clone()

        L = self.num_layers
        n_step = L * NUM_LOOPS * NUM_HEADS
        dummy_k = self.vec_pool.pop(n_step).reshape(L, NUM_LOOPS, 1, NUM_HEADS)
        dummy_v = self.vec_pool.pop(n_step).reshape(L, NUM_LOOPS, 1, NUM_HEADS)
        self.static_write_k.copy_(torch.from_numpy(dummy_k))
        self.static_write_v.copy_(torch.from_numpy(dummy_v))
        self.static_pos_ids.fill_(self.n)
        self.static_tok.zero_()

        torch.cuda.synchronize()
        s = torch.cuda.Stream(device=self.device)
        s.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(s):
            _ = self._decode_body(record_stats=True)
            self.live_len_write.copy_(save_lw)
            self.live_len_attn.copy_(save_la)
            _ = self._decode_body(record_stats=False)
            self.live_len_write.copy_(save_lw)
            self.live_len_attn.copy_(save_la)
        torch.cuda.current_stream(self.device).wait_stream(s)
        torch.cuda.synchronize()

        self.graph_stat = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph_stat):
            self.static_logits_stat = self._decode_body(record_stats=True)
        self.live_len_write.copy_(save_lw)
        self.live_len_attn.copy_(save_la)

        self.graph_nostat = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph_nostat):
            self.static_logits_nostat = self._decode_body(record_stats=False)

        self.live_len_write.copy_(save_lw)
        self.live_len_attn.copy_(save_la)
        self.peak_acc.copy_(save_pk)
        self.step_mass_delta.copy_(save_md)
        self.vec_pool.push(dummy_k.reshape(-1))
        self.vec_pool.push(dummy_v.reshape(-1))
        torch.cuda.synchronize()

    @torch.inference_mode()
    def _compress_window(self):
        """Online associative GPU-only cluster coarsening & Head-A1 eviction (ZERO CPU KV backup!)."""
        W = len(self.pending_write_slots)
        if W == 0:
            return
        st = self.state
        old_n = st['n']
        new_n = old_n + W
        old_live = st['live_pos_to_log']

        # Pack newly written slot ids: [L, H, 2, W, 4]
        new_slots = np.empty((NUM_LAYERS, NUM_HEADS, 2, W, NUM_LOOPS), dtype=np.int32)
        for t_i, (nk, nv) in enumerate(self.pending_write_slots):
            # nk, nv: [L, 4, 1, H] -> transpose to [L, H, 4]
            new_slots[:, :, 0, t_i, :] = np.transpose(nk[:, :, 0, :], (0, 2, 1))
            new_slots[:, :, 1, t_i, :] = np.transpose(nv[:, :, 0, :], (0, 2, 1))
        self.pending_write_slots.clear()
        self.steps_since_compress = 0

        # 1. Compute exact 6-pair absolute distances for the W newly decoded tokens directly on GPU!
        flat_new_sids = torch.from_numpy(new_slots.reshape(-1)).to(self.device, dtype=torch.long)
        new_vecs4 = self._kv_vec_slab[flat_new_sids].view(-1, 4, HEAD_DIM)
        d6_new = _compute_6pair_abs_vectors(new_vecs4).reshape(NUM_LAYERS, NUM_HEADS, 2, W, 6)
        del flat_new_sids, new_vecs4

        # 2. Read back per-loop decode mass & peak updates from GPU
        max_len_now = int(self.live_len_write.max().item())
        pk_snap = self.peak_acc[:, 0, :, :max_len_now].cpu().numpy()           # [L, H, max_len_now]
        # a2kv_head_cuda.cu multiplies each loop's attention weight by 0.25f; undo 0.25 for per-loop cov_lr and scale by stats_stride!
        md_snap = self.step_mass_delta[:, :, 0, :, :max_len_now].cpu().numpy() * (4.0 * float(self.stats_stride))
        self.step_mass_delta[:, :, 0, :, :max_len_now].zero_()

        new_cov_q = st['cov_queries'] + float(W)

        new_cov_lr = np.zeros((NUM_LAYERS, NUM_LOOPS, NUM_HEADS, new_n), dtype=np.float64)
        new_cov_lr[:, :, :, :old_n] = st['cov_lr']
        new_peak_lr = np.zeros((NUM_LAYERS, NUM_LOOPS, NUM_HEADS, new_n), dtype=np.float32)
        new_peak_lr[:, :, :, :old_n] = st['peak_lr']

        for l in range(NUM_LAYERS):
            for h in range(NUM_HEADS):
                lp = old_live[l][h]
                nl_old = len(lp)
                if nl_old > 0:
                    for r in range(NUM_LOOPS):
                        new_cov_lr[l, r, h, lp] += md_snap[l, r, h, :nl_old].astype(np.float64)
                        new_peak_lr[l, r, h, lp] = np.maximum(new_peak_lr[l, r, h, lp], pk_snap[l, h, :nl_old])
                # Newly appended W tokens sit at positions [nl_old .. nl_old + W - 1]
                for r in range(NUM_LOOPS):
                    new_cov_lr[l, r, h, old_n:new_n] = md_snap[l, r, h, nl_old:nl_old + W].astype(np.float64)
                    new_peak_lr[l, r, h, old_n:new_n] = pk_snap[l, h, nl_old:nl_old + W]

        cur_pid = np.full((NUM_LAYERS, NUM_HEADS, 2, new_n), 14, dtype=np.uint8)
        cur_pid[:, :, :, :old_n] = st['pid']
        d6_all = np.concatenate((st['d6'], d6_new), axis=3)
        own_all = np.concatenate((st['own_slots'], new_slots), axis=3)

        # 3. Solve global Bell(4)=15 optimal coarsening + Head-A1 eviction
        out_pid, w4 = self._solve_a1_a2(
            new_n, cur_pid, new_cov_lr, new_peak_lr, new_cov_q, d6_all, st['scale_lhk']
        )

        # 4. In-place associative GPU cluster merging & slot reclamation (ZERO CPU KV backup!)
        freed_list = []
        # Collect all clusters needing weighted-average write on GPU: (dst_sid, src_sids[4], src_w[4])
        merge_dst = []
        merge_src = []
        merge_w = []
        changed_groups = []  # (l, h, k, t) whose d6 needs updating after merge

        diff_mask = (out_pid != cur_pid)
        if np.any(diff_mask):
            w_old_formed = st['w4_formed']  # [L, H, 2, old_n, 4]
            ls, hs, ks, ts = np.nonzero(diff_mask)
            for l, h, k, t in zip(ls, hs, ks, ts):
                p_new = int(out_pid[l, h, k, t])
                os_t = own_all[l, h, k, t]
                if p_new >= 15:
                    # Pruned by Head-A1: reclaim all unique resident slots
                    uniq = set(int(s) for s in os_t if s >= 0)
                    if uniq:
                        freed_list.extend(uniq)
                    os_t[:] = -1
                    continue

                # Coarsened partition: merge old clusters associatively using their exact weights!
                wt = w_old_formed[l, h, k, t] if t < old_n else w4[l, h, k, t]
                wsum = float(wt[0] + wt[1] + wt[2] + wt[3])
                wf = [0.25, 0.25, 0.25, 0.25] if wsum <= 1e-18 else [float(wt[r]) + wsum * 1e-6 for r in range(4)]

                for cmask in PART_CLUSTERS[p_new]:
                    loops = [r for r in range(4) if cmask & (1 << r)]
                    # Group loops by their current resident slot_id
                    sid_to_w = {}
                    for r in loops:
                        sid = int(os_t[r])
                        sid_to_w[sid] = sid_to_w.get(sid, 0.0) + wf[r]
                    if len(sid_to_w) == 1:
                        # Already one single vector -> keep in-place with zero work!
                        continue
                    # Merge 2+ resident slots into the first slot in-place, free the rest!
                    items = list(sid_to_w.items())
                    dst_sid = items[0][0]
                    W_tot = sum(w_i for _, w_i in items)
                    src4 = [dst_sid, dst_sid, dst_sid, dst_sid]
                    w4_i = [0.0, 0.0, 0.0, 0.0]
                    for j, (s_i, w_i) in enumerate(items):
                        src4[j] = s_i
                        w4_i[j] = w_i / W_tot
                        if j > 0:
                            freed_list.append(s_i)
                    merge_dst.append(dst_sid)
                    merge_src.append(src4)
                    merge_w.append(w4_i)
                    for r in loops:
                        os_t[r] = dst_sid
                if PART_K[p_new] > 1:
                    changed_groups.append((l, h, k, t))
                else:
                    d6_all[l, h, k, t, :] = 0.0

        # Execute ALL in-place GPU centroid merges in ONE batched kernel call (<0.3ms!)
        if merge_dst:
            src_t = torch.tensor(merge_src, device=self.device, dtype=torch.long)   # [M, 4]
            w_t = torch.tensor(merge_w, device=self.device, dtype=torch.float32)   # [M, 4]
            dst_t = torch.tensor(merge_dst, device=self.device, dtype=torch.long)  # [M]
            merged = (self._kv_vec_slab[src_t].float() * w_t.unsqueeze(-1)).sum(dim=1).to(torch.bfloat16)
            self._kv_vec_slab[dst_t] = merged
            del src_t, w_t, dst_t, merged

        # Recompute exact d6 for the tiny set of partially-coarsened (k=2 or k=3) tokens
        if changed_groups:
            cg_sids = np.array([own_all[l, h, k, t] for (l, h, k, t) in changed_groups], dtype=np.int64)
            cg_vecs = self._kv_vec_slab[torch.from_numpy(cg_sids).to(self.device)]  # [C, 4, D]
            cg_d6 = _compute_6pair_abs_vectors(cg_vecs)
            for idx, (l, h, k, t) in enumerate(changed_groups):
                d6_all[l, h, k, t] = cg_d6[idx]
            del cg_vecs

        if freed_list:
            self.vec_pool.push(np.array(freed_list, dtype=np.int32))

        # Preserve historical formed weights for untouched tokens; update for newly formed/coarsened tokens
        w4_formed_new = np.empty((NUM_LAYERS, NUM_HEADS, 2, new_n, 4), dtype=np.float32)
        w4_formed_new[:, :, :, :old_n, :] = st['w4_formed']
        w4_formed_new[:, :, :, old_n:new_n, :] = w4[:, :, :, old_n:new_n, :]

        # 5. Rebuild compact live-only GPU routing tables
        peak_lh = new_peak_lr.max(axis=1)
        nls, rk_b, rv_b, pk_b, max_nl, live_pos = build_direct_head_routes_cpu_omp(
            out_pid, own_all, peak_lh, num_threads=self.omp_threads
        )
        if max_nl > 0:
            self.route_k[:, :, 0, :, :max_nl].copy_(torch.from_numpy(rk_b), non_blocking=True)
            self.route_v[:, :, 0, :, :max_nl].copy_(torch.from_numpy(rv_b), non_blocking=True)
            self.peak_acc[:, 0, :, :max_nl].copy_(torch.from_numpy(pk_b), non_blocking=True)
            self.step_mass_delta[:, :, 0, :, :max_nl].zero_()
        nls_t = torch.from_numpy(nls).to(self.device, non_blocking=True)
        self.live_len_write[:, 0, :].copy_(nls_t)
        self.live_len_attn[:, 0, :].copy_(nls_t + 1)

        st['n'] = new_n
        st['cov_queries'] = new_cov_q
        st['pid'] = out_pid
        st['w4_formed'] = w4_formed_new
        st['cov_lr'] = new_cov_lr
        st['peak_lr'] = new_peak_lr
        st['d6'] = d6_all
        st['own_slots'] = own_all
        st['live_pos_to_log'] = [
            [live_pos[l, h, :int(nls[l, h])].copy() for h in range(NUM_HEADS)]
            for l in range(NUM_LAYERS)
        ]

    @torch.inference_mode()
    def decode_step(self, tok_ids: torch.Tensor, use_graph: bool = True) -> torch.Tensor:
        if use_graph and self.graph_stat is None:
            self.capture_decode_graph()

        L = self.num_layers
        n_step = L * NUM_LOOPS * NUM_HEADS
        nk = self.vec_pool.pop(n_step).reshape(L, NUM_LOOPS, 1, NUM_HEADS)
        nv = self.vec_pool.pop(n_step).reshape(L, NUM_LOOPS, 1, NUM_HEADS)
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
            self._compress_window()

        return logits


@torch.inference_mode()
def extract_shared_head_v2_prefill(
    packed: PackedOuroBackbone,
    input_ids: torch.Tensor,
    obs_window: int | None = None,
    omp_threads: int = 16,
    pinned_threshold: int = 2048,
) -> dict:
    """Compute B=1 prefill KV + PER-LOOP mass/peak/q2 + unnormalized absolute 6-pair d6 + head norm2 ONCE."""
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

    L = int(getattr(packed, 'num_layers', NUM_LAYERS))
    is_pinned = (N >= pinned_threshold)
    cov_lr = np.empty((L, NUM_LOOPS, NUM_HEADS, N), dtype=np.float64)
    peak_lr = np.empty((L, NUM_LOOPS, NUM_HEADS, N), dtype=np.float32)
    q2_lr = np.empty((L, NUM_LOOPS, NUM_HEADS), dtype=np.float32)

    if not is_pinned:
        loop_kv = [[None] * NUM_LOOPS for _ in range(L)]
        for r in range(NUM_LOOPS):
            for l in range(L):
                q, k, v = packed.prefill_qkv(l, hidden)
                q, k = _apply_rope(q, k, cos, sin)
                if W_obs is not None:
                    o = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).contiguous()
                    q_obs = q[0, :, -W_obs:, :]
                    q2_lr[l, r] = q_obs.float().square().sum(dim=-1).mean(dim=-1).cpu().numpy()
                    sc = torch.matmul(q_obs, k[0].transpose(-1, -2)).float() * packed.scaling
                    sc.masked_fill_(~causal_obs, float('-inf'))
                    p = torch.softmax(sc, dim=-1)
                    cov_lr[l, r] = p.sum(dim=1).double().cpu().numpy()
                    peak_lr[l, r] = p.amax(dim=1).cpu().numpy()
                    del q, q_obs, sc, p
                else:
                    q2_lr[l, r] = q[0].float().square().sum(dim=-1).mean(dim=-1).cpu().numpy()
                    o, pk_h, mh = a2kv_prefill_attn_with_stats(
                        q, k, v, packed.scaling, need_peak=True, return_per_head=True,
                    )
                    del q
                    cov_lr[l, r] = mh[0].double().cpu().numpy()
                    peak_lr[l, r] = pk_h[0].cpu().numpy()
                    del pk_h, mh
                hidden = packed.prefill_post_attn(l, hidden, o)
                del o
                loop_kv[l][r] = (k[0], v[0])
                del k, v
            fused_rmsnorm(hidden, packed.final_norm_w, packed.eps, out=hidden)
        logits = torch.matmul(hidden[:, -1:, :], packed.lm_head_w.t())
        del hidden, cos, sin
        d6 = np.empty((L, NUM_HEADS, 2, N, 6), dtype=np.float32)
        norm2 = np.empty((L, NUM_HEADS, 2), dtype=np.float32)
        for l in range(L):
            ks = torch.stack([loop_kv[l][r][0] for r in range(NUM_LOOPS)], dim=1)
            vs = torch.stack([loop_kv[l][r][1] for r in range(NUM_LOOPS)], dim=1)
            x_l = torch.stack([ks, vs], dim=1)
            d6_l, n2_l = _compute_6pair_abs_gpu(x_l)
            d6[l] = d6_l.cpu().numpy()
            norm2[l] = n2_l.cpu().numpy()
            del ks, vs, x_l, d6_l, n2_l
        kv_src = loop_kv
    else:
        copy_stream = torch.cuda.Stream(device=device)
        compute_stream = torch.cuda.current_stream(device)
        pin_buf = get_pinned_kv_buffers(N, 1, num_layers=L)[0]
        ev_kv_ready = torch.cuda.Event()
        ev_d2h_done = torch.cuda.Event()
        for r in range(NUM_LOOPS):
            for l in range(L):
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
                    q2_lr[l, r] = q_obs.float().square().sum(dim=-1).mean(dim=-1).cpu().numpy()
                    sc = torch.matmul(q_obs, k[0].transpose(-1, -2)).float() * packed.scaling
                    sc.masked_fill_(~causal_obs, float('-inf'))
                    p = torch.softmax(sc, dim=-1)
                    cov_lr[l, r] = p.sum(dim=1).double().cpu().numpy()
                    peak_lr[l, r] = p.amax(dim=1).cpu().numpy()
                    del q, q_obs, sc, p
                else:
                    q2_lr[l, r] = q[0].float().square().sum(dim=-1).mean(dim=-1).cpu().numpy()
                    o, pk_h, mh = a2kv_prefill_attn_with_stats(
                        q, k, v, packed.scaling, need_peak=True, return_per_head=True,
                    )
                    del q
                    cov_lr[l, r] = mh[0].double().cpu().numpy()
                    peak_lr[l, r] = pk_h[0].cpu().numpy()
                    del pk_h, mh
                hidden = packed.prefill_post_attn(l, hidden, o)
                del o
                ev_d2h_done.synchronize()
                del k, v
            fused_rmsnorm(hidden, packed.final_norm_w, packed.eps, out=hidden)
        logits = torch.matmul(hidden[:, -1:, :], packed.lm_head_w.t())
        del hidden, cos, sin
        d6, norm2 = compute_6pair_abs_head_cpu_omp(pin_buf, N, num_threads=omp_threads)
        kv_src = pin_buf

    cov_q = float(W_obs if W_obs is not None else N)
    return dict(
        N=N, cov_queries=cov_q, is_pinned=is_pinned, kv_src=kv_src,
        cov_lr=cov_lr, peak_lr=peak_lr, q2_lr=q2_lr,
        d6=d6, norm2=norm2, logits=logits,
    )
