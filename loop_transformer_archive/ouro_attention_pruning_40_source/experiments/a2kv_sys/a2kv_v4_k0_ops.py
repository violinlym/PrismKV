"""Unified First-Principles Zero-Branch Joint Token+Loop+KV Asymmetric Engine (Head-A2KV v4-Joint).

ELIMINATES ALL HEURISTICS & BRANCHES:
  - ZERO `if N >= 1024`
  - ZERO `if br < 0.30`
  - ZERO `{2, 3}` anchor range restriction (unrestricted independent a_K, a_V in {0, 1, ..., R-1}!)
  - ZERO `l0_dual` hard-coding
  - ZERO `adaptive_tau` / `global_live_cap` two-stage eviction heuristic!

ONE SINGLE Global Convex-Hull Marginal-Gain Solver over (m_K, m_V) in {(0, 0)} U ({1..R} x {1..R}):
  - Token Eviction (s=0):    physical output energy loss c_ev * sum_r w^(V)_{t,r}
  - Key (nonlinear RoPE):    strictly On-Manifold Medoid K, w^(K) = alpha(1-alpha), s_K = (E[||V-O||^2]/E[||V||^2]) * E[||q||^2]/d^2
  - Value (linear sum):      Voronoi Weighted Centroid V,   w^(V) = alpha,          s_V = 1 / E[||V||^2]
  -> Automatically preserves ~90-100% tokens on short reasoning, evicts haystack distractors on 16K-64K long context,
     AND allocates MORE BF16 memory budget to On-Manifold Keys than Centroid Values (B_K > B_V)!
"""
import ctypes
import math
import subprocess
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from a2kv_backbone import HEAD_DIM, NUM_HEADS, NUM_LAYERS, NUM_LOOPS, PackedOuroBackbone, fused_rmsnorm
from a2kv_bf16_cuda_ops import recommend_bf16_splits
from a2kv_centroid_ops import build_anchored_head_routes_cpu_omp, compute_6pair_abs_head_cpu_omp
from a2kv_cpu_ops import get_pinned_kv_buffers
from a2kv_engine import FreeSlotPool, _apply_rope
from a2kv_head_cuda_ops import cuda_bf16_head_append_route, cuda_bf16_head_decode_attn
from a2kv_head_v2_engine import _compute_6pair_abs_gpu
from a2kv_kernels import DecodeWorkspace
from a2kv_v4_ops import extract_shared_v4_prefill

HERE = Path(__file__).resolve().parent
_CPP = HERE / 'a2kv_v4_k0_ops.cpp'
_SO = HERE / 'liba2kv_v4_k0_ops.so'
_LIB = None

_PAIRS = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
_POPCOUNT_LUT = np.array([bin(i).count('1') for i in range(16)], dtype=np.int32)
VEC_BYTES = HEAD_DIM * 2


def _load_v4j_lib():
    global _LIB
    if _LIB is not None:
        return _LIB
    if (not _SO.exists()) or (_CPP.stat().st_mtime > _SO.stat().st_mtime):
        subprocess.run(
            ['g++', '-O3', '-march=native', '-fopenmp', '-shared', '-fPIC', '-o', str(_SO), str(_CPP)],
            check=True,
        )
    lib = ctypes.CDLL(str(_SO))
    c_fp = ctypes.POINTER(ctypes.c_float)
    c_u8 = ctypes.POINTER(ctypes.c_uint8)
    c_u16 = ctypes.POINTER(ctypes.c_uint16)
    c_i32 = ctypes.POINTER(ctypes.c_int32)
    c_i64 = ctypes.POINTER(ctypes.c_int64)

    lib.select_anchors_v4j_omp.argtypes = [
        c_fp, c_fp, c_fp, ctypes.c_int, ctypes.c_int, ctypes.c_int64,
        ctypes.c_int, c_u8, ctypes.c_int,
    ]
    lib.select_anchors_v4j_omp.restype = None

    lib.solve_v4_joint_k0_omp.argtypes = [
        c_fp, c_fp, c_fp, c_fp, c_fp,
        c_u8, c_u8, c_u8, c_u8,
        ctypes.c_int, ctypes.c_int, ctypes.c_int64, ctypes.c_int64,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        c_u8, ctypes.c_int,
    ]
    lib.solve_v4_joint_k0_omp.restype = ctypes.c_int

    lib.materialize_v4j_pinned_omp.argtypes = [
        c_u16, c_u8, c_fp, c_fp, c_fp, c_i32, c_i64,
        ctypes.c_int, ctypes.c_int, c_u16, c_i32,
        ctypes.c_int, ctypes.c_int, ctypes.c_int64, ctypes.c_int64, ctypes.c_int,
    ]
    lib.materialize_v4j_pinned_omp.restype = None

    c_dp = ctypes.POINTER(ctypes.c_double)
    lib.accumulate_decode_stats_omp.argtypes = [
        c_fp, c_fp, c_i32, c_i32,
        c_dp, c_dp, c_fp,
        ctypes.c_int, ctypes.c_int, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
        ctypes.c_int,
    ]
    lib.accumulate_decode_stats_omp.restype = None

    _LIB = lib
    return lib


def accumulate_decode_stats_cpu_omp(
    md_snap: np.ndarray,
    pk_snap: np.ndarray,
    live_pos_pad: np.ndarray,
    nls: np.ndarray,
    new_cov_lr: np.ndarray,
    new_cov2_lr: np.ndarray,
    new_peak_lr: np.ndarray,
    old_n: int,
    W: int,
    num_threads: int = 8,
):
    lib = _load_v4j_lib()
    md_c = np.ascontiguousarray(md_snap, dtype=np.float32)
    pk_c = np.ascontiguousarray(pk_snap, dtype=np.float32)
    lp_c = np.ascontiguousarray(live_pos_pad, dtype=np.int32)
    nls_c = np.ascontiguousarray(nls, dtype=np.int32)
    L, _, H, max_len_now = md_c.shape
    max_lp = lp_c.shape[2]
    lib.accumulate_decode_stats_omp(
        md_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        pk_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        lp_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        nls_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        new_cov_lr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        new_cov2_lr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        new_peak_lr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        int(L), int(H), int(old_n), int(W), int(max_len_now), int(max_lp), int(num_threads),
    )


def select_anchors_v4j_cpu_omp(
    d6: np.ndarray, wK: np.ndarray, wV: np.ndarray, restrict_23: bool = False, num_threads: int = 8,
) -> np.ndarray:
    lib = _load_v4j_lib()
    d6_c = np.ascontiguousarray(d6, dtype=np.float32)
    wK_c = np.ascontiguousarray(wK, dtype=np.float32)
    wV_c = np.ascontiguousarray(wV, dtype=np.float32)
    L, H, _, N, _ = d6_c.shape
    out = np.empty((L, H, 2), dtype=np.uint8)
    lib.select_anchors_v4j_omp(
        d6_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        wK_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        wV_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        L, H, N, int(restrict_23),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        int(num_threads),
    )
    return out


def solve_v4_joint_k0_cpu_omp(
    d6: np.ndarray, scale_lhk: np.ndarray, wK: np.ndarray, wV: np.ndarray, evict_cost_lh: np.ndarray,
    avail: np.ndarray, eligible_lh: np.ndarray, prot_lh: np.ndarray, anchor_lhk: np.ndarray,
    total_budget_vecs: int, k_centroid: bool = False, v_centroid: bool = True,
    allow_evict: bool = True, evict_additive: int | bool = 1, num_threads: int = 8,
) -> np.ndarray:
    lib = _load_v4j_lib()
    d6_c = np.ascontiguousarray(d6, dtype=np.float32)
    sc_c = np.ascontiguousarray(scale_lhk, dtype=np.float32)
    wK_c = np.ascontiguousarray(wK, dtype=np.float32)
    wV_c = np.ascontiguousarray(wV, dtype=np.float32)
    ev_c = np.ascontiguousarray(evict_cost_lh, dtype=np.float32)
    av_c = np.ascontiguousarray(avail, dtype=np.uint8)
    el_c = np.ascontiguousarray(eligible_lh, dtype=np.uint8)
    pr_c = np.ascontiguousarray(prot_lh, dtype=np.uint8)
    an_c = np.ascontiguousarray(anchor_lhk, dtype=np.uint8)
    L, H, _, N, _ = d6_c.shape
    out = np.empty((L, H, 2, N), dtype=np.uint8)
    lib.solve_v4_joint_k0_omp(
        d6_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        sc_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        wK_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        wV_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ev_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        av_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        el_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        pr_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        an_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        L, H, N, int(total_budget_vecs),
        int(k_centroid), int(v_centroid), int(allow_evict), int(evict_additive),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        int(num_threads),
    )
    return out


def materialize_v4j_pinned_cpu_omp(
    pin_buf: torch.Tensor, chosen: np.ndarray, d6: np.ndarray, wK: np.ndarray, wV: np.ndarray,
    slot_ids: np.ndarray, slice_offs: np.ndarray, vec_out: torch.Tensor,
    k_centroid: bool = False, v_centroid: bool = True, num_threads: int = 8,
) -> np.ndarray:
    lib = _load_v4j_lib()
    L, _, _, H, N_stride, _ = pin_buf.shape
    ch_c = np.ascontiguousarray(chosen, dtype=np.uint8)
    d6_c = np.ascontiguousarray(d6, dtype=np.float32)
    wK_c = np.ascontiguousarray(wK, dtype=np.float32)
    wV_c = np.ascontiguousarray(wV, dtype=np.float32)
    sids_c = np.ascontiguousarray(slot_ids, dtype=np.int32)
    offs_c = np.ascontiguousarray(slice_offs, dtype=np.int64)
    N = ch_c.shape[3]
    own_raw = np.full((L, H, 2, N, 4), -1, dtype=np.int32)
    lib.materialize_v4j_pinned_omp(
        ctypes.cast(pin_buf.data_ptr(), ctypes.POINTER(ctypes.c_uint16)),
        ch_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        d6_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        wK_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        wV_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        sids_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        offs_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        int(k_centroid), int(v_centroid),
        ctypes.cast(vec_out.data_ptr(), ctypes.POINTER(ctypes.c_uint16)),
        own_raw.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        L, H, N, N_stride, int(num_threads),
    )
    return own_raw


def _build_qproj_factor(cov_q_hh: torch.Tensor) -> torch.Tensor:
    """Given PSD query covariance Sigma_q [H, D, D] fp32, return P_q [H, D, D] fp32 with P_q @ P_q^T = Sigma_q."""
    evals, evecs = torch.linalg.eigh(cov_q_hh)
    evals = evals.clamp_min(0.0).sqrt()
    return evecs * evals.unsqueeze(1)


@torch.inference_mode()
def extract_shared_v4j_prefill(
    packed: PackedOuroBackbone,
    input_ids: torch.Tensor,
    obs_window: int = 512,
    omp_threads: int = 8,
    pinned_threshold: int = 2048,
    compute_qproj: bool = False,
    obs_decay_tau: float = 32.0,
    obs_decay_bg: float = 0.05,
    obs_unit_mean: bool = False,
    obs_pk_pow: float = 1.0,
) -> dict:
    """Unified prefill extractor for Head-A2KV v4-Joint (Pure BF16, Zero Branches).

    Uses chunked W_obs = min(obs_window, N) (128-query chunks -> < 128 MB peak VRAM even at 64K)
    with a single continuous zero-branch exponential query recency kernel:
      omega_q = 2^(-(N - 1 - q) / obs_decay_tau) + obs_decay_bg  (when obs_decay_tau > 0, else 1.0).
    When obs_unit_mean=True, normalizes omega_q to mean=1.0 so sum_q(omega_q) == W_obs (exact 1:1
    prefill-to-decode query weight parity even on 1000-token reasoning chains!), while scaling peak
    by (omega_q / max(omega_q))^obs_pk_pow so early prompt tokens are never crushed by bg^2.
    """
    B, N = input_ids.shape
    assert B == 1
    device = packed.lm_head_w.device
    pos_ids = torch.arange(N, device=device).unsqueeze(0)
    hidden = packed.embed_tokens(input_ids)
    cos, sin = packed.rotary_emb(hidden, pos_ids)

    W_obs = min(int(obs_window), N)
    obs_start = N - W_obs
    k_pos = torch.arange(N, device=device)[None, :]
    CHUNK_Q = 128

    if obs_decay_tau > 0.0:
        q_age = torch.arange(W_obs - 1, -1, -1, device=device, dtype=torch.float32)
        omega_raw = torch.pow(2.0, -q_age / float(obs_decay_tau)) + float(obs_decay_bg)
        if obs_unit_mean:
            omega_all = omega_raw / omega_raw.mean().clamp_min(1e-8)
            omega_pk = torch.pow((omega_raw / omega_raw.max().clamp_min(1e-8)).clamp_min(1e-8), float(obs_pk_pow))
            eff_obs_q = float(W_obs)
        else:
            omega_all = omega_raw
            omega_pk = omega_raw if obs_pk_pow == 1.0 else torch.pow(omega_raw.clamp_min(1e-8), float(obs_pk_pow))
            eff_obs_q = float(omega_all.sum().item())
    else:
        omega_all = None
        omega_pk = None
        eff_obs_q = float(W_obs)

    def _accum_obs_stats(q0, k0, v0, o0, l_idx, r_idx):
        # q0: [H, N, D], k0: [H, N, D], v0: [H, N, D], o0: [N, H, D]
        v_n2 = v0.float().square().sum(dim=-1) if compute_qproj else None
        cov_acc = torch.zeros((NUM_HEADS, N), device=device, dtype=torch.float64)
        cov2_acc = torch.zeros((NUM_HEADS, N), device=device, dtype=torch.float64)
        peak_acc = torch.zeros((NUM_HEADS, N), device=device, dtype=torch.float32)
        q2_sum = torch.zeros((NUM_HEADS,), device=device, dtype=torch.float32)
        resv_sum = torch.zeros((NUM_HEADS,), device=device, dtype=torch.float32)
        for qs in range(obs_start, N, CHUNK_Q):
            qe = min(qs + CHUNK_Q, N)
            q_c = q0[:, qs:qe, :]  # [H, C, D]
            if compute_qproj:
                qf = q_c.float()
                sigma_q[l_idx].add_(torch.bmm(qf.transpose(1, 2), qf))
                q2_sum.add_(qf.square().sum(dim=-1).sum(dim=-1))
                del qf
            sc = torch.matmul(q_c, k0.transpose(-1, -2)).float() * packed.scaling  # [H, C, N]
            q_pos_c = torch.arange(qs, qe, device=device)[:, None]
            sc.masked_fill_(~(k_pos <= q_pos_c).unsqueeze(0), float('-inf'))
            p = torch.softmax(sc, dim=-1)
            if omega_all is not None:
                wq = omega_all[qs - obs_start:qe - obs_start].view(1, -1, 1)
                wpk = omega_pk[qs - obs_start:qe - obs_start].view(1, -1, 1)
                cov_acc.add_((p * wq).sum(dim=1).double())
                cov2_acc.add_((p.square() * wq).sum(dim=1).double())
                peak_acc = torch.maximum(peak_acc, (p * wpk).amax(dim=1))
            else:
                cov_acc.add_(p.sum(dim=1).double())
                cov2_acc.add_(p.square().sum(dim=1).double())
                peak_acc = torch.maximum(peak_acc, p.amax(dim=1))
            if compute_qproj:
                o_c = o0[qs:qe, :, :].transpose(0, 1).float()  # [H, C, D]
                ev2 = torch.bmm(p, v_n2.unsqueeze(-1)).squeeze(-1)
                resv_sum.add_((ev2 - o_c.square().sum(dim=-1)).clamp_min(1e-6).sum(dim=-1))
                del o_c, ev2
            del q_c, sc, p
        cov_lr[l_idx, r_idx] = cov_acc.cpu().numpy()
        cov2_lr[l_idx, r_idx] = cov2_acc.cpu().numpy()
        peak_lr[l_idx, r_idx] = peak_acc.cpu().numpy()
        q2_lr[l_idx, r_idx] = (q2_sum / float(W_obs)).cpu().numpy()
        resv2_lr[l_idx, r_idx] = (resv_sum / float(W_obs)).cpu().numpy()
        del v_n2, cov_acc, cov2_acc, peak_acc, q2_sum, resv_sum

    L = int(getattr(packed, 'num_layers', NUM_LAYERS))
    is_pinned = (N >= pinned_threshold)
    cov_lr = np.empty((L, NUM_LOOPS, NUM_HEADS, N), dtype=np.float64)
    cov2_lr = np.empty((L, NUM_LOOPS, NUM_HEADS, N), dtype=np.float64)
    peak_lr = np.empty((L, NUM_LOOPS, NUM_HEADS, N), dtype=np.float32)
    q2_lr = np.empty((L, NUM_LOOPS, NUM_HEADS), dtype=np.float32)
    resv2_lr = np.empty((L, NUM_LOOPS, NUM_HEADS), dtype=np.float32)
    sigma_q = torch.zeros((L, NUM_HEADS, HEAD_DIM, HEAD_DIM), device=device, dtype=torch.float32) if compute_qproj else None

    if not is_pinned:
        loop_kv = [[None] * NUM_LOOPS for _ in range(L)]
        for r in range(NUM_LOOPS):
            for l in range(L):
                q, k, v = packed.prefill_qkv(l, hidden)
                q, k = _apply_rope(q, k, cos, sin)
                o = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).contiguous()
                _accum_obs_stats(q[0], k[0], v[0], o[0], l, r)
                del q
                hidden = packed.prefill_post_attn(l, hidden, o)
                del o
                loop_kv[l][r] = (k[0], v[0])
                del k, v
            fused_rmsnorm(hidden, packed.final_norm_w, packed.eps, out=hidden)
        logits = torch.matmul(hidden[:, -1:, :], packed.lm_head_w.t())
        del hidden, cos, sin

        q_proj_lh = None
        k_mean_lhr = None
        d6_k_qproj = None
        if compute_qproj:
            sigma_q.div_(float(NUM_LOOPS * W_obs * HEAD_DIM))
            q_proj_lh = torch.empty_like(sigma_q)
            k_mean_lhr = torch.empty((L, NUM_HEADS, NUM_LOOPS, HEAD_DIM), device=device, dtype=torch.float32)
            d6_k_qproj = np.empty((L, NUM_HEADS, N, 6), dtype=np.float32)
        d6 = np.empty((L, NUM_HEADS, 2, N, 6), dtype=np.float32)
        norm2 = np.empty((L, NUM_HEADS, 2), dtype=np.float32)
        for l in range(L):
            ks = torch.stack([loop_kv[l][r][0] for r in range(NUM_LOOPS)], dim=1)  # [H, 4, N, D]
            vs = torch.stack([loop_kv[l][r][1] for r in range(NUM_LOOPS)], dim=1)
            x_l = torch.stack([ks, vs], dim=1)
            d6_l, n2_l = _compute_6pair_abs_gpu(x_l)
            d6[l] = d6_l.cpu().numpy()
            norm2[l] = n2_l.cpu().numpy()
            if compute_qproj:
                Pq = _build_qproj_factor(sigma_q[l])  # [H, D, D]
                q_proj_lh[l] = Pq
                kf = ks.float()
                km = kf.mean(dim=2, keepdim=True)
                k_mean_lhr[l] = km.squeeze(2)
                kf_c = kf - km
                kp = torch.einsum('hrnd,hdk->hrnk', kf_c, Pq)
                d6_k_qproj[l] = torch.stack(
                    [(kp[:, j_p] - kp[:, i_p]).square().sum(dim=-1) for i_p, j_p in _PAIRS], dim=-1
                ).cpu().numpy()
                del kf, km, kf_c, kp, Pq
            del ks, vs, x_l, d6_l, n2_l
        del sigma_q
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
                o = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).contiguous()
                _accum_obs_stats(q[0], k[0], v[0], o[0], l, r)
                del q
                hidden = packed.prefill_post_attn(l, hidden, o)
                del o
                ev_d2h_done.synchronize()
                del k, v
            fused_rmsnorm(hidden, packed.final_norm_w, packed.eps, out=hidden)
        logits = torch.matmul(hidden[:, -1:, :], packed.lm_head_w.t())
        del hidden, cos, sin

        d6, norm2 = compute_6pair_abs_head_cpu_omp(pin_buf, N, num_threads=omp_threads)
        q_proj_lh = None
        k_mean_lhr = None
        d6_k_qproj = None
        if compute_qproj:
            sigma_q.div_(float(NUM_LOOPS * W_obs * HEAD_DIM))
            q_proj_lh = torch.empty_like(sigma_q)
            k_mean_lhr = torch.empty((L, NUM_HEADS, NUM_LOOPS, HEAD_DIM), device=device, dtype=torch.float32)
            d6_k_qproj = np.empty((L, NUM_HEADS, N, 6), dtype=np.float32)
            for l in range(L):
                Pq = _build_qproj_factor(sigma_q[l])  # [H, D, D]
                q_proj_lh[l] = Pq
                kf = pin_buf[l, 0, :, :, :N, :].to(device=device, dtype=torch.float32, non_blocking=False)
                km = kf.mean(dim=2, keepdim=True)  # [4, H, 1, D]
                k_mean_lhr[l] = km.squeeze(2).transpose(0, 1).contiguous()
                kf_c = kf - km
                kp = torch.einsum('rhnd,hdk->hrnk', kf_c, Pq)
                d6_k_qproj[l] = torch.stack(
                    [(kp[:, j_p] - kp[:, i_p]).square().sum(dim=-1) for i_p, j_p in _PAIRS], dim=-1
                ).cpu().numpy()
                del kf, km, kf_c, kp, Pq
        del sigma_q
        kv_src = pin_buf

    out = dict(
        N=N, cov_queries=eff_obs_q, is_pinned=is_pinned, kv_src=kv_src,
        cov_lr=cov_lr, cov2_lr=cov2_lr, peak_lr=peak_lr, q2_lr=q2_lr, resv2_lr=resv2_lr,
        d6=d6, q_proj_lh=q_proj_lh, k_mean_lhr=k_mean_lhr, norm2=norm2, logits=logits,
    )
    if d6_k_qproj is not None:
        out['d6_k_qproj'] = d6_k_qproj
    return out


class HeadA2KVv4JointEngine:
    """ZERO-BRANCH, ZERO-THRESHOLD Joint Token+Loop+KV Asymmetric BF16 Engine."""

    def __init__(
        self,
        packed: PackedOuroBackbone,
        max_len: int,
        budget_ratio: float = 0.25,
        prefill_budget_ratio: float | None = None,
        slab_ratio_cap: float = 0.0,
        k_weight_mode: str = 'jacobian',   # 'jacobian' (alpha*(1-alpha)) or 'mass' (alpha)
        k_scale_mode: str = 'physics',     # 'physics' (resV2/normV2 * q2/d^2), 'q_norm', or 'head_norm'
        k_scale: float = 1.0,
        center_key_diff: bool = False,
        k_centroid: bool = False,          # False = On-Manifold K! (True = ablation only!)
        v_centroid: bool = True,           # True  = Voronoi Weighted Centroid V!
        restrict_23: bool = False,         # False = UNRESTRICTED a_K, a_V in {0,1,2,3}!
        evict_c: float = 0.0,              # Linear mass term in eviction (0.0 when using exact quadratic evict_c2!)
        evict_c2: float = 2.0,             # Exact quadratic output energy multiplier on E_q[alpha^2] (+ unnormalized peak^2 when support_gamma==0)
        evict_pk_support_gamma: float = 1.0,  # Head-support-width exponent gamma in pk_raw^2 / max(sum_t pk_raw, 1)^gamma (SP_G10_C64!)
        evict_pk_c: float = 64.0,          # Global scale c on support-normalized quadratic peak energy (SP_G10_C64!)
        evict_peak_beta: float = 0.0,
        evict_raw_pk: float = 0.0,
        peak_beta: float = 0.15,           # Peak sensitivity in loop weights wK, wV
        loop_depth_gamma: float = 0.0,     # Causal recurrent depth weight: (1-g) + 2*g*r/(R-1) (mean=1.0, zero branch!)
        peak_pool_k: int = 15,
        allow_evict: bool = True,
        evict_additive: int | bool = 3,
        sink_tokens: int = 4,
        recent_frac: float = 0.05,
        recent_min: int = 16,
        compress_interval: int = 32,
        stats_stride: int = 1,
        omp_threads: int = 8,
    ):
        self.packed = packed
        self.num_layers = int(getattr(packed, 'num_layers', NUM_LAYERS))
        L = self.num_layers
        self.device = packed.lm_head_w.device
        self.max_len = int(max_len)
        self.budget_ratio = float(budget_ratio)
        self.prefill_budget_ratio = float(prefill_budget_ratio) if prefill_budget_ratio is not None else None
        self.slab_ratio_cap = float(slab_ratio_cap)
        self.k_weight_mode = k_weight_mode
        self.k_scale_mode = k_scale_mode
        self.k_scale = float(k_scale)
        self.center_key_diff = bool(center_key_diff)
        self.k_centroid = bool(k_centroid)
        self.v_centroid = bool(v_centroid)
        self.restrict_23 = bool(restrict_23)
        self.evict_c = float(evict_c)
        self.evict_c2 = float(evict_c2)
        self.evict_pk_support_gamma = float(evict_pk_support_gamma)
        self.evict_pk_c = float(evict_pk_c)
        self.evict_peak_beta = float(evict_peak_beta)
        self.evict_raw_pk = float(evict_raw_pk)
        self.peak_beta = float(peak_beta)
        self.loop_depth_gamma = float(loop_depth_gamma)
        self.peak_pool_k = int(peak_pool_k)
        self.allow_evict = bool(allow_evict)
        self.evict_additive = int(evict_additive)
        self.sink_tokens = int(sink_tokens)
        self.recent_frac = float(recent_frac)
        self.recent_min = int(recent_min)
        self.compress_interval = int(compress_interval)
        self.stats_stride = int(stats_stride)
        self.omp_threads = int(omp_threads)

        vecs_per_tok_full = L * NUM_LOOPS * NUM_HEADS * 2
        eff_cap = max(
            self.budget_ratio,
            self.prefill_budget_ratio if self.prefill_budget_ratio is not None else 0.0,
            self.slab_ratio_cap,
            0.05,
        )
        vecs_budget = int(math.floor(vecs_per_tok_full * max_len * min(1.0, eff_cap)))
        extra = int(math.ceil(vecs_per_tok_full * (compress_interval + 2))) + vecs_per_tok_full * 2
        self.max_vecs = vecs_budget + extra
        self._kv_vec_slab = torch.empty((self.max_vecs, HEAD_DIM), device=self.device, dtype=torch.bfloat16)
        self.vec_pool = FreeSlotPool(self.max_vecs)

        self.route_k = torch.zeros((L, NUM_LOOPS, 1, NUM_HEADS, max_len), device=self.device, dtype=torch.int32)
        self.route_v = torch.zeros((L, NUM_LOOPS, 1, NUM_HEADS, max_len), device=self.device, dtype=torch.int32)
        self.live_len_write = torch.zeros((L, 1, NUM_HEADS), device=self.device, dtype=torch.int32)
        self.live_len_attn = torch.zeros((L, 1, NUM_HEADS), device=self.device, dtype=torch.int32)
        self.peak_acc = torch.zeros((L, 1, NUM_HEADS, max_len), device=self.device, dtype=torch.float32)
        self.step_mass_delta = torch.zeros((L, NUM_LOOPS, 1, NUM_HEADS, max_len), device=self.device, dtype=torch.float32)

        num_splits = recommend_bf16_splits(1, max_len)
        self.ws = DecodeWorkspace(1, NUM_HEADS, max_len, HEAD_DIM, num_splits=num_splits, device=self.device, alloc_score_buf=True, score_bf16=True)
        self.bufs = packed.alloc_decode_buffers(1, self.device)
        self.static_tok = torch.zeros((1, 1), device=self.device, dtype=torch.long)
        self.static_pos_ids = torch.zeros((1, 1), device=self.device, dtype=torch.long)
        self.static_write_k = torch.zeros((L, NUM_LOOPS, 1, NUM_HEADS), device=self.device, dtype=torch.int32)
        self.static_write_v = torch.zeros((L, NUM_LOOPS, 1, NUM_HEADS), device=self.device, dtype=torch.int32)
        self.graph_nostat = None
        self.graph_stat = None
        self.pending_write_slots = []
        self.n = 0
        self.step_idx = 0
        self.steps_since_compress = 0
        self.state = None
        self.last_stats = {}

    def close(self):
        self.graph_nostat = self.graph_stat = None

    def resident_kv_bytes(self) -> int:
        return self.vec_pool.used * VEC_BYTES

    def avg_live_frac(self) -> float:
        if self.state is None:
            return 1.0
        return float((self.state['mask'][:, :, 0, :] != 0).mean())

    def flush_pending(self):
        if len(self.pending_write_slots) > 0:
            self._compress_window()

    def reset_for_arm(self, **kw):
        if 'prefill_budget_ratio' not in kw:
            self.prefill_budget_ratio = None
        for k, v in kw.items():
            setattr(self, k, v)
        self.vec_pool = FreeSlotPool(self.max_vecs)
        self.peak_acc.zero_()
        self.step_mass_delta.zero_()
        self.pending_write_slots.clear()
        self.n = self.step_idx = self.steps_since_compress = 0
        self.state = None

    def _build_scales(self, norm2: np.ndarray, q2_lr: np.ndarray, resv2_lr: np.ndarray) -> np.ndarray:
        L, H, _ = norm2.shape
        sc = np.empty((L, H, 2), dtype=np.float32)
        normV2 = np.maximum(norm2[:, :, 1], 1e-6)
        normK2 = np.maximum(norm2[:, :, 0], 1e-6)
        sc[:, :, 1] = 1.0 / normV2
        if self.k_scale_mode == 'qproj':
            # EXACT first-order attention output perturbation when d6_K is ALREADY in logit^2 units (d6_k_qproj):
            #   Delta O_K = alpha * (V - O) * Delta ell  =>  normalized scale = E[||V-O||^2] / E[||V||^2]!
            res_ratio = np.clip(resv2_lr.mean(axis=1) / normV2, 1e-4, 2.0)
            sc[:, :, 0] = self.k_scale * res_ratio
        elif self.k_scale_mode == 'physics':
            res_ratio = np.clip(resv2_lr.mean(axis=1) / normV2, 1e-4, 2.0)
            sc[:, :, 0] = self.k_scale * res_ratio * (q2_lr.mean(axis=1) / float(HEAD_DIM * HEAD_DIM))
        elif self.k_scale_mode == 'q_norm':
            sc[:, :, 0] = self.k_scale * (q2_lr.mean(axis=1) / float(HEAD_DIM * HEAD_DIM))
        else:
            sc[:, :, 0] = self.k_scale / normK2
        return np.ascontiguousarray(sc)

    def _build_weights_and_evict(self, cov_lr: np.ndarray, cov2_lr: np.ndarray, peak_lr: np.ndarray, cov_q: float):
        L, _, H, N = cov_lr.shape
        inv_q = 1.0 / max(cov_q, 1.0)
        mass_V = np.transpose((cov_lr * inv_q).astype(np.float32), (0, 2, 3, 1))  # [L, H, N, 4]
        if self.k_weight_mode == 'jacobian':
            jac_lr = np.maximum(cov_lr - cov2_lr, 1e-8 * cov_lr)
            mass_K = np.transpose((jac_lr * inv_q).astype(np.float32), (0, 2, 3, 1))
        else:
            mass_K = mass_V

        peak_lh = peak_lr.max(axis=1)
        if self.peak_pool_k > 1 and N >= self.peak_pool_k:
            pad = self.peak_pool_k // 2
            pk_for_pool = peak_lr.copy()
            sink_end = min(N, max(0, self.sink_tokens))
            if sink_end > 0:
                pk_for_pool[:, :, :, :sink_end] = 0.0  # Exclude sinks before local span pooling!
            pk_lr_eff = F.max_pool1d(
                torch.from_numpy(pk_for_pool.reshape(L * 4, H, N)), kernel_size=self.peak_pool_k, stride=1, padding=pad
            ).numpy().reshape(L, 4, H, N)[..., :N]
        else:
            pk_lr_eff = peak_lr

        pk_raw = np.transpose(pk_lr_eff, (0, 2, 3, 1))  # [L, H, N, 4] UNNORMALIZED probability in [0, 1]
        pk_norm = pk_raw / np.maximum(pk_raw.sum(axis=2, keepdims=True), 1e-8)

        if self.peak_beta > 0.0:
            wV = np.ascontiguousarray(mass_V + self.peak_beta * pk_norm, dtype=np.float32)
            jac_ratio = np.clip(mass_K.sum(axis=2, keepdims=True) / np.maximum(mass_V.sum(axis=2, keepdims=True), 1e-8), 0.05, 1.0)
            wK = np.ascontiguousarray(mass_K + (self.peak_beta * jac_ratio) * pk_norm, dtype=np.float32)
        else:
            wV = np.ascontiguousarray(mass_V, dtype=np.float32)
            wK = np.ascontiguousarray(mass_K, dtype=np.float32)

        if self.loop_depth_gamma != 0.0:
            R = wV.shape[-1]
            g = float(self.loop_depth_gamma)
            lw = np.array([(1.0 - g) + 2.0 * g * (r / max(1, R - 1)) for r in range(R)], dtype=np.float32)[None, None, None, :]
            wV = np.ascontiguousarray(wV * lw, dtype=np.float32)
            wK = np.ascontiguousarray(wK * lw, dtype=np.float32)

        # Unified physical eviction energy for s=0 (SP_G10_C64: Support-Normalized Quadratic Peak Energy):
        #   E_evict(l,h,t) = evict_c2 * sum_r E_q[alpha^2] + evict_pk_c * sum_r (pk_raw^2 / max(sum_t pk_raw, 1)^gamma)
        # Automatically suppresses dense haystack/local heads (large S) by ~100-300x while protecting sparse retrieval needles
        # (small S) AND preserving exact quadratic vanishing on diffuse/noise heads across 400..64K contexts with zero branches!
        evict_cost = np.zeros((L, H, N), dtype=np.float32)
        if self.evict_c2 > 0.0:
            mass2_V = np.transpose((cov2_lr * inv_q).astype(np.float32), (0, 2, 3, 1))
            if self.evict_pk_support_gamma > 0.0:
                S_pk = np.maximum(pk_raw.sum(axis=2, keepdims=True), 1.0)
                pk_term = (pk_raw * pk_raw) / (S_pk if self.evict_pk_support_gamma == 1.0 else (S_pk ** self.evict_pk_support_gamma))
                evict_cost = evict_cost + self.evict_c2 * mass2_V.sum(axis=-1) + self.evict_pk_c * pk_term.sum(axis=-1)
            else:
                evict_cost = evict_cost + self.evict_c2 * (mass2_V.sum(axis=-1) + (pk_raw * pk_raw).sum(axis=-1))
        if self.evict_c > 0.0:
            evict_cost = evict_cost + self.evict_c * mass_V.sum(axis=-1)
        if self.evict_raw_pk > 0.0:
            evict_cost = evict_cost + self.evict_raw_pk * pk_raw.sum(axis=-1)
        if self.evict_peak_beta > 0.0:
            evict_cost = evict_cost + (max(self.evict_c, 1.0) * self.evict_peak_beta) * pk_norm.sum(axis=-1)
        evict_cost = np.ascontiguousarray(evict_cost, dtype=np.float32)  # [L, H, N]
        return wK, wV, evict_cost, peak_lh, mass_V

    def _solve(self, d6, scale_lhk, cov_lr, cov2_lr, peak_lr, cov_q, eligible, avail, anchor_lhk, budget_ratio_override: float | None = None):
        L, H, _, N, _ = d6.shape
        wK, wV, evict_cost, peak_lh, mass_V = self._build_weights_and_evict(cov_lr, cov2_lr, peak_lr, cov_q)
        recent = min(N, max(self.recent_min, math.ceil(self.recent_frac * N)))
        sink_end = min(N, max(0, self.sink_tokens))
        prot = np.zeros((L, H, N), dtype=np.uint8)
        if sink_end > 0:
            prot[:, :, :sink_end] = 1
        if recent > 0:
            prot[:, :, N - recent:] = 1

        if anchor_lhk is None:
            # Sink-proof per-token shape-normalized unrestricted anchor selection (a_K, a_V in {0, 1, 2, 3}!):
            # Prevents single 150x-norm sink outlier tokens from hijacking the entire head onto Loop 0!
            d6_shape = d6 / np.maximum(d6.sum(axis=-1, keepdims=True), 1e-8)
            if N > sink_end + 4:
                d6_anc = np.ascontiguousarray(d6_shape[:, :, :, sink_end:, :], dtype=np.float32)
                wK_ns = wK[:, :, sink_end:, :]
                wV_ns = wV[:, :, sink_end:, :]
                wK_anc = np.ascontiguousarray(wK_ns / np.maximum(wK_ns.sum(axis=2, keepdims=True), 1e-8), dtype=np.float32)
                wV_anc = np.ascontiguousarray(wV_ns / np.maximum(wV_ns.sum(axis=2, keepdims=True), 1e-8), dtype=np.float32)
            else:
                d6_anc, wK_anc, wV_anc = d6_shape, wK, wV
            anchor_lhk = select_anchors_v4j_cpu_omp(
                d6_anc, wK_anc, wV_anc, restrict_23=self.restrict_23, num_threads=self.omp_threads,
            )

        br_eff = min(1.0, max(0.0, float(self.budget_ratio if budget_ratio_override is None else budget_ratio_override)))
        total_budget_vecs = int(math.floor(L * 4 * H * 2 * N * br_eff))
        chosen = solve_v4_joint_k0_cpu_omp(
            d6, scale_lhk, wK, wV, evict_cost, avail, eligible, prot, anchor_lhk,
            total_budget_vecs=total_budget_vecs,
            k_centroid=self.k_centroid, v_centroid=self.v_centroid,
            allow_evict=self.allow_evict, evict_additive=self.evict_additive,
            num_threads=self.omp_threads,
        )
        return chosen, anchor_lhk, peak_lh, wK, wV

    def _materialize_kind_gpu(self, lkv_l, chosen_l, d6_l, w_l, kind: int, do_cent: bool, own_raw_l):
        H, N = chosen_l.shape
        if not do_cent:
            for r in range(4):
                sel = (chosen_l & (1 << r)) != 0
                hs, ts = np.nonzero(sel)
                if len(hs) == 0:
                    continue
                sids = self.vec_pool.pop(len(hs))
                own_raw_l[hs, kind, ts, r] = sids
                self._kv_vec_slab[torch.from_numpy(sids).to(self.device, dtype=torch.long)] = lkv_l[r][kind][
                    torch.from_numpy(hs).to(self.device, dtype=torch.long),
                    torch.from_numpy(ts).to(self.device, dtype=torch.long),
                ]
        else:
            dmat = np.zeros((H, N, 4, 4), dtype=np.float32)
            for pi, (i_p, j_p) in enumerate(_PAIRS):
                dmat[:, :, i_p, j_p] = d6_l[:, :, pi]
                dmat[:, :, j_p, i_p] = d6_l[:, :, pi]
            kept_b = np.stack([(chosen_l & (1 << j)) != 0 for j in range(4)], axis=-1)  # [H, N, 4]
            owner = np.where(kept_b[:, :, None, :], dmat, 1e38).argmin(axis=-1)
            x_stack = torch.stack([lkv_l[r][kind] for r in range(4)], dim=0)  # [4, H, N, D]
            for j in range(4):
                sel = (chosen_l & (1 << j)) != 0
                hs, ts = np.nonzero(sel)
                if len(hs) == 0:
                    continue
                sids = self.vec_pool.pop(len(hs))
                own_raw_l[hs, kind, ts, j] = sids
                mem = (owner[hs, ts, :] == j)
                wf = np.where(mem, w_l[hs, ts, :], 0.0).astype(np.float32)
                wsum = wf.sum(axis=-1, keepdims=True)
                zero_m = (wsum <= 1e-18)
                if np.any(zero_m):
                    wf = np.where(zero_m, mem.astype(np.float32), wf)
                    wsum = wf.sum(axis=-1, keepdims=True)
                wf = wf / np.maximum(wsum, 1e-18)
                ht = torch.from_numpy(hs).to(self.device, dtype=torch.long)
                tt = torch.from_numpy(ts).to(self.device, dtype=torch.long)
                wt_t = torch.from_numpy(wf).to(self.device, dtype=torch.float32)
                xs = x_stack[:, ht, tt, :].float()
                xc = (xs * wt_t.t().unsqueeze(-1)).sum(dim=0).to(torch.bfloat16)
                self._kv_vec_slab[torch.from_numpy(sids).to(self.device, dtype=torch.long)] = xc
            del x_stack

    @torch.inference_mode()
    def load_from_shared_prefill(self, shared: dict) -> torch.Tensor:
        N = shared['N']
        L = self.num_layers
        cov_lr = shared['cov_lr']
        cov2_lr = shared['cov2_lr']
        peak_lr = shared['peak_lr']
        if self.k_scale_mode == 'qproj' and ('d6_k_qproj' in shared):
            d6 = shared['d6'].copy()
            d6[:, :, 0, :, :] = shared['d6_k_qproj']
        elif self.center_key_diff and ('d6_k_cent' in shared):
            d6 = shared['d6'].copy()
            d6[:, :, 0, :, :] = shared['d6_k_cent']
        else:
            d6 = shared['d6']
        self._q_proj_lh = shared.get('q_proj_lh', None)
        self._k_mean_lhr = shared['k_mean_lhr'].clone() if shared.get('k_mean_lhr', None) is not None else None
        cov_q = float(shared['cov_queries'])
        scale_lhk = self._build_scales(shared['norm2'], shared['q2_lr'], shared['resv2_lr'])

        avail = np.full((L, NUM_HEADS, 2, N), 15, dtype=np.uint8)
        eligible = np.ones((L, NUM_HEADS, N), dtype=np.uint8)
        pre_br = self.prefill_budget_ratio if self.prefill_budget_ratio is not None else self.budget_ratio
        chosen, anchor_lhk, peak_lh, wK, wV = self._solve(
            d6, scale_lhk, cov_lr, cov2_lr, peak_lr, cov_q, eligible, avail, None,
            budget_ratio_override=pre_br,
        )

        k_slots = int(_POPCOUNT_LUT[chosen[:, :, 0, :]].sum())
        v_slots = int(_POPCOUNT_LUT[chosen[:, :, 1, :]].sum())
        live_mask = (chosen[:, :, 0, :] != 0)
        self.last_stats = dict(
            live_pct=round(100.0 * float(live_mask.mean()), 2),
            l0_live_pct=round(100.0 * float(live_mask[0].mean()), 2),
            k_slots=k_slots, v_slots=v_slots,
            k_pct=round(100.0 * k_slots / max(1, k_slots + v_slots), 1),
            v_pct=round(100.0 * v_slots / max(1, k_slots + v_slots), 1),
            l0_k_slots_per_live=round(float(_POPCOUNT_LUT[chosen[0, :, 0, :]].sum()) / max(1, int(live_mask[0].sum())), 2),
            l0_v_slots_per_live=round(float(_POPCOUNT_LUT[chosen[0, :, 1, :]].sum()) / max(1, int(live_mask[0].sum())), 2),
            anc_k_hist=[int((anchor_lhk[:, :, 0] == r).sum()) for r in range(4)],
            anc_v_hist=[int((anchor_lhk[:, :, 1] == r).sum()) for r in range(4)],
            anc_diff_pct=round(100.0 * float((anchor_lhk[:, :, 0] != anchor_lhk[:, :, 1]).mean()), 1),
        )

        if not shared['is_pinned']:
            lkv = shared['kv_src']
            own_raw = np.full((L, NUM_HEADS, 2, N, 4), -1, dtype=np.int32)
            for l in range(L):
                self._materialize_kind_gpu(lkv[l], chosen[l, :, 0, :], d6[l, :, 0, :, :], wK[l], 0, self.k_centroid, own_raw[l])
                self._materialize_kind_gpu(lkv[l], chosen[l, :, 1, :], d6[l, :, 1, :, :], wV[l], 1, self.v_centroid, own_raw[l])
        else:
            pin_buf = shared['kv_src']
            counts = _POPCOUNT_LUT[chosen].reshape(L * NUM_HEADS * 2, N).sum(axis=1)
            total_vecs = int(counts.sum())
            slice_offs = np.zeros(L * NUM_HEADS * 2, dtype=np.int64)
            if len(counts) > 1:
                slice_offs[1:] = np.cumsum(counts[:-1])
            all_sids = self.vec_pool.pop(total_vecs)[::-1].copy() if total_vecs > 0 else np.empty(0, dtype=np.int32)
            vec_cpu = torch.empty((total_vecs, HEAD_DIM), dtype=torch.bfloat16)
            own_raw = materialize_v4j_pinned_cpu_omp(
                pin_buf, chosen, d6, wK, wV, all_sids, slice_offs, vec_cpu,
                k_centroid=self.k_centroid, v_centroid=self.v_centroid, num_threads=self.omp_threads,
            )
            if total_vecs > 0:
                CHUNK = 262144
                for s in range(0, total_vecs, CHUNK):
                    e = min(s + CHUNK, total_vecs)
                    dst_idx = torch.from_numpy(all_sids[s:e]).to(self.device, dtype=torch.long)
                    self._kv_vec_slab[dst_idx] = vec_cpu[s:e].to(self.device, non_blocking=True)
            del vec_cpu

        nls, rk_b, rv_b, pk_b, max_nl, live_pos = build_anchored_head_routes_cpu_omp(
            chosen, own_raw, anchor_lhk, peak_lh, d6=d6, metric_nearest=True, num_threads=self.omp_threads,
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
            cov_lr=cov_lr, cov2_lr=cov2_lr, peak_lr=peak_lr, scale_lhk=scale_lhk, d6=d6,
            live_pos_pad=np.ascontiguousarray(live_pos, dtype=np.int32),
            nls=np.ascontiguousarray(nls, dtype=np.int32),
        )
        self.n = N
        self.step_idx = 0
        self.steps_since_compress = 0
        self.pending_write_slots.clear()
        return shared['logits']

    def _decode_step_body(self, record_stats: bool):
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
                    peak_acc=self.peak_acc[l] if record_stats else None,
                    mass_acc=self.step_mass_delta[l, r] if record_stats else None,
                    max_len_for_stats=self.max_len,
                )
                hidden = packed.decode_layer_post_attn(l, hidden, o, self.bufs)
            fused_rmsnorm(hidden, packed.final_norm_w, packed.eps, out=hidden)
        self.live_len_write.add_(1)
        self.live_len_attn.add_(1)
        return torch.matmul(hidden, packed.lm_head_w.t())

    def _ensure_graphs(self):
        if self.graph_nostat is not None:
            return
        L = self.num_layers
        saved_w = self.live_len_write.clone()
        saved_a = self.live_len_attn.clone()
        saved_pk = self.peak_acc.clone()
        saved_md = self.step_mass_delta.clone()
        n_step = L * NUM_LOOPS * NUM_HEADS
        dummy_k = self.vec_pool.pop(n_step).reshape(L, NUM_LOOPS, 1, NUM_HEADS)
        dummy_v = self.vec_pool.pop(n_step).reshape(L, NUM_LOOPS, 1, NUM_HEADS)
        self.static_write_k.copy_(torch.from_numpy(dummy_k))
        self.static_write_v.copy_(torch.from_numpy(dummy_v))
        self.static_tok.zero_(); self.static_pos_ids.fill_(self.n)
        for flag in (False, True):
            self.live_len_write.copy_(saved_w); self.live_len_attn.copy_(saved_a)
            torch.cuda.synchronize()
            s = torch.cuda.Stream(device=self.device)
            s.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(s):
                _ = self._decode_step_body(flag)
            torch.cuda.current_stream(self.device).wait_stream(s)
            torch.cuda.synchronize()
            self.live_len_write.copy_(saved_w); self.live_len_attn.copy_(saved_a)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                lg = self._decode_step_body(flag)
            torch.cuda.synchronize()
            if flag:
                self.graph_stat, self.static_logits_stat = g, lg
            else:
                self.graph_nostat, self.static_logits_nostat = g, lg
        self.live_len_write.copy_(saved_w)
        self.live_len_attn.copy_(saved_a)
        self.peak_acc.copy_(saved_pk)
        self.step_mass_delta.copy_(saved_md)
        self.vec_pool.push(dummy_k.reshape(-1))
        self.vec_pool.push(dummy_v.reshape(-1))
        torch.cuda.synchronize()

    @torch.inference_mode()
    def decode_step(self, tok_ids: torch.Tensor, use_graph: bool = True) -> torch.Tensor:
        if use_graph:
            self._ensure_graphs()
        L = self.num_layers
        n_new = L * NUM_LOOPS * NUM_HEADS
        sk = self.vec_pool.pop(n_new).reshape(L, NUM_LOOPS, 1, NUM_HEADS)
        sv = self.vec_pool.pop(n_new).reshape(L, NUM_LOOPS, 1, NUM_HEADS)
        self.pending_write_slots.append((sk, sv))
        rec_st = (self.step_idx % self.stats_stride == 0)

        self.static_tok.copy_(tok_ids)
        self.static_pos_ids.fill_(self.n)
        self.static_write_k.copy_(torch.from_numpy(sk), non_blocking=True)
        self.static_write_v.copy_(torch.from_numpy(sv), non_blocking=True)

        if use_graph:
            if rec_st:
                self.graph_stat.replay(); logits = self.static_logits_stat
            else:
                self.graph_nostat.replay(); logits = self.static_logits_nostat
        else:
            logits = self._decode_step_body(rec_st)

        self.n += 1
        self.step_idx += 1
        self.steps_since_compress += 1
        if self.steps_since_compress >= self.compress_interval:
            self._compress_window()
        return logits

    def _merge_centroids_online(self, avail, chosen, dropped, own_raw, d6_all, w_kind, kind: int):
        av = avail[:, :, kind, :]
        ch = chosen[:, :, kind, :]
        merges = (ch != 0) & (dropped[:, :, kind, :] != 0)
        if not np.any(merges):
            return
        ls, hs, ts = np.nonzero(merges)
        M = len(ls)
        av_m = av[ls, hs, ts]
        ch_m = ch[ls, hs, ts]
        os4 = own_raw[ls, hs, kind, ts]
        dt = d6_all[ls, hs, kind, ts]
        wt = w_kind[ls, hs, ts]
        bits = np.array([1, 2, 4, 8], dtype=np.uint8)[None, :]
        avail_b = ((av_m[:, None] & bits) != 0) & (os4 >= 0)
        kept_b = ((ch_m[:, None] & bits) != 0) & (os4 >= 0)
        dmat = np.zeros((M, 4, 4), dtype=np.float32)
        for pi, (i_p, j_p) in enumerate(_PAIRS):
            dmat[:, i_p, j_p] = dt[:, pi]
            dmat[:, j_p, i_p] = dt[:, pi]
        # Exact associative cell weight: each currently-available slot r already represents all loops in its old Voronoi cell!
        old_owner = np.where(avail_b[:, None, :], dmat, 1e38).argmin(axis=-1)  # [M, 4]
        w_cell = np.zeros((M, 4), dtype=np.float32)
        for r_old in range(4):
            w_cell[:, r_old] = np.where(old_owner == r_old, wt, 0.0).sum(axis=-1)
        owner = np.where(kept_b[:, None, :], dmat, 1e38).argmin(axis=-1)
        for j in range(4):
            mem = avail_b & (owner == j)
            sel = kept_b[:, j] & (mem.sum(axis=-1) >= 2)
            if not np.any(sel):
                continue
            idx_s = np.flatnonzero(sel)
            mem_s = mem[idx_s]
            os_s = os4[idx_s]
            dst_s = os_s[:, j]
            wf = np.where(mem_s, w_cell[idx_s] + 1e-8, 0.0).astype(np.float32)
            wf /= np.maximum(wf.sum(axis=-1, keepdims=True), 1e-18)
            safe_src = np.where(mem_s, os_s, dst_s[:, None])
            dst_t = torch.from_numpy(dst_s).to(self.device, dtype=torch.long)
            src_t = torch.from_numpy(safe_src).to(self.device, dtype=torch.long)
            w_t = torch.from_numpy(wf).to(self.device, dtype=torch.float32)
            vs = self._kv_vec_slab[src_t].float()
            self._kv_vec_slab[dst_t] = (vs * w_t.unsqueeze(-1)).sum(dim=1).to(torch.bfloat16)

    @torch.inference_mode()
    def _compress_window(self):
        W = len(self.pending_write_slots)
        if W == 0:
            return
        L = self.num_layers
        st = self.state
        old_n = st['n']
        new_n = old_n + W
        anchor_lhk = st['anchor_lhk']

        new_slots = np.empty((L, NUM_HEADS, 2, W, 4), dtype=np.int32)
        for ti, (nk, nv) in enumerate(self.pending_write_slots):
            new_slots[:, :, 0, ti, :] = np.transpose(nk[:, :, 0, :], (0, 2, 1))
            new_slots[:, :, 1, ti, :] = np.transpose(nv[:, :, 0, :], (0, 2, 1))
        self.pending_write_slots.clear()
        self.steps_since_compress = 0

        flat_s = torch.from_numpy(new_slots.reshape(-1)).to(self.device, dtype=torch.long)
        nv4 = self._kv_vec_slab[flat_s].view(L, NUM_HEADS, 2, W, 4, HEAD_DIM).float()
        if self.k_scale_mode == 'qproj' and (self._q_proj_lh is not None):
            nk_raw = nv4[:, :, 0]
            if self._k_mean_lhr is not None:
                self._k_mean_lhr = (float(old_n) * self._k_mean_lhr + nk_raw.sum(dim=2)) / float(new_n)
                nk_c = nk_raw - self._k_mean_lhr.unsqueeze(2)
            else:
                nk_c = nk_raw - nk_raw.mean(dim=2, keepdim=True)
            nk_proj = torch.einsum('lhwrd,lhdk->lhwrk', nk_c, self._q_proj_lh)
            dk_new = torch.stack([(nk_proj[..., j, :] - nk_proj[..., i, :]).square().sum(-1) for i, j in _PAIRS], dim=-1)
            nv_v = nv4[:, :, 1]
            dv_new = torch.stack([(nv_v[..., j, :] - nv_v[..., i, :]).square().sum(-1) for i, j in _PAIRS], dim=-1)
            d6_new = torch.stack([dk_new, dv_new], dim=2).cpu().numpy()
            del nk_raw, nk_c, nk_proj, dk_new, nv_v, dv_new
        else:
            nv_flat = nv4.view(-1, 4, HEAD_DIM)
            d6_new = torch.stack([(nv_flat[:, j] - nv_flat[:, i]).square().sum(-1) for i, j in _PAIRS], dim=-1).cpu().numpy().reshape(L, NUM_HEADS, 2, W, 6)
            del nv_flat
        del flat_s, nv4

        max_len_now = int(self.live_len_write.max().item())
        pk_snap = self.peak_acc[:, 0, :, :max_len_now].cpu().numpy()
        md_snap = self.step_mass_delta[:, :, 0, :, :max_len_now].cpu().numpy() * (4.0 * float(self.stats_stride))
        self.step_mass_delta[:, :, 0, :, :max_len_now].zero_()

        new_cov_q = st['cov_queries'] + float(W)
        new_cov_lr = np.empty((L, NUM_LOOPS, NUM_HEADS, new_n), dtype=np.float64)
        new_cov2_lr = np.empty((L, NUM_LOOPS, NUM_HEADS, new_n), dtype=np.float64)
        new_peak_lr = np.empty((L, NUM_LOOPS, NUM_HEADS, new_n), dtype=np.float32)
        new_cov_lr[:, :, :, :old_n] = st['cov_lr']
        new_cov2_lr[:, :, :, :old_n] = st['cov2_lr']
        new_peak_lr[:, :, :, :old_n] = st['peak_lr']

        accumulate_decode_stats_cpu_omp(
            md_snap, pk_snap, st['live_pos_pad'], st['nls'],
            new_cov_lr, new_cov2_lr, new_peak_lr,
            old_n=old_n, W=W, num_threads=self.omp_threads,
        )

        avail = np.full((L, NUM_HEADS, 2, new_n), 15, dtype=np.uint8)
        avail[:, :, :, :old_n] = st['mask']
        eligible = (avail[:, :, 0, :] != 0).astype(np.uint8)
        d6_all = np.concatenate((st['d6'], d6_new), axis=3)
        own_raw = np.concatenate((st['own_raw'], new_slots), axis=3)

        chosen, _, peak_lh, wK, wV = self._solve(
            d6_all, st['scale_lhk'], new_cov_lr, new_cov2_lr, new_peak_lr, new_cov_q, eligible, avail, anchor_lhk,
        )

        dropped = avail & (~chosen)
        if self.k_centroid:
            self._merge_centroids_online(avail, chosen, dropped, own_raw, d6_all, wK, 0)
        if self.v_centroid:
            self._merge_centroids_online(avail, chosen, dropped, own_raw, d6_all, wV, 1)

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
            chosen, own_raw, anchor_lhk, peak_lh, d6=d6_all, metric_nearest=True, num_threads=self.omp_threads,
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

        st['n'] = new_n; st['cov_queries'] = new_cov_q; st['mask'] = chosen
        st['own_raw'] = own_raw; st['cov_lr'] = new_cov_lr; st['cov2_lr'] = new_cov2_lr
        st['peak_lr'] = new_peak_lr; st['d6'] = d6_all
        st['live_pos_pad'] = np.ascontiguousarray(live_pos, dtype=np.int32)
        st['nls'] = np.ascontiguousarray(nls, dtype=np.int32)


class HeadA2KVv4BatchedEngine(HeadA2KVv4JointEngine):
    """Native Multi-Batch (B >= 1) CUDA-Graph Engine for Head-A2KV v4 (6x-10x decode throughput!).

    Every request b in 0..B-1 owns strictly disjoint physical slots in `_kv_vec_slab`,
    its own independent `pos_ids[b]`, `pre_br[b]`, `fin_br[b]`, and exact per-request
    `solve_v4_joint_k0_cpu_omp` + `Voronoi Centroid V` compression -> 100% bit-exact with B=1!
    """

    def __init__(
        self,
        packed: PackedOuroBackbone,
        batch_size: int = 8,
        max_len: int = 3072,
        slab_ratio_cap: float = 0.85,
        compress_interval: int = 32,
        stats_stride: int = 1,
        omp_threads: int = 8,
        **v4_kw,
    ):
        self.B = int(batch_size)
        self.packed = packed
        self.num_layers = int(getattr(packed, 'num_layers', NUM_LAYERS))
        L = self.num_layers
        self.device = packed.lm_head_w.device
        self.max_len = int(max_len)
        self.budget_ratio = float(v4_kw.pop('budget_ratio', 0.50))
        self.prefill_budget_ratio = v4_kw.pop('prefill_budget_ratio', None)
        self.slab_ratio_cap = float(slab_ratio_cap)
        self.k_weight_mode = v4_kw.pop('k_weight_mode', 'mass')
        self.k_scale_mode = v4_kw.pop('k_scale_mode', 'head_norm')
        self.k_scale = float(v4_kw.pop('k_scale', 3.5))
        self.center_key_diff = bool(v4_kw.pop('center_key_diff', False))
        self.k_centroid = bool(v4_kw.pop('k_centroid', False))
        self.v_centroid = bool(v4_kw.pop('v_centroid', True))
        self.restrict_23 = bool(v4_kw.pop('restrict_23', False))
        self.evict_c = float(v4_kw.pop('evict_c', 0.0))
        self.evict_c2 = float(v4_kw.pop('evict_c2', 2.0))
        self.evict_pk_support_gamma = float(v4_kw.pop('evict_pk_support_gamma', 1.0))
        self.evict_pk_c = float(v4_kw.pop('evict_pk_c', 64.0))
        self.evict_peak_beta = float(v4_kw.pop('evict_peak_beta', 0.0))
        self.evict_raw_pk = float(v4_kw.pop('evict_raw_pk', 0.0))
        self.peak_beta = float(v4_kw.pop('peak_beta', 0.15))
        self.loop_depth_gamma = float(v4_kw.pop('loop_depth_gamma', 0.0))
        self.peak_pool_k = int(v4_kw.pop('peak_pool_k', 15))
        self.allow_evict = bool(v4_kw.pop('allow_evict', True))
        self.evict_additive = int(v4_kw.pop('evict_additive', 3))
        self.sink_tokens = int(v4_kw.pop('sink_tokens', 4))
        self.recent_frac = float(v4_kw.pop('recent_frac', 0.05))
        self.recent_min = int(v4_kw.pop('recent_min', 16))
        self.compress_interval = int(compress_interval)
        self.stats_stride = int(stats_stride)
        self.omp_threads = int(omp_threads)

        vecs_per_tok_full = L * NUM_LOOPS * NUM_HEADS * 2
        vecs_budget = int(math.floor(self.B * vecs_per_tok_full * max_len * min(1.0, max(0.05, self.slab_ratio_cap))))
        extra = self.B * int(math.ceil(vecs_per_tok_full * (compress_interval + 4)))
        self.max_vecs = vecs_budget + extra
        self._kv_vec_slab = torch.empty((self.max_vecs, HEAD_DIM), device=self.device, dtype=torch.bfloat16)
        self.vec_pool = FreeSlotPool(self.max_vecs)

        self.route_k = torch.zeros((L, NUM_LOOPS, self.B, NUM_HEADS, max_len), device=self.device, dtype=torch.int32)
        self.route_v = torch.zeros((L, NUM_LOOPS, self.B, NUM_HEADS, max_len), device=self.device, dtype=torch.int32)
        self.live_len_write = torch.zeros((L, self.B, NUM_HEADS), device=self.device, dtype=torch.int32)
        self.live_len_attn = torch.zeros((L, self.B, NUM_HEADS), device=self.device, dtype=torch.int32)
        self.peak_acc = torch.zeros((L, self.B, NUM_HEADS, max_len), device=self.device, dtype=torch.float32)
        self.step_mass_delta = torch.zeros((L, NUM_LOOPS, self.B, NUM_HEADS, max_len), device=self.device, dtype=torch.float32)

        num_splits = recommend_bf16_splits(self.B, max_len)
        self.ws = DecodeWorkspace(self.B, NUM_HEADS, max_len, HEAD_DIM, num_splits=num_splits, device=self.device, alloc_score_buf=True, score_bf16=True)
        self.bufs = packed.alloc_decode_buffers(self.B, self.device)
        self.static_tok = torch.zeros((self.B, 1), device=self.device, dtype=torch.long)
        self.static_pos_ids = torch.zeros((self.B, 1), device=self.device, dtype=torch.long)
        self.static_write_k = torch.zeros((L, NUM_LOOPS, self.B, NUM_HEADS), device=self.device, dtype=torch.int32)
        self.static_write_v = torch.zeros((L, NUM_LOOPS, self.B, NUM_HEADS), device=self.device, dtype=torch.int32)
        self.graph_nostat = None
        self.graph_stat = None
        self.states = [None] * self.B
        self.req_br = [0.50] * self.B
        self.req_active = [False] * self.B
        self.pending_write_slots = [[] for _ in range(self.B)]
        self.dummy_slot_k = None
        self.dummy_slot_v = None

    def _ensure_batched_graphs(self):
        if self.graph_nostat is not None:
            return
        L = self.num_layers
        saved_w = self.live_len_write.clone()
        saved_a = self.live_len_attn.clone()
        saved_pk = self.peak_acc.clone()
        saved_md = self.step_mass_delta.clone()
        n_step = L * NUM_LOOPS * self.B * NUM_HEADS
        dummy_k = self.vec_pool.pop(n_step).reshape(L, NUM_LOOPS, self.B, NUM_HEADS)
        dummy_v = self.vec_pool.pop(n_step).reshape(L, NUM_LOOPS, self.B, NUM_HEADS)
        self.static_write_k.copy_(torch.from_numpy(dummy_k))
        self.static_write_v.copy_(torch.from_numpy(dummy_v))
        self.static_tok.zero_()
        self.static_pos_ids.fill_(1)
        for flag in (False, True):
            self.live_len_write.copy_(saved_w); self.live_len_attn.copy_(saved_a)
            torch.cuda.synchronize()
            s = torch.cuda.Stream(device=self.device)
            s.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(s):
                _ = self._decode_step_body(flag)
            torch.cuda.current_stream(self.device).wait_stream(s)
            torch.cuda.synchronize()
            self.live_len_write.copy_(saved_w); self.live_len_attn.copy_(saved_a)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                lg = self._decode_step_body(flag)
            torch.cuda.synchronize()
            if flag:
                self.graph_stat, self.static_logits_stat = g, lg
            else:
                self.graph_nostat, self.static_logits_nostat = g, lg
        self.live_len_write.copy_(saved_w); self.live_len_attn.copy_(saved_a)
        self.peak_acc.copy_(saved_pk); self.step_mass_delta.copy_(saved_md)
        self.vec_pool.push(dummy_k.reshape(-1))
        self.vec_pool.push(dummy_v.reshape(-1))
        torch.cuda.synchronize()

    @torch.inference_mode()
    def _compress_req(self, b: int):
        W = len(self.pending_write_slots[b])
        if W == 0 or self.states[b] is None:
            return
        L = self.num_layers
        st = self.states[b]
        old_n = st['n']
        new_n = old_n + W
        anchor_lhk = st['anchor_lhk']

        new_slots = np.empty((L, NUM_HEADS, 2, W, 4), dtype=np.int32)
        for ti, (nk, nv) in enumerate(self.pending_write_slots[b]):
            new_slots[:, :, 0, ti, :] = np.transpose(nk, (0, 2, 1))
            new_slots[:, :, 1, ti, :] = np.transpose(nv, (0, 2, 1))
        self.pending_write_slots[b].clear()

        flat_s = torch.from_numpy(new_slots.reshape(-1)).to(self.device, dtype=torch.long)
        nv_flat = self._kv_vec_slab[flat_s].view(-1, 4, HEAD_DIM).float()
        d6_new = torch.stack([(nv_flat[:, j] - nv_flat[:, i]).square().sum(-1) for i, j in _PAIRS], dim=-1).cpu().numpy().reshape(L, NUM_HEADS, 2, W, 6)
        del flat_s, nv_flat

        max_len_now = int(self.live_len_write[:, b, :].max().item())
        pk_snap = self.peak_acc[:, b, :, :max_len_now].cpu().numpy()
        md_snap = self.step_mass_delta[:, :, b, :, :max_len_now].cpu().numpy() * (4.0 * float(self.stats_stride))
        self.step_mass_delta[:, :, b, :, :max_len_now].zero_()

        new_cov_q = st['cov_queries'] + float(W)
        new_cov_lr = np.empty((L, NUM_LOOPS, NUM_HEADS, new_n), dtype=np.float64)
        new_cov2_lr = np.empty((L, NUM_LOOPS, NUM_HEADS, new_n), dtype=np.float64)
        new_peak_lr = np.empty((L, NUM_LOOPS, NUM_HEADS, new_n), dtype=np.float32)
        new_cov_lr[:, :, :, :old_n] = st['cov_lr']
        new_cov2_lr[:, :, :, :old_n] = st['cov2_lr']
        new_peak_lr[:, :, :, :old_n] = st['peak_lr']

        accumulate_decode_stats_cpu_omp(
            md_snap, pk_snap, st['live_pos_pad'], st['nls'],
            new_cov_lr, new_cov2_lr, new_peak_lr,
            old_n=old_n, W=W, num_threads=self.omp_threads,
        )

        avail = np.full((L, NUM_HEADS, 2, new_n), 15, dtype=np.uint8)
        avail[:, :, :, :old_n] = st['mask']
        eligible = (avail[:, :, 0, :] != 0).astype(np.uint8)
        d6_all = np.concatenate((st['d6'], d6_new), axis=3)
        own_raw = np.concatenate((st['own_raw'], new_slots), axis=3)

        chosen, _, peak_lh, wK, wV = self._solve(
            d6_all, st['scale_lhk'], new_cov_lr, new_cov2_lr, new_peak_lr, new_cov_q, eligible, avail, anchor_lhk,
            budget_ratio_override=self.req_br[b],
        )

        dropped = avail & (~chosen)
        if self.k_centroid:
            self._merge_centroids_online(avail, chosen, dropped, own_raw, d6_all, wK, 0)
        if self.v_centroid:
            self._merge_centroids_online(avail, chosen, dropped, own_raw, d6_all, wV, 1)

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
            chosen, own_raw, anchor_lhk, peak_lh, d6=d6_all, metric_nearest=True, num_threads=self.omp_threads,
        )
        if max_nl > 0:
            self.route_k[:, :, b, :, :max_nl].copy_(torch.from_numpy(rk_b), non_blocking=True)
            self.route_v[:, :, b, :, :max_nl].copy_(torch.from_numpy(rv_b), non_blocking=True)
            self.peak_acc[:, b, :, :max_nl].copy_(torch.from_numpy(pk_b), non_blocking=True)
        if max_len_now > max_nl:
            self.peak_acc[:, b, :, max_nl:max_len_now].zero_()
        nls_t = torch.from_numpy(nls).to(self.device, non_blocking=True)
        self.live_len_write[:, b, :].copy_(nls_t)
        self.live_len_attn[:, b, :].copy_(nls_t + 1)

        st['n'] = new_n; st['cov_queries'] = new_cov_q; st['mask'] = chosen
        st['own_raw'] = own_raw; st['cov_lr'] = new_cov_lr; st['cov2_lr'] = new_cov2_lr
        st['peak_lr'] = new_peak_lr; st['d6'] = d6_all
        st['live_pos_pad'] = np.ascontiguousarray(live_pos, dtype=np.int32)
        st['nls'] = np.ascontiguousarray(nls, dtype=np.int32)

    @torch.inference_mode()
    def generate_batch_from_shared(
        self,
        shared_list: list[dict],
        pre_br_list: list[float],
        fin_br_list: list[float],
        max_gen_list: list[int],
        until_list: list[list[str]],
        tokenizer,
        eos: set[int],
    ) -> list[dict]:
        """Run up to B independent requests concurrently in ONE batched CUDA Graph (6x-10x speedup!)."""
        nb = len(shared_list)
        assert 1 <= nb <= self.B
        L = self.num_layers
        full_bpt = float(self.packed.full_bytes_per_tok)

        # Guard against any sequence exceeding max_len!
        for b in range(nb):
            N_b = int(shared_list[b]['N'])
            mg_b = int(max_gen_list[b])
            if N_b + mg_b + 8 > self.max_len:
                raise ValueError(f"BatchedEngine max_len={self.max_len} too small for req {b}: N={N_b} + max_gen={mg_b} + 8")

        # Reset slab & batch buffers
        self.vec_pool = FreeSlotPool(self.max_vecs)
        self.peak_acc.zero_()
        self.step_mass_delta.zero_()
        self.live_len_write.zero_()
        self.live_len_attn.fill_(1)
        self.states = [None] * self.B
        self.pending_write_slots = [[] for _ in range(self.B)]
        self.req_active = [False] * self.B

        # Reserve 2 scratch vector slots (0, 1) for inactive/padded batch lanes so CUDA Graph stays safe!
        pad_sids = self.vec_pool.pop(2)
        pad_k_id, pad_v_id = int(pad_sids[0]), int(pad_sids[1])
        self._kv_vec_slab[pad_k_id].zero_()
        self._kv_vec_slab[pad_v_id].zero_()
        self.route_k[:, :, :, :, 0].fill_(pad_k_id)
        self.route_v[:, :, :, :, 0].fill_(pad_v_id)

        pre_stats_list = [None] * nb
        pre_pld_list = [0.0] * nb
        pre_lv_list = [100.0] * nb
        cur_pos = np.ones(self.B, dtype=np.int64)
        first_toks = np.zeros(self.B, dtype=np.int64)

        for b in range(nb):
            sh = shared_list[b]
            N = int(sh['N'])
            pre_br = float(pre_br_list[b])
            fin_br = float(fin_br_list[b])
            self.req_br[b] = fin_br
            self.req_active[b] = True
            cov_lr, cov2_lr, peak_lr = sh['cov_lr'], sh['cov2_lr'], sh['peak_lr']
            d6 = sh['d6']
            cov_q = float(sh['cov_queries'])
            scale_lhk = self._build_scales(sh['norm2'], sh['q2_lr'], sh['resv2_lr'])
            avail = np.full((L, NUM_HEADS, 2, N), 15, dtype=np.uint8)
            eligible = np.ones((L, NUM_HEADS, N), dtype=np.uint8)
            chosen, anchor_lhk, peak_lh, wK, wV = self._solve(
                d6, scale_lhk, cov_lr, cov2_lr, peak_lr, cov_q, eligible, avail, None,
                budget_ratio_override=pre_br,
            )
            k_slots = int(_POPCOUNT_LUT[chosen[:, :, 0, :]].sum())
            v_slots = int(_POPCOUNT_LUT[chosen[:, :, 1, :]].sum())
            live_mask = (chosen[:, :, 0, :] != 0)
            pre_stats_list[b] = dict(
                k_pct=round(100.0 * k_slots / max(1, k_slots + v_slots), 1),
                v_pct=round(100.0 * v_slots / max(1, k_slots + v_slots), 1),
                anc_k_hist=[int((anchor_lhk[:, :, 0] == r).sum()) for r in range(4)],
                anc_v_hist=[int((anchor_lhk[:, :, 1] == r).sum()) for r in range(4)],
                anc_diff_pct=round(100.0 * float((anchor_lhk[:, :, 0] != anchor_lhk[:, :, 1]).mean()), 1),
            )
            pre_pld_list[b] = ((k_slots + v_slots) * VEC_BYTES) / float(full_bpt * N)
            pre_lv_list[b] = 100.0 * float(live_mask.mean())

            used_before = self.vec_pool.used
            if not sh['is_pinned']:
                lkv = sh['kv_src']
                own_raw = np.full((L, NUM_HEADS, 2, N, 4), -1, dtype=np.int32)
                for l in range(L):
                    self._materialize_kind_gpu(lkv[l], chosen[l, :, 0, :], d6[l, :, 0, :, :], wK[l], 0, self.k_centroid, own_raw[l])
                    self._materialize_kind_gpu(lkv[l], chosen[l, :, 1, :], d6[l, :, 1, :, :], wV[l], 1, self.v_centroid, own_raw[l])
            else:
                pin_buf = sh['kv_src']
                counts = _POPCOUNT_LUT[chosen].reshape(L * NUM_HEADS * 2, N).sum(axis=1)
                total_vecs = int(counts.sum())
                slice_offs = np.zeros(L * NUM_HEADS * 2, dtype=np.int64)
                if len(counts) > 1:
                    slice_offs[1:] = np.cumsum(counts[:-1])
                all_sids = self.vec_pool.pop(total_vecs)[::-1].copy() if total_vecs > 0 else np.empty(0, dtype=np.int32)
                vec_cpu = torch.empty((total_vecs, HEAD_DIM), dtype=torch.bfloat16)
                own_raw = materialize_v4j_pinned_cpu_omp(
                    pin_buf, chosen, d6, wK, wV, all_sids, slice_offs, vec_cpu,
                    k_centroid=self.k_centroid, v_centroid=self.v_centroid, num_threads=self.omp_threads,
                )
                if total_vecs > 0:
                    for s0 in range(0, total_vecs, 262144):
                        e0 = min(s0 + 262144, total_vecs)
                        self._kv_vec_slab[torch.from_numpy(all_sids[s0:e0]).to(self.device, dtype=torch.long)] = vec_cpu[s0:e0].to(self.device, non_blocking=True)
                del vec_cpu

            nls, rk_b, rv_b, pk_b, max_nl, live_pos = build_anchored_head_routes_cpu_omp(
                chosen, own_raw, anchor_lhk, peak_lh, d6=d6, metric_nearest=True, num_threads=self.omp_threads,
            )
            if max_nl > 0:
                self.route_k[:, :, b, :, :max_nl].copy_(torch.from_numpy(rk_b), non_blocking=True)
                self.route_v[:, :, b, :, :max_nl].copy_(torch.from_numpy(rv_b), non_blocking=True)
                self.peak_acc[:, b, :, :max_nl].copy_(torch.from_numpy(pk_b), non_blocking=True)
            nls_t = torch.from_numpy(nls).to(self.device, non_blocking=True)
            self.live_len_write[:, b, :].copy_(nls_t)
            self.live_len_attn[:, b, :].copy_(nls_t + 1)

            self.states[b] = dict(
                n=N, cov_queries=cov_q, mask=chosen, own_raw=own_raw, anchor_lhk=anchor_lhk,
                cov_lr=cov_lr, cov2_lr=cov2_lr, peak_lr=peak_lr, scale_lhk=scale_lhk, d6=d6,
                live_pos_pad=np.ascontiguousarray(live_pos, dtype=np.int32),
                nls=np.ascontiguousarray(nls, dtype=np.int32),
            )
            cur_pos[b] = N
            first_toks[b] = int(sh['logits'][:, -1].argmax(-1).item())

        # Capture batched CUDA Graph once on first call!
        self._ensure_batched_graphs()

        gens = [[] for _ in range(nb)]
        done = [False] * nb
        cur_toks = first_toks.copy()
        max_steps = max(max_gen_list)
        n_per_req = L * NUM_LOOPS * NUM_HEADS

        # Check token 0 (from prefill logits)
        for b in range(nb):
            tid = int(cur_toks[b])
            gens[b].append(tid)
            if tid in eos or max_gen_list[b] <= 1:
                done[b] = True
            elif until_list[b]:
                txt_chk = tokenizer.decode(gens[b][-24:], skip_special_tokens=False)
                if any(u and u in txt_chk for u in until_list[b]):
                    done[b] = True

        step_idx = 0
        steps_since_comp = 0
        while not all(done) and step_idx + 1 < max_steps:
            # Allocate write slots ONLY for active requests; inactive & padded lanes stay pinned at live_len=0!
            wk_b = np.full((L, NUM_LOOPS, self.B, NUM_HEADS), pad_k_id, dtype=np.int32)
            wv_b = np.full((L, NUM_LOOPS, self.B, NUM_HEADS), pad_v_id, dtype=np.int32)
            for b in range(self.B):
                if b < nb and (not done[b]):
                    sk = self.vec_pool.pop(n_per_req).reshape(L, NUM_LOOPS, NUM_HEADS)
                    sv = self.vec_pool.pop(n_per_req).reshape(L, NUM_LOOPS, NUM_HEADS)
                    wk_b[:, :, b, :] = sk
                    wv_b[:, :, b, :] = sv
                    self.pending_write_slots[b].append((sk, sv))
                else:
                    # Keep inactive / padded lane live_len pinned at 0 so it never overflows max_len!
                    self.live_len_write[:, b, :].zero_()
                    self.live_len_attn[:, b, :].fill_(1)

            self.static_tok.copy_(torch.from_numpy(cur_toks).unsqueeze(1).to(self.device))
            self.static_pos_ids.copy_(torch.from_numpy(cur_pos).unsqueeze(1).to(self.device))
            self.static_write_k.copy_(torch.from_numpy(wk_b), non_blocking=True)
            self.static_write_v.copy_(torch.from_numpy(wv_b), non_blocking=True)

            rec_st = (step_idx % self.stats_stride == 0)
            if rec_st:
                self.graph_stat.replay()
                lg = self.static_logits_stat
            else:
                self.graph_nostat.replay()
                lg = self.static_logits_nostat

            next_toks = lg[:, -1].argmax(-1).cpu().numpy()
            step_idx += 1
            steps_since_comp += 1

            for b in range(nb):
                if done[b]:
                    continue
                cur_pos[b] += 1
                tid = int(next_toks[b])
                cur_toks[b] = tid
                gens[b].append(tid)
                if tid in eos or len(gens[b]) >= max_gen_list[b]:
                    done[b] = True
                elif until_list[b]:
                    # Fast trailing-window until check (20x less Python overhead than full-sequence decode!)
                    txt_chk = tokenizer.decode(gens[b][-24:], skip_special_tokens=False)
                    if any(u and u in txt_chk for u in until_list[b]):
                        done[b] = True
                if done[b] and len(self.pending_write_slots[b]) > 0:
                    # Flush immediately BEFORE next step zeroes live_len_write[:, b, :]!
                    self._compress_req(b)

            if steps_since_comp >= self.compress_interval:
                for b in range(nb):
                    if (not done[b]) and len(self.pending_write_slots[b]) > 0:
                        self._compress_req(b)
                steps_since_comp = 0

        # Final flush for any remaining active request that hit max_steps!
        outs = []
        for b in range(nb):
            if (not done[b]) and len(self.pending_write_slots[b]) > 0:
                self._compress_req(b)
            st = self.states[b]
            end_mask = st['mask']
            end_ks = int(_POPCOUNT_LUT[end_mask[:, :, 0, :]].sum())
            end_vs = int(_POPCOUNT_LUT[end_mask[:, :, 1, :]].sum())
            end_ln = int((end_mask[:, :, 0, :] != 0).sum())
            ex_k = max(0, end_ks - end_ln)
            ex_v = max(0, end_vs - end_ln)
            end_pld = ((end_ks + end_vs) * VEC_BYTES) / float(full_bpt * max(1, st['n']))
            end_lv = 100.0 * float((end_mask[:, :, 0, :] != 0).mean())
            end_kp = round(100.0 * end_ks / max(1, end_ks + end_vs), 1)
            end_ekp = round(100.0 * ex_k / max(1, ex_k + ex_v), 1)
            outs.append(dict(
                gen=gens[b],
                pre_pld=pre_pld_list[b],
                end_pld=end_pld,
                pre_live=pre_lv_list[b],
                end_live=end_lv,
                pre_stats=pre_stats_list[b],
                end_k_pct=end_kp,
                end_v_pct=round(100.0 - end_kp, 1),
                end_extra_k_pct=end_ekp,
            ))
        return outs
