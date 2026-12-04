"""Unified First-Principles Asymmetric K-V Engine (Head-A2KV v4 Prototype).

ZERO benchmark-specific branches, ZERO `if N >= 1024`, ZERO `if br < 0.30`, ZERO `{2,3}` range restriction!
Derived directly from the first-order perturbation of Attention O = sum_t alpha_t V_t:
  - Value (linear):   w^(V) = alpha_t,           s_V = 1 / E[||V||^2],            Voronoi Weighted Centroid V
  - Key (nonlinear):  w^(K) = alpha_t(1-alpha_t), s_K = (E[||V-O||^2]/E[||V||^2]) * E[||q||^2]/d^2 (or k_scale/E[||K||^2]),
                      strictly On-Manifold Medoid K (NEVER averaged -> preserves RoPE sharpness!)
  - Unrestricted per-head independent coherent anchors: a_K, a_V in {0, 1, ..., R-1}
  - Unified continuous token retention (adaptive_tau) + Global Convex-Hull Marginal-Gain Solver.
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
from a2kv_centroid_ops import (
    build_anchored_head_routes_cpu_omp,
    compute_6pair_abs_head_cpu_omp,
    head_a1_roots_sink_cpu_omp,
)
from a2kv_cpu_ops import get_pinned_kv_buffers
from a2kv_engine import FreeSlotPool, _apply_rope
from a2kv_head_cuda_ops import (
    cuda_bf16_head_append_route,
    cuda_bf16_head_decode_attn,
    cuda_splice_pending_head_routes,
)
from a2kv_head_v2_engine import _compute_6pair_abs_gpu
from a2kv_kernels import DecodeWorkspace

HERE = Path(__file__).resolve().parent
_V4_CPP = HERE / 'a2kv_v4_ops.cpp'
_V4_SO = HERE / 'liba2kv_v4_ops.so'
_V4_LIB = None

_PAIRS = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
_POPCOUNT_LUT = np.array([bin(i).count('1') for i in range(16)], dtype=np.int32)
VEC_BYTES = HEAD_DIM * 2


def _load_v4_lib():
    global _V4_LIB
    if _V4_LIB is not None:
        return _V4_LIB
    if (not _V4_SO.exists()) or (_V4_CPP.stat().st_mtime > _V4_SO.stat().st_mtime):
        cmd = [
            'g++', '-O3', '-march=native', '-fopenmp', '-shared', '-fPIC',
            '-o', str(_V4_SO), str(_V4_CPP),
        ]
        subprocess.run(cmd, check=True)
    lib = ctypes.CDLL(str(_V4_SO))
    c_fp = ctypes.POINTER(ctypes.c_float)
    c_u8 = ctypes.POINTER(ctypes.c_uint8)
    c_u16 = ctypes.POINTER(ctypes.c_uint16)
    c_i32 = ctypes.POINTER(ctypes.c_int32)
    c_i64 = ctypes.POINTER(ctypes.c_int64)

    lib.select_anchors_v4_omp.argtypes = [
        c_fp, c_fp, c_fp,
        ctypes.c_int, ctypes.c_int, ctypes.c_int64,
        ctypes.c_int, ctypes.c_int, c_u8, ctypes.c_int,
    ]
    lib.select_anchors_v4_omp.restype = None

    lib.solve_v4_independent_omp.argtypes = [
        c_fp, c_fp, c_fp, c_fp, c_u8, c_u8, c_u8,
        ctypes.c_int, ctypes.c_int, ctypes.c_int64,
        ctypes.c_int64, ctypes.c_int, ctypes.c_int,
        c_u8, ctypes.c_int,
    ]
    lib.solve_v4_independent_omp.restype = ctypes.c_int

    lib.solve_v4_vnest_omp.argtypes = [
        c_fp, c_fp, c_fp, c_fp, c_u8, c_u8, c_u8,
        ctypes.c_int, ctypes.c_int, ctypes.c_int64,
        ctypes.c_int64, ctypes.c_int, ctypes.c_int,
        c_u8, ctypes.c_int,
    ]
    lib.solve_v4_vnest_omp.restype = ctypes.c_int

    lib.materialize_v4_pinned_omp.argtypes = [
        c_u16, c_u8, c_fp, c_fp, c_i32, c_i64,
        ctypes.c_int, c_u16, c_i32,
        ctypes.c_int, ctypes.c_int, ctypes.c_int64, ctypes.c_int64, ctypes.c_int,
    ]
    lib.materialize_v4_pinned_omp.restype = None

    _V4_LIB = lib
    return lib


def select_anchors_v4_cpu_omp(
    d6: np.ndarray, wK: np.ndarray, wV: np.ndarray,
    restrict_23: bool = False, l0_dual: bool = False, num_threads: int = 8,
) -> np.ndarray:
    lib = _load_v4_lib()
    d6_c = np.ascontiguousarray(d6, dtype=np.float32)
    wK_c = np.ascontiguousarray(wK, dtype=np.float32)
    wV_c = np.ascontiguousarray(wV, dtype=np.float32)
    L, H, _, N, _ = d6_c.shape
    out = np.empty((L, H, 2), dtype=np.uint8)
    lib.select_anchors_v4_omp(
        d6_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        wK_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        wV_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        L, H, N, int(restrict_23), int(l0_dual),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        int(num_threads),
    )
    return out


def solve_v4_cpu_omp(
    d6: np.ndarray, scale_lhk: np.ndarray, wK: np.ndarray, wV: np.ndarray,
    avail: np.ndarray, roots_lh: np.ndarray, anchor_lhk: np.ndarray,
    total_budget_vecs: int, l0_dual: bool = False, v_centroid: bool = True,
    vnest: bool = False, num_threads: int = 8,
) -> np.ndarray:
    lib = _load_v4_lib()
    d6_c = np.ascontiguousarray(d6, dtype=np.float32)
    sc_c = np.ascontiguousarray(scale_lhk, dtype=np.float32)
    wK_c = np.ascontiguousarray(wK, dtype=np.float32)
    wV_c = np.ascontiguousarray(wV, dtype=np.float32)
    av_c = np.ascontiguousarray(avail, dtype=np.uint8)
    rt_c = np.ascontiguousarray(roots_lh, dtype=np.uint8)
    an_c = np.ascontiguousarray(anchor_lhk, dtype=np.uint8)
    L, H, _, N, _ = d6_c.shape
    out = np.empty((L, H, 2, N), dtype=np.uint8)
    fn = lib.solve_v4_vnest_omp if vnest else lib.solve_v4_independent_omp
    fn(
        d6_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        sc_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        wK_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        wV_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        av_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        rt_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        an_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        L, H, N, int(total_budget_vecs), int(l0_dual), int(v_centroid),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        int(num_threads),
    )
    return out


def materialize_v4_pinned_cpu_omp(
    pin_buf: torch.Tensor, chosen: np.ndarray, d6: np.ndarray, wV: np.ndarray,
    slot_ids: np.ndarray, slice_offs: np.ndarray, vec_out: torch.Tensor,
    v_centroid: bool = True, num_threads: int = 8,
) -> np.ndarray:
    lib = _load_v4_lib()
    L, _, _, H, N_stride, _ = pin_buf.shape
    ch_c = np.ascontiguousarray(chosen, dtype=np.uint8)
    d6_c = np.ascontiguousarray(d6, dtype=np.float32)
    wV_c = np.ascontiguousarray(wV, dtype=np.float32)
    sids_c = np.ascontiguousarray(slot_ids, dtype=np.int32)
    offs_c = np.ascontiguousarray(slice_offs, dtype=np.int64)
    N = ch_c.shape[3]
    own_raw = np.full((L, H, 2, N, 4), -1, dtype=np.int32)
    lib.materialize_v4_pinned_omp(
        ctypes.cast(pin_buf.data_ptr(), ctypes.POINTER(ctypes.c_uint16)),
        ch_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        d6_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        wV_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        sids_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        offs_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        int(v_centroid),
        ctypes.cast(vec_out.data_ptr(), ctypes.POINTER(ctypes.c_uint16)),
        own_raw.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        L, H, N, N_stride, int(num_threads),
    )
    return own_raw


@torch.inference_mode()
def extract_shared_v4_prefill(
    packed: PackedOuroBackbone,
    input_ids: torch.Tensor,
    obs_window: int = 128,
    omp_threads: int = 8,
    pinned_threshold: int = 2048,
) -> dict:
    """Unified prefill extractor (IDENTICAL path for ALL lengths N=20..65536!).

    Computes exact first-order Attention Jacobian statistics over W_obs = min(obs_window, N):
      - cov_lr   : sum_q alpha_{q,t}               (Value linear sensitivity)
      - cov2_lr  : sum_q alpha_{q,t}^2             -> jac_lr = cov_lr - cov2_lr = sum_q alpha*(1-alpha) (Key Jacobian!)
      - peak_lr  : max_q alpha_{q,t}
      - q2_lr    : E_q[||q||^2]                    (exact logit-projection energy)
      - resv2_lr : E_q[sum_t alpha_{q,t}||V_t-O_q||^2] (exact Value residual variance ||V-O||^2!)
    """
    B, N = input_ids.shape
    assert B == 1
    device = packed.lm_head_w.device
    pos_ids = torch.arange(N, device=device).unsqueeze(0)
    hidden = packed.embed_tokens(input_ids)
    cos, sin = packed.rotary_emb(hidden, pos_ids)

    W_obs = min(int(obs_window), N)
    q_pos = torch.arange(N - W_obs, N, device=device)[:, None]
    k_pos = torch.arange(N, device=device)[None, :]
    causal_obs = (k_pos <= q_pos).unsqueeze(0)

    L = int(getattr(packed, 'num_layers', NUM_LAYERS))
    is_pinned = (N >= pinned_threshold)
    cov_lr = np.empty((L, NUM_LOOPS, NUM_HEADS, N), dtype=np.float64)
    cov2_lr = np.empty((L, NUM_LOOPS, NUM_HEADS, N), dtype=np.float64)
    peak_lr = np.empty((L, NUM_LOOPS, NUM_HEADS, N), dtype=np.float32)
    q2_lr = np.empty((L, NUM_LOOPS, NUM_HEADS), dtype=np.float32)
    resv2_lr = np.empty((L, NUM_LOOPS, NUM_HEADS), dtype=np.float32)

    if not is_pinned:
        loop_kv = [[None] * NUM_LOOPS for _ in range(L)]
        for r in range(NUM_LOOPS):
            for l in range(L):
                q, k, v = packed.prefill_qkv(l, hidden)
                q, k = _apply_rope(q, k, cos, sin)
                o = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).contiguous()
                q_obs = q[0, :, -W_obs:, :]  # [H, W, D]
                o_obs = o[0, -W_obs:, :, :].transpose(0, 1).float()  # [H, W, D]
                q2_lr[l, r] = q_obs.float().square().sum(dim=-1).mean(dim=-1).cpu().numpy()
                sc = torch.matmul(q_obs, k[0].transpose(-1, -2)).float() * packed.scaling
                sc.masked_fill_(~causal_obs, float('-inf'))
                p = torch.softmax(sc, dim=-1)  # [H, W, N]
                cov_lr[l, r] = p.sum(dim=1).double().cpu().numpy()
                cov2_lr[l, r] = p.square().sum(dim=1).double().cpu().numpy()
                peak_lr[l, r] = p.amax(dim=1).cpu().numpy()
                # Exact E_q[sum_t alpha_{q,t} ||V_t - O_q||^2] = E_q[sum_t alpha_{q,t} ||V_t||^2 - ||O_q||^2]
                v_n2 = v[0].float().square().sum(dim=-1)  # [H, N]
                ev2 = torch.bmm(p, v_n2.unsqueeze(-1)).squeeze(-1)  # [H, W]
                o_n2 = o_obs.square().sum(dim=-1)  # [H, W]
                resv2_lr[l, r] = (ev2 - o_n2).clamp_min(1e-6).mean(dim=-1).cpu().numpy()
                del q, q_obs, o_obs, sc, p, v_n2, ev2, o_n2
                hidden = packed.prefill_post_attn(l, hidden, o)
                del o
                loop_kv[l][r] = (k[0], v[0])
                del k, v
            fused_rmsnorm(hidden, packed.final_norm_w, packed.eps, out=hidden)
        logits = torch.matmul(hidden[:, -1:, :], packed.lm_head_w.t())
        del hidden, cos, sin
        d6 = np.empty((L, NUM_HEADS, 2, N, 6), dtype=np.float32)
        d6_k_cent = np.empty((L, NUM_HEADS, N, 6), dtype=np.float32)
        norm2 = np.empty((L, NUM_HEADS, 2), dtype=np.float32)
        for l in range(L):
            ks = torch.stack([loop_kv[l][r][0] for r in range(NUM_LOOPS)], dim=1)  # [H, 4, N, D]
            vs = torch.stack([loop_kv[l][r][1] for r in range(NUM_LOOPS)], dim=1)
            x_l = torch.stack([ks, vs], dim=1)
            d6_l, n2_l = _compute_6pair_abs_gpu(x_l)
            d6[l] = d6_l.cpu().numpy()
            norm2[l] = n2_l.cpu().numpy()
            # Softmax shift-invariant centered Key cross-loop distance: ||(K_j - K_i) - E_t[K_j - K_i]||^2
            kf = ks.float()
            kc_list = []
            for i_p, j_p in _PAIRS:
                diff = kf[:, j_p] - kf[:, i_p]  # [H, N, D]
                diff_c = diff - diff.mean(dim=1, keepdim=True)
                kc_list.append(diff_c.square().sum(dim=-1))
            d6_k_cent[l] = torch.stack(kc_list, dim=-1).cpu().numpy()
            del ks, vs, x_l, d6_l, n2_l, kf, kc_list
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
                q_obs = q[0, :, -W_obs:, :]
                o_obs = o[0, -W_obs:, :, :].transpose(0, 1).float()
                q2_lr[l, r] = q_obs.float().square().sum(dim=-1).mean(dim=-1).cpu().numpy()
                sc = torch.matmul(q_obs, k[0].transpose(-1, -2)).float() * packed.scaling
                sc.masked_fill_(~causal_obs, float('-inf'))
                p = torch.softmax(sc, dim=-1)
                cov_lr[l, r] = p.sum(dim=1).double().cpu().numpy()
                cov2_lr[l, r] = p.square().sum(dim=1).double().cpu().numpy()
                peak_lr[l, r] = p.amax(dim=1).cpu().numpy()
                v_n2 = v[0].float().square().sum(dim=-1)
                ev2 = torch.bmm(p, v_n2.unsqueeze(-1)).squeeze(-1)
                o_n2 = o_obs.square().sum(dim=-1)
                resv2_lr[l, r] = (ev2 - o_n2).clamp_min(1e-6).mean(dim=-1).cpu().numpy()
                del q, q_obs, o_obs, sc, p, v_n2, ev2, o_n2
                hidden = packed.prefill_post_attn(l, hidden, o)
                del o
                ev_d2h_done.synchronize()
                del k, v
            fused_rmsnorm(hidden, packed.final_norm_w, packed.eps, out=hidden)
        logits = torch.matmul(hidden[:, -1:, :], packed.lm_head_w.t())
        del hidden, cos, sin
        d6, norm2 = compute_6pair_abs_head_cpu_omp(pin_buf, N, num_threads=omp_threads)
        # Softmax shift-invariant centered Key distance on GPU per layer (~2 ms per layer at 16K!)
        d6_k_cent = np.empty((L, NUM_HEADS, N, 6), dtype=np.float32)
        for l in range(L):
            kf = pin_buf[l, 0, :, :, :N, :].to(device=device, dtype=torch.float32, non_blocking=False)  # [4, H, N, D]
            kc_list = []
            for i_p, j_p in _PAIRS:
                diff = kf[j_p] - kf[i_p]  # [H, N, D]
                diff_c = diff - diff.mean(dim=1, keepdim=True)
                kc_list.append(diff_c.square().sum(dim=-1))
            d6_k_cent[l] = torch.stack(kc_list, dim=-1).cpu().numpy()
            del kf, kc_list
        kv_src = pin_buf

    return dict(
        N=N, cov_queries=float(W_obs), is_pinned=is_pinned, kv_src=kv_src,
        cov_lr=cov_lr, cov2_lr=cov2_lr, peak_lr=peak_lr, q2_lr=q2_lr, resv2_lr=resv2_lr,
        d6=d6, d6_k_cent=d6_k_cent, norm2=norm2, logits=logits,
    )


class HeadA2KVv4UnifiedEngine:
    """Single Unified Zero-Branch Engine for ALL benchmarks, ALL lengths, ALL compression budgets!"""

    def __init__(
        self,
        packed: PackedOuroBackbone,
        max_len: int,
        budget_ratio: float = 0.25,
        k_weight_mode: str = 'jacobian',   # 'jacobian' (alpha*(1-alpha)) or 'mass' (alpha)
        k_scale_mode: str = 'physics',     # 'physics' (resV2/normV2 * q2/d^2), 'q_norm' (q2/d^2), or 'head_norm'
        k_scale: float = 0.5,              # only used for 'head_norm' (or multiplier if != 1.0)
        center_key_diff: bool = False,     # True = Softmax shift-invariant centered Key distance!
        v_centroid: bool = True,           # True = Voronoi Weighted Centroid V vs On-Manifold K
        vnest: bool = False,               # True = enforce mask_K subseteq mask_V
        restrict_23: bool = False,         # False = UNRESTRICTED a_K, a_V in {0,1,2,3}!
        l0_dual: bool = False,             # False = ZERO layer-0 special case!
        adaptive_tau: float | None = 0.99, # Unified continuous token retention!
        peak_beta: float = 0.0,            # Optional unified peak weight boost
        peak_pool_k: int = 1,
        sink_tokens: int = 4,
        recent_frac: float = 0.05,
        recent_min: int = 32,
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
        self.k_weight_mode = k_weight_mode
        self.k_scale_mode = k_scale_mode
        self.k_scale = float(k_scale)
        self.center_key_diff = bool(center_key_diff)
        self.v_centroid = bool(v_centroid)
        self.vnest = bool(vnest)
        self.restrict_23 = bool(restrict_23)
        self.l0_dual = bool(l0_dual)
        self.adaptive_tau = adaptive_tau
        self.peak_beta = float(peak_beta)
        self.peak_pool_k = int(peak_pool_k)
        self.sink_tokens = int(sink_tokens)
        self.recent_frac = float(recent_frac)
        self.recent_min = int(recent_min)
        self.compress_interval = int(compress_interval)
        self.stats_stride = int(stats_stride)
        self.omp_threads = int(omp_threads)

        vecs_per_tok_full = L * NUM_LOOPS * NUM_HEADS * 2
        vecs_budget = int(math.floor(vecs_per_tok_full * max_len * self.budget_ratio))
        extra = int(math.ceil(vecs_per_tok_full * (1.0 - self.budget_ratio) * (compress_interval + 2))) + vecs_per_tok_full * 2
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

    def reset_for_arm(self, **kw):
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
        if self.k_scale_mode == 'physics':
            # Exact first-order Jacobian ratio: (E[||V-O||^2] / E[||V||^2]) * (E[||q||^2] / d^2)
            res_ratio = np.clip(resv2_lr.mean(axis=1) / normV2, 1e-4, 2.0)
            sc[:, :, 0] = self.k_scale * res_ratio * (q2_lr.mean(axis=1) / float(HEAD_DIM * HEAD_DIM))
        elif self.k_scale_mode == 'q_norm':
            sc[:, :, 0] = self.k_scale * (q2_lr.mean(axis=1) / float(HEAD_DIM * HEAD_DIM))
        else:
            sc[:, :, 0] = self.k_scale / normK2
        return np.ascontiguousarray(sc)

    def _build_kv_weights(self, cov_lr: np.ndarray, cov2_lr: np.ndarray, peak_lr: np.ndarray, cov_q: float):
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
            pk_eff = F.max_pool1d(torch.from_numpy(peak_lh), kernel_size=self.peak_pool_k, stride=1, padding=pad).numpy()[..., :N]
            pk_lr_eff = F.max_pool1d(
                torch.from_numpy(peak_lr.reshape(L * 4, H, N)), kernel_size=self.peak_pool_k, stride=1, padding=pad
            ).numpy().reshape(L, 4, H, N)[..., :N]
            pk_eff = np.ascontiguousarray(pk_eff)
        else:
            pk_eff = peak_lh
            pk_lr_eff = peak_lr

        if self.peak_beta > 0.0:
            pk_lhn4 = np.transpose(pk_lr_eff, (0, 2, 3, 1))
            pk_norm = pk_lhn4 / np.maximum(pk_lhn4.sum(axis=2, keepdims=True), 1e-8)
            wV = np.ascontiguousarray(mass_V + self.peak_beta * pk_norm, dtype=np.float32)
            # Scale peak term in wK proportionally to mean Jacobian / mass ratio so K doesn't get dominated by peak!
            jac_ratio = np.clip(mass_K.sum(axis=2, keepdims=True) / np.maximum(mass_V.sum(axis=2, keepdims=True), 1e-8), 0.05, 1.0)
            wK = np.ascontiguousarray(mass_K + (self.peak_beta * jac_ratio) * pk_norm, dtype=np.float32)
        else:
            wV = np.ascontiguousarray(mass_V, dtype=np.float32)
            wK = np.ascontiguousarray(mass_K, dtype=np.float32)
        return wK, wV, pk_eff, peak_lh

    def _solve(self, d6, scale_lhk, cov_lr, cov2_lr, peak_lr, cov_q, eligible, avail, anchor_lhk):
        L, H, _, N, _ = d6.shape
        wK, wV, pk_eff, peak_lh = self._build_kv_weights(cov_lr, cov2_lr, peak_lr, cov_q)
        cov_cum_lh = cov_lr.sum(axis=1) * 0.25
        recent = min(N, max(self.recent_min, math.ceil(self.recent_frac * N)))
        sink_end = min(N, max(0, self.sink_tokens))

        if self.adaptive_tau is None or self.budget_ratio >= 0.95:
            roots = eligible.copy()
        else:
            roots = head_a1_roots_sink_cpu_omp(
                eligible, pk_eff, cov_cum_lh, recent, self.sink_tokens,
                float(self.adaptive_tau), num_threads=self.omp_threads,
            )

        total_budget_vecs = int(math.floor(L * 4 * H * 2 * N * self.budget_ratio))
        l0_mult = 4 if self.l0_dual else 2
        used_root_vecs = int(roots[0].sum()) * l0_mult + int(roots[1:].sum()) * 2
        if used_root_vecs > total_budget_vecs:
            need_drop = (used_root_vecs - total_budget_vecs + 1) // 2
            prot = np.zeros((L, H, N), dtype=bool)
            if sink_end > 0: prot[:, :, :sink_end] = True
            if recent > 0: prot[:, :, N - recent:] = True
            cand = np.flatnonzero(((roots != 0) & (~prot)).ravel())
            if len(cand) >= need_drop:
                sc_c = pk_eff.ravel()[cand]
                roots.ravel()[cand[np.argpartition(sc_c, min(need_drop, len(cand) - 1))[:need_drop]]] = 0
            else:
                roots.ravel()[cand] = 0
                used_root_vecs = int(roots[0].sum()) * l0_mult + int(roots[1:].sum()) * 2
                if used_root_vecs > total_budget_vecs:
                    rem = (used_root_vecs - total_budget_vecs + 1) // 2
                    cand2 = np.flatnonzero((roots != 0).ravel())
                    if len(cand2) > 0:
                        k_d = min(rem, len(cand2))
                        sc2 = pk_eff.ravel()[cand2]
                        roots.ravel()[cand2[np.argpartition(sc2, min(k_d, len(cand2) - 1))[:k_d]]] = 0

        if anchor_lhk is None:
            anchor_lhk = select_anchors_v4_cpu_omp(
                d6, wK, wV, restrict_23=self.restrict_23, l0_dual=self.l0_dual, num_threads=self.omp_threads,
            )

        chosen = solve_v4_cpu_omp(
            d6, scale_lhk, wK, wV, avail, roots, anchor_lhk,
            total_budget_vecs=total_budget_vecs, l0_dual=self.l0_dual,
            v_centroid=self.v_centroid, vnest=self.vnest, num_threads=self.omp_threads,
        )
        return roots, chosen, anchor_lhk, peak_lh, wV

    @torch.inference_mode()
    def load_from_shared_prefill(self, shared: dict) -> torch.Tensor:
        N = shared['N']
        L = self.num_layers
        cov_lr = shared['cov_lr']
        cov2_lr = shared['cov2_lr']
        peak_lr = shared['peak_lr']
        if self.center_key_diff and ('d6_k_cent' in shared):
            d6 = shared['d6'].copy()
            d6[:, :, 0, :, :] = shared['d6_k_cent']
        else:
            d6 = shared['d6']
        cov_q = float(shared['cov_queries'])
        scale_lhk = self._build_scales(shared['norm2'], shared['q2_lr'], shared['resv2_lr'])

        avail = np.full((L, NUM_HEADS, 2, N), 15, dtype=np.uint8)
        eligible = np.ones((L, NUM_HEADS, N), dtype=np.uint8)
        roots, chosen, anchor_lhk, peak_lh, wV = self._solve(
            d6, scale_lhk, cov_lr, cov2_lr, peak_lr, cov_q, eligible, avail, None,
        )

        # Diagnostics: K vs V anchor & slot asymmetry!
        k_slots = int(_POPCOUNT_LUT[chosen[:, :, 0, :]].sum())
        v_slots = int(_POPCOUNT_LUT[chosen[:, :, 1, :]].sum())
        self.last_stats = dict(
            live_pct=round(100.0 * float(roots.mean()), 2),
            k_slots=k_slots, v_slots=v_slots,
            v_over_k=round(v_slots / max(1, k_slots), 3),
            anc_k_hist=[int((anchor_lhk[:, :, 0] == r).sum()) for r in range(4)],
            anc_v_hist=[int((anchor_lhk[:, :, 1] == r).sum()) for r in range(4)],
            anc_diff_pct=round(100.0 * float((anchor_lhk[:, :, 0] != anchor_lhk[:, :, 1]).mean()), 1),
        )

        if not shared['is_pinned']:
            lkv = shared['kv_src']
            own_raw = np.full((L, NUM_HEADS, 2, N, 4), -1, dtype=np.int32)
            # Key (kind=0): ALWAYS exact On-Manifold vector copy!
            for l in range(L):
                for r in range(4):
                    sel = (chosen[l, :, 0, :] & (1 << r)) != 0
                    hs, ts = np.nonzero(sel)
                    if len(hs) == 0:
                        continue
                    sids = self.vec_pool.pop(len(hs))
                    own_raw[l, hs, 0, ts, r] = sids
                    self._kv_vec_slab[torch.from_numpy(sids).to(self.device, dtype=torch.long)] = lkv[l][r][0][
                        torch.from_numpy(hs).to(self.device, dtype=torch.long),
                        torch.from_numpy(ts).to(self.device, dtype=torch.long),
                    ]
            # Value (kind=1): exact Voronoi Weighted Centroid if v_centroid else On-Manifold!
            for l in range(L):
                if not self.v_centroid:
                    for r in range(4):
                        sel = (chosen[l, :, 1, :] & (1 << r)) != 0
                        hs, ts = np.nonzero(sel)
                        if len(hs) == 0: continue
                        sids = self.vec_pool.pop(len(hs))
                        own_raw[l, hs, 1, ts, r] = sids
                        self._kv_vec_slab[torch.from_numpy(sids).to(self.device, dtype=torch.long)] = lkv[l][r][1][
                            torch.from_numpy(hs).to(self.device, dtype=torch.long),
                            torch.from_numpy(ts).to(self.device, dtype=torch.long),
                        ]
                else:
                    # Vectorized Voronoi cluster membership on [H, N] for all 4 loops!
                    mV = chosen[l, :, 1, :]  # [H, N]
                    dV = d6[l, :, 1, :, :]   # [H, N, 6]
                    wVt = wV[l]              # [H, N, 4]
                    # Build owner[H, N, 4] in {0,1,2,3}
                    dmat = np.zeros((NUM_HEADS, N, 4, 4), dtype=np.float32)
                    for pi, (i, j) in enumerate(_PAIRS):
                        dmat[:, :, i, j] = dV[:, :, pi]
                        dmat[:, :, j, i] = dV[:, :, pi]
                    kept_b = np.stack([(mV & (1 << j)) != 0 for j in range(4)], axis=-1)  # [H, N, 4]
                    dmat_m = np.where(kept_b[:, :, None, :], dmat, 1e38)
                    owner = dmat_m.argmin(axis=-1)  # [H, N, 4]
                    v_stack = torch.stack([lkv[l][r][1] for r in range(4)], dim=0)  # [4, H, N, D]
                    for j in range(4):
                        sel = (mV & (1 << j)) != 0
                        hs, ts = np.nonzero(sel)
                        if len(hs) == 0: continue
                        sids = self.vec_pool.pop(len(hs))
                        own_raw[l, hs, 1, ts, j] = sids
                        mem = (owner[hs, ts, :] == j)  # [M, 4] bool
                        wf = np.where(mem, wVt[hs, ts, :], 0.0).astype(np.float32)
                        wsum = wf.sum(axis=-1, keepdims=True)
                        # Fallback to uniform over cluster members if weight sum == 0
                        zero_m = (wsum <= 1e-18)
                        if np.any(zero_m):
                            wf = np.where(zero_m, mem.astype(np.float32), wf)
                            wsum = wf.sum(axis=-1, keepdims=True)
                        wf = wf / np.maximum(wsum, 1e-18)
                        ht = torch.from_numpy(hs).to(self.device, dtype=torch.long)
                        tt = torch.from_numpy(ts).to(self.device, dtype=torch.long)
                        wt_t = torch.from_numpy(wf).to(self.device, dtype=torch.float32)  # [M, 4]
                        # Gather [4, M, D] -> weighted sum [M, D]
                        vs = v_stack[:, ht, tt, :].float()  # [4, M, D]
                        vc = (vs * wt_t.t().unsqueeze(-1)).sum(dim=0).to(torch.bfloat16)
                        self._kv_vec_slab[torch.from_numpy(sids).to(self.device, dtype=torch.long)] = vc
                    del v_stack
        else:
            pin_buf = shared['kv_src']
            counts = _POPCOUNT_LUT[chosen].reshape(L * NUM_HEADS * 2, N).sum(axis=1)
            total_vecs = int(counts.sum())
            slice_offs = np.zeros(L * NUM_HEADS * 2, dtype=np.int64)
            if len(counts) > 1: slice_offs[1:] = np.cumsum(counts[:-1])
            all_sids = self.vec_pool.pop(total_vecs)[::-1].copy() if total_vecs > 0 else np.empty(0, dtype=np.int32)
            vec_cpu = torch.empty((total_vecs, HEAD_DIM), dtype=torch.bfloat16)
            own_raw = materialize_v4_pinned_cpu_omp(
                pin_buf, chosen, d6, wV, all_sids, slice_offs, vec_cpu,
                v_centroid=self.v_centroid, num_threads=self.omp_threads,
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
            live_pos_to_log=[[live_pos[l, h, :int(nls[l, h])].copy() for h in range(NUM_HEADS)] for l in range(L)],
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
        d6_new = torch.stack([(nv4[:, j] - nv4[:, i]).square().sum(-1) for i, j in _PAIRS], dim=-1).cpu().numpy().reshape(L, NUM_HEADS, 2, W, 6)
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

        for l in range(L):
            for h in range(NUM_HEADS):
                lp = old_live[l][h]
                nlo = len(lp)
                if nlo > 0:
                    for r in range(NUM_LOOPS):
                        dm = md_snap[l, r, h, :nlo].astype(np.float64)
                        new_cov_lr[l, r, h, lp] += dm
                        # Estimate sum_q alpha^2 over W steps: avg_alpha * sum_alpha = (dm / W) * dm
                        new_cov2_lr[l, r, h, lp] += np.minimum(dm, (dm * dm) / max(float(W), 1.0))
                        new_peak_lr[l, r, h, lp] = np.maximum(new_peak_lr[l, r, h, lp], pk_snap[l, h, :nlo])
                for r in range(NUM_LOOPS):
                    dm = md_snap[l, r, h, nlo:nlo + W].astype(np.float64)
                    new_cov_lr[l, r, h, old_n:new_n] = dm
                    new_cov2_lr[l, r, h, old_n:new_n] = np.minimum(dm, (dm * dm) / max(float(W), 1.0))
                    new_peak_lr[l, r, h, old_n:new_n] = pk_snap[l, h, nlo:nlo + W]

        avail = np.full((L, NUM_HEADS, 2, new_n), 15, dtype=np.uint8)
        avail[:, :, :, :old_n] = st['mask']
        eligible = (avail[:, :, 0, :] != 0).astype(np.uint8)
        d6_all = np.concatenate((st['d6'], d6_new), axis=3)
        own_raw = np.concatenate((st['own_raw'], new_slots), axis=3)

        roots, chosen, _, peak_lh, wV = self._solve(
            d6_all, st['scale_lhk'], new_cov_lr, new_cov2_lr, new_peak_lr, new_cov_q, eligible, avail, anchor_lhk,
        )

        # Online Voronoi Centroid merge for newly merged Value clusters before freeing dropped slots (100% VECTORIZED!)
        dropped = avail & (~chosen)
        if self.v_centroid:
            avV = avail[:, :, 1, :]
            chV = chosen[:, :, 1, :]
            merges = (chV != 0) & (dropped[:, :, 1, :] != 0)
            if np.any(merges):
                ls, hs, ts = np.nonzero(merges)
                M = len(ls)
                av_m = avV[ls, hs, ts]          # [M]
                ch_m = chV[ls, hs, ts]          # [M]
                os4 = own_raw[ls, hs, 1, ts]    # [M, 4]
                dt = d6_all[ls, hs, 1, ts]      # [M, 6]
                wt = wV[ls, hs, ts]             # [M, 4]
                bits = np.array([1, 2, 4, 8], dtype=np.uint8)[None, :]
                avail_b = ((av_m[:, None] & bits) != 0) & (os4 >= 0)  # [M, 4]
                kept_b = ((ch_m[:, None] & bits) != 0) & (os4 >= 0)   # [M, 4]
                dmat = np.zeros((M, 4, 4), dtype=np.float32)
                for pi, (i_p, j_p) in enumerate(_PAIRS):
                    dmat[:, i_p, j_p] = dt[:, pi]
                    dmat[:, j_p, i_p] = dt[:, pi]
                owner = np.where(kept_b[:, None, :], dmat, 1e38).argmin(axis=-1)  # [M, 4]
                for j in range(4):
                    mem = avail_b & (owner == j)  # [M, 4]
                    sel = kept_b[:, j] & (mem.sum(axis=-1) >= 2)
                    if not np.any(sel):
                        continue
                    idx_s = np.flatnonzero(sel)
                    mem_s = mem[idx_s]
                    os_s = os4[idx_s]  # [Ms, 4]
                    dst_s = os_s[:, j]
                    wf = np.where(mem_s, wt[idx_s] + 1e-8, 0.0).astype(np.float32)
                    wf /= np.maximum(wf.sum(axis=-1, keepdims=True), 1e-18)
                    safe_src = np.where(mem_s, os_s, dst_s[:, None])
                    dst_t = torch.from_numpy(dst_s).to(self.device, dtype=torch.long)
                    src_t = torch.from_numpy(safe_src).to(self.device, dtype=torch.long)
                    w_t = torch.from_numpy(wf).to(self.device, dtype=torch.float32)
                    vs = self._kv_vec_slab[src_t].float()  # [Ms, 4, D]
                    self._kv_vec_slab[dst_t] = (vs * w_t.unsqueeze(-1)).sum(dim=1).to(torch.bfloat16)

        f_list = []
        for r in range(4):
            dm = (dropped & (1 << r)) != 0
            if np.any(dm):
                s = own_raw[..., r][dm]
                s = s[s >= 0]
                if len(s): f_list.append(s)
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
        st['live_pos_to_log'] = [[live_pos[l, h, :int(nls[l, h])].copy() for h in range(NUM_HEADS)] for l in range(L)]
