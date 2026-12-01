"""Pure-GPU End-to-End Compression Solver for PrismKV (Head-A2KV v4-Joint, SP_G10_C64).

ZERO D2H/H2D copy for N <= 32K (Ouro-1.4B) / N <= 16K (Ouro-2.6B)!
ZERO CPU OpenMP bottleneck! ZERO host-device sync inside the exact global Lagrange dual solver!

Wraps native NVIDIA A100 (sm_80) CUDA kernels in `libprismkv_gpu_solver.so`:
  1. `cuda_obs_stats_bf16`                  : Fused BF16 causal softmax + recency-weighted cov/cov2/peak
  2. `cuda_compute_6pair_abs_layer_bf16`    : 1-pass coalesced 128-bit 6-pair L2^2 + norm2
  3. `cuda_select_anchors_v4j`              : Sink-proof shape-normalized unrestricted per-head anchors
  4. `cuda_solve_v4_joint_k0`               : 4-pass IEEE-754 ULP-exact Radix global convex-hull dual solver
  5. `cuda_materialize_and_route_layer_bf16`: Fused On-Manifold K / Voronoi Centroid V -> KV_vec_slab + Route_k/v
"""
import ctypes
import math
import subprocess
from pathlib import Path

import torch
import torch.nn.functional as F

from a2kv_backbone import HEAD_DIM, NUM_HEADS, NUM_LAYERS, NUM_LOOPS, PackedOuroBackbone, fused_rmsnorm
from a2kv_cpu_ops import get_pinned_kv_buffers
from a2kv_engine import _apply_rope

HERE = Path(__file__).resolve().parent
_CU = HERE / 'prismkv_gpu_solver.cu'
_SO = HERE / 'libprismkv_gpu_solver.so'
_LIB = None

_POPCOUNT_T_CACHE = {}


def _get_popcount_lut(device: torch.device) -> torch.Tensor:
    key = str(device)
    if key not in _POPCOUNT_T_CACHE:
        _POPCOUNT_T_CACHE[key] = torch.tensor([bin(i).count('1') for i in range(16)], device=device, dtype=torch.int64)
    return _POPCOUNT_T_CACHE[key]


def _load_gpu_solver_lib():
    global _LIB
    if _LIB is not None:
        return _LIB
    if (not _SO.exists()) or (_CU.stat().st_mtime > _SO.stat().st_mtime):
        nvcc = '/usr/local/cuda-12.4/bin/nvcc'
        if not Path(nvcc).exists():
            nvcc = 'nvcc'
        subprocess.run(
            [nvcc, '-O3', '-arch=sm_80', '--shared', '-Xcompiler', '-fPIC', '-o', str(_SO), str(_CU)],
            check=True,
        )
    lib = ctypes.CDLL(str(_SO))
    vp = ctypes.c_void_p
    lib.launch_obs_stats_bf16.argtypes = [
        vp, vp, vp, vp, vp, vp, vp,
        ctypes.c_float, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, vp,
    ]
    lib.launch_obs_stats_bf16.restype = None

    lib.launch_compute_6pair_abs_layer_bf16.argtypes = [
        vp, vp, vp, vp, vp, vp,
        ctypes.c_int, ctypes.c_int64, ctypes.c_int, ctypes.c_int, vp,
    ]
    lib.launch_compute_6pair_abs_layer_bf16.restype = None

    lib.launch_select_anchors_v4j_cuda.argtypes = [
        vp, vp, vp,
        ctypes.c_int, ctypes.c_int, ctypes.c_int64, ctypes.c_int64, ctypes.c_int,
        vp, vp,
    ]
    lib.launch_select_anchors_v4j_cuda.restype = None

    lib.launch_solve_v4_joint_k0_cuda.argtypes = [
        vp, vp, vp, vp, vp, vp, vp, vp,
        ctypes.c_int, ctypes.c_int, ctypes.c_int64, ctypes.c_int64,
        ctypes.c_int64, ctypes.c_int64,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        vp, vp, vp, vp, vp, vp, vp,
    ]
    lib.launch_solve_v4_joint_k0_cuda.restype = None

    lib.launch_materialize_and_route_layer_bf16.argtypes = [
        vp, vp, vp, vp, vp, vp, vp, vp,
        vp, vp, vp, vp, vp, vp, vp, vp,
        ctypes.c_int64, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int64, ctypes.c_int64,
        vp, vp, vp, vp, vp, vp,
    ]
    lib.launch_materialize_and_route_layer_bf16.restype = None

    _LIB = lib
    return lib


def cuda_obs_stats_bf16(
    sc_bf16: torch.Tensor,         # [H, C, N] bf16 contiguous
    lse_buf: torch.Tensor,         # [H, C] fp32 contiguous
    omega_all: torch.Tensor | None,# [C] fp32 contiguous or None
    omega_pk: torch.Tensor | None, # [C] fp32 contiguous or None
    cov_acc: torch.Tensor,         # [H, N] fp64 contiguous
    cov2_acc: torch.Tensor,        # [H, N] fp64 contiguous
    peak_acc: torch.Tensor,        # [H, N] fp32 contiguous
    scaling: float,
    qs: int,
    first_chunk: bool = False,
):
    H, C, N = sc_bf16.shape
    assert C <= 512, f'CHUNK_Q must be <= 512, got {C}'
    lib = _load_gpu_solver_lib()
    stream = torch.cuda.current_stream(sc_bf16.device).cuda_stream
    lib.launch_obs_stats_bf16(
        sc_bf16.data_ptr(),
        lse_buf.data_ptr(),
        omega_all.data_ptr() if omega_all is not None else 0,
        omega_pk.data_ptr() if omega_pk is not None else 0,
        cov_acc.data_ptr(),
        cov2_acc.data_ptr(),
        peak_acc.data_ptr(),
        float(scaling), int(qs), int(H), int(C), int(N), int(first_chunk), stream,
    )


def cuda_compute_6pair_abs_layer_bf16(
    xs: list[torch.Tensor],        # 4 tensors [H, N, 128] bf16 contiguous
    d6_out: torch.Tensor,          # [H, 2, N, 6] (num_kinds=2) or [H, N, 6] (num_kinds=1) fp32 contiguous
    norm2_acc: torch.Tensor,       # [H, 2] or [H] fp64 contiguous (zeroed)
    kind: int = 0,
    num_kinds: int = 1,
):
    H, N, D = xs[0].shape
    assert D == 128 and len(xs) == 4
    assert d6_out.is_contiguous() and norm2_acc.is_contiguous()
    lib = _load_gpu_solver_lib()
    stream = torch.cuda.current_stream(xs[0].device).cuda_stream
    lib.launch_compute_6pair_abs_layer_bf16(
        xs[0].data_ptr(), xs[1].data_ptr(), xs[2].data_ptr(), xs[3].data_ptr(),
        d6_out.data_ptr(), norm2_acc.data_ptr(),
        int(H), int(N), int(kind), int(num_kinds), stream,
    )


def cuda_select_anchors_v4j(
    d6: torch.Tensor,              # [L, H, 2, N, 6] fp32 contiguous
    wK: torch.Tensor,              # [L, H, N, 4] fp32 contiguous
    wV: torch.Tensor,              # [L, H, N, 4] fp32 contiguous
    sink_end: int = 4,
    restrict_23: bool = False,
) -> torch.Tensor:
    L, H, _, N, _ = d6.shape
    if N > sink_end + 4:
        t_start = int(sink_end)
        wK_anc = wK.clone()
        wV_anc = wV.clone()
        wK_ns = wK[:, :, t_start:, :]
        wV_ns = wV[:, :, t_start:, :]
        wK_anc[:, :, t_start:, :] = wK_ns / wK_ns.sum(dim=2, keepdim=True).clamp_min(1e-8)
        wV_anc[:, :, t_start:, :] = wV_ns / wV_ns.sum(dim=2, keepdim=True).clamp_min(1e-8)
    else:
        t_start = 0
        wK_anc, wV_anc = wK, wV
    out_anc = torch.empty((L, H, 2), device=d6.device, dtype=torch.uint8)
    lib = _load_gpu_solver_lib()
    stream = torch.cuda.current_stream(d6.device).cuda_stream
    lib.launch_select_anchors_v4j_cuda(
        d6.data_ptr(), wK_anc.data_ptr(), wV_anc.data_ptr(),
        int(L), int(H), int(N), int(t_start), int(restrict_23),
        out_anc.data_ptr(), stream,
    )
    return out_anc


class PrismKVGPUSolverWorkspace:
    """Reusable GPU workspace for zero-allocation solve_v4_joint_k0_cuda calls."""

    def __init__(self, max_M: int, device: torch.device):
        self.max_M = int(max_M)
        self.device = device
        self.hull_base = torch.empty((self.max_M,), device=device, dtype=torch.uint16)
        self.hull_u = torch.empty((7, self.max_M), device=device, dtype=torch.uint32)
        self.hull_meta = torch.empty((7, self.max_M), device=device, dtype=torch.uint16)
        self.g_hist = torch.zeros((256,), device=device, dtype=torch.int64)
        self.d_state = torch.zeros((8,), device=device, dtype=torch.int64)

    def ensure(self, M: int):
        if M > self.max_M:
            self.max_M = int(M)
            self.hull_base = torch.empty((self.max_M,), device=self.device, dtype=torch.uint16)
            self.hull_u = torch.empty((7, self.max_M), device=self.device, dtype=torch.uint32)
            self.hull_meta = torch.empty((7, self.max_M), device=self.device, dtype=torch.uint16)


def cuda_solve_v4_joint_k0(
    d6: torch.Tensor,              # [L, H, 2, N, 6] fp32
    scale_lhk: torch.Tensor,       # [L, H, 2] fp32
    wK: torch.Tensor,              # [L, H, N, 4] fp32
    wV: torch.Tensor,              # [L, H, N, 4] fp32
    evict_cost: torch.Tensor,      # [L, H, N] fp32
    anchor_lhk: torch.Tensor,      # [L, H, 2] uint8
    total_budget_vecs: int,
    sink_end: int = 4,
    recent_start: int = 0,
    avail: torch.Tensor | None = None,
    eligible: torch.Tensor | None = None,
    k_centroid: bool = False,
    v_centroid: bool = True,
    allow_evict: bool = True,
    evict_additive: int = 3,
    ws: PrismKVGPUSolverWorkspace | None = None,
) -> torch.Tensor:
    L, H, _, N, _ = d6.shape
    M = L * H * N
    device = d6.device
    if ws is None:
        ws = PrismKVGPUSolverWorkspace(M, device)
    else:
        ws.ensure(M)
    out_mask = torch.empty((L, H, 2, N), device=device, dtype=torch.uint8)
    lib = _load_gpu_solver_lib()
    stream = torch.cuda.current_stream(device).cuda_stream
    lib.launch_solve_v4_joint_k0_cuda(
        d6.data_ptr(),
        scale_lhk.data_ptr(),
        wK.data_ptr(),
        wV.data_ptr(),
        evict_cost.data_ptr(),
        avail.data_ptr() if avail is not None else 0,
        eligible.data_ptr() if eligible is not None else 0,
        anchor_lhk.data_ptr(),
        int(L), int(H), int(N), int(total_budget_vecs),
        int(sink_end), int(recent_start),
        int(k_centroid), int(v_centroid), int(allow_evict), int(evict_additive),
        ws.hull_base.data_ptr(),
        ws.hull_u.data_ptr(),
        ws.hull_meta.data_ptr(),
        ws.g_hist.data_ptr(),
        ws.d_state.data_ptr(),
        out_mask.data_ptr(),
        stream,
    )
    return out_mask


def build_weights_and_evict_gpu(
    cov_lr: torch.Tensor,          # [L, 4, H, N] fp64
    cov2_lr: torch.Tensor,         # [L, 4, H, N] fp64
    peak_lr: torch.Tensor,         # [L, 4, H, N] fp32
    cov_q: float,
    k_weight_mode: str = 'mass',
    peak_beta: float = 0.15,
    peak_pool_k: int = 15,
    sink_tokens: int = 4,
    evict_c: float = 0.0,
    evict_c2: float = 2.0,
    evict_pk_support_gamma: float = 1.0,
    evict_pk_c: float = 64.0,
    loop_depth_gamma: float = 0.0,
):
    L, R, H, N = cov_lr.shape
    inv_q = 1.0 / max(float(cov_q), 1.0)
    mass_V = (cov_lr * inv_q).to(torch.float32).permute(0, 2, 3, 1).contiguous()  # [L, H, N, 4]
    if k_weight_mode == 'jacobian':
        jac_lr = torch.maximum(cov_lr - cov2_lr, 1e-8 * cov_lr)
        mass_K = (jac_lr * inv_q).to(torch.float32).permute(0, 2, 3, 1).contiguous()
    else:
        mass_K = mass_V

    peak_lh = peak_lr.amax(dim=1).contiguous()  # [L, H, N]
    sink_end = min(N, max(0, int(sink_tokens)))
    if peak_pool_k > 1 and N >= peak_pool_k:
        pad = peak_pool_k // 2
        pk_for_pool = peak_lr.clone()
        if sink_end > 0:
            pk_for_pool[:, :, :, :sink_end] = 0.0
        pk_lr_eff = F.max_pool1d(
            pk_for_pool.reshape(L * R, H, N), kernel_size=peak_pool_k, stride=1, padding=pad
        ).reshape(L, R, H, N)[..., :N]
    else:
        pk_lr_eff = peak_lr

    pk_raw = pk_lr_eff.permute(0, 2, 3, 1).contiguous()  # [L, H, N, 4]
    pk_norm = pk_raw / pk_raw.sum(dim=2, keepdim=True).clamp_min(1e-8)

    if peak_beta > 0.0:
        wV = (mass_V + float(peak_beta) * pk_norm).contiguous()
        if k_weight_mode == 'jacobian':
            jac_ratio = (mass_K.sum(dim=2, keepdim=True) / mass_V.sum(dim=2, keepdim=True).clamp_min(1e-8)).clamp(0.05, 1.0)
            wK = (mass_K + (float(peak_beta) * jac_ratio) * pk_norm).contiguous()
        else:
            wK = wV
    else:
        wV = mass_V
        wK = mass_K

    if loop_depth_gamma != 0.0:
        g = float(loop_depth_gamma)
        lw = torch.tensor(
            [(1.0 - g) + 2.0 * g * (r / max(1, R - 1)) for r in range(R)],
            device=wV.device, dtype=torch.float32,
        ).view(1, 1, 1, R)
        wV = (wV * lw).contiguous()
        wK = (wK * lw).contiguous()

    evict_cost = torch.zeros((L, H, N), device=cov_lr.device, dtype=torch.float32)
    if evict_c2 > 0.0:
        mass2_V = (cov2_lr * inv_q).to(torch.float32).permute(0, 2, 3, 1)
        if evict_pk_support_gamma > 0.0:
            S_pk = pk_raw.sum(dim=2, keepdim=True).clamp_min(1.0)
            denom = S_pk if evict_pk_support_gamma == 1.0 else (S_pk ** float(evict_pk_support_gamma))
            pk_term = (pk_raw * pk_raw) / denom
            evict_cost = evict_cost + float(evict_c2) * mass2_V.sum(dim=-1) + float(evict_pk_c) * pk_term.sum(dim=-1)
        else:
            evict_cost = evict_cost + float(evict_c2) * (mass2_V.sum(dim=-1) + (pk_raw * pk_raw).sum(dim=-1))
    if evict_c > 0.0:
        evict_cost = evict_cost + float(evict_c) * mass_V.sum(dim=-1)
    evict_cost = evict_cost.contiguous()
    return wK, wV, evict_cost, peak_lh


def cuda_materialize_and_route_layer_bf16(
    k_list: list[torch.Tensor],    # 4 x [H, N, 128] bf16
    v_list: list[torch.Tensor],    # 4 x [H, N, 128] bf16
    chosen_l: torch.Tensor,        # [H, 2, N] uint8
    d6_l: torch.Tensor,            # [H, 2, N, 6] fp32
    wK_l: torch.Tensor,            # [H, N, 4] fp32
    wV_l: torch.Tensor,            # [H, N, 4] fp32
    peak_lh_l: torch.Tensor | None,# [H, N] fp32
    anchor_l: torch.Tensor,        # [H, 2] uint8
    live_idx_l: torch.Tensor,      # [H, N] int32
    vec_off_l: torch.Tensor,       # [H, 2, N] int64
    slab_base_offset: int,
    kv_vec_slab: torch.Tensor,     # [MAX_VECS, 128] bf16
    route_k_l: torch.Tensor,       # [4, H, cap_live] int32
    route_v_l: torch.Tensor,       # [4, H, cap_live] int32
    peak_acc_l: torch.Tensor | None = None,
    live_pos_l: torch.Tensor | None = None,
    k_centroid: bool = False,
    v_centroid: bool = True,
):
    H, N, D = k_list[0].shape
    cap_live = route_k_l.shape[-1]
    lib = _load_gpu_solver_lib()
    stream = torch.cuda.current_stream(kv_vec_slab.device).cuda_stream
    lib.launch_materialize_and_route_layer_bf16(
        k_list[0].data_ptr(), k_list[1].data_ptr(), k_list[2].data_ptr(), k_list[3].data_ptr(),
        v_list[0].data_ptr(), v_list[1].data_ptr(), v_list[2].data_ptr(), v_list[3].data_ptr(),
        chosen_l.data_ptr(), d6_l.data_ptr(), wK_l.data_ptr(), wV_l.data_ptr(),
        peak_lh_l.data_ptr() if peak_lh_l is not None else 0,
        anchor_l.data_ptr(), live_idx_l.data_ptr(), vec_off_l.data_ptr(),
        int(slab_base_offset), int(k_centroid), int(v_centroid),
        int(H), int(N), int(cap_live),
        kv_vec_slab.data_ptr(), route_k_l.data_ptr(), route_v_l.data_ptr(),
        peak_acc_l.data_ptr() if peak_acc_l is not None else 0,
        live_pos_l.data_ptr() if live_pos_l is not None else 0,
        stream,
    )


@torch.inference_mode()
def prefill_and_compress_v4_gpu(
    packed: PackedOuroBackbone,
    input_ids: torch.Tensor,
    budget_ratio: float = 0.25,
    obs_window: int = 512,
    obs_decay_tau: float = 64.0,
    obs_decay_bg: float = 0.15,
    obs_unit_mean: bool = True,
    obs_pk_pow: float = 0.50,
    k_weight_mode: str = 'mass',
    k_scale: float = 3.5,
    k_centroid: bool = False,
    v_centroid: bool = True,
    evict_c2: float = 2.0,
    evict_pk_support_gamma: float = 1.0,
    evict_pk_c: float = 64.0,
    peak_beta: float = 0.15,
    peak_pool_k: int = 15,
    sink_tokens: int = 4,
    recent_frac: float = 0.05,
    recent_min: int = 16,
    materialize: bool = True,
    free_raw_kv_during_mat: bool = True,
    max_gpu_kv_bytes: int = 28_000_000_000,
    ws: PrismKVGPUSolverWorkspace | None = None,
    out_kv_vec_slab: torch.Tensor | None = None,
) -> dict:
    """100% Pure-GPU Prefill + PrismKV v4 (SP_G10_C64) Compression + Materialization.

    Automatically stays 100% on GPU (ZERO PCIe D2H/H2D!) whenever uncompressed KV fits within
    `max_gpu_kv_bytes` (e.g., N <= 32K on A100-40GB for Ouro-1.4B; N <= 16K for Ouro-2.6B),
    and gracefully falls back to layer-streamed pinned KV only when uncompressed KV > VRAM (e.g., 64K)
    while STILL keeping obs_stats, d6, anchor selection, and the 4-pass Radix solver 100% on GPU!
    """
    B, N = input_ids.shape
    assert B == 1
    device = packed.lm_head_w.device
    L = int(getattr(packed, 'num_layers', NUM_LAYERS))
    H = NUM_HEADS

    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    ev2 = torch.cuda.Event(enable_timing=True)
    ev3 = torch.cuda.Event(enable_timing=True)
    ev4 = torch.cuda.Event(enable_timing=True)
    ev5 = torch.cuda.Event(enable_timing=True)
    ev6 = torch.cuda.Event(enable_timing=True)

    # Pre-allocate GPU stats buffers (ZERO CPU arrays, ZERO zero-init via first_chunk=True!)
    cov_lr = torch.empty((L, NUM_LOOPS, H, N), device=device, dtype=torch.float64)
    cov2_lr = torch.empty((L, NUM_LOOPS, H, N), device=device, dtype=torch.float64)
    peak_lr = torch.empty((L, NUM_LOOPS, H, N), device=device, dtype=torch.float32)

    W_obs = min(int(obs_window), N)
    obs_start = N - W_obs
    # Cap intermediate sc_bf16 at ~134 MB: 512 for N<=8K (1 single pass!), 256 for 16K, 128 for >=32K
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

    raw_kv_bytes = L * NUM_LOOPS * 2 * H * N * HEAD_DIM * 2
    use_pinned = (raw_kv_bytes > max_gpu_kv_bytes)

    ev0.record()
    pos_ids = torch.arange(N, device=device).unsqueeze(0)
    hidden = packed.embed_tokens(input_ids)
    cos, sin = packed.rotary_emb(hidden, pos_ids)

    if not use_pinned:
        loop_kv = [[None] * NUM_LOOPS for _ in range(L)]
        for r in range(NUM_LOOPS):
            for l in range(L):
                q, k, v = packed.prefill_qkv(l, hidden)
                q, k = _apply_rope(q, k, cos, sin)
                o = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).contiguous()

                q0, k0 = q[0], k[0]
                for qs in range(obs_start, N, CHUNK_Q):
                    qe = min(qs + CHUNK_Q, N)
                    C = qe - qs
                    sc_bf16 = torch.matmul(q0[:, qs:qe, :], k0.transpose(-1, -2))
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
                loop_kv[l][r] = (k[0].contiguous(), v[0].contiguous())
                del k, v
            fused_rmsnorm(hidden, packed.final_norm_w, packed.eps, out=hidden)
        logits = torch.matmul(hidden[:, -1:, :], packed.lm_head_w.t())
        del hidden, cos, sin
        ev1.record()

        # Stage 2: 1-pass coalesced GPU 6-pair distances + norm2 (ZERO D2H!)
        d6 = torch.empty((L, H, 2, N, 6), device=device, dtype=torch.float32)
        norm2_acc = torch.zeros((L, H, 2), device=device, dtype=torch.float64)
        for l in range(L):
            cuda_compute_6pair_abs_layer_bf16(
                [loop_kv[l][r][0] for r in range(4)], d6[l], norm2_acc[l], kind=0, num_kinds=2,
            )
            cuda_compute_6pair_abs_layer_bf16(
                [loop_kv[l][r][1] for r in range(4)], d6[l], norm2_acc[l], kind=1, num_kinds=2,
            )
        norm2 = (norm2_acc / float(4 * N)).to(torch.float32)
        pin_buf = None
    else:
        # 64K+ fallback: stage raw KV in pinned RAM during prefill, compute d6/norm2 per layer on GPU!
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
                ev_d2h_done.synchronize()
                del k, v
            fused_rmsnorm(hidden, packed.final_norm_w, packed.eps, out=hidden)
        logits = torch.matmul(hidden[:, -1:, :], packed.lm_head_w.t())
        del hidden, cos, sin
        ev1.record()

        d6 = torch.empty((L, H, 2, N, 6), device=device, dtype=torch.float32)
        norm2_acc = torch.zeros((L, H, 2), device=device, dtype=torch.float64)
        for l in range(L):
            k_g = pin_buf[l, 0, :, :, :N, :].to(device, non_blocking=False).contiguous()
            v_g = pin_buf[l, 1, :, :, :N, :].to(device, non_blocking=False).contiguous()
            cuda_compute_6pair_abs_layer_bf16([k_g[r] for r in range(4)], d6[l], norm2_acc[l], kind=0, num_kinds=2)
            cuda_compute_6pair_abs_layer_bf16([v_g[r] for r in range(4)], d6[l], norm2_acc[l], kind=1, num_kinds=2)
            del k_g, v_g
        norm2 = (norm2_acc / float(4 * N)).to(torch.float32)
        loop_kv = None
    ev2.record()

    # Stage 3: Build weights, eviction energy, head scales, and unrestricted anchors on GPU
    scale_lhk = torch.empty((L, H, 2), device=device, dtype=torch.float32)
    scale_lhk[:, :, 0] = float(k_scale) / norm2[:, :, 0].clamp_min(1e-6)
    scale_lhk[:, :, 1] = 1.0 / norm2[:, :, 1].clamp_min(1e-6)

    wK, wV, evict_cost, peak_lh = build_weights_and_evict_gpu(
        cov_lr, cov2_lr, peak_lr, eff_obs_q,
        k_weight_mode=k_weight_mode, peak_beta=peak_beta, peak_pool_k=peak_pool_k,
        sink_tokens=sink_tokens, evict_c=0.0, evict_c2=evict_c2,
        evict_pk_support_gamma=evict_pk_support_gamma, evict_pk_c=evict_pk_c,
    )
    del cov_lr, cov2_lr, peak_lr
    anchor_lhk = cuda_select_anchors_v4j(d6, wK, wV, sink_end=sink_tokens, restrict_23=False)
    ev3.record()

    # Stage 4: Exact 4-Pass IEEE-754 Radix Global Convex-Hull Dual Solver on GPU (ZERO sync!)
    sink_end = min(N, max(0, int(sink_tokens)))
    recent = min(N, max(int(recent_min), math.ceil(float(recent_frac) * N)))
    recent_start = N - recent
    br_eff = min(1.0, max(0.0, float(budget_ratio)))
    total_budget_vecs = int(math.floor(L * NUM_LOOPS * H * 2 * N * br_eff))
    chosen = cuda_solve_v4_joint_k0(
        d6, scale_lhk, wK, wV, evict_cost, anchor_lhk,
        total_budget_vecs=total_budget_vecs,
        sink_end=sink_end, recent_start=recent_start,
        k_centroid=k_centroid, v_centroid=v_centroid,
        allow_evict=True, evict_additive=3, ws=ws,
    )
    del evict_cost
    ev4.record()

    # Stage 5: Fused GPU Materialization directly into KV_vec_slab + Route_k/v + Peak
    pop_lut = _get_popcount_lut(device)
    slot_counts = pop_lut[chosen.long()]  # [L, H, 2, N] int64
    live_flags = (chosen[:, :, 0, :] != 0).to(torch.int32)  # [L, H, N]
    nls = live_flags.sum(dim=-1)  # [L, H] int32
    max_nl = int(nls.max().item())
    ev5.record()

    kv_vec_slab = route_k = route_v = peak_acc = live_pos = None
    if materialize:
        live_idx = torch.cumsum(live_flags, dim=-1, dtype=torch.int32) - live_flags
        flat_sc = slot_counts.reshape(-1)
        vec_off = (torch.cumsum(flat_sc, dim=0) - flat_sc).reshape(L, H, 2, N).contiguous()
        total_vecs_est = total_budget_vecs + 64
        cap_live = max(1, max_nl)
        if out_kv_vec_slab is not None and out_kv_vec_slab.shape[0] >= total_vecs_est:
            kv_vec_slab = out_kv_vec_slab
        else:
            kv_vec_slab = torch.empty((max(1, total_vecs_est), HEAD_DIM), device=device, dtype=torch.bfloat16)
        route_k = torch.empty((L, NUM_LOOPS, H, cap_live), device=device, dtype=torch.int32)
        route_v = torch.empty((L, NUM_LOOPS, H, cap_live), device=device, dtype=torch.int32)
        peak_acc = torch.empty((L, H, cap_live), device=device, dtype=torch.float32)
        live_pos = torch.empty((L, H, cap_live), device=device, dtype=torch.int32)

        for l in range(L):
            if not use_pinned:
                ks_l = [loop_kv[l][r][0] for r in range(4)]
                vs_l = [loop_kv[l][r][1] for r in range(4)]
            else:
                k_g = pin_buf[l, 0, :, :, :N, :].to(device, non_blocking=False).contiguous()
                v_g = pin_buf[l, 1, :, :, :N, :].to(device, non_blocking=False).contiguous()
                ks_l = [k_g[r] for r in range(4)]
                vs_l = [v_g[r] for r in range(4)]
            cuda_materialize_and_route_layer_bf16(
                ks_l, vs_l, chosen[l], d6[l], wK[l], wV[l], peak_lh[l],
                anchor_lhk[l], live_idx[l], vec_off[l],
                slab_base_offset=0,
                kv_vec_slab=kv_vec_slab,
                route_k_l=route_k[l], route_v_l=route_v[l],
                peak_acc_l=peak_acc[l], live_pos_l=live_pos[l],
                k_centroid=k_centroid, v_centroid=v_centroid,
            )
            if (not use_pinned) and free_raw_kv_during_mat:
                loop_kv[l] = None
            elif use_pinned:
                del k_g, v_g
        del live_idx, vec_off, flat_sc
    ev6.record()
    torch.cuda.synchronize(device)

    total_vecs = int(slot_counts.sum().item())
    k_slots = int(slot_counts[:, :, 0, :].sum().item())
    v_slots = int(slot_counts[:, :, 1, :].sum().item())
    del slot_counts, live_flags

    timings = dict(
        prefill_with_obs_ms=round(ev0.elapsed_time(ev1), 2),
        d6_ms=round(ev1.elapsed_time(ev2), 2),
        weights_anc_ms=round(ev2.elapsed_time(ev3), 2),
        solve_ms=round(ev3.elapsed_time(ev4), 2),
        scan_ms=round(ev4.elapsed_time(ev5), 2),
        materialize_ms=round(ev5.elapsed_time(ev6), 2),
        total_compress_post_prefill_ms=round(ev1.elapsed_time(ev6), 2),
        total_ttft_ms=round(ev0.elapsed_time(ev6), 2),
        used_pinned=use_pinned,
    )
    return dict(
        logits=logits,
        chosen=chosen,
        anchor_lhk=anchor_lhk,
        d6=d6,
        peak_lh=peak_lh,
        nls=nls,
        max_nl=max_nl,
        total_vecs=total_vecs,
        k_slots=k_slots,
        v_slots=v_slots,
        k_pct=round(100.0 * k_slots / max(1, k_slots + v_slots), 1),
        kv_vec_slab=kv_vec_slab,
        route_k=route_k,
        route_v=route_v,
        peak_acc=peak_acc,
        live_pos=live_pos,
        timings=timings,
    )
