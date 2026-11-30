"""Python ctypes wrapper for liba2kv_centroid_ops.so (Head-A2KV v2 Optimal Loop-Cluster Centroid A2)."""
import ctypes
from pathlib import Path
import numpy as np
import torch

_LIB_PATH = Path(__file__).resolve().parent / 'liba2kv_centroid_ops.so'
_LIB = ctypes.CDLL(str(_LIB_PATH))

PART_K = np.array([1, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 4], dtype=np.int32)
PART_CLUSTERS = [
    (0b1111,),
    (0b0001, 0b1110),
    (0b0010, 0b1101),
    (0b0100, 0b1011),
    (0b1000, 0b0111),
    (0b0011, 0b1100),
    (0b0101, 0b1010),
    (0b1001, 0b0110),
    (0b0011, 0b0100, 0b1000),
    (0b0101, 0b0010, 0b1000),
    (0b1001, 0b0010, 0b0100),
    (0b0110, 0b0001, 0b1000),
    (0b1010, 0b0001, 0b0100),
    (0b1100, 0b0001, 0b0010),
    (0b0001, 0b0010, 0b0100, 0b1000),
]

_LIB.compute_6pair_abs_head_bf16_omp.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_int, ctypes.c_int64, ctypes.c_int64, ctypes.c_int,
]
_LIB.head_a1_roots_sink_omp.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.c_int, ctypes.c_int, ctypes.c_double,
    ctypes.c_void_p, ctypes.c_int,
]
_LIB.solve_centroid_15part_omp.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
    ctypes.c_void_p, ctypes.c_int,
]
_LIB.solve_centroid_15part_omp.restype = ctypes.c_int
_LIB.materialize_centroids_pinned_omp.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_int, ctypes.c_int64, ctypes.c_int64, ctypes.c_int,
]
_LIB.build_direct_head_routes_omp.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
]
_LIB.solve_anchored_8masks_omp.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_int, ctypes.c_int, ctypes.c_int64, ctypes.c_int64, ctypes.c_float, ctypes.c_int,
    ctypes.c_void_p, ctypes.c_int,
]
_LIB.solve_anchored_8masks_omp.restype = ctypes.c_int
_LIB.build_anchored_head_routes_omp.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
]
_LIB.materialize_anchored_pinned_omp.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_int, ctypes.c_int64, ctypes.c_int64, ctypes.c_int,
]
_LIB.select_anchors_v3_omp.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_int, ctypes.c_int, ctypes.c_int64,
    ctypes.c_int, ctypes.c_int, ctypes.c_float,
    ctypes.c_void_p, ctypes.c_int,
]
_LIB.solve_anchored_v3_omp.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_int, ctypes.c_int, ctypes.c_int64, ctypes.c_int64,
    ctypes.c_int, ctypes.c_float, ctypes.c_int,
    ctypes.c_void_p, ctypes.c_int,
]
_LIB.solve_anchored_v3_omp.restype = ctypes.c_int
_LIB.select_paired_anchors_v3_omp.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_int, ctypes.c_int, ctypes.c_int64,
    ctypes.c_int, ctypes.c_int, ctypes.c_float,
    ctypes.c_void_p, ctypes.c_int,
]
_LIB.solve_paired_v3_omp.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_int, ctypes.c_int, ctypes.c_int64, ctypes.c_int64,
    ctypes.c_int, ctypes.c_float, ctypes.c_int,
    ctypes.c_void_p, ctypes.c_int,
]
_LIB.solve_paired_v3_omp.restype = ctypes.c_int
_LIB.build_paired_head_routes_omp.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
]
_LIB.solve_vnest_v3_omp.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_int, ctypes.c_int, ctypes.c_int64, ctypes.c_int64,
    ctypes.c_int, ctypes.c_float, ctypes.c_int,
    ctypes.c_void_p, ctypes.c_int,
]
_LIB.solve_vnest_v3_omp.restype = ctypes.c_int


def compute_6pair_abs_head_cpu_omp(pinned_kv: torch.Tensor, N: int, num_threads: int = 16):
    """pinned_kv: [L, 2, 4, 16, N_stride, 128] bf16 -> (d6 [L,16,2,N,6], norm2 [L,16,2]) fp32."""
    L = pinned_kv.shape[0]
    N_stride = pinned_kv.shape[4]
    d6 = np.empty((L, 16, 2, N, 6), dtype=np.float32)
    norm2 = np.empty((L, 16, 2), dtype=np.float32)
    _LIB.compute_6pair_abs_head_bf16_omp(
        pinned_kv.data_ptr(), d6.ctypes.data, norm2.ctypes.data,
        int(L), int(N), int(N_stride), int(num_threads),
    )
    return d6, norm2


def head_a1_roots_sink_cpu_omp(
    eligible_lh: np.ndarray,
    score_lh: np.ndarray,
    cov_cum_lh: np.ndarray,
    recent: int,
    sink_tokens: int,
    tau: float,
    num_threads: int = 16,
) -> np.ndarray:
    L, H, N = eligible_lh.shape
    el = np.ascontiguousarray(eligible_lh, dtype=np.uint8)
    sc = np.ascontiguousarray(score_lh, dtype=np.float32)
    cv = np.ascontiguousarray(cov_cum_lh, dtype=np.float64)
    out = np.empty((L, H, N), dtype=np.uint8)
    _LIB.head_a1_roots_sink_omp(
        el.ctypes.data, sc.ctypes.data, cv.ctypes.data,
        int(L), int(H), int(N), int(recent), int(sink_tokens), float(tau),
        out.ctypes.data, int(num_threads),
    )
    return out


def solve_centroid_15part_cpu_omp(
    d6: np.ndarray,          # [L, H, 2, N, 6] fp32
    w4: np.ndarray,          # [L, H, 2, N, 4] fp32
    scale_lhk: np.ndarray,   # [L, H, 2] fp32
    cur_pid: np.ndarray,     # [L, H, 2, N] uint8
    live: np.ndarray,        # [L, H, 2, N] uint8
    free_extra: int,
    num_threads: int = 16,
) -> np.ndarray:
    L, H, K, N, _ = d6.shape
    G = L * H * K * N
    d6_c = np.ascontiguousarray(d6, dtype=np.float32)
    w4_c = np.ascontiguousarray(w4, dtype=np.float32)
    sc_c = np.ascontiguousarray(scale_lhk, dtype=np.float32)
    cp_c = np.ascontiguousarray(cur_pid, dtype=np.uint8)
    lv_c = np.ascontiguousarray(live, dtype=np.uint8)
    out = np.empty((L, H, K, N), dtype=np.uint8)
    _LIB.solve_centroid_15part_omp(
        d6_c.ctypes.data, w4_c.ctypes.data, sc_c.ctypes.data,
        cp_c.ctypes.data, lv_c.ctypes.data,
        int(G), int(N), int(free_extra), out.ctypes.data, int(num_threads),
    )
    return out


def materialize_centroids_pinned_cpu_omp(
    pinned_kv: torch.Tensor,
    out_pid: np.ndarray,     # [L, 16, 2, N] uint8
    w4: np.ndarray,          # [L, 16, 2, N, 4] fp32
    slot_ids: np.ndarray,    # [total_vecs] int32
    slice_offs: np.ndarray,  # [L*16*2] int64
    vec_out: torch.Tensor,   # [total_vecs, 128] bf16 CPU (pinned or normal)
    num_threads: int = 16,
) -> np.ndarray:
    L, H, K, N = out_pid.shape
    N_stride = pinned_kv.shape[4]
    pid_c = np.ascontiguousarray(out_pid, dtype=np.uint8)
    w4_c = np.ascontiguousarray(w4, dtype=np.float32)
    sid_c = np.ascontiguousarray(slot_ids, dtype=np.int32)
    off_c = np.ascontiguousarray(slice_offs, dtype=np.int64)
    own_slots = np.empty((L, H, K, N, 4), dtype=np.int32)
    _LIB.materialize_centroids_pinned_omp(
        pinned_kv.data_ptr(), pid_c.ctypes.data, w4_c.ctypes.data,
        sid_c.ctypes.data, off_c.ctypes.data,
        vec_out.data_ptr(), own_slots.ctypes.data,
        int(L), int(N), int(N_stride), int(num_threads),
    )
    return own_slots


def build_direct_head_routes_cpu_omp(
    out_pid: np.ndarray,
    own_slots: np.ndarray,
    peak_lh: np.ndarray,
    num_threads: int = 16,
):
    L, H, _, N = out_pid.shape
    pid_c = np.ascontiguousarray(out_pid, dtype=np.uint8)
    os_c = np.ascontiguousarray(own_slots, dtype=np.int32)
    pk_c = np.ascontiguousarray(peak_lh, dtype=np.float32)
    live_counts = (pid_c[:, :, 0, :] < 15).sum(axis=-1)
    max_nl = int(live_counts.max()) if live_counts.size else 0
    nls = np.empty((L, H), dtype=np.int32)
    if max_nl == 0:
        return (
            nls,
            np.empty((L, 4, H, 0), dtype=np.int32),
            np.empty((L, 4, H, 0), dtype=np.int32),
            np.empty((L, H, 0), dtype=np.float32),
            0,
            np.empty((L, H, 0), dtype=np.int32),
        )
    rk = np.zeros((L, 4, H, max_nl), dtype=np.int32)
    rv = np.zeros((L, 4, H, max_nl), dtype=np.int32)
    pk = np.zeros((L, H, max_nl), dtype=np.float32)
    lp = np.zeros((L, H, max_nl), dtype=np.int32)
    _LIB.build_direct_head_routes_omp(
        pid_c.ctypes.data, os_c.ctypes.data, pk_c.ctypes.data,
        int(L), int(H), int(N),
        nls.ctypes.data, rk.ctypes.data, rv.ctypes.data, pk.ctypes.data, lp.ctypes.data,
        int(max_nl), int(num_threads),
    )
    return nls, rk, rv, pk, max_nl, lp


def solve_anchored_8masks_cpu_omp(
    d6_scaled: np.ndarray,   # [L, H, 2, N, 6] fp32
    avail: np.ndarray,       # [L, H, 2, N] uint8
    live: np.ndarray,        # [L, H, 2, N] uint8
    anchor_lhk: np.ndarray,  # [L, H, 2] or [L, H] uint8 in {0,1,2,3}
    free_extra: int,
    l3_boost: float = 1.0,
    metric_nearest: bool = False,
    num_threads: int = 16,
) -> np.ndarray:
    L, H, K, N, _ = d6_scaled.shape
    d6_c = np.ascontiguousarray(d6_scaled, dtype=np.float32)
    av_c = np.ascontiguousarray(avail, dtype=np.uint8)
    lv_c = np.ascontiguousarray(live, dtype=np.uint8)
    if anchor_lhk.ndim == 2:
        an_c = np.ascontiguousarray(np.broadcast_to(anchor_lhk[:, :, None], (L, H, 2)), dtype=np.uint8)
    else:
        an_c = np.ascontiguousarray(anchor_lhk, dtype=np.uint8)
    out = np.empty((L, H, K, N), dtype=np.uint8)
    _LIB.solve_anchored_8masks_omp(
        d6_c.ctypes.data, av_c.ctypes.data, lv_c.ctypes.data, an_c.ctypes.data,
        int(L), int(H), int(N), int(free_extra), float(l3_boost), int(bool(metric_nearest)),
        out.ctypes.data, int(num_threads),
    )
    return out


def build_anchored_head_routes_cpu_omp(
    chosen: np.ndarray,      # [L, H, 2, N] uint8
    own_raw: np.ndarray,     # [L, H, 2, N, 4] int32
    anchor_lhk: np.ndarray,  # [L, H, 2] or [L, H] uint8 in {0,1,2,3}
    peak_lh: np.ndarray,     # [L, H, N] fp32
    d6: np.ndarray | None = None,  # [L, H, 2, N, 6] fp32 (required if metric_nearest=True)
    metric_nearest: bool = False,
    num_threads: int = 16,
):
    L, H, _, N = chosen.shape
    ch_c = np.ascontiguousarray(chosen, dtype=np.uint8)
    os_c = np.ascontiguousarray(own_raw, dtype=np.int32)
    if anchor_lhk.ndim == 2:
        an_c = np.ascontiguousarray(np.broadcast_to(anchor_lhk[:, :, None], (L, H, 2)), dtype=np.uint8)
    else:
        an_c = np.ascontiguousarray(anchor_lhk, dtype=np.uint8)
    pk_c = np.ascontiguousarray(peak_lh, dtype=np.float32)
    d6_ptr = 0
    if metric_nearest:
        assert d6 is not None, 'd6 required when metric_nearest=True'
        d6_c = np.ascontiguousarray(d6, dtype=np.float32)
        d6_ptr = d6_c.ctypes.data
    live_counts = (ch_c[:, :, 0, :] != 0).sum(axis=-1)
    max_nl = int(live_counts.max()) if live_counts.size else 0
    nls = np.empty((L, H), dtype=np.int32)
    if max_nl == 0:
        return (
            nls,
            np.empty((L, 4, H, 0), dtype=np.int32),
            np.empty((L, 4, H, 0), dtype=np.int32),
            np.empty((L, H, 0), dtype=np.float32),
            0,
            np.empty((L, H, 0), dtype=np.int32),
        )
    rk = np.zeros((L, 4, H, max_nl), dtype=np.int32)
    rv = np.zeros((L, 4, H, max_nl), dtype=np.int32)
    pk = np.zeros((L, H, max_nl), dtype=np.float32)
    lp = np.zeros((L, H, max_nl), dtype=np.int32)
    _LIB.build_anchored_head_routes_omp(
        ch_c.ctypes.data, os_c.ctypes.data, an_c.ctypes.data, d6_ptr, pk_c.ctypes.data,
        int(L), int(H), int(N), int(bool(metric_nearest)),
        nls.ctypes.data, rk.ctypes.data, rv.ctypes.data, pk.ctypes.data, lp.ctypes.data,
        int(max_nl), int(num_threads),
    )
    return nls, rk, rv, pk, max_nl, lp


def materialize_anchored_pinned_cpu_omp(
    pinned_kv: torch.Tensor,
    chosen: np.ndarray,      # [L, 16, 2, N] uint8
    slot_ids: np.ndarray,    # [total_vecs] int32
    slice_offs: np.ndarray,  # [L*16*2] int64
    vec_out: torch.Tensor,   # [total_vecs, 128] bf16 CPU
    num_threads: int = 16,
) -> np.ndarray:
    L, H, K, N = chosen.shape
    N_stride = pinned_kv.shape[4]
    ch_c = np.ascontiguousarray(chosen, dtype=np.uint8)
    sid_c = np.ascontiguousarray(slot_ids, dtype=np.int32)
    off_c = np.ascontiguousarray(slice_offs, dtype=np.int64)
    own_raw = np.empty((L, H, K, N, 4), dtype=np.int32)
    _LIB.materialize_anchored_pinned_omp(
        pinned_kv.data_ptr(), ch_c.ctypes.data, sid_c.ctypes.data, off_c.ctypes.data,
        vec_out.data_ptr(), own_raw.ctypes.data,
        int(L), int(N), int(N_stride), int(num_threads),
    )
    return own_raw


_V3_ANC_MODE = {'R3': 0, 'R2': 1, 'kv_ha23': 2, 'ha23': 2, 'kv_ha123': 3, 'ha123': 3}


def select_anchors_v3_cpu_omp(
    d6: np.ndarray,          # [L, H, 2, N, 6] fp32
    scale_lhk: np.ndarray,   # [L, H, 2] fp32
    w_lhn4: np.ndarray,      # [L, H, N, 4] fp32
    anchor_mode: str = 'kv_ha23',
    l0_dual: bool = True,
    l3_boost: float = 1.0,
    num_threads: int = 16,
) -> np.ndarray:
    L, H, _, N, _ = d6.shape
    d6_c = np.ascontiguousarray(d6, dtype=np.float32)
    sc_c = np.ascontiguousarray(scale_lhk, dtype=np.float32)
    w_c = np.ascontiguousarray(w_lhn4, dtype=np.float32)
    out = np.empty((L, H, 2), dtype=np.uint8)
    _LIB.select_anchors_v3_omp(
        d6_c.ctypes.data, sc_c.ctypes.data, w_c.ctypes.data,
        int(L), int(H), int(N),
        int(_V3_ANC_MODE[anchor_mode]), int(bool(l0_dual)), float(l3_boost),
        out.ctypes.data, int(num_threads),
    )
    return out


def solve_anchored_v3_cpu_omp(
    d6: np.ndarray,          # [L, H, 2, N, 6] fp32 (unnormalized!)
    scale_lhk: np.ndarray,   # [L, H, 2] fp32
    w_lhn4: np.ndarray,      # [L, H, N, 4] fp32 (per-loop weights)
    avail: np.ndarray,       # [L, H, 2, N] uint8
    live: np.ndarray,        # [L, H, 2, N] uint8
    anchor_lhk: np.ndarray,  # [L, H, 2] uint8
    total_budget_vecs: int,
    l0_dual: bool = True,
    l3_boost: float = 1.0,
    metric_nearest: bool = True,
    num_threads: int = 16,
) -> np.ndarray:
    L, H, K, N, _ = d6.shape
    d6_c = np.ascontiguousarray(d6, dtype=np.float32)
    sc_c = np.ascontiguousarray(scale_lhk, dtype=np.float32)
    w_c = np.ascontiguousarray(w_lhn4, dtype=np.float32)
    av_c = np.ascontiguousarray(avail, dtype=np.uint8)
    lv_c = np.ascontiguousarray(live, dtype=np.uint8)
    an_c = np.ascontiguousarray(anchor_lhk, dtype=np.uint8)
    out = np.empty((L, H, K, N), dtype=np.uint8)
    _LIB.solve_anchored_v3_omp(
        d6_c.ctypes.data, sc_c.ctypes.data, w_c.ctypes.data,
        av_c.ctypes.data, lv_c.ctypes.data, an_c.ctypes.data,
        int(L), int(H), int(N), int(total_budget_vecs),
        int(bool(l0_dual)), float(l3_boost), int(bool(metric_nearest)),
        out.ctypes.data, int(num_threads),
    )
    return out


_V3_PAIR_ANC_MODE = {'R3': 0, 'R2': 1, 'ha23': 2, 'kv_ha23': 2, 'ha123': 3, 'kv_ha123': 3}


def select_paired_anchors_v3_cpu_omp(
    d6: np.ndarray,
    scale_lhk: np.ndarray,
    w_lhn4: np.ndarray,
    anchor_mode: str = 'ha23',
    l0_dual: bool = True,
    l3_boost: float = 1.0,
    num_threads: int = 16,
) -> np.ndarray:
    L, H, _, N, _ = d6.shape
    d6_c = np.ascontiguousarray(d6, dtype=np.float32)
    sc_c = np.ascontiguousarray(scale_lhk, dtype=np.float32)
    w_c = np.ascontiguousarray(w_lhn4, dtype=np.float32)
    out = np.empty((L, H, 2), dtype=np.uint8)
    _LIB.select_paired_anchors_v3_omp(
        d6_c.ctypes.data, sc_c.ctypes.data, w_c.ctypes.data,
        int(L), int(H), int(N),
        int(_V3_PAIR_ANC_MODE[anchor_mode]), int(bool(l0_dual)), float(l3_boost),
        out.ctypes.data, int(num_threads),
    )
    return out


def solve_paired_v3_cpu_omp(
    d6: np.ndarray,
    scale_lhk: np.ndarray,
    w_lhn4: np.ndarray,
    avail: np.ndarray,
    roots_lh: np.ndarray,
    anchor_lhk: np.ndarray,
    total_budget_vecs: int,
    l0_dual: bool = True,
    l3_boost: float = 1.0,
    metric_nearest: bool = True,
    num_threads: int = 16,
) -> np.ndarray:
    L, H, K, N, _ = d6.shape
    d6_c = np.ascontiguousarray(d6, dtype=np.float32)
    sc_c = np.ascontiguousarray(scale_lhk, dtype=np.float32)
    w_c = np.ascontiguousarray(w_lhn4, dtype=np.float32)
    av_c = np.ascontiguousarray(avail, dtype=np.uint8)
    rt_c = np.ascontiguousarray(roots_lh, dtype=np.uint8)
    an_c = np.ascontiguousarray(anchor_lhk, dtype=np.uint8)
    out = np.empty((L, H, K, N), dtype=np.uint8)
    _LIB.solve_paired_v3_omp(
        d6_c.ctypes.data, sc_c.ctypes.data, w_c.ctypes.data,
        av_c.ctypes.data, rt_c.ctypes.data, an_c.ctypes.data,
        int(L), int(H), int(N), int(total_budget_vecs),
        int(bool(l0_dual)), float(l3_boost), int(bool(metric_nearest)),
        out.ctypes.data, int(num_threads),
    )
    return out


def build_paired_head_routes_cpu_omp(
    chosen: np.ndarray,
    own_raw: np.ndarray,
    anchor_lhk: np.ndarray,
    d6: np.ndarray,
    scale_lhk: np.ndarray,
    peak_lh: np.ndarray,
    metric_nearest: bool = True,
    num_threads: int = 16,
):
    L, H, _, N = chosen.shape
    ch_c = np.ascontiguousarray(chosen, dtype=np.uint8)
    os_c = np.ascontiguousarray(own_raw, dtype=np.int32)
    an_c = np.ascontiguousarray(anchor_lhk, dtype=np.uint8)
    d6_c = np.ascontiguousarray(d6, dtype=np.float32)
    sc_c = np.ascontiguousarray(scale_lhk, dtype=np.float32)
    pk_c = np.ascontiguousarray(peak_lh, dtype=np.float32)
    live_counts = (ch_c[:, :, 0, :] != 0).sum(axis=-1)
    max_nl = int(live_counts.max()) if live_counts.size else 0
    nls = np.empty((L, H), dtype=np.int32)
    if max_nl == 0:
        return (
            nls,
            np.empty((L, 4, H, 0), dtype=np.int32),
            np.empty((L, 4, H, 0), dtype=np.int32),
            np.empty((L, H, 0), dtype=np.float32),
            0,
            np.empty((L, H, 0), dtype=np.int32),
        )
    rk = np.zeros((L, 4, H, max_nl), dtype=np.int32)
    rv = np.zeros((L, 4, H, max_nl), dtype=np.int32)
    pk = np.zeros((L, H, max_nl), dtype=np.float32)
    lp = np.zeros((L, H, max_nl), dtype=np.int32)
    _LIB.build_paired_head_routes_omp(
        ch_c.ctypes.data, os_c.ctypes.data, an_c.ctypes.data,
        d6_c.ctypes.data, sc_c.ctypes.data, pk_c.ctypes.data,
        int(L), int(H), int(N), int(bool(metric_nearest)),
        nls.ctypes.data, rk.ctypes.data, rv.ctypes.data, pk.ctypes.data, lp.ctypes.data,
        int(max_nl), int(num_threads),
    )
    return nls, rk, rv, pk, max_nl, lp


def solve_vnest_v3_cpu_omp(
    d6: np.ndarray,
    scale_lhk: np.ndarray,
    w_lhn4: np.ndarray,
    avail: np.ndarray,
    roots_lh: np.ndarray,
    anchor_lhk: np.ndarray,
    total_budget_vecs: int,
    l0_dual: bool = True,
    l3_boost: float = 1.0,
    metric_nearest: bool = True,
    num_threads: int = 16,
) -> np.ndarray:
    L, H, K, N, _ = d6.shape
    d6_c = np.ascontiguousarray(d6, dtype=np.float32)
    sc_c = np.ascontiguousarray(scale_lhk, dtype=np.float32)
    w_c = np.ascontiguousarray(w_lhn4, dtype=np.float32)
    av_c = np.ascontiguousarray(avail, dtype=np.uint8)
    rt_c = np.ascontiguousarray(roots_lh, dtype=np.uint8)
    an_c = np.ascontiguousarray(anchor_lhk, dtype=np.uint8)
    out = np.empty((L, H, K, N), dtype=np.uint8)
    _LIB.solve_vnest_v3_omp(
        d6_c.ctypes.data, sc_c.ctypes.data, w_c.ctypes.data,
        av_c.ctypes.data, rt_c.ctypes.data, an_c.ctypes.data,
        int(L), int(H), int(N), int(total_budget_vecs),
        int(bool(l0_dual)), float(l3_boost), int(bool(metric_nearest)),
        out.ctypes.data, int(num_threads),
    )
    return out
