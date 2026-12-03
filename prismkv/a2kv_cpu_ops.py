"""Python ctypes wrapper for liba2kv_cpu_ops.so + reusable pinned prefill staging pool."""
import ctypes
from pathlib import Path
import numpy as np
import torch

_LIB_PATH = Path(__file__).resolve().parent / 'liba2kv_cpu_ops.so'
_LIB = ctypes.CDLL(str(_LIB_PATH))

_LIB.compute_6pair_relative_bf16_omp.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_int, ctypes.c_int64, ctypes.c_int64, ctypes.c_int,
]
_LIB.compute_6pair_layer_bf16_omp.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_int, ctypes.c_int64, ctypes.c_int64, ctypes.c_int,
]
_LIB.gather_selected_kv_omp.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_int, ctypes.c_int64, ctypes.c_int64, ctypes.c_int,
]
_LIB.allocate_route_gain_fast.argtypes = [
    ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_uint8),
    ctypes.POINTER(ctypes.c_uint8), ctypes.c_int64, ctypes.c_int64,
    ctypes.POINTER(ctypes.c_uint8), ctypes.c_int,
]
_LIB.allocate_route_gain_fast.restype = ctypes.c_int

_LIB.extract_scatter_plan_cpp.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint8, ctypes.c_int, ctypes.c_int,
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
]
_LIB.assign_new_slots_omp.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
]
_LIB.build_prefill_routes_omp.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
]
_LIB.compute_6pair_head_bf16_omp.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_int, ctypes.c_int64, ctypes.c_int64, ctypes.c_int,
]
_LIB.head_a1_roots_omp.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double,
    ctypes.c_void_p, ctypes.c_int,
]
_LIB.build_head_routes_omp.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_int,
]
_LIB.gather_selected_head_kv_omp.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_int, ctypes.c_int64, ctypes.c_int,
]

DEFAULT_OMP_THREADS = 32
SCATTER_CHUNK_SLOTS = 8192  # 8192 * 4 KiB = 32 MB/chunk (2x32 MB = 64 MB temp, allocated only during scatter -> 0 MB peak!)

# Reusable pinned staging buffers to avoid multi-second cudaHostRegister on every prefill()
_PINNED_KV_POOL: list[torch.Tensor] = []
_PINNED_KV_CAP_N: int = 0
_PINNED_KV_LAYERS: int = 24
_PINNED_SCATTER_CACHE: dict[int, tuple] = {}


def get_pinned_kv_buffers(N: int, num_bufs: int = 1, num_layers: int = 24) -> list[torch.Tensor]:
    """Return `num_bufs` reusable contiguous host CPU views of shape [L, 2, 4, 16, N, 128] bf16.

    Uses pinned memory only for compact contexts (<= 8192 tokens at 24L, <= 4096 at 48L, <= 6.4 GiB/worker)
    and pageable host RAM for 16K-64K contexts so multi-GPU workers NEVER trigger Linux THP compact_stall!
    """
    global _PINNED_KV_POOL, _PINNED_KV_CAP_N, _PINNED_KV_LAYERS
    L = int(num_layers)
    use_pin = (N * L <= 8192 * 24)
    need_cap = max(4096, ((N + 4095) // 4096) * 4096)
    if (
        L != _PINNED_KV_LAYERS
        or need_cap > _PINNED_KV_CAP_N
        or (not use_pin and _PINNED_KV_POOL and _PINNED_KV_POOL[0].is_pinned())
    ):
        _PINNED_KV_POOL = []
        _PINNED_KV_CAP_N = need_cap
        _PINNED_KV_LAYERS = L
    elems_cap = L * 2 * 4 * 16 * _PINNED_KV_CAP_N * 128
    while len(_PINNED_KV_POOL) < num_bufs:
        if use_pin:
            try:
                buf = torch.empty((elems_cap,), dtype=torch.bfloat16, pin_memory=True)
            except RuntimeError:
                buf = torch.empty((elems_cap,), dtype=torch.bfloat16, pin_memory=False)
        else:
            buf = torch.empty((elems_cap,), dtype=torch.bfloat16, pin_memory=False)
        _PINNED_KV_POOL.append(buf)
    elems_n = L * 2 * 4 * 16 * N * 128
    return [b[:elems_n].view(L, 2, 4, 16, N, 128) for b in _PINNED_KV_POOL[:num_bufs]]


def clear_pinned_kv_buffers():
    """Release reusable host KV buffers back to OS (prevents 50-100 GB residency across datasets)."""
    global _PINNED_KV_POOL, _PINNED_KV_CAP_N, _PINNED_KV_LAYERS
    _PINNED_KV_POOL = []
    _PINNED_KV_CAP_N = 0
    _PINNED_KV_LAYERS = 0


def get_pinned_scatter_buffers(chunk_slots: int = SCATTER_CHUNK_SLOTS):
    """Return 2 reusable pinned CPU gather buffers ([16, chunk_slots, 128] bf16 + [chunk_slots] int32)."""
    if chunk_slots not in _PINNED_SCATTER_CACHE:
        g0 = torch.empty((16, chunk_slots, 128), dtype=torch.bfloat16, pin_memory=True)
        g1 = torch.empty((16, chunk_slots, 128), dtype=torch.bfloat16, pin_memory=True)
        s0 = torch.empty((chunk_slots,), dtype=torch.int32, pin_memory=True)
        s1 = torch.empty((chunk_slots,), dtype=torch.int32, pin_memory=True)
        _PINNED_SCATTER_CACHE[chunk_slots] = ((g0, g1), (s0, s1))
    return _PINNED_SCATTER_CACHE[chunk_slots]


def compute_6pair_relative_cpu_omp(
    pinned_kv: torch.Tensor,
    N: int,
    num_threads: int = DEFAULT_OMP_THREADS,
) -> np.ndarray:
    """pinned_kv: [24, 2, 4, 16, N_stride, 128] bf16 contiguous -> [24, 2, N, 6] float32."""
    L = pinned_kv.shape[0]
    N_stride = pinned_kv.shape[4]
    out = np.empty((L, 2, N, 6), dtype=np.float32)
    _LIB.compute_6pair_relative_bf16_omp(
        pinned_kv.data_ptr(), out.ctypes.data,
        int(L), int(N), int(N_stride), int(num_threads),
    )
    return out


def compute_6pair_layer_cpu_omp(
    pinned_kv: torch.Tensor,
    residual_out: np.ndarray,
    layer_l: int,
    N: int,
    num_threads: int = DEFAULT_OMP_THREADS,
):
    """Compute exact 6-pair residuals for a single layer `layer_l` directly into residual_out[layer_l]."""
    N_stride = pinned_kv.shape[4]
    _LIB.compute_6pair_layer_bf16_omp(
        pinned_kv.data_ptr(), residual_out.ctypes.data,
        int(layer_l), int(N), int(N_stride), int(num_threads),
    )


def gather_selected_kv_cpu_omp(
    pinned_kv: torch.Tensor,
    dst_pinned: torch.Tensor,
    src_grp: np.ndarray,
    src_tok: np.ndarray,
    dst_stride: int | None = None,
    num_threads: int = DEFAULT_OMP_THREADS,
):
    """Gather `len(src_grp)` vectors into dst_pinned [16, dst_stride, 128] bf16."""
    count = len(src_grp)
    if count == 0:
        return
    N_stride = pinned_kv.shape[4]
    ds = int(dst_stride) if dst_stride is not None else int(dst_pinned.shape[1])
    _LIB.gather_selected_kv_omp(
        pinned_kv.data_ptr(), dst_pinned.data_ptr(),
        src_grp.ctypes.data, src_tok.ctypes.data,
        int(count), int(N_stride), ds, int(num_threads),
    )


def allocate_route_gain_fast(
    costs_np: np.ndarray,
    avail_np: np.ndarray,
    live_np: np.ndarray,
    extra_slots: int,
    num_threads: int = 32,
) -> np.ndarray:
    c = np.ascontiguousarray(costs_np.reshape(-1, 6), dtype=np.float32)
    a = np.ascontiguousarray(avail_np.reshape(-1), dtype=np.uint8)
    l = np.ascontiguousarray(live_np.reshape(-1), dtype=np.uint8)
    out = np.empty(len(a), dtype=np.uint8)
    used = _LIB.allocate_route_gain_fast(
        c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        a.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        l.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        len(a), int(extra_slots),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        int(num_threads),
    )
    if used < 0:
        raise RuntimeError(f'Fast C++ route-gain allocator error: {used}')
    return out.reshape(avail_np.shape)


def extract_scatter_plan_cpp(
    chosen: np.ndarray,           # [L, 2, N] uint8 contiguous
    inplace_sids: np.ndarray,     # [4, L, 2, N] int32 contiguous
    inplace_loop_mask: int,
):
    L, _, N = chosen.shape
    own_slots = np.empty((L, 2, N, 4), dtype=np.int32)
    n_in_loops = bin(inplace_loop_mask & 15).count('1')
    n_out_loops = 4 - n_in_loops
    freed_buf = np.empty(max(1, n_in_loops * L * 2 * N), dtype=np.int32)
    src_grp_buf = np.empty(max(1, n_out_loops * L * 2 * N), dtype=np.int32)
    src_tok_buf = np.empty(max(1, n_out_loops * L * 2 * N), dtype=np.int32)
    counts = np.zeros(2, dtype=np.int32)
    _LIB.extract_scatter_plan_cpp(
        chosen.ctypes.data, inplace_sids.ctypes.data, int(inplace_loop_mask), int(L), int(N),
        own_slots.ctypes.data, freed_buf.ctypes.data, src_grp_buf.ctypes.data,
        src_tok_buf.ctypes.data, counts.ctypes.data,
    )
    n_freed, n_need = int(counts[0]), int(counts[1])
    return own_slots, freed_buf[:n_freed], src_grp_buf[:n_need], src_tok_buf[:n_need]


def assign_new_slots_omp(
    own_slots: np.ndarray,
    src_grp: np.ndarray,
    src_tok: np.ndarray,
    new_sids: np.ndarray,
):
    n_need = len(src_grp)
    if n_need == 0:
        return
    N = own_slots.shape[2]
    _LIB.assign_new_slots_omp(
        own_slots.ctypes.data, src_grp.ctypes.data, src_tok.ctypes.data,
        new_sids.ctypes.data, int(n_need), int(N),
    )


def build_prefill_routes_omp(
    chosen: np.ndarray,
    own_slots: np.ndarray,
    peak_in: np.ndarray | None,
):
    L, _, N = chosen.shape
    # Max live length per layer cannot exceed N; compute exact max_nl fast via count
    live_counts = np.count_nonzero((chosen[:, 0, :] & 8) != 0, axis=1)
    max_nl = int(live_counts.max()) if L > 0 else 0
    nls = np.empty((L,), dtype=np.int32)
    rk = np.zeros((L, 4, max_nl), dtype=np.int32)
    rv = np.zeros((L, 4, max_nl), dtype=np.int32)
    pk = np.zeros((L, max_nl), dtype=np.float32) if peak_in is not None else None
    live_pos = np.empty((L, max_nl), dtype=np.int32)
    if max_nl > 0:
        _LIB.build_prefill_routes_omp(
            chosen.ctypes.data, own_slots.ctypes.data,
            peak_in.ctypes.data if peak_in is not None else 0,
            int(L), int(N), int(max_nl),
            nls.ctypes.data, rk.ctypes.data, rv.ctypes.data,
            pk.ctypes.data if pk is not None else 0,
            live_pos.ctypes.data,
        )
    else:
        nls.fill(0)
    live_pos_to_log = [live_pos[l, :int(nls[l])].copy() for l in range(L)]
    return nls, rk, rv, pk, max_nl, live_pos_to_log


def compute_6pair_head_cpu_omp(
    pinned_kv: torch.Tensor,
    N: int,
    num_threads: int = DEFAULT_OMP_THREADS,
) -> np.ndarray:
    """pinned_kv: [24, 2, 4, 16, N_stride, 128] bf16 -> [24, 16, 2, N, 6] float32."""
    L = pinned_kv.shape[0]
    N_stride = pinned_kv.shape[4]
    out = np.empty((L, 16, 2, N, 6), dtype=np.float32)
    _LIB.compute_6pair_head_bf16_omp(
        pinned_kv.data_ptr(), out.ctypes.data,
        int(L), int(N), int(N_stride), int(num_threads),
    )
    return out


def head_a1_roots_cpu_omp(
    avail_k: np.ndarray,      # [L, H, N] uint8 contiguous
    score_h: np.ndarray,      # [L, H, N] float32 contiguous (peak_h or mass_h)
    cov_cum: np.ndarray,      # [L, H, N] float64 contiguous
    recent: int,
    tau: float,
    num_threads: int = 32,
) -> np.ndarray:
    L, H, N = avail_k.shape
    a = np.ascontiguousarray(avail_k, dtype=np.uint8)
    s = np.ascontiguousarray(score_h, dtype=np.float32)
    c = np.ascontiguousarray(cov_cum, dtype=np.float64)
    out = np.empty((L, H, N), dtype=np.uint8)
    _LIB.head_a1_roots_omp(
        a.ctypes.data, s.ctypes.data, c.ctypes.data,
        int(L * H), int(N), int(recent), float(tau), out.ctypes.data, int(num_threads),
    )
    return out


def build_head_routes_cpu_omp(
    chosen: np.ndarray,       # [L, H, 2, N] uint8 contiguous
    own_slots: np.ndarray,    # [L, H, 2, N, 4] int32 contiguous
    peak_in: np.ndarray | None,  # [L, H, N] float32 contiguous
    num_threads: int = 32,
):
    L, H, _, N = chosen.shape
    live_counts = np.count_nonzero((chosen[:, :, 0, :] & 8) != 0, axis=2)
    max_nl = int(live_counts.max()) if L > 0 else 0
    nls = np.empty((L, H), dtype=np.int32)
    rk = np.zeros((L, 4, H, max_nl), dtype=np.int32)
    rv = np.zeros((L, 4, H, max_nl), dtype=np.int32)
    pk = np.zeros((L, H, max_nl), dtype=np.float32) if peak_in is not None else None
    live_pos = np.empty((L, H, max_nl), dtype=np.int32)
    if max_nl > 0:
        _LIB.build_head_routes_omp(
            chosen.ctypes.data, own_slots.ctypes.data,
            peak_in.ctypes.data if peak_in is not None else 0,
            int(L), int(H), int(N), int(max_nl),
            nls.ctypes.data, rk.ctypes.data, rv.ctypes.data,
            pk.ctypes.data if pk is not None else 0,
            live_pos.ctypes.data, int(num_threads),
        )
    else:
        nls.fill(0)
    return nls, rk, rv, pk, max_nl, live_pos


def gather_selected_head_kv_cpu_omp(
    pinned_kv: torch.Tensor,
    dst_pinned: torch.Tensor,
    src_lkrh: np.ndarray,
    src_tok: np.ndarray,
    num_threads: int = 32,
):
    count = len(src_lkrh)
    if count == 0:
        return
    N_stride = pinned_kv.shape[4]
    _LIB.gather_selected_head_kv_omp(
        pinned_kv.data_ptr(), dst_pinned.data_ptr(),
        src_lkrh.ctypes.data, src_tok.ctypes.data,
        int(count), int(N_stride), int(num_threads),
    )
