"""Python ctypes wrapper for native A100 (sm_80) Pure-BF16 CUDA kernels (liba2kv_bf16_cuda.so)."""
import ctypes
from pathlib import Path
import torch

_LIB_PATH = Path(__file__).resolve().parent / 'liba2kv_bf16_cuda.so'
_LIB = ctypes.CDLL(str(_LIB_PATH))

_LIB.launch_append_bf16_route.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_int, ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p,
]
_LIB.launch_append_bf16_direct.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_void_p, ctypes.c_int, ctypes.c_int64, ctypes.c_void_p,
]
_LIB.launch_splice_pending_routes.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int64, ctypes.c_void_p,
]
_LIB.launch_scatter_hm_slab.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_int, ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p,
]
_LIB.launch_decode_bf16_attn.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_float,
    ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.c_int64, ctypes.c_int64, ctypes.c_int,
    ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
]


def recommend_bf16_splits(batch_size: int, max_len: int = 8192) -> int:
    """A100 (108 SMs, H=16) wave-balanced Split-K selector across 4K-64K and B=1..44."""
    base_ctas = batch_size * 16
    if base_ctas >= 540:  # B >= 34 (e.g., 4K B=42/44)
        return 3 if max_len >= 3072 else 1
    if base_ctas >= 320:  # B in 20..33 (e.g., 4K B=22, 8K B=22)
        return 4 if max_len <= 5120 else 6
    max_sp = max(1, min(27, max_len // 512))
    target_ctas = 864 if max_len >= 24576 else (648 if max_len >= 12288 else 432)
    best_sp, best_score = 1, 1e9
    for sp in range(1, max_sp + 1):
        ctas = base_ctas * sp
        waves = (ctas + 107) // 108
        eff = ctas / (waves * 108.0)
        under = max(0.0, (target_ctas - ctas) / float(target_ctas)) * 0.45
        merge_pen = (sp / 32.0) * (1024.0 / max(max_len, 1024)) * 0.15
        score = (1.0 - eff) + under + merge_pen
        if score < best_score:
            best_score = score
            best_sp = sp
    return best_sp


def cuda_bf16_append_route(
    k_new: torch.Tensor,
    v_new: torch.Tensor,
    kv_slab_hm: torch.Tensor,
    write_k_slots: torch.Tensor,
    write_v_slots: torch.Tensor,
    route_k_lr: torch.Tensor,
    route_v_lr: torch.Tensor,
    live_len_write_l: torch.Tensor,
):
    B = k_new.shape[0]
    stream = torch.cuda.current_stream().cuda_stream
    _LIB.launch_append_bf16_route(
        k_new.data_ptr(), v_new.data_ptr(), kv_slab_hm.data_ptr(),
        write_k_slots.data_ptr(), write_v_slots.data_ptr(),
        route_k_lr.data_ptr(), route_v_lr.data_ptr(), live_len_write_l.data_ptr(),
        B, kv_slab_hm.shape[1], route_k_lr.shape[1], stream,
    )


def cuda_bf16_append_direct(
    k_new: torch.Tensor,
    v_new: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    write_pos: torch.Tensor,
):
    B = k_new.shape[0]
    stream = torch.cuda.current_stream().cuda_stream
    _LIB.launch_append_bf16_direct(
        k_new.data_ptr(), v_new.data_ptr(), k_cache.data_ptr(), v_cache.data_ptr(),
        write_pos.data_ptr(), B, k_cache.shape[2], stream,
    )


def cuda_splice_pending_routes(
    route_k: torch.Tensor,        # [L, 4, B, MAX_LEN] int32 contiguous
    route_v: torch.Tensor,        # [L, 4, B, MAX_LEN] int32 contiguous
    peak_acc: torch.Tensor | None,  # [L, B, MAX_LEN] float32 or None
    pend_k: torch.Tensor,         # [L, 4, B, P] int32 contiguous on CUDA
    pend_v: torch.Tensor,         # [L, 4, B, P] int32 contiguous on CUDA
    nls: torch.Tensor,            # [L, B] int32 contiguous on CUDA
):
    L, _, B, P = pend_k.shape
    if P <= 0:
        return
    stream = torch.cuda.current_stream().cuda_stream
    _LIB.launch_splice_pending_routes(
        route_k.data_ptr(), route_v.data_ptr(),
        peak_acc.data_ptr() if peak_acc is not None else 0,
        pend_k.data_ptr(), pend_v.data_ptr(), nls.data_ptr(),
        L, B, P, route_k.shape[3], stream,
    )


def cuda_scatter_hm_slab(
    src_hm: torch.Tensor,         # [16, STRIDE_M, 128] bf16 contiguous on CUDA
    slot_ids: torch.Tensor,       # [>=count] int32 contiguous on CUDA
    kv_slab_hm: torch.Tensor,     # [16, MAX_SLOTS, 128] bf16 contiguous on CUDA
    count: int,
):
    if count <= 0:
        return
    stream = torch.cuda.current_stream().cuda_stream
    _LIB.launch_scatter_hm_slab(
        src_hm.data_ptr(), slot_ids.data_ptr(), kv_slab_hm.data_ptr(),
        int(count), src_hm.shape[1], kv_slab_hm.shape[1], stream,
    )


def cuda_bf16_decode_attn(
    q: torch.Tensor,
    kv_slab_hm: torch.Tensor,
    route_k: torch.Tensor,
    route_v: torch.Tensor,
    live_len: torch.Tensor,
    ws,
    scaling: float,
    peak_acc: torch.Tensor = None,
    mass_acc: torch.Tensor = None,
    max_len_for_stats: int = None,
    out: torch.Tensor = None,
) -> torch.Tensor:
    B, H, _, _ = q.shape
    out_3d = ws.out if out is None else out.squeeze(1)
    write_stats = (mass_acc is not None)
    max_len = route_k.shape[1]
    stat_bound = max_len_for_stats if max_len_for_stats is not None else max_len
    stream = torch.cuda.current_stream().cuda_stream

    _LIB.launch_decode_bf16_attn(
        q.data_ptr(), kv_slab_hm.data_ptr(), kv_slab_hm.data_ptr(),
        route_k.data_ptr(), route_v.data_ptr(), live_len.data_ptr(),
        ws.mid_o.data_ptr(), ws.mid_lse.data_ptr(), ws.global_lse.data_ptr(), out_3d.data_ptr(),
        ws.score_buf_bf16.data_ptr() if write_stats else 0,
        peak_acc.data_ptr() if (write_stats and peak_acc is not None) else 0,
        mass_acc.data_ptr() if write_stats else 0,
        float(scaling),
        B, H, ws.num_splits,
        kv_slab_hm.shape[1], max_len, int(stat_bound),
        0, 1 if write_stats else 0, stream,
    )
    return out_3d.unsqueeze(1)


def cuda_bf16_full_decode_attn(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    seq_len: torch.Tensor,
    ws,
    scaling: float,
    out: torch.Tensor = None,
) -> torch.Tensor:
    B, H, _, _ = q.shape
    out_3d = ws.out if out is None else out.squeeze(1)
    max_len = k_cache.shape[2]
    stream = torch.cuda.current_stream().cuda_stream

    _LIB.launch_decode_bf16_attn(
        q.data_ptr(), k_cache.data_ptr(), v_cache.data_ptr(),
        0, 0, seq_len.data_ptr(),
        ws.mid_o.data_ptr(), ws.mid_lse.data_ptr(), ws.global_lse.data_ptr(), out_3d.data_ptr(),
        0, 0, 0,
        float(scaling),
        B, H, ws.num_splits,
        0, max_len, 0,
        1, 0, stream,
    )
    return out_3d.unsqueeze(1)
