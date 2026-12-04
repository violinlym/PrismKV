"""Python ctypes wrapper for native A100 (sm_80) Pure-BF16 Head-Granular CUDA kernels (liba2kv_head_cuda.so)."""
import ctypes
from pathlib import Path
import torch

_LIB_PATH = Path(__file__).resolve().parent / 'liba2kv_head_cuda.so'
_LIB = ctypes.CDLL(str(_LIB_PATH))

_LIB.launch_append_bf16_head_route.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_int, ctypes.c_int64, ctypes.c_void_p,
]
_LIB.launch_scatter_vec_slab.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_int, ctypes.c_void_p,
]
_LIB.launch_splice_pending_head_routes.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int64, ctypes.c_void_p,
]
_LIB.launch_decode_bf16_head_attn.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_float, ctypes.c_int, ctypes.c_int, ctypes.c_int64, ctypes.c_int,
    ctypes.c_int, ctypes.c_void_p,
]


def cuda_bf16_head_append_route(
    k_new: torch.Tensor,          # [B, 16, 1, 128] bf16 contiguous
    v_new: torch.Tensor,          # [B, 16, 1, 128] bf16 contiguous
    kv_vec_slab: torch.Tensor,    # [MAX_VECS, 128] bf16 contiguous
    write_k_slots: torch.Tensor,  # [B, 16] int32 contiguous
    write_v_slots: torch.Tensor,  # [B, 16] int32 contiguous
    route_k_lr: torch.Tensor,     # [B, 16, MAX_LEN] int32 contiguous
    route_v_lr: torch.Tensor,     # [B, 16, MAX_LEN] int32 contiguous
    live_len_write_l: torch.Tensor,  # [B, 16] int32 contiguous
):
    B = k_new.shape[0]
    stream = torch.cuda.current_stream().cuda_stream
    _LIB.launch_append_bf16_head_route(
        k_new.data_ptr(), v_new.data_ptr(), kv_vec_slab.data_ptr(),
        write_k_slots.data_ptr(), write_v_slots.data_ptr(),
        route_k_lr.data_ptr(), route_v_lr.data_ptr(), live_len_write_l.data_ptr(),
        int(B), int(route_k_lr.shape[2]), stream,
    )


def cuda_scatter_vec_slab(
    src_vecs: torch.Tensor,       # [>=count, 128] bf16 contiguous on CUDA
    slot_ids: torch.Tensor,       # [>=count] int32 contiguous on CUDA
    kv_vec_slab: torch.Tensor,    # [MAX_VECS, 128] bf16 contiguous on CUDA
    count: int,
):
    if count <= 0:
        return
    stream = torch.cuda.current_stream().cuda_stream
    _LIB.launch_scatter_vec_slab(
        src_vecs.data_ptr(), slot_ids.data_ptr(), kv_vec_slab.data_ptr(),
        int(count), stream,
    )


def cuda_splice_pending_head_routes(
    route_k: torch.Tensor,        # [L, 4, B, 16, MAX_LEN] int32 contiguous
    route_v: torch.Tensor,        # [L, 4, B, 16, MAX_LEN] int32 contiguous
    peak_acc: torch.Tensor | None,  # [L, B, 16, MAX_LEN] float32 or None
    pend_k: torch.Tensor,         # [L, 4, B, 16, P] int32 contiguous on CUDA
    pend_v: torch.Tensor,         # [L, 4, B, 16, P] int32 contiguous on CUDA
    nls: torch.Tensor,            # [L, B, 16] int32 contiguous on CUDA
):
    L, _, B, H, P = pend_k.shape
    if P <= 0:
        return
    stream = torch.cuda.current_stream().cuda_stream
    _LIB.launch_splice_pending_head_routes(
        route_k.data_ptr(), route_v.data_ptr(),
        peak_acc.data_ptr() if peak_acc is not None else 0,
        pend_k.data_ptr(), pend_v.data_ptr(), nls.data_ptr(),
        int(L), int(B * H), int(P), int(route_k.shape[4]), stream,
    )


def cuda_bf16_head_decode_attn(
    q: torch.Tensor,              # [B, 16, 1, 128] bf16 contiguous
    kv_vec_slab: torch.Tensor,    # [MAX_VECS, 128] bf16 contiguous
    route_k: torch.Tensor,        # [B, 16, MAX_LEN] int32 contiguous
    route_v: torch.Tensor,        # [B, 16, MAX_LEN] int32 contiguous
    live_len: torch.Tensor,       # [B, 16] int32 contiguous
    ws,
    scaling: float,
    peak_acc: torch.Tensor | None = None,   # [B, 16, MAX_LEN] float32
    mass_acc: torch.Tensor | None = None,   # [B, 16, MAX_LEN] float32
    max_len_for_stats: int | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    B = q.shape[0]
    out_3d = ws.out if out is None else out.squeeze(1)
    write_stats = (peak_acc is not None) and (mass_acc is not None)
    max_len = route_k.shape[2]
    stat_bound = max_len_for_stats if max_len_for_stats is not None else max_len
    stream = torch.cuda.current_stream().cuda_stream

    _LIB.launch_decode_bf16_head_attn(
        q.data_ptr(), kv_vec_slab.data_ptr(),
        route_k.data_ptr(), route_v.data_ptr(), live_len.data_ptr(),
        ws.mid_o.data_ptr(), ws.mid_lse.data_ptr(), ws.global_lse.data_ptr(), out_3d.data_ptr(),
        ws.score_buf_bf16.data_ptr() if write_stats else 0,
        peak_acc.data_ptr() if write_stats else 0,
        mass_acc.data_ptr() if write_stats else 0,
        float(scaling), int(B), int(ws.num_splits), int(max_len), int(stat_bound),
        1 if write_stats else 0, stream,
    )
    return out_3d.unsqueeze(1)
