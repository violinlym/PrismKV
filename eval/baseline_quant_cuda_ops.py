"""Python ctypes wrapper for native A100 (sm_80) LoopKV-M & FlashLoop CUDA C++ kernels."""
import ctypes
from pathlib import Path
import torch

_LIB_PATH = Path(__file__).resolve().parent / 'libbaseline_quant_cuda.so'
_LIB = ctypes.CDLL(str(_LIB_PATH))

_LIB.launch_loopkv_decode_cuda.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_float, ctypes.c_float,
    ctypes.c_int, ctypes.c_int64, ctypes.c_int64,
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
]

_LIB.launch_flashloop_dense_cuda.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_float, ctypes.c_int, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
    ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
]

_LIB.launch_flashloop_sel_v1_cuda.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_int, ctypes.c_int64, ctypes.c_int, ctypes.c_void_p,
]

_LIB.launch_flashloop_sparse_delta_cuda.argtypes = [
    ctypes.c_void_p,
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_float, ctypes.c_int, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
    ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
]


def recommend_quant_splits(B: int, n_units: int, min_units_per_split: int = 8) -> int:
    """Wave-balanced A100 (108 SMs, H=16) Split-K selector maximizing HBM latency hiding."""
    base_ctas = B * 16
    target = 1296 if n_units >= 128 else (648 if n_units >= 32 else 324)
    max_by_work = max(1, n_units // max(1, min_units_per_split))
    if base_ctas >= target:
        return 1
    raw = max(1, (target + base_ctas - 1) // base_ctas)
    return min(32, max_by_work, raw)


def cuda_loopkv_decode(
    q: torch.Tensor, ex_k: torch.Tensor, ex_v: torch.Tensor,
    qk: torch.Tensor, sk: torch.Tensor, zk: torch.Tensor,
    qv_hi: torch.Tensor, qv_lo: torch.Tensor | None, sv: torch.Tensor, zv: torch.Tensor,
    nel: torch.Tensor, npages: torch.Tensor,
    mid_o: torch.Tensor, mid_m: torch.Tensor, mid_l: torch.Tensor, out: torch.Tensor,
    scale: float, v_tau_log: float, ex_stride: int, max_pages: int,
    num_splits: int, bits: int, do_vprec: bool,
):
    stream = torch.cuda.current_stream(q.device).cuda_stream
    _LIB.launch_loopkv_decode_cuda(
        q.data_ptr(), ex_k.data_ptr(), ex_v.data_ptr(),
        qk.data_ptr(), sk.data_ptr(), zk.data_ptr(),
        qv_hi.data_ptr(), (qv_lo.data_ptr() if qv_lo is not None else 0),
        sv.data_ptr(), zv.data_ptr(),
        nel.data_ptr(), npages.data_ptr(),
        mid_o.data_ptr(), mid_m.data_ptr(), mid_l.data_ptr(), out.data_ptr(),
        float(scale), float(v_tau_log),
        int(q.shape[0]), int(ex_stride), int(max_pages),
        int(num_splits), int(bits), int(1 if do_vprec else 0), stream,
    )


def cuda_flashloop_dense(
    q: torch.Tensor, res_k: torch.Tensor, res_v: torch.Tensor,
    qk: torch.Tensor, sk: torch.Tensor, zk: torch.Tensor,
    qv: torch.Tensor, sv: torch.Tensor, zv: torch.Tensor,
    nres: torch.Tensor, ng: torch.Tensor,
    scores_bf16: torch.Tensor | None,
    mid_o: torch.Tensor, mid_m: torch.Tensor, mid_l: torch.Tensor, out: torch.Tensor,
    global_m: torch.Tensor | None, global_l: torch.Tensor | None,
    scale: float, res_stride: int, max_g: int, score_stride: int,
    num_splits: int, write_scores: bool,
):
    stream = torch.cuda.current_stream(q.device).cuda_stream
    _LIB.launch_flashloop_dense_cuda(
        q.data_ptr(), res_k.data_ptr(), res_v.data_ptr(),
        qk.data_ptr(), sk.data_ptr(), zk.data_ptr(),
        qv.data_ptr(), sv.data_ptr(), zv.data_ptr(),
        nres.data_ptr(), ng.data_ptr(),
        (scores_bf16.data_ptr() if scores_bf16 is not None else 0),
        mid_o.data_ptr(), mid_m.data_ptr(), mid_l.data_ptr(), out.data_ptr(),
        (global_m.data_ptr() if global_m is not None else 0),
        (global_l.data_ptr() if global_l is not None else 0),
        float(scale), int(q.shape[0]), int(res_stride), int(max_g), int(score_stride),
        int(num_splits), int(1 if write_scores else 0), stream,
    )


def cuda_flashloop_sel_v1(
    qv1: torch.Tensor, sv1: torch.Tensor, zv1: torch.Tensor,
    top_idx: torch.Tensor, top_sc: torch.Tensor,
    global_m: torch.Tensor, global_l: torch.Tensor,
    mass_out: torch.Tensor, sel_out: torch.Tensor,
    max_g: int, max_bud: int,
):
    stream = torch.cuda.current_stream(qv1.device).cuda_stream
    _LIB.launch_flashloop_sel_v1_cuda(
        qv1.data_ptr(), sv1.data_ptr(), zv1.data_ptr(),
        top_idx.data_ptr(), top_sc.data_ptr(),
        global_m.data_ptr(), global_l.data_ptr(),
        mass_out.data_ptr(), sel_out.data_ptr(),
        int(qv1.shape[0]), int(max_g), int(max_bud), stream,
    )


def cuda_flashloop_sparse_delta(
    q: torch.Tensor,
    qk1: torch.Tensor, sk1: torch.Tensor, zk1: torch.Tensor,
    qv1: torch.Tensor, sv1: torch.Tensor, zv1: torch.Tensor,
    qkd: torch.Tensor, skd: torch.Tensor, zkd: torch.Tensor,
    qvd: torch.Tensor, svd: torch.Tensor, zvd: torch.Tensor,
    rank_map: torch.Tensor, top_idx: torch.Tensor,
    mass_in: torch.Tensor, sel_in: torch.Tensor,
    mid_o: torch.Tensor, mid_m: torch.Tensor, mid_l: torch.Tensor, delta_out: torch.Tensor,
    scale: float, max_g1: int, max_gd: int, max_t: int, max_bud: int, num_splits: int,
):
    stream = torch.cuda.current_stream(q.device).cuda_stream
    _LIB.launch_flashloop_sparse_delta_cuda(
        q.data_ptr(),
        qk1.data_ptr(), sk1.data_ptr(), zk1.data_ptr(),
        qv1.data_ptr(), sv1.data_ptr(), zv1.data_ptr(),
        qkd.data_ptr(), skd.data_ptr(), zkd.data_ptr(),
        qvd.data_ptr(), svd.data_ptr(), zvd.data_ptr(),
        rank_map.data_ptr(), top_idx.data_ptr(),
        mass_in.data_ptr(), sel_in.data_ptr(),
        mid_o.data_ptr(), mid_m.data_ptr(), mid_l.data_ptr(), delta_out.data_ptr(),
        float(scale), int(q.shape[0]), int(max_g1), int(max_gd), int(max_t),
        int(max_bud), int(num_splits), stream,
    )
