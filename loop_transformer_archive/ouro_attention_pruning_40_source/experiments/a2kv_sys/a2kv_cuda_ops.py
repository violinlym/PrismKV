"""Python ctypes wrapper for native A100 sm_80 CUDA kernels (liba2kv_cuda.so)."""
import ctypes
from pathlib import Path
import torch

from a2kv_kernels import (
    DecodeWorkspace,
    _decode_splitk_stage2_merge_kernel,
    _decode_stats_reduce_kernel,
)
import triton

_LIB = ctypes.CDLL(str(Path(__file__).with_name('liba2kv_cuda.so')))

_LIB.launch_decode_quant_stage1.argtypes = [
    ctypes.c_void_p,                              # Q
    ctypes.c_void_p, ctypes.c_void_p,             # K_slab, K_sm
    ctypes.c_void_p, ctypes.c_void_p,             # V_slab, V_sm
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,  # Route_k, Route_v, Live_len
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,  # Mid_O, Mid_LSE, Score_buf
    ctypes.c_float,                               # scale
    ctypes.c_int, ctypes.c_int, ctypes.c_int,     # B, H, NUM_SPLITS
    ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,  # KS, VS, MAX_LEN
    ctypes.c_int, ctypes.c_int,                   # k_is_int4, write_scores
    ctypes.c_void_p,                              # stream_ptr
]

_LIB.launch_quant_append.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p,             # K_new, V_new
    ctypes.c_void_p, ctypes.c_void_p,             # K_slab, K_sm
    ctypes.c_void_p, ctypes.c_void_p,             # V_slab, V_sm
    ctypes.c_void_p, ctypes.c_void_p,             # Write_k, Write_v
    ctypes.c_void_p, ctypes.c_void_p,             # Route_k, Route_v
    ctypes.c_void_p,                              # Live_len
    ctypes.c_int, ctypes.c_int,                   # B, H
    ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,  # KS, VS, MAX_LEN
    ctypes.c_int, ctypes.c_void_p,                # k_is_int4, stream_ptr
]


def quantize_for_cuda_g64(x: torch.Tensor, bits: int):
    """Quantize [H, M, 128] bf16 -> (packed [H, M, 16 or 32] int32, sm [H, 4, M] fp16) matching lane*8 packing."""
    H, M, D = x.shape
    assert D == 128
    qmax = 15.0 if bits == 4 else 255.0
    x_lo = x[:, :, :64].float()
    x_hi = x[:, :, 64:].float()

    mn_lo = x_lo.amin(dim=-1)
    mx_lo = x_lo.amax(dim=-1)
    sc_lo = ((mx_lo - mn_lo) / qmax).clamp_min(1e-6).to(torch.float16)
    mn_lo_h = mn_lo.to(torch.float16)

    mn_hi = x_hi.amin(dim=-1)
    mx_hi = x_hi.amax(dim=-1)
    sc_hi = ((mx_hi - mn_hi) / qmax).clamp_min(1e-6).to(torch.float16)
    mn_hi_h = mn_hi.to(torch.float16)

    q_lo = torch.round((x_lo - mn_lo_h.float().unsqueeze(-1)) / sc_lo.float().unsqueeze(-1)).clamp(0.0, qmax).to(torch.int32)
    q_hi = torch.round((x_hi - mn_hi_h.float().unsqueeze(-1)) / sc_hi.float().unsqueeze(-1)).clamp(0.0, qmax).to(torch.int32)
    q_all = torch.cat([q_lo, q_hi], dim=-1)  # [H, M, 128] int32

    sm = torch.stack([sc_lo, mn_lo_h, sc_hi, mn_hi_h], dim=1).contiguous()  # [H, 4, M] fp16

    if bits == 4:
        # Pack 8 consecutive 4-bit values into each int32: [H, M, 16, 8] -> [H, M, 16] int32
        q8 = q_all.view(H, M, 16, 8)
        shifts = torch.arange(0, 32, 4, device=x.device, dtype=torch.int32)
        packed = (q8 << shifts).sum(dim=-1, dtype=torch.int32).contiguous()
        return packed, sm
    else:
        # Pack 4 consecutive 8-bit values into each int32: [H, M, 32, 4] -> [H, M, 32] int32
        q4 = q_all.view(H, M, 32, 4)
        shifts = torch.arange(0, 32, 8, device=x.device, dtype=torch.int32)
        packed = (q4 << shifts).sum(dim=-1, dtype=torch.int32).contiguous()
        return packed, sm


def dequantize_from_cuda_g64(packed: torch.Tensor, sm: torch.Tensor, bits: int) -> torch.Tensor:
    """Dequantize [H, M, 16 or 32] int32 + sm [H, 4, M] fp16 -> [H, M, 128] float32 (for residual computation)."""
    H, M = packed.shape[0], packed.shape[1]
    if bits == 4:
        shifts = torch.arange(0, 32, 4, device=packed.device, dtype=torch.int32)
        q = ((packed.unsqueeze(-1) >> shifts) & 0xF).to(torch.float32).view(H, M, 128)
    else:
        shifts = torch.arange(0, 32, 8, device=packed.device, dtype=torch.int32)
        q = ((packed.unsqueeze(-1) >> shifts) & 0xFF).to(torch.float32).view(H, M, 128)
    sc_lo = sm[:, 0, :].float().unsqueeze(-1)
    mn_lo = sm[:, 1, :].float().unsqueeze(-1)
    sc_hi = sm[:, 2, :].float().unsqueeze(-1)
    mn_hi = sm[:, 3, :].float().unsqueeze(-1)
    out = torch.empty((H, M, 128), device=packed.device, dtype=torch.float32)
    out[:, :, :64] = q[:, :, :64] * sc_lo + mn_lo
    out[:, :, 64:] = q[:, :, 64:] * sc_hi + mn_hi
    return out


def cuda_quant_append(k_new, v_new, k_slab, k_sm, v_slab, v_sm,
                      write_k, write_v, route_k_lr, route_v_lr, live_len_l, k_is_int4: bool):
    B, H, _, _ = k_new.shape
    KS = k_slab.shape[1]
    VS = v_slab.shape[1]
    MAX_LEN = route_k_lr.shape[1]
    stream_ptr = torch.cuda.current_stream().cuda_stream
    _LIB.launch_quant_append(
        k_new.data_ptr(), v_new.data_ptr(),
        k_slab.data_ptr(), k_sm.data_ptr(),
        v_slab.data_ptr(), v_sm.data_ptr(),
        write_k.data_ptr(), write_v.data_ptr(),
        route_k_lr.data_ptr(), route_v_lr.data_ptr(),
        live_len_l.data_ptr(),
        B, H, KS, VS, MAX_LEN, int(k_is_int4), stream_ptr,
    )


def cuda_quant_decode_attn(
    q,
    k_slab, k_sm,
    v_slab, v_sm,
    route_k, route_v, live_len,
    workspace: DecodeWorkspace,
    scaling: float,
    k_is_int4: bool,
    peak_acc=None,
    mass_acc=None,
    max_len_for_stats=None,
):
    B, H, _, D = q.shape
    KS = k_slab.shape[1]
    VS = v_slab.shape[1]
    MAX_LEN = route_k.shape[1]
    write_stats = (peak_acc is not None) and (mass_acc is not None)
    num_splits = workspace.num_splits
    stream_ptr = torch.cuda.current_stream().cuda_stream

    _LIB.launch_decode_quant_stage1(
        q.data_ptr(),
        k_slab.data_ptr(), k_sm.data_ptr(),
        v_slab.data_ptr(), v_sm.data_ptr(),
        route_k.data_ptr(), route_v.data_ptr(), live_len.data_ptr(),
        workspace.mid_o.data_ptr(), workspace.mid_lse.data_ptr(), workspace.score_buf.data_ptr(),
        float(scaling),
        B, H, num_splits, KS, VS, MAX_LEN,
        int(k_is_int4), int(write_stats), stream_ptr,
    )

    out_3d = workspace.out
    _decode_splitk_stage2_merge_kernel[(B, H)](
        workspace.mid_o, workspace.mid_lse, out_3d, workspace.global_lse,
        workspace.mid_o.stride(0), workspace.mid_o.stride(1), workspace.mid_o.stride(2), workspace.mid_o.stride(3),
        workspace.mid_lse.stride(0), workspace.mid_lse.stride(1), workspace.mid_lse.stride(2),
        out_3d.stride(0), out_3d.stride(1), out_3d.stride(2),
        workspace.global_lse.stride(0), workspace.global_lse.stride(1),
        NUM_SPLITS=num_splits, HEAD_DIM=D, SAVE_GLOBAL_LSE=write_stats,
        num_warps=4,
    )

    if write_stats:
        stat_bound = max_len_for_stats if max_len_for_stats is not None else MAX_LEN
        STAT_BN = 128
        _decode_stats_reduce_kernel[(B, triton.cdiv(stat_bound, STAT_BN))](
            workspace.score_buf, workspace.global_lse, live_len,
            peak_acc, mass_acc,
            workspace.score_buf.stride(0), workspace.score_buf.stride(1), workspace.score_buf.stride(2),
            workspace.global_lse.stride(0), workspace.global_lse.stride(1),
            peak_acc.stride(0), peak_acc.stride(1),
            NUM_HEADS=H, BLOCK_N=STAT_BN, WEIGHT_SCALE=1.0 / (4.0 * H),
            num_warps=4,
        )

    return out_3d.unsqueeze(1)
