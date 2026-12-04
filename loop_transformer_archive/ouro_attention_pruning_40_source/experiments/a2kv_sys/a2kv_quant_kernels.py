"""Ultra-Fast Algebraic-Folded Asymmetric-Quantized Triton Kernels for A2KV (K8V4 & K4V4).

Hardware-Aware Optimizations on NVIDIA A100:
  1. SoA Scale/Min Layout [H, 4, MAX_SLOTS] fp16 (sc_lo, mn_lo, sc_hi, mn_hi):
     64 consecutive root tokens load all 64 scales in ONE single 128B coalesced cache line!
  2. Half-Packed INT4 Layout [H, MAX_SLOTS, 64] uint8 (lo nibble = 0..63, hi nibble = 64..127):
     Zero bit-shuffling, zero tl.where group branches, 64B coalesced vector loads per token.
  3. Algebraic Scale/Zero-Point Folding (Zero Per-Element Dequant FMA!):
     - Keys:   sum_j q_j (m + s*c_j) = m * sum(q) + s * sum(q * c)
     - Values: sum_t p_t (m_t + s_t*c_{t,j}) = sum(p_t m_t) + sum((p_t s_t) * c_{t,j})
  4. Supports both K8V4 (Dual-Axis Asymmetric: lossless INT8 K + compact INT4 V) and K4V4 (ultra-compact).
"""
import torch
import triton
import triton.language as tl

from a2kv_kernels import (
    DecodeWorkspace,
    _decode_splitk_stage2_merge_kernel,
    _decode_stats_reduce_kernel,
)


# ==============================================================================
# 1. Vectorized Prefill Quantizer (2 groups of 64, SoA [H, 4, M] fp16)
# ==============================================================================
def quantize_tensor_g64(x: torch.Tensor, bits: int):
    """Quantize [H, M, 128] bf16 into (packed uint8, sm [H, 4, M] fp16)."""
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

    q_lo = torch.round((x_lo - mn_lo_h.float().unsqueeze(-1)) / sc_lo.float().unsqueeze(-1)).clamp(0.0, qmax).to(torch.uint8)
    q_hi = torch.round((x_hi - mn_hi_h.float().unsqueeze(-1)) / sc_hi.float().unsqueeze(-1)).clamp(0.0, qmax).to(torch.uint8)

    sm = torch.stack([sc_lo, mn_lo_h, sc_hi, mn_hi_h], dim=1).contiguous()  # [H, 4, M]
    if bits == 4:
        packed = (q_lo | (q_hi << 4)).contiguous()  # [H, M, 64]
        return packed, sm
    return torch.cat([q_lo, q_hi], dim=-1).contiguous(), sm  # [H, M, 128]


# ==============================================================================
# 2. Fused Quantize-on-Append + Route Update (CUDA Graph safe!)
# ==============================================================================
@triton.jit
def _quant_append_g64_kernel(
    K_new_ptr, V_new_ptr,                 # [B, H, 128] bf16
    K_slab_ptr, K_sm_ptr,                 # K: [H, KS, 128 or 64] uint8; K_sm: [H, 4, KS] fp16
    V_slab_ptr, V_sm_ptr,                 # V: [H, VS, 64] uint8;        V_sm: [H, 4, VS] fp16
    Write_k_slots_ptr, Write_v_slots_ptr, # [B] int32
    Route_k_ptr, Route_v_ptr,             # [B, MAX_LEN] int32
    Live_len_ptr,                         # [B] int32
    stride_kn_b, stride_kn_h,
    stride_vn_b, stride_vn_h,
    stride_ks_h, stride_ks_s,
    stride_ksm_h, stride_ksm_g,
    stride_vs_h, stride_vs_s,
    stride_vsm_h, stride_vsm_g,
    stride_rt_b, stride_rt_t,
    K_IS_INT4: tl.constexpr,
):
    pid_b = tl.program_id(0).to(tl.int64)
    pid_h = tl.program_id(1).to(tl.int64)

    ks = tl.load(Write_k_slots_ptr + pid_b).to(tl.int64)
    vs = tl.load(Write_v_slots_ptr + pid_b).to(tl.int64)
    pos = tl.load(Live_len_ptr + pid_b).to(tl.int64)
    offs = tl.arange(0, 64).to(tl.int64)

    # --- K (lo 0..63, hi 64..127) ---
    k_base = K_new_ptr + pid_b * stride_kn_b + pid_h * stride_kn_h
    k_lo = tl.load(k_base + offs).to(tl.float32)
    k_hi = tl.load(k_base + 64 + offs).to(tl.float32)
    k_qmax = 15.0 if K_IS_INT4 else 255.0

    k_mn_lo = tl.min(k_lo, axis=0)
    k_sc_lo = tl.maximum((tl.max(k_lo, axis=0) - k_mn_lo) / k_qmax, 1e-6).to(tl.float16).to(tl.float32)
    k_mn_lo_f = k_mn_lo.to(tl.float16).to(tl.float32)

    k_mn_hi = tl.min(k_hi, axis=0)
    k_sc_hi = tl.maximum((tl.max(k_hi, axis=0) - k_mn_hi) / k_qmax, 1e-6).to(tl.float16).to(tl.float32)
    k_mn_hi_f = k_mn_hi.to(tl.float16).to(tl.float32)

    kq_lo = tl.minimum(tl.maximum(tl.extra.cuda.libdevice.rint((k_lo - k_mn_lo_f) / k_sc_lo), 0.0), k_qmax).to(tl.uint8)
    kq_hi = tl.minimum(tl.maximum(tl.extra.cuda.libdevice.rint((k_hi - k_mn_hi_f) / k_sc_hi), 0.0), k_qmax).to(tl.uint8)

    ksm_base = K_sm_ptr + pid_h * stride_ksm_h + ks
    tl.store(ksm_base + 0 * stride_ksm_g, k_sc_lo.to(tl.float16))
    tl.store(ksm_base + 1 * stride_ksm_g, k_mn_lo_f.to(tl.float16))
    tl.store(ksm_base + 2 * stride_ksm_g, k_sc_hi.to(tl.float16))
    tl.store(ksm_base + 3 * stride_ksm_g, k_mn_hi_f.to(tl.float16))

    kslab_base = K_slab_ptr + pid_h * stride_ks_h + ks * stride_ks_s
    if K_IS_INT4:
        tl.store(kslab_base + offs, kq_lo | (kq_hi << 4))
    else:
        tl.store(kslab_base + offs, kq_lo)
        tl.store(kslab_base + 64 + offs, kq_hi)

    # --- V (always INT4, lo 0..63, hi 64..127) ---
    v_base = V_new_ptr + pid_b * stride_vn_b + pid_h * stride_vn_h
    v_lo = tl.load(v_base + offs).to(tl.float32)
    v_hi = tl.load(v_base + 64 + offs).to(tl.float32)

    v_mn_lo = tl.min(v_lo, axis=0)
    v_sc_lo = tl.maximum((tl.max(v_lo, axis=0) - v_mn_lo) / 15.0, 1e-6).to(tl.float16).to(tl.float32)
    v_mn_lo_f = v_mn_lo.to(tl.float16).to(tl.float32)

    v_mn_hi = tl.min(v_hi, axis=0)
    v_sc_hi = tl.maximum((tl.max(v_hi, axis=0) - v_mn_hi) / 15.0, 1e-6).to(tl.float16).to(tl.float32)
    v_mn_hi_f = v_mn_hi.to(tl.float16).to(tl.float32)

    vq_lo = tl.minimum(tl.maximum(tl.extra.cuda.libdevice.rint((v_lo - v_mn_lo_f) / v_sc_lo), 0.0), 15.0).to(tl.uint8)
    vq_hi = tl.minimum(tl.maximum(tl.extra.cuda.libdevice.rint((v_hi - v_mn_hi_f) / v_sc_hi), 0.0), 15.0).to(tl.uint8)

    vsm_base = V_sm_ptr + pid_h * stride_vsm_h + vs
    tl.store(vsm_base + 0 * stride_vsm_g, v_sc_lo.to(tl.float16))
    tl.store(vsm_base + 1 * stride_vsm_g, v_mn_lo_f.to(tl.float16))
    tl.store(vsm_base + 2 * stride_vsm_g, v_sc_hi.to(tl.float16))
    tl.store(vsm_base + 3 * stride_vsm_g, v_mn_hi_f.to(tl.float16))
    tl.store(V_slab_ptr + pid_h * stride_vs_h + vs * stride_vs_s + offs, vq_lo | (vq_hi << 4))

    if pid_h == 0:
        tl.store(Route_k_ptr + pid_b * stride_rt_b + pos * stride_rt_t, ks.to(tl.int32))
        tl.store(Route_v_ptr + pid_b * stride_rt_b + pos * stride_rt_t, vs.to(tl.int32))


def a2kv_quant_append(k_new, v_new, k_slab, k_sm, v_slab, v_sm,
                      write_k_slots, write_v_slots, route_k_lr, route_v_lr, live_len_l, k_is_int4: bool):
    B, H, _, _ = k_new.shape
    k3 = k_new.squeeze(2)
    v3 = v_new.squeeze(2)
    _quant_append_g64_kernel[(B, H)](
        k3, v3, k_slab, k_sm, v_slab, v_sm,
        write_k_slots, write_v_slots, route_k_lr, route_v_lr, live_len_l,
        k3.stride(0), k3.stride(1), v3.stride(0), v3.stride(1),
        k_slab.stride(0), k_slab.stride(1), k_sm.stride(0), k_sm.stride(1),
        v_slab.stride(0), v_slab.stride(1), v_sm.stride(0), v_sm.stride(1),
        route_k_lr.stride(0), route_k_lr.stride(1),
        K_IS_INT4=k_is_int4, num_warps=2,
    )


# ==============================================================================
# 3. Ultra-Fast Algebraic-Folded Split-K Flash-Decoding Kernel
# ==============================================================================
@triton.jit
def _decode_quant_g64_stage1_kernel(
    Q_ptr,                         # [B, H, 128] bf16
    K_slab_ptr, K_sm_ptr,          # K: [H, KS, 128 or 64] uint8; K_sm: [H, 4, KS] fp16
    V_slab_ptr, V_sm_ptr,          # V: [H, VS, 64] uint8;        V_sm: [H, 4, VS] fp16
    Route_k_ptr, Route_v_ptr,      # [B, MAX_LEN] int32
    Live_len_ptr,                  # [B] int32
    Mid_O_ptr,                     # [B, H, NUM_SPLITS, 128] float32
    Mid_LSE_ptr,                   # [B, H, NUM_SPLITS] float32
    Score_buf_ptr,                 # [B, H, MAX_LEN] float32
    scale,
    stride_q_b, stride_q_h,
    stride_ks_h, stride_ks_s,
    stride_ksm_h, stride_ksm_g,
    stride_vs_h, stride_vs_s,
    stride_vsm_h, stride_vsm_g,
    stride_rt_b, stride_rt_t,
    stride_mo_b, stride_mo_h, stride_mo_s,
    stride_ml_b, stride_ml_h, stride_ml_s,
    stride_sc_b, stride_sc_h, stride_sc_t,
    NUM_SPLITS: tl.constexpr,
    BLOCK_N: tl.constexpr,
    K_IS_INT4: tl.constexpr,
    WRITE_SCORES: tl.constexpr,
):
    pid_b = tl.program_id(0).to(tl.int64)
    pid_h = tl.program_id(1).to(tl.int64)
    pid_s = tl.program_id(2).to(tl.int64)

    seq_len = tl.load(Live_len_ptr + pid_b)
    num_blocks = tl.cdiv(seq_len, BLOCK_N)
    blocks_per_split = tl.cdiv(num_blocks, NUM_SPLITS)
    blk_start = pid_s * blocks_per_split
    blk_end = tl.minimum(blk_start + blocks_per_split, num_blocks)

    offs_64 = tl.arange(0, 64).to(tl.int64)
    mo_base = Mid_O_ptr + pid_b * stride_mo_b + pid_h * stride_mo_h + pid_s * stride_mo_s
    ml_off = Mid_LSE_ptr + pid_b * stride_ml_b + pid_h * stride_ml_h + pid_s * stride_ml_s

    if blk_start >= blk_end:
        tl.store(ml_off, -float('inf'))
        tl.store(mo_base + offs_64, tl.zeros([64], dtype=tl.float32))
        tl.store(mo_base + 64 + offs_64, tl.zeros([64], dtype=tl.float32))
        return

    q_base = Q_ptr + pid_b * stride_q_b + pid_h * stride_q_h
    q_lo = tl.load(q_base + offs_64).to(tl.float32) * scale
    q_hi = tl.load(q_base + 64 + offs_64).to(tl.float32) * scale
    q_lo_sum = tl.sum(q_lo, axis=0)
    q_hi_sum = tl.sum(q_hi, axis=0)

    m_i = -float('inf')
    l_i = 0.0
    acc_lo = tl.zeros([64], dtype=tl.float32)
    acc_hi = tl.zeros([64], dtype=tl.float32)
    bias_lo = 0.0
    bias_hi = 0.0

    offs_n = tl.arange(0, BLOCK_N).to(tl.int64)
    k_slab_h = K_slab_ptr + pid_h * stride_ks_h
    k_sm_h = K_sm_ptr + pid_h * stride_ksm_h
    v_slab_h = V_slab_ptr + pid_h * stride_vs_h
    v_sm_h = V_sm_ptr + pid_h * stride_vsm_h

    for blk in range(blk_start, blk_end):
        t_idx = blk * BLOCK_N + offs_n
        t_mask = t_idx < seq_len

        k_slots = tl.load(Route_k_ptr + pid_b * stride_rt_b + t_idx * stride_rt_t, mask=t_mask, other=0).to(tl.int64)
        # Coalesced SoA scale/min loads (128B single cache line for 64 consecutive root tokens!)
        k_sc_lo = tl.load(k_sm_h + 0 * stride_ksm_g + k_slots, mask=t_mask, other=0.0).to(tl.float32)
        k_mn_lo = tl.load(k_sm_h + 1 * stride_ksm_g + k_slots, mask=t_mask, other=0.0).to(tl.float32)
        k_sc_hi = tl.load(k_sm_h + 2 * stride_ksm_g + k_slots, mask=t_mask, other=0.0).to(tl.float32)
        k_mn_hi = tl.load(k_sm_h + 3 * stride_ksm_g + k_slots, mask=t_mask, other=0.0).to(tl.float32)

        if K_IS_INT4:
            kp = tl.load(k_slab_h + k_slots[:, None] * stride_ks_s + offs_64[None, :], mask=t_mask[:, None], other=0)
            dot_lo = tl.sum((kp & 0x0F).to(tl.float32) * q_lo[None, :], axis=1)
            dot_hi = tl.sum((kp >> 4).to(tl.float32) * q_hi[None, :], axis=1)
        else:
            k0 = tl.load(k_slab_h + k_slots[:, None] * stride_ks_s + offs_64[None, :], mask=t_mask[:, None], other=0).to(tl.float32)
            k1 = tl.load(k_slab_h + k_slots[:, None] * stride_ks_s + 64 + offs_64[None, :], mask=t_mask[:, None], other=0).to(tl.float32)
            dot_lo = tl.sum(k0 * q_lo[None, :], axis=1)
            dot_hi = tl.sum(k1 * q_hi[None, :], axis=1)

        scores = dot_lo * k_sc_lo + k_mn_lo * q_lo_sum + dot_hi * k_sc_hi + k_mn_hi * q_hi_sum
        scores = tl.where(t_mask, scores, -float('inf'))

        if WRITE_SCORES:
            tl.store(Score_buf_ptr + pid_b * stride_sc_b + pid_h * stride_sc_h + t_idx * stride_sc_t,
                     scores, mask=t_mask)

        m_blk = tl.max(scores, axis=0)
        m_new = tl.maximum(m_i, m_blk)
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(scores - m_new)
        p = tl.where(t_mask, p, 0.0)
        l_i = l_i * alpha + tl.sum(p, axis=0)
        acc_lo = acc_lo * alpha
        acc_hi = acc_hi * alpha
        bias_lo = bias_lo * alpha
        bias_hi = bias_hi * alpha

        v_slots = tl.load(Route_v_ptr + pid_b * stride_rt_b + t_idx * stride_rt_t, mask=t_mask, other=0).to(tl.int64)
        v_sc_lo = tl.load(v_sm_h + 0 * stride_vsm_g + v_slots, mask=t_mask, other=0.0).to(tl.float32)
        v_mn_lo = tl.load(v_sm_h + 1 * stride_vsm_g + v_slots, mask=t_mask, other=0.0).to(tl.float32)
        v_sc_hi = tl.load(v_sm_h + 2 * stride_vsm_g + v_slots, mask=t_mask, other=0.0).to(tl.float32)
        v_mn_hi = tl.load(v_sm_h + 3 * stride_vsm_g + v_slots, mask=t_mask, other=0.0).to(tl.float32)

        vp = tl.load(v_slab_h + v_slots[:, None] * stride_vs_s + offs_64[None, :], mask=t_mask[:, None], other=0)
        ps_lo = p * v_sc_lo
        ps_hi = p * v_sc_hi
        bias_lo += tl.sum(p * v_mn_lo, axis=0)
        bias_hi += tl.sum(p * v_mn_hi, axis=0)
        acc_lo += tl.sum(ps_lo[:, None] * (vp & 0x0F).to(tl.float32), axis=0)
        acc_hi += tl.sum(ps_hi[:, None] * (vp >> 4).to(tl.float32), axis=0)
        m_i = m_new

    inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
    tl.store(mo_base + offs_64, (acc_lo + bias_lo) * inv_l)
    tl.store(mo_base + 64 + offs_64, (acc_hi + bias_hi) * inv_l)
    tl.store(ml_off, m_i + tl.log(l_i))


def a2kv_quant_decode_attn(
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
    q_3d = q.squeeze(2)
    out_3d = workspace.out
    write_stats = (peak_acc is not None) and (mass_acc is not None)
    num_splits = workspace.num_splits
    BLOCK_N = workspace.block_n

    _decode_quant_g64_stage1_kernel[(B, H, num_splits)](
        q_3d,
        k_slab, k_sm, v_slab, v_sm,
        route_k, route_v, live_len,
        workspace.mid_o, workspace.mid_lse, workspace.score_buf,
        scaling,
        q_3d.stride(0), q_3d.stride(1),
        k_slab.stride(0), k_slab.stride(1), k_sm.stride(0), k_sm.stride(1),
        v_slab.stride(0), v_slab.stride(1), v_sm.stride(0), v_sm.stride(1),
        route_k.stride(0), route_k.stride(1),
        workspace.mid_o.stride(0), workspace.mid_o.stride(1), workspace.mid_o.stride(2),
        workspace.mid_lse.stride(0), workspace.mid_lse.stride(1), workspace.mid_lse.stride(2),
        workspace.score_buf.stride(0), workspace.score_buf.stride(1), workspace.score_buf.stride(2),
        NUM_SPLITS=num_splits,
        BLOCK_N=BLOCK_N,
        K_IS_INT4=k_is_int4,
        WRITE_SCORES=write_stats,
        num_warps=4,
        num_stages=2,
    )

    _decode_splitk_stage2_merge_kernel[(B, H)](
        workspace.mid_o, workspace.mid_lse, out_3d, workspace.global_lse,
        workspace.mid_o.stride(0), workspace.mid_o.stride(1), workspace.mid_o.stride(2), workspace.mid_o.stride(3),
        workspace.mid_lse.stride(0), workspace.mid_lse.stride(1), workspace.mid_lse.stride(2),
        out_3d.stride(0), out_3d.stride(1), out_3d.stride(2),
        workspace.global_lse.stride(0), workspace.global_lse.stride(1),
        NUM_SPLITS=num_splits,
        HEAD_DIM=D,
        SAVE_GLOBAL_LSE=write_stats,
        num_warps=4,
    )

    if write_stats:
        stat_bound = max_len_for_stats if max_len_for_stats is not None else workspace.score_buf.shape[2]
        STAT_BN = 128
        _decode_stats_reduce_kernel[(B, triton.cdiv(stat_bound, STAT_BN))](
            workspace.score_buf, workspace.global_lse, live_len,
            peak_acc, mass_acc,
            workspace.score_buf.stride(0), workspace.score_buf.stride(1), workspace.score_buf.stride(2),
            workspace.global_lse.stride(0), workspace.global_lse.stride(1),
            peak_acc.stride(0), peak_acc.stride(1),
            NUM_HEADS=H,
            BLOCK_N=STAT_BN,
            WEIGHT_SCALE=1.0 / (4.0 * H),
            num_warps=4,
        )

    return out_3d.unsqueeze(1)
