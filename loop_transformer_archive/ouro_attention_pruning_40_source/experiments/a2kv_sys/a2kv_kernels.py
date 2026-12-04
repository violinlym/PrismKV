"""Fused Triton kernels for A2KV (Adaptive Asymmetric KV) on NVIDIA A100.

Kernels:
  1. a2kv_decode_attn:
     Zero-materialization Split-K Flash-Decoding over a unified [S, H, D] BF16 KV slab pool
     with independent K and V physical slot routing tables (route_k, route_v) and per-(b, l)
     dynamic live token lengths (live_len). Optionally computes exact online per-token
     head-max (peak) and head-mean (mass) attention weights with O(B*H*N) scratch (L2-resident).
     Also serves Full KV (contiguous) via a zero-indirection fast path so comparisons are apples-to-apples.

  2. a2kv_prefill_attn_with_stats:
     FlashAttention-2 style tiled causal prefill that NEVER materializes the O(N^2) attention
     matrix in HBM, while computing exact per-token (peak, mass, coverage_mass) via a tiled
     atomic-free K-stationary second pass over saved LSE. Solves the 16K OOM completely.

  3. a2kv_append_kv_and_route:
     CUDA-Graph-safe fused scatter of incoming decode K/V into pre-popped slab slots and
     in-place append to route_k / route_v at index live_len[b].
"""
import math
import torch
import triton
import triton.language as tl


# ==============================================================================
# 1. CUDA-Graph-Safe KV Append & Route Update Kernel
# ==============================================================================
@triton.jit
def _append_kv_route_kernel(
    K_new_ptr, V_new_ptr,         # [B, H, D]
    KV_slab_ptr,                  # [MAX_SLOTS, H, D]
    Write_k_slots_ptr,            # [B] int32
    Write_v_slots_ptr,            # [B] int32
    Route_k_ptr, Route_v_ptr,     # [B, MAX_LEN] int32 (for this layer, loop)
    Live_len_ptr,                 # [B] int32 (index where new token is written)
    stride_kn_b, stride_kn_h, stride_kn_d,
    stride_vn_b, stride_vn_h, stride_vn_d,
    stride_slab_s, stride_slab_h, stride_slab_d,
    stride_rt_b, stride_rt_t,
    HEAD_DIM: tl.constexpr,
):
    pid_b = tl.program_id(0).to(tl.int64)
    pid_h = tl.program_id(1).to(tl.int64)

    ks = tl.load(Write_k_slots_ptr + pid_b).to(tl.int64)
    vs = tl.load(Write_v_slots_ptr + pid_b).to(tl.int64)
    pos = tl.load(Live_len_ptr + pid_b).to(tl.int64)

    offs_d = tl.arange(0, HEAD_DIM).to(tl.int64)
    k_val = tl.load(K_new_ptr + pid_b * stride_kn_b + pid_h * stride_kn_h + offs_d * stride_kn_d)
    v_val = tl.load(V_new_ptr + pid_b * stride_vn_b + pid_h * stride_vn_h + offs_d * stride_vn_d)

    tl.store(KV_slab_ptr + ks * stride_slab_s + pid_h * stride_slab_h + offs_d * stride_slab_d, k_val)
    tl.store(KV_slab_ptr + vs * stride_slab_s + pid_h * stride_slab_h + offs_d * stride_slab_d, v_val)

    if pid_h == 0:
        tl.store(Route_k_ptr + pid_b * stride_rt_b + pos * stride_rt_t, ks.to(tl.int32))
        tl.store(Route_v_ptr + pid_b * stride_rt_b + pos * stride_rt_t, vs.to(tl.int32))


def a2kv_append_kv_and_route(k_new, v_new, kv_slab, write_k_slots, write_v_slots,
                             route_k_lr, route_v_lr, live_len_l):
    """Scatter decode k_new/v_new [B, H, 1, D] into kv_slab and record route_k/v at live_len_l."""
    B, H, _, D = k_new.shape
    k_3d = k_new.squeeze(2)
    v_3d = v_new.squeeze(2)
    grid = (B, H)
    _append_kv_route_kernel[grid](
        k_3d, v_3d, kv_slab,
        write_k_slots, write_v_slots,
        route_k_lr, route_v_lr, live_len_l,
        k_3d.stride(0), k_3d.stride(1), k_3d.stride(2),
        v_3d.stride(0), v_3d.stride(1), v_3d.stride(2),
        kv_slab.stride(0), kv_slab.stride(1), kv_slab.stride(2),
        route_k_lr.stride(0), route_k_lr.stride(1),
        HEAD_DIM=D,
        num_warps=4,
    )


# ==============================================================================
# 2. Fused Dual-Indirection Split-K Flash-Decoding Kernel + Optional Online Stats
# ==============================================================================
@triton.jit
def _decode_splitk_stage1_kernel(
    Q_ptr,                         # [B, H, D]
    KV_slab_ptr,                   # [MAX_SLOTS, H, D]
    Route_k_ptr,                   # [B, MAX_LEN] int32
    Route_v_ptr,                   # [B, MAX_LEN] int32
    Live_len_ptr,                  # [B] int32 (number of valid tokens INCLUDING current)
    Mid_O_ptr,                     # [B, H, NUM_SPLITS, D] float32
    Mid_LSE_ptr,                   # [B, H, NUM_SPLITS] float32 (log-sum-exp in base e)
    Score_buf_ptr,                 # [B, H, MAX_LEN] float32 (only written if WRITE_SCORES)
    scale,
    stride_q_b, stride_q_h, stride_q_d,
    stride_slab_s, stride_slab_h, stride_slab_d,
    stride_rt_b, stride_rt_t,
    stride_mo_b, stride_mo_h, stride_mo_s, stride_mo_d,
    stride_ml_b, stride_ml_h, stride_ml_s,
    stride_sc_b, stride_sc_h, stride_sc_t,
    NUM_SPLITS: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    WRITE_SCORES: tl.constexpr,
    DIRECT_CONTIGUOUS: tl.constexpr,  # Fast path for Full KV: K_ptr/V_ptr are [B, H, MAX_LEN, D]
    V_slab_ptr,                       # Only used when DIRECT_CONTIGUOUS=True
    stride_dc_b, stride_dc_h, stride_dc_t, stride_dc_d,
):
    pid_b = tl.program_id(0).to(tl.int64)
    pid_h = tl.program_id(1).to(tl.int64)
    pid_s = tl.program_id(2).to(tl.int64)

    seq_len = tl.load(Live_len_ptr + pid_b)
    # Partition seq_len across NUM_SPLITS in multiples of BLOCK_N
    num_blocks = tl.cdiv(seq_len, BLOCK_N)
    blocks_per_split = tl.cdiv(num_blocks, NUM_SPLITS)
    blk_start = pid_s * blocks_per_split
    blk_end = tl.minimum(blk_start + blocks_per_split, num_blocks)

    offs_d = tl.arange(0, HEAD_DIM).to(tl.int64)
    mo_base = Mid_O_ptr + pid_b * stride_mo_b + pid_h * stride_mo_h + pid_s * stride_mo_s
    ml_off = Mid_LSE_ptr + pid_b * stride_ml_b + pid_h * stride_ml_h + pid_s * stride_ml_s

    if blk_start >= blk_end:
        tl.store(ml_off, -float('inf'))
        tl.store(mo_base + offs_d * stride_mo_d, tl.zeros([HEAD_DIM], dtype=tl.float32))
        return

    q = tl.load(Q_ptr + pid_b * stride_q_b + pid_h * stride_q_h + offs_d * stride_q_d).to(tl.float32)
    q = q * scale

    m_i = -float('inf')
    l_i = 0.0
    acc = tl.zeros([HEAD_DIM], dtype=tl.float32)

    offs_n = tl.arange(0, BLOCK_N).to(tl.int64)
    for blk in range(blk_start, blk_end):
        t_idx = blk * BLOCK_N + offs_n
        t_mask = t_idx < seq_len

        if DIRECT_CONTIGUOUS:
            k_ptrs = (KV_slab_ptr + pid_b * stride_dc_b + pid_h * stride_dc_h
                      + t_idx[:, None] * stride_dc_t + offs_d[None, :] * stride_dc_d)
            k = tl.load(k_ptrs, mask=t_mask[:, None], other=0.0).to(tl.float32)
        else:
            k_slots = tl.load(Route_k_ptr + pid_b * stride_rt_b + t_idx * stride_rt_t,
                              mask=t_mask, other=0)
            k_ptrs = (KV_slab_ptr + k_slots[:, None].to(tl.int64) * stride_slab_s
                      + pid_h * stride_slab_h + offs_d[None, :] * stride_slab_d)
            k = tl.load(k_ptrs, mask=t_mask[:, None], other=0.0).to(tl.float32)

        # Dot product [BLOCK_N]
        scores = tl.sum(k * q[None, :], axis=1)
        scores = tl.where(t_mask, scores, -float('inf'))

        if WRITE_SCORES:
            tl.store(Score_buf_ptr + pid_b * stride_sc_b + pid_h * stride_sc_h + t_idx * stride_sc_t,
                     scores, mask=t_mask)

        # Online softmax update
        m_blk = tl.max(scores, axis=0)
        m_new = tl.maximum(m_i, m_blk)
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(scores - m_new)
        p = tl.where(t_mask, p, 0.0)
        l_i = l_i * alpha + tl.sum(p, axis=0)
        acc = acc * alpha

        if DIRECT_CONTIGUOUS:
            v_ptrs = (V_slab_ptr + pid_b * stride_dc_b + pid_h * stride_dc_h
                      + t_idx[:, None] * stride_dc_t + offs_d[None, :] * stride_dc_d)
            v = tl.load(v_ptrs, mask=t_mask[:, None], other=0.0).to(tl.float32)
        else:
            v_slots = tl.load(Route_v_ptr + pid_b * stride_rt_b + t_idx * stride_rt_t,
                              mask=t_mask, other=0)
            v_ptrs = (KV_slab_ptr + v_slots[:, None].to(tl.int64) * stride_slab_s
                      + pid_h * stride_slab_h + offs_d[None, :] * stride_slab_d)
            v = tl.load(v_ptrs, mask=t_mask[:, None], other=0.0).to(tl.float32)

        acc += tl.sum(p[:, None] * v, axis=0)
        m_i = m_new

    # Store normalized partial O and exact LSE = m_i + log(l_i)
    inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
    tl.store(mo_base + offs_d * stride_mo_d, acc * inv_l)
    tl.store(ml_off, m_i + tl.log(l_i))


@triton.jit
def _decode_splitk_stage2_merge_kernel(
    Mid_O_ptr,            # [B, H, NUM_SPLITS, D] float32
    Mid_LSE_ptr,          # [B, H, NUM_SPLITS] float32
    Out_ptr,              # [B, H, D] bf16
    Global_LSE_ptr,       # [B, H] float32
    stride_mo_b, stride_mo_h, stride_mo_s, stride_mo_d,
    stride_ml_b, stride_ml_h, stride_ml_s,
    stride_o_b, stride_o_h, stride_o_d,
    stride_gl_b, stride_gl_h,
    NUM_SPLITS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    SAVE_GLOBAL_LSE: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_h = tl.program_id(1)

    offs_s = tl.arange(0, NUM_SPLITS)
    offs_d = tl.arange(0, HEAD_DIM)

    lse = tl.load(Mid_LSE_ptr + pid_b * stride_ml_b + pid_h * stride_ml_h + offs_s * stride_ml_s)
    m_max = tl.max(lse, axis=0)
    w = tl.exp(lse - m_max)
    w = tl.where(lse > -1e30, w, 0.0)
    l_sum = tl.sum(w, axis=0)
    w_norm = w / l_sum

    mo_ptrs = (Mid_O_ptr + pid_b * stride_mo_b + pid_h * stride_mo_h
               + offs_s[:, None] * stride_mo_s + offs_d[None, :] * stride_mo_d)
    mid_o = tl.load(mo_ptrs)
    out = tl.sum(w_norm[:, None] * mid_o, axis=0)

    tl.store(Out_ptr + pid_b * stride_o_b + pid_h * stride_o_h + offs_d * stride_o_d, out.to(Out_ptr.dtype.element_ty))
    if SAVE_GLOBAL_LSE:
        tl.store(Global_LSE_ptr + pid_b * stride_gl_b + pid_h * stride_gl_h, m_max + tl.log(l_sum))


@triton.jit
def _decode_stats_reduce_kernel(
    Score_buf_ptr,         # [B, H, MAX_LEN] float32
    Global_LSE_ptr,        # [B, H] float32
    Live_len_ptr,          # [B] int32
    Peak_acc_ptr,          # [B, MAX_LEN] float32 (in-place max accumulate across loops/steps)
    Mass_acc_ptr,          # [B, MAX_LEN] float32 (in-place sum accumulate; caller adds /4/H)
    stride_sc_b, stride_sc_h, stride_sc_t,
    stride_gl_b, stride_gl_h,
    stride_st_b, stride_st_t,
    NUM_HEADS: tl.constexpr,
    BLOCK_N: tl.constexpr,
    WEIGHT_SCALE,          # 1.0 / (4 * H) for mean across 4 loops and H heads
):
    pid_b = tl.program_id(0)
    pid_blk = tl.program_id(1)

    seq_len = tl.load(Live_len_ptr + pid_b)
    offs_n = pid_blk * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < seq_len
    if pid_blk * BLOCK_N >= seq_len:
        return

    offs_h = tl.arange(0, NUM_HEADS)
    lse = tl.load(Global_LSE_ptr + pid_b * stride_gl_b + offs_h * stride_gl_h)  # [H]
    sc_ptrs = (Score_buf_ptr + pid_b * stride_sc_b
               + offs_h[:, None] * stride_sc_h + offs_n[None, :] * stride_sc_t)
    scores = tl.load(sc_ptrs, mask=mask_n[None, :], other=-float('inf'))
    probs = tl.exp(scores - lse[:, None])
    probs = tl.where(mask_n[None, :], probs, 0.0)

    # Exact head-max and head-sum for this loop
    step_peak = tl.max(probs, axis=0)
    step_mass = tl.sum(probs, axis=0) * WEIGHT_SCALE

    pk_ptrs = Peak_acc_ptr + pid_b * stride_st_b + offs_n * stride_st_t
    ms_ptrs = Mass_acc_ptr + pid_b * stride_st_b + offs_n * stride_st_t
    old_pk = tl.load(pk_ptrs, mask=mask_n, other=0.0)
    old_ms = tl.load(ms_ptrs, mask=mask_n, other=0.0)
    tl.store(pk_ptrs, tl.maximum(old_pk, step_peak), mask=mask_n)
    tl.store(ms_ptrs, old_ms + step_mass, mask=mask_n)


class DecodeWorkspace:
    """Pre-allocated reusable scratch buffers for CUDA-Graph-safe Split-K Flash-Decoding."""

    def __init__(self, batch_size, num_heads, max_len, head_dim, num_splits=16, block_n=64,
                 device='cuda', alloc_score_buf=True, score_bf16=False):
        self.num_splits = num_splits
        self.block_n = block_n
        self.mid_o = torch.empty((batch_size, num_heads, num_splits, head_dim), device=device, dtype=torch.float32)
        self.mid_lse = torch.empty((batch_size, num_heads, num_splits), device=device, dtype=torch.float32)
        self.global_lse = torch.empty((batch_size, num_heads), device=device, dtype=torch.float32)
        if alloc_score_buf:
            if score_bf16:
                self.score_buf = torch.empty((1, 1, 1), device=device, dtype=torch.float32)
                self.score_buf_bf16 = torch.empty((batch_size, num_heads, max_len), device=device, dtype=torch.bfloat16)
            else:
                self.score_buf = torch.empty((batch_size, num_heads, max_len), device=device, dtype=torch.float32)
                self.score_buf_bf16 = torch.empty((batch_size, num_heads, max_len), device=device, dtype=torch.bfloat16)
        else:
            self.score_buf = torch.empty((1, 1, 1), device=device, dtype=torch.float32)
            self.score_buf_bf16 = torch.empty((1, 1, 1), device=device, dtype=torch.bfloat16)
        self.out = torch.empty((batch_size, num_heads, head_dim), device=device, dtype=torch.bfloat16)

    def nbytes(self):
        return sum(t.numel() * t.element_size() for t in (
            self.mid_o, self.mid_lse, self.global_lse, self.score_buf, self.score_buf_bf16, self.out))


def a2kv_decode_attn(
    q,                      # [B, H, 1, D] bf16
    kv_slab,                # [MAX_SLOTS, H, D] bf16
    route_k,                # [B, MAX_LEN] int32
    route_v,                # [B, MAX_LEN] int32
    live_len,               # [B] int32
    workspace: DecodeWorkspace,
    scaling: float,
    peak_acc=None,          # Optional [B, MAX_LEN] float32 (updated in-place!)
    mass_acc=None,          # Optional [B, MAX_LEN] float32 (updated in-place!)
    max_len_for_stats=None, # Static grid bound for CUDA Graph stats kernel
    out=None,
):
    B, H, _, D = q.shape
    q_3d = q.squeeze(2)
    out_3d = workspace.out if out is None else out.squeeze(1)
    write_stats = (peak_acc is not None) and (mass_acc is not None)
    num_splits = workspace.num_splits
    BLOCK_N = workspace.block_n

    _decode_splitk_stage1_kernel[(B, H, num_splits)](
        q_3d, kv_slab, route_k, route_v, live_len,
        workspace.mid_o, workspace.mid_lse, workspace.score_buf,
        scaling,
        q_3d.stride(0), q_3d.stride(1), q_3d.stride(2),
        kv_slab.stride(0), kv_slab.stride(1), kv_slab.stride(2),
        route_k.stride(0), route_k.stride(1),
        workspace.mid_o.stride(0), workspace.mid_o.stride(1), workspace.mid_o.stride(2), workspace.mid_o.stride(3),
        workspace.mid_lse.stride(0), workspace.mid_lse.stride(1), workspace.mid_lse.stride(2),
        workspace.score_buf.stride(0), workspace.score_buf.stride(1), workspace.score_buf.stride(2),
        NUM_SPLITS=num_splits,
        BLOCK_N=BLOCK_N,
        HEAD_DIM=D,
        WRITE_SCORES=write_stats,
        DIRECT_CONTIGUOUS=False,
        V_slab_ptr=kv_slab,
        stride_dc_b=0, stride_dc_h=0, stride_dc_t=0, stride_dc_d=0,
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

    # Return [B, 1, H, D] matching modeling_ouro.py expectation (attn_output.transpose(1,2))
    return out_3d.unsqueeze(1)


def full_kv_decode_attn(
    q,                      # [B, H, 1, D] bf16
    k_cache, v_cache,       # [B, H, MAX_LEN, D] bf16
    seq_len_tensor,         # [B] int32
    workspace: DecodeWorkspace,
    scaling: float,
    out=None,
):
    """Apples-to-apples Triton Split-K Flash-Decoding baseline for Full KV (direct contiguous)."""
    B, H, _, D = q.shape
    q_3d = q.squeeze(2)
    out_3d = workspace.out if out is None else out.squeeze(1)
    num_splits = workspace.num_splits
    BLOCK_N = workspace.block_n

    _decode_splitk_stage1_kernel[(B, H, num_splits)](
        q_3d, k_cache, seq_len_tensor, seq_len_tensor, seq_len_tensor,
        workspace.mid_o, workspace.mid_lse, workspace.score_buf,
        scaling,
        q_3d.stride(0), q_3d.stride(1), q_3d.stride(2),
        0, 0, 0,
        0, 0,
        workspace.mid_o.stride(0), workspace.mid_o.stride(1), workspace.mid_o.stride(2), workspace.mid_o.stride(3),
        workspace.mid_lse.stride(0), workspace.mid_lse.stride(1), workspace.mid_lse.stride(2),
        workspace.score_buf.stride(0), workspace.score_buf.stride(1), workspace.score_buf.stride(2),
        NUM_SPLITS=num_splits,
        BLOCK_N=BLOCK_N,
        HEAD_DIM=D,
        WRITE_SCORES=False,
        DIRECT_CONTIGUOUS=True,
        V_slab_ptr=v_cache,
        stride_dc_b=k_cache.stride(0), stride_dc_h=k_cache.stride(1),
        stride_dc_t=k_cache.stride(2), stride_dc_d=k_cache.stride(3),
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
        SAVE_GLOBAL_LSE=False,
        num_warps=4,
    )
    return out_3d.unsqueeze(1)


# ==============================================================================
# 3. Flash-Prefill with Exact Online Peak/Mass Stats (Zero O(N^2) HBM!)
# ==============================================================================
@triton.jit
def _prefill_flash_pass1_kernel(
    Q_ptr, K_ptr, V_ptr,          # [B, H, N, D] bf16
    O_ptr,                        # [B, H, N, D] bf16
    LSE_ptr,                      # [B, H, N] float32
    scale,
    N,
    stride_b, stride_h, stride_n, stride_d,
    stride_lb, stride_lh, stride_ln,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    # Use flat bh offset since Q/K/V/O share [B, H, N, D] layout
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    mask_m = offs_m < N

    base_bh = pid_bh * stride_h
    q_ptrs = Q_ptr + base_bh + offs_m[:, None] * stride_n + offs_d[None, :] * stride_d
    q = tl.load(q_ptrs, mask=mask_m[:, None], other=0.0)

    m_i = tl.full([BLOCK_M], -float('inf'), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

    # Causal upper bound for this Q block
    hi = tl.minimum((pid_m + 1) * BLOCK_M, N)
    offs_n_init = tl.arange(0, BLOCK_N)
    for start_n in range(0, hi, BLOCK_N):
        offs_n = start_n + offs_n_init
        mask_n = offs_n < N
        k_ptrs = K_ptr + base_bh + offs_n[:, None] * stride_n + offs_d[None, :] * stride_d
        k = tl.load(k_ptrs, mask=mask_n[:, None], other=0.0)

        qk = tl.dot(q, tl.trans(k)) * scale
        causal = offs_n[None, :] <= offs_m[:, None]
        qk = tl.where(causal & mask_n[None, :], qk, -float('inf'))

        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        p = tl.exp(qk - m_ij[:, None])
        alpha = tl.exp(m_i - m_ij)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None]

        v_ptrs = V_ptr + base_bh + offs_n[:, None] * stride_n + offs_d[None, :] * stride_d
        v = tl.load(v_ptrs, mask=mask_n[:, None], other=0.0)
        acc += tl.dot(p.to(v.dtype), v)
        m_i = m_ij

    inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
    o = (acc * inv_l[:, None]).to(O_ptr.dtype.element_ty)
    o_ptrs = O_ptr + base_bh + offs_m[:, None] * stride_n + offs_d[None, :] * stride_d
    tl.store(o_ptrs, o, mask=mask_m[:, None])

    lse = m_i + tl.log(l_i)
    tl.store(LSE_ptr + pid_bh * stride_lh + offs_m * stride_ln, lse, mask=mask_m)


@triton.jit
def _prefill_stats_pass2_kernel(
    Q_ptr, K_ptr,                 # [B, H, N, D] bf16
    LSE_ptr,                      # [B, H, N] float32 (natural log)
    Peak_h_ptr,                   # [B, H, N] float32 (unused if !COMPUTE_PEAK)
    Mass_h_ptr,                   # [B, H, N] float32
    scale_log2,                   # scale * log2(e)
    N,
    stride_b, stride_h, stride_n, stride_d,
    stride_lb, stride_lh, stride_ln,
    BLOCK_N: tl.constexpr,
    BLOCK_M: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    COMPUTE_PEAK: tl.constexpr,
):
    """Transposed K-row-stationary atomic-free stats pass: tl.dot(k, q^T) -> zero-smem axis=1 reduce!

    Grid (B*H, cdiv(N, BLOCK_N)) launches longest lower-triangle K-columns across all heads first
    (LPT wave scheduling), eliminating tail-wave stragglers.
    """
    pid_bh = tl.program_id(0)
    pid_n = tl.program_id(1)

    LOG2E: tl.constexpr = 1.4426950408889634
    lo = pid_n * BLOCK_N
    offs_n = lo + tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, HEAD_DIM)
    mask_n = offs_n < N

    base_bh = pid_bh * stride_h
    lse_bh = pid_bh * stride_lh
    k = tl.load(K_ptr + base_bh + offs_n[:, None] * stride_n + offs_d[None, :] * stride_d,
                mask=mask_n[:, None], other=0.0)

    row_peak = tl.zeros([BLOCK_N], dtype=tl.float32)
    row_mass = tl.zeros([BLOCK_N], dtype=tl.float32)
    offs_m_init = tl.arange(0, BLOCK_M)

    # 1. Diagonal Q-block(s) overlapping [lo, lo + BLOCK_N): causal + boundary mask
    N_DIAG: tl.constexpr = BLOCK_N // BLOCK_M if BLOCK_N > BLOCK_M else 1
    for d_it in range(0, N_DIAG):
        offs_m0 = lo + d_it * BLOCK_M + offs_m_init
        mask_m0 = offs_m0 < N
        q0 = tl.load(Q_ptr + base_bh + offs_m0[:, None] * stride_n + offs_d[None, :] * stride_d,
                     mask=mask_m0[:, None], other=0.0)
        lse0 = tl.load(LSE_ptr + lse_bh + offs_m0 * stride_ln, mask=mask_m0, other=0.0) * LOG2E
        kq0 = tl.dot(k, tl.trans(q0)) * scale_log2
        valid0 = (offs_n[:, None] <= offs_m0[None, :]) & mask_m0[None, :] & mask_n[:, None]
        p0 = tl.where(valid0, tl.math.exp2(kq0 - lse0[None, :]), 0.0)
        if COMPUTE_PEAK:
            row_peak = tl.maximum(row_peak, tl.max(p0, axis=1))
        row_mass += tl.sum(p0, axis=1)

    # 2. Full interior lower-triangle blocks: ZERO causal check, ZERO mask_m, intra-warp axis=1 reduce!
    m_start = lo + N_DIAG * BLOCK_M
    rem = N - m_start
    num_full = tl.where(rem > 0, rem // BLOCK_M, 0)
    for k_it in range(0, num_full):
        offs_m = m_start + k_it * BLOCK_M + offs_m_init
        q = tl.load(Q_ptr + base_bh + offs_m[:, None] * stride_n + offs_d[None, :] * stride_d)
        lse = tl.load(LSE_ptr + lse_bh + offs_m * stride_ln) * LOG2E
        kq = tl.dot(k, tl.trans(q)) * scale_log2
        p = tl.math.exp2(kq - lse[None, :])
        if COMPUTE_PEAK:
            row_peak = tl.maximum(row_peak, tl.max(p, axis=1))
        row_mass += tl.sum(p, axis=1)

    # 3. Optional final partial tail block
    tail_m = m_start + num_full * BLOCK_M
    if tail_m < N:
        offs_m = tail_m + offs_m_init
        mask_m = offs_m < N
        q = tl.load(Q_ptr + base_bh + offs_m[:, None] * stride_n + offs_d[None, :] * stride_d,
                    mask=mask_m[:, None], other=0.0)
        lse = tl.load(LSE_ptr + lse_bh + offs_m * stride_ln, mask=mask_m, other=0.0) * LOG2E
        kq = tl.dot(k, tl.trans(q)) * scale_log2
        p = tl.where(mask_m[None, :], tl.math.exp2(kq - lse[None, :]), 0.0)
        if COMPUTE_PEAK:
            row_peak = tl.maximum(row_peak, tl.max(p, axis=1))
        row_mass += tl.sum(p, axis=1)

    if COMPUTE_PEAK:
        tl.store(Peak_h_ptr + lse_bh + offs_n * stride_ln, row_peak, mask=mask_n)
    tl.store(Mass_h_ptr + lse_bh + offs_n * stride_ln, row_mass, mask=mask_n)


def a2kv_prefill_attn_with_stats(q, k, v, scaling: float, need_peak: bool = True, return_per_head: bool = False):
    """Zero-O(N^2) causal Flash-Prefill returning (out [B, N, H, D], peak [B, N], mass_h [B, H, N], cov_mass [B, N]).

    When return_per_head=True, returns (out [B, N, H, D], peak_h [B, H, N] or None, mass_h [B, H, N]).

    Pass 1 uses official PyTorch FlashAttention-2 (_scaled_dot_product_flash_attention) returning
    both output and exact LSE with ZERO overhead vs Full KV SDPA.
    Pass 2 uses transposed K-row-stationary EX2 kernel with zero-smem intra-warp axis=1 reduction.
    """
    q_c = q if q.is_contiguous() else q.contiguous()
    k_c = k if k.is_contiguous() else k.contiguous()
    v_c = v if v.is_contiguous() else v.contiguous()
    B, H, N, D = q_c.shape

    if q_c.is_cuda and q_c.dtype in (torch.bfloat16, torch.float16) and D <= 256:
        out, lse = torch.ops.aten._scaled_dot_product_flash_attention(
            q_c, k_c, v_c, dropout_p=0.0, is_causal=True, return_debug_mask=False, scale=scaling
        )[:2]
    else:
        out = torch.empty_like(q_c)
        lse = torch.empty((B, H, N), device=q.device, dtype=torch.float32)
        BLOCK_M1, BLOCK_N1 = 64, 64
        _prefill_flash_pass1_kernel[(triton.cdiv(N, BLOCK_M1), B * H)](
            q_c, k_c, v_c, out, lse,
            scaling, N,
            q_c.stride(0), q_c.stride(1), q_c.stride(2), q_c.stride(3),
            lse.stride(0), lse.stride(1), lse.stride(2),
            BLOCK_M=BLOCK_M1, BLOCK_N=BLOCK_N1, HEAD_DIM=D,
            num_warps=4, num_stages=2,
        )

    mass_h = torch.empty((B, H, N), device=q.device, dtype=torch.float32)
    peak_h = torch.empty((B, H, N), device=q.device, dtype=torch.float32) if need_peak else mass_h

    # Empirically optimal A100 configs (zero smem reduce, 156-167 TFLOPS):
    #   need_peak=False: BN=64, BM=64  (W=4, S=3) -> ~316 ms / 96L at 16K
    #   need_peak=True : BN=64, BM=128 (W=4, S=3) -> ~338 ms / 96L at 16K
    BLOCK_N = 64
    BLOCK_M = 128 if need_peak else 64
    scale_log2 = scaling * 1.4426950408889634
    grid_n = (B * H, triton.cdiv(N, BLOCK_N))
    _prefill_stats_pass2_kernel[grid_n](
        q_c, k_c, lse, peak_h, mass_h,
        scale_log2, N,
        q_c.stride(0), q_c.stride(1), q_c.stride(2), q_c.stride(3),
        lse.stride(0), lse.stride(1), lse.stride(2),
        BLOCK_N=BLOCK_N, BLOCK_M=BLOCK_M, HEAD_DIM=D,
        COMPUTE_PEAK=need_peak,
        num_warps=4, num_stages=3,
    )

    if return_per_head:
        return out.transpose(1, 2).contiguous(), (peak_h if need_peak else None), mass_h
    peak = peak_h.amax(dim=1) if need_peak else None
    cov_mass = mass_h.sum(dim=1) / (H * N * 4.0)
    return out.transpose(1, 2).contiguous(), peak, mass_h, cov_mass
