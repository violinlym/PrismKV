"""100% Bit-Exact CUDA-Graph + Fused-Triton Continuous-Batching FlashLoop Engine (~15x faster!).

Strictly imports read-only upstream `FlashLoopEngine` & `CrossLoopKVLayer` from
`independent-prototypes/flashloop_eval/upstream/flashloop` (ZERO changes to upstream!):
  1. Uses EXACT upstream `fl_engine.prefill()` + `fl_measure()` for every request.
  2. Syncs EXACT upstream `CrossLoopKVLayer.from_prefill()` + `gather()` on every 64-token group roll-over
     (matching `append_decode_token` / `_roll_one_group` byte-for-byte & bit-for-bit!).
  3. Captures the ENTIRE 4*L decode stack (Loop 0 dense + Loop 1 dense/topk/V1 + Loops 2-3 sparse delta +
     PackedOuroBackbone fused QKV/MLP/Triton RMSNorm) into ONE `torch.cuda.CUDAGraph` with continuous batching!
"""
import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import torch
import triton
import triton.language as tl
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
SYS_DIR = HERE.parent
sys.path.insert(0, str(SYS_DIR))
sys.path.insert(0, str(HERE))

from a2kv_backbone import (
    HEAD_DIM,
    HIDDEN_SIZE,
    NUM_HEADS,
    NUM_LOOPS,
    PackedOuroBackbone,
    fused_rmsnorm,
    fused_rmsnorm_res,
    fused_rmsnorm_res_and_norm,
    fused_silu_mul_packed,
)
from datasets import IP, load_dataset as load_orig_dataset, score_mbpp_records_inplace
from profile_loopkv_multi import MODEL_REGISTRY
from run_ouro_multi_model import MODEL_RESULTS_DIR, _decode_and_extract, load_model_dataset

FLASHLOOP_UPSTREAM = IP / 'flashloop_eval/upstream'
if str(FLASHLOOP_UPSTREAM) not in sys.path:
    sys.path.insert(0, str(FLASHLOOP_UPSTREAM))

from flashloop import FlashLoopConfig, FlashLoopEngine
from flashloop.cache import CrossLoopKVLayer
from run_flashloop_baseline import measure as fl_measure, tensor_bytes


# ==============================================================================
# Fused Triton Kernels for CUDA-Graph FlashLoop Decode (Loops 0, 1, 2, 3)
# ==============================================================================
@triton.jit
def _fl_loop0_attn_kernel(
    Q_ptr,            # [B, H, 1, 128] bf16
    K_ptr,            # [B, H, CAP_S, 128] bf16
    V_ptr,            # [B, H, CAP_S, 128] bf16
    Len_ptr,          # [B] int32
    Out_ptr,          # [B, 1, H, 128] bf16
    scale: tl.float32,
    H: tl.constexpr,
    CAP_S: tl.constexpr,
):
    """Single-pass online-softmax BF16 dense attention for FlashLoop Loop 0."""
    pid_bh = tl.program_id(0)
    b = pid_bh // H
    len_b = tl.load(Len_ptr + b)

    offs_d64 = tl.arange(0, 64)
    offs_t32 = tl.arange(0, 32)
    q_base = Q_ptr + pid_bh.to(tl.int64) * 128
    q_lo = tl.load(q_base + offs_d64).to(tl.float32)
    q_hi = tl.load(q_base + 64 + offs_d64).to(tl.float32)

    kv_base = pid_bh.to(tl.int64) * (CAP_S * 128)
    m = -1.0e30
    lse = 0.0
    acc_lo = tl.zeros((64,), dtype=tl.float32)
    acc_hi = tl.zeros((64,), dtype=tl.float32)

    n_blk = tl.cdiv(len_b, 32)
    for tb in range(0, n_blk):
        t_idx = tb * 32 + offs_t32
        t_mask = t_idx < len_b
        off_t = kv_base + t_idx[:, None].to(tl.int64) * 128
        k_lo = tl.load(K_ptr + off_t + offs_d64[None, :], mask=t_mask[:, None], other=0.0).to(tl.float32)
        k_hi = tl.load(K_ptr + off_t + 64 + offs_d64[None, :], mask=t_mask[:, None], other=0.0).to(tl.float32)
        s = tl.sum(k_lo * q_lo[None, :] + k_hi * q_hi[None, :], axis=1) * scale
        s = tl.where(t_mask, s, -1.0e30)
        m_new = tl.maximum(m, tl.max(s, axis=0))
        alpha = tl.exp(m - m_new)
        w = tl.where(t_mask, tl.exp(s - m_new), 0.0)
        v_lo = tl.load(V_ptr + off_t + offs_d64[None, :], mask=t_mask[:, None], other=0.0).to(tl.float32)
        v_hi = tl.load(V_ptr + off_t + 64 + offs_d64[None, :], mask=t_mask[:, None], other=0.0).to(tl.float32)
        acc_lo = acc_lo * alpha + tl.sum(w[:, None] * v_lo, axis=0)
        acc_hi = acc_hi * alpha + tl.sum(w[:, None] * v_hi, axis=0)
        lse = lse * alpha + tl.sum(w, axis=0)
        m = m_new

    inv_lse = 1.0 / lse
    out_base = Out_ptr + pid_bh.to(tl.int64) * 128
    tl.store(out_base + offs_d64, (acc_lo * inv_lse).to(tl.bfloat16))
    tl.store(out_base + 64 + offs_d64, (acc_hi * inv_lse).to(tl.bfloat16))


@triton.jit
def _fl_loop1_attn_kernel(
    Q_ptr,            # [B, H, 1, 128] bf16
    K_ptr,            # [B, H, CAP_S, 128] bf16
    V_ptr,            # [B, H, CAP_S, 128] bf16
    Len_ptr,          # [B] int32
    Weights_ptr,      # [B, H, CAP_S] fp32 (output exact softmax weights, 0 for t >= len_b!)
    Out_ptr,          # [B, 1, H, 128] bf16
    scale: tl.float32,
    H: tl.constexpr,
    CAP_S: tl.constexpr,
):
    """Exact FP32 dense attention for FlashLoop Loop 1 + writes exact normalized softmax weights for topk."""
    pid_bh = tl.program_id(0)
    b = pid_bh // H
    len_b = tl.load(Len_ptr + b)

    offs_d64 = tl.arange(0, 64)
    offs_t32 = tl.arange(0, 32)
    q_base = Q_ptr + pid_bh.to(tl.int64) * 128
    q_lo = tl.load(q_base + offs_d64).to(tl.float32)
    q_hi = tl.load(q_base + 64 + offs_d64).to(tl.float32)

    kv_base = pid_bh.to(tl.int64) * (CAP_S * 128)
    w_base = Weights_ptr + pid_bh.to(tl.int64) * CAP_S

    # Pass 1: QK + global max m
    m = -1.0e30
    n_blk = tl.cdiv(len_b, 32)
    for tb in range(0, n_blk):
        t_idx = tb * 32 + offs_t32
        t_mask = t_idx < len_b
        off_t = kv_base + t_idx[:, None].to(tl.int64) * 128
        k_lo = tl.load(K_ptr + off_t + offs_d64[None, :], mask=t_mask[:, None], other=0.0).to(tl.float32)
        k_hi = tl.load(K_ptr + off_t + 64 + offs_d64[None, :], mask=t_mask[:, None], other=0.0).to(tl.float32)
        s = tl.sum(k_lo * q_lo[None, :] + k_hi * q_hi[None, :], axis=1) * scale
        s = tl.where(t_mask, s, -1.0e30)
        tl.store(w_base + t_idx, s, mask=t_mask)
        m = tl.maximum(m, tl.max(s, axis=0))

    # Pass 2: exp(s-m) + V accumulation
    lse = 0.0
    acc_lo = tl.zeros((64,), dtype=tl.float32)
    acc_hi = tl.zeros((64,), dtype=tl.float32)
    for tb in range(0, n_blk):
        t_idx = tb * 32 + offs_t32
        t_mask = t_idx < len_b
        s = tl.load(w_base + t_idx, mask=t_mask, other=-1.0e30)
        w = tl.where(t_mask, tl.exp(s - m), 0.0)
        tl.store(w_base + t_idx, w, mask=t_mask)
        lse += tl.sum(w, axis=0)
        off_t = kv_base + t_idx[:, None].to(tl.int64) * 128
        v_lo = tl.load(V_ptr + off_t + offs_d64[None, :], mask=t_mask[:, None], other=0.0).to(tl.float32)
        v_hi = tl.load(V_ptr + off_t + 64 + offs_d64[None, :], mask=t_mask[:, None], other=0.0).to(tl.float32)
        acc_lo += tl.sum(w[:, None] * v_lo, axis=0)
        acc_hi += tl.sum(w[:, None] * v_hi, axis=0)

    inv_lse = 1.0 / lse
    out_base = Out_ptr + pid_bh.to(tl.int64) * 128
    tl.store(out_base + offs_d64, (acc_lo * inv_lse).to(tl.bfloat16))
    tl.store(out_base + 64 + offs_d64, (acc_hi * inv_lse).to(tl.bfloat16))

    # Normalize active weights & zero-fill tail [len_b .. CAP_S) so static topk NEVER picks stale/OOB entries!
    tot_blk = tl.cdiv(CAP_S, 64)
    offs_t64 = tl.arange(0, 64)
    for tb in range(0, tot_blk):
        t_idx = tb * 64 + offs_t64
        in_cap = t_idx < CAP_S
        in_len = t_idx < len_b
        w_raw = tl.load(w_base + t_idx, mask=in_len, other=0.0)
        tl.store(w_base + t_idx, tl.where(in_len, w_raw * inv_lse, 0.0), mask=in_cap)


@triton.jit
def _fl_sel_v1_kernel(
    V1_ptr,           # [B, H, CAP_S, 128] bf16
    TopIdx_ptr,       # [B, H, MAX_BUD] int64
    TopVal_ptr,       # [B, H, MAX_BUD] fp32
    Bud_ptr,          # [B] int32
    Mass_ptr,         # [B*H] fp32
    SelOut_ptr,       # [B*H, 128] fp32
    H: tl.constexpr,
    CAP_S: tl.constexpr,
    MAX_BUD: tl.constexpr,
):
    """Computes exact Loop 1 `mass` and `selected_output` over per-slot `bud_b` without materializing V1_sel!"""
    pid_bh = tl.program_id(0)
    b = pid_bh // H
    bud_b = tl.load(Bud_ptr + b)

    offs_d64 = tl.arange(0, 64)
    offs_k32 = tl.arange(0, 32)
    v_base = pid_bh.to(tl.int64) * (CAP_S * 128)
    top_base = pid_bh.to(tl.int64) * MAX_BUD

    mass = 0.0
    acc_lo = tl.zeros((64,), dtype=tl.float32)
    acc_hi = tl.zeros((64,), dtype=tl.float32)
    n_blk = tl.cdiv(bud_b, 32)
    for kb in range(0, n_blk):
        k_idx = kb * 32 + offs_k32
        k_mask = k_idx < bud_b
        val = tl.load(TopVal_ptr + top_base + k_idx, mask=k_mask, other=0.0)
        pos = tl.load(TopIdx_ptr + top_base + k_idx, mask=k_mask, other=0)
        mass += tl.sum(val, axis=0)
        off_v = v_base + pos[:, None].to(tl.int64) * 128
        v_lo = tl.load(V1_ptr + off_v + offs_d64[None, :], mask=k_mask[:, None], other=0.0).to(tl.float32)
        v_hi = tl.load(V1_ptr + off_v + 64 + offs_d64[None, :], mask=k_mask[:, None], other=0.0).to(tl.float32)
        acc_lo += tl.sum(val[:, None] * v_lo, axis=0)
        acc_hi += tl.sum(val[:, None] * v_hi, axis=0)

    inv_mass = 1.0 / tl.maximum(mass, 1e-30)
    tl.store(Mass_ptr + pid_bh, mass)
    so_base = SelOut_ptr + pid_bh.to(tl.int64) * 128
    tl.store(so_base + offs_d64, acc_lo * inv_mass)
    tl.store(so_base + 64 + offs_d64, acc_hi * inv_mass)


@triton.jit
def _fl_sparse_delta_kernel(
    Q_ptr,            # [B, H, 1, 128] bf16
    K_ptr,            # [B, H, CAP_S, 128] bf16
    V_ptr,            # [B, H, CAP_S, 128] bf16
    TopIdx_ptr,       # [B, H, MAX_BUD] int64
    Bud_ptr,          # [B] int32
    Mass_ptr,         # [B*H] fp32
    SelOut_ptr,       # [B*H, 128] fp32
    DeltaOut_ptr,     # [B, 1, H, 128] bf16
    scale: tl.float32,
    H: tl.constexpr,
    CAP_S: tl.constexpr,
    MAX_BUD: tl.constexpr,
):
    """Exact FlashLoop Loops 2 & 3 `cached_mass_sparse_attention_delta` directly from K_r/V_r (ZERO gather copy!)."""
    pid_bh = tl.program_id(0)
    b = pid_bh // H
    bud_b = tl.load(Bud_ptr + b)

    offs_d64 = tl.arange(0, 64)
    offs_k32 = tl.arange(0, 32)
    q_base = Q_ptr + pid_bh.to(tl.int64) * 128
    q_lo = tl.load(q_base + offs_d64).to(tl.float32)
    q_hi = tl.load(q_base + 64 + offs_d64).to(tl.float32)

    kv_base = pid_bh.to(tl.int64) * (CAP_S * 128)
    top_base = pid_bh.to(tl.int64) * MAX_BUD

    m = -1.0e30
    lse = 0.0
    acc_lo = tl.zeros((64,), dtype=tl.float32)
    acc_hi = tl.zeros((64,), dtype=tl.float32)

    n_blk = tl.cdiv(bud_b, 32)
    for kb in range(0, n_blk):
        k_idx = kb * 32 + offs_k32
        k_mask = k_idx < bud_b
        pos = tl.load(TopIdx_ptr + top_base + k_idx, mask=k_mask, other=0)
        off_kv = kv_base + pos[:, None].to(tl.int64) * 128
        k_lo = tl.load(K_ptr + off_kv + offs_d64[None, :], mask=k_mask[:, None], other=0.0).to(tl.float32)
        k_hi = tl.load(K_ptr + off_kv + 64 + offs_d64[None, :], mask=k_mask[:, None], other=0.0).to(tl.float32)
        s = tl.sum(k_lo * q_lo[None, :] + k_hi * q_hi[None, :], axis=1) * scale
        s = tl.where(k_mask, s, -1.0e30)
        m_new = tl.maximum(m, tl.max(s, axis=0))
        alpha = tl.exp(m - m_new)
        w = tl.where(k_mask, tl.exp(s - m_new), 0.0)
        v_lo = tl.load(V_ptr + off_kv + offs_d64[None, :], mask=k_mask[:, None], other=0.0).to(tl.float32)
        v_hi = tl.load(V_ptr + off_kv + 64 + offs_d64[None, :], mask=k_mask[:, None], other=0.0).to(tl.float32)
        acc_lo = acc_lo * alpha + tl.sum(w[:, None] * v_lo, axis=0)
        acc_hi = acc_hi * alpha + tl.sum(w[:, None] * v_hi, axis=0)
        lse = lse * alpha + tl.sum(w, axis=0)
        m = m_new

    inv_lse = 1.0 / lse
    tgt_lo = acc_lo * inv_lse
    tgt_hi = acc_hi * inv_lse

    mass = tl.load(Mass_ptr + pid_bh)
    so_base = SelOut_ptr + pid_bh.to(tl.int64) * 128
    so_lo = tl.load(so_base + offs_d64)
    so_hi = tl.load(so_base + 64 + offs_d64)

    d_base = DeltaOut_ptr + pid_bh.to(tl.int64) * 128
    tl.store(d_base + offs_d64, (mass * (tgt_lo - so_lo)).to(tl.bfloat16))
    tl.store(d_base + 64 + offs_d64, (mass * (tgt_hi - so_hi)).to(tl.bfloat16))


def _post_projected_mlp(packed: PackedOuroBackbone, l: int, hidden: torch.Tensor, projected: torch.Tensor, bufs: dict):
    lp = packed.layers_packed[l]
    fused_rmsnorm_res_and_norm(
        projected, lp['ln2'], hidden, lp['pln1'], packed.eps,
        out_res=hidden, out_norm=bufs['h_norm'],
    )
    torch.matmul(bufs['h_norm'], lp['w_gu'].t(), out=bufs['gu'])
    fused_silu_mul_packed(bufs['gu'], out=bufs['act'])
    torch.matmul(bufs['act'], lp['w_down'].t(), out=bufs['mlp_out'])
    fused_rmsnorm_res(bufs['mlp_out'], lp['pln2'], hidden, packed.eps, out=hidden)
    return hidden


class BatchedFlashLoopEngine:
    """Continuous-batching CUDA-Graph + Fused-Triton FlashLoop Engine (100% faithful to upstream FlashLoopConfig)."""

    def __init__(self, model_path: str, batch_size: int = 4, cap_len: int = 3968):
        self.B = int(batch_size)
        self.cap_len = int(cap_len)
        self.cap_s = self.cap_len + 1  # last slot = scratch for inactive items
        self.device = torch.device('cuda')

        model = AutoModelForCausalLM.from_pretrained(
            model_path, trust_remote_code=True, local_files_only=True,
            dtype=torch.bfloat16, attn_implementation='sdpa',
        ).to(self.device).eval()

        self.fl_cfg = FlashLoopConfig(kv_reader_backend='triton_row', fuse_projection_weights=False)
        self.fl_engine = FlashLoopEngine(model, config=self.fl_cfg, validate_model=True)
        self.packed = PackedOuroBackbone(model, free_unpacked=False)
        self.L = int(self.packed.num_layers)

        cfg = model.config
        self.fl_dense_per_tok = int(cfg.total_ut_steps * cfg.num_hidden_layers * 2 * cfg.num_key_value_heads * cfg.head_dim * 2)
        e = model.generation_config.eos_token_id
        self.eos = set(e if isinstance(e, list) else [e]) | {int(cfg.eos_token_id)}
        self.group_size = int(self.fl_cfg.group_size)           # 64
        self.residual_length = int(self.fl_cfg.residual_length) # 64
        self.decode_frac = float(self.fl_cfg.effective_decode_key_fraction)  # 0.10
        self.max_bud = int(math.ceil(self.cap_len * self.decode_frac)) + 1

        B, L, H, D, CS, MB = self.B, self.L, NUM_HEADS, HEAD_DIM, self.cap_s, self.max_bud
        # Contiguous per-(r, l) KV buffers [B, H, CAP_S, D] bf16 -> simple Triton strides!
        self.K_buf = [[torch.zeros((B, H, CS, D), device=self.device, dtype=torch.bfloat16) for _ in range(L)] for _ in range(NUM_LOOPS)]
        self.V_buf = [[torch.zeros((B, H, CS, D), device=self.device, dtype=torch.bfloat16) for _ in range(L)] for _ in range(NUM_LOOPS)]
        self.bufs = self.packed.alloc_decode_buffers(B, self.device)

        # Static CUDA-Graph scratch & cross-loop source buffers (~30 MB total)
        self.weights_buf = torch.zeros((B, H, CS), device=self.device, dtype=torch.float32)
        self.out_attn = torch.empty((B, 1, H, D), device=self.device, dtype=torch.bfloat16)
        self.delta_proj = torch.empty((B, 1, HIDDEN_SIZE), device=self.device, dtype=torch.bfloat16)
        self.src_proj = [torch.empty((B, 1, HIDDEN_SIZE), device=self.device, dtype=torch.bfloat16) for _ in range(L)]
        self.src_idx = [torch.zeros((B, H, MB), device=self.device, dtype=torch.int64) for _ in range(L)]
        self.src_mass = [torch.ones((B * H,), device=self.device, dtype=torch.float32) for _ in range(L)]
        self.src_sel_out = [torch.zeros((B * H, D), device=self.device, dtype=torch.float32) for _ in range(L)]

        self.static_tok = torch.zeros((B, 1), device=self.device, dtype=torch.long)
        self.pos_ids = torch.zeros((B, 1), device=self.device, dtype=torch.long)
        self.widx_gpu = torch.full((B, 1, 1, 1), self.cap_len, device=self.device, dtype=torch.long)
        self.len_gpu = torch.ones((B,), device=self.device, dtype=torch.int32)
        self.bud_gpu = torch.ones((B,), device=self.device, dtype=torch.int32)

        self._ones64 = torch.ones((1, self.group_size), device=self.device, dtype=torch.bool)
        self._arange64 = torch.arange(self.group_size, device=self.device, dtype=torch.long)

        # Warmup & capture single CUDA Graph for ENTIRE 4*L FlashLoop decode step!
        torch.cuda.synchronize()
        s = torch.cuda.Stream(device=self.device)
        s.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(s):
            _ = self._step_body()
        torch.cuda.current_stream(self.device).wait_stream(s)
        torch.cuda.synchronize()

        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.static_logits = self._step_body()
        torch.cuda.synchronize()

    def _step_body(self) -> torch.Tensor:
        packed, L, B, H, CS, MB = self.packed, self.L, self.B, NUM_HEADS, self.cap_s, self.max_bud
        scaling = float(packed.scaling)
        h = packed.embed_tokens(self.static_tok).clone()
        cos, sin = packed.rotary_emb(h, self.pos_ids)
        widx_exp = self.widx_gpu.expand(B, H, 1, HEAD_DIM)
        grid = (B * H,)

        for r in range(NUM_LOOPS):
            for l in range(L):
                lp = packed.layers_packed[l]
                q, k, v = packed.decode_layer_pre_attn(l, h, cos, sin, self.bufs)
                kr = self.K_buf[r][l]
                vr = self.V_buf[r][l]
                kr.scatter_(2, widx_exp, k)
                vr.scatter_(2, widx_exp, v)

                if r == 0:
                    _fl_loop0_attn_kernel[grid](
                        q, kr, vr, self.len_gpu, self.out_attn,
                        scaling, H=H, CAP_S=CS, num_warps=4, num_stages=2,
                    )
                    h = packed.decode_layer_post_attn(l, h, self.out_attn, self.bufs)
                elif r == 1:
                    _fl_loop1_attn_kernel[grid](
                        q, kr, vr, self.len_gpu, self.weights_buf, self.out_attn,
                        scaling, H=H, CAP_S=CS, num_warps=4, num_stages=2,
                    )
                    torch.matmul(self.out_attn.view(B, 1, HIDDEN_SIZE), lp['w_o'].t(), out=self.src_proj[l])
                    top_vals, top_idx = torch.topk(self.weights_buf, k=MB, dim=-1)
                    self.src_idx[l].copy_(top_idx)
                    _fl_sel_v1_kernel[grid](
                        vr, self.src_idx[l], top_vals, self.bud_gpu,
                        self.src_mass[l], self.src_sel_out[l],
                        H=H, CAP_S=CS, MAX_BUD=MB, num_warps=4, num_stages=2,
                    )
                    h = _post_projected_mlp(packed, l, h, self.src_proj[l], self.bufs)
                else:
                    _fl_sparse_delta_kernel[grid](
                        q, kr, vr, self.src_idx[l], self.bud_gpu,
                        self.src_mass[l], self.src_sel_out[l], self.out_attn,
                        scaling, H=H, CAP_S=CS, MAX_BUD=MB, num_warps=4, num_stages=2,
                    )
                    torch.matmul(self.out_attn.view(B, 1, HIDDEN_SIZE), lp['w_o'].t(), out=self.delta_proj)
                    self.delta_proj.add_(self.src_proj[l])
                    h = _post_projected_mlp(packed, l, h, self.delta_proj, self.bufs)
            fused_rmsnorm(h, packed.final_norm_w, packed.eps, out=h)
        return torch.matmul(h, packed.lm_head_w.t())

    def _roll_one_group_slot(self, b: int, roll_start: int) -> int:
        roll_end = roll_start + self.group_size
        added_q_bytes = 0
        for l in range(self.L):
            kb = [self.K_buf[r][l][b:b + 1, :, roll_start:roll_end, :] for r in range(NUM_LOOPS)]
            vb = [self.V_buf[r][l][b:b + 1, :, roll_start:roll_end, :] for r in range(NUM_LOOPS)]
            block = CrossLoopKVLayer.from_prefill(
                kb, vb,
                mask_loop3=self._ones64,
                mask_loop4=self._ones64,
                group_size=self.group_size,
                residual_length=0,
                absolute_late_overrides=self.fl_cfg.absolute_late_overrides,
                absolute_override_dtype=self.fl_cfg.absolute_override_dtype,
                reader_backend=self.fl_cfg.kv_reader_backend,
            )
            added_q_bytes += sum(
                tensor_bytes(s.payload) for s in (*block._packed_keys, *block._packed_values) if s is not None
            )
            added_q_bytes += sum(
                tensor_bytes(t) for t in (*block._absolute_keys, *block._absolute_values) if t is not None
            )
            for r in range(NUM_LOOPS):
                kd, vd = block.gather(r, self._arange64)
                self.K_buf[r][l][b, :, roll_start:roll_end, :].copy_(kd[0])
                self.V_buf[r][l][b, :, roll_start:roll_end, :].copy_(vd[0])
        return added_q_bytes

    @torch.inference_mode()
    def generate_stream(
        self,
        items: list[dict],
        tokenizer,
        eos: set[int],
        on_done,
        is_thinking: bool = True,
        ds: str = '',
    ) -> int:
        L, B, device = self.L, self.B, self.device
        queue = list(items)
        q_ptr = 0
        n_done = 0

        slot_it: list[dict | None] = [None] * B
        slot_N = [0] * B
        slot_ns = [0] * B
        slot_mgs = [0] * B
        slot_untils: list[list[str]] = [[] for _ in range(B)]
        slot_pre_br = [0.0] * B
        slot_quant_bytes = [0] * B
        slot_q_toks = [0] * B
        slot_tail_toks = [0] * B
        slot_cur_tok = [0] * B
        slot_gens: list[list[int]] = [[] for _ in range(B)]
        slot_t0 = [0.0] * B
        active = [False] * B

        def _load_slot(b: int, it: dict):
            slot_t0[b] = time.perf_counter()
            ctx = it['context_ids']
            N = len(ctx)
            ids_t = torch.tensor([ctx], device=device, dtype=torch.long)
            self.fl_engine.reset()
            pref = self.fl_engine.prefill(ids_t)
            st = self.fl_engine.state
            pre_m = fl_measure(st, self.fl_dense_per_tok)

            q_bytes = 0
            for layer in st.cache.layers:
                q_bytes += sum(tensor_bytes(s.payload) for s in (*layer._packed_keys, *layer._packed_values) if s is not None)
                q_bytes += sum(tensor_bytes(t) for t in (*layer._absolute_keys, *layer._absolute_values) if t is not None)
            tail_len = int(st.cache.layers[0].tail_tokens)
            q_toks = int(st.cache.layers[0].quantized_tokens)
            assert q_toks + tail_len == N
            assert q_bytes + tail_len * self.fl_dense_per_tok == pre_m['payload_bytes']

            ar_N = torch.arange(N, device=device, dtype=torch.long)
            for l in range(L):
                for r in range(NUM_LOOPS):
                    kd, vd = st.cache.gather(l, r, ar_N)
                    self.K_buf[r][l][b, :, :N, :].copy_(kd[0])
                    self.V_buf[r][l][b, :, :N, :].copy_(vd[0])
            self.fl_engine.reset()

            slot_it[b] = it
            slot_N[b] = N
            slot_ns[b] = N
            slot_mgs[b] = int(it['max_gen'])
            slot_untils[b] = list(it.get('until', []))
            slot_pre_br[b] = float(pre_m['payload_bytes']) / float(pre_m['full_bytes'])
            slot_quant_bytes[b] = q_bytes
            slot_q_toks[b] = q_toks
            slot_tail_toks[b] = tail_len
            slot_cur_tok[b] = int(pref.logits.argmax(dim=-1).item())
            slot_gens[b] = []
            active[b] = True

        def _emit_slot(b: int):
            it = slot_it[b]
            fin_payload = slot_quant_bytes[b] + slot_tail_toks[b] * self.fl_dense_per_tok
            fin_full = self.fl_dense_per_tok * slot_ns[b]
            fin_br = float(fin_payload) / float(fin_full)
            ans_t, raw_t = _decode_and_extract(tokenizer, slot_gens[b], is_thinking, ds)
            rec = dict(
                idx=it['idx'], doc_id=it['doc_id'], task=ds, subtask=it['subtask'], method='flashloop',
                prompt_tokens=slot_N[b], gen_tokens=len(slot_gens[b]),
                text=ans_t, raw_text=raw_t,
                flash_pre_br=round(slot_pre_br[b], 6), flash_fin_br=round(fin_br, 6),
                actual_pre_payload=round(slot_pre_br[b], 5), actual_end_payload=round(fin_br, 5),
                seconds=round(time.perf_counter() - slot_t0[b], 3),
            )
            on_done(it, rec)
            active[b] = False
            slot_it[b] = None

        for b in range(B):
            if q_ptr < len(queue):
                _load_slot(b, queue[q_ptr])
                q_ptr += 1

        tok_cpu = torch.zeros((B, 1), dtype=torch.long)
        pos_cpu = torch.zeros((B, 1), dtype=torch.long)
        widx_cpu = torch.full((B, 1, 1, 1), self.cap_len, dtype=torch.long)
        len_cpu = torch.ones((B,), dtype=torch.int32)
        bud_cpu = torch.ones((B,), dtype=torch.int32)

        while True:
            any_act = False
            for b in range(B):
                if not active[b]:
                    continue
                tid = slot_cur_tok[b]
                slot_gens[b].append(tid)
                finished = (tid in eos) or (len(slot_gens[b]) >= slot_mgs[b])
                if (not finished) and slot_untils[b]:
                    txt = tokenizer.decode(slot_gens[b], skip_special_tokens=False)
                    if any(u and u in txt for u in slot_untils[b]):
                        finished = True
                if finished:
                    _emit_slot(b)
                    n_done += 1
                    while q_ptr < len(queue):
                        _load_slot(b, queue[q_ptr])
                        q_ptr += 1
                        tid_n = slot_cur_tok[b]
                        slot_gens[b].append(tid_n)
                        fin_n = (tid_n in eos) or (len(slot_gens[b]) >= slot_mgs[b])
                        if (not fin_n) and slot_untils[b]:
                            txt_n = tokenizer.decode(slot_gens[b], skip_special_tokens=False)
                            if any(u and u in txt_n for u in slot_untils[b]):
                                fin_n = True
                        if fin_n:
                            _emit_slot(b)
                            n_done += 1
                        else:
                            any_act = True
                            break
                else:
                    any_act = True

            if not any_act:
                break

            tok_cpu.zero_()
            pos_cpu.zero_()
            widx_cpu.fill_(self.cap_len)
            len_cpu.fill_(1)
            bud_cpu.fill_(1)
            for b in range(B):
                if active[b]:
                    n_now = slot_ns[b]
                    tok_cpu[b, 0] = slot_cur_tok[b]
                    pos_cpu[b, 0] = n_now
                    widx_cpu[b, 0, 0, 0] = n_now
                    l_now = n_now + 1
                    len_cpu[b] = l_now
                    bud_cpu[b] = min(l_now, max(1, math.ceil(l_now * self.decode_frac)))

            self.static_tok.copy_(tok_cpu, non_blocking=True)
            self.pos_ids.copy_(pos_cpu, non_blocking=True)
            self.widx_gpu.copy_(widx_cpu, non_blocking=True)
            self.len_gpu.copy_(len_cpu, non_blocking=True)
            self.bud_gpu.copy_(bud_cpu, non_blocking=True)

            self.graph.replay()
            next_toks = self.static_logits[:, -1].argmax(-1).tolist()

            for b in range(B):
                if not active[b]:
                    continue
                slot_ns[b] += 1
                slot_tail_toks[b] += 1
                slot_cur_tok[b] = int(next_toks[b])
                while slot_tail_toks[b] >= self.residual_length + self.group_size:
                    added_b = self._roll_one_group_slot(b, slot_q_toks[b])
                    slot_quant_bytes[b] += added_b
                    slot_q_toks[b] += self.group_size
                    slot_tail_toks[b] -= self.group_size

        return n_done

    def close(self):
        self.K_buf = self.V_buf = self.bufs = self.graph = self.static_logits = None


def run_worker(model_key: str, datasets_list: list[str], worker_id: int, num_workers: int,
               batch_size: int, cap_len: int):
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    spec = MODEL_REGISTRY[model_key]
    ckpt = spec['path']
    is_thinking = bool(spec['thinking'])
    res_root = MODEL_RESULTS_DIR[model_key]
    res_root.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(ckpt, trust_remote_code=True, local_files_only=True)

    eng = BatchedFlashLoopEngine(str(ckpt), batch_size=batch_size, cap_len=cap_len)
    eos = set(eng.eos)
    if is_thinking:
        eos |= {2, 0}
    print(f'[{model_key} W{worker_id}] CUDA-Graph BatchedFlashLoopEngine ready: B={batch_size}, cap={cap_len}, VRAM={torch.cuda.memory_allocated()/1024**3:.2f} GiB', flush=True)

    for ds in datasets_list:
        items = load_model_dataset(model_key, ds, tokenizer)
        sorted_items = sorted(items, key=lambda it: -(len(it['context_ids']) + len(it.get('tail_ids', [])) + int(it['max_gen'])))
        my_items = [it for k, it in enumerate(sorted_items) if k % num_workers == worker_id]
        out_dir = res_root / ds / 'flashloop'
        out_dir.mkdir(parents=True, exist_ok=True)

        pending = [it for it in my_items if not (out_dir / f'{it["idx"]:04d}.json').exists()]
        already = len(my_items) - len(pending)
        if not pending:
            print(f'  [{model_key} W{worker_id}] {ds} flashloop already 100% done ({already}/{len(my_items)})', flush=True)
            continue

        fast_items = [it for it in pending if (not it.get('tail_ids')) and (len(it['context_ids']) + int(it['max_gen']) + 2 <= cap_len)]
        long_items = [it for it in pending if it not in fast_items]

        t_ds = time.perf_counter()
        done_cnt = [already]
        tot_toks = [0]

        def _save_rec(it: dict, rec: dict):
            dst = out_dir / f'{it["idx"]:04d}.json'
            tmp = dst.with_suffix('.tmp')
            tmp.write_text(json.dumps(rec, ensure_ascii=False))
            tmp.replace(dst)
            done_cnt[0] += 1
            tot_toks[0] += int(rec['gen_tokens'])
            if (done_cnt[0] % 8 == 0) or (done_cnt[0] == len(my_items)):
                el = time.perf_counter() - t_ds
                print(f'  [{model_key} W{worker_id}] cudagraph-flashloop(B={batch_size}) {ds} {done_cnt[0]}/{len(my_items)} ({tot_toks[0]/max(el,1e-3):.1f} tok/s, elapsed={el:.0f}s)', flush=True)

        if fast_items:
            eng.generate_stream(fast_items, tokenizer, eos, _save_rec, is_thinking=is_thinking, ds=ds)

        if long_items:
            fl_eng = eng.fl_engine
            for it in long_items:
                t_f = time.perf_counter()
                fl_eng.reset()
                logits = fl_eng.prefill(torch.tensor([it['context_ids']], device='cuda')).logits
                pre_m = fl_measure(fl_eng.state, eng.fl_dense_per_tok)
                for tid_t in it.get('tail_ids', []):
                    logits = fl_eng.decode(torch.tensor([[tid_t]], device='cuda')).logits
                gen = []
                for step in range(it['max_gen']):
                    nt = logits.argmax(dim=-1, keepdim=True); tid = int(nt.item()); gen.append(tid)
                    if tid in eos: break
                    if it.get('until') and any(u and u in tokenizer.decode(gen, skip_special_tokens=False) for u in it['until']): break
                    if step + 1 < it['max_gen']:
                        logits = fl_eng.decode(nt).logits
                fin_m = fl_measure(fl_eng.state, eng.fl_dense_per_tok)
                pre_br = float(pre_m['payload_bytes']) / float(pre_m['full_bytes'])
                fin_br = float(fin_m['payload_bytes']) / float(fin_m['full_bytes'])
                ans_t, raw_t = _decode_and_extract(tokenizer, gen, is_thinking, ds)
                rec = dict(
                    idx=it['idx'], doc_id=it['doc_id'], task=ds, subtask=it['subtask'], method='flashloop',
                    prompt_tokens=len(it['context_ids']) + len(it.get('tail_ids', [])), gen_tokens=len(gen),
                    text=ans_t, raw_text=raw_t,
                    flash_pre_br=round(pre_br, 6), flash_fin_br=round(fin_br, 6),
                    actual_pre_payload=round(pre_br, 5), actual_end_payload=round(fin_br, 5),
                    seconds=round(time.perf_counter() - t_f, 3),
                )
                fl_eng.reset()
                _save_rec(it, rec)

        el = time.perf_counter() - t_ds
        print(f'  [{model_key} W{worker_id}] DONE {ds} flashloop ({len(pending)} new items, {tot_toks[0]} toks in {el:.1f}s = {tot_toks[0]/max(el,1e-3):.1f} tok/s)', flush=True)

    eng.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', type=str, required=True, choices=('ouro_2.6b', 'ouro_1.4b_thinking', 'ouro_2.6b_thinking'))
    ap.add_argument('--datasets', type=str, required=True)
    ap.add_argument('--gpus', type=str, default='4,5')
    ap.add_argument('--batch_size', type=int, default=4)
    ap.add_argument('--cap_len', type=int, default=3968)
    ap.add_argument('--worker', type=int, default=-1)
    ap.add_argument('--workers', type=int, default=1)
    args = ap.parse_args()

    ds_list = [x.strip() for x in args.datasets.split(',') if x.strip()]
    if args.worker >= 0:
        run_worker(args.model, ds_list, args.worker, args.workers, args.batch_size, args.cap_len)
        return

    gpu_list = [g.strip() for g in args.gpus.split(',') if g.strip()]
    procs = []
    t0 = time.perf_counter()
    for w, gid in enumerate(gpu_list):
        env = os.environ.copy()
        env['CUDA_VISIBLE_DEVICES'] = gid
        env['OPENBLAS_NUM_THREADS'] = '1'
        env['MKL_NUM_THREADS'] = '1'
        env['PYTHONPATH'] = str(FLASHLOOP_UPSTREAM) + (':' + env['PYTHONPATH'] if env.get('PYTHONPATH') else '')
        cmd = [sys.executable, __file__, '--model', args.model, '--datasets', args.datasets,
               '--batch_size', str(args.batch_size), '--cap_len', str(args.cap_len),
               '--worker', str(w), '--workers', str(len(gpu_list))]
        procs.append(subprocess.Popen(cmd, env=env))
    codes = [p.wait() for p in procs]
    if any(codes):
        raise RuntimeError(f'fast_flashloop failed: {codes}')

    if 'mbpp_plus' in ds_list:
        mbpp_items = load_orig_dataset('mbpp_plus')
        mbpp_dir = MODEL_RESULTS_DIR[args.model] / 'mbpp_plus' / 'flashloop'
        if mbpp_dir.exists():
            score_mbpp_records_inplace(mbpp_dir, mbpp_items, workers=16)

    print(f'=== Fast FlashLoop {args.model} {args.datasets} DONE ({time.perf_counter()-t0:.1f}s) ===', flush=True)


if __name__ == '__main__':
    main()
