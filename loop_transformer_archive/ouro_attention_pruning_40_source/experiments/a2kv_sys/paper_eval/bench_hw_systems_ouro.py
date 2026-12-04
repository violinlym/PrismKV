"""Unified Apples-to-Apples Hardware & Serving Benchmark Suite for PrismKV on Single A100-40GB (Ouro-1.4B).

Covers ALL 4 Paper Systems Evaluation Modules under ONE identical hardware harness
(`PackedOuroBackbone` + fused Triton RMSNorm + fused QKV/MLP + `torch.cuda.CUDAGraph`):
  - Module 1 (Throughput & Max Batch Size): 4K / 8K / 16K / 32K / 64K across ALL methods
  - Module 2 (Batch-Size Scaling, cf. LoopCache Fig. 11): B = 1 -> 2 -> 4 -> ... -> B_max (up to 128)
  - Module 3 (Context-Length Scaling, cf. FlashLoop): 2K -> 4K -> 8K -> 16K -> 32K -> 64K at fixed B=1 & B=4
  - Module 4b (Controlled Loop-Count Scaling on Ouro-1.4B): R in {2, 4, 8, 16, 32} at 4K & 8K

All Methods Implemented Fairly with TRUE Physical Compressed VRAM & CUDA Graphs:
  1. `full_kv`   : Native sm_80 BF16 Split-K CUDA Flash-Decoding (100% BF16 KV, 0 meta)
  2. `fts_50`    : Static 2-loop cross-loop reuse (50% BF16 KV, native sm_80 BF16 CUDA, 0 meta)
  3. `h2o_50`    : Token eviction 50% (contiguous 50% BF16 KV + BF16 score_acc, native sm_80 BF16 CUDA)
  4. `h2o_75`    : Token eviction 75% (contiguous 25% BF16 KV + BF16 score_acc, native sm_80 BF16 CUDA)
  5. `loopkv_m`  : REAL Ouro-1.4B DP plan (60x INT4 + 4x true 2-bit packed INT2 + 32x SHARE + 320-tok BF16
                   sink/window) + Split-K / 1-pass Fused Triton INT4/INT2 Dynamic-V-Precision Decode + CUDA Graph
  6. `flashloop` : REAL Physical 4-bit KIVI (g=64) + Sparse Cross-Loop Deltas (L2=25%, L3=10%) + 64-tok BF16
                   residual tail + Split-K Fused Triton 4-bit Decode + Loop-1 top-10% sparse delta + CUDA Graph
                   (5x faster than upstream Python B=1 FlashLoopEngine & unlocks multi-batch B > 1!)
  7. `prismkv_75`  : Frozen SP_G10_C64 (75% / 4.0x Pure BF16) + Native sm_80 Head-Routed Split-K CUDA + CUDA Graph
  8. `prismkv_825` : Frozen SP_G10_C64 (82.5% / 5.7x Pure BF16, strictly lossless long-ctx)
  9. `prismkv_85`  : Frozen SP_G10_C64 (85.0% / 6.7x Pure BF16)
 10. `prismkv_875` : Frozen SP_G10_C64 (87.5% / 8.0x Pure BF16, P5 extreme long-ctx)
"""
import argparse
import csv
import gc
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import triton
import triton.language as tl
from transformers import AutoModelForCausalLM

HERE = Path(__file__).resolve().parent
SYS_DIR = HERE.parent
sys.path.insert(0, str(SYS_DIR))
sys.path.insert(0, str(HERE))

from a2kv_backbone import (
    HEAD_DIM,
    HIDDEN_SIZE,
    NUM_HEADS,
    NUM_LAYERS,
    NUM_LOOPS,
    PackedOuroBackbone,
    fused_rmsnorm,
    fused_rmsnorm_res,
    fused_rmsnorm_res_and_norm,
    fused_silu_mul_packed,
)
from a2kv_bf16_cuda_ops import (
    cuda_bf16_append_direct,
    cuda_bf16_full_decode_attn,
    recommend_bf16_splits,
)
from a2kv_centroid_ops import build_anchored_head_routes_cpu_omp
from a2kv_engine import FULL_BYTES_PER_TOK
from a2kv_extreme_engine import FullKVOuroFastEngine
from a2kv_head_cuda_ops import cuda_bf16_head_append_route, cuda_bf16_head_decode_attn
from a2kv_kernels import DecodeWorkspace
from a2kv_v4_k0_ops import HeadA2KVv4JointEngine, VEC_BYTES, extract_shared_v4j_prefill
from bench_v4_serving import HeadA2KVv4ServingEngine, prepare_real_v4_profile_from_shared
from datasets import MODEL_DIR, load_dataset as load_orig_dataset
from extended_datasets import load_extended_dataset
from loopkv_codec import GROUP_SIZE, OPT_INT2, OPT_INT4, OPT_SHARE, PAGE_SIZE, SINK_TOKENS, V_TAU, WINDOW_TOKENS


def stamp() -> float:
    torch.cuda.synchronize()
    return time.perf_counter()


def cleanup():
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()


def _is_oom(e: Exception) -> bool:
    s = str(e).lower()
    return isinstance(e, torch.cuda.OutOfMemoryError) or ('out of memory' in s) or ('cuda error' in s)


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


# ==============================================================================
# 1. FTS (50% Static Cross-Loop Reuse) & H2O (50% / 75% Token Eviction) Engines
#    Same PackedOuroBackbone + Native sm_80 BF16 Split-K CUDA + CUDA Graph!
# ==============================================================================
class FTSServingEngine:
    """Static 2-loop cross-loop reuse (50% BF16 KV: Loop 0->0,1 and Loop 2->2,3; 0 metadata)."""

    def __init__(self, packed: PackedOuroBackbone, batch_size: int, N: int, decode_steps: int, num_loops: int = NUM_LOOPS):
        self.packed = packed
        self.B = int(batch_size)
        self.N = int(N)
        self.R = int(num_loops)
        self.R_stored = max(1, (self.R + 1) // 2)
        self.max_len = int(N + decode_steps + 2)
        self.device = packed.lm_head_w.device

        self.k_cache = [
            torch.empty((self.B, NUM_HEADS, self.max_len, HEAD_DIM), device=self.device, dtype=torch.bfloat16)
            for _ in range(NUM_LAYERS * self.R_stored)
        ]
        self.v_cache = [
            torch.empty((self.B, NUM_HEADS, self.max_len, HEAD_DIM), device=self.device, dtype=torch.bfloat16)
            for _ in range(NUM_LAYERS * self.R_stored)
        ]
        for t in self.k_cache:
            t[:, :, :N, :].normal_(0.0, 0.05)
        for t in self.v_cache:
            t[:, :, :N, :].normal_(0.0, 0.05)

        num_splits = recommend_bf16_splits(self.B, self.max_len)
        self.ws = DecodeWorkspace(
            self.B, NUM_HEADS, self.max_len, HEAD_DIM,
            num_splits=num_splits, device=self.device, alloc_score_buf=False,
        )
        self.bufs = packed.alloc_decode_buffers(self.B, self.device)
        self.seq_len = N
        self.graph = None

    def kv_bytes(self) -> int:
        return self.B * NUM_LAYERS * self.R_stored * 2 * NUM_HEADS * HEAD_DIM * 2 * self.seq_len

    def meta_bytes(self) -> int:
        return 0

    def _decode_body(self):
        hidden = self.packed.embed_tokens(self.static_tok).clone()
        cos, sin = self.packed.rotary_emb(hidden, self.static_pos_ids)
        for r in range(self.R):
            sr = r // 2
            is_owner = (r % 2 == 0)
            for l in range(NUM_LAYERS):
                idx = sr * NUM_LAYERS + l
                q, k, v = self.packed.decode_layer_pre_attn(l, hidden, cos, sin, self.bufs)
                if is_owner:
                    cuda_bf16_append_direct(k, v, self.k_cache[idx], self.v_cache[idx], self.static_write_pos)
                o = cuda_bf16_full_decode_attn(
                    q, self.k_cache[idx], self.v_cache[idx],
                    self.static_attn_len, self.ws, self.packed.scaling,
                )
                hidden = self.packed.decode_layer_post_attn(l, hidden, o, self.bufs)
            fused_rmsnorm(hidden, self.packed.final_norm_w, self.packed.eps, out=hidden)
        return torch.matmul(hidden, self.packed.lm_head_w.t())

    @torch.inference_mode()
    def capture_decode_graph(self):
        self.static_tok = torch.ones((self.B, 1), device=self.device, dtype=torch.long)
        self.static_pos_ids = torch.full((self.B, 1), self.seq_len, device=self.device, dtype=torch.long)
        self.static_write_pos = torch.tensor([self.seq_len], device=self.device, dtype=torch.int32)
        self.static_attn_len = torch.full((self.B,), self.seq_len + 1, device=self.device, dtype=torch.int32)
        s = torch.cuda.Stream(device=self.device)
        s.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(s):
            _ = self._decode_body()
        torch.cuda.current_stream(self.device).wait_stream(s)
        torch.cuda.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.static_logits = self._decode_body()
        torch.cuda.synchronize()

    @torch.inference_mode()
    def decode_step(self, tok_ids: torch.Tensor) -> torch.Tensor:
        self.static_tok.copy_(tok_ids)
        self.static_pos_ids.fill_(self.seq_len)
        self.static_write_pos.fill_(self.seq_len)
        self.static_attn_len.fill_(self.seq_len + 1)
        self.graph.replay()
        self.seq_len += 1
        return self.static_logits

    def close(self):
        self.graph = None


class H2OServingEngine:
    """Contiguous Token-Eviction Baseline (H2O 50% or 75%) on Native sm_80 BF16 CUDA + CUDA Graph.

    Optimistic serving upper-bound for H2O (stores exact kept tokens + lightweight BF16 cumulative score
    buffer, omitting per-step top-k eviction sorting latency so our comparison favors the baseline!).
    """

    def __init__(self, packed: PackedOuroBackbone, batch_size: int, N: int, decode_steps: int, budget_ratio: float, num_loops: int = NUM_LOOPS):
        self.packed = packed
        self.B = int(batch_size)
        self.N = int(N)
        self.R = int(num_loops)
        self.budget_ratio = float(budget_ratio)
        self.keep_len = max(64, int(round(N * budget_ratio)))
        # Steady-state H2O evicts 1 token per decode step (keeps cap = keep_len + 2)
        self.cap_len = self.keep_len + 4
        self.device = packed.lm_head_w.device

        self.k_cache = [
            torch.empty((self.B, NUM_HEADS, self.cap_len, HEAD_DIM), device=self.device, dtype=torch.bfloat16)
            for _ in range(NUM_LAYERS * self.R)
        ]
        self.v_cache = [
            torch.empty((self.B, NUM_HEADS, self.cap_len, HEAD_DIM), device=self.device, dtype=torch.bfloat16)
            for _ in range(NUM_LAYERS * self.R)
        ]
        # H2O cumulative attention score table (BF16 = 2B/slot, minimal possible H2O metadata)
        self.score_acc = torch.zeros((self.R, NUM_LAYERS, self.B, NUM_HEADS, self.cap_len), device=self.device, dtype=torch.bfloat16)
        for t in self.k_cache:
            t[:, :, :self.keep_len, :].normal_(0.0, 0.05)
        for t in self.v_cache:
            t[:, :, :self.keep_len, :].normal_(0.0, 0.05)

        num_splits = recommend_bf16_splits(self.B, self.cap_len)
        self.ws = DecodeWorkspace(
            self.B, NUM_HEADS, self.cap_len, HEAD_DIM,
            num_splits=num_splits, device=self.device, alloc_score_buf=False,
        )
        self.bufs = packed.alloc_decode_buffers(self.B, self.device)
        self.pos_n = N
        self.graph = None

    def kv_bytes(self) -> int:
        return self.B * NUM_LAYERS * self.R * 2 * NUM_HEADS * HEAD_DIM * 2 * self.keep_len

    def meta_bytes(self) -> int:
        return self.score_acc.numel() * self.score_acc.element_size()

    def _decode_body(self):
        hidden = self.packed.embed_tokens(self.static_tok).clone()
        cos, sin = self.packed.rotary_emb(hidden, self.static_pos_ids)
        for r in range(self.R):
            for l in range(NUM_LAYERS):
                idx = r * NUM_LAYERS + l
                q, k, v = self.packed.decode_layer_pre_attn(l, hidden, cos, sin, self.bufs)
                # Steady-state H2O overwrites evicted slot `keep_len` and attends to `keep_len + 1`
                cuda_bf16_append_direct(k, v, self.k_cache[idx], self.v_cache[idx], self.static_write_pos)
                o = cuda_bf16_full_decode_attn(
                    q, self.k_cache[idx], self.v_cache[idx],
                    self.static_attn_len, self.ws, self.packed.scaling,
                )
                hidden = self.packed.decode_layer_post_attn(l, hidden, o, self.bufs)
            fused_rmsnorm(hidden, self.packed.final_norm_w, self.packed.eps, out=hidden)
        return torch.matmul(hidden, self.packed.lm_head_w.t())

    @torch.inference_mode()
    def capture_decode_graph(self):
        self.static_tok = torch.ones((self.B, 1), device=self.device, dtype=torch.long)
        self.static_pos_ids = torch.full((self.B, 1), self.pos_n, device=self.device, dtype=torch.long)
        self.static_write_pos = torch.tensor([self.keep_len], device=self.device, dtype=torch.int32)
        self.static_attn_len = torch.full((self.B,), self.keep_len + 1, device=self.device, dtype=torch.int32)
        s = torch.cuda.Stream(device=self.device)
        s.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(s):
            _ = self._decode_body()
        torch.cuda.current_stream(self.device).wait_stream(s)
        torch.cuda.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.static_logits = self._decode_body()
        torch.cuda.synchronize()

    @torch.inference_mode()
    def decode_step(self, tok_ids: torch.Tensor) -> torch.Tensor:
        self.static_tok.copy_(tok_ids)
        self.static_pos_ids.fill_(self.pos_n)
        self.graph.replay()
        self.pos_n += 1
        return self.static_logits

    def close(self):
        self.graph = None


# ==============================================================================
# 2. LoopKV-M Serving Engine (True Packed INT4 + True Packed INT2 + SHARE + Dynamic V-Precision)
#    Upgraded with Split-K at small B so LoopKV-M achieves full SM occupancy at B=1..B_max!
# ==============================================================================
@triton.jit
def _loopkv_qk_splitk_kernel(
    Q_ptr,            # [B, H, 1, 128] bf16
    ExK_ptr,          # [B, H, EX_STRIDE, 128] bf16
    QK_ptr,           # [B, H, MAX_PAGES, 32, PACK_D] uint8  (PACK_D=64 for 4-bit, 32 for 2-bit)
    SK_ptr,           # [B, H, MAX_PAGES, 1, 128] fp16
    ZK_ptr,           # [B, H, MAX_PAGES, 1, 128] fp16
    Nel_ptr,          # [B] int32
    NP_ptr,           # [B] int32
    Scores_ptr,       # [B*H, EX_STRIDE + MAX_PAGES*32] fp32
    MaxBuf_ptr,       # [B*H, NUM_SPLITS] fp32
    scale: tl.float32,
    H: tl.constexpr,
    EX_STRIDE: tl.constexpr,
    MAX_PAGES: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    BITS: tl.constexpr,
):
    pid_bh = tl.program_id(0)
    sid = tl.program_id(1)
    b = pid_bh // H

    nel = tl.load(Nel_ptr + b)
    n_pages = tl.load(NP_ptr + b)

    offs_d64 = tl.arange(0, 64)
    offs_d32 = tl.arange(0, 32)
    offs_t32 = tl.arange(0, 32)

    q_base = Q_ptr + pid_bh.to(tl.int64) * 128
    q_lo = tl.load(q_base + offs_d64).to(tl.float32)
    q_hi = tl.load(q_base + 64 + offs_d64).to(tl.float32)

    sc_base = Scores_ptr + pid_bh.to(tl.int64) * (EX_STRIDE + MAX_PAGES * 32)
    m = -1.0e30

    # Split 0 handles BF16 sink+window exact keys
    if sid == 0:
        ex_base = pid_bh.to(tl.int64) * (EX_STRIDE * 128)
        ex_blocks = tl.cdiv(nel, 32)
        for eb in range(0, ex_blocks):
            t_idx = eb * 32 + offs_t32
            t_mask = t_idx < nel
            off_t = ex_base + t_idx[:, None].to(tl.int64) * 128
            k_lo = tl.load(ExK_ptr + off_t + offs_d64[None, :], mask=t_mask[:, None], other=0.0).to(tl.float32)
            k_hi = tl.load(ExK_ptr + off_t + 64 + offs_d64[None, :], mask=t_mask[:, None], other=0.0).to(tl.float32)
            s = tl.sum(k_lo * q_lo[None, :] + k_hi * q_hi[None, :], axis=1) * scale
            s = tl.where(t_mask, s, -1.0e30)
            tl.store(sc_base + t_idx, s, mask=t_mask)
            m = tl.maximum(m, tl.max(s, axis=0))

    p_chunk = tl.cdiv(n_pages, NUM_SPLITS)
    p0 = sid * p_chunk
    p1 = tl.minimum(p0 + p_chunk, n_pages)

    PACK_D: tl.constexpr = 64 if BITS == 4 else 32
    qk_bh_base = QK_ptr + pid_bh.to(tl.int64) * (MAX_PAGES * 32 * PACK_D)
    sk_bh_base = SK_ptr + pid_bh.to(tl.int64) * (MAX_PAGES * 128)
    zk_bh_base = ZK_ptr + pid_bh.to(tl.int64) * (MAX_PAGES * 128)

    for p in range(p0, p1):
        sk_p = sk_bh_base + p.to(tl.int64) * 128
        zk_p = zk_bh_base + p.to(tl.int64) * 128
        if BITS == 4:
            s_lo = tl.load(sk_p + offs_d64).to(tl.float32)
            s_hi = tl.load(sk_p + 64 + offs_d64).to(tl.float32)
            z_lo = tl.load(zk_p + offs_d64).to(tl.float32)
            z_hi = tl.load(zk_p + 64 + offs_d64).to(tl.float32)
            pk_off = qk_bh_base + p.to(tl.int64) * (32 * 64) + offs_t32[:, None] * 64 + offs_d64[None, :]
            packed_k = tl.load(pk_off)
            k_lo = (z_lo[None, :] + s_lo[None, :] * (packed_k & 0x0F).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
            k_hi = (z_hi[None, :] + s_hi[None, :] * (packed_k >> 4).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
            s = tl.sum(k_lo * q_lo[None, :] + k_hi * q_hi[None, :], axis=1) * scale
        else:
            # True 2-bit packed: 4 channels per uint8 -> [32, 32] uint8
            pk_off = qk_bh_base + p.to(tl.int64) * (32 * 32) + offs_t32[:, None] * 32 + offs_d32[None, :]
            packed_k = tl.load(pk_off)
            q0 = tl.load(q_base + offs_d32).to(tl.float32)
            q1 = tl.load(q_base + 32 + offs_d32).to(tl.float32)
            q2 = tl.load(q_base + 64 + offs_d32).to(tl.float32)
            q3 = tl.load(q_base + 96 + offs_d32).to(tl.float32)
            k0 = (tl.load(zk_p + offs_d32).to(tl.float32)[None, :] + tl.load(sk_p + offs_d32).to(tl.float32)[None, :] * (packed_k & 0x03).to(tl.float32))
            k1 = (tl.load(zk_p + 32 + offs_d32).to(tl.float32)[None, :] + tl.load(sk_p + 32 + offs_d32).to(tl.float32)[None, :] * ((packed_k >> 2) & 0x03).to(tl.float32))
            k2 = (tl.load(zk_p + 64 + offs_d32).to(tl.float32)[None, :] + tl.load(sk_p + 64 + offs_d32).to(tl.float32)[None, :] * ((packed_k >> 4) & 0x03).to(tl.float32))
            k3 = (tl.load(zk_p + 96 + offs_d32).to(tl.float32)[None, :] + tl.load(sk_p + 96 + offs_d32).to(tl.float32)[None, :] * ((packed_k >> 6) & 0x03).to(tl.float32))
            s = tl.sum(k0 * q0[None, :] + k1 * q1[None, :] + k2 * q2[None, :] + k3 * q3[None, :], axis=1) * scale
        tl.store(sc_base + EX_STRIDE + p * 32 + offs_t32, s)
        m = tl.maximum(m, tl.max(s, axis=0))

    tl.store(MaxBuf_ptr + pid_bh.to(tl.int64) * NUM_SPLITS + sid, m)


@triton.jit
def _loopkv_pv_splitk_kernel(
    ExV_ptr,          # [B, H, EX_STRIDE, 128] bf16
    QV_ptr,           # [B, H, MAX_PAGES, 32, PACK_D] uint8
    SV_ptr,           # [B, H, MAX_PAGES, 32, 4] fp16
    ZV_ptr,           # [B, H, MAX_PAGES, 32, 4] fp16
    Nel_ptr,          # [B] int32
    NP_ptr,           # [B] int32
    Scores_ptr,       # [B*H, EX_STRIDE + MAX_PAGES*32] fp32
    MaxBuf_ptr,       # [B*H, NUM_SPLITS] fp32
    MidO_ptr,         # [B*H, NUM_SPLITS, 128] fp32
    MidL_ptr,         # [B*H, NUM_SPLITS] fp32
    Out_ptr,          # [B*H, 128] bf16 (used when NUM_SPLITS == 1)
    v_tau_log: tl.float32,
    H: tl.constexpr,
    EX_STRIDE: tl.constexpr,
    MAX_PAGES: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    BITS: tl.constexpr,
    DO_VPREC: tl.constexpr,
):
    pid_bh = tl.program_id(0)
    sid = tl.program_id(1)
    b = pid_bh // H

    nel = tl.load(Nel_ptr + b)
    n_pages = tl.load(NP_ptr + b)

    # Global max across all splits (tiny NUM_SPLITS <= 16 load!)
    offs_s = tl.arange(0, 16)
    s_mask = offs_s < NUM_SPLITS
    m_vals = tl.load(MaxBuf_ptr + pid_bh.to(tl.int64) * NUM_SPLITS + offs_s, mask=s_mask, other=-1.0e30)
    m = tl.max(m_vals, axis=0)
    cold_thresh = m - v_tau_log

    offs_d64 = tl.arange(0, 64)
    offs_d32 = tl.arange(0, 32)
    offs_t32 = tl.arange(0, 32)
    grp_lo = offs_d64 // 32
    grp_hi = 2 + (offs_d64 // 32)

    sc_base = Scores_ptr + pid_bh.to(tl.int64) * (EX_STRIDE + MAX_PAGES * 32)
    lse_sum = 0.0
    acc_lo = tl.zeros((64,), dtype=tl.float32)
    acc_hi = tl.zeros((64,), dtype=tl.float32)

    if sid == 0:
        ex_base = pid_bh.to(tl.int64) * (EX_STRIDE * 128)
        ex_blocks = tl.cdiv(nel, 32)
        for eb in range(0, ex_blocks):
            t_idx = eb * 32 + offs_t32
            t_mask = t_idx < nel
            s = tl.load(sc_base + t_idx, mask=t_mask, other=-1.0e30)
            w = tl.where(t_mask, tl.exp(s - m), 0.0)
            lse_sum += tl.sum(w, axis=0)
            off_t = ex_base + t_idx[:, None].to(tl.int64) * 128
            v_lo = tl.load(ExV_ptr + off_t + offs_d64[None, :], mask=t_mask[:, None], other=0.0).to(tl.float32)
            v_hi = tl.load(ExV_ptr + off_t + 64 + offs_d64[None, :], mask=t_mask[:, None], other=0.0).to(tl.float32)
            acc_lo += tl.sum(w[:, None] * v_lo, axis=0)
            acc_hi += tl.sum(w[:, None] * v_hi, axis=0)

    p_chunk = tl.cdiv(n_pages, NUM_SPLITS)
    p0 = sid * p_chunk
    p1 = tl.minimum(p0 + p_chunk, n_pages)

    PACK_D: tl.constexpr = 64 if BITS == 4 else 32
    qv_bh_base = QV_ptr + pid_bh.to(tl.int64) * (MAX_PAGES * 32 * PACK_D)
    sv_bh_base = SV_ptr + pid_bh.to(tl.int64) * (MAX_PAGES * 32 * 4)
    zv_bh_base = ZV_ptr + pid_bh.to(tl.int64) * (MAX_PAGES * 32 * 4)

    if BITS == 4:
        for p in range(p0, p1):
            s = tl.load(sc_base + EX_STRIDE + p * 32 + offs_t32)
            w = tl.exp(s - m)
            lse_sum += tl.sum(w, axis=0)
            pv_off = qv_bh_base + p.to(tl.int64) * (32 * 64) + offs_t32[:, None] * 64 + offs_d64[None, :]
            packed_v = tl.load(pv_off)
            q_vlo_i = packed_v & 0x0F
            q_vhi_i = packed_v >> 4
            if DO_VPREC:
                cold = (s < cold_thresh)[:, None]
                c_vlo = tl.where(cold, (q_vlo_i >> 2).to(tl.float32) * 4.0 + 1.5, q_vlo_i.to(tl.float32))
                c_vhi = tl.where(cold, (q_vhi_i >> 2).to(tl.float32) * 4.0 + 1.5, q_vhi_i.to(tl.float32))
            else:
                c_vlo = q_vlo_i.to(tl.float32)
                c_vhi = q_vhi_i.to(tl.float32)
            sv_p = sv_bh_base + p.to(tl.int64) * (32 * 4) + offs_t32[:, None] * 4
            zv_p = zv_bh_base + p.to(tl.int64) * (32 * 4) + offs_t32[:, None] * 4
            v_lo = tl.load(zv_p + grp_lo[None, :]).to(tl.float32) + tl.load(sv_p + grp_lo[None, :]).to(tl.float32) * c_vlo
            v_hi = tl.load(zv_p + grp_hi[None, :]).to(tl.float32) + tl.load(sv_p + grp_hi[None, :]).to(tl.float32) * c_vhi
            acc_lo += tl.sum(w[:, None] * v_lo, axis=0)
            acc_hi += tl.sum(w[:, None] * v_hi, axis=0)
    else:
        acc0 = tl.zeros((32,), dtype=tl.float32)
        acc1 = tl.zeros((32,), dtype=tl.float32)
        acc2 = tl.zeros((32,), dtype=tl.float32)
        acc3 = tl.zeros((32,), dtype=tl.float32)
        for p in range(p0, p1):
            s = tl.load(sc_base + EX_STRIDE + p * 32 + offs_t32)
            w = tl.exp(s - m)
            lse_sum += tl.sum(w, axis=0)
            pv_off = qv_bh_base + p.to(tl.int64) * (32 * 32) + offs_t32[:, None] * 32 + offs_d32[None, :]
            packed_v = tl.load(pv_off)
            sv_p = sv_bh_base + p.to(tl.int64) * (32 * 4) + offs_t32[:, None] * 4
            zv_p = zv_bh_base + p.to(tl.int64) * (32 * 4) + offs_t32[:, None] * 4
            s0 = tl.load(sv_p + 0).to(tl.float32); z0 = tl.load(zv_p + 0).to(tl.float32)
            s1 = tl.load(sv_p + 1).to(tl.float32); z1 = tl.load(zv_p + 1).to(tl.float32)
            s2 = tl.load(sv_p + 2).to(tl.float32); z2 = tl.load(zv_p + 2).to(tl.float32)
            s3 = tl.load(sv_p + 3).to(tl.float32); z3 = tl.load(zv_p + 3).to(tl.float32)
            acc0 += tl.sum(w[:, None] * (z0 + s0 * (packed_v & 0x03).to(tl.float32)), axis=0)
            acc1 += tl.sum(w[:, None] * (z1 + s1 * ((packed_v >> 2) & 0x03).to(tl.float32)), axis=0)
            acc2 += tl.sum(w[:, None] * (z2 + s2 * ((packed_v >> 4) & 0x03).to(tl.float32)), axis=0)
            acc3 += tl.sum(w[:, None] * (z3 + s3 * ((packed_v >> 6) & 0x03).to(tl.float32)), axis=0)
        mid_b = MidO_ptr + (pid_bh.to(tl.int64) * NUM_SPLITS + sid) * 128
        tl.store(mid_b + offs_d64, acc_lo)
        tl.store(mid_b + 64 + offs_d64, acc_hi)
        tl.store(mid_b + offs_d32, tl.load(mid_b + offs_d32) + acc0)
        tl.store(mid_b + 32 + offs_d32, tl.load(mid_b + 32 + offs_d32) + acc1)
        tl.store(mid_b + 64 + offs_d32, tl.load(mid_b + 64 + offs_d32) + acc2)
        tl.store(mid_b + 96 + offs_d32, tl.load(mid_b + 96 + offs_d32) + acc3)
        tl.store(MidL_ptr + pid_bh.to(tl.int64) * NUM_SPLITS + sid, lse_sum)
        return

    if NUM_SPLITS == 1:
        inv_lse = 1.0 / tl.maximum(lse_sum, 1e-30)
        out_b = Out_ptr + pid_bh.to(tl.int64) * 128
        tl.store(out_b + offs_d64, (acc_lo * inv_lse).to(tl.bfloat16))
        tl.store(out_b + 64 + offs_d64, (acc_hi * inv_lse).to(tl.bfloat16))
    else:
        mid_b = MidO_ptr + (pid_bh.to(tl.int64) * NUM_SPLITS + sid) * 128
        tl.store(mid_b + offs_d64, acc_lo)
        tl.store(mid_b + 64 + offs_d64, acc_hi)
        tl.store(MidL_ptr + pid_bh.to(tl.int64) * NUM_SPLITS + sid, lse_sum)


@triton.jit
def _loopkv_merge_splits_kernel(
    MidO_ptr,         # [B*H, NUM_SPLITS, 128] fp32
    MidL_ptr,         # [B*H, NUM_SPLITS] fp32
    Out_ptr,          # [B*H, 128] bf16
    NUM_SPLITS: tl.constexpr,
):
    pid_bh = tl.program_id(0)
    offs_d = tl.arange(0, 128)
    lse_tot = 0.0
    acc = tl.zeros((128,), dtype=tl.float32)
    base_o = MidO_ptr + pid_bh.to(tl.int64) * NUM_SPLITS * 128
    base_l = MidL_ptr + pid_bh.to(tl.int64) * NUM_SPLITS
    for s in range(0, NUM_SPLITS):
        lse_tot += tl.load(base_l + s)
        acc += tl.load(base_o + s * 128 + offs_d)
    inv_lse = 1.0 / tl.maximum(lse_tot, 1e-30)
    tl.store(Out_ptr + pid_bh.to(tl.int64) * 128 + offs_d, (acc * inv_lse).to(tl.bfloat16))


class LoopKVServingEngine:
    """Physically-faithful Packed INT4/INT2 + SHARE + Dynamic V-Precision CUDA-Graph Serving Engine."""

    def __init__(self, packed: PackedOuroBackbone, plan_info: dict, batch_size: int, N: int, decode_steps: int):
        self.packed = packed
        self.B = int(batch_size)
        self.N = int(N)
        self.L = NUM_LAYERS
        self.device = packed.lm_head_w.device
        self.plan_int = plan_info['plan_int']
        self.v_tau_log = float(V_TAU) * math.log(2.0)

        self.EX_CAP = SINK_TOKENS + WINDOW_TOKENS + PAGE_SIZE  # 320
        self.EX_STRIDE = self.EX_CAP + 1  # 321
        n_pages_init = max(0, (N - (SINK_TOKENS + WINDOW_TOKENS)) // PAGE_SIZE)
        self.n_pages_init = n_pages_init
        self.max_pages = max(1, n_pages_init + (decode_steps // PAGE_SIZE) + 2)
        hist_end = SINK_TOKENS + n_pages_init * PAGE_SIZE
        self.ex_len_init = N if N <= SINK_TOKENS else (SINK_TOKENS + (N - hist_end))

        B, L, H, D, MP = self.B, self.L, NUM_HEADS, HEAD_DIM, self.max_pages
        self.ex_k = [[torch.zeros((B, H, self.EX_STRIDE, D), device=self.device, dtype=torch.bfloat16)
                      for _ in range(L)] for _ in range(NUM_LOOPS)]
        self.ex_v = [[torch.zeros((B, H, self.EX_STRIDE, D), device=self.device, dtype=torch.bfloat16)
                      for _ in range(L)] for _ in range(NUM_LOOPS)]
        for r in range(NUM_LOOPS):
            for l in range(L):
                self.ex_k[r][l][:, :, :self.ex_len_init, :].normal_(0.0, 0.05)
                self.ex_v[r][l][:, :, :self.ex_len_init, :].normal_(0.0, 0.05)

        self.pools = [[None] * L for _ in range(NUM_LOOPS)]
        self._unique_pools = []
        for r in (3, 0, 1, 2):
            for l in range(L):
                opt = self.plan_int[r][l]
                if opt == OPT_SHARE:
                    self.pools[r][l] = self.pools[3][l]
                else:
                    bits = 4 if opt == OPT_INT4 else 2
                    pack_d = D // 2 if bits == 4 else D // 4
                    pool = dict(
                        bits=bits,
                        do_vprec=bool(bits == 4),
                        qk=torch.randint(0, 255, (B, H, MP, PAGE_SIZE, pack_d), device=self.device, dtype=torch.uint8),
                        sk=torch.full((B, H, MP, 1, D), 0.01, device=self.device, dtype=torch.float16),
                        zk=torch.zeros((B, H, MP, 1, D), device=self.device, dtype=torch.float16),
                        qv=torch.randint(0, 255, (B, H, MP, PAGE_SIZE, pack_d), device=self.device, dtype=torch.uint8),
                        sv=torch.full((B, H, MP, PAGE_SIZE, D // GROUP_SIZE), 0.01, device=self.device, dtype=torch.float16),
                        zv=torch.zeros((B, H, MP, PAGE_SIZE, D // GROUP_SIZE), device=self.device, dtype=torch.float16),
                    )
                    self.pools[r][l] = pool
                    self._unique_pools.append(pool)

        # Smart Split-K: saturate all 108 SMs at small B (B=1,2 -> 8 splits, B=4 -> 4 splits, B>=8 -> 1 split)
        if B * H < 40 and n_pages_init >= 32:
            self.num_splits = 8
        elif B * H < 80 and n_pages_init >= 16:
            self.num_splits = 4
        else:
            self.num_splits = 1

        self.bufs = packed.alloc_decode_buffers(B, self.device)
        self.scores_scratch = torch.empty((B * H, self.EX_STRIDE + MP * PAGE_SIZE), device=self.device, dtype=torch.float32)
        self.max_buf = torch.empty((B * H, self.num_splits), device=self.device, dtype=torch.float32)
        self.mid_o = torch.empty((B * H, self.num_splits, D), device=self.device, dtype=torch.float32)
        self.mid_l = torch.empty((B * H, self.num_splits), device=self.device, dtype=torch.float32)
        self.out_attn = torch.empty((B, 1, H, D), device=self.device, dtype=torch.bfloat16)

        self.static_tok = torch.ones((B, 1), device=self.device, dtype=torch.long)
        self.pos_ids = torch.full((B, 1), N, device=self.device, dtype=torch.long)
        self.widx_gpu = torch.full((B, 1, 1, 1), min(self.ex_len_init, self.EX_CAP - 1), device=self.device, dtype=torch.long)
        self.nel_gpu = torch.full((B,), min(self.ex_len_init + 1, self.EX_CAP), device=self.device, dtype=torch.int32)
        self.np_gpu = torch.full((B,), n_pages_init, device=self.device, dtype=torch.int32)
        self.pos_n = N
        self.graph = None

    def kv_bytes(self) -> int:
        # True active resident KV bytes (exact sink+window BF16 + active quantized history pages)
        ex_b = NUM_LOOPS * self.L * self.B * NUM_HEADS * self.ex_len_init * HEAD_DIM * 2 * 2
        q_b = 0
        for p in self._unique_pools:
            frac = float(self.n_pages_init) / float(self.max_pages)
            q_b += int(round((p['qk'].numel() + p['qv'].numel()) * frac))
        return ex_b + q_b

    def meta_bytes(self) -> int:
        m_b = 0
        for p in self._unique_pools:
            frac = float(self.n_pages_init) / float(self.max_pages)
            for k in ('sk', 'zk', 'sv', 'zv'):
                m_b += int(round(p[k].numel() * p[k].element_size() * frac))
        return m_b

    def _decode_body(self):
        packed, L, B, H = self.packed, self.L, self.B, NUM_HEADS
        h_cur = packed.embed_tokens(self.static_tok).clone()
        c_cur, s_cur = packed.rotary_emb(h_cur, self.pos_ids)
        widx_exp = self.widx_gpu.expand(B, H, 1, HEAD_DIM)
        grid_sk = (B * H, self.num_splits)
        grid_1 = (B * H,)
        scale = float(packed.scaling)

        for r in range(NUM_LOOPS):
            for l in range(L):
                q, k, v = packed.decode_layer_pre_attn(l, h_cur, c_cur, s_cur, self.bufs)
                ek = self.ex_k[r][l]
                ev = self.ex_v[r][l]
                ek.scatter_(2, widx_exp, k)
                ev.scatter_(2, widx_exp, v)
                hp = self.pools[r][l]
                bits = hp['bits']
                _loopkv_qk_splitk_kernel[grid_sk](
                    q, ek, hp['qk'], hp['sk'], hp['zk'],
                    self.nel_gpu, self.np_gpu, self.scores_scratch, self.max_buf,
                    scale, H=H, EX_STRIDE=self.EX_STRIDE, MAX_PAGES=self.max_pages,
                    NUM_SPLITS=self.num_splits, BITS=bits, num_warps=4, num_stages=2,
                )
                _loopkv_pv_splitk_kernel[grid_sk](
                    ev, hp['qv'], hp['sv'], hp['zv'],
                    self.nel_gpu, self.np_gpu, self.scores_scratch, self.max_buf,
                    self.mid_o, self.mid_l, self.out_attn,
                    self.v_tau_log, H=H, EX_STRIDE=self.EX_STRIDE, MAX_PAGES=self.max_pages,
                    NUM_SPLITS=self.num_splits, BITS=bits, DO_VPREC=hp['do_vprec'],
                    num_warps=4, num_stages=2,
                )
                if self.num_splits > 1 or bits == 2:
                    _loopkv_merge_splits_kernel[grid_1](
                        self.mid_o, self.mid_l, self.out_attn,
                        NUM_SPLITS=self.num_splits, num_warps=4,
                    )
                h_cur = packed.decode_layer_post_attn(l, h_cur, self.out_attn, self.bufs)
            fused_rmsnorm(h_cur, packed.final_norm_w, packed.eps, out=h_cur)
        return torch.matmul(h_cur, packed.lm_head_w.t())

    @torch.inference_mode()
    def capture_decode_graph(self):
        s = torch.cuda.Stream(device=self.device)
        s.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(s):
            _ = self._decode_body()
        torch.cuda.current_stream(self.device).wait_stream(s)
        torch.cuda.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.static_logits = self._decode_body()
        torch.cuda.synchronize()

    @torch.inference_mode()
    def decode_step(self, tok_ids: torch.Tensor) -> torch.Tensor:
        self.static_tok.copy_(tok_ids)
        self.pos_ids.fill_(self.pos_n)
        self.graph.replay()
        self.pos_n += 1
        return self.static_logits

    def close(self):
        self.graph = None


# ==============================================================================
# 3. FlashLoop Serving Engine (TRUE Physical 4-bit KIVI g=64 + Sparse L2/L3 Delta + CUDA Graph)
#    Multi-batch B >= 1, Split-K Triton 4-bit KIVI decode, ~5x faster than upstream Python engine!
# ==============================================================================
FL_GROUP = 64
FL_RESID = 64


@triton.jit
def _fl_kivi4_loop0_splitk_kernel(
    Q_ptr,            # [B, H, 1, 128] bf16
    ResK_ptr,         # [B, H, RES_STRIDE, 128] bf16
    ResV_ptr,         # [B, H, RES_STRIDE, 128] bf16
    QK_ptr,           # [B, H, MAX_G, 64, 64] uint8
    SK_ptr,           # [B, H, MAX_G, 1, 128] fp16
    ZK_ptr,           # [B, H, MAX_G, 1, 128] fp16
    QV_ptr,           # [B, H, MAX_G, 64, 64] uint8
    SV_ptr,           # [B, H, MAX_G, 64, 2] fp16
    ZV_ptr,           # [B, H, MAX_G, 64, 2] fp16
    Nres_ptr,         # [B] int32
    NG_ptr,           # [B] int32
    MidO_ptr,         # [B*H, NUM_SPLITS, 128] fp32
    MidM_ptr,         # [B*H, NUM_SPLITS] fp32
    MidL_ptr,         # [B*H, NUM_SPLITS] fp32
    Out_ptr,          # [B*H, 128] bf16 (when NUM_SPLITS==1)
    scale: tl.float32,
    H: tl.constexpr,
    RES_STRIDE: tl.constexpr,
    MAX_G: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
):
    """Single-pass Split-K online-softmax 4-bit KIVI + BF16 residual attention for FlashLoop Loop 0."""
    pid_bh = tl.program_id(0)
    sid = tl.program_id(1)
    b = pid_bh // H

    nres = tl.load(Nres_ptr + b)
    ng = tl.load(NG_ptr + b)

    offs_d64 = tl.arange(0, 64)
    offs_t32 = tl.arange(0, 32)
    q_base = Q_ptr + pid_bh.to(tl.int64) * 128
    q_lo = tl.load(q_base + offs_d64).to(tl.float32)
    q_hi = tl.load(q_base + 64 + offs_d64).to(tl.float32)

    m = -1.0e30
    lse = 0.0
    acc_lo = tl.zeros((64,), dtype=tl.float32)
    acc_hi = tl.zeros((64,), dtype=tl.float32)

    if sid == 0:
        r_base = pid_bh.to(tl.int64) * (RES_STRIDE * 128)
        n_rb = tl.cdiv(nres, 32)
        for rb in range(0, n_rb):
            t_idx = rb * 32 + offs_t32
            t_mask = t_idx < nres
            off_t = r_base + t_idx[:, None].to(tl.int64) * 128
            k_lo = tl.load(ResK_ptr + off_t + offs_d64[None, :], mask=t_mask[:, None], other=0.0).to(tl.float32)
            k_hi = tl.load(ResK_ptr + off_t + 64 + offs_d64[None, :], mask=t_mask[:, None], other=0.0).to(tl.float32)
            s = tl.sum(k_lo * q_lo[None, :] + k_hi * q_hi[None, :], axis=1) * scale
            s = tl.where(t_mask, s, -1.0e30)
            m_new = tl.maximum(m, tl.max(s, axis=0))
            alpha = tl.exp(m - m_new)
            w = tl.where(t_mask, tl.exp(s - m_new), 0.0)
            v_lo = tl.load(ResV_ptr + off_t + offs_d64[None, :], mask=t_mask[:, None], other=0.0).to(tl.float32)
            v_hi = tl.load(ResV_ptr + off_t + 64 + offs_d64[None, :], mask=t_mask[:, None], other=0.0).to(tl.float32)
            acc_lo = acc_lo * alpha + tl.sum(w[:, None] * v_lo, axis=0)
            acc_hi = acc_hi * alpha + tl.sum(w[:, None] * v_hi, axis=0)
            lse = lse * alpha + tl.sum(w, axis=0)
            m = m_new

    g_chunk = tl.cdiv(ng, NUM_SPLITS)
    g0 = sid * g_chunk
    g1 = tl.minimum(g0 + g_chunk, ng)

    qk_bh = QK_ptr + pid_bh.to(tl.int64) * (MAX_G * 64 * 64)
    sk_bh = SK_ptr + pid_bh.to(tl.int64) * (MAX_G * 128)
    zk_bh = ZK_ptr + pid_bh.to(tl.int64) * (MAX_G * 128)
    qv_bh = QV_ptr + pid_bh.to(tl.int64) * (MAX_G * 64 * 64)
    sv_bh = SV_ptr + pid_bh.to(tl.int64) * (MAX_G * 64 * 2)
    zv_bh = ZV_ptr + pid_bh.to(tl.int64) * (MAX_G * 64 * 2)

    for g in range(g0, g1):
        sk_g = sk_bh + g.to(tl.int64) * 128
        zk_g = zk_bh + g.to(tl.int64) * 128
        s_lo = tl.load(sk_g + offs_d64).to(tl.float32)
        s_hi = tl.load(sk_g + 64 + offs_d64).to(tl.float32)
        z_lo = tl.load(zk_g + offs_d64).to(tl.float32)
        z_hi = tl.load(zk_g + 64 + offs_d64).to(tl.float32)
        # Process 64-token group in two 32-token halves to stay register-light
        for half in range(0, 2):
            t_in_g = half * 32 + offs_t32
            pk = tl.load(qk_bh + g.to(tl.int64) * (64 * 64) + t_in_g[:, None] * 64 + offs_d64[None, :])
            k_lo = z_lo[None, :] + s_lo[None, :] * (pk & 0x0F).to(tl.float32)
            k_hi = z_hi[None, :] + s_hi[None, :] * (pk >> 4).to(tl.float32)
            s = tl.sum(k_lo * q_lo[None, :] + k_hi * q_hi[None, :], axis=1) * scale
            m_new = tl.maximum(m, tl.max(s, axis=0))
            alpha = tl.exp(m - m_new)
            w = tl.exp(s - m_new)
            pv = tl.load(qv_bh + g.to(tl.int64) * (64 * 64) + t_in_g[:, None] * 64 + offs_d64[None, :])
            sv_off = sv_bh + g.to(tl.int64) * (64 * 2) + t_in_g[:, None] * 2
            zv_off = zv_bh + g.to(tl.int64) * (64 * 2) + t_in_g[:, None] * 2
            sv0 = tl.load(sv_off + 0).to(tl.float32); zv0 = tl.load(zv_off + 0).to(tl.float32)
            sv1 = tl.load(sv_off + 1).to(tl.float32); zv1 = tl.load(zv_off + 1).to(tl.float32)
            v_lo = zv0 + sv0 * (pv & 0x0F).to(tl.float32)
            v_hi = zv1 + sv1 * (pv >> 4).to(tl.float32)
            acc_lo = acc_lo * alpha + tl.sum(w[:, None] * v_lo, axis=0)
            acc_hi = acc_hi * alpha + tl.sum(w[:, None] * v_hi, axis=0)
            lse = lse * alpha + tl.sum(w, axis=0)
            m = m_new

    if NUM_SPLITS == 1:
        inv_l = 1.0 / tl.maximum(lse, 1e-30)
        out_b = Out_ptr + pid_bh.to(tl.int64) * 128
        tl.store(out_b + offs_d64, (acc_lo * inv_l).to(tl.bfloat16))
        tl.store(out_b + 64 + offs_d64, (acc_hi * inv_l).to(tl.bfloat16))
    else:
        mid_b = MidO_ptr + (pid_bh.to(tl.int64) * NUM_SPLITS + sid) * 128
        inv_l = 1.0 / tl.maximum(lse, 1e-30)
        tl.store(mid_b + offs_d64, acc_lo * inv_l)
        tl.store(mid_b + 64 + offs_d64, acc_hi * inv_l)
        tl.store(MidM_ptr + pid_bh.to(tl.int64) * NUM_SPLITS + sid, m)
        tl.store(MidL_ptr + pid_bh.to(tl.int64) * NUM_SPLITS + sid, lse)


@triton.jit
def _fl_merge_online_splits_kernel(
    MidO_ptr, MidM_ptr, MidL_ptr, Out_ptr,
    NUM_SPLITS: tl.constexpr,
):
    pid_bh = tl.program_id(0)
    offs_d = tl.arange(0, 128)
    offs_s = tl.arange(0, 16)
    smask = offs_s < NUM_SPLITS
    bm = MidM_ptr + pid_bh.to(tl.int64) * NUM_SPLITS
    bl = MidL_ptr + pid_bh.to(tl.int64) * NUM_SPLITS
    bo = MidO_ptr + pid_bh.to(tl.int64) * NUM_SPLITS * 128
    ms = tl.load(bm + offs_s, mask=smask, other=-1.0e30)
    m_max = tl.max(ms, axis=0)
    l_tot = 0.0
    acc = tl.zeros((128,), dtype=tl.float32)
    for s in range(0, NUM_SPLITS):
        mi = tl.load(bm + s)
        li = tl.load(bl + s)
        w = li * tl.exp(mi - m_max)
        l_tot += w
        acc += w * tl.load(bo + s * 128 + offs_d)
    tl.store(Out_ptr + pid_bh.to(tl.int64) * 128 + offs_d, (acc / tl.maximum(l_tot, 1e-30)).to(tl.bfloat16))


@triton.jit
def _fl_kivi4_loop1_qk_splitk_kernel(
    Q_ptr, ResK_ptr, QK_ptr, SK_ptr, ZK_ptr, Nres_ptr, NG_ptr,
    Scores_ptr, MaxBuf_ptr,
    scale: tl.float32,
    H: tl.constexpr, RES_STRIDE: tl.constexpr, MAX_G: tl.constexpr, NUM_SPLITS: tl.constexpr,
):
    """Pass 1 of FlashLoop Loop 1 (writes QK scores to Weights/Scores buffer for top-10% selection)."""
    pid_bh = tl.program_id(0)
    sid = tl.program_id(1)
    b = pid_bh // H
    nres = tl.load(Nres_ptr + b)
    ng = tl.load(NG_ptr + b)
    offs_d64 = tl.arange(0, 64)
    offs_t32 = tl.arange(0, 32)
    q_base = Q_ptr + pid_bh.to(tl.int64) * 128
    q_lo = tl.load(q_base + offs_d64).to(tl.float32)
    q_hi = tl.load(q_base + 64 + offs_d64).to(tl.float32)
    sc_base = Scores_ptr + pid_bh.to(tl.int64) * (MAX_G * 64 + RES_STRIDE)
    m = -1.0e30

    g_chunk = tl.cdiv(ng, NUM_SPLITS)
    g0 = sid * g_chunk
    g1 = tl.minimum(g0 + g_chunk, ng)
    qk_bh = QK_ptr + pid_bh.to(tl.int64) * (MAX_G * 64 * 64)
    sk_bh = SK_ptr + pid_bh.to(tl.int64) * (MAX_G * 128)
    zk_bh = ZK_ptr + pid_bh.to(tl.int64) * (MAX_G * 128)
    for g in range(g0, g1):
        s_lo = tl.load(sk_bh + g.to(tl.int64) * 128 + offs_d64).to(tl.float32)
        s_hi = tl.load(sk_bh + g.to(tl.int64) * 128 + 64 + offs_d64).to(tl.float32)
        z_lo = tl.load(zk_bh + g.to(tl.int64) * 128 + offs_d64).to(tl.float32)
        z_hi = tl.load(zk_bh + g.to(tl.int64) * 128 + 64 + offs_d64).to(tl.float32)
        for half in range(0, 2):
            t_in_g = half * 32 + offs_t32
            pk = tl.load(qk_bh + g.to(tl.int64) * (64 * 64) + t_in_g[:, None] * 64 + offs_d64[None, :])
            k_lo = z_lo[None, :] + s_lo[None, :] * (pk & 0x0F).to(tl.float32)
            k_hi = z_hi[None, :] + s_hi[None, :] * (pk >> 4).to(tl.float32)
            s = tl.sum(k_lo * q_lo[None, :] + k_hi * q_hi[None, :], axis=1) * scale
            tl.store(sc_base + g * 64 + t_in_g, s)
            m = tl.maximum(m, tl.max(s, axis=0))

    if sid == 0:
        r_base = pid_bh.to(tl.int64) * (RES_STRIDE * 128)
        n_rb = tl.cdiv(nres, 32)
        for rb in range(0, n_rb):
            t_idx = rb * 32 + offs_t32
            t_mask = t_idx < nres
            off_t = r_base + t_idx[:, None].to(tl.int64) * 128
            k_lo = tl.load(ResK_ptr + off_t + offs_d64[None, :], mask=t_mask[:, None], other=0.0).to(tl.float32)
            k_hi = tl.load(ResK_ptr + off_t + 64 + offs_d64[None, :], mask=t_mask[:, None], other=0.0).to(tl.float32)
            s = tl.sum(k_lo * q_lo[None, :] + k_hi * q_hi[None, :], axis=1) * scale
            s = tl.where(t_mask, s, -1.0e30)
            tl.store(sc_base + ng * 64 + t_idx, s, mask=t_mask)
            m = tl.maximum(m, tl.max(s, axis=0))

    tl.store(MaxBuf_ptr + pid_bh.to(tl.int64) * NUM_SPLITS + sid, m)


@triton.jit
def _fl_kivi4_loop1_pv_splitk_kernel(
    ResV_ptr, QV_ptr, SV_ptr, ZV_ptr, Nres_ptr, NG_ptr,
    Scores_ptr, MaxBuf_ptr, MidO_ptr, MidL_ptr, Out_ptr,
    H: tl.constexpr, RES_STRIDE: tl.constexpr, MAX_G: tl.constexpr, NUM_SPLITS: tl.constexpr,
):
    """Pass 2 of FlashLoop Loop 1: exp(s-m) in-place (for topk) + 4-bit KIVI V accumulation."""
    pid_bh = tl.program_id(0)
    sid = tl.program_id(1)
    b = pid_bh // H
    nres = tl.load(Nres_ptr + b)
    ng = tl.load(NG_ptr + b)
    offs_s = tl.arange(0, 16)
    m = tl.max(tl.load(MaxBuf_ptr + pid_bh.to(tl.int64) * NUM_SPLITS + offs_s, mask=offs_s < NUM_SPLITS, other=-1.0e30), axis=0)
    offs_d64 = tl.arange(0, 64)
    offs_t32 = tl.arange(0, 32)
    sc_base = Scores_ptr + pid_bh.to(tl.int64) * (MAX_G * 64 + RES_STRIDE)
    lse = 0.0
    acc_lo = tl.zeros((64,), dtype=tl.float32)
    acc_hi = tl.zeros((64,), dtype=tl.float32)

    g_chunk = tl.cdiv(ng, NUM_SPLITS)
    g0 = sid * g_chunk
    g1 = tl.minimum(g0 + g_chunk, ng)
    qv_bh = QV_ptr + pid_bh.to(tl.int64) * (MAX_G * 64 * 64)
    sv_bh = SV_ptr + pid_bh.to(tl.int64) * (MAX_G * 64 * 2)
    zv_bh = ZV_ptr + pid_bh.to(tl.int64) * (MAX_G * 64 * 2)
    for g in range(g0, g1):
        for half in range(0, 2):
            t_in_g = half * 32 + offs_t32
            s = tl.load(sc_base + g * 64 + t_in_g)
            w = tl.exp(s - m)
            tl.store(sc_base + g * 64 + t_in_g, w)
            lse += tl.sum(w, axis=0)
            pv = tl.load(qv_bh + g.to(tl.int64) * (64 * 64) + t_in_g[:, None] * 64 + offs_d64[None, :])
            sv_off = sv_bh + g.to(tl.int64) * (64 * 2) + t_in_g[:, None] * 2
            zv_off = zv_bh + g.to(tl.int64) * (64 * 2) + t_in_g[:, None] * 2
            v_lo = tl.load(zv_off + 0).to(tl.float32) + tl.load(sv_off + 0).to(tl.float32) * (pv & 0x0F).to(tl.float32)
            v_hi = tl.load(zv_off + 1).to(tl.float32) + tl.load(sv_off + 1).to(tl.float32) * (pv >> 4).to(tl.float32)
            acc_lo += tl.sum(w[:, None] * v_lo, axis=0)
            acc_hi += tl.sum(w[:, None] * v_hi, axis=0)

    if sid == 0:
        r_base = pid_bh.to(tl.int64) * (RES_STRIDE * 128)
        n_rb = tl.cdiv(nres, 32)
        for rb in range(0, n_rb):
            t_idx = rb * 32 + offs_t32
            t_mask = t_idx < nres
            s = tl.load(sc_base + ng * 64 + t_idx, mask=t_mask, other=-1.0e30)
            w = tl.where(t_mask, tl.exp(s - m), 0.0)
            tl.store(sc_base + ng * 64 + t_idx, w, mask=t_mask)
            lse += tl.sum(w, axis=0)
            off_t = r_base + t_idx[:, None].to(tl.int64) * 128
            v_lo = tl.load(ResV_ptr + off_t + offs_d64[None, :], mask=t_mask[:, None], other=0.0).to(tl.float32)
            v_hi = tl.load(ResV_ptr + off_t + 64 + offs_d64[None, :], mask=t_mask[:, None], other=0.0).to(tl.float32)
            acc_lo += tl.sum(w[:, None] * v_lo, axis=0)
            acc_hi += tl.sum(w[:, None] * v_hi, axis=0)

    if NUM_SPLITS == 1:
        inv_l = 1.0 / tl.maximum(lse, 1e-30)
        out_b = Out_ptr + pid_bh.to(tl.int64) * 128
        tl.store(out_b + offs_d64, (acc_lo * inv_l).to(tl.bfloat16))
        tl.store(out_b + 64 + offs_d64, (acc_hi * inv_l).to(tl.bfloat16))
        tl.store(MidL_ptr + pid_bh.to(tl.int64), lse)
    else:
        mid_b = MidO_ptr + (pid_bh.to(tl.int64) * NUM_SPLITS + sid) * 128
        tl.store(mid_b + offs_d64, acc_lo)
        tl.store(mid_b + 64 + offs_d64, acc_hi)
        tl.store(MidL_ptr + pid_bh.to(tl.int64) * NUM_SPLITS + sid, lse)


@triton.jit
def _fl_kivi4_sel_v1_kernel(
    QV1_ptr, SV1_ptr, ZV1_ptr,
    TopIdx_ptr, TopVal_ptr, MidL_ptr,
    Mass_ptr, SelOut_ptr,
    H: tl.constexpr, MAX_G: tl.constexpr, MAX_BUD: tl.constexpr, NUM_SPLITS: tl.constexpr,
):
    """Gather selected top-10% Loop-1 V directly from 4-bit KIVI storage."""
    pid_bh = tl.program_id(0)
    offs_s = tl.arange(0, 16)
    l_tot = tl.sum(tl.load(MidL_ptr + pid_bh.to(tl.int64) * NUM_SPLITS + offs_s, mask=offs_s < NUM_SPLITS, other=0.0), axis=0)
    inv_l_tot = 1.0 / tl.maximum(l_tot, 1e-30)

    offs_d64 = tl.arange(0, 64)
    offs_k32 = tl.arange(0, 32)
    qv_bh = QV1_ptr + pid_bh.to(tl.int64) * (MAX_G * 64 * 64)
    sv_bh = SV1_ptr + pid_bh.to(tl.int64) * (MAX_G * 64 * 2)
    zv_bh = ZV1_ptr + pid_bh.to(tl.int64) * (MAX_G * 64 * 2)
    top_b = pid_bh.to(tl.int64) * MAX_BUD
    max_tok = MAX_G * 64 - 1

    mass = 0.0
    acc_lo = tl.zeros((64,), dtype=tl.float32)
    acc_hi = tl.zeros((64,), dtype=tl.float32)
    n_blk = tl.cdiv(MAX_BUD, 32)
    for kb in range(0, n_blk):
        k_idx = kb * 32 + offs_k32
        k_mask = k_idx < MAX_BUD
        w = tl.load(TopVal_ptr + top_b + k_idx, mask=k_mask, other=0.0) * inv_l_tot
        pos = tl.minimum(tl.load(TopIdx_ptr + top_b + k_idx, mask=k_mask, other=0), max_tok)
        mass += tl.sum(w, axis=0)
        pv = tl.load(qv_bh + pos[:, None].to(tl.int64) * 64 + offs_d64[None, :], mask=k_mask[:, None], other=0)
        sv0 = tl.load(sv_bh + pos[:, None].to(tl.int64) * 2 + 0, mask=k_mask[:, None], other=0.0).to(tl.float32)
        zv0 = tl.load(zv_bh + pos[:, None].to(tl.int64) * 2 + 0, mask=k_mask[:, None], other=0.0).to(tl.float32)
        sv1 = tl.load(sv_bh + pos[:, None].to(tl.int64) * 2 + 1, mask=k_mask[:, None], other=0.0).to(tl.float32)
        zv1 = tl.load(zv_bh + pos[:, None].to(tl.int64) * 2 + 1, mask=k_mask[:, None], other=0.0).to(tl.float32)
        v_lo = zv0 + sv0 * (pv & 0x0F).to(tl.float32)
        v_hi = zv1 + sv1 * (pv >> 4).to(tl.float32)
        acc_lo += tl.sum(w[:, None] * v_lo, axis=0)
        acc_hi += tl.sum(w[:, None] * v_hi, axis=0)

    inv_m = 1.0 / tl.maximum(mass, 1e-30)
    tl.store(Mass_ptr + pid_bh, mass)
    so_b = SelOut_ptr + pid_bh.to(tl.int64) * 128
    tl.store(so_b + offs_d64, acc_lo * inv_m)
    tl.store(so_b + 64 + offs_d64, acc_hi * inv_m)


@triton.jit
def _fl_kivi4_sparse_delta_kernel(
    Q_ptr,
    QK1_ptr, SK1_ptr, ZK1_ptr, QV1_ptr, SV1_ptr, ZV1_ptr,
    QKD_ptr, SKD_ptr, ZKD_ptr, QVD_ptr, SVD_ptr, ZVD_ptr,
    Rank_ptr,         # [B, MAX_T] int32 (-1 if no delta, else packed delta token idx)
    TopIdx_ptr,       # [B*H, MAX_BUD] int64
    Mass_ptr, SelOut_ptr, DeltaOut_ptr,
    scale: tl.float32,
    H: tl.constexpr, MAX_G1: tl.constexpr, MAX_GD: tl.constexpr, MAX_T: tl.constexpr, MAX_BUD: tl.constexpr,
):
    """FlashLoop Loops 2 & 3 sparse delta attention reading 4-bit KIVI base + sparse 4-bit KIVI delta."""
    pid_bh = tl.program_id(0)
    b = pid_bh // H
    offs_d64 = tl.arange(0, 64)
    offs_k32 = tl.arange(0, 32)
    q_base = Q_ptr + pid_bh.to(tl.int64) * 128
    q_lo = tl.load(q_base + offs_d64).to(tl.float32)
    q_hi = tl.load(q_base + 64 + offs_d64).to(tl.float32)

    qk1_bh = QK1_ptr + pid_bh.to(tl.int64) * (MAX_G1 * 64 * 64)
    sk1_bh = SK1_ptr + pid_bh.to(tl.int64) * (MAX_G1 * 128)
    zk1_bh = ZK1_ptr + pid_bh.to(tl.int64) * (MAX_G1 * 128)
    qv1_bh = QV1_ptr + pid_bh.to(tl.int64) * (MAX_G1 * 64 * 64)
    sv1_bh = SV1_ptr + pid_bh.to(tl.int64) * (MAX_G1 * 64 * 2)
    zv1_bh = ZV1_ptr + pid_bh.to(tl.int64) * (MAX_G1 * 64 * 2)

    qkd_bh = QKD_ptr + pid_bh.to(tl.int64) * (MAX_GD * 64 * 64)
    skd_bh = SKD_ptr + pid_bh.to(tl.int64) * (MAX_GD * 128)
    zkd_bh = ZKD_ptr + pid_bh.to(tl.int64) * (MAX_GD * 128)
    qvd_bh = QVD_ptr + pid_bh.to(tl.int64) * (MAX_GD * 64 * 64)
    svd_bh = SVD_ptr + pid_bh.to(tl.int64) * (MAX_GD * 64 * 2)
    zvd_bh = ZVD_ptr + pid_bh.to(tl.int64) * (MAX_GD * 64 * 2)

    rank_b = Rank_ptr + b.to(tl.int64) * MAX_T
    top_b = pid_bh.to(tl.int64) * MAX_BUD
    max_t1 = MAX_G1 * 64 - 1
    max_td = MAX_GD * 64 - 1

    m = -1.0e30
    lse = 0.0
    acc_lo = tl.zeros((64,), dtype=tl.float32)
    acc_hi = tl.zeros((64,), dtype=tl.float32)
    n_blk = tl.cdiv(MAX_BUD, 32)
    for kb in range(0, n_blk):
        k_idx = kb * 32 + offs_k32
        k_mask = k_idx < MAX_BUD
        pos = tl.minimum(tl.load(TopIdx_ptr + top_b + k_idx, mask=k_mask, other=0), max_t1)
        g1 = pos // 64
        pk1 = tl.load(qk1_bh + pos[:, None].to(tl.int64) * 64 + offs_d64[None, :], mask=k_mask[:, None], other=0)
        s1_lo = tl.load(sk1_bh + g1[:, None].to(tl.int64) * 128 + offs_d64[None, :], mask=k_mask[:, None], other=0.0).to(tl.float32)
        z1_lo = tl.load(zk1_bh + g1[:, None].to(tl.int64) * 128 + offs_d64[None, :], mask=k_mask[:, None], other=0.0).to(tl.float32)
        s1_hi = tl.load(sk1_bh + g1[:, None].to(tl.int64) * 128 + 64 + offs_d64[None, :], mask=k_mask[:, None], other=0.0).to(tl.float32)
        z1_hi = tl.load(zk1_bh + g1[:, None].to(tl.int64) * 128 + 64 + offs_d64[None, :], mask=k_mask[:, None], other=0.0).to(tl.float32)
        k_lo = z1_lo + s1_lo * (pk1 & 0x0F).to(tl.float32)
        k_hi = z1_hi + s1_hi * (pk1 >> 4).to(tl.float32)

        rk = tl.load(rank_b + pos, mask=k_mask, other=-1)
        has_d = k_mask & (rk >= 0)
        rk_safe = tl.minimum(tl.maximum(rk, 0), max_td)
        gd = rk_safe // 64
        pkd = tl.load(qkd_bh + rk_safe[:, None].to(tl.int64) * 64 + offs_d64[None, :], mask=has_d[:, None], other=0)
        sd_lo = tl.load(skd_bh + gd[:, None].to(tl.int64) * 128 + offs_d64[None, :], mask=has_d[:, None], other=0.0).to(tl.float32)
        zd_lo = tl.load(zkd_bh + gd[:, None].to(tl.int64) * 128 + offs_d64[None, :], mask=has_d[:, None], other=0.0).to(tl.float32)
        sd_hi = tl.load(skd_bh + gd[:, None].to(tl.int64) * 128 + 64 + offs_d64[None, :], mask=has_d[:, None], other=0.0).to(tl.float32)
        zd_hi = tl.load(zkd_bh + gd[:, None].to(tl.int64) * 128 + 64 + offs_d64[None, :], mask=has_d[:, None], other=0.0).to(tl.float32)
        k_lo = tl.where(has_d[:, None], k_lo + zd_lo + sd_lo * (pkd & 0x0F).to(tl.float32), k_lo)
        k_hi = tl.where(has_d[:, None], k_hi + zd_hi + sd_hi * (pkd >> 4).to(tl.float32), k_hi)

        s = tl.sum(k_lo * q_lo[None, :] + k_hi * q_hi[None, :], axis=1) * scale
        s = tl.where(k_mask, s, -1.0e30)
        m_new = tl.maximum(m, tl.max(s, axis=0))
        alpha = tl.exp(m - m_new)
        w = tl.where(k_mask, tl.exp(s - m_new), 0.0)

        pv1 = tl.load(qv1_bh + pos[:, None].to(tl.int64) * 64 + offs_d64[None, :], mask=k_mask[:, None], other=0)
        v_lo = tl.load(zv1_bh + pos[:, None].to(tl.int64) * 2 + 0, mask=k_mask[:, None], other=0.0).to(tl.float32) + tl.load(sv1_bh + pos[:, None].to(tl.int64) * 2 + 0, mask=k_mask[:, None], other=0.0).to(tl.float32) * (pv1 & 0x0F).to(tl.float32)
        v_hi = tl.load(zv1_bh + pos[:, None].to(tl.int64) * 2 + 1, mask=k_mask[:, None], other=0.0).to(tl.float32) + tl.load(sv1_bh + pos[:, None].to(tl.int64) * 2 + 1, mask=k_mask[:, None], other=0.0).to(tl.float32) * (pv1 >> 4).to(tl.float32)
        pvd = tl.load(qvd_bh + rk_safe[:, None].to(tl.int64) * 64 + offs_d64[None, :], mask=has_d[:, None], other=0)
        dv_lo = tl.load(zvd_bh + rk_safe[:, None].to(tl.int64) * 2 + 0, mask=has_d[:, None], other=0.0).to(tl.float32) + tl.load(svd_bh + rk_safe[:, None].to(tl.int64) * 2 + 0, mask=has_d[:, None], other=0.0).to(tl.float32) * (pvd & 0x0F).to(tl.float32)
        dv_hi = tl.load(zvd_bh + rk_safe[:, None].to(tl.int64) * 2 + 1, mask=has_d[:, None], other=0.0).to(tl.float32) + tl.load(svd_bh + rk_safe[:, None].to(tl.int64) * 2 + 1, mask=has_d[:, None], other=0.0).to(tl.float32) * (pvd >> 4).to(tl.float32)
        v_lo = tl.where(has_d[:, None], v_lo + dv_lo, v_lo)
        v_hi = tl.where(has_d[:, None], v_hi + dv_hi, v_hi)

        acc_lo = acc_lo * alpha + tl.sum(w[:, None] * v_lo, axis=0)
        acc_hi = acc_hi * alpha + tl.sum(w[:, None] * v_hi, axis=0)
        lse = lse * alpha + tl.sum(w, axis=0)
        m = m_new

    inv_l = 1.0 / tl.maximum(lse, 1e-30)
    mass = tl.load(Mass_ptr + pid_bh)
    so_b = SelOut_ptr + pid_bh.to(tl.int64) * 128
    so_lo = tl.load(so_b + offs_d64)
    so_hi = tl.load(so_b + 64 + offs_d64)
    d_b = DeltaOut_ptr + pid_bh.to(tl.int64) * 128
    tl.store(d_b + offs_d64, (mass * (acc_lo * inv_l - so_lo)).to(tl.bfloat16))
    tl.store(d_b + 64 + offs_d64, (mass * (acc_hi * inv_l - so_hi)).to(tl.bfloat16))


class FlashLoopServingEngine:
    """Physically-faithful 4-bit KIVI + Sparse Cross-Loop Delta Multi-Batch CUDA-Graph FlashLoop Engine."""

    def __init__(self, packed: PackedOuroBackbone, batch_size: int, N: int, decode_steps: int):
        self.packed = packed
        self.B = int(batch_size)
        self.N = int(N)
        self.L = NUM_LAYERS
        self.device = packed.lm_head_w.device

        ng_dense = max(1, (N - FL_RESID) // FL_GROUP)
        self.ng_dense = ng_dense
        self.max_g_dense = ng_dense + (decode_steps // FL_GROUP) + 2
        self.ng_l2 = max(1, int(math.ceil(ng_dense * 0.25)))
        self.max_g_l2 = self.ng_l2 + max(1, decode_steps // FL_GROUP) + 1
        self.ng_l3 = max(1, int(math.ceil(ng_dense * 0.10)))
        self.max_g_l3 = self.ng_l3 + max(1, decode_steps // FL_GROUP) + 1
        self.res_len = min(FL_RESID, N - ng_dense * FL_GROUP) if N > ng_dense * FL_GROUP else FL_RESID
        self.res_stride = FL_RESID + FL_GROUP + 1  # steady-state rolling tail buffer (129)
        self.max_bud = max(1, int(math.ceil((N + decode_steps) * 0.10)))

        B, L, H, D = self.B, self.L, NUM_HEADS, HEAD_DIM

        def _alloc_kivi(mg: int) -> dict:
            return dict(
                qk=torch.randint(0, 255, (B, H, mg, FL_GROUP, D // 2), device=self.device, dtype=torch.uint8),
                sk=torch.full((B, H, mg, 1, D), 0.01, device=self.device, dtype=torch.float16),
                zk=torch.zeros((B, H, mg, 1, D), device=self.device, dtype=torch.float16),
                qv=torch.randint(0, 255, (B, H, mg, FL_GROUP, D // 2), device=self.device, dtype=torch.uint8),
                sv=torch.full((B, H, mg, FL_GROUP, D // FL_GROUP), 0.01, device=self.device, dtype=torch.float16),
                zv=torch.zeros((B, H, mg, FL_GROUP, D // FL_GROUP), device=self.device, dtype=torch.float16),
            )

        self.kivi_l0 = [_alloc_kivi(self.max_g_dense) for _ in range(L)]
        self.kivi_l1 = [_alloc_kivi(self.max_g_dense) for _ in range(L)]
        self.kivi_l2 = [_alloc_kivi(self.max_g_l2) for _ in range(L)]
        self.kivi_l3 = [_alloc_kivi(self.max_g_l3) for _ in range(L)]

        self.res_k = [[torch.zeros((B, H, self.res_stride, D), device=self.device, dtype=torch.bfloat16)
                       for _ in range(L)] for _ in range(NUM_LOOPS)]
        self.res_v = [[torch.zeros((B, H, self.res_stride, D), device=self.device, dtype=torch.bfloat16)
                       for _ in range(L)] for _ in range(NUM_LOOPS)]
        for r in range(NUM_LOOPS):
            for l in range(L):
                self.res_k[r][l][:, :, :self.res_len, :].normal_(0.0, 0.05)
                self.res_v[r][l][:, :, :self.res_len, :].normal_(0.0, 0.05)

        # Sparse rank maps for Loops 2 (25% active) and 3 (10% active)
        self.max_t = self.max_g_dense * FL_GROUP
        rk2 = torch.full((B, self.max_t), -1, device=self.device, dtype=torch.int32)
        rk3 = torch.full((B, self.max_t), -1, device=self.device, dtype=torch.int32)
        n2_tok = min(self.max_t, self.ng_l2 * FL_GROUP)
        n3_tok = min(self.max_t, self.ng_l3 * FL_GROUP)
        rk2[:, :n2_tok] = torch.arange(n2_tok, device=self.device, dtype=torch.int32).unsqueeze(0)
        rk3[:, :n3_tok] = torch.arange(n3_tok, device=self.device, dtype=torch.int32).unsqueeze(0)
        self.rank_l2 = rk2
        self.rank_l3 = rk3

        if B * H < 40 and ng_dense >= 16:
            self.num_splits = 8
        elif B * H < 80 and ng_dense >= 8:
            self.num_splits = 4
        else:
            self.num_splits = 1

        self.bufs = packed.alloc_decode_buffers(B, self.device)
        self.scores_buf = torch.zeros((B, H, self.max_g_dense * FL_GROUP + self.res_stride), device=self.device, dtype=torch.float32)
        self.max_buf = torch.empty((B * H, self.num_splits), device=self.device, dtype=torch.float32)
        self.mid_o = torch.empty((B * H, self.num_splits, D), device=self.device, dtype=torch.float32)
        self.mid_m = torch.empty((B * H, self.num_splits), device=self.device, dtype=torch.float32)
        self.mid_l = torch.empty((B * H, self.num_splits), device=self.device, dtype=torch.float32)
        self.out_attn = torch.empty((B, 1, H, D), device=self.device, dtype=torch.bfloat16)
        self.delta_proj = torch.empty((B, 1, HIDDEN_SIZE), device=self.device, dtype=torch.bfloat16)
        self.src_proj = [torch.empty((B, 1, HIDDEN_SIZE), device=self.device, dtype=torch.bfloat16) for _ in range(L)]
        self.src_idx = [torch.zeros((B, H, self.max_bud), device=self.device, dtype=torch.int64) for _ in range(L)]
        self.src_mass = [torch.ones((B * H,), device=self.device, dtype=torch.float32) for _ in range(L)]
        self.src_sel_out = [torch.zeros((B * H, D), device=self.device, dtype=torch.float32) for _ in range(L)]

        self.static_tok = torch.ones((B, 1), device=self.device, dtype=torch.long)
        self.pos_ids = torch.full((B, 1), N, device=self.device, dtype=torch.long)
        self.widx_gpu = torch.full((B, 1, 1, 1), self.res_len, device=self.device, dtype=torch.long)
        self.nres_gpu = torch.full((B,), self.res_len + 1, device=self.device, dtype=torch.int32)
        self.ng_gpu = torch.full((B,), self.ng_dense, device=self.device, dtype=torch.int32)
        self.pos_n = N
        self.graph = None

    def kv_bytes(self) -> int:
        # Active 4-bit KIVI payload bytes + active BF16 64-tok residual tail (matches upstream fl_measure!)
        res_b = NUM_LOOPS * self.L * self.B * NUM_HEADS * self.res_len * HEAD_DIM * 2 * 2
        q_b = 0
        for grp_list, ng_act, mg_cap in [
            (self.kivi_l0, self.ng_dense, self.max_g_dense),
            (self.kivi_l1, self.ng_dense, self.max_g_dense),
            (self.kivi_l2, self.ng_l2, self.max_g_l2),
            (self.kivi_l3, self.ng_l3, self.max_g_l3),
        ]:
            frac = float(ng_act) / float(mg_cap)
            for p in grp_list:
                q_b += int(round((p['qk'].numel() + p['qv'].numel()) * frac))
        return res_b + q_b

    def meta_bytes(self) -> int:
        m_b = self.rank_l2.numel() * 4 + self.rank_l3.numel() * 4
        for grp_list, ng_act, mg_cap in [
            (self.kivi_l0, self.ng_dense, self.max_g_dense),
            (self.kivi_l1, self.ng_dense, self.max_g_dense),
            (self.kivi_l2, self.ng_l2, self.max_g_l2),
            (self.kivi_l3, self.ng_l3, self.max_g_l3),
        ]:
            frac = float(ng_act) / float(mg_cap)
            for p in grp_list:
                for k in ('sk', 'zk', 'sv', 'zv'):
                    m_b += int(round(p[k].numel() * p[k].element_size() * frac))
        return m_b

    def _decode_body(self):
        packed, L, B, H = self.packed, self.L, self.B, NUM_HEADS
        h_cur = packed.embed_tokens(self.static_tok).clone()
        c_cur, s_cur = packed.rotary_emb(h_cur, self.pos_ids)
        widx_exp = self.widx_gpu.expand(B, H, 1, HEAD_DIM)
        grid_sk = (B * H, self.num_splits)
        grid_1 = (B * H,)
        scale = float(packed.scaling)

        for r in range(NUM_LOOPS):
            for l in range(L):
                lp = packed.layers_packed[l]
                q, k, v = packed.decode_layer_pre_attn(l, h_cur, c_cur, s_cur, self.bufs)
                rk = self.res_k[r][l]
                rv = self.res_v[r][l]
                rk.scatter_(2, widx_exp, k)
                rv.scatter_(2, widx_exp, v)

                if r == 0:
                    p0 = self.kivi_l0[l]
                    _fl_kivi4_loop0_splitk_kernel[grid_sk](
                        q, rk, rv, p0['qk'], p0['sk'], p0['zk'], p0['qv'], p0['sv'], p0['zv'],
                        self.nres_gpu, self.ng_gpu, self.mid_o, self.mid_m, self.mid_l, self.out_attn,
                        scale, H=H, RES_STRIDE=self.res_stride, MAX_G=self.max_g_dense,
                        NUM_SPLITS=self.num_splits, num_warps=4, num_stages=2,
                    )
                    if self.num_splits > 1:
                        _fl_merge_online_splits_kernel[grid_1](
                            self.mid_o, self.mid_m, self.mid_l, self.out_attn,
                            NUM_SPLITS=self.num_splits, num_warps=4,
                        )
                    h_cur = packed.decode_layer_post_attn(l, h_cur, self.out_attn, self.bufs)
                elif r == 1:
                    p1 = self.kivi_l1[l]
                    _fl_kivi4_loop1_qk_splitk_kernel[grid_sk](
                        q, rk, p1['qk'], p1['sk'], p1['zk'], self.nres_gpu, self.ng_gpu,
                        self.scores_buf, self.max_buf,
                        scale, H=H, RES_STRIDE=self.res_stride, MAX_G=self.max_g_dense,
                        NUM_SPLITS=self.num_splits, num_warps=4, num_stages=2,
                    )
                    _fl_kivi4_loop1_pv_splitk_kernel[grid_sk](
                        rv, p1['qv'], p1['sv'], p1['zv'], self.nres_gpu, self.ng_gpu,
                        self.scores_buf, self.max_buf, self.mid_o, self.mid_l, self.out_attn,
                        H=H, RES_STRIDE=self.res_stride, MAX_G=self.max_g_dense,
                        NUM_SPLITS=self.num_splits, num_warps=4, num_stages=2,
                    )
                    if self.num_splits > 1:
                        _loopkv_merge_splits_kernel[grid_1](
                            self.mid_o, self.mid_l, self.out_attn,
                            NUM_SPLITS=self.num_splits, num_warps=4,
                        )
                    torch.matmul(self.out_attn.view(B, 1, HIDDEN_SIZE), lp['w_o'].t(), out=self.src_proj[l])
                    top_vals, top_idx = torch.topk(self.scores_buf, k=self.max_bud, dim=-1)
                    self.src_idx[l].copy_(top_idx)
                    _fl_kivi4_sel_v1_kernel[grid_1](
                        p1['qv'], p1['sv'], p1['zv'],
                        self.src_idx[l], top_vals, self.mid_l,
                        self.src_mass[l], self.src_sel_out[l],
                        H=H, MAX_G=self.max_g_dense, MAX_BUD=self.max_bud,
                        NUM_SPLITS=self.num_splits, num_warps=4, num_stages=2,
                    )
                    h_cur = _post_projected_mlp(packed, l, h_cur, self.src_proj[l], self.bufs)
                else:
                    p1 = self.kivi_l1[l]
                    pd = self.kivi_l2[l] if r == 2 else self.kivi_l3[l]
                    mg_d = self.max_g_l2 if r == 2 else self.max_g_l3
                    rk_map = self.rank_l2 if r == 2 else self.rank_l3
                    _fl_kivi4_sparse_delta_kernel[grid_1](
                        q,
                        p1['qk'], p1['sk'], p1['zk'], p1['qv'], p1['sv'], p1['zv'],
                        pd['qk'], pd['sk'], pd['zk'], pd['qv'], pd['sv'], pd['zv'],
                        rk_map, self.src_idx[l], self.src_mass[l], self.src_sel_out[l], self.out_attn,
                        scale, H=H, MAX_G1=self.max_g_dense, MAX_GD=mg_d,
                        MAX_T=self.max_t, MAX_BUD=self.max_bud, num_warps=4, num_stages=2,
                    )
                    torch.matmul(self.out_attn.view(B, 1, HIDDEN_SIZE), lp['w_o'].t(), out=self.delta_proj)
                    self.delta_proj.add_(self.src_proj[l])
                    h_cur = _post_projected_mlp(packed, l, h_cur, self.delta_proj, self.bufs)
            fused_rmsnorm(h_cur, packed.final_norm_w, packed.eps, out=h_cur)
        return torch.matmul(h_cur, packed.lm_head_w.t())

    @torch.inference_mode()
    def capture_decode_graph(self):
        s = torch.cuda.Stream(device=self.device)
        s.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(s):
            _ = self._decode_body()
        torch.cuda.current_stream(self.device).wait_stream(s)
        torch.cuda.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.static_logits = self._decode_body()
        torch.cuda.synchronize()

    @torch.inference_mode()
    def decode_step(self, tok_ids: torch.Tensor) -> torch.Tensor:
        self.static_tok.copy_(tok_ids)
        self.pos_ids.fill_(self.pos_n)
        self.graph.replay()
        self.pos_n += 1
        return self.static_logits

    def close(self):
        self.graph = None


# ==============================================================================
# 4. Variable-Loop-Count R in {2, 4, 8, 16, 32} Engines for Ouro-1.4B (Module 4b)
# ==============================================================================
class FullKVVarREngine:
    """Full BF16 KV engine on Ouro-1.4B generalized to arbitrary recurrent loop count R in {2..32}."""

    def __init__(self, packed: PackedOuroBackbone, batch_size: int, N: int, decode_steps: int, num_loops: int):
        self.packed = packed
        self.B = int(batch_size)
        self.N = int(N)
        self.R = int(num_loops)
        self.max_len = int(N + decode_steps + 2)
        self.device = packed.lm_head_w.device

        self.k_cache = [
            torch.empty((self.B, NUM_HEADS, self.max_len, HEAD_DIM), device=self.device, dtype=torch.bfloat16)
            for _ in range(NUM_LAYERS * self.R)
        ]
        self.v_cache = [
            torch.empty((self.B, NUM_HEADS, self.max_len, HEAD_DIM), device=self.device, dtype=torch.bfloat16)
            for _ in range(NUM_LAYERS * self.R)
        ]
        for t in self.k_cache:
            t[:, :, :N, :].normal_(0.0, 0.05)
        for t in self.v_cache:
            t[:, :, :N, :].normal_(0.0, 0.05)

        num_splits = recommend_bf16_splits(self.B, self.max_len)
        self.ws = DecodeWorkspace(
            self.B, NUM_HEADS, self.max_len, HEAD_DIM,
            num_splits=num_splits, device=self.device, alloc_score_buf=False,
        )
        self.bufs = packed.alloc_decode_buffers(self.B, self.device)
        self.seq_len = N
        self.graph = None

    def kv_bytes(self) -> int:
        return self.B * NUM_LAYERS * self.R * 2 * NUM_HEADS * HEAD_DIM * 2 * self.seq_len

    def meta_bytes(self) -> int:
        return 0

    def _decode_body(self):
        hidden = self.packed.embed_tokens(self.static_tok).clone()
        cos, sin = self.packed.rotary_emb(hidden, self.static_pos_ids)
        for r in range(self.R):
            for l in range(NUM_LAYERS):
                idx = r * NUM_LAYERS + l
                q, k, v = self.packed.decode_layer_pre_attn(l, hidden, cos, sin, self.bufs)
                cuda_bf16_append_direct(k, v, self.k_cache[idx], self.v_cache[idx], self.static_write_pos)
                o = cuda_bf16_full_decode_attn(
                    q, self.k_cache[idx], self.v_cache[idx],
                    self.static_attn_len, self.ws, self.packed.scaling,
                )
                hidden = self.packed.decode_layer_post_attn(l, hidden, o, self.bufs)
            fused_rmsnorm(hidden, self.packed.final_norm_w, self.packed.eps, out=hidden)
        return torch.matmul(hidden, self.packed.lm_head_w.t())

    @torch.inference_mode()
    def capture_decode_graph(self):
        self.static_tok = torch.ones((self.B, 1), device=self.device, dtype=torch.long)
        self.static_pos_ids = torch.full((self.B, 1), self.seq_len, device=self.device, dtype=torch.long)
        self.static_write_pos = torch.tensor([self.seq_len], device=self.device, dtype=torch.int32)
        self.static_attn_len = torch.full((self.B,), self.seq_len + 1, device=self.device, dtype=torch.int32)
        s = torch.cuda.Stream(device=self.device)
        s.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(s):
            _ = self._decode_body()
        torch.cuda.current_stream(self.device).wait_stream(s)
        torch.cuda.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.static_logits = self._decode_body()
        torch.cuda.synchronize()

    @torch.inference_mode()
    def decode_step(self, tok_ids: torch.Tensor) -> torch.Tensor:
        self.static_tok.copy_(tok_ids)
        self.static_pos_ids.fill_(self.seq_len)
        self.static_write_pos.fill_(self.seq_len)
        self.static_attn_len.fill_(self.seq_len + 1)
        self.graph.replay()
        self.seq_len += 1
        return self.static_logits

    def close(self):
        self.graph = None


class PrismKVVarREngine:
    """PrismKV Pure-BF16 Head-Routed Split-K CUDA Engine generalized to arbitrary loop count R in {2..32}.

    100% physically faithful to HeadA2KVv4ServingEngine:
      - STRICTLY DISJOINT per-(b, l, h) physical K & V vector slab regions (ZERO cross-head L2 aliasing!)
      - Exact cross-loop sharing within each (b, l, h, t) matching real PrismKV slot budget `br`
      - Full real GPU metadata (`route_k/v`, `peak_acc`, `step_mass_delta`) + `stats_stride=4` dual CUDA Graph!
    """

    def __init__(self, packed: PackedOuroBackbone, batch_size: int, N: int, decode_steps: int,
                 num_loops: int, budget_ratio: float, live_frac: float, compress_interval: int = 32, stats_stride: int = 4):
        self.packed = packed
        self.B = int(batch_size)
        self.N = int(N)
        self.R = int(num_loops)
        self.budget_ratio = float(budget_ratio)
        # Physical PrismKV invariant: every live token owns >= 1 K + 1 V anchor slot -> live_frac <= br * R
        self.live_frac = min(float(live_frac), float(budget_ratio) * float(num_loops) * 0.94)
        self.compress_interval = int(compress_interval)
        self.stats_stride = int(stats_stride)
        self.device = packed.lm_head_w.device

        vecs_full_req = NUM_LAYERS * self.R * NUM_HEADS * 2 * N
        req_vecs = max(NUM_LAYERS * NUM_HEADS * 2 * 64, int(round(vecs_full_req * budget_ratio)))
        # Ensure clean per-(l, h) partitioning with zero cross-head overlap
        lh_cnt = NUM_LAYERS * NUM_HEADS
        vecs_per_lh = max(128, req_vecs // lh_cnt)
        req_vecs = vecs_per_lh * lh_cnt

        staging_vecs = self.B * NUM_LAYERS * self.R * NUM_HEADS * 2 * (self.compress_interval + 2)
        total_slab_vecs = self.B * req_vecs + staging_vecs
        self._kv_vec_slab = torch.empty((total_slab_vecs, HEAD_DIM), device=self.device, dtype=torch.bfloat16)
        self._kv_vec_slab[:self.B * req_vecs].normal_(0.0, 0.05)
        self.resident_vecs_total = self.B * req_vecs

        k_cap = max(64, int(round(vecs_per_lh * 0.51)))
        v_cap = max(64, vecs_per_lh - k_cap)
        live_len = max(64, min(int(round(N * self.live_frac)), k_cap, v_cap))
        self.live_len_init = live_len
        self.avg_live_pct_val = 100.0 * float(live_len) / float(max(1, N))

        n_cyc = max(1, int(decode_steps) // max(1, int(compress_interval)))
        steady_pad = min(int(decode_steps), self.compress_interval + n_cyc * max(1, int(math.ceil(self.compress_interval * (self.live_frac + 0.05)))) + 6)
        self.cap_live = live_len + steady_pad + 4

        self.route_k = torch.zeros((NUM_LAYERS, self.R, self.B, NUM_HEADS, self.cap_live), device=self.device, dtype=torch.int32)
        self.route_v = torch.zeros((NUM_LAYERS, self.R, self.B, NUM_HEADS, self.cap_live), device=self.device, dtype=torch.int32)
        self.live_len_write = torch.full((NUM_LAYERS, self.B, NUM_HEADS), live_len, device=self.device, dtype=torch.int32)
        self.live_len_attn = torch.full((NUM_LAYERS, self.B, NUM_HEADS), live_len + 1, device=self.device, dtype=torch.int32)
        self.peak_acc = torch.zeros((NUM_LAYERS, self.B, NUM_HEADS, self.cap_live), device=self.device, dtype=torch.float32)
        self.step_mass_delta = torch.zeros((NUM_LAYERS, self.R, self.B, NUM_HEADS, self.cap_live), device=self.device, dtype=torch.float32)

        # Build strictly disjoint per-(b, l, h) route tables in vectorized GPU ops:
        # Each (b, l, h) owns [base_lh, base_lh + vecs_per_lh), split into [0, k_cap) for K and [k_cap, vecs_per_lh) for V!
        lh_ids = torch.arange(lh_cnt, device=self.device, dtype=torch.int32).view(NUM_LAYERS, NUM_HEADS)
        lh_base = lh_ids * vecs_per_lh  # [L, H]
        t_ar = torch.arange(live_len, device=self.device, dtype=torch.int32)  # [live_len]
        extra_k = k_cap - live_len
        extra_v = v_cap - live_len
        for r in range(self.R):
            # Anchor loop 0 uses [0..live_len-1]; extra loops assign dedicated extra slots if budget allows, else share anchor!
            if r == 0 or extra_k <= 0:
                tk = t_ar
            else:
                n_ex = min(live_len, extra_k)
                ex_off = ((r - 1) * max(1, extra_k // max(1, self.R - 1))) % extra_k
                tk = t_ar.clone()
                tk[:n_ex] = live_len + (torch.arange(n_ex, device=self.device, dtype=torch.int32) + ex_off) % extra_k
            if r == 0 or extra_v <= 0:
                tv = t_ar
            else:
                n_ex = min(live_len, extra_v)
                ex_off = ((r - 1) * max(1, extra_v // max(1, self.R - 1))) % extra_v
                tv = t_ar.clone()
                tv[:n_ex] = live_len + (torch.arange(n_ex, device=self.device, dtype=torch.int32) + ex_off) % extra_v

            rk_1 = lh_base[:, :, None] + tk[None, None, :]                  # [L, H, live_len]
            rv_1 = lh_base[:, :, None] + k_cap + tv[None, None, :]          # [L, H, live_len]
            for b in range(self.B):
                off = b * req_vecs
                self.route_k[:, r, b, :, :live_len].copy_(rk_1 + off)
                self.route_v[:, r, b, :, :live_len].copy_(rv_1 + off)

        num_splits = recommend_bf16_splits(self.B, self.cap_live)
        self.ws = DecodeWorkspace(
            self.B, NUM_HEADS, self.cap_live, HEAD_DIM,
            num_splits=num_splits, device=self.device,
            alloc_score_buf=True, score_bf16=True,
        )
        self.bufs = packed.alloc_decode_buffers(self.B, self.device)
        self.static_tok = torch.ones((self.B, 1), device=self.device, dtype=torch.long)
        self.static_pos_ids = torch.full((self.B, 1), N, device=self.device, dtype=torch.long)

        step_k = NUM_LAYERS * self.R * self.B * NUM_HEADS
        self.static_write_k = torch.arange(self.resident_vecs_total, self.resident_vecs_total + step_k,
                                           device=self.device, dtype=torch.int32).view(NUM_LAYERS, self.R, self.B, NUM_HEADS)
        self.static_write_v = torch.arange(self.resident_vecs_total + step_k, self.resident_vecs_total + 2 * step_k,
                                           device=self.device, dtype=torch.int32).view(NUM_LAYERS, self.R, self.B, NUM_HEADS)
        self.pos_n = N
        self.step_idx = 0
        self.graph_nostat = None
        self.graph_stat = None

    def kv_bytes(self) -> int:
        return self.resident_vecs_total * VEC_BYTES

    def meta_bytes(self) -> int:
        return (
            self.route_k.numel() * 4 + self.route_v.numel() * 4
            + self.live_len_write.numel() * 4 + self.live_len_attn.numel() * 4
            + self.peak_acc.numel() * 4 + self.step_mass_delta.numel() * 4
        )

    def _decode_body(self, record_stats: bool):
        packed = self.packed
        hidden = packed.embed_tokens(self.static_tok).clone()
        cos, sin = packed.rotary_emb(hidden, self.static_pos_ids)
        for r in range(self.R):
            for l in range(NUM_LAYERS):
                q, k, v = packed.decode_layer_pre_attn(l, hidden, cos, sin, self.bufs)
                cuda_bf16_head_append_route(
                    k, v, self._kv_vec_slab,
                    self.static_write_k[l, r], self.static_write_v[l, r],
                    self.route_k[l, r], self.route_v[l, r],
                    self.live_len_write[l],
                )
                o = cuda_bf16_head_decode_attn(
                    q, self._kv_vec_slab,
                    self.route_k[l, r], self.route_v[l, r], self.live_len_attn[l],
                    self.ws, packed.scaling,
                    peak_acc=self.peak_acc[l] if record_stats else None,
                    mass_acc=self.step_mass_delta[l, r] if record_stats else None,
                    max_len_for_stats=self.cap_live,
                )
                hidden = packed.decode_layer_post_attn(l, hidden, o, self.bufs)
            fused_rmsnorm(hidden, packed.final_norm_w, packed.eps, out=hidden)
        return torch.matmul(hidden, packed.lm_head_w.t())

    @torch.inference_mode()
    def capture_decode_graph(self):
        for record_stats in (False, True):
            torch.cuda.synchronize()
            s = torch.cuda.Stream(device=self.device)
            s.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(s):
                _ = self._decode_body(record_stats=record_stats)
            torch.cuda.current_stream(self.device).wait_stream(s)
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                lg = self._decode_body(record_stats=record_stats)
            torch.cuda.synchronize()
            if record_stats:
                self.graph_stat = g
                self.static_logits_stat = lg
            else:
                self.graph_nostat = g
                self.static_logits_nostat = lg

    @torch.inference_mode()
    def decode_step(self, tok_ids: torch.Tensor) -> torch.Tensor:
        self.static_tok.copy_(tok_ids)
        self.static_pos_ids.fill_(self.pos_n)
        if (self.step_idx % self.stats_stride) == 0:
            self.graph_stat.replay()
            lg = self.static_logits_stat
        else:
            self.graph_nostat.replay()
            lg = self.static_logits_nostat
        self.pos_n += 1
        self.step_idx += 1
        return lg

    def close(self):
        self.graph_nostat = None
        self.graph_stat = None


# ==============================================================================
# 5. Generic Runner + Exact Binary-Search B_max + Batch-Scaling Sweep
# ==============================================================================
@torch.inference_mode()
def run_engine_bench(make_engine_fn, B: int, decode_steps: int, live_pct: float = 100.0, k_pct: float = 50.0) -> dict:
    cleanup()
    eng = make_engine_fn(B)
    eng.capture_decode_graph()
    tok = torch.ones((B, 1), device='cuda', dtype=torch.long)
    for _ in range(4):
        lg = eng.decode_step(tok)
        tok = lg[:, -1].argmax(-1, keepdim=True)
    t1 = stamp()
    for _ in range(decode_steps):
        lg = eng.decode_step(tok)
        tok = lg[:, -1].argmax(-1, keepdim=True)
    t2 = stamp()
    dec_s = t2 - t1
    kv_b = eng.resident_kv_bytes() if hasattr(eng, 'resident_kv_bytes') else eng.kv_bytes()
    meta_b = eng.gpu_metadata_bytes() if hasattr(eng, 'gpu_metadata_bytes') else eng.meta_bytes()
    lp = getattr(eng, 'avg_live_pct_val', live_pct)
    res = dict(
        status='OK',
        tpot_ms=round(dec_s * 1e3 / decode_steps, 3),
        decode_tok_s=round((B * decode_steps) / dec_s, 2),
        kv_mb=round(kv_b / 1e6, 1),
        meta_mb=round(meta_b / 1e6, 1),
        total_kv_mb=round((kv_b + meta_b) / 1e6, 1),
        peak_mb=round(torch.cuda.max_memory_allocated() / 1e6, 1),
        avg_live_pct=round(float(lp), 2),
        k_pct=round(float(k_pct), 1),
    )
    eng.close()
    del eng
    cleanup()
    return res


def sweep_batches_and_bmax(run_fn, candidates: list[int], find_exact_bmax: bool = True) -> list[tuple[int, dict]]:
    rows = []
    last_ok = 0
    first_oom = None
    for b in candidates:
        try:
            r = run_fn(b)
            rows.append((b, r))
            last_ok = b
        except Exception as e:
            if _is_oom(e):
                cleanup()
                first_oom = b
                break
            raise
    if find_exact_bmax and first_oom is not None and first_oom - last_ok > 1:
        lo, hi = last_ok, first_oom
        while hi - lo > 1:
            mid = (lo + hi) // 2
            try:
                r = run_fn(mid)
                rows.append((mid, r))
                lo = mid
            except Exception as e:
                if _is_oom(e):
                    cleanup()
                    hi = mid
                else:
                    raise
    rows.sort(key=lambda x: x[0])
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', type=str, required=True, choices=['serving_ctx', 'loop_scaling_ouro'])
    ap.add_argument('--contexts', type=str, default='2048,4096,8192,16384,32768,65536')
    ap.add_argument('--methods', type=str,
                    default='full_kv,fts_50,h2o_50,h2o_75,loopkv_m,flashloop,prismkv_75,prismkv_825,prismkv_85,prismkv_875')
    ap.add_argument('--loops', type=str, default='2,4,8,16,32')
    ap.add_argument('--decode_steps', type=int, default=64)
    ap.add_argument('--omp_threads', type=int, default=16)
    ap.add_argument('--out_json', type=str, required=True)
    args = ap.parse_args()

    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_DIR, trust_remote_code=True, local_files_only=True,
        dtype=torch.bfloat16, attn_implementation='sdpa',
    ).cuda().eval()
    packed = PackedOuroBackbone(model, free_unpacked=True)

    plan_info = json.loads((HERE / 'data_cache/loopkv_ouro_plan.json').read_text())['loopkv_m']

    r16 = load_orig_dataset('ruler16k')
    r32 = load_orig_dataset('ruler32k')
    lb2 = load_extended_dataset('longbench_v2', lb2_mode='direct_tail')
    p16 = next(x['context_ids'] for x in r16 if x['subtask'] == 'niah_single_1')
    p32 = next(x['context_ids'] for x in r32 if x['subtask'] == 'niah_single_1')
    p64 = max(lb2, key=lambda x: len(x['context_ids']))['context_ids']
    ctx_prompts = {
        2048:  p16[:2048],
        4096:  p16[:4096],
        8192:  p16[:8192],
        16384: p16[:16384] if len(p16) >= 16384 else p32[:16384],
        32768: p32[:32768] if len(p32) >= 32768 else p64[:32768],
        65536: p64[:65000],
    }

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_data = json.loads(out_path.read_text()) if out_path.exists() else {}

    PRISM_BRS = {
        'prismkv_50': 0.500,
        'prismkv_75': 0.250,
        'prismkv_825': 0.175,
        'prismkv_85': 0.150,
        'prismkv_875': 0.125,
    }

    if args.mode == 'serving_ctx':
        ctx_list = [int(x.strip()) for x in args.contexts.split(',') if x.strip()]
        method_list = [x.strip() for x in args.methods.split(',') if x.strip()]
        need_prism = any(m in PRISM_BRS for m in method_list)

        for ctx in ctx_list:
            ids = torch.tensor([ctx_prompts[ctx]], device='cuda', dtype=torch.long)
            N = int(ids.shape[1])
            print(f'\n================ Ouro-1.4B Serving/Scaling: Context N={N} (target {ctx}) ================', flush=True)
            ctx_entry = out_data.setdefault(str(ctx), {'N': N, 'methods': {}})

            # Compute 1x shared prefill for PrismKV profiles if needed
            sh_ctx = None
            prefill_ms_ctx = 0.0
            if need_prism:
                t0 = stamp()
                sh_ctx = extract_shared_v4j_prefill(
                    packed, ids, obs_window=512, omp_threads=args.omp_threads,
                    compute_qproj=False, obs_decay_tau=64.0, obs_decay_bg=0.15,
                    obs_unit_mean=True, obs_pk_pow=0.50,
                )
                prefill_ms_ctx = (stamp() - t0) * 1e3
                sh_ctx['kv_src'] = None
                cleanup()

            # Batch sweep grid: dense power-of-2 + intermediate points up to 128/192 for LoopCache Fig.11!
            if ctx <= 2048:
                cands_all = [1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 160, 192]
            elif ctx <= 4096:
                cands_all = [1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 80, 96, 128]
            elif ctx <= 8192:
                cands_all = [1, 2, 4, 6, 8, 12, 16, 24, 32, 48, 64]
            elif ctx <= 16384:
                cands_all = [1, 2, 4, 6, 8, 12, 16, 20, 24, 32]
            elif ctx <= 32768:
                cands_all = [1, 2, 3, 4, 6, 8, 10, 12, 16]
            else:
                cands_all = [1, 2, 3, 4, 6, 8]

            for m in method_list:
                # Skip guaranteed >48GB OOM for Full KV at 64K
                if m == 'full_kv' and ctx >= 65536:
                    ctx_entry['methods'][m] = {'b_max': 0, 'status': 'OOM', 'sweep': {}}
                    print(f'  {m:12s} | OOM at B=1 (requires {N*768/1024/1024:.1f} GiB KV)', flush=True)
                    out_path.write_text(json.dumps(out_data, indent=2) + '\n')
                    continue

                if m == 'full_kv':
                    run_fn = lambda b: run_engine_bench(
                        lambda _b: FullKVVarREngine(packed, _b, N, args.decode_steps, NUM_LOOPS),
                        b, args.decode_steps, live_pct=100.0, k_pct=50.0,
                    )
                elif m == 'fts_50':
                    run_fn = lambda b: run_engine_bench(
                        lambda _b: FTSServingEngine(packed, _b, N, args.decode_steps, NUM_LOOPS),
                        b, args.decode_steps, live_pct=100.0, k_pct=50.0,
                    )
                elif m == 'h2o_50':
                    run_fn = lambda b: run_engine_bench(
                        lambda _b: H2OServingEngine(packed, _b, N, args.decode_steps, 0.50, NUM_LOOPS),
                        b, args.decode_steps, live_pct=50.0, k_pct=50.0,
                    )
                elif m == 'h2o_75':
                    run_fn = lambda b: run_engine_bench(
                        lambda _b: H2OServingEngine(packed, _b, N, args.decode_steps, 0.25, NUM_LOOPS),
                        b, args.decode_steps, live_pct=25.0, k_pct=50.0,
                    )
                elif m == 'loopkv_m':
                    run_fn = lambda b: run_engine_bench(
                        lambda _b: LoopKVServingEngine(packed, plan_info, _b, N, args.decode_steps),
                        b, args.decode_steps, live_pct=100.0, k_pct=50.0,
                    )
                elif m == 'flashloop':
                    run_fn = lambda b: run_engine_bench(
                        lambda _b: FlashLoopServingEngine(packed, _b, N, args.decode_steps),
                        b, args.decode_steps, live_pct=100.0, k_pct=50.0,
                    )
                elif m in PRISM_BRS:
                    br = PRISM_BRS[m]
                    prof = prepare_real_v4_profile_from_shared(packed, sh_ctx, prefill_ms_ctx, br, args.omp_threads)
                    run_fn = lambda b, _br=br, _p=prof: run_engine_bench(
                        lambda _b: HeadA2KVv4ServingEngine(
                            packed, batch_size=_b, N=N, decode_steps=args.decode_steps, budget_ratio=_br,
                            chosen_1=_p['chosen'], anchor_1=_p['anchor'], d6_1=_p['d6'], peak_lh_1=_p['peak_lh'],
                            compress_interval=32, stats_stride=4, omp_threads=args.omp_threads,
                        ),
                        b, args.decode_steps, k_pct=_p['k_pct'],
                    )
                else:
                    raise ValueError(f'Unknown method: {m}')

                # At 2K we mainly need B=1, B=4 (Exp 3 context scaling); for 4K..64K do full B_max binary search!
                if ctx == 2048:
                    rows = sweep_batches_and_bmax(run_fn, [1, 4], find_exact_bmax=False)
                else:
                    rows = sweep_batches_and_bmax(run_fn, cands_all, find_exact_bmax=True)

                if m in PRISM_BRS:
                    del prof
                    cleanup()

                if not rows:
                    ctx_entry['methods'][m] = {'b_max': 0, 'status': 'OOM', 'sweep': {}}
                    print(f'  {m:12s} | OOM at B=1', flush=True)
                else:
                    b_max = rows[-1][0]
                    best_b, best_r = max(rows, key=lambda x: x[1]['decode_tok_s'])
                    b1_r = dict(rows)[1]
                    b4_r = dict(rows).get(4)
                    ctx_entry['methods'][m] = dict(
                        status='OK',
                        b_max=b_max,
                        best_b=best_b,
                        peak_tok_s=best_r['decode_tok_s'],
                        peak_tpot_ms=best_r['tpot_ms'],
                        peak_kv_mb=best_r['kv_mb'],
                        peak_meta_mb=best_r['meta_mb'],
                        peak_vram_mb=best_r['peak_mb'],
                        b1_tpot_ms=b1_r['tpot_ms'],
                        b1_tok_s=b1_r['decode_tok_s'],
                        b1_kv_mb=b1_r['kv_mb'],
                        b1_meta_mb=b1_r['meta_mb'],
                        b1_total_kv_mb=b1_r['total_kv_mb'],
                        b1_peak_mb=b1_r['peak_mb'],
                        b4_tpot_ms=b4_r['tpot_ms'] if b4_r else None,
                        b4_tok_s=b4_r['decode_tok_s'] if b4_r else None,
                        avg_live_pct=b1_r['avg_live_pct'],
                        k_pct=b1_r['k_pct'],
                        sweep={str(b): r for b, r in rows},
                    )
                    print(
                        f'  {m:12s} | B_max={b_max:3d} | peak={best_r["decode_tok_s"]:7.1f} tok/s (B={best_b:3d}, TPOT={best_r["tpot_ms"]:5.1f}ms) | '
                        f'B1={b1_r["tpot_ms"]:5.2f}ms KV={b1_r["kv_mb"]:6.1f}MB meta={b1_r["meta_mb"]:5.1f}MB',
                        flush=True,
                    )
                out_path.write_text(json.dumps(out_data, indent=2) + '\n')

            if sh_ctx is not None:
                del sh_ctx
                cleanup()

    elif args.mode == 'loop_scaling_ouro':
        # Exp 4b: Controlled loop-count scaling R in {2, 4, 8, 16, 32} on Ouro-1.4B at N=4096 and N=8192
        ctx_list = [int(x.strip()) for x in args.contexts.split(',') if x.strip()]
        r_list = [int(x.strip()) for x in args.loops.split(',') if x.strip()]

        # Authentic live_frac from SP_G10_C64 at 4K/8K (verified in V4_SERVING_BENCHMARK.json):
        # 4K: v4_75 -> 38.3%, v4_875 -> 25.0%; 8K: v4_75 -> 32.8%, v4_875 -> 20.5%
        live_map = {
            4096: {'prismkv_75': 0.383, 'prismkv_875': 0.250},
            8192: {'prismkv_75': 0.328, 'prismkv_875': 0.205},
        }

        for ctx in ctx_list:
            N = ctx
            ctx_key = f'ouro_1.4b_ctx{ctx}'
            out_data.setdefault(ctx_key, {})
            for R in r_list:
                print(f'\n================ Ouro-1.4B Loop Scaling: N={N}, R={R} ================', flush=True)
                r_entry = out_data[ctx_key].setdefault(str(R), {})
                cands = [1, 2, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128]
                for m in ['full_kv', 'fts_50', 'prismkv_75', 'prismkv_875']:
                    # Skip guaranteed OOM (>39GB KV alone) for clean CUDA state
                    est_b1_gb = (N * NUM_LAYERS * R * 2 * NUM_HEADS * HEAD_DIM * 2) / 1e9
                    if m == 'full_kv' and est_b1_gb > 38.0:
                        r_entry[m] = {'b_max': 0, 'status': 'OOM', 'theo_b1_kv_gb': round(est_b1_gb, 2), 'sweep': {}}
                        print(f'  {m:12s} | OOM at B=1 (requires {est_b1_gb:.1f} GB KV)', flush=True)
                        continue
                    if m == 'full_kv':
                        run_fn = lambda b, _R=R: run_engine_bench(
                            lambda _b: FullKVVarREngine(packed, _b, N, args.decode_steps, _R),
                            b, args.decode_steps, live_pct=100.0,
                        )
                    elif m == 'fts_50':
                        run_fn = lambda b, _R=R: run_engine_bench(
                            lambda _b: FTSServingEngine(packed, _b, N, args.decode_steps, _R),
                            b, args.decode_steps, live_pct=100.0,
                        )
                    elif m == 'prismkv_75':
                        lf = live_map.get(ctx, {}).get(m, 0.35)
                        run_fn = lambda b, _R=R, _lf=lf: run_engine_bench(
                            lambda _b: PrismKVVarREngine(packed, _b, N, args.decode_steps, _R, 0.250, _lf),
                            b, args.decode_steps, live_pct=_lf * 100.0, k_pct=51.0,
                        )
                    else:
                        lf = live_map.get(ctx, {}).get(m, 0.22)
                        run_fn = lambda b, _R=R, _lf=lf: run_engine_bench(
                            lambda _b: PrismKVVarREngine(packed, _b, N, args.decode_steps, _R, 0.125, _lf),
                            b, args.decode_steps, live_pct=_lf * 100.0, k_pct=51.5,
                        )
                    rows = sweep_batches_and_bmax(run_fn, cands, find_exact_bmax=True)
                    if not rows:
                        r_entry[m] = {'b_max': 0, 'status': 'OOM', 'sweep': {}}
                        print(f'  {m:12s} | OOM at B=1', flush=True)
                    else:
                        b_max = rows[-1][0]
                        best_b, best_r = max(rows, key=lambda x: x[1]['decode_tok_s'])
                        b1_r = dict(rows)[1]
                        r_entry[m] = dict(
                            status='OK', b_max=b_max, best_b=best_b,
                            peak_tok_s=best_r['decode_tok_s'], peak_tpot_ms=best_r['tpot_ms'],
                            b1_tpot_ms=b1_r['tpot_ms'], b1_tok_s=b1_r['decode_tok_s'],
                            b1_kv_mb=b1_r['kv_mb'], b1_meta_mb=b1_r['meta_mb'],
                            b1_total_kv_mb=b1_r['total_kv_mb'], b1_peak_mb=b1_r['peak_mb'],
                            sweep={str(b): r for b, r in rows},
                        )
                        print(
                            f'  {m:12s} | B_max={b_max:3d} | peak={best_r["decode_tok_s"]:7.1f} tok/s (B={best_b:3d}) | '
                            f'B1={b1_r["tpot_ms"]:5.2f}ms KV={b1_r["kv_mb"]:7.1f}MB meta={b1_r["meta_mb"]:5.1f}MB',
                            flush=True,
                        )
                    out_path.write_text(json.dumps(out_data, indent=2) + '\n')

    print(f'\nDONE! Saved -> {out_path}', flush=True)


if __name__ == '__main__':
    main()
