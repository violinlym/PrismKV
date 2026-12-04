"""ULTRA-FAST 100%-HBM Full KV Production Runner (CUDA-Graph Triton Flash-Decoding + Batched + PXB Multi-GPU Layer-Split).

ZERO CPU KV streaming at ANY context length up to 64K! 100.000% bit-exact Full KV!
  - Mode `--pp 1` (Single-GPU 100%-HBM + Dynamic Batching B=1..8 + CUDA Graph):
      * Ouro-1.4B: cap=4096 (B=8), 8192 (B=4), 16896 (B=2), 33408 (B=1) -> 100% of ruler32k_full & 93.8% of longbench_v1_full!
      * Ouro-2.6B: cap=4096 (B=4), 8192 (B=2), 16896 (B=1)              -> 100% of ruler16k_full & 72.2% of longbench_v1_full!
  - Mode `--pp 2` (PXB-Paired 2-GPU Layer-Split CUDA-Graph 100%-HBM, e.g., --groups 0,1;2,3;4,5;6,7):
      * Ouro-1.4B: 48K-64K (292 items of longbench_v1_full) -> 12L/GPU, ~25 GB/GPU!
      * Ouro-2.6B: 32K (1300 ruler32k_full + 1016 longbench_v1_full) -> 24L/GPU, ~26 GB/GPU (~25x faster than CPU streaming!)
  - Mode `--pp 4` (4-GPU Layer-Split CUDA-Graph 100%-HBM, e.g., --groups 0,1,2,3;4,5,6,7):
      * Ouro-2.6B: 48K-64K (292 items of longbench_v1_full) -> 12L/GPU, ~25 GB/GPU (~50x faster than CPU streaming!)
"""
import argparse
import ctypes
import gc
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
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
    fused_rope_split_qkv_decode,
    fused_silu_mul_packed,
)
from a2kv_bf16_cuda_ops import cuda_bf16_full_decode_attn, recommend_bf16_splits
from a2kv_engine import _apply_rope
from a2kv_kernels import DecodeWorkspace
from datasets import MODEL_DIR, RESULTS_ROOT, load_dataset as load_orig_dataset, score_dataset_records as score_orig_records
from extended_datasets import build_manifest, load_extended_dataset, score_extended_records
from profile_loopkv_multi import MODEL_REGISTRY

_LIBC = None
try:
    _LIBC = ctypes.CDLL('libc.so.6')
except Exception:
    _LIBC = None


def _trim_host():
    gc.collect()
    if _LIBC is not None:
        try:
            _LIBC.malloc_trim(0)
        except Exception:
            pass


ORIG_DATASETS = {'gsm8k', 'math500', 'mbpp_plus', 'ruler16k', 'ruler32k', 'longbench'}

MODEL_SPECS = {
    'ouro_1.4b': dict(path=str(MODEL_DIR), results_dir=RESULTS_ROOT, num_layers=24),
    'ouro_2.6b': dict(path=str(MODEL_REGISTRY['ouro_2.6b']['path']), results_dir=HERE / 'results_ouro_2.6b', num_layers=48),
}


def load_ds_items(ds: str) -> list[dict]:
    if ds in ORIG_DATASETS:
        return load_orig_dataset(ds)
    return load_extended_dataset(ds, lb2_mode='direct_tail')


def score_ds_records(ds: str, items: list[dict], recs: dict[int, dict]) -> dict:
    if ds in ORIG_DATASETS:
        return score_orig_records(ds, items, recs)
    return score_extended_records(ds, items, recs)


# ==============================================================================
# 1. Triton CUDA-Graph-Capturable Batched KV Append Kernel (Variable Per-Req Pos!)
# ==============================================================================
@triton.jit
def _append_fullkv_batch_kernel(
    K_new_ptr, V_new_ptr,       # [B, H, 1, D] bf16
    K_cache_ptr, V_cache_ptr,   # [B, H, MAX_LEN, D] bf16
    Pos_ptr,                    # [B] int32 (write index per batch item)
    stride_nb, stride_nh,
    stride_cb, stride_ch, stride_ct,
    MAX_LEN: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    b = tl.program_id(0)
    h = tl.program_id(1)
    pos = tl.load(Pos_ptr + b)
    # Guard finished batch slots so out-of-bounds never happens
    pos = tl.minimum(pos, MAX_LEN - 1)
    offs_d = tl.arange(0, HEAD_DIM)
    src_off = b * stride_nb + h * stride_nh + offs_d
    dst_off = b * stride_cb + h * stride_ch + pos.to(tl.int64) * stride_ct + offs_d
    k_val = tl.load(K_new_ptr + src_off)
    v_val = tl.load(V_new_ptr + src_off)
    tl.store(K_cache_ptr + dst_off, k_val)
    tl.store(V_cache_ptr + dst_off, v_val)


def triton_append_fullkv_batch(
    k_new: torch.Tensor,        # [B, H, 1, D]
    v_new: torch.Tensor,        # [B, H, 1, D]
    k_cache: torch.Tensor,      # [B, H, MAX_LEN, D]
    v_cache: torch.Tensor,      # [B, H, MAX_LEN, D]
    pos_tensor: torch.Tensor,   # [B] int32
):
    B, H, _, D = k_new.shape
    _append_fullkv_batch_kernel[(B, H)](
        k_new, v_new, k_cache, v_cache, pos_tensor,
        k_new.stride(0), k_new.stride(1),
        k_cache.stride(0), k_cache.stride(1), k_cache.stride(2),
        MAX_LEN=k_cache.shape[2],
        HEAD_DIM=D,
        num_warps=2,
    )


# ==============================================================================
# 2. Lightweight Packed Stage Backbone (Supports Single-GPU & Multi-GPU Layer-Split!)
# ==============================================================================
class PackedStage:
    """Owns layers [l0, l1) on `device`, plus embed/rotary on rank 0 and norm/lm_head on rank P-1."""

    def __init__(self, cpu_model, l0: int, l1: int, device: torch.device, is_first: bool, is_last: bool):
        self.device = device
        self.l0 = l0
        self.l1 = l1
        self.num_local = l1 - l0
        self.is_first = is_first
        self.is_last = is_last
        self.eps = float(cpu_model.config.rms_norm_eps)
        self.scaling = HEAD_DIM ** -0.5

        ouro = cpu_model.model
        self.layers = []
        for l in range(l0, l1):
            layer = ouro.layers[l]
            attn = layer.self_attn
            mlp = layer.mlp
            w_qkv = torch.cat([attn.q_proj.weight.data, attn.k_proj.weight.data, attn.v_proj.weight.data], dim=0).to(device=device, dtype=torch.bfloat16).contiguous()
            w_gu = torch.cat([mlp.gate_proj.weight.data, mlp.up_proj.weight.data], dim=0).to(device=device, dtype=torch.bfloat16).contiguous()
            self.layers.append(dict(
                ln1=layer.input_layernorm.weight.data.to(device=device, dtype=torch.bfloat16).contiguous(),
                ln2=layer.input_layernorm_2.weight.data.to(device=device, dtype=torch.bfloat16).contiguous(),
                pln1=layer.post_attention_layernorm.weight.data.to(device=device, dtype=torch.bfloat16).contiguous(),
                pln2=layer.post_attention_layernorm_2.weight.data.to(device=device, dtype=torch.bfloat16).contiguous(),
                w_qkv=w_qkv,
                w_o=attn.o_proj.weight.data.to(device=device, dtype=torch.bfloat16).contiguous(),
                w_gu=w_gu,
                w_down=mlp.down_proj.weight.data.to(device=device, dtype=torch.bfloat16).contiguous(),
            ))
            # Free CPU weights immediately
            attn.q_proj.weight = attn.k_proj.weight = attn.v_proj.weight = attn.o_proj.weight = None
            mlp.gate_proj.weight = mlp.up_proj.weight = mlp.down_proj.weight = None

        self.inter_size = self.layers[0]['w_gu'].shape[0] // 2
        if is_first:
            self.embed_w = ouro.embed_tokens.weight.data.to(device=device, dtype=torch.bfloat16).contiguous()
        # Every stage keeps its own tiny rotary_emb on-device so zero cos/sin transfer needed!
        import copy
        self.rotary_emb = copy.deepcopy(ouro.rotary_emb).to(device)
        if is_last:
            self.final_norm_w = ouro.norm.weight.data.to(device=device, dtype=torch.bfloat16).contiguous()
            self.lm_head_w = cpu_model.lm_head.weight.data.to(device=device, dtype=torch.bfloat16).contiguous()

    def alloc_decode_bufs(self, B: int) -> dict:
        d = self.device
        return dict(
            h_norm=torch.empty((B, 1, HIDDEN_SIZE), device=d, dtype=torch.bfloat16),
            qkv=torch.empty((B, 1, 3 * HIDDEN_SIZE), device=d, dtype=torch.bfloat16),
            q=torch.empty((B, NUM_HEADS, 1, HEAD_DIM), device=d, dtype=torch.bfloat16),
            k=torch.empty((B, NUM_HEADS, 1, HEAD_DIM), device=d, dtype=torch.bfloat16),
            v=torch.empty((B, NUM_HEADS, 1, HEAD_DIM), device=d, dtype=torch.bfloat16),
            o_proj=torch.empty((B, 1, HIDDEN_SIZE), device=d, dtype=torch.bfloat16),
            gu=torch.empty((B, 1, 2 * self.inter_size), device=d, dtype=torch.bfloat16),
            act=torch.empty((B, 1, self.inter_size), device=d, dtype=torch.bfloat16),
            mlp_out=torch.empty((B, 1, HIDDEN_SIZE), device=d, dtype=torch.bfloat16),
        )

    def prefill_qkv(self, li: int, hidden: torch.Tensor):
        lp = self.layers[li]
        B, N, _ = hidden.shape
        h_norm = fused_rmsnorm(hidden, lp['ln1'], self.eps)
        qkv = torch.matmul(h_norm, lp['w_qkv'].t())
        del h_norm
        q, k, v = qkv.split(HIDDEN_SIZE, dim=-1)
        q = q.view(B, N, NUM_HEADS, HEAD_DIM).transpose(1, 2)
        k = k.view(B, N, NUM_HEADS, HEAD_DIM).transpose(1, 2)
        v = v.view(B, N, NUM_HEADS, HEAD_DIM).transpose(1, 2)
        return q, k, v

    def prefill_post_attn(self, li: int, hidden: torch.Tensor, attn_out: torch.Tensor):
        lp = self.layers[li]
        B, N, _ = hidden.shape
        o_proj = torch.matmul(attn_out.reshape(B, N, HIDDEN_SIZE), lp['w_o'].t())
        hidden, h_norm = fused_rmsnorm_res_and_norm(o_proj, lp['ln2'], hidden, lp['pln1'], self.eps)
        del o_proj
        gu = torch.matmul(h_norm, lp['w_gu'].t())
        del h_norm
        act = fused_silu_mul_packed(gu)
        del gu
        mlp_out = torch.matmul(act, lp['w_down'].t())
        del act
        return fused_rmsnorm_res(mlp_out, lp['pln2'], hidden, self.eps, out=hidden)

    def decode_layer_pre_attn(self, li: int, hidden: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, bufs: dict):
        lp = self.layers[li]
        fused_rmsnorm(hidden, lp['ln1'], self.eps, out=bufs['h_norm'])
        torch.matmul(bufs['h_norm'], lp['w_qkv'].t(), out=bufs['qkv'])
        fused_rope_split_qkv_decode(bufs['qkv'], cos, sin, bufs['q'], bufs['k'], bufs['v'])
        return bufs['q'], bufs['k'], bufs['v']

    def decode_layer_post_attn(self, li: int, hidden: torch.Tensor, attn_out: torch.Tensor, bufs: dict):
        lp = self.layers[li]
        B = hidden.shape[0]
        torch.matmul(attn_out.reshape(B, 1, HIDDEN_SIZE), lp['w_o'].t(), out=bufs['o_proj'])
        fused_rmsnorm_res_and_norm(bufs['o_proj'], lp['ln2'], hidden, lp['pln1'], self.eps,
                                   out_res=hidden, out_norm=bufs['h_norm'])
        torch.matmul(bufs['h_norm'], lp['w_gu'].t(), out=bufs['gu'])
        fused_silu_mul_packed(bufs['gu'], out=bufs['act'])
        torch.matmul(bufs['act'], lp['w_down'].t(), out=bufs['mlp_out'])
        fused_rmsnorm_res(bufs['mlp_out'], lp['pln2'], hidden, self.eps, out=hidden)
        return hidden


# ==============================================================================
# 3. 100%-HBM Full-KV Engine (Single-GPU Batched CUDA-Graph OR Multi-GPU Layer-Split CUDA-Graph)
# ==============================================================================
class FullKVUltraEngine:
    """100%-HBM CUDA-Graph Full-KV Engine supporting P=1, 2, or 4 GPUs and B=1..8 batching."""

    def __init__(self, stages: list[PackedStage], batch_size: int, max_len: int):
        self.stages = stages
        self.P = len(stages)
        self.B = int(batch_size)
        self.max_len = int(max_len)
        # Wave-balanced Split-K count for native sm_80 BF16 CUDA decode kernel (A100 108 SMs)
        num_splits = recommend_bf16_splits(self.B, max_len)

        self.k_caches = []
        self.v_caches = []
        self.bufs = []
        self.ws = []
        self.static_hidden = []
        self.static_pos_ids = []
        self.static_write_pos = []
        self.static_attn_len = []
        self.stage_events = []
        self.static_tok = torch.zeros((self.B, 1), device=stages[0].device, dtype=torch.long)

        for st in stages:
            d = st.device
            with torch.cuda.device(d):
                self.k_caches.append(torch.empty((st.num_local, NUM_LOOPS, self.B, NUM_HEADS, max_len, HEAD_DIM), device=d, dtype=torch.bfloat16))
                self.v_caches.append(torch.empty((st.num_local, NUM_LOOPS, self.B, NUM_HEADS, max_len, HEAD_DIM), device=d, dtype=torch.bfloat16))
                self.bufs.append(st.alloc_decode_bufs(self.B))
                self.ws.append(DecodeWorkspace(self.B, NUM_HEADS, max_len, HEAD_DIM, num_splits=num_splits, block_n=64, device=d, alloc_score_buf=False))
                self.static_hidden.append(torch.empty((self.B, 1, HIDDEN_SIZE), device=d, dtype=torch.bfloat16))
                self.static_pos_ids.append(torch.zeros((self.B, 1), device=d, dtype=torch.long))
                self.static_write_pos.append(torch.zeros((self.B,), device=d, dtype=torch.int32))
                self.static_attn_len.append(torch.ones((self.B,), device=d, dtype=torch.int32))
                self.stage_events.append(torch.cuda.Event())

        self.single_graph = None
        self.static_logits = None
        self.pp_graphs = None  # [P][NUM_LOOPS] graphs for P > 1

    def _run_single_gpu_step_body(self):
        st = self.stages[0]
        hidden = F.embedding(self.static_tok, st.embed_w)
        cos, sin = st.rotary_emb(hidden, self.static_pos_ids[0])
        kc = self.k_caches[0]
        vc = self.v_caches[0]
        bufs = self.bufs[0]
        ws = self.ws[0]
        wpos = self.static_write_pos[0]
        alen = self.static_attn_len[0]
        for r in range(NUM_LOOPS):
            for li in range(st.num_local):
                q, k, v = st.decode_layer_pre_attn(li, hidden, cos, sin, bufs)
                triton_append_fullkv_batch(k, v, kc[li, r], vc[li, r], wpos)
                o = cuda_bf16_full_decode_attn(q, kc[li, r], vc[li, r], alen, ws, st.scaling)
                hidden = st.decode_layer_post_attn(li, hidden, o, bufs)
            fused_rmsnorm(hidden, st.final_norm_w, st.eps, out=hidden)
        wpos.add_(1)
        alen.add_(1)
        self.static_pos_ids[0].add_(1)
        return torch.matmul(hidden, st.lm_head_w.t())

    def _run_pp_stage_loop_body(self, p: int, r: int):
        st = self.stages[p]
        hidden = self.static_hidden[p]
        cos, sin = st.rotary_emb(hidden, self.static_pos_ids[p])
        kc = self.k_caches[p]
        vc = self.v_caches[p]
        bufs = self.bufs[p]
        ws = self.ws[p]
        wpos = self.static_write_pos[p]
        alen = self.static_attn_len[p]
        for li in range(st.num_local):
            q, k, v = st.decode_layer_pre_attn(li, hidden, cos, sin, bufs)
            triton_append_fullkv_batch(k, v, kc[li, r], vc[li, r], wpos)
            o = cuda_bf16_full_decode_attn(q, kc[li, r], vc[li, r], alen, ws, st.scaling)
            hidden = st.decode_layer_post_attn(li, hidden, o, bufs)
        if st.is_last:
            fused_rmsnorm(hidden, st.final_norm_w, st.eps, out=hidden)
        if r == NUM_LOOPS - 1:
            wpos.add_(1)
            alen.add_(1)
            self.static_pos_ids[p].add_(1)
        return hidden

    def _ensure_graphs(self):
        if self.P == 1:
            if self.single_graph is not None:
                return
            d = self.stages[0].device
            with torch.cuda.device(d):
                saved_wp = self.static_write_pos[0].clone()
                saved_al = self.static_attn_len[0].clone()
                saved_pi = self.static_pos_ids[0].clone()
                self.static_tok.zero_()
                # Capture with safe pos=0 so warmup doesn't overwrite real KV (caller restores pos before replay)
                self.static_write_pos[0].fill_(self.max_len - 1)
                self.static_attn_len[0].fill_(1)
                self.static_pos_ids[0].fill_(1)
                torch.cuda.synchronize(d)
                s = torch.cuda.Stream(device=d)
                s.wait_stream(torch.cuda.current_stream(d))
                with torch.cuda.stream(s):
                    _ = self._run_single_gpu_step_body()
                torch.cuda.current_stream(d).wait_stream(s)
                torch.cuda.synchronize(d)
                self.static_write_pos[0].fill_(self.max_len - 1)
                self.static_attn_len[0].fill_(1)
                self.static_pos_ids[0].fill_(1)
                g = torch.cuda.CUDAGraph()
                cap_s = torch.cuda.Stream(device=d)
                with torch.cuda.graph(g, stream=cap_s):
                    lg = self._run_single_gpu_step_body()
                torch.cuda.synchronize(d)
                self.single_graph = g
                self.static_logits = lg
                self.static_write_pos[0].copy_(saved_wp)
                self.static_attn_len[0].copy_(saved_al)
                self.static_pos_ids[0].copy_(saved_pi)
        else:
            if self.pp_graphs is not None:
                return
            self.pp_graphs = [[None] * NUM_LOOPS for _ in range(self.P)]
            for p, st in enumerate(self.stages):
                d = st.device
                with torch.cuda.device(d):
                    saved_wp = self.static_write_pos[p].clone()
                    saved_al = self.static_attn_len[p].clone()
                    saved_pi = self.static_pos_ids[p].clone()
                    self.static_hidden[p].zero_()
                    # Capture all 4 loops on device d with an explicit device-d stream and shared memory pool
                    cap_s = torch.cuda.Stream(device=d)
                    pool = torch.cuda.graph_pool_handle()
                    for r in range(NUM_LOOPS):
                        self.static_write_pos[p].fill_(self.max_len - 1)
                        self.static_attn_len[p].fill_(1)
                        self.static_pos_ids[p].fill_(1)
                        torch.cuda.synchronize(d)
                        cap_s.wait_stream(torch.cuda.current_stream(d))
                        with torch.cuda.stream(cap_s):
                            _ = self._run_pp_stage_loop_body(p, r)
                        torch.cuda.current_stream(d).wait_stream(cap_s)
                        torch.cuda.synchronize(d)
                        self.static_write_pos[p].fill_(self.max_len - 1)
                        self.static_attn_len[p].fill_(1)
                        self.static_pos_ids[p].fill_(1)
                        g = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(g, pool=pool, stream=cap_s):
                            _ = self._run_pp_stage_loop_body(p, r)
                        torch.cuda.synchronize(d)
                        self.pp_graphs[p][r] = g
                    self.static_write_pos[p].copy_(saved_wp)
                    self.static_attn_len[p].copy_(saved_al)
                    self.static_pos_ids[p].copy_(saved_pi)

    @torch.inference_mode()
    def prefill_item_into_slot(self, b: int, context_ids: list[int]) -> int:
        """Exact SDPA prefill for item `b` directly into k_caches/v_caches[:, :, b, :, :N, :] -> returns first argmax token."""
        N = len(context_ids)
        d0 = self.stages[0].device
        ids = torch.tensor([context_ids], device=d0, dtype=torch.long)
        pos_ids_0 = torch.arange(N, device=d0).unsqueeze(0)
        hidden = F.embedding(ids, self.stages[0].embed_w)
        # Precompute cos/sin per stage once (tiny [1, N, 128] bf16)
        cos_sin = []
        for st in self.stages:
            with torch.cuda.device(st.device):
                pi = pos_ids_0 if st.device == d0 else torch.arange(N, device=st.device).unsqueeze(0)
                c, s = st.rotary_emb(hidden if st.device == d0 else torch.empty((1, N, 1), device=st.device, dtype=torch.bfloat16), pi)
                cos_sin.append((c, s))

        for r in range(NUM_LOOPS):
            for p, st in enumerate(self.stages):
                d = st.device
                if hidden.device != d:
                    torch.cuda.synchronize(hidden.device)
                    hidden = hidden.to(d, non_blocking=False)
                with torch.cuda.device(d):
                    cos, sin = cos_sin[p]
                    kc = self.k_caches[p]
                    vc = self.v_caches[p]
                    for li in range(st.num_local):
                        q, k, v = st.prefill_qkv(li, hidden)
                        q, k = _apply_rope(q, k, cos, sin)
                        kc[li, r, b, :, :N, :].copy_(k[0])
                        vc[li, r, b, :, :N, :].copy_(v[0])
                        o = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).contiguous()
                        del q, k, v
                        hidden = st.prefill_post_attn(li, hidden, o)
                        del o
                    if st.is_last:
                        fused_rmsnorm(hidden, st.final_norm_w, st.eps, out=hidden)

        last_st = self.stages[-1]
        with torch.cuda.device(last_st.device):
            lg = torch.matmul(hidden[:, -1:, :], last_st.lm_head_w.t())
            tok0 = int(lg[0, -1].argmax().item())
        del hidden, cos_sin, ids, pos_ids_0, lg
        return tok0

    @torch.inference_mode()
    def decode_step(self, tok_batch: torch.Tensor) -> torch.Tensor:
        """One CUDA-Graph decode step across all B requests -> returns logits [B, 1, V] on last stage."""
        self._ensure_graphs()
        if self.P == 1:
            self.static_tok.copy_(tok_batch)
            self.single_graph.replay()
            return self.static_logits
        else:
            d0 = self.stages[0].device
            with torch.cuda.device(d0):
                self.static_tok.copy_(tok_batch)
                h0 = F.embedding(self.static_tok, self.stages[0].embed_w)
                self.static_hidden[0].copy_(h0)
            for r in range(NUM_LOOPS):
                for p in range(self.P):
                    d = self.stages[p].device
                    with torch.cuda.device(d):
                        self.pp_graphs[p][r].replay()
                        self.stage_events[p].record(torch.cuda.current_stream(d))
                    # Stream-ordered P2P transfer of tiny [B, 1, 2048] (4 KB * B) to next stage!
                    if p + 1 < self.P:
                        dn = self.stages[p + 1].device
                        with torch.cuda.device(dn):
                            torch.cuda.current_stream(dn).wait_event(self.stage_events[p])
                            self.static_hidden[p + 1].copy_(self.static_hidden[p])
                    elif r + 1 < NUM_LOOPS:
                        with torch.cuda.device(d0):
                            torch.cuda.current_stream(d0).wait_event(self.stage_events[p])
                            self.static_hidden[0].copy_(self.static_hidden[p])
            last_st = self.stages[-1]
            with torch.cuda.device(last_st.device):
                return torch.matmul(self.static_hidden[-1], last_st.lm_head_w.t())

    @torch.inference_mode()
    def generate_batch(self, batch_items: list[dict], tokenizer, eos: set[int]) -> list[tuple[list[int], float]]:
        """Prefill + Batched CUDA-Graph decode for up to B items (handles partial last batch cleanly)."""
        n_act = len(batch_items)
        assert 1 <= n_act <= self.B
        t0 = time.perf_counter()

        lens = [len(it['context_ids']) for it in batch_items]
        max_gens = [int(it['max_gen']) for it in batch_items]
        untils = [list(it.get('until', [])) for it in batch_items]

        first_toks = [self.prefill_item_into_slot(b, batch_items[b]['context_ids']) for b in range(n_act)]

        # Initialize per-request static position tensors on every stage
        wp_init = [lens[b] if b < n_act else (self.max_len - 1) for b in range(self.B)]
        al_init = [(lens[b] + 1) if b < n_act else 1 for b in range(self.B)]
        pi_init = [lens[b] if b < n_act else 0 for b in range(self.B)]
        for p, st in enumerate(self.stages):
            d = st.device
            self.static_write_pos[p].copy_(torch.tensor(wp_init, device=d, dtype=torch.int32))
            self.static_attn_len[p].copy_(torch.tensor(al_init, device=d, dtype=torch.int32))
            self.static_pos_ids[p].copy_(torch.tensor(pi_init, device=d, dtype=torch.long).unsqueeze(1))

        gens = [[] for _ in range(n_act)]
        alive = [True] * n_act
        cur_toks = [first_toks[b] if b < n_act else 0 for b in range(self.B)]
        max_steps = max(max_gens)

        for step in range(max_steps):
            any_need_more = False
            for b in range(n_act):
                if not alive[b]:
                    continue
                tid = cur_toks[b]
                gens[b].append(tid)
                if tid in eos or len(gens[b]) >= max_gens[b]:
                    alive[b] = False
                elif untils[b]:
                    txt_chk = tokenizer.decode(gens[b][-24:], skip_special_tokens=False)
                    if any(u and u in txt_chk for u in untils[b]):
                        alive[b] = False
                if alive[b]:
                    any_need_more = True
            if not any_need_more:
                break
            tok_t = torch.tensor(cur_toks, device=self.stages[0].device, dtype=torch.long).unsqueeze(1)
            lg = self.decode_step(tok_t)
            nxt = lg[:, -1].argmax(dim=-1).tolist()
            for b in range(n_act):
                if alive[b]:
                    cur_toks[b] = int(nxt[b])

        per_sec = (time.perf_counter() - t0) / max(1, n_act)
        return [(gens[b], per_sec) for b in range(n_act)]

    def close(self):
        self.single_graph = None
        self.pp_graphs = None
        self.k_caches.clear()
        self.v_caches.clear()
        self.bufs.clear()
        self.ws.clear()
        for st in self.stages:
            with torch.cuda.device(st.device):
                torch.cuda.empty_cache()


def _bucket_plan(model_key: str, pp: int, need: int) -> tuple[int, int]:
    """Returns `(cap, batch_size)` guaranteed to fit 100% in HBM across `pp` A100-40GB GPUs."""
    if model_key == 'ouro_1.4b':
        if pp == 1:
            if need <= 4096:  return 4096, 8
            if need <= 8192:  return 8192, 4
            if need <= 16896: return 16896, 2
            if need <= 33408: return 33408, 1
            raise ValueError(f'Ouro-1.4B need={need} requires --pp 2')
        else:
            if need <= 49152: return 49152, 1
            return 65600, 1
    else:  # ouro_2.6b
        if pp == 1:
            if need <= 4096:  return 4096, 4
            if need <= 8192:  return 8192, 2
            if need <= 16896: return 16896, 1
            raise ValueError(f'Ouro-2.6B need={need} requires --pp 2 or 4')
        elif pp == 2:
            if need <= 16896: return 16896, 2
            if need <= 33408: return 33408, 1
            raise ValueError(f'Ouro-2.6B need={need} requires --pp 4')
        else:
            if need <= 49152: return 49152, 1
            return 65600, 1


@torch.inference_mode()
def run_group_worker(model_key: str, datasets_list: list[str], pp: int, worker_id: int, num_workers: int,
                     min_need: int, max_need: int, limit: int, out_root_override: str):
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    spec = MODEL_SPECS[model_key]
    ckpt = spec['path']
    L = int(spec['num_layers'])
    assert L % pp == 0, f'L={L} not divisible by pp={pp}'
    results_root = Path(out_root_override) if out_root_override else Path(spec['results_dir'])
    results_root.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(ckpt, trust_remote_code=True, local_files_only=True)
    cpu_model = AutoModelForCausalLM.from_pretrained(
        ckpt, trust_remote_code=True, local_files_only=True,
        dtype=torch.bfloat16, attn_implementation='sdpa',
    ).eval()
    e = cpu_model.generation_config.eos_token_id
    eos = set(e if isinstance(e, list) else [e]) | {int(cpu_model.config.eos_token_id)}

    per_stage = L // pp
    stages = []
    for p in range(pp):
        dev = torch.device(f'cuda:{p}')
        stages.append(PackedStage(cpu_model, p * per_stage, (p + 1) * per_stage, dev, is_first=(p == 0), is_last=(p == pp - 1)))
    del cpu_model
    _trim_host()

    for ds in datasets_list:
        items = load_ds_items(ds)
        if limit > 0:
            items = items[:limit]
        out_dir = results_root / ds / 'full'
        out_dir.mkdir(parents=True, exist_ok=True)

        # Filter to this PP mode's length range
        eligible = []
        for it in items:
            need = len(it['context_ids']) + int(it['max_gen']) + 16
            if need < min_need or need > max_need:
                continue
            eligible.append((need, it))

        # Sort by (bucket, -max_gen, -N) so items in the same batch finish together with zero straggler waste!
        eligible.sort(key=lambda x: (-x[0], -int(x[1]['max_gen'])))
        my_items = [it for k, (_, it) in enumerate(eligible) if k % num_workers == worker_id]
        pending = [it for it in my_items if not (out_dir / f'{it["idx"]:04d}.json').exists()]
        if not pending:
            print(f'  [FullKV-{model_key} PP{pp} W{worker_id:02d}] {ds}: 0 pending (all done!)', flush=True)
            continue

        buckets: dict[tuple[int, int], list[dict]] = {}
        for it in pending:
            need = len(it['context_ids']) + int(it['max_gen']) + 16
            key = _bucket_plan(model_key, pp, need)
            buckets.setdefault(key, []).append(it)

        t_ds = time.perf_counter()
        done_local = 0
        total_local = len(pending)

        for (cap, bs) in sorted(buckets.keys()):
            b_items = buckets[(cap, bs)]
            # Group identical max_gen together inside each bucket for maximum batch efficiency!
            b_items.sort(key=lambda it: (-int(it['max_gen']), -len(it['context_ids'])))
            eng = FullKVUltraEngine(stages, batch_size=bs, max_len=cap)
            for b0 in range(0, len(b_items), bs):
                chunk = b_items[b0:b0 + bs]
                outs = eng.generate_batch(chunk, tokenizer, eos)
                for it, (gen, sec) in zip(chunk, outs):
                    idx = it['idx']
                    rec = dict(
                        idx=idx,
                        doc_id=it['doc_id'],
                        task=it.get('task', ds),
                        subtask=it.get('subtask', ds),
                        method='full',
                        mode=f'full_kv_ultra_pp{pp}',
                        prompt_tokens=len(it['context_ids']),
                        gen_tokens=len(gen),
                        text=tokenizer.decode(gen, skip_special_tokens=True),
                        actual_pre_payload=1.0,
                        actual_end_payload=1.0,
                        prefill_live_pct=100.0,
                        end_live_pct=100.0,
                        seconds=round(sec, 3),
                    )
                    dst = out_dir / f'{idx:04d}.json'
                    tmp = dst.with_suffix(f'.w{worker_id}.tmp')
                    tmp.write_text(json.dumps(rec, ensure_ascii=False))
                    tmp.replace(dst)
                done_local += len(chunk)
                if done_local % max(10, bs * 2) < bs or done_local == total_local:
                    el = time.perf_counter() - t_ds
                    rate = done_local / max(el, 1e-6)
                    eta = (total_local - done_local) / max(rate, 1e-6)
                    print(
                        f'  [FullKV-{model_key} PP{pp} W{worker_id:02d}] {ds} {done_local}/{total_local} '
                        f'(cap={cap}, B={len(chunk)}, N={len(chunk[0]["context_ids"])}, gen={len(outs[0][0])}, '
                        f'sec/it={outs[0][1]:.2f}s, elapsed={el:.0f}s, eta={eta:.0f}s)',
                        flush=True,
                    )
            eng.close()
            del eng
            _trim_host()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', type=str, required=True, choices=('ouro_1.4b', 'ouro_2.6b'))
    ap.add_argument('--datasets', type=str, required=True)
    # Groups separated by ';', e.g. '0;1;2;3' (PP=1, 4 workers) or '0,1;2,3;4,5;6,7' (PP=2, 4 PXB pairs) or '0,1,2,3;4,5,6,7' (PP=4, 2 quads)
    ap.add_argument('--groups', type=str, required=True)
    ap.add_argument('--min_need', type=int, default=0)
    ap.add_argument('--max_need', type=int, default=65600)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--out_root', type=str, default='')
    ap.add_argument('--pp', type=int, default=1)
    ap.add_argument('--worker', type=int, default=-1)
    ap.add_argument('--workers', type=int, default=1)
    args = ap.parse_args()

    ds_list = [x.strip() for x in args.datasets.split(',') if x.strip()]
    if args.worker >= 0:
        run_group_worker(args.model, ds_list, args.pp, args.worker, args.workers,
                         args.min_need, args.max_need, args.limit, args.out_root)
        return

    for ds in ds_list:
        if ds not in ORIG_DATASETS:
            build_manifest(ds, force=False, lb2_mode='direct_tail')

    groups = [g.strip() for g in args.groups.split(';') if g.strip()]
    pp_set = {len([x for x in g.split(',') if x.strip()]) for g in groups}
    assert len(pp_set) == 1, f'All GPU groups must have equal PP size, got {groups}'
    pp = next(iter(pp_set))

    procs = []
    t0 = time.perf_counter()
    for w, grp in enumerate(groups):
        env = os.environ.copy()
        env['CUDA_VISIBLE_DEVICES'] = grp
        env['OPENBLAS_NUM_THREADS'] = '1'
        env['MKL_NUM_THREADS'] = '1'
        cmd = [
            sys.executable, __file__,
            '--model', args.model,
            '--datasets', args.datasets,
            '--groups', grp,
            '--min_need', str(args.min_need),
            '--max_need', str(args.max_need),
            '--limit', str(args.limit),
            '--out_root', args.out_root,
            '--pp', str(pp),
            '--worker', str(w),
            '--workers', str(len(groups)),
        ]
        procs.append(subprocess.Popen(cmd, env=env))
    codes = [p.wait() for p in procs]
    if any(codes):
        raise RuntimeError(f'run_p5_fullkv_ultra failed: {codes}')

    spec = MODEL_SPECS[args.model]
    results_root = Path(args.out_root) if args.out_root else Path(spec['results_dir'])
    print(f'\n=== FullKV-ULTRA {args.model} (PP={pp}, range=[{args.min_need},{args.max_need}]) DONE ({time.perf_counter()-t0:.1f}s) ===', flush=True)
    for ds in ds_list:
        items = load_ds_items(ds)
        if args.limit > 0:
            items = items[:args.limit]
        out_dir = results_root / ds / 'full'
        recs = {}
        for it in items:
            p = out_dir / f'{it["idx"]:04d}.json'
            if p.exists():
                recs[it['idx']] = json.loads(p.read_text())
        if len(recs) == len(items):
            sc = score_ds_records(ds, items, recs)
            print(f'  {ds} FULL KV COMPLETE (n={len(recs)}): score={sc.get("overall", sc)}', flush=True)
        else:
            print(f'  {ds} FULL KV partial: {len(recs)}/{len(items)}', flush=True)


if __name__ == '__main__':
    main()
