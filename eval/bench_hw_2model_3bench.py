"""Multi-Model (Ouro-1.4B & Ouro-2.6B) x 3 Long-Context Benchmarks (RULER, LongBench-v1, LongBench-v2)
Hardware Serving Benchmark on Single A100-SXM4-40GB.

Produces exact LoopCache Fig. 8-style serving results across 2 Looped Transformers,
3 long-context benchmarks, and 5 context lengths (4K, 8K, 16K, 32K, 64K):
  - Decoding Throughput (tok/s & speedup vs Full KV)
  - Maximum Concurrent Batch Size (B_max)

100% physically faithful, apples-to-apples CUDA-Graph serving engines generalized to
L = packed.num_layers (L=24 for Ouro-1.4B, L=48 for Ouro-2.6B):
  1. `full_kv`     : Native sm_80 BF16 Split-K CUDA Flash-Decoding (100% KV)
  2. `fts_50`      : Static 2-loop cross-loop reuse (50% BF16 KV)
  3. `loopkv_m`    : Calibrated DP plan (`loopkv_ouro_plan.json` for 1.4B, `loopkv_ouro_2.6b_plan.json` for 2.6B)
                     + Split-K Fused Triton INT4/INT2 Dynamic-V-Precision Decode
  4. `flashloop`   : 4-bit KIVI (g=64) + Sparse Cross-Loop Deltas (L2=25%, L3=10%) + Split-K Triton Decode
  5. `prismkv_75`  : Frozen PrismKV 4.0x (75.0% compression, Pure BF16) with REAL per-(model, benchmark, N) routing
  6. `prismkv_825` : Frozen PrismKV 5.7x (82.5% compression, Pure BF16) with REAL per-(model, benchmark, N) routing
  7. `prismkv_875` : Frozen PrismKV 8.0x (87.5% compression, Pure BF16) with REAL per-(model, benchmark, N) routing
"""
import argparse
import gc
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

EVAL_ROOT = Path('/home/manager/A_liyanmin/Project/Loop transformer/ouro_attention_pruning_40_source/experiments/a2kv_sys/paper_eval')
SYS_DIR = EVAL_ROOT.parent
sys.path.insert(0, str(SYS_DIR))
sys.path.insert(0, str(EVAL_ROOT))

from a2kv_backbone import (
    HEAD_DIM,
    HIDDEN_SIZE,
    NUM_HEADS,
    NUM_LOOPS,
    PackedOuroBackbone,
    fused_rmsnorm,
)
from a2kv_bf16_cuda_ops import (
    cuda_bf16_append_direct,
    cuda_bf16_full_decode_attn,
    recommend_bf16_splits,
)
from a2kv_centroid_ops import build_anchored_head_routes_cpu_omp
from a2kv_engine import _apply_rope
from a2kv_head_cuda_ops import cuda_bf16_head_append_route, cuda_bf16_head_decode_attn
from a2kv_kernels import DecodeWorkspace
from a2kv_v4_k0_ops import VEC_BYTES
from bench_hw_systems_ouro import (
    FL_GROUP,
    FL_RESID,
    _fl_kivi4_loop0_splitk_kernel,
    _fl_kivi4_loop1_pv_splitk_kernel,
    _fl_kivi4_loop1_qk_splitk_kernel,
    _fl_kivi4_sel_v1_kernel,
    _fl_kivi4_sparse_delta_kernel,
    _fl_merge_online_splits_kernel,
    _loopkv_merge_splits_kernel,
    _loopkv_pv_splitk_kernel,
    _loopkv_qk_splitk_kernel,
    _post_projected_mlp,
)
from datasets import MODEL_DIR, load_dataset as load_orig_dataset
from extended_datasets import load_extended_dataset
from loopkv_codec import GROUP_SIZE, OPT_INT2, OPT_INT4, OPT_SHARE, PAGE_SIZE, SINK_TOKENS, V_TAU, WINDOW_TOKENS
from prismkv_gpu_solver import (
    PrismKVGPUSolverWorkspace,
    build_weights_and_evict_gpu,
    cuda_compute_6pair_abs_layer_bf16,
    cuda_obs_stats_bf16,
    cuda_select_anchors_v4j,
    cuda_solve_v4_joint_k0,
)
from profile_loopkv_multi import MODEL_REGISTRY
from run_p5_8x_ultra import FROZEN_V4_KW, PinnedSpillPool

_POPCOUNT_LUT = np.array([bin(i).count('1') for i in range(16)], dtype=np.int64)

MODEL_CONFIGS = {
    'ouro_1.4b': dict(
        path=str(MODEL_DIR),
        loopkv_plan=str(EVAL_ROOT / 'data_cache' / 'loopkv_ouro_plan.json'),
    ),
    'ouro_2.6b': dict(
        path=str(MODEL_REGISTRY['ouro_2.6b']['path']),
        loopkv_plan=str(EVAL_ROOT / 'data_cache' / 'loopkv_ouro_2.6b_plan.json'),
    ),
}

PRISMKV_TIERS = {
    'prismkv_75':  0.250,
    'prismkv_825': 0.175,
    'prismkv_875': 0.125,
}


def stamp() -> float:
    torch.cuda.synchronize()
    return time.perf_counter()


def cleanup():
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()


# ==============================================================================
# 1. Multi-Layer (L = packed.num_layers) Physically-Faithful Serving Engines
# ==============================================================================
class FullKVMultiLayerEngine:
    """Full BF16 KV CUDA-Graph Serving Engine for arbitrary L (24L Ouro-1.4B / 48L Ouro-2.6B)."""

    def __init__(self, packed: PackedOuroBackbone, batch_size: int, N: int, decode_steps: int):
        self.packed = packed
        self.L = int(packed.num_layers)
        self.R = int(packed.num_loops)
        self.B = int(batch_size)
        self.N = int(N)
        self.max_len = int(N + decode_steps + 2)
        self.device = packed.lm_head_w.device

        self.k_cache = [
            torch.empty((self.B, NUM_HEADS, self.max_len, HEAD_DIM), device=self.device, dtype=torch.bfloat16)
            for _ in range(self.L * self.R)
        ]
        self.v_cache = [
            torch.empty((self.B, NUM_HEADS, self.max_len, HEAD_DIM), device=self.device, dtype=torch.bfloat16)
            for _ in range(self.L * self.R)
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
        return self.B * self.L * self.R * 2 * NUM_HEADS * HEAD_DIM * 2 * self.seq_len

    def meta_bytes(self) -> int:
        return 0

    def _decode_body(self):
        hidden = self.packed.embed_tokens(self.static_tok).clone()
        cos, sin = self.packed.rotary_emb(hidden, self.static_pos_ids)
        for r in range(self.R):
            for l in range(self.L):
                idx = r * self.L + l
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


class FTSMultiLayerEngine:
    """Static 2-Loop Reuse (FTS 50%) CUDA-Graph Engine for arbitrary L (24L / 48L)."""

    def __init__(self, packed: PackedOuroBackbone, batch_size: int, N: int, decode_steps: int, stored_loops: int = 2):
        self.packed = packed
        self.L = int(packed.num_layers)
        self.R = int(packed.num_loops)
        self.R_stored = int(stored_loops)
        self.B = int(batch_size)
        self.N = int(N)
        self.max_len = int(N + decode_steps + 2)
        self.device = packed.lm_head_w.device

        self.k_cache = [
            torch.empty((self.B, NUM_HEADS, self.max_len, HEAD_DIM), device=self.device, dtype=torch.bfloat16)
            for _ in range(self.L * self.R_stored)
        ]
        self.v_cache = [
            torch.empty((self.B, NUM_HEADS, self.max_len, HEAD_DIM), device=self.device, dtype=torch.bfloat16)
            for _ in range(self.L * self.R_stored)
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
        return self.B * self.L * self.R_stored * 2 * NUM_HEADS * HEAD_DIM * 2 * self.seq_len

    def meta_bytes(self) -> int:
        return 0

    def _decode_body(self):
        hidden = self.packed.embed_tokens(self.static_tok).clone()
        cos, sin = self.packed.rotary_emb(hidden, self.static_pos_ids)
        for r in range(self.R):
            sr = r if r < self.R_stored else (self.R_stored - 1)
            for l in range(self.L):
                idx = sr * self.L + l
                q, k, v = self.packed.decode_layer_pre_attn(l, hidden, cos, sin, self.bufs)
                if r < self.R_stored:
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


class LoopKVMultiLayerEngine:
    """Physically-faithful Packed INT4/INT2 + SHARE + Dynamic V-Precision CUDA-Graph Engine for arbitrary L."""

    def __init__(self, packed: PackedOuroBackbone, plan_info: dict, batch_size: int, N: int, decode_steps: int):
        self.packed = packed
        self.B = int(batch_size)
        self.N = int(N)
        self.L = int(packed.num_layers)
        self.device = packed.lm_head_w.device
        self.plan_int = plan_info['plan_int']
        assert len(self.plan_int) == NUM_LOOPS and len(self.plan_int[0]) == self.L, (
            f'Plan mismatch: got {len(self.plan_int)}x{len(self.plan_int[0])}, expected {NUM_LOOPS}x{self.L}'
        )
        self.v_tau_log = float(V_TAU) * math.log(2.0)

        self.EX_CAP = SINK_TOKENS + WINDOW_TOKENS + PAGE_SIZE  # 320
        self.EX_STRIDE = self.EX_CAP + 1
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


class FlashLoopMultiLayerEngine:
    """Physically-faithful 4-bit KIVI + Sparse Cross-Loop Delta CUDA-Graph Engine for arbitrary L."""

    def __init__(self, packed: PackedOuroBackbone, batch_size: int, N: int, decode_steps: int):
        self.packed = packed
        self.B = int(batch_size)
        self.N = int(N)
        self.L = int(packed.num_layers)
        self.device = packed.lm_head_w.device

        ng_dense = max(1, (N - FL_RESID) // FL_GROUP)
        self.ng_dense = ng_dense
        self.max_g_dense = ng_dense + (decode_steps // FL_GROUP) + 2
        self.ng_l2 = max(1, int(math.ceil(ng_dense * 0.25)))
        self.max_g_l2 = self.ng_l2 + max(1, decode_steps // FL_GROUP) + 1
        self.ng_l3 = max(1, int(math.ceil(ng_dense * 0.10)))
        self.max_g_l3 = self.ng_l3 + max(1, decode_steps // FL_GROUP) + 1
        self.res_len = min(FL_RESID, N - ng_dense * FL_GROUP) if N > ng_dense * FL_GROUP else FL_RESID
        self.res_stride = FL_RESID + FL_GROUP + 1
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


class PrismKVMultiLayerServingEngine:
    """Exact steady-state multi-batch CUDA-Graph serving engine for PrismKV (L=24 or L=48).

    Initialized directly from REAL per-(model, benchmark, N) compact routing tables
    `(nls_1, rk_1, rv_1, pk_1, req_vecs)` extracted by the exact Pure-GPU PrismKV v4 solver.
    """

    def __init__(
        self,
        packed: PackedOuroBackbone,
        batch_size: int,
        N: int,
        decode_steps: int,
        budget_ratio: float,
        prof: dict,
        compress_interval: int = 32,
        stats_stride: int = 4,
    ):
        self.packed = packed
        self.L = int(packed.num_layers)
        self.R = int(packed.num_loops)
        self.B = int(batch_size)
        self.N = int(N)
        self.decode_steps = int(decode_steps)
        self.budget_ratio = float(budget_ratio)
        self.compress_interval = int(compress_interval)
        self.stats_stride = int(stats_stride)
        self.device = packed.lm_head_w.device

        req_vecs = int(prof['req_vecs'])
        nls_1 = prof['nls']       # [L, H] int32
        rk_1 = prof['rk']         # [L, 4, H, max_nl] int32
        rv_1 = prof['rv']         # [L, 4, H, max_nl] int32
        pk_1 = prof['pk']         # [L, H, max_nl] fp32
        max_nl = int(prof['max_nl'])

        # Exact OOB-safe steady-state padding window across compaction cycles (identical to HeadA2KVv4ServingEngine)
        n_cyc = max(1, int(decode_steps) // max(1, int(compress_interval)))
        live_frac_ub = min(1.0, float(prof['avg_live_pct']) / 100.0 + 0.05)
        steady_pad = min(
            int(decode_steps),
            int(compress_interval) + n_cyc * max(1, int(math.ceil(compress_interval * live_frac_ub))) + 6,
        )

        vecs_per_tok_full = self.L * self.R * NUM_HEADS * 2
        staging_vecs = self.B * vecs_per_tok_full * (self.compress_interval + 2)
        total_slab_vecs = self.B * req_vecs + staging_vecs

        self._kv_vec_slab = torch.empty((total_slab_vecs, HEAD_DIM), device=self.device, dtype=torch.bfloat16)
        self.resident_vecs_total = self.B * req_vecs
        self._kv_vec_slab[:self.resident_vecs_total].normal_(0.0, 0.05)

        self.cap_live = int(max_nl + steady_pad + 4)
        self.route_k = torch.zeros((self.L, self.R, self.B, NUM_HEADS, self.cap_live),
                                   device=self.device, dtype=torch.int32)
        self.route_v = torch.zeros((self.L, self.R, self.B, NUM_HEADS, self.cap_live),
                                   device=self.device, dtype=torch.int32)
        self.live_len_write = torch.zeros((self.L, self.B, NUM_HEADS), device=self.device, dtype=torch.int32)
        self.live_len_attn = torch.zeros((self.L, self.B, NUM_HEADS), device=self.device, dtype=torch.int32)
        self.peak_acc = torch.zeros((self.L, self.B, NUM_HEADS, self.cap_live),
                                    device=self.device, dtype=torch.float32)
        self.step_mass_delta = torch.zeros((self.L, self.R, self.B, NUM_HEADS, self.cap_live),
                                           device=self.device, dtype=torch.float32)

        rk_t = torch.from_numpy(rk_1).to(self.device)
        rv_t = torch.from_numpy(rv_1).to(self.device)
        pk_t = torch.from_numpy(pk_1).to(self.device)
        nls_t = torch.from_numpy(nls_1).to(self.device)
        for b in range(self.B):
            off = b * req_vecs
            if max_nl > 0:
                self.route_k[:, :, b, :, :max_nl].copy_(rk_t + off)
                self.route_v[:, :, b, :, :max_nl].copy_(rv_t + off)
                self.peak_acc[:, b, :, :max_nl].copy_(pk_t)
            self.live_len_write[:, b, :].copy_(nls_t)
            self.live_len_attn[:, b, :].copy_(nls_t + 1)

        num_splits = recommend_bf16_splits(self.B, self.cap_live)
        self.ws = DecodeWorkspace(
            self.B, NUM_HEADS, self.cap_live, HEAD_DIM,
            num_splits=num_splits, device=self.device,
            alloc_score_buf=True, score_bf16=True,
        )
        self.bufs = packed.alloc_decode_buffers(self.B, self.device)

        self.static_tok = torch.ones((self.B, 1), device=self.device, dtype=torch.long)
        self.static_pos_ids = torch.full((self.B, 1), self.N, device=self.device, dtype=torch.long)
        step_k = self.L * self.R * self.B * NUM_HEADS
        self.static_write_k = torch.arange(
            self.resident_vecs_total, self.resident_vecs_total + step_k,
            device=self.device, dtype=torch.int32,
        ).view(self.L, self.R, self.B, NUM_HEADS)
        self.static_write_v = torch.arange(
            self.resident_vecs_total + step_k, self.resident_vecs_total + 2 * step_k,
            device=self.device, dtype=torch.int32,
        ).view(self.L, self.R, self.B, NUM_HEADS)

        self.pos_n = self.N
        self.step_idx = 0
        self.avg_live_pct_val = float(prof['avg_live_pct'])
        self.k_pct_val = float(prof['k_pct'])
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
            for l in range(self.L):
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
# 2. Pure-GPU Real Prompt Prefill + Multi-Tier PrismKV Routing Extractor (24L & 48L!)
# ==============================================================================
@torch.inference_mode()
def extract_real_prismkv_profiles_gpu(
    packed: PackedOuroBackbone,
    input_ids: torch.Tensor,
    tiers: dict[str, float],
    spill_pool: PinnedSpillPool,
    omp_threads: int = 8,
) -> dict[str, dict]:
    """Run 1x REAL Pure-GPU Hybrid-HBM/Async-Spill Prefill + Exact 4-Pass Radix Solver
    for all requested PrismKV tiers (`br`), build compact CPU routing tables, and free ALL GPU scratch!
    """
    cleanup()
    device = packed.lm_head_w.device
    L = int(packed.num_layers)
    H = NUM_HEADS
    B, N = input_ids.shape
    assert B == 1

    t0 = stamp()
    cov_lr = torch.empty((L, NUM_LOOPS, H, N), device=device, dtype=torch.float64)
    cov2_lr = torch.empty((L, NUM_LOOPS, H, N), device=device, dtype=torch.float64)
    peak_lr = torch.empty((L, NUM_LOOPS, H, N), device=device, dtype=torch.float32)

    W_obs = min(512, N)
    obs_start = N - W_obs
    max_c_by_mem = max(128, (134_217_728 // max(1, H * N * 2)) // 128 * 128)
    CHUNK_Q = min(512, W_obs, max_c_by_mem)
    lse_buf = torch.empty((H, CHUNK_Q), device=device, dtype=torch.float32)

    q_age = torch.arange(W_obs - 1, -1, -1, device=device, dtype=torch.float32)
    omega_raw = torch.pow(2.0, -q_age / 64.0) + 0.15
    omega_all = (omega_raw / omega_raw.mean().clamp_min(1e-8)).contiguous()
    omega_pk = torch.pow((omega_raw / omega_raw.max().clamp_min(1e-8)).clamp_min(1e-8), 0.50).contiguous()
    eff_obs_q = float(W_obs)

    free_os, _ = torch.cuda.mem_get_info(device)
    cached_free = max(0, torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device))
    true_free = free_os + cached_free

    layer_kv_bytes = NUM_LOOPS * 2 * H * N * HEAD_DIM * 2
    d6_bytes = L * H * 2 * N * 6 * 4
    weights_tmp_bytes = L * H * N * (4 * 4 * 2 + 4 * 2 + 12)
    act_bytes = max(int(0.8 * (1024 ** 3)), N * 2048 * 2 * 12)
    safety_bytes = int((2.0 if N <= 17000 else 6.0) * (1024 ** 3))

    avail_all_gpu = true_free - (d6_bytes + weights_tmp_bytes + act_bytes + safety_bytes)
    if L * layer_kv_bytes <= avail_all_gpu:
        K_gpu = L
    else:
        avail_hybrid = avail_all_gpu - 2 * layer_kv_bytes
        K_gpu = max(0, min(L - 1, int(avail_hybrid // max(1, layer_kv_bytes))))
    n_spill = L - K_gpu

    pos_ids = torch.arange(N, device=device).unsqueeze(0)
    hidden = packed.embed_tokens(input_ids)
    cos, sin = packed.rotary_emb(hidden, pos_ids)

    loop_kv = [[None] * NUM_LOOPS for _ in range(K_gpu)]
    pin_buf = spill_pool.get(n_spill, N) if n_spill > 0 else None
    compute_stream = torch.cuda.current_stream(device)
    copy_stream = torch.cuda.Stream(device=device)
    inflight_d2h = []
    flat_layer_elems = NUM_LOOPS * H * N * HEAD_DIM

    def _pin_view(sl_idx: int, kind_idx: int) -> torch.Tensor:
        return pin_buf[sl_idx, kind_idx].view(-1)[:flat_layer_elems].view(NUM_LOOPS, H, N, HEAD_DIM)

    for r in range(NUM_LOOPS):
        for l in range(L):
            q, k, v = packed.prefill_qkv(l, hidden)
            q, k = _apply_rope(q, k, cos, sin)

            if l >= K_gpu:
                if len(inflight_d2h) >= 2:
                    old_ev, _, _ = inflight_d2h.pop(0)
                    old_ev.synchronize()
                ev_ready = torch.cuda.Event()
                ev_ready.record(compute_stream)
                k0_ref = k[0].contiguous()
                v0_ref = v[0].contiguous()
                k0_ref.record_stream(copy_stream)
                v0_ref.record_stream(copy_stream)
                sl = l - K_gpu
                pk_dst = _pin_view(sl, 0)[r]
                pv_dst = _pin_view(sl, 1)[r]
                with torch.cuda.stream(copy_stream):
                    copy_stream.wait_event(ev_ready)
                    pk_dst.copy_(k0_ref, non_blocking=True)
                    pv_dst.copy_(v0_ref, non_blocking=True)
                    ev_done = torch.cuda.Event()
                    ev_done.record(copy_stream)
                inflight_d2h.append((ev_done, k0_ref, v0_ref))

            o = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).contiguous()
            q0, k0 = q[0], k[0]
            for qs in range(obs_start, N, CHUNK_Q):
                qe = min(qs + CHUNK_Q, N)
                C = qe - qs
                sc_bf16 = torch.matmul(q0[:, qs:qe, :], k0.transpose(-1, -2)).contiguous()
                cuda_obs_stats_bf16(
                    sc_bf16, lse_buf[:, :C],
                    omega_all[qs - obs_start:qe - obs_start],
                    omega_pk[qs - obs_start:qe - obs_start],
                    cov_lr[l, r], cov2_lr[l, r], peak_lr[l, r],
                    packed.scaling, qs, first_chunk=(qs == obs_start),
                )
            del q
            hidden = packed.prefill_post_attn(l, hidden, o)
            del o
            if l < K_gpu:
                loop_kv[l][r] = (k[0].contiguous(), v[0].contiguous())
            del k, v
        fused_rmsnorm(hidden, packed.final_norm_w, packed.eps, out=hidden)

    del hidden, cos, sin, lse_buf, omega_all, omega_pk
    for ev_done, _, _ in inflight_d2h:
        ev_done.synchronize()
    inflight_d2h.clear()

    # Stage 2: 6-Pair Distances on GPU
    d6 = torch.empty((L, H, 2, N, 6), device=device, dtype=torch.float32)
    norm2_acc = torch.zeros((L, H, 2), device=device, dtype=torch.float64)

    for l in range(K_gpu):
        cuda_compute_6pair_abs_layer_bf16([loop_kv[l][r][0] for r in range(4)], d6[l], norm2_acc[l], kind=0, num_kinds=2)
        cuda_compute_6pair_abs_layer_bf16([loop_kv[l][r][1] for r in range(4)], d6[l], norm2_acc[l], kind=1, num_kinds=2)
        loop_kv[l] = None
    del loop_kv

    if n_spill > 0:
        stage_k = [torch.empty((NUM_LOOPS, H, N, HEAD_DIM), device=device, dtype=torch.bfloat16) for _ in range(2)]
        stage_v = [torch.empty((NUM_LOOPS, H, N, HEAD_DIM), device=device, dtype=torch.bfloat16) for _ in range(2)]
        for _t in stage_k + stage_v:
            _t.record_stream(copy_stream)
        copy_stream.wait_stream(compute_stream)
        ev_h2d = [torch.cuda.Event(), torch.cuda.Event()]
        ev_comp = [torch.cuda.Event(), torch.cuda.Event()]
        with torch.cuda.stream(copy_stream):
            stage_k[0].copy_(_pin_view(0, 0), non_blocking=True)
            stage_v[0].copy_(_pin_view(0, 1), non_blocking=True)
            ev_h2d[0].record(copy_stream)
        for sl in range(n_spill):
            cur = sl & 1
            nxt = cur ^ 1
            if sl + 1 < n_spill:
                with torch.cuda.stream(copy_stream):
                    if sl >= 1:
                        copy_stream.wait_event(ev_comp[nxt])
                    stage_k[nxt].copy_(_pin_view(sl + 1, 0), non_blocking=True)
                    stage_v[nxt].copy_(_pin_view(sl + 1, 1), non_blocking=True)
                    ev_h2d[nxt].record(copy_stream)
            compute_stream.wait_event(ev_h2d[cur])
            l = K_gpu + sl
            cuda_compute_6pair_abs_layer_bf16([stage_k[cur][r] for r in range(4)], d6[l], norm2_acc[l], kind=0, num_kinds=2)
            cuda_compute_6pair_abs_layer_bf16([stage_v[cur][r] for r in range(4)], d6[l], norm2_acc[l], kind=1, num_kinds=2)
            ev_comp[cur].record(compute_stream)
        compute_stream.wait_stream(copy_stream)
        del stage_k, stage_v

    norm2 = (norm2_acc / float(4 * N)).to(torch.float32)
    del norm2_acc

    scale_lhk = torch.empty((L, H, 2), device=device, dtype=torch.float32)
    scale_lhk[:, :, 0] = float(FROZEN_V4_KW['k_scale']) / norm2[:, :, 0].clamp_min(1e-6)
    scale_lhk[:, :, 1] = 1.0 / norm2[:, :, 1].clamp_min(1e-6)
    del norm2

    wK, wV, evict_cost, peak_lh = build_weights_and_evict_gpu(
        cov_lr, cov2_lr, peak_lr, eff_obs_q,
        k_weight_mode=FROZEN_V4_KW['k_weight_mode'],
        peak_beta=FROZEN_V4_KW['peak_beta'],
        peak_pool_k=FROZEN_V4_KW['peak_pool_k'],
        sink_tokens=FROZEN_V4_KW['sink_tokens'],
        evict_c=FROZEN_V4_KW['evict_c'],
        evict_c2=FROZEN_V4_KW['evict_c2'],
        evict_pk_support_gamma=FROZEN_V4_KW['evict_pk_support_gamma'],
        evict_pk_c=FROZEN_V4_KW['evict_pk_c'],
        loop_depth_gamma=FROZEN_V4_KW['loop_depth_gamma'],
    )
    del cov_lr, cov2_lr, peak_lr

    anchor_lhk = cuda_select_anchors_v4j(d6, wK, wV, sink_end=FROZEN_V4_KW['sink_tokens'], restrict_23=False)
    gpu_ws = PrismKVGPUSolverWorkspace(L * H * N, device)

    sink_end = min(N, int(FROZEN_V4_KW['sink_tokens']))
    recent = min(N, max(int(FROZEN_V4_KW['recent_min']), math.ceil(float(FROZEN_V4_KW['recent_frac']) * N)))
    recent_start = N - recent

    d6_np = d6.cpu().numpy()
    anchor_np = anchor_lhk.cpu().numpy()
    peak_np = peak_lh.cpu().numpy()

    profiles = {}
    for tier_name, br in tiers.items():
        total_budget_vecs = int(math.floor(L * NUM_LOOPS * H * 2 * N * float(br)))
        chosen_gpu = cuda_solve_v4_joint_k0(
            d6, scale_lhk, wK, wV, evict_cost, anchor_lhk,
            total_budget_vecs=total_budget_vecs,
            sink_end=sink_end, recent_start=recent_start,
            k_centroid=False, v_centroid=True,
            allow_evict=True, evict_additive=3,
            ws=gpu_ws,
        )
        chosen_np = chosen_gpu.cpu().numpy()
        del chosen_gpu

        req_vecs = int(_POPCOUNT_LUT[chosen_np].sum())
        k_slots = int(_POPCOUNT_LUT[chosen_np[:, :, 0, :]].sum())
        v_slots = int(_POPCOUNT_LUT[chosen_np[:, :, 1, :]].sum())
        k_pct = round(100.0 * k_slots / max(1, k_slots + v_slots), 1)

        dummy_own = np.full((L, H, 2, N, 4), -1, dtype=np.int32)
        cur = 0
        for l in range(L):
            for kind in range(2):
                for r in range(4):
                    sel = (chosen_np[l, :, kind, :] & (1 << r)) != 0
                    hs, ts = np.nonzero(sel)
                    cnt = len(hs)
                    if cnt > 0:
                        dummy_own[l, hs, kind, ts, r] = np.arange(cur, cur + cnt, dtype=np.int32)
                        cur += cnt
        assert cur == req_vecs

        nls_1, rk_1, rv_1, pk_1, max_nl, _ = build_anchored_head_routes_cpu_omp(
            chosen_np, dummy_own, anchor_np, peak_np,
            d6=d6_np, metric_nearest=True, num_threads=omp_threads,
        )
        avg_live_pct = 100.0 * float(nls_1.mean()) / float(max(1, N))
        profiles[tier_name] = dict(
            req_vecs=req_vecs,
            nls=nls_1,
            rk=rk_1,
            rv=rv_1,
            pk=pk_1,
            max_nl=int(max_nl),
            avg_live_pct=round(avg_live_pct, 2),
            k_pct=k_pct,
        )
        del chosen_np, dummy_own

    elapsed_s = stamp() - t0
    del d6, scale_lhk, wK, wV, evict_cost, peak_lh, anchor_lhk, gpu_ws
    del d6_np, anchor_np, peak_np
    cleanup()
    for p in profiles.values():
        p['prefill_s'] = round(elapsed_s, 2)
    return profiles


# ==============================================================================
# 3. Real Benchmark Prompt Selector (RULER, LongBench-v1, LongBench-v2)
# ==============================================================================
def load_real_prompts_for_dataset(dataset: str, contexts: list[int]) -> dict[int, list[int]]:
    """Select representative REAL prompts from the target benchmark for each context length N."""
    out = {}
    if dataset == 'ruler':
        r16 = load_orig_dataset('ruler16k')
        r32 = load_orig_dataset('ruler32k')
        # Pick representative non-trivial real RULER prompts (mix of niah_multikey / vt / niah_single)
        p16 = next((x['context_ids'] for x in r16 if x.get('subtask') == 'niah_multikey_1'), r16[0]['context_ids'])
        p32_a = next((x['context_ids'] for x in r32 if x.get('subtask') == 'niah_multikey_1'), r32[0]['context_ids'])
        p32_b = next((x['context_ids'] for x in r32 if x.get('subtask') == 'vt'), r32[min(100, len(r32) - 1)]['context_ids'])
        p64 = p32_a + p32_b
        for ctx in contexts:
            if ctx <= len(p16):
                out[ctx] = p16[:ctx]
            elif ctx <= len(p32_a):
                out[ctx] = p32_a[:ctx]
            else:
                out[ctx] = p64[:ctx]
    elif dataset == 'longbench_v1':
        items = load_extended_dataset('longbench_v1_full', lb2_mode='direct_tail')
        # Sort by exact context_ids length
        by_len = sorted(items, key=lambda x: len(x['context_ids']))
        for ctx in contexts:
            # Prefer real items with len >= ctx (closest above), else longest available
            cands = [x for x in by_len if len(x['context_ids']) >= ctx]
            if cands:
                # Pick a clean representative item near target ctx
                chosen_item = cands[min(len(cands) - 1, 2)]
                out[ctx] = chosen_item['context_ids'][:ctx]
            else:
                # Stitch two longest real items if ctx slightly exceeds max item length
                p = by_len[-1]['context_ids'] + by_len[-2]['context_ids']
                out[ctx] = p[:ctx]
    elif dataset == 'longbench_v2':
        items = load_extended_dataset('longbench_v2', lb2_mode='direct_tail')
        by_len = sorted(items, key=lambda x: len(x['context_ids']))
        for ctx in contexts:
            cands = [x for x in by_len if len(x['context_ids']) >= ctx]
            if cands:
                chosen_item = cands[min(len(cands) - 1, 2)]
                out[ctx] = chosen_item['context_ids'][:ctx]
            else:
                p = by_len[-1]['context_ids'] + by_len[-2]['context_ids']
                out[ctx] = p[:ctx]
    else:
        raise ValueError(f'Unknown dataset: {dataset}')
    return out


# ==============================================================================
# 4. Generic CUDA-Graph Benchmark & Exact Binary-Search B_max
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
    kv_b = eng.kv_bytes()
    meta_b = eng.meta_bytes()
    lp = getattr(eng, 'avg_live_pct_val', live_pct)
    kp = getattr(eng, 'k_pct_val', k_pct)
    res = dict(
        status='OK',
        tpot_ms=round(dec_s * 1e3 / decode_steps, 3),
        decode_tok_s=round((B * decode_steps) / dec_s, 2),
        kv_mb=round(kv_b / 1e6, 1),
        meta_mb=round(meta_b / 1e6, 1),
        total_kv_mb=round((kv_b + meta_b) / 1e6, 1),
        peak_mb=round(torch.cuda.max_memory_allocated() / 1e6, 1),
        avg_live_pct=round(float(lp), 2),
        k_pct=round(float(kp), 1),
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
        except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
            if 'out of memory' in str(e).lower() or 'alloc' in str(e).lower():
                cleanup()
                first_oom = b
                break
            raise
    if find_exact_bmax and last_ok > 0 and first_oom is not None and (first_oom - last_ok) > 1:
        lo, hi = last_ok, first_oom
        while lo + 1 < hi:
            mid = (lo + hi) // 2
            try:
                r = run_fn(mid)
                rows.append((mid, r))
                lo = mid
            except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
                if 'out of memory' in str(e).lower() or 'alloc' in str(e).lower():
                    cleanup()
                    hi = mid
                else:
                    raise
    rows.sort(key=lambda x: x[0])
    return rows


def summarize_sweep(rows: list[tuple[int, dict]]) -> dict:
    if not rows:
        return dict(status='OOM', b_max=0, best_b=0, peak_tok_s=0.0, peak_tpot_ms=None,
                    b1_tpot_ms=None, b1_tok_s=0.0, kv_mb_b1=None, meta_mb_b1=None,
                    peak_vram_mb=None, avg_live_pct=None, k_pct=None)
    b1 = rows[0][1]
    best_b, best = max(rows, key=lambda x: x[1]['decode_tok_s'])
    b_max = rows[-1][0]
    return dict(
        status='OK',
        b_max=b_max,
        best_b=best_b,
        peak_tok_s=best['decode_tok_s'],
        peak_tpot_ms=best['tpot_ms'],
        b1_tpot_ms=b1['tpot_ms'],
        b1_tok_s=b1['decode_tok_s'],
        kv_mb_b1=b1['kv_mb'],
        meta_mb_b1=b1['meta_mb'],
        total_kv_mb_b1=b1['total_kv_mb'],
        peak_vram_mb=best['peak_mb'],
        avg_live_pct=best['avg_live_pct'],
        k_pct=best['k_pct'],
        batch_curve={str(b): dict(tok_s=r['decode_tok_s'], tpot_ms=r['tpot_ms'], peak_mb=r['peak_mb']) for b, r in rows},
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', type=str, required=True, choices=list(MODEL_CONFIGS.keys()))
    ap.add_argument('--dataset', type=str, required=True, choices=['ruler', 'longbench_v1', 'longbench_v2'])
    ap.add_argument('--contexts', type=str, default='4096,8192,16384,32768,65000')
    ap.add_argument('--decode-steps', type=int, default=64)
    ap.add_argument('--include-baselines', action='store_true')
    ap.add_argument('--omp-threads', type=int, default=8)
    ap.add_argument('--out', type=str, required=True)
    args = ap.parse_args()

    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False

    mcfg = MODEL_CONFIGS[args.model]
    contexts = [int(x.strip()) for x in args.contexts.split(',') if x.strip()]
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print(f'[{args.model} | {args.dataset}] Loading model from {mcfg["path"]} ...', flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        mcfg['path'], trust_remote_code=True, local_files_only=True,
        dtype=torch.bfloat16, attn_implementation='sdpa',
    ).cuda().eval()
    packed = PackedOuroBackbone(model, free_unpacked=True)
    L = int(packed.num_layers)
    print(f'[{args.model} | {args.dataset}] Loaded L={L}, R={packed.num_loops}, '
          f'full_kv={packed.full_bytes_per_tok / 1024:.0f} KiB/tok, '
          f'GPU={torch.cuda.get_device_name(0)}', flush=True)

    loopkv_plan_m = json.loads(Path(mcfg['loopkv_plan']).read_text())['loopkv_m']
    prompts = load_real_prompts_for_dataset(args.dataset, contexts)
    spill_pool = PinnedSpillPool()

    out_data = dict(
        meta=dict(
            model=args.model,
            num_layers=L,
            num_loops=int(packed.num_loops),
            dataset=args.dataset,
            gpu=torch.cuda.get_device_name(0),
            decode_steps=args.decode_steps,
            contexts=contexts,
            include_baselines=bool(args.include_baselines),
        ),
        results={},
    )

    cands_small = [1, 2, 4, 6, 8, 12, 16, 24, 32, 48]
    cands_large = [1, 2, 4, 6, 8, 12, 16, 24, 32, 48, 64, 80, 96, 128, 160]

    for ctx in contexts:
        ctx_key = '65536' if ctx >= 64000 else str(ctx)
        ids_list = prompts[ctx]
        N = len(ids_list)
        ids = torch.tensor([ids_list], device='cuda', dtype=torch.long)
        print(f'\n=== [{args.model} | {args.dataset}] ctx={ctx_key} (N={N}) ===', flush=True)

        ctx_res = {'N': N}

        # 1. Extract 100% REAL per-(model, dataset, N) PrismKV profiles via Pure-GPU solver
        profs = extract_real_prismkv_profiles_gpu(
            packed, ids, PRISMKV_TIERS, spill_pool=spill_pool, omp_threads=args.omp_threads,
        )
        if N >= 32768:
            spill_pool.clear()
        del ids
        cleanup()
        for tname, p in profs.items():
            print(f'  [profile] {tname:11s} | live={p["avg_live_pct"]:5.2f}% | K={p["k_pct"]:4.1f}% | '
                  f'req_vecs={p["req_vecs"]:,} | max_nl={p["max_nl"]} | prefill={p["prefill_s"]}s', flush=True)

        # 2. Content-invariant baselines (run on primary dataset worker per model, shared across datasets)
        if args.include_baselines:
            # Full KV
            est_full_gb = (N * packed.full_bytes_per_tok) / 1e9
            if est_full_gb > 35.5:
                ctx_res['full_kv'] = summarize_sweep([])
                print(f'  full_kv     | OOM at B=1 (KV={est_full_gb:.1f} GB > 40 GiB A100)', flush=True)
            else:
                rows = sweep_batches_and_bmax(
                    lambda b, _N=N: run_engine_bench(
                        lambda bb: FullKVMultiLayerEngine(packed, bb, _N, args.decode_steps),
                        b, args.decode_steps,
                    ),
                    cands_small,
                )
                ctx_res['full_kv'] = summarize_sweep(rows)
                s = ctx_res['full_kv']
                print(f'  full_kv     | B_max={s["b_max"]:3d} | peak={s["peak_tok_s"]:7.1f} tok/s (B={s["best_b"]:2d}) | '
                      f'B1={s["b1_tpot_ms"]}ms', flush=True)

            # FTS 50%
            est_fts_gb = (N * packed.full_bytes_per_tok * 0.5) / 1e9
            if est_fts_gb > 35.5:
                ctx_res['fts_50'] = summarize_sweep([])
                print(f'  fts_50      | OOM at B=1 (KV={est_fts_gb:.1f} GB > 40 GiB A100)', flush=True)
            else:
                rows = sweep_batches_and_bmax(
                    lambda b, _N=N: run_engine_bench(
                        lambda bb: FTSMultiLayerEngine(packed, bb, _N, args.decode_steps, stored_loops=2),
                        b, args.decode_steps,
                    ),
                    cands_small,
                )
                ctx_res['fts_50'] = summarize_sweep(rows)
                s = ctx_res['fts_50']
                print(f'  fts_50      | B_max={s["b_max"]:3d} | peak={s["peak_tok_s"]:7.1f} tok/s (B={s["best_b"]:2d}) | '
                      f'B1={s["b1_tpot_ms"]}ms', flush=True)

            # LoopKV-M (real calibrated DP plan for 1.4B or 2.6B!)
            rows = sweep_batches_and_bmax(
                lambda b, _N=N: run_engine_bench(
                    lambda bb: LoopKVMultiLayerEngine(packed, loopkv_plan_m, bb, _N, args.decode_steps),
                    b, args.decode_steps,
                ),
                cands_large,
            )
            ctx_res['loopkv_m'] = summarize_sweep(rows)
            s = ctx_res['loopkv_m']
            print(f'  loopkv_m    | B_max={s["b_max"]:3d} | peak={s["peak_tok_s"]:7.1f} tok/s (B={s["best_b"]:2d}) | '
                  f'B1={s["b1_tpot_ms"]}ms', flush=True)

            # FlashLoop
            rows = sweep_batches_and_bmax(
                lambda b, _N=N: run_engine_bench(
                    lambda bb: FlashLoopMultiLayerEngine(packed, bb, _N, args.decode_steps),
                    b, args.decode_steps,
                ),
                cands_large,
            )
            ctx_res['flashloop'] = summarize_sweep(rows)
            s = ctx_res['flashloop']
            print(f'  flashloop   | B_max={s["b_max"]:3d} | peak={s["peak_tok_s"]:7.1f} tok/s (B={s["best_b"]:2d}) | '
                  f'B1={s["b1_tpot_ms"]}ms', flush=True)

        # 3. Real per-(model, dataset, N) PrismKV Serving Tiers (4x / 5.7x / 8x)
        for tname, br in PRISMKV_TIERS.items():
            prof = profs[tname]
            rows = sweep_batches_and_bmax(
                lambda b, _N=N, _br=br, _p=prof: run_engine_bench(
                    lambda bb: PrismKVMultiLayerServingEngine(packed, bb, _N, args.decode_steps, _br, _p),
                    b, args.decode_steps, live_pct=_p['avg_live_pct'], k_pct=_p['k_pct'],
                ),
                cands_large,
            )
            ctx_res[tname] = summarize_sweep(rows)
            s = ctx_res[tname]
            print(f'  {tname:11s} | B_max={s["b_max"]:3d} | peak={s["peak_tok_s"]:7.1f} tok/s (B={s["best_b"]:2d}) | '
                  f'B1={s["b1_tpot_ms"]}ms | live={s["avg_live_pct"]}%', flush=True)

        out_data['results'][ctx_key] = ctx_res
        out_path.write_text(json.dumps(out_data, indent=2))
        del profs
        cleanup()

    spill_pool.clear()
    out_path.write_text(json.dumps(out_data, indent=2))
    print(f'\n[DONE] [{args.model} | {args.dataset}] saved to {out_path}', flush=True)


if __name__ == '__main__':
    main()
