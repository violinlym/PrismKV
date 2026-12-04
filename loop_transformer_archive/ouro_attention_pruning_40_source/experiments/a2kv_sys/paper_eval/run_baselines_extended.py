"""Unified Multi-GPU Production Runner for ALL Baselines & Aligned Comparisons across Original 6 + Extended Benchmarks.

Suites (`--suite`):
  1. reuse        : FTS (50%), first_loop (75%), last_loop (75%), averaged (75%)
                    (Fast B=16 CUDA Graph on short datasets; CPU-staged zero-OOM up to 64K on long datasets)
  2. pruning50    : H2O, SnapKV-D, R-KV, TriAttention at 50% compression (2x)
  3. pruning75    : H2O, SnapKV-D, R-KV, TriAttention at 75% compression (4x)
  4. pruning_both : All 8 pruning arms (50% + 75%) sharing 1x prefill per item
  5. flashloop    : Upstream FlashLoop (4-bit) + per-request exact payload-matched Head-A2KV v3 (`fl_v3_champ`)
  6. loopkv       : LoopKV-M (arXiv:2611.04137) + per-request exact payload-matched Head-A2KV v3 (`loopkv_v3_champ`)
  7. loopkv_r     : LoopKV-R (arXiv:2611.04137) + per-request exact payload-matched Head-A2KV v3 (`loopkv_r_v3_champ`)

Supports EVERY dataset:
  Original 6 : gsm8k, math500, mbpp_plus, ruler16k, ruler32k, longbench
  Extended 9 : aime24, aime25, arc_c, math_level5, bbh, longbench_v2, ruler16k_full, ruler32k_full, longbench_v1_full
"""
import argparse
import ctypes
import gc
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
SYS_DIR = HERE.parent
sys.path.insert(0, str(SYS_DIR))
sys.path.insert(0, str(HERE))

from a2kv_backbone import HEAD_DIM, NUM_HEADS, NUM_LAYERS, NUM_LOOPS, PackedOuroBackbone, fused_rmsnorm
from a2kv_bf16_cuda_ops import cuda_bf16_full_decode_attn
from a2kv_engine import FULL_BYTES_PER_TOK, _apply_rope
from a2kv_head_v2_engine import extract_shared_head_v2_prefill
from a2kv_head_v3 import HeadA2KVv3Engine
from a2kv_kernels import DecodeWorkspace, a2kv_prefill_attn_with_stats
from datasets import (
    IP,
    MODEL_DIR,
    RESULTS_ROOT,
    load_dataset as load_orig_dataset,
    score_dataset_records as score_orig_records,
    score_mbpp_records_inplace,
)
from extended_datasets import (
    CACHE_DIR,
    build_manifest,
    load_extended_dataset,
    score_extended_records,
)
from loopkv_codec import LoopKVRunner
from run_pruning_baselines import (
    rkv_scores_fast,
    select_topk_recent,
    snap_window_scores,
    tri_scores_fast,
)
from run_reuse_baselines import batched_append_direct

ORIG_DATASETS = {'gsm8k', 'math500', 'mbpp_plus', 'ruler16k', 'ruler32k', 'longbench'}
LONG_THRESH = 1024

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


def load_any_dataset(name: str, lb2_mode: str = 'direct_tail') -> list[dict]:
    if name in ORIG_DATASETS:
        items = load_orig_dataset(name)
        for it in items:
            it.setdefault('tail_ids', [])
        return items
    items = load_extended_dataset(name, lb2_mode=lb2_mode)
    for it in items:
        it.setdefault('tail_ids', [])
    return items


def score_any_records(name: str, items: list[dict], recs: dict[int, dict]) -> dict:
    if name in ORIG_DATASETS:
        return score_orig_records(name, items, recs)
    return score_extended_records(name, items, recs)


# ==============================================================================
# 1. Cross-Loop Reuse Baselines: FTS (50%), first_loop (75%), last_loop (75%), averaged (75%)
# ==============================================================================
REUSE_SHORT_CAP = 3088
REUSE_BATCH_SIZE = 12


class PersistentBatchedAllReuseEngine:
    """B-way batched CUDA-Graph decoder for ALL 4 cross-loop reuse arms (FTS, first_loop, last_loop, averaged).

    VRAM at B=12, cap=3088: 2 * 24 * 2 * 12 * 16 * 3088 * 128 * 2B = 14.55 GiB + 2.8 GiB model = ~17.4 GiB < 40 GiB!
    Gives ~15x speedup over eager B=1 SDPA on BBH (6,511), ARC-C (1,172), and MATH Level 5 (1,324)!
    """

    def __init__(self, packed: PackedOuroBackbone, batch_size: int = REUSE_BATCH_SIZE, cap_len: int = REUSE_SHORT_CAP):
        self.packed = packed
        self.B = batch_size
        self.cap_len = cap_len
        self.device = packed.lm_head_w.device

        # Buffer 0: used by first_loop, last_loop, averaged, AND FTS loop 0
        self.k_cache = [torch.empty((batch_size, NUM_HEADS, cap_len, HEAD_DIM), device=self.device, dtype=torch.bfloat16)
                        for _ in range(NUM_LAYERS)]
        self.v_cache = [torch.empty((batch_size, NUM_HEADS, cap_len, HEAD_DIM), device=self.device, dtype=torch.bfloat16)
                        for _ in range(NUM_LAYERS)]
        # Buffer 1: used by FTS loops 1, 2, 3 (loop-3 shared pool)
        self.k_cache3 = [torch.empty((batch_size, NUM_HEADS, cap_len, HEAD_DIM), device=self.device, dtype=torch.bfloat16)
                         for _ in range(NUM_LAYERS)]
        self.v_cache3 = [torch.empty((batch_size, NUM_HEADS, cap_len, HEAD_DIM), device=self.device, dtype=torch.bfloat16)
                         for _ in range(NUM_LAYERS)]

        self.ws = DecodeWorkspace(batch_size, NUM_HEADS, cap_len, HEAD_DIM,
                                  num_splits=1, device=self.device, alloc_score_buf=False)
        self.bufs = packed.alloc_decode_buffers(batch_size, self.device)

        self.static_tok = torch.zeros((batch_size, 1), device=self.device, dtype=torch.long)
        self.pos_ids = torch.zeros((batch_size, 1), device=self.device, dtype=torch.long)
        self.write_pos = torch.zeros((batch_size,), device=self.device, dtype=torch.int32)
        self.attn_len = torch.ones((batch_size,), device=self.device, dtype=torch.int32)

        self.first_k = [torch.empty((batch_size, NUM_HEADS, 1, HEAD_DIM), device=self.device, dtype=torch.bfloat16)
                        for _ in range(NUM_LAYERS)]
        self.first_v = [torch.empty((batch_size, NUM_HEADS, 1, HEAD_DIM), device=self.device, dtype=torch.bfloat16)
                        for _ in range(NUM_LAYERS)]
        self.avg_k = [torch.empty((batch_size, NUM_HEADS, 1, HEAD_DIM), device=self.device, dtype=torch.float32)
                      for _ in range(NUM_LAYERS)]
        self.avg_v = [torch.empty((batch_size, NUM_HEADS, 1, HEAD_DIM), device=self.device, dtype=torch.float32)
                      for _ in range(NUM_LAYERS)]

        self.graphs: dict[str, torch.cuda.CUDAGraph] = {}
        self.static_logits: dict[str, torch.Tensor] = {}

        self.pos_ids.zero_()
        self.write_pos.fill_(cap_len - 1)
        self.attn_len.fill_(1)
        for m in ('fts', 'first_loop', 'last_loop', 'averaged'):
            torch.cuda.synchronize()
            s = torch.cuda.Stream(device=self.device)
            s.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(s):
                _ = self._step_body(m)
            torch.cuda.current_stream(self.device).wait_stream(s)
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                lg = self._step_body(m)
            torch.cuda.synchronize()
            self.graphs[m] = g
            self.static_logits[m] = lg

    def _step_body(self, method: str):
        packed = self.packed
        hidden = packed.embed_tokens(self.static_tok).clone()
        cos, sin = packed.rotary_emb(hidden, self.pos_ids)
        if method == 'fts':
            for r in range(NUM_LOOPS):
                for l in range(NUM_LAYERS):
                    q, k, v = packed.decode_layer_pre_attn(l, hidden, cos, sin, self.bufs)
                    if r == 0:
                        batched_append_direct(k, v, self.k_cache[l], self.v_cache[l], self.write_pos)
                        o = cuda_bf16_full_decode_attn(q, self.k_cache[l], self.v_cache[l], self.attn_len, self.ws, packed.scaling)
                    else:
                        batched_append_direct(k, v, self.k_cache3[l], self.v_cache3[l], self.write_pos)
                        o = cuda_bf16_full_decode_attn(q, self.k_cache3[l], self.v_cache3[l], self.attn_len, self.ws, packed.scaling)
                    hidden = packed.decode_layer_post_attn(l, hidden, o, self.bufs)
                fused_rmsnorm(hidden, packed.final_norm_w, packed.eps, out=hidden)
        else:
            for r in range(NUM_LOOPS):
                for l in range(NUM_LAYERS):
                    q, k, v = packed.decode_layer_pre_attn(l, hidden, cos, sin, self.bufs)
                    batched_append_direct(k, v, self.k_cache[l], self.v_cache[l], self.write_pos)
                    if method == 'first_loop' and r == 0:
                        self.first_k[l].copy_(k)
                        self.first_v[l].copy_(v)
                    elif method == 'averaged':
                        if r == 0:
                            self.avg_k[l].copy_(k)
                            self.avg_v[l].copy_(v)
                        else:
                            self.avg_k[l].add_(k)
                            self.avg_v[l].add_(v)
                    o = cuda_bf16_full_decode_attn(q, self.k_cache[l], self.v_cache[l], self.attn_len, self.ws, packed.scaling)
                    hidden = packed.decode_layer_post_attn(l, hidden, o, self.bufs)
                fused_rmsnorm(hidden, packed.final_norm_w, packed.eps, out=hidden)
            if method == 'first_loop':
                for l in range(NUM_LAYERS):
                    batched_append_direct(self.first_k[l], self.first_v[l], self.k_cache[l], self.v_cache[l], self.write_pos)
            elif method == 'averaged':
                for l in range(NUM_LAYERS):
                    batched_append_direct((self.avg_k[l] * 0.25).to(torch.bfloat16),
                                          (self.avg_v[l] * 0.25).to(torch.bfloat16),
                                          self.k_cache[l], self.v_cache[l], self.write_pos)
        return torch.matmul(hidden, packed.lm_head_w.t())

    @torch.inference_mode()
    def decode_batch(self, method: str, tokenizer, eos: set, kv0_list: list, kv3_list: list | None,
                     init_logits_list: list, N_list: list[int], max_gen_list: list[int], until_list: list[list[str]]):
        m_cnt = len(N_list)
        assert 1 <= m_cnt <= self.B
        for b in range(m_cnt):
            Nb = N_list[b]
            for l in range(NUM_LAYERS):
                self.k_cache[l][b, :, :Nb, :].copy_(kv0_list[b][l][0])
                self.v_cache[l][b, :, :Nb, :].copy_(kv0_list[b][l][1])
                if method == 'fts':
                    self.k_cache3[l][b, :, :Nb, :].copy_(kv3_list[b][l][0])
                    self.v_cache3[l][b, :, :Nb, :].copy_(kv3_list[b][l][1])

        cur_tok = [int(init_logits_list[b][:, -1].argmax(-1).item()) for b in range(m_cnt)]
        gens = [[] for _ in range(m_cnt)]
        seq_lens = list(N_list)
        active = [True] * m_cnt
        max_steps = max(max_gen_list)

        tok_cpu = torch.zeros((self.B, 1), dtype=torch.long)
        pos_cpu = torch.zeros((self.B, 1), dtype=torch.long)
        wp_cpu = torch.full((self.B,), self.cap_len - 1, dtype=torch.int32)
        al_cpu = torch.ones((self.B,), dtype=torch.int32)

        for _ in range(max_steps):
            any_need_next = False
            for b in range(m_cnt):
                if not active[b]:
                    continue
                tid = cur_tok[b]
                gens[b].append(tid)
                if tid in eos or len(gens[b]) >= max_gen_list[b]:
                    active[b] = False
                    continue
                if until_list[b]:
                    txt = tokenizer.decode(gens[b], skip_special_tokens=False)
                    if any(u and u in txt for u in until_list[b]):
                        active[b] = False
                        continue
                any_need_next = True

            if not any_need_next:
                break

            wp_cpu.fill_(self.cap_len - 1)
            al_cpu.fill_(1)
            pos_cpu.zero_()
            tok_cpu.zero_()
            for b in range(m_cnt):
                if active[b]:
                    tok_cpu[b, 0] = cur_tok[b]
                    pos_cpu[b, 0] = seq_lens[b]
                    wp_cpu[b] = seq_lens[b]
                    al_cpu[b] = seq_lens[b] + 1

            self.static_tok.copy_(tok_cpu, non_blocking=True)
            self.pos_ids.copy_(pos_cpu, non_blocking=True)
            self.write_pos.copy_(wp_cpu, non_blocking=True)
            self.attn_len.copy_(al_cpu, non_blocking=True)
            self.graphs[method].replay()
            next_toks = self.static_logits[method][:, -1].argmax(-1).tolist()

            for b in range(m_cnt):
                if active[b]:
                    seq_lens[b] += 1
                    cur_tok[b] = int(next_toks[b])

        texts = [tokenizer.decode(g, skip_special_tokens=True) for g in gens]
        return texts, gens


@torch.inference_mode()
def shared_prefill_reuse_all(packed: PackedOuroBackbone, input_ids: torch.Tensor):
    """Single prefill returning (kv_r0, kv_r3, kv_avg, init_logits) on GPU (for short items <= 3088)."""
    device = packed.lm_head_w.device
    N = input_ids.shape[1]
    kv_r0 = [None] * NUM_LAYERS
    kv_r3 = [None] * NUM_LAYERS
    kv_avg = [None] * NUM_LAYERS

    pos_ids = torch.arange(N, device=device).unsqueeze(0)
    hidden = packed.embed_tokens(input_ids)
    cos, sin = packed.rotary_emb(hidden, pos_ids)

    for r in range(NUM_LOOPS):
        for l in range(NUM_LAYERS):
            q, k, v = packed.prefill_qkv(l, hidden)
            q, k = _apply_rope(q, k, cos, sin)
            o = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).contiguous()
            del q
            hidden = packed.prefill_post_attn(l, hidden, o)
            del o
            k0, v0 = k[0], v[0]
            if r == 0:
                kv_r0[l] = (k0.clone(), v0.clone())
                kv_avg[l] = [k0.float(), v0.float()]
            else:
                kv_avg[l][0].add_(k0.float())
                kv_avg[l][1].add_(v0.float())
                if r == 3:
                    kv_r3[l] = (k0.clone(), v0.clone())
            del k, v, k0, v0
        fused_rmsnorm(hidden, packed.final_norm_w, packed.eps, out=hidden)
    logits = torch.matmul(hidden[:, -1:, :], packed.lm_head_w.t())
    del hidden, cos, sin, pos_ids
    kv_avg = [((kv_avg[l][0] * 0.25).to(torch.bfloat16), (kv_avg[l][1] * 0.25).to(torch.bfloat16))
              for l in range(NUM_LAYERS)]
    return kv_r0, kv_r3, kv_avg, logits


@torch.inference_mode()
def run_reuse_item(
    packed: PackedOuroBackbone,
    tokenizer,
    eos: set,
    it: dict,
    missing: list[str],
) -> dict[str, dict]:
    """Run shared prefill once and evaluate all missing reuse arms (exact FTS 50%, first/last/averaged 75%)."""
    device = packed.lm_head_w.device
    ids = torch.tensor([it['context_ids']], device=device, dtype=torch.long)
    tail_ids = list(it.get('tail_ids', []))
    N = ids.shape[1]
    max_gen = int(it['max_gen'])
    until = list(it.get('until', []))
    stage_cpu = (N >= 8192)

    # 1x Shared prefill: save only needed summaries per layer!
    need_fts = 'fts' in missing
    need_first = 'first_loop' in missing
    need_last = 'last_loop' in missing
    need_avg = 'averaged' in missing

    kv_r0 = [None] * NUM_LAYERS if (need_fts or need_first) else None
    kv_r3 = [None] * NUM_LAYERS if (need_fts or need_last) else None
    kv_avg = [None] * NUM_LAYERS if need_avg else None

    pos_ids = torch.arange(N, device=device).unsqueeze(0)
    hidden = packed.embed_tokens(ids)
    cos, sin = packed.rotary_emb(hidden, pos_ids)

    for r in range(NUM_LOOPS):
        for l in range(NUM_LAYERS):
            q, k, v = packed.prefill_qkv(l, hidden)
            q, k = _apply_rope(q, k, cos, sin)
            o = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).contiguous()
            del q
            hidden = packed.prefill_post_attn(l, hidden, o)
            del o

            k0, v0 = k[0], v[0]
            if r == 0 and kv_r0 is not None:
                kv_r0[l] = (k0.to('cpu') if stage_cpu else k0.clone(), v0.to('cpu') if stage_cpu else v0.clone())
            if r == 3 and kv_r3 is not None:
                kv_r3[l] = (k0.to('cpu') if stage_cpu else k0.clone(), v0.to('cpu') if stage_cpu else v0.clone())
            if kv_avg is not None:
                kf, vf = k0.float(), v0.float()
                if r == 0:
                    kv_avg[l] = [kf.to('cpu') if stage_cpu else kf, vf.to('cpu') if stage_cpu else vf]
                else:
                    if stage_cpu:
                        kv_avg[l][0].add_(kf.to('cpu'))
                        kv_avg[l][1].add_(vf.to('cpu'))
                    else:
                        kv_avg[l][0].add_(kf)
                        kv_avg[l][1].add_(vf)
                del kf, vf
            del k, v, k0, v0
        fused_rmsnorm(hidden, packed.final_norm_w, packed.eps, out=hidden)

    init_logits = torch.matmul(hidden[:, -1:, :], packed.lm_head_w.t())
    del hidden, cos, sin, pos_ids

    if kv_avg is not None:
        for l in range(NUM_LAYERS):
            kv_avg[l] = ((kv_avg[l][0] * 0.25).to(torch.bfloat16), (kv_avg[l][1] * 0.25).to(torch.bfloat16))

    bufs = packed.alloc_decode_buffers(1, device)
    pos_step = torch.empty((1, 1), device=device, dtype=torch.long)
    cap = N + len(tail_ids) + max_gen + 2
    out_recs = {}

    for arm in missing:
        t_a = time.perf_counter()
        if arm == 'fts':
            # FTS (50%): 2 copies per layer -> slot 0 = loop 0, slot 1 = loop 3 (loops 1,2,3 all read loop 3)
            # At 64K: 2 * 24 * 2 * 16 * 65536 * 128 * 2B = 24 GiB -> fits single A100-40GB!
            kc0 = [torch.empty((1, NUM_HEADS, cap, HEAD_DIM), device=device, dtype=torch.bfloat16) for _ in range(NUM_LAYERS)]
            vc0 = [torch.empty((1, NUM_HEADS, cap, HEAD_DIM), device=device, dtype=torch.bfloat16) for _ in range(NUM_LAYERS)]
            kc3 = [torch.empty((1, NUM_HEADS, cap, HEAD_DIM), device=device, dtype=torch.bfloat16) for _ in range(NUM_LAYERS)]
            vc3 = [torch.empty((1, NUM_HEADS, cap, HEAD_DIM), device=device, dtype=torch.bfloat16) for _ in range(NUM_LAYERS)]
            for l in range(NUM_LAYERS):
                kc0[l][0, :, :N, :].copy_(kv_r0[l][0], non_blocking=True)
                vc0[l][0, :, :N, :].copy_(kv_r0[l][1], non_blocking=True)
                kc3[l][0, :, :N, :].copy_(kv_r3[l][0], non_blocking=True)
                vc3[l][0, :, :N, :].copy_(kv_r3[l][1], non_blocking=True)
        else:
            src_kv = kv_r0 if arm == 'first_loop' else (kv_r3 if arm == 'last_loop' else kv_avg)
            kc = [torch.empty((1, NUM_HEADS, cap, HEAD_DIM), device=device, dtype=torch.bfloat16) for _ in range(NUM_LAYERS)]
            vc = [torch.empty((1, NUM_HEADS, cap, HEAD_DIM), device=device, dtype=torch.bfloat16) for _ in range(NUM_LAYERS)]
            for l in range(NUM_LAYERS):
                kc[l][0, :, :N, :].copy_(src_kv[l][0], non_blocking=True)
                vc[l][0, :, :N, :].copy_(src_kv[l][1], non_blocking=True)

        cur_n = N
        lg = init_logits

        def _dec_step(tok_t: torch.Tensor) -> torch.Tensor:
            nonlocal cur_n
            pos_step.fill_(cur_n)
            h_c = packed.embed_tokens(tok_t).clone()
            c_c, s_c = packed.rotary_emb(h_c, pos_step)
            if arm == 'fts':
                for r in range(NUM_LOOPS):
                    for l in range(NUM_LAYERS):
                        q, k, v = packed.decode_layer_pre_attn(l, h_c, c_c, s_c, bufs)
                        if r == 0:
                            kc0[l][:, :, cur_n:cur_n + 1, :].copy_(k)
                            vc0[l][:, :, cur_n:cur_n + 1, :].copy_(v)
                            o = F.scaled_dot_product_attention(
                                q, kc0[l][:, :, :cur_n + 1, :], vc0[l][:, :, :cur_n + 1, :], is_causal=False
                            ).transpose(1, 2).contiguous()
                        else:
                            # Loops 1,2,3 attend over loop-3 cache + current loop's own (k, v) at cur_n;
                            # writing k,v at cur_n overwrites with loop 3 at r==3!
                            kc3[l][:, :, cur_n:cur_n + 1, :].copy_(k)
                            vc3[l][:, :, cur_n:cur_n + 1, :].copy_(v)
                            o = F.scaled_dot_product_attention(
                                q, kc3[l][:, :, :cur_n + 1, :], vc3[l][:, :, :cur_n + 1, :], is_causal=False
                            ).transpose(1, 2).contiguous()
                        h_c = packed.decode_layer_post_attn(l, h_c, o, bufs)
                    fused_rmsnorm(h_c, packed.final_norm_w, packed.eps, out=h_c)
            else:
                saved_k0 = [None] * NUM_LAYERS if arm == 'first_loop' else None
                saved_v0 = [None] * NUM_LAYERS if arm == 'first_loop' else None
                sum_k = [None] * NUM_LAYERS if arm == 'averaged' else None
                sum_v = [None] * NUM_LAYERS if arm == 'averaged' else None
                for r in range(NUM_LOOPS):
                    for l in range(NUM_LAYERS):
                        q, k, v = packed.decode_layer_pre_attn(l, h_c, c_c, s_c, bufs)
                        kc[l][:, :, cur_n:cur_n + 1, :].copy_(k)
                        vc[l][:, :, cur_n:cur_n + 1, :].copy_(v)
                        if arm == 'first_loop' and r == 0:
                            saved_k0[l] = k.clone()
                            saved_v0[l] = v.clone()
                        elif arm == 'averaged':
                            if r == 0:
                                sum_k[l] = k.float()
                                sum_v[l] = v.float()
                            else:
                                sum_k[l].add_(k.float())
                                sum_v[l].add_(v.float())
                        o = F.scaled_dot_product_attention(
                            q, kc[l][:, :, :cur_n + 1, :], vc[l][:, :, :cur_n + 1, :], is_causal=False
                        ).transpose(1, 2).contiguous()
                        h_c = packed.decode_layer_post_attn(l, h_c, o, bufs)
                    fused_rmsnorm(h_c, packed.final_norm_w, packed.eps, out=h_c)
                if arm == 'first_loop':
                    for l in range(NUM_LAYERS):
                        kc[l][:, :, cur_n:cur_n + 1, :].copy_(saved_k0[l])
                        vc[l][:, :, cur_n:cur_n + 1, :].copy_(saved_v0[l])
                elif arm == 'averaged':
                    for l in range(NUM_LAYERS):
                        kc[l][:, :, cur_n:cur_n + 1, :].copy_((sum_k[l] * 0.25).to(torch.bfloat16))
                        vc[l][:, :, cur_n:cur_n + 1, :].copy_((sum_v[l] * 0.25).to(torch.bfloat16))
            cur_n += 1
            return torch.matmul(h_c, packed.lm_head_w.t())

        for tid_t in tail_ids:
            lg = _dec_step(torch.tensor([[tid_t]], device=device, dtype=torch.long))

        tok = lg[:, -1].argmax(-1, keepdim=True)
        gen = []
        for step in range(max_gen):
            tid = int(tok.item())
            gen.append(tid)
            if tid in eos:
                break
            if until:
                txt = tokenizer.decode(gen, skip_special_tokens=False)
                if any(u and u in txt for u in until):
                    break
            if step + 1 < max_gen:
                lg = _dec_step(tok)
                tok = lg[:, -1].argmax(-1, keepdim=True)

        text = tokenizer.decode(gen, skip_special_tokens=True)
        pld = 0.50 if arm == 'fts' else 0.25
        out_recs[arm] = dict(
            idx=it['idx'], doc_id=it['doc_id'], task=it['task'], subtask=it['subtask'],
            method=arm, prompt_tokens=N + len(tail_ids), gen_tokens=len(gen), text=text,
            actual_pre_payload=pld, actual_end_payload=pld,
            seconds=round(time.perf_counter() - t_a, 3),
        )
        if arm == 'fts':
            del kc0, vc0, kc3, vc3
        else:
            del kc, vc
        if N >= 4096:
            torch.cuda.empty_cache()

    del kv_r0, kv_r3, kv_avg, bufs
    return out_recs


# ==============================================================================
# 2. Token Pruning Baselines: H2O, SnapKV-D, R-KV, TriAttention (50% AND 75%)
# ==============================================================================
def compress_layer_bound(
    algo: str,
    cap_div: int,            # 2 for 50% compression, 4 for 75% compression
    k_buf: torch.Tensor,
    v_buf: torch.Tensor,
    scores: torch.Tensor,
    positions: torch.Tensor,
    queries: torch.Tensor | None,
    n: int,
    tri_stats: dict | None,
    tri_omega: torch.Tensor | None,
):
    """Exact bound token pruning at 50% (cap_div=2) or 75% (cap_div=4)."""
    capacity = max(1, n // cap_div)
    size = k_buf.shape[2]
    if size <= capacity:
        return k_buf, v_buf, scores, positions

    if algo == 'h2o':
        recent = capacity // 2
        hh = capacity - recent
        rank = scores.sum(dim=0, keepdim=True)
    else:
        win = {'snapkv_d': 128, 'rkv': 8, 'triattention': 0}[algo]
        recent = min(win, capacity // 2 if algo == 'snapkv_d' else capacity)
        hh = capacity - recent
        if algo == 'triattention':
            sc = tri_scores_fast(k_buf, tri_stats, tri_omega, n)
        elif hh == 0:
            sc = torch.zeros_like(scores[..., :size - recent])
        elif algo == 'snapkv_d':
            sc = snap_window_scores(queries, k_buf, positions, n, recent, kernel=5)
        elif algo == 'rkv':
            sc = rkv_scores_fast(queries, k_buf, window=recent, kernel=7, mix_lambda=0.1)
        else:
            raise ValueError(algo)
        if recent > 0:
            sc = torch.cat((sc, torch.zeros_like(scores[..., :recent])), dim=-1)
        rank = sc.sum(dim=0, keepdim=True)

    idx = select_topk_recent(rank, hh, recent).expand(NUM_LOOPS, -1, -1)
    idx_d = idx.unsqueeze(-1).expand(-1, -1, -1, HEAD_DIM)
    return (
        k_buf.gather(2, idx_d).contiguous(),
        v_buf.gather(2, idx_d).contiguous(),
        scores.gather(2, idx).contiguous(),
        positions.gather(2, idx).contiguous(),
    )


@torch.inference_mode()
def run_pruning_item(
    packed: PackedOuroBackbone,
    tokenizer,
    eos: set,
    it: dict,
    missing: list[str],   # e.g. ['h2o', 'snapkv_d', 'rkv', 'triattention', 'h2o_75', ...]
    calibration: dict | None,
) -> dict[str, dict]:
    device = packed.lm_head_w.device
    ids = torch.tensor([it['context_ids']], device=device, dtype=torch.long)
    tail_ids = list(it.get('tail_ids', []))
    N = ids.shape[1]
    max_gen = int(it['max_gen'])
    until = list(it.get('until', []))
    stage_cpu = (N >= 4096)
    need_h2o = any(m.startswith('h2o') for m in missing)

    # 1x shared prefill
    kv_list = [[None] * NUM_LOOPS for _ in range(NUM_LAYERS)]
    h2o_scores = [[None] * NUM_LOOPS for _ in range(NUM_LAYERS)]
    q_tail = [[None] * NUM_LOOPS for _ in range(NUM_LAYERS)]

    pos_ids = torch.arange(N, device=device).unsqueeze(0)
    hidden = packed.embed_tokens(ids)
    cos, sin = packed.rotary_emb(hidden, pos_ids)
    for r in range(NUM_LOOPS):
        for l in range(NUM_LAYERS):
            q, k, v = packed.prefill_qkv(l, hidden)
            q, k = _apply_rope(q, k, cos, sin)
            q_tail[l][r] = q[0, :, -128:, :].clone()
            if need_h2o:
                o, _, mh = a2kv_prefill_attn_with_stats(q, k, v, packed.scaling, need_peak=False, return_per_head=True)
                h2o_scores[l][r] = mh[0].to(torch.bfloat16)
                del mh
            else:
                o = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).contiguous()
                h2o_scores[l][r] = torch.zeros((NUM_HEADS, N), device=device, dtype=torch.bfloat16)
            del q
            hidden = packed.prefill_post_attn(l, hidden, o)
            del o
            kv_list[l][r] = (k[0].to('cpu') if stage_cpu else k[0].clone(), v[0].to('cpu') if stage_cpu else v[0].clone())
            del k, v
        fused_rmsnorm(hidden, packed.final_norm_w, packed.eps, out=hidden)
    init_logits = torch.matmul(hidden[:, -1:, :], packed.lm_head_w.t())
    del hidden, cos, sin, pos_ids

    scores_all = [torch.stack(h2o_scores[l], dim=0) for l in range(NUM_LAYERS)]
    queries_all = [torch.stack(q_tail[l], dim=0) for l in range(NUM_LAYERS)]
    out_recs = {}

    for m in missing:
        t_a = time.perf_counter()
        if m.endswith('_75'):
            algo, cap_div = m[:-3], 4
        else:
            algo, cap_div = m, 2
        win = {'h2o': 0, 'snapkv_d': 128, 'rkv': 8, 'triattention': 0}[algo]

        # Pre-allocate in-place buffers sized to final max capacity + 2 -> ZERO torch.cat per decode step!
        max_cap = max(1, (N + len(tail_ids) + max_gen + 2) // cap_div) + 2
        k_bufs, v_bufs, sc_bufs, pos_bufs, q_states = [], [], [], [], []
        base_pos = torch.arange(N, device=device, dtype=torch.long).expand(NUM_LOOPS, NUM_HEADS, N).contiguous()
        cur_size = 0
        for l in range(NUM_LAYERS):
            kl = torch.stack([kv_list[l][r][0].to(device) for r in range(NUM_LOOPS)], dim=0)
            vl = torch.stack([kv_list[l][r][1].to(device) for r in range(NUM_LOOPS)], dim=0)
            scl = scores_all[l].clone()
            ql = queries_all[l][..., -win:, :].clone() if win > 0 else None
            t_st = ({nm: calibration[nm][l] for nm in ('q_real', 'q_imag', 'q_abs')} if algo == 'triattention' else None)
            t_om = (calibration['omega'] if algo == 'triattention' else None)
            kc, vc, scc, posc = compress_layer_bound(algo, cap_div, kl, vl, scl, base_pos.clone(), ql, N, t_st, t_om)
            del kl, vl, scl
            cur_size = kc.shape[2]
            kb = torch.empty((NUM_LOOPS, NUM_HEADS, max_cap, HEAD_DIM), device=device, dtype=torch.bfloat16)
            vb = torch.empty((NUM_LOOPS, NUM_HEADS, max_cap, HEAD_DIM), device=device, dtype=torch.bfloat16)
            sb = torch.empty((NUM_LOOPS, NUM_HEADS, max_cap), device=device, dtype=torch.bfloat16)
            pb = torch.empty((NUM_LOOPS, NUM_HEADS, max_cap), device=device, dtype=torch.long)
            kb[:, :, :cur_size, :].copy_(kc)
            vb[:, :, :cur_size, :].copy_(vc)
            sb[:, :, :cur_size].copy_(scc)
            pb[:, :, :cur_size].copy_(posc)
            del kc, vc, scc, posc
            k_bufs.append(kb)
            v_bufs.append(vb)
            sc_bufs.append(sb)
            pos_bufs.append(pb)
            q_states.append(ql)

        bufs = packed.alloc_decode_buffers(1, device)
        pos_step = torch.empty((1, 1), device=device, dtype=torch.long)
        cur_q = ([torch.empty((NUM_LOOPS, NUM_HEADS, 1, HEAD_DIM), device=device, dtype=torch.bfloat16)
                  for _ in range(NUM_LAYERS)] if win > 0 else None)
        n = N
        lg = init_logits

        def _prune_step(tok_t: torch.Tensor) -> torch.Tensor:
            nonlocal n, cur_size
            pos_step.fill_(n)
            h_c = packed.embed_tokens(tok_t).clone()
            c_c, s_c = packed.rotary_emb(h_c, pos_step)
            new_size = cur_size + 1
            if algo == 'h2o':
                for l in range(NUM_LAYERS):
                    sc_bufs[l][:, :, cur_size].zero_()

            for r in range(NUM_LOOPS):
                for l in range(NUM_LAYERS):
                    q, k, v = packed.decode_layer_pre_attn(l, h_c, c_c, s_c, bufs)
                    k_bufs[l][r, :, cur_size:new_size, :].copy_(k[0])
                    v_bufs[l][r, :, cur_size:new_size, :].copy_(v[0])
                    if win > 0:
                        cur_q[l][r].copy_(q[0])
                    kv_k = k_bufs[l][r, :, :new_size, :]
                    kv_v = v_bufs[l][r, :, :new_size, :]
                    if algo == 'h2o':
                        sc_attn = torch.matmul(q[0], kv_k.transpose(-1, -2)) * packed.scaling
                        w = torch.softmax(sc_attn, dim=-1, dtype=torch.float32).to(torch.bfloat16)
                        sc_bufs[l][r, :, :new_size].add_(w[:, 0, :])
                        o = torch.matmul(w, kv_v).transpose(0, 1).unsqueeze(0).contiguous()
                    else:
                        o = F.scaled_dot_product_attention(q, kv_k.unsqueeze(0), kv_v.unsqueeze(0), is_causal=False).transpose(1, 2).contiguous()
                    h_c = packed.decode_layer_post_attn(l, h_c, o, bufs)
                fused_rmsnorm(h_c, packed.final_norm_w, packed.eps, out=h_c)

            n += 1
            for l in range(NUM_LAYERS):
                pos_bufs[l][:, :, cur_size].fill_(n - 1)
                if win > 0:
                    q_states[l] = torch.cat((q_states[l], cur_q[l]), dim=2)[..., -win:, :].contiguous()
            cur_size = new_size
            cap_now = max(1, n // cap_div)
            if cur_size > cap_now:
                for l in range(NUM_LAYERS):
                    t_st = ({nm: calibration[nm][l] for nm in ('q_real', 'q_imag', 'q_abs')} if algo == 'triattention' else None)
                    t_om = (calibration['omega'] if algo == 'triattention' else None)
                    kc, vc, scc, posc = compress_layer_bound(
                        algo, cap_div,
                        k_bufs[l][:, :, :cur_size, :], v_bufs[l][:, :, :cur_size, :],
                        sc_bufs[l][:, :, :cur_size], pos_bufs[l][:, :, :cur_size],
                        q_states[l], n, t_st, t_om,
                    )
                    k_bufs[l][:, :, :cap_now, :].copy_(kc)
                    v_bufs[l][:, :, :cap_now, :].copy_(vc)
                    sc_bufs[l][:, :, :cap_now].copy_(scc)
                    pos_bufs[l][:, :, :cap_now].copy_(posc)
                cur_size = cap_now
            return torch.matmul(h_c, packed.lm_head_w.t())

        for tid_t in tail_ids:
            lg = _prune_step(torch.tensor([[tid_t]], device=device, dtype=torch.long))

        tok = lg[:, -1].argmax(-1, keepdim=True)
        gen = []
        for step in range(max_gen):
            tid = int(tok.item())
            gen.append(tid)
            if tid in eos:
                break
            if until:
                txt = tokenizer.decode(gen, skip_special_tokens=False)
                if any(u and u in txt for u in until):
                    break
            if step + 1 < max_gen:
                lg = _prune_step(tok)
                tok = lg[:, -1].argmax(-1, keepdim=True)

        text = tokenizer.decode(gen, skip_special_tokens=True)
        pld = 1.0 / float(cap_div)
        out_recs[m] = dict(
            idx=it['idx'], doc_id=it['doc_id'], task=it['task'], subtask=it['subtask'],
            method=m, prompt_tokens=N + len(tail_ids), gen_tokens=len(gen), text=text,
            actual_pre_payload=pld, actual_end_payload=pld,
            seconds=round(time.perf_counter() - t_a, 3),
        )
        del k_bufs, v_bufs, sc_bufs, pos_bufs, q_states, cur_q, bufs
        if N >= 4096:
            torch.cuda.empty_cache()

    del kv_list, scores_all, queries_all
    return out_recs


PRUNE_SHORT_CAP = 3072
PRUNE_BATCH_SIZE = 16


@torch.inference_mode()
def run_pruning_batch_short(
    packed: PackedOuroBackbone,
    tokenizer,
    eos: set,
    chunk: list[tuple[dict, list[str]]],   # [(it, missing_arms), ...]
    calibration: dict | None,
) -> list[dict[str, dict]]:
    """Bit-exact B-way batched backbone + vectorized SDPA/H2O decode for short pruning datasets.

    Batches all 96-layer linear/MLP/RMSNorm GEMMs AND KV attention across up to B=16 items
    while invoking exact per-item `compress_layer_bound` -> 8x-12x faster & ~95% GPU util!
    """
    device = packed.lm_head_w.device
    B_c = len(chunk)
    need_h2o = any(m.startswith('h2o') for _, miss in chunk for m in miss)

    # 1. Shared 1x prefill per item (all short <= 3072 -> stays on GPU, ~25ms/item)
    kv_all, scores_all_b, queries_all_b, init_logits_b = [], [], [], []
    N_list, mg_list, un_list = [], [], []
    arm_order = []
    arm_set = set()
    for it, miss in chunk:
        for m in miss:
            if m not in arm_set:
                arm_set.add(m)
                arm_order.append(m)
        ids = torch.tensor([it['context_ids']], device=device, dtype=torch.long)
        N = ids.shape[1]
        N_list.append(N)
        mg_list.append(int(it['max_gen']))
        un_list.append(list(it.get('until', [])))

        kv_l = [[None] * NUM_LOOPS for _ in range(NUM_LAYERS)]
        h2o_s = [[None] * NUM_LOOPS for _ in range(NUM_LAYERS)]
        q_t = [[None] * NUM_LOOPS for _ in range(NUM_LAYERS)]
        pos_ids = torch.arange(N, device=device).unsqueeze(0)
        hidden = packed.embed_tokens(ids)
        cos, sin = packed.rotary_emb(hidden, pos_ids)
        for r in range(NUM_LOOPS):
            for l in range(NUM_LAYERS):
                q, k, v = packed.prefill_qkv(l, hidden)
                q, k = _apply_rope(q, k, cos, sin)
                q_t[l][r] = q[0, :, -128:, :].clone()
                if need_h2o:
                    o, _, mh = a2kv_prefill_attn_with_stats(q, k, v, packed.scaling, need_peak=False, return_per_head=True)
                    h2o_s[l][r] = mh[0].to(torch.bfloat16)
                    del mh
                else:
                    o = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).contiguous()
                    h2o_s[l][r] = torch.zeros((NUM_HEADS, N), device=device, dtype=torch.bfloat16)
                del q
                hidden = packed.prefill_post_attn(l, hidden, o)
                del o
                kv_l[l][r] = (k[0].clone(), v[0].clone())
                del k, v
            fused_rmsnorm(hidden, packed.final_norm_w, packed.eps, out=hidden)
        init_logits_b.append(torch.matmul(hidden[:, -1:, :], packed.lm_head_w.t()))
        del hidden, cos, sin, pos_ids
        kv_all.append(kv_l)
        scores_all_b.append([torch.stack(h2o_s[l], dim=0) for l in range(NUM_LAYERS)])
        queries_all_b.append([torch.stack(q_t[l], dim=0) for l in range(NUM_LAYERS)])

    results = [{} for _ in range(B_c)]

    # 2. Evaluate each needed arm in lockstep across all items in the chunk that need it
    for m in arm_order:
        t_a = time.perf_counter()
        if m.endswith('_75'):
            algo, cap_div = m[:-3], 4
        else:
            algo, cap_div = m, 2
        win = {'h2o': 0, 'snapkv_d': 128, 'rkv': 8, 'triattention': 0}[algo]
        sub = [b for b in range(B_c) if m in chunk[b][1]]
        Bs = len(sub)

        # +1 extra slot (max_cap - 1) reserved as safe scratch sink for already-finished items
        max_cap = max(max(1, (N_list[b] + mg_list[b] + 2) // cap_div) + 2 for b in sub) + 1
        K_buf = [torch.empty((Bs, NUM_LOOPS, NUM_HEADS, max_cap, HEAD_DIM), device=device, dtype=torch.bfloat16) for _ in range(NUM_LAYERS)]
        V_buf = [torch.empty((Bs, NUM_LOOPS, NUM_HEADS, max_cap, HEAD_DIM), device=device, dtype=torch.bfloat16) for _ in range(NUM_LAYERS)]
        SC_buf = [torch.zeros((Bs, NUM_LOOPS, NUM_HEADS, max_cap), device=device, dtype=torch.bfloat16) for _ in range(NUM_LAYERS)]
        POS_buf = [torch.zeros((Bs, NUM_LOOPS, NUM_HEADS, max_cap), device=device, dtype=torch.long) for _ in range(NUM_LAYERS)]
        q_states = [[None] * NUM_LAYERS for _ in range(Bs)]
        cur_sizes = [0] * Bs

        for si, b in enumerate(sub):
            Nb = N_list[b]
            base_pos = torch.arange(Nb, device=device, dtype=torch.long).expand(NUM_LOOPS, NUM_HEADS, Nb).contiguous()
            sz = 0
            for l in range(NUM_LAYERS):
                kl = torch.stack([kv_all[b][l][r][0] for r in range(NUM_LOOPS)], dim=0)
                vl = torch.stack([kv_all[b][l][r][1] for r in range(NUM_LOOPS)], dim=0)
                scl = scores_all_b[b][l].clone()
                ql = queries_all_b[b][l][..., -win:, :].clone() if win > 0 else None
                t_st = ({nm: calibration[nm][l] for nm in ('q_real', 'q_imag', 'q_abs')} if algo == 'triattention' else None)
                t_om = (calibration['omega'] if algo == 'triattention' else None)
                kc, vc, scc, posc = compress_layer_bound(algo, cap_div, kl, vl, scl, base_pos.clone(), ql, Nb, t_st, t_om)
                del kl, vl, scl
                sz = kc.shape[2]
                K_buf[l][si, :, :, :sz, :].copy_(kc)
                V_buf[l][si, :, :, :sz, :].copy_(vc)
                SC_buf[l][si, :, :, :sz].copy_(scc)
                POS_buf[l][si, :, :, :sz].copy_(posc)
                del kc, vc, scc, posc
                q_states[si][l] = ql
            cur_sizes[si] = sz

        bufs = packed.alloc_decode_buffers(Bs, device)
        cur_q = ([torch.empty((Bs, NUM_LOOPS, NUM_HEADS, 1, HEAD_DIM), device=device, dtype=torch.bfloat16)
                  for _ in range(NUM_LAYERS)] if win > 0 else None)
        cur_tok = [int(init_logits_b[b][:, -1].argmax(-1).item()) for b in sub]
        gens = [[] for _ in range(Bs)]
        ns = [N_list[b] for b in sub]
        mgs = [mg_list[b] for b in sub]
        untils = [un_list[b] for b in sub]
        active = [True] * Bs

        b_arange = torch.arange(Bs, device=device, dtype=torch.long)
        tok_cpu = torch.zeros((Bs, 1), dtype=torch.long)
        pos_cpu = torch.zeros((Bs, 1), dtype=torch.long)
        wp_cpu = torch.zeros((Bs,), dtype=torch.long)
        tok_gpu = torch.zeros((Bs, 1), device=device, dtype=torch.long)
        pos_gpu = torch.zeros((Bs, 1), device=device, dtype=torch.long)
        wp_gpu = torch.zeros((Bs,), device=device, dtype=torch.long)

        max_steps = max(mgs)
        for _ in range(max_steps):
            any_need_next = False
            for si in range(Bs):
                if not active[si]:
                    continue
                tid = cur_tok[si]
                gens[si].append(tid)
                if tid in eos or len(gens[si]) >= mgs[si]:
                    active[si] = False
                    continue
                if untils[si]:
                    txt = tokenizer.decode(gens[si], skip_special_tokens=False)
                    if any(u and u in txt for u in untils[si]):
                        active[si] = False
                        continue
                any_need_next = True
            if not any_need_next:
                break

            M = max(cur_sizes[si] + 1 for si in range(Bs) if active[si])
            mask_cpu = torch.zeros((Bs, 1, 1, M), dtype=torch.bool)
            for si in range(Bs):
                if active[si]:
                    tok_cpu[si, 0] = cur_tok[si]
                    pos_cpu[si, 0] = ns[si]
                    wp_cpu[si] = cur_sizes[si]
                    mask_cpu[si, 0, 0, :cur_sizes[si] + 1] = True
                else:
                    tok_cpu[si, 0] = 0
                    pos_cpu[si, 0] = 0
                    wp_cpu[si] = max_cap - 1
                    mask_cpu[si, 0, 0, 0] = True
            tok_gpu.copy_(tok_cpu, non_blocking=True)
            pos_gpu.copy_(pos_cpu, non_blocking=True)
            wp_gpu.copy_(wp_cpu, non_blocking=True)
            attn_mask = mask_cpu.to(device, non_blocking=True)

            if algo == 'h2o':
                for si in range(Bs):
                    if active[si]:
                        cs = cur_sizes[si]
                        for l in range(NUM_LAYERS):
                            SC_buf[l][si, :, :, cs].zero_()

            h_c = packed.embed_tokens(tok_gpu).clone()
            c_c, s_c = packed.rotary_emb(h_c, pos_gpu)
            for r in range(NUM_LOOPS):
                for l in range(NUM_LAYERS):
                    q, k, v = packed.decode_layer_pre_attn(l, h_c, c_c, s_c, bufs)
                    K_buf[l][b_arange, r, :, wp_gpu, :] = k[:, :, 0, :]
                    V_buf[l][b_arange, r, :, wp_gpu, :] = v[:, :, 0, :]
                    if win > 0:
                        cur_q[l][:, r].copy_(q)
                    kv_k = K_buf[l][:, r, :, :M, :]
                    kv_v = V_buf[l][:, r, :, :M, :]
                    if algo == 'h2o':
                        sc_attn = torch.matmul(q, kv_k.transpose(-1, -2)) * packed.scaling
                        sc_attn.masked_fill_(~attn_mask, float('-inf'))
                        w = torch.softmax(sc_attn, dim=-1, dtype=torch.float32).to(torch.bfloat16)
                        SC_buf[l][:, r, :, :M].add_(w[:, :, 0, :])
                        o = torch.matmul(w, kv_v).transpose(1, 2).contiguous()
                    else:
                        o = F.scaled_dot_product_attention(q, kv_k, kv_v, attn_mask=attn_mask, is_causal=False).transpose(1, 2).contiguous()
                    h_c = packed.decode_layer_post_attn(l, h_c, o, bufs)
                fused_rmsnorm(h_c, packed.final_norm_w, packed.eps, out=h_c)
            next_toks = torch.matmul(h_c, packed.lm_head_w.t())[:, -1].argmax(-1).tolist()

            for si in range(Bs):
                if not active[si]:
                    continue
                old_sz = cur_sizes[si]
                new_sz = old_sz + 1
                ns[si] += 1
                for l in range(NUM_LAYERS):
                    POS_buf[l][si, :, :, old_sz].fill_(ns[si] - 1)
                    if win > 0:
                        q_states[si][l] = torch.cat((q_states[si][l], cur_q[l][si]), dim=2)[..., -win:, :].contiguous()
                cur_sizes[si] = new_sz
                cap_now = max(1, ns[si] // cap_div)
                if new_sz > cap_now:
                    for l in range(NUM_LAYERS):
                        t_st = ({nm: calibration[nm][l] for nm in ('q_real', 'q_imag', 'q_abs')} if algo == 'triattention' else None)
                        t_om = (calibration['omega'] if algo == 'triattention' else None)
                        kc, vc, scc, posc = compress_layer_bound(
                            algo, cap_div,
                            K_buf[l][si, :, :, :new_sz, :], V_buf[l][si, :, :, :new_sz, :],
                            SC_buf[l][si, :, :, :new_sz], POS_buf[l][si, :, :, :new_sz],
                            q_states[si][l], ns[si], t_st, t_om,
                        )
                        K_buf[l][si, :, :, :cap_now, :].copy_(kc)
                        V_buf[l][si, :, :, :cap_now, :].copy_(vc)
                        SC_buf[l][si, :, :, :cap_now].copy_(scc)
                        POS_buf[l][si, :, :, :cap_now].copy_(posc)
                    cur_sizes[si] = cap_now
                cur_tok[si] = int(next_toks[si])

        per_sec = round((time.perf_counter() - t_a) / max(1, Bs), 3)
        pld = 1.0 / float(cap_div)
        for si, b in enumerate(sub):
            it = chunk[b][0]
            results[b][m] = dict(
                idx=it['idx'], doc_id=it['doc_id'], task=it['task'], subtask=it['subtask'],
                method=m, prompt_tokens=N_list[b], gen_tokens=len(gens[si]),
                text=tokenizer.decode(gens[si], skip_special_tokens=True),
                actual_pre_payload=pld, actual_end_payload=pld,
                seconds=per_sec,
            )
        del K_buf, V_buf, SC_buf, POS_buf, q_states, cur_q, bufs

    del kv_all, scores_all_b, queries_all_b, init_logits_b
    return results


# ==============================================================================
# 3. Head-A2KV v3 Per-Request Payload-Matched Runner (for FlashLoop & LoopKV alignment!)
# ==============================================================================
@torch.inference_mode()
def run_aligned_v3_item(
    packed: PackedOuroBackbone,
    tokenizer,
    eos: set,
    it: dict,
    pre_br: float,
    fin_br: float,
    arm_name: str,
    omp_threads: int,
    short_eng_box: list,   # [engine_or_None, cap_len]
) -> dict:
    """Run exact frozen Head-A2KV v3 matched 1-to-1 to a baseline's per-request (pre_br, fin_br)."""
    t0 = time.perf_counter()
    device = packed.lm_head_w.device
    ids = torch.tensor([it['context_ids']], device=device, dtype=torch.long)
    tail_ids = list(it.get('tail_ids', []))
    N = ids.shape[1]
    is_long = (N >= LONG_THRESH)
    obs_w = 64 if is_long else None
    max_gen = int(it['max_gen'])
    until = list(it.get('until', []))
    tot_len = N + len(tail_ids) + max_gen + 4

    sh = extract_shared_head_v2_prefill(packed, ids, obs_window=obs_w, omp_threads=omp_threads)

    # Exact frozen fl_v3_champ policy (zero new hyperparameters!)
    if not is_long:
        if pre_br >= 0.999 and fin_br >= 0.999:
            rkw = dict(
                budget_ratio=1.0, prefill_budget_ratio=1.0,
                evict_mode='none', global_live_cap=1.0, adaptive_tau=None,
                l0_dual=False, l0_noev=False, l0_boost=1.0,
                paired_kv=False, vnest_kv=False, v_cent123_k1=False,
                anchor_mode='R3', use_loop_w=False, k_scale=1.0, l3_boost=1.0,
                metric_nearest=True, sink_tokens=0, recent_frac=0.0, recent_min=0,
                a2_weight='mass', a2_peak_beta=0.0, peak_pool_k=1, stats_stride=999999,
            )
            ci = 999999
        else:
            is_low = (fin_br < 0.30)
            rkw = dict(
                budget_ratio=min(1.0, fin_br), prefill_budget_ratio=min(1.0, pre_br),
                evict_mode='global_peak' if is_low else 'none',
                global_live_cap=0.94, adaptive_tau=None,
                l0_dual=True, l0_noev=(not is_low), l0_boost=1.0,
                paired_kv=is_low, vnest_kv=False, v_cent123_k1=is_low,
                anchor_mode='ha23' if is_low else ('R3' if pre_br >= 0.40 else 'kv_ha23'),
                use_loop_w=True, k_scale=0.5, l3_boost=1.0, metric_nearest=True,
                sink_tokens=4, recent_frac=0.15, recent_min=12,
                a2_weight='mass', a2_peak_beta=0.0, peak_pool_k=1, stats_stride=1,
            )
            ci = 32
    else:
        # Physical avg_k >= 1.5 threshold: at tau=0.99 (live~48%), br>=0.18 keeps avg_k = 4*br/0.48 >= 1.50
        # and utilizes 100% of the matched KV budget; only drop to tau=0.95 below 0.18 (e.g., FlashLoop ~0.15).
        tau_l = 0.95 if fin_br < 0.18 else 0.99
        rkw = dict(
            budget_ratio=min(1.0, fin_br), prefill_budget_ratio=min(1.0, pre_br),
            evict_mode='tau', global_live_cap=1.0, adaptive_tau=tau_l,
            l0_dual=True, l0_noev=False, l0_boost=1.0,
            paired_kv=False, vnest_kv=False, v_cent123_k1=False,
            anchor_mode='kv_ha23', use_loop_w=False, k_scale=1.0, l3_boost=1.0,
            metric_nearest=True, sink_tokens=4, recent_frac=0.05, recent_min=64,
            a2_weight='mass_peak', a2_peak_beta=0.50, peak_pool_k=15, stats_stride=4,
        )
        ci = 32

    # Reuse persistent engine for short/medium items <= 5120
    if tot_len <= 5120:
        need_cap = 3072 if tot_len <= 3072 else 5120
        if short_eng_box[0] is None or short_eng_box[1] < need_cap:
            if short_eng_box[0] is not None:
                short_eng_box[0].close()
                short_eng_box[0] = None
                torch.cuda.empty_cache()
            short_eng_box[0] = HeadA2KVv3Engine(
                packed, batch_size=1, max_len=need_cap, budget_ratio=1.0,
                evict_mode='none', l0_dual=False, paired_kv=False,
                compress_interval=32, stats_stride=1, omp_threads=omp_threads,
            )
            short_eng_box[1] = need_cap
        eng = short_eng_box[0]
        eng.compress_interval = ci
        eng.reset_for_arm(**rkw)
        own_eng = False
        use_graph = True
    else:
        eng = HeadA2KVv3Engine(
            packed, batch_size=1, max_len=tot_len,
            budget_ratio=rkw['budget_ratio'], prefill_budget_ratio=rkw['prefill_budget_ratio'],
            evict_mode=rkw['evict_mode'], global_live_cap=rkw['global_live_cap'],
            adaptive_tau=rkw['adaptive_tau'], l0_dual=rkw['l0_dual'], l0_noev=rkw['l0_noev'],
            paired_kv=rkw['paired_kv'], vnest_kv=False, v_cent123_k1=rkw['v_cent123_k1'],
            anchor_mode=rkw['anchor_mode'], use_loop_w=rkw['use_loop_w'], k_scale=rkw['k_scale'],
            metric_nearest=True, recent_frac=rkw['recent_frac'], recent_min=rkw['recent_min'],
            sink_tokens=rkw['sink_tokens'], a2_weight=rkw['a2_weight'], a2_peak_beta=rkw['a2_peak_beta'],
            obs_window=obs_w, peak_pool_k=rkw['peak_pool_k'],
            compress_interval=ci, stats_stride=rkw['stats_stride'], omp_threads=omp_threads,
        )
        own_eng = True
        use_graph = (max_gen > 128)

    lg = eng.load_from_shared_prefill(sh)
    pre_pld = eng.resident_kv_bytes() / float(FULL_BYTES_PER_TOK * N)
    pre_lv = eng.avg_live_frac()
    for tid_t in tail_ids:
        lg = eng.decode_step(torch.tensor([[tid_t]], device=device, dtype=torch.long), use_graph=use_graph)
    tok = lg[:, -1].argmax(-1, keepdim=True)
    gen = []
    for step in range(max_gen):
        tid = int(tok.item())
        gen.append(tid)
        if tid in eos:
            break
        if until:
            txt = tokenizer.decode(gen, skip_special_tokens=False)
            if any(u and u in txt for u in until):
                break
        if step + 1 < max_gen:
            lg = eng.decode_step(tok, use_graph=use_graph)
            tok = lg[:, -1].argmax(-1, keepdim=True)
    end_pld = eng.resident_kv_bytes() / float(FULL_BYTES_PER_TOK * max(1, eng.n))
    end_lv = eng.avg_live_frac()
    text = tokenizer.decode(gen, skip_special_tokens=True)

    rec = dict(
        idx=it['idx'], doc_id=it['doc_id'], task=it['task'], subtask=it['subtask'],
        method=arm_name, mode='long' if is_long else 'short',
        prompt_tokens=N + len(tail_ids), gen_tokens=len(gen), text=text,
        target_pre_br=round(pre_br, 5), target_fin_br=round(fin_br, 5),
        actual_pre_payload=round(pre_pld, 5), actual_end_payload=round(end_pld, 5),
        prefill_live_pct=round(100.0 * pre_lv, 2), end_live_pct=round(100.0 * end_lv, 2),
        seconds=round(time.perf_counter() - t0, 3),
    )
    if own_eng:
        eng.close()
        del eng
    del sh
    if N >= 4096:
        _trim_host()
        torch.cuda.empty_cache()
    return rec


# ==============================================================================
# Worker Loop
# ==============================================================================
@torch.inference_mode()
def run_worker(
    datasets_list: list[str],
    suite: str,
    lb2_mode: str,
    worker_id: int,
    num_workers: int,
    omp_threads: int,
    only_baseline: bool = False,
    only_aligned: bool = False,
):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True, local_files_only=True)

    fl_engine = None
    packed = None
    eos = None
    calibration = None
    loopkv_runner = None

    if suite == 'flashloop' and not only_aligned:
        fl_up = IP / 'flashloop_eval/upstream'
        sys.path.insert(0, str(fl_up))
        from flashloop import FlashLoopConfig, FlashLoopEngine
        from run_flashloop_baseline import measure as fl_measure
        fl_engine = FlashLoopEngine.from_pretrained(
            str(MODEL_DIR), config=FlashLoopConfig(kv_reader_backend='triton_row')
        )
        cfg = fl_engine.model.config
        fl_dense_per_tok = cfg.total_ut_steps * cfg.num_hidden_layers * 2 * cfg.num_key_value_heads * cfg.head_dim * 2
        e = fl_engine.model.generation_config.eos_token_id
        eos = set(e if isinstance(e, list) else [e])

    if not (suite == 'flashloop' and only_baseline):
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_DIR, trust_remote_code=True, local_files_only=True,
            dtype=torch.bfloat16, attn_implementation='sdpa',
        ).cuda().eval()
        packed = PackedOuroBackbone(model, free_unpacked=True)
        e = model.generation_config.eos_token_id
        eos = set(e if isinstance(e, list) else [e])

    if suite in ('pruning50', 'pruning75', 'pruning_both'):
        cal_raw = torch.load(IP / 'motivation_pruning_40_50/ouro_tri_calibration.pt', map_location='cpu', weights_only=True)
        calibration = {k: v.to('cuda') for k, v in cal_raw.items() if torch.is_tensor(v)}

    if suite in ('loopkv', 'loopkv_r'):
        plan_path = CACHE_DIR / 'loopkv_ouro_plan.json'
        assert plan_path.exists(), f'Run profile_loopkv_ouro.py first to create {plan_path}'
        plan_all = json.loads(plan_path.read_text())
        pkey = 'loopkv_m' if suite == 'loopkv' else 'loopkv_r'
        loopkv_runner = LoopKVRunner(packed, plan_all[pkey], use_v_precision=True)

    short_eng_box = [None, 0]
    batched_reuse_eng = None

    for ds in datasets_list:
        items = load_any_dataset(ds, lb2_mode=lb2_mode)
        sorted_items = sorted(items, key=lambda it: -(len(it['context_ids']) + len(it.get('tail_ids', [])) + it['max_gen']))
        my_items = [it for k, it in enumerate(sorted_items) if k % num_workers == worker_id]

        if suite == 'reuse':
            methods = ['fts', 'first_loop', 'last_loop', 'averaged']
        elif suite == 'pruning50':
            methods = ['h2o', 'snapkv_d', 'rkv', 'triattention']
        elif suite == 'pruning75':
            methods = ['h2o_75', 'snapkv_d_75', 'rkv_75', 'triattention_75']
        elif suite == 'pruning_both':
            methods = ['h2o', 'snapkv_d', 'rkv', 'triattention', 'h2o_75', 'snapkv_d_75', 'rkv_75', 'triattention_75']
        elif suite == 'flashloop':
            methods = []
            if not only_aligned: methods.append('flashloop')
            if not only_baseline: methods.append('fl_v3_champ')
        elif suite == 'loopkv':
            methods = []
            if not only_aligned: methods.append('loopkv_m')
            if not only_baseline: methods.append('loopkv_v3_champ')
        elif suite == 'loopkv_r':
            methods = []
            if not only_aligned: methods.append('loopkv_r')
            if not only_baseline: methods.append('loopkv_r_v3_champ')
        else:
            raise ValueError(suite)

        for m in methods:
            (RESULTS_ROOT / ds / m).mkdir(parents=True, exist_ok=True)

        done_local = 0
        t_ds = time.perf_counter()

        # Fast B=12 CUDA-Graph batched path for short reuse datasets (BBH, ARC-C, MATH Level 5, etc.)
        if suite == 'reuse':
            short_pending = []
            long_pending = []
            for it in my_items:
                idx = it['idx']
                miss = [m for m in methods if not (RESULTS_ROOT / ds / m / f'{idx:04d}.json').exists()]
                if not miss:
                    done_local += 1
                    continue
                N_it = len(it['context_ids'])
                if (not it.get('tail_ids')) and (N_it + int(it['max_gen']) + 2 <= REUSE_SHORT_CAP):
                    short_pending.append((it, miss))
                else:
                    long_pending.append((it, miss))

            if short_pending:
                if batched_reuse_eng is None:
                    batched_reuse_eng = PersistentBatchedAllReuseEngine(packed, batch_size=REUSE_BATCH_SIZE, cap_len=REUSE_SHORT_CAP)
                for b0 in range(0, len(short_pending), REUSE_BATCH_SIZE):
                    chunk = short_pending[b0:b0 + REUSE_BATCH_SIZE]
                    t0 = time.perf_counter()
                    r0_list, r3_list, avg_list, lg_list = [], [], [], []
                    N_list, mg_list, un_list = [], [], []
                    need_arms = set()
                    for it, miss in chunk:
                        ids_t = torch.tensor([it['context_ids']], device='cuda', dtype=torch.long)
                        kr0, kr3, kavg, lg = shared_prefill_reuse_all(packed, ids_t)
                        r0_list.append(kr0)
                        r3_list.append(kr3)
                        avg_list.append(kavg)
                        lg_list.append(lg)
                        N_list.append(len(it['context_ids']))
                        mg_list.append(int(it['max_gen']))
                        un_list.append(list(it.get('until', [])))
                        need_arms.update(miss)

                    for arm in ('fts', 'first_loop', 'last_loop', 'averaged'):
                        if arm not in need_arms:
                            continue
                        t_a = time.perf_counter()
                        if arm == 'fts':
                            texts, gens = batched_reuse_eng.decode_batch(
                                'fts', tokenizer, eos, r0_list, r3_list, lg_list, N_list, mg_list, un_list
                            )
                        elif arm == 'first_loop':
                            texts, gens = batched_reuse_eng.decode_batch(
                                'first_loop', tokenizer, eos, r0_list, None, lg_list, N_list, mg_list, un_list
                            )
                        elif arm == 'last_loop':
                            texts, gens = batched_reuse_eng.decode_batch(
                                'last_loop', tokenizer, eos, r3_list, None, lg_list, N_list, mg_list, un_list
                            )
                        else:
                            texts, gens = batched_reuse_eng.decode_batch(
                                'averaged', tokenizer, eos, avg_list, None, lg_list, N_list, mg_list, un_list
                            )
                        per_sec = round((time.perf_counter() - t_a) / max(1, len(chunk)), 3)
                        pld = 0.50 if arm == 'fts' else 0.25
                        for bi, (it, miss) in enumerate(chunk):
                            if arm not in miss:
                                continue
                            idx = it['idx']
                            rec = dict(
                                idx=idx, doc_id=it['doc_id'], task=it['task'], subtask=it['subtask'],
                                method=arm, prompt_tokens=N_list[bi], gen_tokens=len(gens[bi]), text=texts[bi],
                                actual_pre_payload=pld, actual_end_payload=pld, seconds=per_sec,
                            )
                            dst = RESULTS_ROOT / ds / arm / f'{idx:04d}.json'
                            tmp = dst.with_suffix('.tmp')
                            tmp.write_text(json.dumps(rec, ensure_ascii=False))
                            tmp.replace(dst)
                    del r0_list, r3_list, avg_list, lg_list
                    done_local += len(chunk)
                    if worker_id == 0 and (done_local % 48 < REUSE_BATCH_SIZE or done_local == len(my_items)):
                        print(
                            f'  [W{worker_id}] reuse-batched {ds} {done_local}/{len(my_items)} '
                            f'(B={len(chunk)}, {time.perf_counter()-t0:.1f}s, elapsed={time.perf_counter()-t_ds:.0f}s)',
                            flush=True,
                        )

            if long_pending:
                if batched_reuse_eng is not None and any(len(it['context_ids']) >= 8192 for it, _ in long_pending):
                    del batched_reuse_eng
                    batched_reuse_eng = None
                    gc.collect()
                    torch.cuda.empty_cache()
                for it, miss in long_pending:
                    t0 = time.perf_counter()
                    idx = it['idx']
                    N = len(it['context_ids'])
                    recs = run_reuse_item(packed, tokenizer, eos, it, miss)
                    for m, rec in recs.items():
                        dst = RESULTS_ROOT / ds / m / f'{idx:04d}.json'
                        tmp = dst.with_suffix('.tmp')
                        tmp.write_text(json.dumps(rec, ensure_ascii=False))
                        tmp.replace(dst)
                    if N >= 4096:
                        _trim_host()
                        torch.cuda.empty_cache()
                    done_local += 1
                    if (worker_id == 0 and (done_local % 10 == 0 or done_local == len(my_items) or N >= 8192)) or done_local == len(my_items):
                        print(
                            f'  [W{worker_id}] reuse {ds} {done_local}/{len(my_items)} '
                            f'(N={N}, {time.perf_counter()-t0:.1f}s, elapsed={time.perf_counter()-t_ds:.0f}s)',
                            flush=True,
                        )
            continue

        # Fast B=16 batched-backbone path for short pruning datasets (GSM8K, MATH-500, ARC-C, MATH-L5, BBH!)
        if suite in ('pruning50', 'pruning75', 'pruning_both'):
            short_pending = []
            long_pending = []
            for it in my_items:
                idx = it['idx']
                miss = [m for m in methods if not (RESULTS_ROOT / ds / m / f'{idx:04d}.json').exists()]
                if not miss:
                    done_local += 1
                    continue
                N_it = len(it['context_ids'])
                if (not it.get('tail_ids')) and (N_it + int(it['max_gen']) + 2 <= PRUNE_SHORT_CAP):
                    short_pending.append((it, miss))
                else:
                    long_pending.append((it, miss))

            if short_pending:
                # Dynamic safe batch size: B=16 when max_cap <= 768 (e.g. GSM8K/BBH/ARC-C), B=8 on longer 50% items
                i_ptr = 0
                while i_ptr < len(short_pending):
                    it0 = short_pending[i_ptr][0]
                    est_len = len(it0['context_ids']) + int(it0['max_gen']) + 2
                    bs_now = 8 if (suite in ('pruning50', 'pruning_both') and est_len > 1536) else PRUNE_BATCH_SIZE
                    chunk = short_pending[i_ptr:i_ptr + bs_now]
                    i_ptr += len(chunk)
                    t0 = time.perf_counter()
                    batch_recs = run_pruning_batch_short(packed, tokenizer, eos, chunk, calibration)
                    for (it, _), recs in zip(chunk, batch_recs):
                        idx = it['idx']
                        for m, rec in recs.items():
                            dst = RESULTS_ROOT / ds / m / f'{idx:04d}.json'
                            tmp = dst.with_suffix('.tmp')
                            tmp.write_text(json.dumps(rec, ensure_ascii=False))
                            tmp.replace(dst)
                    done_local += len(chunk)
                    if worker_id == 0 and (done_local % 32 < len(chunk) or done_local == len(my_items)):
                        print(
                            f'  [W{worker_id}] {suite}-batched {ds} {done_local}/{len(my_items)} '
                            f'(B={len(chunk)}, {time.perf_counter()-t0:.1f}s, elapsed={time.perf_counter()-t_ds:.0f}s)',
                            flush=True,
                        )
            for it, miss in long_pending:
                t0 = time.perf_counter()
                idx = it['idx']
                N = len(it['context_ids'])
                recs = run_pruning_item(packed, tokenizer, eos, it, miss, calibration)
                for m, rec in recs.items():
                    dst = RESULTS_ROOT / ds / m / f'{idx:04d}.json'
                    tmp = dst.with_suffix('.tmp')
                    tmp.write_text(json.dumps(rec, ensure_ascii=False))
                    tmp.replace(dst)
                if N >= 4096:
                    _trim_host()
                    torch.cuda.empty_cache()
                done_local += 1
                if (worker_id == 0 and (done_local % 10 == 0 or done_local == len(my_items) or N >= 8192)) or done_local == len(my_items):
                    print(
                        f'  [W{worker_id}] {suite} {ds} {done_local}/{len(my_items)} '
                        f'(N={N}, {time.perf_counter()-t0:.1f}s, elapsed={time.perf_counter()-t_ds:.0f}s)',
                        flush=True,
                    )
            continue

        # Fast B=10 batched-backbone path for LoopKV baseline on short datasets (ARC-C, MATH-L5, BBH, Thinking!)
        if suite in ('loopkv', 'loopkv_r') and not only_aligned:
            b_arm = 'loopkv_m' if suite == 'loopkv' else 'loopkv_r'
            v_arm = 'loopkv_v3_champ' if suite == 'loopkv' else 'loopkv_r_v3_champ'
            short_lkv = []
            for it in my_items:
                idx = it['idx']
                b_dst = RESULTS_ROOT / ds / b_arm / f'{idx:04d}.json'
                if (not b_dst.exists()) and (not it.get('tail_ids')) and (len(it['context_ids']) + int(it['max_gen']) + 2 <= 4384):
                    short_lkv.append(it)
            if short_lkv:
                done_b = 0
                i_l = 0
                while i_l < len(short_lkv):
                    est_l = len(short_lkv[i_l]['context_ids']) + int(short_lkv[i_l]['max_gen'])
                    lkv_bs = 4 if est_l > 2048 else (6 if est_l > 1200 else 10)
                    chunk = short_lkv[i_l:i_l + lkv_bs]
                    i_l += len(chunk)
                    t0 = time.perf_counter()
                    res_list = loopkv_runner.generate_batch(chunk, tokenizer, eos)
                    for it, res_lkv in zip(chunk, res_list):
                        idx = it['idx']
                        b_dst = RESULTS_ROOT / ds / b_arm / f'{idx:04d}.json'
                        rec_lkv = dict(
                            idx=idx, doc_id=it['doc_id'], task=it['task'], subtask=it['subtask'],
                            method=b_arm, **res_lkv,
                        )
                        tmp = b_dst.with_suffix('.tmp')
                        tmp.write_text(json.dumps(rec_lkv, ensure_ascii=False))
                        tmp.replace(b_dst)
                    done_b += len(chunk)
                    if worker_id == 0 and (done_b % 30 < len(chunk) or done_b == len(short_lkv)):
                        print(
                            f'  [W{worker_id}] {suite}-batched-base {ds} {done_b}/{len(short_lkv)} '
                            f'(B={len(chunk)}, {time.perf_counter()-t0:.1f}s, elapsed={time.perf_counter()-t_ds:.0f}s)',
                            flush=True,
                        )

        for it in my_items:
            idx = it['idx']
            missing = [m for m in methods if not (RESULTS_ROOT / ds / m / f'{idx:04d}.json').exists()]
            if not missing:
                done_local += 1
                continue
            t0 = time.perf_counter()
            N = len(it['context_ids'])

            if suite == 'reuse':
                recs = run_reuse_item(packed, tokenizer, eos, it, missing)
                for m, rec in recs.items():
                    dst = RESULTS_ROOT / ds / m / f'{idx:04d}.json'
                    tmp = dst.with_suffix('.tmp')
                    tmp.write_text(json.dumps(rec, ensure_ascii=False))
                    tmp.replace(dst)

            elif suite in ('pruning50', 'pruning75', 'pruning_both'):
                recs = run_pruning_item(packed, tokenizer, eos, it, missing, calibration)
                for m, rec in recs.items():
                    dst = RESULTS_ROOT / ds / m / f'{idx:04d}.json'
                    tmp = dst.with_suffix('.tmp')
                    tmp.write_text(json.dumps(rec, ensure_ascii=False))
                    tmp.replace(dst)

            elif suite == 'flashloop':
                fl_dst = RESULTS_ROOT / ds / 'flashloop' / f'{idx:04d}.json'
                if 'flashloop' in missing:
                    t_f = time.perf_counter()
                    fl_engine.reset()
                    logits = fl_engine.prefill(torch.tensor([it['context_ids']], device='cuda')).logits
                    pre_m = fl_measure(fl_engine.state, fl_dense_per_tok)
                    fin_m = pre_m
                    for tid_t in it.get('tail_ids', []):
                        logits = fl_engine.decode(torch.tensor([[tid_t]], device='cuda')).logits
                        fin_m = fl_measure(fl_engine.state, fl_dense_per_tok)
                    gen = []
                    for step in range(it['max_gen']):
                        nt = logits.argmax(dim=-1, keepdim=True)
                        tid = int(nt.item())
                        gen.append(tid)
                        if tid in eos:
                            break
                        if it['until']:
                            txt = tokenizer.decode(gen, skip_special_tokens=False)
                            if any(u and u in txt for u in it['until']):
                                break
                        if step + 1 < it['max_gen']:
                            logits = fl_engine.decode(nt).logits
                            fin_m = fl_measure(fl_engine.state, fl_dense_per_tok)
                    pre_br = float(pre_m['payload_bytes']) / float(pre_m['full_bytes'])
                    fin_br = float(fin_m['payload_bytes']) / float(fin_m['full_bytes'])
                    rec_fl = dict(
                        idx=idx, doc_id=it['doc_id'], task=it['task'], subtask=it['subtask'],
                        method='flashloop', prompt_tokens=N + len(it.get('tail_ids', [])), gen_tokens=len(gen),
                        text=tokenizer.decode(gen, skip_special_tokens=True),
                        flash_pre_br=round(pre_br, 6), flash_fin_br=round(fin_br, 6),
                        actual_pre_payload=round(pre_br, 5), actual_end_payload=round(fin_br, 5),
                        seconds=round(time.perf_counter() - t_f, 3),
                    )
                    tmp = fl_dst.with_suffix('.tmp')
                    tmp.write_text(json.dumps(rec_fl, ensure_ascii=False))
                    tmp.replace(fl_dst)
                    fl_engine.reset()
                    if N >= 4096:
                        torch.cuda.empty_cache()

                if 'fl_v3_champ' in missing:
                    assert fl_dst.exists(), f'Missing flashloop record {fl_dst} for Protocol A alignment'
                    fl_r = json.loads(fl_dst.read_text())
                    rec_v3 = run_aligned_v3_item(
                        packed, tokenizer, eos, it,
                        float(fl_r['flash_pre_br']), float(fl_r['flash_fin_br']),
                        'fl_v3_champ', omp_threads, short_eng_box,
                    )
                    rec_v3['flash_pre_br'] = fl_r['flash_pre_br']
                    rec_v3['flash_fin_br'] = fl_r['flash_fin_br']
                    dst = RESULTS_ROOT / ds / 'fl_v3_champ' / f'{idx:04d}.json'
                    tmp = dst.with_suffix('.tmp')
                    tmp.write_text(json.dumps(rec_v3, ensure_ascii=False))
                    tmp.replace(dst)

            elif suite in ('loopkv', 'loopkv_r'):
                b_arm = 'loopkv_m' if suite == 'loopkv' else 'loopkv_r'
                v_arm = 'loopkv_v3_champ' if suite == 'loopkv' else 'loopkv_r_v3_champ'
                b_dst = RESULTS_ROOT / ds / b_arm / f'{idx:04d}.json'
                if b_arm in missing:
                    res_lkv = loopkv_runner.generate(
                        it['context_ids'], list(it.get('tail_ids', [])),
                        int(it['max_gen']), list(it.get('until', [])), tokenizer, eos,
                    )
                    rec_lkv = dict(
                        idx=idx, doc_id=it['doc_id'], task=it['task'], subtask=it['subtask'],
                        method=b_arm, **res_lkv,
                    )
                    tmp = b_dst.with_suffix('.tmp')
                    tmp.write_text(json.dumps(rec_lkv, ensure_ascii=False))
                    tmp.replace(b_dst)
                    if N >= 4096:
                        torch.cuda.empty_cache()

                if v_arm in missing:
                    assert b_dst.exists(), f'Missing {b_arm} record {b_dst} for LoopKV alignment'
                    lkv_r = json.loads(b_dst.read_text())
                    rec_v3 = run_aligned_v3_item(
                        packed, tokenizer, eos, it,
                        float(lkv_r['loopkv_pre_br']), float(lkv_r['loopkv_fin_br']),
                        v_arm, omp_threads, short_eng_box,
                    )
                    rec_v3['loopkv_pre_br'] = lkv_r['loopkv_pre_br']
                    rec_v3['loopkv_fin_br'] = lkv_r['loopkv_fin_br']
                    dst = RESULTS_ROOT / ds / v_arm / f'{idx:04d}.json'
                    tmp = dst.with_suffix('.tmp')
                    tmp.write_text(json.dumps(rec_v3, ensure_ascii=False))
                    tmp.replace(dst)

            if N >= 4096:
                _trim_host()
                torch.cuda.empty_cache()
            done_local += 1
            if (worker_id == 0 and (done_local % 10 == 0 or done_local == len(my_items) or N >= 8192)) or done_local == len(my_items):
                print(
                    f'  [W{worker_id}] {suite} {ds} {done_local}/{len(my_items)} '
                    f'(N={N}, {time.perf_counter()-t0:.1f}s, elapsed={time.perf_counter()-t_ds:.0f}s)',
                    flush=True,
                )

    if short_eng_box[0] is not None:
        short_eng_box[0].close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--suite', type=str, required=True,
                    choices=('reuse', 'pruning50', 'pruning75', 'pruning_both', 'flashloop', 'loopkv', 'loopkv_r'))
    ap.add_argument('--datasets', type=str, required=True)
    ap.add_argument('--lb2_mode', type=str, default='direct_tail')
    ap.add_argument('--gpus', type=str, default='0,1,2,3,4,5,6,7')
    ap.add_argument('--workers_per_gpu', type=int, default=1)
    ap.add_argument('--omp_threads', type=int, default=8)
    ap.add_argument('--only_baseline', action='store_true')
    ap.add_argument('--only_aligned', action='store_true')
    ap.add_argument('--worker', type=int, default=-1)
    ap.add_argument('--workers', type=int, default=8)
    args = ap.parse_args()

    ds_list = [x.strip() for x in args.datasets.split(',') if x.strip()]
    if args.worker >= 0:
        run_worker(
            ds_list, args.suite, args.lb2_mode, args.worker, args.workers, args.omp_threads,
            only_baseline=args.only_baseline, only_aligned=args.only_aligned,
        )
        return

    for ds in ds_list:
        if ds not in ORIG_DATASETS:
            build_manifest(ds, force=False, lb2_mode=args.lb2_mode)

    gpu_list = [g.strip() for g in args.gpus.split(',') if g.strip()]
    worker_gpus = [g for g in gpu_list for _ in range(args.workers_per_gpu)]
    n_workers = len(worker_gpus)
    omp_per_worker = min(args.omp_threads, max(2, 96 // max(1, n_workers)))

    t0 = time.perf_counter()
    procs = []
    fl_up = str(IP / 'flashloop_eval/upstream')
    for w, gid in enumerate(worker_gpus):
        env = os.environ.copy()
        env['CUDA_VISIBLE_DEVICES'] = gid
        env['OMP_NUM_THREADS'] = str(omp_per_worker)
        env['OPENBLAS_NUM_THREADS'] = '1'
        env['MKL_NUM_THREADS'] = '1'
        env['NUMEXPR_NUM_THREADS'] = '1'
        env['VECLIB_MAXIMUM_THREADS'] = '1'
        env['OMP_WAIT_POLICY'] = 'PASSIVE'
        env['GOMP_SPINCOUNT'] = '0'
        if args.suite == 'flashloop':
            env['PYTHONPATH'] = fl_up + (':' + env['PYTHONPATH'] if env.get('PYTHONPATH') else '')
        cmd = [
            sys.executable, __file__,
            '--suite', args.suite, '--datasets', args.datasets, '--lb2_mode', args.lb2_mode,
            '--omp_threads', str(omp_per_worker),
            '--worker', str(w), '--workers', str(n_workers),
        ]
        if args.only_baseline: cmd.append('--only_baseline')
        if args.only_aligned: cmd.append('--only_aligned')
        procs.append(subprocess.Popen(cmd, env=env))
    codes = [p.wait() for p in procs]
    if any(codes):
        raise RuntimeError(f'Baseline suite {args.suite} failed: {codes}')

    print(f'\n=== Suite {args.suite} Done ({time.perf_counter()-t0:.1f}s) ===', flush=True)
    for ds in ds_list:
        items = load_any_dataset(ds, lb2_mode=args.lb2_mode)
        if args.suite == 'reuse': ms = ['fts', 'first_loop', 'last_loop', 'averaged']
        elif args.suite == 'pruning50': ms = ['h2o', 'snapkv_d', 'rkv', 'triattention']
        elif args.suite == 'pruning75': ms = ['h2o_75', 'snapkv_d_75', 'rkv_75', 'triattention_75']
        elif args.suite == 'pruning_both': ms = ['h2o', 'snapkv_d', 'rkv', 'triattention', 'h2o_75', 'snapkv_d_75', 'rkv_75', 'triattention_75']
        elif args.suite == 'flashloop': ms = (['flashloop'] if not args.only_aligned else []) + (['fl_v3_champ'] if not args.only_baseline else [])
        elif args.suite == 'loopkv': ms = (['loopkv_m'] if not args.only_aligned else []) + (['loopkv_v3_champ'] if not args.only_baseline else [])
        else: ms = (['loopkv_r'] if not args.only_aligned else []) + (['loopkv_r_v3_champ'] if not args.only_baseline else [])
        for m in ms:
            mdir = RESULTS_ROOT / ds / m
            if ds == 'mbpp_plus':
                score_mbpp_records_inplace(mdir, items, workers=16)
            recs = {int(p.stem): json.loads(p.read_text()) for p in sorted(mdir.glob('*.json'))}
            sc = score_any_records(ds, items, recs)
            print(f'  {ds:18s} | {m:18s} | done={sc["done"]:4d}/{sc["total"]:4d} | score={sc["score"]:6.2f}', flush=True)


if __name__ == '__main__':
    main()
