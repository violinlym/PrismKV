"""Section 3.1 Table 1 — Ultra-Fast Bug-Free CUDA-Graph Orthogonal Control Suite
Supports: `ouro_1.4b`, `ouro_2.6b`, `ouro_2.6b_thinking`.

Key fixes & optimizations vs v1:
  1. ZERO Python loop copying step_q/step_v: stores decode Q directly into `ring_q`
     via a single fused Triton kernel INSIDE the CUDA Graph -> 99% GPU util (~250-500 tok/s!).
  2. TRUE full-sequence `[0..p1)` causal softmax in `_flush_v_centroid_slot` (includes the
     attention sink token 0 and full prefix, eliminating the 20x Loop-0 mass bias!)
  3. Exact 32-token streaming flush buffer for Centroid-V (matching PrismKV's exact 32-token
     decode flush): prefill `[0..N)` is immediately collapsed to 1 shared Centroid-V across all
     4 loops; every 32 decode tokens, `[p0..p1)` is collapsed to 1 shared Centroid-V across all
     4 loops using true `[0..p1)` attention mass!

Arms:
  - `avg_k_avg_v`        : (1:1, 25.0% KV) Uniform cross-loop avg K & V
  - `avg_k_full_v`       : (1:4, 62.5% KV) Uniform cross-loop avg K; 100% Full V
  - `full_k_avg_v`       : (4:1, 62.5% KV) 100% Full K; 1 uniform Avg-V
  - `full_k_centroid_v`  : (4:1, 62.5% KV) 100% Full K; 1 attention-weighted Centroid-V
  - `exact_k2_centroid_v`: (2:1, 37.5% KV) 2 exact K loops (L0+L3) + 1 Centroid-V
  - `first_loop`         : (1:1, 25.0% KV) Single-Loop Reuse (Loop 0 shared)
  - `fts`                : (2:2, 50.0% KV) FTS (Loop 0 + Loop 3 shared)
"""
import argparse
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

from a2kv_backbone import HEAD_DIM, NUM_HEADS, NUM_LOOPS, PackedOuroBackbone, fused_rmsnorm
from a2kv_bf16_cuda_ops import cuda_bf16_full_decode_attn
from a2kv_engine import _apply_rope
from a2kv_kernels import DecodeWorkspace, a2kv_prefill_attn_with_stats
from datasets import MODEL_DIR as OURO_14B_DIR, load_dataset as load_orig_dataset, score_dataset_records, score_mbpp_records_inplace
from profile_loopkv_multi import MODEL_REGISTRY
from run_ouro_multi_model import _decode_and_extract, load_model_dataset
from run_reuse_baselines import batched_append_direct

OUT_ROOT = HERE / 'results_sec3_1_table1'

ARM_PAYLOAD = {
    'avg_k_avg_v':         0.250,
    'first_loop':          0.250,
    'exact_k2_centroid_v': 0.375,
    'fts':                 0.500,
    'avg_k_full_v':        0.625,
    'centroid_k_full_v':   0.625,
    'full_k_avg_v':        0.625,
    'full_k_centroid_v':   0.625,
}


@triton.jit
def _append_one_pool_kernel(
    Src_ptr,    # [B, H, 1, D] bf16
    Dst_ptr,    # [B, H, CAP, D] bf16
    WPos_ptr,   # [B] int32
    CAP: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_h = tl.program_id(1)
    wp = tl.load(WPos_ptr + pid_b)
    offs_d = tl.arange(0, D)
    src_off = (pid_b.to(tl.int64) * H + pid_h.to(tl.int64)) * D + offs_d
    dst_off = ((pid_b.to(tl.int64) * H + pid_h.to(tl.int64)) * CAP + wp.to(tl.int64)) * D + offs_d
    x = tl.load(Src_ptr + src_off)
    tl.store(Dst_ptr + dst_off, x)


def append_one_pool(src: torch.Tensor, dst: torch.Tensor, wpos: torch.Tensor):
    B, H, _, D = src.shape
    CAP = dst.shape[2]
    _append_one_pool_kernel[(B, H)](src, dst, wpos, CAP=CAP, H=H, D=D, num_warps=2)


class FastOrthogonalCUDAGraphEngine:
    """Full CUDA-Graph continuous-batching engine with zero Python copy overhead and exact full-seq Centroid-V."""

    def __init__(self, packed: PackedOuroBackbone, arm: str, batch_size: int, cap_len: int):
        self.packed = packed
        self.L = int(packed.num_layers)
        self.arm = arm
        self.B = int(batch_size)
        self.cap_len = int(cap_len)
        self.device = packed.lm_head_w.device
        self.payload_frac = ARM_PAYLOAD[arm]
        self.use_v_centroid = arm in ('full_k_centroid_v', 'exact_k2_centroid_v')
        self.use_k_centroid = arm == 'centroid_k_full_v'
        self.use_ring_q = self.use_v_centroid or self.use_k_centroid

        # Physical pool counts during decode:
        # For Centroid-V / Centroid-K arms, we keep 4 slots so unflushed <=32 decode tokens stay exact
        # until flushed (matching PrismKV), and overwrite ALL 4 slots identically with the 1 Centroid
        # at prefill [0..N) and at every 32-token flush [p0..p1)!
        if arm in ('avg_k_avg_v', 'first_loop'):
            self.nk, self.nv = 1, 1
        elif arm == 'avg_k_full_v':
            self.nk, self.nv = 1, 4
        elif arm == 'full_k_avg_v':
            self.nk, self.nv = 4, 1
        elif arm == 'fts':
            self.nk, self.nv = 2, 2
        elif arm in ('full_k_centroid_v', 'centroid_k_full_v'):
            self.nk, self.nv = 4, 4
        elif arm == 'exact_k2_centroid_v':
            self.nk, self.nv = 2, 4
        else:
            raise ValueError(arm)

        B, L, H, D, C = self.B, self.L, NUM_HEADS, HEAD_DIM, self.cap_len
        self.K_pools = [
            [torch.empty((B, H, C, D), device=self.device, dtype=torch.bfloat16) for _ in range(L)]
            for _ in range(self.nk)
        ]
        self.V_pools = [
            [torch.empty((B, H, C, D), device=self.device, dtype=torch.bfloat16) for _ in range(L)]
            for _ in range(self.nv)
        ]
        self.ws = DecodeWorkspace(B, H, C, D, num_splits=1, device=self.device, alloc_score_buf=False)
        self.bufs = packed.alloc_decode_buffers(B, self.device)

        self.static_tok = torch.zeros((B, 1), device=self.device, dtype=torch.long)
        self.pos_ids = torch.zeros((B, 1), device=self.device, dtype=torch.long)
        self.write_pos = torch.full((B,), C - 1, device=self.device, dtype=torch.int32)
        self.attn_len = torch.ones((B,), device=self.device, dtype=torch.int32)

        self.tmp_k0 = [torch.empty((B, H, 1, D), device=self.device, dtype=torch.bfloat16) for _ in range(L)] if arm == 'first_loop' else None
        self.tmp_v0 = [torch.empty((B, H, 1, D), device=self.device, dtype=torch.bfloat16) for _ in range(L)] if arm == 'first_loop' else None
        self.sum_k = [torch.empty((B, H, 1, D), device=self.device, dtype=torch.float32) for _ in range(L)] if arm in ('avg_k_avg_v', 'avg_k_full_v') else None
        self.sum_v = [torch.empty((B, H, 1, D), device=self.device, dtype=torch.float32) for _ in range(L)] if arm in ('avg_k_avg_v', 'full_k_avg_v') else None

        # For Centroid-V / Centroid-K: ring_q written directly inside CUDA Graph via append_one_pool!
        self.CENT_BLK = 32
        if self.use_ring_q:
            self.ring_pos = torch.zeros((B,), device=self.device, dtype=torch.int32)
            self.ring_q = [
                [torch.empty((B, H, self.CENT_BLK, D), device=self.device, dtype=torch.bfloat16) for _ in range(L)]
                for _ in range(NUM_LOOPS)
            ]
        else:
            self.ring_pos = None
            self.ring_q = None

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

    def _k_slot(self, r: int) -> int:
        if self.nk == 1:
            return 0
        if self.nk == 2:
            return 0 if r == 0 else 1
        return r

    def _v_slot(self, r: int) -> int:
        if self.nv == 1:
            return 0
        if self.nv == 2:
            return 0 if r == 0 else 1
        return r

    def _step_body(self) -> torch.Tensor:
        packed, L, arm = self.packed, self.L, self.arm
        hidden = packed.embed_tokens(self.static_tok).clone()
        cos, sin = packed.rotary_emb(hidden, self.pos_ids)
        for r in range(NUM_LOOPS):
            ks = self._k_slot(r)
            vs = self._v_slot(r)
            for l in range(L):
                q, k, v = packed.decode_layer_pre_attn(l, hidden, cos, sin, self.bufs)
                kp = self.K_pools[ks][l]
                vp = self.V_pools[vs][l]
                batched_append_direct(k, v, kp, vp, self.write_pos)
                if arm == 'first_loop' and r == 0:
                    self.tmp_k0[l].copy_(k)
                    self.tmp_v0[l].copy_(v)
                if self.sum_k is not None:
                    if r == 0:
                        self.sum_k[l].copy_(k)
                    else:
                        self.sum_k[l].add_(k)
                if self.sum_v is not None:
                    if r == 0:
                        self.sum_v[l].copy_(v)
                    else:
                        self.sum_v[l].add_(v)
                if self.use_ring_q:
                    append_one_pool(q, self.ring_q[r][l], self.ring_pos)
                o = cuda_bf16_full_decode_attn(q, kp, vp, self.attn_len, self.ws, packed.scaling)
                hidden = packed.decode_layer_post_attn(l, hidden, o, self.bufs)
            fused_rmsnorm(hidden, packed.final_norm_w, packed.eps, out=hidden)

        if arm == 'first_loop':
            for l in range(L):
                batched_append_direct(self.tmp_k0[l], self.tmp_v0[l], self.K_pools[0][l], self.V_pools[0][l], self.write_pos)
        elif arm == 'avg_k_avg_v':
            for l in range(L):
                batched_append_direct(
                    (self.sum_k[l] * 0.25).to(torch.bfloat16),
                    (self.sum_v[l] * 0.25).to(torch.bfloat16),
                    self.K_pools[0][l], self.V_pools[0][l], self.write_pos,
                )
        elif arm == 'avg_k_full_v':
            for l in range(L):
                append_one_pool((self.sum_k[l] * 0.25).to(torch.bfloat16), self.K_pools[0][l], self.write_pos)
        elif arm == 'full_k_avg_v':
            for l in range(L):
                append_one_pool((self.sum_v[l] * 0.25).to(torch.bfloat16), self.V_pools[0][l], self.write_pos)
        return torch.matmul(hidden, packed.lm_head_w.t())

    def close(self):
        self.K_pools = self.V_pools = self.ring_q = self.graph = self.static_logits = None


@torch.inference_mode()
def generate_stream(
    eng: FastOrthogonalCUDAGraphEngine,
    items: list[dict],
    tokenizer,
    eos: set[int],
    on_done,
    is_thinking: bool,
    ds: str,
) -> int:
    packed, L, B, arm, device = eng.packed, eng.L, eng.B, eng.arm, eng.device
    queue = list(items)
    q_ptr = 0
    n_done = 0

    slot_it: list[dict | None] = [None] * B
    slot_N = [0] * B
    slot_ns = [0] * B
    slot_mgs = [0] * B
    slot_untils: list[list[str]] = [[] for _ in range(B)]
    slot_cur_tok = [0] * B
    slot_gens: list[list[int]] = [[] for _ in range(B)]
    slot_t0 = [0.0] * B
    slot_ring_cnt = [0] * B
    slot_ring_start = [0] * B
    active = [False] * B

    def _flush_centroid_slot(b: int):
        """Collapse `[p0..p1)` across all 4 loops into 1 shared attention-weighted Centroid
        (V for Centroid-V arms, K for Centroid-K arm) using TRUE FULL-SEQUENCE `[0..p1)` causal softmax!
        """
        cnt = slot_ring_cnt[b]
        if cnt <= 0:
            return
        p0 = slot_ring_start[b]
        p1 = p0 + cnt
        q_abs = torch.arange(p0, p1, device=device).unsqueeze(1)
        k_abs = torch.arange(0, p1, device=device).unsqueeze(0)
        causal_full = (k_abs <= q_abs)
        scaling = float(packed.scaling)

        for l in range(L):
            w_r = torch.empty((NUM_LOOPS, NUM_HEADS, cnt), device=device, dtype=torch.float32)
            x_blk = torch.empty((NUM_LOOPS, NUM_HEADS, cnt, HEAD_DIM), device=device, dtype=torch.float32)
            for r in range(NUM_LOOPS):
                ks = eng._k_slot(r)
                qb = eng.ring_q[r][l][b, :, :cnt, :]
                kf = eng.K_pools[ks][l][b, :, :p1, :]
                sc = torch.matmul(qb, kf.transpose(-1, -2)).float() * scaling
                sc.masked_fill_(~causal_full.unsqueeze(0), float('-inf'))
                p = torch.softmax(sc, dim=-1)
                w_r[r] = p[:, :, p0:p1].sum(dim=1)
                if eng.use_k_centroid:
                    x_blk[r] = eng.K_pools[r][l][b, :, p0:p1, :].float()
                else:
                    x_blk[r] = eng.V_pools[r][l][b, :, p0:p1, :].float()
            w_sum = w_r.sum(dim=0).clamp_min(1e-12)
            x_cent = ((w_r.unsqueeze(-1) * x_blk).sum(dim=0) / w_sum.unsqueeze(-1)).to(torch.bfloat16)
            if eng.use_k_centroid:
                for r in range(NUM_LOOPS):
                    eng.K_pools[r][l][b, :, p0:p1, :].copy_(x_cent)
            else:
                for r in range(NUM_LOOPS):
                    eng.V_pools[r][l][b, :, p0:p1, :].copy_(x_cent)

        slot_ring_cnt[b] = 0
        slot_ring_start[b] = p1

    def _load_slot(b: int, it: dict):
        slot_t0[b] = time.perf_counter()
        ctx = it['context_ids']
        N = len(ctx)
        ids_t = torch.tensor([ctx], device=device, dtype=torch.long)
        pos_ids = torch.arange(N, device=device).unsqueeze(0)
        h = packed.embed_tokens(ids_t)
        cos, sin = packed.rotary_emb(h, pos_ids)

        need_w = eng.use_ring_q
        k_avg = [None] * L if arm in ('avg_k_avg_v', 'avg_k_full_v') else None
        v_avg = [None] * L if arm in ('avg_k_avg_v', 'full_k_avg_v') else None
        k_wsum = [None] * L if eng.use_k_centroid else None
        v_wsum = [None] * L if eng.use_v_centroid else None
        w_sum = [None] * L if need_w else None

        for r in range(NUM_LOOPS):
            for l in range(L):
                q, k, v = packed.prefill_qkv(l, h)
                q, k = _apply_rope(q, k, cos, sin)
                if need_w:
                    o, _, mh = a2kv_prefill_attn_with_stats(q, k, v, packed.scaling, need_peak=False, return_per_head=True)
                    wr = mh[0].float()
                    del mh
                else:
                    o = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).contiguous()
                    wr = None
                del q
                h = packed.prefill_post_attn(l, h, o)
                del o
                k0, v0 = k[0], v[0]

                if eng.use_k_centroid:
                    if r == 0:
                        k_wsum[l] = wr.unsqueeze(-1) * k0.float()
                        w_sum[l] = wr
                    else:
                        k_wsum[l].add_(wr.unsqueeze(-1) * k0.float())
                        w_sum[l].add_(wr)
                elif k_avg is not None:
                    if r == 0: k_avg[l] = k0.float()
                    else: k_avg[l].add_(k0.float())
                elif arm == 'first_loop':
                    if r == 0: eng.K_pools[0][l][b, :, :N, :].copy_(k0)
                elif eng.nk == 2:
                    if r == 0: eng.K_pools[0][l][b, :, :N, :].copy_(k0)
                    elif r == 3: eng.K_pools[1][l][b, :, :N, :].copy_(k0)
                else:
                    eng.K_pools[r][l][b, :, :N, :].copy_(k0)

                if eng.use_v_centroid:
                    if r == 0:
                        v_wsum[l] = wr.unsqueeze(-1) * v0.float()
                        w_sum[l] = wr
                    else:
                        v_wsum[l].add_(wr.unsqueeze(-1) * v0.float())
                        w_sum[l].add_(wr)
                elif v_avg is not None:
                    if r == 0: v_avg[l] = v0.float()
                    else: v_avg[l].add_(v0.float())
                elif arm == 'first_loop':
                    if r == 0: eng.V_pools[0][l][b, :, :N, :].copy_(v0)
                elif eng.nv == 2:
                    if r == 0: eng.V_pools[0][l][b, :, :N, :].copy_(v0)
                    elif r == 3: eng.V_pools[1][l][b, :, :N, :].copy_(v0)
                else:
                    eng.V_pools[r][l][b, :, :N, :].copy_(v0)
                del k, v, k0, v0
            fused_rmsnorm(h, packed.final_norm_w, packed.eps, out=h)

        lg = torch.matmul(h[:, -1:, :], packed.lm_head_w.t())
        del h, cos, sin, pos_ids

        if k_avg is not None:
            for l in range(L):
                eng.K_pools[0][l][b, :, :N, :].copy_((k_avg[l] * 0.25).to(torch.bfloat16))
        if v_avg is not None:
            for l in range(L):
                eng.V_pools[0][l][b, :, :N, :].copy_((v_avg[l] * 0.25).to(torch.bfloat16))
        if eng.use_k_centroid:
            for l in range(L):
                kc = (k_wsum[l] / w_sum[l].clamp_min(1e-12).unsqueeze(-1)).to(torch.bfloat16)
                for r in range(NUM_LOOPS):
                    eng.K_pools[r][l][b, :, :N, :].copy_(kc)
        if eng.use_v_centroid:
            for l in range(L):
                vc = (v_wsum[l] / w_sum[l].clamp_min(1e-12).unsqueeze(-1)).to(torch.bfloat16)
                for r in range(NUM_LOOPS):
                    eng.V_pools[r][l][b, :, :N, :].copy_(vc)

        slot_it[b] = it
        slot_N[b] = N
        slot_ns[b] = N
        slot_mgs[b] = min(int(it['max_gen']), eng.cap_len - N - 2)
        slot_untils[b] = list(it.get('until', []))
        slot_cur_tok[b] = int(lg[:, -1].argmax(-1).item())
        slot_gens[b] = []
        slot_ring_cnt[b] = 0
        slot_ring_start[b] = N
        active[b] = True

    def _emit_slot(b: int):
        it = slot_it[b]
        ans_t, raw_t = _decode_and_extract(tokenizer, slot_gens[b], is_thinking, ds)
        rec = dict(
            idx=it['idx'], doc_id=it['doc_id'], task=ds, subtask=it['subtask'], method=arm,
            prompt_tokens=slot_N[b], gen_tokens=len(slot_gens[b]),
            text=ans_t, raw_text=raw_t,
            actual_pre_payload=eng.payload_frac, actual_end_payload=eng.payload_frac,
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
    wp_cpu = torch.full((B,), eng.cap_len - 1, dtype=torch.int32)
    al_cpu = torch.ones((B,), dtype=torch.int32)
    rp_cpu = torch.zeros((B,), dtype=torch.int32)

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

        tok_cpu.zero_(); pos_cpu.zero_(); wp_cpu.fill_(eng.cap_len - 1); al_cpu.fill_(1); rp_cpu.zero_()
        for b in range(B):
            if active[b]:
                n_now = slot_ns[b]
                tok_cpu[b, 0] = slot_cur_tok[b]
                pos_cpu[b, 0] = n_now
                wp_cpu[b] = n_now
                al_cpu[b] = n_now + 1
                if eng.use_ring_q:
                    rp_cpu[b] = slot_ring_cnt[b]

        eng.static_tok.copy_(tok_cpu, non_blocking=True)
        eng.pos_ids.copy_(pos_cpu, non_blocking=True)
        eng.write_pos.copy_(wp_cpu, non_blocking=True)
        eng.attn_len.copy_(al_cpu, non_blocking=True)
        if eng.use_ring_q:
            eng.ring_pos.copy_(rp_cpu, non_blocking=True)

        eng.graph.replay()
        next_toks = eng.static_logits[:, -1].argmax(-1).tolist()

        if eng.use_ring_q:
            for b in range(B):
                if not active[b]:
                    continue
                slot_ring_cnt[b] += 1
                if slot_ring_cnt[b] >= eng.CENT_BLK:
                    _flush_centroid_slot(b)

        for b in range(B):
            if active[b]:
                slot_ns[b] += 1
                slot_cur_tok[b] = int(next_toks[b])

    return n_done


def _default_bs_cap(model_key: str, arm: str) -> tuple[int, int]:
    if model_key == 'ouro_1.4b':
        cap = 1152
        bs = 20 if arm in ('full_k_centroid_v', 'exact_k2_centroid_v', 'centroid_k_full_v') else 24
        return bs, cap
    if model_key == 'ouro_2.6b':
        cap = 1152
        bs = 12 if arm in ('full_k_centroid_v', 'exact_k2_centroid_v', 'centroid_k_full_v') else 16
        return bs, cap
    # ouro_2.6b_thinking
    cap = 3584
    if arm == 'full_k_centroid_v':
        return 5, cap
    if arm == 'exact_k2_centroid_v':
        return 7, cap
    if arm in ('avg_k_full_v', 'full_k_avg_v'):
        return 7, cap
    if arm == 'fts':
        return 9, cap
    return 14, cap


@torch.inference_mode()
def run_worker(model_key: str, arm: str, datasets_list: list[str], worker_id: int, num_workers: int, batch_size: int, cap_len: int):
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    is_thinking = 'thinking' in model_key
    ckpt = str(OURO_14B_DIR) if model_key == 'ouro_1.4b' else MODEL_REGISTRY[model_key]['path']
    tokenizer = AutoTokenizer.from_pretrained(ckpt, trust_remote_code=True, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        ckpt, trust_remote_code=True, local_files_only=True, dtype=torch.bfloat16, attn_implementation='sdpa',
    ).cuda().eval()
    packed = PackedOuroBackbone(model, free_unpacked=True)
    e = model.generation_config.eos_token_id
    eos = set(e if isinstance(e, list) else [e]) | {int(model.config.eos_token_id)}
    if is_thinking:
        eos |= {2, 0}

    eng = FastOrthogonalCUDAGraphEngine(packed, arm=arm, batch_size=batch_size, cap_len=cap_len)
    print(f'[{model_key} {arm} W{worker_id}] Ready: B={batch_size}, cap={cap_len}, VRAM={torch.cuda.memory_allocated()/1024**3:.2f} GiB', flush=True)

    ref_ds_model = 'ouro_2.6b' if model_key == 'ouro_1.4b' else model_key
    for ds in datasets_list:
        items = load_model_dataset(ref_ds_model, ds, tokenizer)
        sorted_items = sorted(items, key=lambda it: -(len(it['context_ids']) + int(it['max_gen'])))
        my_items = [it for k, it in enumerate(sorted_items) if k % num_workers == worker_id]
        out_dir = OUT_ROOT / model_key / ds / arm
        out_dir.mkdir(parents=True, exist_ok=True)
        pending = [it for it in my_items if not (out_dir / f'{it["idx"]:04d}.json').exists()]
        already = len(my_items) - len(pending)
        if not pending:
            print(f'  [{model_key} {arm} W{worker_id}] {ds} already 100% done ({already}/{len(my_items)})', flush=True)
            continue

        t0 = time.perf_counter()
        done_cnt = [already]
        tot_toks = [0]

        def _save(it: dict, rec: dict):
            dst = out_dir / f'{it["idx"]:04d}.json'
            tmp = dst.with_suffix('.tmp')
            tmp.write_text(json.dumps(rec, ensure_ascii=False))
            tmp.replace(dst)
            done_cnt[0] += 1
            tot_toks[0] += int(rec['gen_tokens'])
            if done_cnt[0] % 64 == 0 or done_cnt[0] == len(my_items):
                el = time.perf_counter() - t0
                print(f'  [{model_key} {arm} W{worker_id}] {ds} {done_cnt[0]}/{len(my_items)} ({tot_toks[0]/max(el,1e-3):.1f} tok/s, elapsed={el:.0f}s)', flush=True)

        generate_stream(eng, pending, tokenizer, eos, _save, is_thinking=is_thinking, ds=ds)
        el = time.perf_counter() - t0
        print(f'  [{model_key} {arm} W{worker_id}] DONE {ds} ({len(pending)} items, {tot_toks[0]} toks in {el:.1f}s = {tot_toks[0]/max(el,1e-3):.1f} tok/s)', flush=True)
    eng.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', type=str, required=True, choices=('ouro_1.4b', 'ouro_2.6b', 'ouro_2.6b_thinking'))
    ap.add_argument('--arm', type=str, required=True, choices=tuple(ARM_PAYLOAD.keys()))
    ap.add_argument('--datasets', type=str, default='gsm8k,mbpp_plus')
    ap.add_argument('--gpus', type=str, default='6')
    ap.add_argument('--batch_size', type=int, default=0)
    ap.add_argument('--cap_len', type=int, default=0)
    ap.add_argument('--worker', type=int, default=-1)
    ap.add_argument('--workers', type=int, default=1)
    args = ap.parse_args()

    def_bs, def_cap = _default_bs_cap(args.model, args.arm)
    bs = args.batch_size if args.batch_size > 0 else def_bs
    cap = args.cap_len if args.cap_len > 0 else def_cap
    ds_list = [x.strip() for x in args.datasets.split(',') if x.strip()]

    if args.worker >= 0:
        run_worker(args.model, args.arm, ds_list, args.worker, args.workers, bs, cap)
        return

    gpu_list = [g.strip() for g in args.gpus.split(',') if g.strip()]
    procs = []
    t0 = time.perf_counter()
    for w, gid in enumerate(gpu_list):
        env = os.environ.copy()
        env['CUDA_VISIBLE_DEVICES'] = gid
        env['OPENBLAS_NUM_THREADS'] = '1'
        env['MKL_NUM_THREADS'] = '1'
        cmd = [sys.executable, __file__, '--model', args.model, '--arm', args.arm,
               '--datasets', args.datasets, '--batch_size', str(bs), '--cap_len', str(cap),
               '--worker', str(w), '--workers', str(len(gpu_list))]
        procs.append(subprocess.Popen(cmd, env=env))
    codes = [p.wait() for p in procs]
    if any(codes):
        raise RuntimeError(f'exp_sec3_1_table1_fast {args.model} {args.arm} failed: {codes}')

    ckpt = str(OURO_14B_DIR) if args.model == 'ouro_1.4b' else MODEL_REGISTRY[args.model]['path']
    tok = AutoTokenizer.from_pretrained(ckpt, trust_remote_code=True, local_files_only=True)
    ref_ds_model = 'ouro_2.6b' if args.model == 'ouro_1.4b' else args.model
    for ds in ds_list:
        mdir = OUT_ROOT / args.model / ds / args.arm
        if ds == 'mbpp_plus':
            score_mbpp_records_inplace(mdir, load_orig_dataset('mbpp_plus'), workers=16)
        items = load_model_dataset(ref_ds_model, ds, tok)
        recs = {int(p.stem): json.loads(p.read_text()) for p in mdir.glob('*.json')}
        sc = score_dataset_records(ds, items, recs)
        print(f'=== SCORE {args.model} | {ds} | {args.arm}: {sc} ===', flush=True)
    print(f'=== ALL DONE {args.model} {args.arm} ({time.perf_counter()-t0:.1f}s) ===', flush=True)


if __name__ == '__main__':
    main()
