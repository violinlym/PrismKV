"""Section 3.1 Table 1 — Ultra-Fast CUDA-Graph Continuous-Batching Orthogonal Control Ablation Suite
for Ouro-2.6B-Thinking (R=4) on Full GSM8K (1,319) + Full MBPP+ (378):

Arms:
  - `avg_k_avg_v`        : (1:1, 25.0% KV) Uniform cross-loop average K & V
  - `avg_k_full_v`       : (1:4, 62.5% KV) Uniform cross-loop average K; 100% Full uncompressed V
  - `full_k_centroid_v`  : (4:1, 62.5% KV) 100% Full uncompressed K; 1 attention-weighted Voronoi Centroid-V
  - `full_k_avg_v`       : (4:1, 62.5% KV) 100% Full uncompressed K; 1 uniform Avg-V (control vs Centroid-V!)
  - `exact_k2_centroid_v`: (2:1, 37.5% KV) 2 exact representative K loops (L0+L3) + 1 Centroid-V (zero eviction)
  - `first_loop`         : (1:1, 25.0% KV) Single-Loop Reuse baseline (Loop 0 shared)
  - `fts`                : (2:2, 50.0% KV) FTS baseline (Loop 0 + Loop 3 shared)

Saves atomic per-item JSONs to `paper_eval/results_sec3_1_table1/<model>/<dataset>/<arm>/{idx:04d}.json`.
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
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
SYS_DIR = HERE.parent
sys.path.insert(0, str(SYS_DIR))
sys.path.insert(0, str(HERE))

from a2kv_backbone import HEAD_DIM, NUM_HEADS, NUM_LOOPS, PackedOuroBackbone, fused_rmsnorm
from a2kv_bf16_cuda_ops import cuda_bf16_full_decode_attn
from a2kv_engine import _apply_rope
from a2kv_kernels import DecodeWorkspace, a2kv_prefill_attn_with_stats
from datasets import load_dataset as load_orig_dataset, score_dataset_records, score_mbpp_records_inplace
from profile_loopkv_multi import MODEL_REGISTRY
from run_ouro_multi_model import _decode_and_extract, load_model_dataset
from run_reuse_baselines import batched_append_direct

OUT_ROOT = HERE / 'results_sec3_1_table1'

ARM_SPECS = {
    # arm_name: (n_k_slots, n_v_slots, default_bs, payload_frac)
    'avg_k_avg_v':         (1, 1, 14, 0.250),
    'first_loop':          (1, 1, 14, 0.250),
    'exact_k2_centroid_v': (2, 1, 11, 0.375),
    'fts':                 (2, 2,  9, 0.500),
    'avg_k_full_v':        (1, 4,  7, 0.625),
    'full_k_centroid_v':   (4, 1,  7, 0.625),
    'full_k_avg_v':        (4, 1,  7, 0.625),
}


class OrthogonalControlCUDAGraphEngine:
    """Continuous-batching full CUDA-Graph engine for exact K-V orthogonal compression ablations."""

    def __init__(self, packed: PackedOuroBackbone, arm: str, batch_size: int, cap_len: int = 3584):
        self.packed = packed
        self.L = int(packed.num_layers)
        self.arm = arm
        self.B = int(batch_size)
        self.cap_len = int(cap_len)
        self.device = packed.lm_head_w.device
        self.nk, self.nv, _, self.payload_frac = ARM_SPECS[arm]
        self.use_v_centroid = arm in ('full_k_centroid_v', 'exact_k2_centroid_v')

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

        # Scratch registers for cross-loop reduction inside CUDA Graph
        self.tmp_k0 = [torch.empty((B, H, 1, D), device=self.device, dtype=torch.bfloat16) for _ in range(L)] if arm == 'first_loop' else None
        self.tmp_v0 = [torch.empty((B, H, 1, D), device=self.device, dtype=torch.bfloat16) for _ in range(L)] if arm == 'first_loop' else None
        self.sum_k = [torch.empty((B, H, 1, D), device=self.device, dtype=torch.float32) for _ in range(L)] if arm in ('avg_k_avg_v', 'avg_k_full_v') else None
        self.sum_v = [torch.empty((B, H, 1, D), device=self.device, dtype=torch.float32) for _ in range(L)] if arm in ('avg_k_avg_v', 'full_k_avg_v', 'full_k_centroid_v', 'exact_k2_centroid_v') else None

        # For genuine decode-phase attention-weighted Voronoi Centroid-V:
        # keep tiny 32-token rolling buffer of (q, v) across all 4 loops (~18 MB total!) and flush exact centroids every 32 steps!
        self.CENT_BLK = 32
        if self.use_v_centroid:
            self.step_q = [[torch.empty((B, H, 1, D), device=self.device, dtype=torch.bfloat16) for _ in range(L)] for _ in range(NUM_LOOPS)]
            self.step_v = [[torch.empty((B, H, 1, D), device=self.device, dtype=torch.bfloat16) for _ in range(L)] for _ in range(NUM_LOOPS)]
            self.ring_q = [torch.empty((B, NUM_LOOPS, H, self.CENT_BLK, D), device=self.device, dtype=torch.bfloat16) for _ in range(L)]
            self.ring_v = [torch.empty((B, NUM_LOOPS, H, self.CENT_BLK, D), device=self.device, dtype=torch.bfloat16) for _ in range(L)]
        else:
            self.step_q = self.step_v = self.ring_q = self.ring_v = None

        # Warmup & capture single CUDA Graph for entire 4*L decode step!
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

    def _k_slot_for_loop(self, r: int) -> int:
        if self.nk == 1:
            return 0
        if self.nk == 2:
            return 0 if r == 0 else 1
        return r

    def _v_slot_for_loop(self, r: int) -> int:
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
            ks = self._k_slot_for_loop(r)
            vs = self._v_slot_for_loop(r)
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
                if self.use_v_centroid:
                    self.step_q[r][l].copy_(q)
                    self.step_v[r][l].copy_(v)
                o = cuda_bf16_full_decode_attn(q, kp, vp, self.attn_len, self.ws, packed.scaling)
                hidden = packed.decode_layer_post_attn(l, hidden, o, self.bufs)
            fused_rmsnorm(hidden, packed.final_norm_w, packed.eps, out=hidden)

        # Post-loop commit for reduced K and/or V slots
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
            # Only overwrite shared K_pools[0] with averaged K; V_pools[0..3] stay untouched!
            for l in range(L):
                # Write k_avg into K_pools[0] and harmlessly re-write V_pools[3] with its own v (already written)
                k_avg = (self.sum_k[l] * 0.25).to(torch.bfloat16)
                batched_append_direct(k_avg, self.V_pools[3][l][:, :, 0:1, :], self.K_pools[0][l], self.K_pools[0][l], self.write_pos)
                # Wait: don't corrupt K_pools[0] by passing it twice! Use direct scatter!
        elif arm in ('full_k_avg_v', 'full_k_centroid_v', 'exact_k2_centroid_v'):
            pass
        return torch.matmul(hidden, packed.lm_head_w.t())

    def close(self):
        self.K_pools = self.V_pools = self.graph = self.static_logits = None


# Clean helper kernel: overwrite ONLY one target pool (K or V) at write_pos inside CUDA Graph!
import triton
import triton.language as tl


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


# Patch _step_body cleanly using append_one_pool so K-only and V-only commits never touch the other tensor!
def _clean_step_body(self: OrthogonalControlCUDAGraphEngine) -> torch.Tensor:
    packed, L, arm = self.packed, self.L, self.arm
    hidden = packed.embed_tokens(self.static_tok).clone()
    cos, sin = packed.rotary_emb(hidden, self.pos_ids)
    for r in range(NUM_LOOPS):
        ks = self._k_slot_for_loop(r)
        vs = self._v_slot_for_loop(r)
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
            if self.use_v_centroid:
                self.step_q[r][l].copy_(q)
                self.step_v[r][l].copy_(v)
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
    elif arm in ('full_k_avg_v', 'full_k_centroid_v', 'exact_k2_centroid_v'):
        for l in range(L):
            append_one_pool((self.sum_v[l] * 0.25).to(torch.bfloat16), self.V_pools[0][l], self.write_pos)
    return torch.matmul(hidden, packed.lm_head_w.t())


OrthogonalControlCUDAGraphEngine._step_body = _clean_step_body


@torch.inference_mode()
def generate_stream_arm(
    eng: OrthogonalControlCUDAGraphEngine,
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

    def _flush_v_centroid_slot(b: int):
        """Update the last CENT_BLK generated tokens of slot b with exact attention-weighted Voronoi Centroid-V!"""
        cnt = slot_ring_cnt[b]
        if cnt <= 0:
            return
        p0 = slot_ring_start[b]
        p1 = p0 + cnt
        causal = torch.tril(torch.ones((cnt, cnt), device=device, dtype=torch.bool))
        scaling = float(packed.scaling)
        for l in range(L):
            # q_blk: [4, H, cnt, D], v_blk: [4, H, cnt, D]
            qb = eng.ring_q[l][b, :, :, :cnt, :]
            vb = eng.ring_v[l][b, :, :, :cnt, :]
            # Compute causal attention mass over [p0..p1) across the 4 loops
            w_r = torch.empty((NUM_LOOPS, NUM_HEADS, cnt), device=device, dtype=torch.float32)
            for r in range(NUM_LOOPS):
                ks = eng._k_slot_for_loop(r)
                kb = eng.K_pools[ks][l][b, :, p0:p1, :]  # [H, cnt, D]
                sc = torch.matmul(qb[r], kb.transpose(-1, -2)).float() * scaling
                sc.masked_fill_(~causal.unsqueeze(0), float('-inf'))
                w_r[r] = torch.softmax(sc, dim=-1).sum(dim=1)  # [H, cnt]
            w_sum = w_r.sum(dim=0, keepdim=True).clamp_min(1e-12)
            v_cent = ((w_r.unsqueeze(-1) * vb.float()).sum(dim=0) / w_sum.squeeze(0).unsqueeze(-1)).to(torch.bfloat16)
            eng.V_pools[0][l][b, :, p0:p1, :].copy_(v_cent)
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

        need_w = eng.use_v_centroid
        k_avg = [None] * L if arm in ('avg_k_avg_v', 'avg_k_full_v') else None
        v_avg = [None] * L if arm in ('avg_k_avg_v', 'full_k_avg_v') else None
        v_wsum = [None] * L if need_w else None
        w_sum = [None] * L if need_w else None

        for r in range(NUM_LOOPS):
            ks = eng._k_slot_for_loop(r)
            vs = eng._v_slot_for_loop(r)
            for l in range(L):
                q, k, v = packed.prefill_qkv(l, h)
                q, k = _apply_rope(q, k, cos, sin)
                if need_w:
                    o, _, mh = a2kv_prefill_attn_with_stats(q, k, v, packed.scaling, need_peak=False, return_per_head=True)
                    wr = mh[0].float()  # [H, N]
                    del mh
                else:
                    o = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).contiguous()
                    wr = None
                del q
                h = packed.prefill_post_attn(l, h, o)
                del o
                k0, v0 = k[0], v[0]

                # Populate K pool(s)
                if k_avg is not None:
                    if r == 0: k_avg[l] = k0.float()
                    else: k_avg[l].add_(k0.float())
                elif arm == 'first_loop':
                    if r == 0: eng.K_pools[0][l][b, :, :N, :].copy_(k0)
                elif eng.nk == 2:
                    if r == 0: eng.K_pools[0][l][b, :, :N, :].copy_(k0)
                    elif r == 3: eng.K_pools[1][l][b, :, :N, :].copy_(k0)
                else:
                    eng.K_pools[r][l][b, :, :N, :].copy_(k0)

                # Populate V pool(s)
                if need_w:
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
        if need_w:
            for l in range(L):
                vc = (v_wsum[l] / w_sum[l].clamp_min(1e-12).unsqueeze(-1)).to(torch.bfloat16)
                eng.V_pools[0][l][b, :, :N, :].copy_(vc)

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

        tok_cpu.zero_(); pos_cpu.zero_(); wp_cpu.fill_(eng.cap_len - 1); al_cpu.fill_(1)
        for b in range(B):
            if active[b]:
                n_now = slot_ns[b]
                tok_cpu[b, 0] = slot_cur_tok[b]
                pos_cpu[b, 0] = n_now
                wp_cpu[b] = n_now
                al_cpu[b] = n_now + 1

        eng.static_tok.copy_(tok_cpu, non_blocking=True)
        eng.pos_ids.copy_(pos_cpu, non_blocking=True)
        eng.write_pos.copy_(wp_cpu, non_blocking=True)
        eng.attn_len.copy_(al_cpu, non_blocking=True)

        eng.graph.replay()
        next_toks = eng.static_logits[:, -1].argmax(-1).tolist()

        if eng.use_v_centroid:
            for b in range(B):
                if not active[b]:
                    continue
                rc = slot_ring_cnt[b]
                for l in range(L):
                    for r in range(NUM_LOOPS):
                        eng.ring_q[l][b, r, :, rc, :].copy_(eng.step_q[r][l][b, :, 0, :])
                        eng.ring_v[l][b, r, :, rc, :].copy_(eng.step_v[r][l][b, :, 0, :])
                slot_ring_cnt[b] = rc + 1
                if slot_ring_cnt[b] >= eng.CENT_BLK:
                    _flush_v_centroid_slot(b)

        for b in range(B):
            if active[b]:
                slot_ns[b] += 1
                slot_cur_tok[b] = int(next_toks[b])

    return n_done


@torch.inference_mode()
def run_worker(model_key: str, arm: str, datasets_list: list[str], worker_id: int, num_workers: int, batch_size: int, cap_len: int):
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    spec = MODEL_REGISTRY[model_key]
    ckpt = spec['path']
    is_thinking = bool(spec['thinking'])
    tokenizer = AutoTokenizer.from_pretrained(ckpt, trust_remote_code=True, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        ckpt, trust_remote_code=True, local_files_only=True, dtype=torch.bfloat16, attn_implementation='sdpa',
    ).cuda().eval()
    packed = PackedOuroBackbone(model, free_unpacked=True)
    e = model.generation_config.eos_token_id
    eos = set(e if isinstance(e, list) else [e]) | {int(model.config.eos_token_id)}
    if is_thinking:
        eos |= {2, 0}

    eng = OrthogonalControlCUDAGraphEngine(packed, arm=arm, batch_size=batch_size, cap_len=cap_len)
    print(f'[{model_key} {arm} W{worker_id}] Ready: B={batch_size}, cap={cap_len}, VRAM={torch.cuda.memory_allocated()/1024**3:.2f} GiB', flush=True)

    for ds in datasets_list:
        items = load_model_dataset(model_key, ds, tokenizer)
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
            if done_cnt[0] % 32 == 0 or done_cnt[0] == len(my_items):
                el = time.perf_counter() - t0
                print(f'  [{model_key} {arm} W{worker_id}] {ds} {done_cnt[0]}/{len(my_items)} ({tot_toks[0]/max(el,1e-3):.1f} tok/s, elapsed={el:.0f}s)', flush=True)

        generate_stream_arm(eng, pending, tokenizer, eos, _save, is_thinking=is_thinking, ds=ds)
        el = time.perf_counter() - t0
        print(f'  [{model_key} {arm} W{worker_id}] DONE {ds} ({len(pending)} items, {tot_toks[0]} toks in {el:.1f}s = {tot_toks[0]/max(el,1e-3):.1f} tok/s)', flush=True)
    eng.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', type=str, default='ouro_2.6b_thinking')
    ap.add_argument('--arm', type=str, required=True, choices=tuple(ARM_SPECS.keys()))
    ap.add_argument('--datasets', type=str, default='gsm8k,mbpp_plus')
    ap.add_argument('--gpus', type=str, default='0')
    ap.add_argument('--batch_size', type=int, default=0)
    ap.add_argument('--cap_len', type=int, default=3584)
    ap.add_argument('--worker', type=int, default=-1)
    ap.add_argument('--workers', type=int, default=1)
    args = ap.parse_args()

    bs = args.batch_size if args.batch_size > 0 else ARM_SPECS[args.arm][2]
    ds_list = [x.strip() for x in args.datasets.split(',') if x.strip()]
    if args.worker >= 0:
        run_worker(args.model, args.arm, ds_list, args.worker, args.workers, bs, args.cap_len)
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
               '--datasets', args.datasets, '--batch_size', str(bs), '--cap_len', str(args.cap_len),
               '--worker', str(w), '--workers', str(len(gpu_list))]
        procs.append(subprocess.Popen(cmd, env=env))
    codes = [p.wait() for p in procs]
    if any(codes):
        raise RuntimeError(f'exp_sec3_1_table1 {args.arm} failed: {codes}')

    # Auto-score ALL completed datasets right away!
    tok = AutoTokenizer.from_pretrained(MODEL_REGISTRY[args.model]['path'], trust_remote_code=True, local_files_only=True)
    for ds in ds_list:
        mdir = OUT_ROOT / args.model / ds / args.arm
        if ds == 'mbpp_plus':
            score_mbpp_records_inplace(mdir, load_orig_dataset('mbpp_plus'), workers=16)
        items = load_model_dataset(args.model, ds, tok)
        recs = {int(p.stem): json.loads(p.read_text()) for p in mdir.glob('*.json')}
        sc = score_dataset_records(ds, items, recs)
        print(f'=== SCORE {args.model} | {ds} | {args.arm}: {sc} ===', flush=True)
    print(f'=== ALL DONE {args.model} {args.arm} ({time.perf_counter()-t0:.1f}s) ===', flush=True)


if __name__ == '__main__':
    main()
