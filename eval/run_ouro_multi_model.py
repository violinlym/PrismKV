"""Unified 19-Method Multi-Model Production Runner for:
  - ouro_2.6b          (48L x 4Loops Base, ALL 13 datasets -> paper_eval/results_ouro_2.6b)
  - ouro_1.4b_thinking (24L x 4Loops Thinking <think>, 4 reasoning datasets -> paper_eval/results_ouro_1.4b_thinking)
  - ouro_2.6b_thinking (48L x 4Loops Thinking <think>, 4 reasoning datasets -> paper_eval/results_ouro_2.6b_thinking)

Suites (`--suite`):
  - core         : full, head_a2kv_v3_50, head_a2kv_v3hc_75
  - reuse        : fts (50%), first_loop (75%), last_loop (75%), averaged (75%) [B=8..12 CUDA Graph on short!]
  - pruning_both : h2o, snapkv_d, rkv, triattention at 50% & 75% [B=8..12 batched backbone on short!]
  - flashloop    : Official upstream FlashLoopEngine (4-bit) + exact 1:1 matched Head-A2KV v3 (`fl_v3_champ`)
  - loopkv       : Exact per-model fp32-profiled LoopKV-M + exact 1:1 matched Head-A2KV v3 (`loopkv_v3_champ`)
"""
import argparse
import ctypes
import gc
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
SYS_DIR = HERE.parent
sys.path.insert(0, str(SYS_DIR))
sys.path.insert(0, str(HERE))

from a2kv_backbone import HEAD_DIM, NUM_HEADS, NUM_LOOPS, PackedOuroBackbone, fused_rmsnorm
from a2kv_bf16_cuda_ops import cuda_bf16_full_decode_attn
from a2kv_centroid_ops import (
    build_anchored_head_routes_cpu_omp,
    head_a1_roots_sink_cpu_omp,
    materialize_anchored_pinned_cpu_omp,
    select_anchors_v3_cpu_omp,
    solve_anchored_v3_cpu_omp,
)
from a2kv_engine import _apply_rope
from a2kv_head_v2_engine import extract_shared_head_v2_prefill
from a2kv_head_v3 import HeadA2KVv3Engine, _POPCOUNT_LUT
from a2kv_v4_k0_ops import (
    HeadA2KVv4BatchedEngine,
    HeadA2KVv4JointEngine,
    _POPCOUNT_LUT as _POP4,
    extract_shared_v4j_prefill,
)
from a2kv_kernels import DecodeWorkspace, a2kv_prefill_attn_with_stats
from datasets import (
    IP,
    load_dataset as load_orig_dataset,
    score_dataset_records as score_orig_records,
    score_mbpp_records_inplace,
)
from extended_datasets import build_manifest, load_extended_dataset, score_extended_records
from loopkv_codec import LoopKVRunner
from profile_loopkv_multi import CACHE_DIR, MODEL_REGISTRY
from run_baselines_extended import compress_layer_bound
from run_extended_v3 import arm_reset_kwargs
from run_reuse_baselines import batched_append_direct

ORIG_DATASETS = {'gsm8k', 'math500', 'mbpp_plus', 'ruler16k', 'ruler32k', 'longbench'}
THINKING_ALLOWED = {'gsm8k', 'math500', 'math_level5', 'arc_c', 'mbpp_plus'}
LONG_THRESH = 1024

MODEL_RESULTS_DIR = {
    'ouro_2.6b': HERE / 'results_ouro_2.6b',
    'ouro_1.4b_thinking': HERE / 'results_ouro_1.4b_thinking',
    'ouro_2.6b_thinking': HERE / 'results_ouro_2.6b_thinking',
}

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


def _decode_and_extract(tokenizer, gen_ids: list[int], is_thinking: bool, ds: str = '') -> tuple[str, str | None]:
    """Decode generated tokens, preserving `</think>` special token split for Thinking models."""
    if not is_thinking:
        return tokenizer.decode(gen_ids, skip_special_tokens=True), None
    think_end_id = tokenizer.convert_tokens_to_ids('</think>')
    raw_full = tokenizer.decode(gen_ids, skip_special_tokens=False)
    if think_end_id is not None and think_end_id in gen_ids:
        pos = gen_ids.index(think_end_id)
        ans = tokenizer.decode(gen_ids[pos + 1:], skip_special_tokens=True).strip()
    elif '</think>' in raw_full:
        ans = raw_full.split('</think>', 1)[-1].replace('<|im_end|>', '').replace('<|endoftext|>', '').strip()
    else:
        ans = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
    # Normalize Thinking markdown/LaTeX answer wrappers without altering numerical/letter value
    if ds == 'gsm8k':
        ans_clean = ans.replace('**', '').replace('$', '').replace('\\(', '').replace('\\)', '').replace('\\[', '').replace('\\]', '')
        if not re.search(r'The answer is\s*-?[0-9.,]+', ans_clean):
            m_box = re.findall(r'\\boxed\{([^{}]+)\}', ans_clean)
            if m_box:
                num = re.sub(r'[^0-9.\-,]', '', m_box[-1])
                if num:
                    ans_clean = ans_clean + f'\nThe answer is {num}.'
            else:
                m_final = re.findall(r'(?:final answer|answer|total|result)\s*(?:is|equals|=|:)\s*(-?[0-9][0-9.,]*)', ans_clean, flags=re.I)
                if m_final:
                    ans_clean = ans_clean + f'\nThe answer is {m_final[-1].rstrip(".")}.'
                elif think_end_id is not None and think_end_id in gen_ids:
                    tail_lines = [ln.strip() for ln in ans_clean.splitlines() if ln.strip()]
                    if tail_lines:
                        nums = re.findall(r'-?[0-9][0-9.,]*', tail_lines[-1])
                        if nums:
                            ans_clean = ans_clean + f'\nThe answer is {nums[-1].rstrip(".")}.'
        ans = ans_clean
    elif ds == 'arc_c':
        ans = ans.replace('**', '').replace('`', '').replace('<', '').replace('>', '')
    elif ds == 'mbpp_plus':
        # Extract Python code cleanly from fenced markdown block after </think> for EvalPlus sanitize()
        blocks = re.findall(r'```(?:python|py)?\s*\n(.*?)```', ans, flags=re.S | re.I)
        if blocks:
            # Prefer last block containing a function definition; fallback to last block
            def_blocks = [b for b in blocks if 'def ' in b]
            ans = (def_blocks[-1] if def_blocks else blocks[-1]).strip() + '\n'
    return ans, raw_full


def _extract_answer_text(raw_text: str, is_thinking: bool) -> str:
    if is_thinking and '</think>' in raw_text:
        return raw_text.split('</think>', 1)[-1].strip()
    return raw_text


def _extract_clean_question(ds: str, it: dict, ouro_tok) -> str:
    """Extract clean standalone problem text from any Orig or Extended item without requiring `it['raw']`."""
    raw_txt = ouro_tok.decode(it['context_ids'], skip_special_tokens=True)
    if ds == 'gsm8k':
        q = raw_txt.rsplit('\n\nQ:', 1)[-1]
        if q.startswith('Q:'):
            q = q[2:]
        return q.rsplit('\nA:', 1)[0].strip()
    if ds in ('math500', 'math_level5'):
        q = raw_txt.split('Problem:', 1)[-1]
        return q.rsplit('\nSolution:', 1)[0].strip()
    if ds == 'arc_c':
        q = raw_txt.rsplit('\n\nQuestion:', 1)[-1]
        if q.startswith('Question:'):
            q = q[len('Question:'):]
        return q.rsplit('\nAnswer:', 1)[0].strip()
    return raw_txt.strip()


def load_model_dataset(model_key: str, ds: str, tokenizer, lb2_mode: str = 'direct_tail') -> list[dict]:
    spec = MODEL_REGISTRY[model_key]
    is_thinking = bool(spec['thinking'])
    if is_thinking:
        assert ds in THINKING_ALLOWED, f'Thinking model {model_key} ONLY evaluates reasoning datasets {THINKING_ALLOWED}, got {ds}'

    base_items = load_orig_dataset(ds) if ds in ORIG_DATASETS else load_extended_dataset(ds, lb2_mode=lb2_mode)
    if not is_thinking:
        for it in base_items:
            it.setdefault('tail_ids', [])
        return base_items

    # Format Thinking model prompts with official enable_thinking=True (<think>\n)
    out = []
    for it in base_items:
        q_txt = _extract_clean_question(ds, it, tokenizer)
        if ds == 'gsm8k':
            user_msg = f"{q_txt}\nPlease reason step by step, and on the final line write strictly 'The answer is <number>' with no currency symbol, units, or markdown formatting."
            max_gen = 3072
        elif ds in ('math500', 'math_level5'):
            user_msg = f"{q_txt}\nPlease reason step by step, and put your final answer within \\boxed{{}}."
            max_gen = 3584
        elif ds == 'arc_c':
            user_msg = f"{q_txt}\nThink carefully and finish with 'The answer is <A/B/C/D>'."
            max_gen = 2048
        elif ds == 'mbpp_plus':
            user_msg = f"Write a complete, correct Python function that satisfies the following specification and assertion. Put your final Python code inside a single ```python code block.\n\n{q_txt}"
            max_gen = 3072
        else:
            raise ValueError(ds)
        prompt = tokenizer.apply_chat_template(
            [{'role': 'user', 'content': user_msg}],
            tokenize=False, add_generation_prompt=True, enable_thinking=True,
        )
        ids = tokenizer.encode(prompt, add_special_tokens=False)
        out_it = dict(it)
        out_it['context_ids'] = ids
        out_it['tail_ids'] = []
        out_it['max_gen'] = max_gen
        out_it['until'] = []
        out.append(out_it)
    return out


def score_model_records(ds: str, items: list[dict], recs: dict[int, dict]) -> dict:
    if ds in ORIG_DATASETS:
        return score_orig_records(ds, items, recs)
    return score_extended_records(ds, items, recs)


class HybridFullKVDecoderMultiL:
    """Bit-exact Full KV decoder supporting arbitrary L (24L or 48L) via GPU + double-buffered CPU streaming."""

    def __init__(self, packed: PackedOuroBackbone, shared: dict, max_gen: int, gpu_kv_gb: float = 26.0):
        self.packed = packed
        self.L = packed.num_layers
        self.device = packed.lm_head_w.device
        self.N = int(shared['N'])
        self.max_gen = int(max_gen)
        self.cap = self.N + self.max_gen + 2
        self.pos = self.N
        self.bufs = packed.alloc_decode_buffers(1, self.device)
        self.is_pinned = bool(shared['is_pinned'])
        self.kv_src = shared['kv_src']

        slice_bytes = 2 * NUM_HEADS * self.cap * HEAD_DIM * 2
        n_total = NUM_LOOPS * self.L
        torch.cuda.empty_cache()
        free_b, _ = torch.cuda.mem_get_info(self.device)
        safe_free_b = max(0, int(free_b) - int(2.5 * (1024 ** 3)))
        avail_bytes = min(int(gpu_kv_gb * (1024 ** 3)), safe_free_b)
        if n_total * slice_bytes <= avail_bytes:
            self.n_gpu = n_total
        else:
            self.n_gpu = max(0, (avail_bytes - 3 * slice_bytes) // slice_bytes)

        self.gpu_k, self.gpu_v = [None] * self.n_gpu, [None] * self.n_gpu
        for idx in range(self.n_gpu):
            r, l = divmod(idx, self.L)
            gk = torch.empty((1, NUM_HEADS, self.cap, HEAD_DIM), device=self.device, dtype=torch.bfloat16)
            gv = torch.empty((1, NUM_HEADS, self.cap, HEAD_DIM), device=self.device, dtype=torch.bfloat16)
            if self.is_pinned:
                gk[0, :, :self.N, :].copy_(self.kv_src[l, 0, r], non_blocking=True)
                gv[0, :, :self.N, :].copy_(self.kv_src[l, 1, r], non_blocking=True)
            else:
                gk[0, :, :self.N, :].copy_(self.kv_src[l][r][0])
                gv[0, :, :self.N, :].copy_(self.kv_src[l][r][1])
            self.gpu_k[idx], self.gpu_v[idx] = gk, gv

        self.n_cpu = n_total - self.n_gpu
        if self.n_cpu > 0:
            self.cpu_k_tail = [torch.empty((NUM_HEADS, self.max_gen + 2, HEAD_DIM), dtype=torch.bfloat16) for _ in range(self.n_cpu)]
            self.cpu_v_tail = [torch.empty((NUM_HEADS, self.max_gen + 2, HEAD_DIM), dtype=torch.bfloat16) for _ in range(self.n_cpu)]
            self.stage_k = [torch.empty((1, NUM_HEADS, self.cap, HEAD_DIM), device=self.device, dtype=torch.bfloat16) for _ in range(2)]
            self.stage_v = [torch.empty((1, NUM_HEADS, self.cap, HEAD_DIM), device=self.device, dtype=torch.bfloat16) for _ in range(2)]
            self.copy_stream = torch.cuda.Stream(device=self.device)
            self.ev_ready = [torch.cuda.Event(), torch.cuda.Event()]
            self.ev_done = [torch.cuda.Event(), torch.cuda.Event()]
        else:
            self.cpu_k_tail = self.cpu_v_tail = self.stage_k = self.stage_v = self.copy_stream = None
        torch.cuda.synchronize()

    def _prefetch(self, cpu_i: int, buf_id: int, dec_len: int):
        r, l = divmod(self.n_gpu + cpu_i, self.L)
        with torch.cuda.stream(self.copy_stream):
            self.copy_stream.wait_event(self.ev_done[buf_id])
            self.stage_k[buf_id][0, :, :self.N, :].copy_(self.kv_src[l, 0, r], non_blocking=True)
            self.stage_v[buf_id][0, :, :self.N, :].copy_(self.kv_src[l, 1, r], non_blocking=True)
            if dec_len > 0:
                self.stage_k[buf_id][0, :, self.N:self.N + dec_len, :].copy_(self.cpu_k_tail[cpu_i][:, :dec_len, :], non_blocking=True)
                self.stage_v[buf_id][0, :, self.N:self.N + dec_len, :].copy_(self.cpu_v_tail[cpu_i][:, :dec_len, :], non_blocking=True)
            self.ev_ready[buf_id].record(self.copy_stream)

    @torch.inference_mode()
    def decode_step(self, tok_ids: torch.Tensor) -> torch.Tensor:
        packed, L, pos = self.packed, self.L, self.pos
        dec_len = pos - self.N
        pos_ids = torch.tensor([[pos]], device=self.device, dtype=torch.long)
        hidden = packed.embed_tokens(tok_ids).clone()
        cos, sin = packed.rotary_emb(hidden, pos_ids)
        cs = torch.cuda.current_stream(self.device)
        if self.n_cpu > 0:
            self.ev_done[0].record(cs); self.ev_done[1].record(cs)
            self._prefetch(0, 0, dec_len)
        for r in range(NUM_LOOPS):
            for l in range(L):
                idx = r * L + l
                q, k, v = packed.decode_layer_pre_attn(l, hidden, cos, sin, self.bufs)
                if idx < self.n_gpu:
                    gk, gv = self.gpu_k[idx], self.gpu_v[idx]
                    gk[:, :, pos:pos + 1, :].copy_(k); gv[:, :, pos:pos + 1, :].copy_(v)
                    o = F.scaled_dot_product_attention(q, gk[:, :, :pos + 1, :], gv[:, :, :pos + 1, :], is_causal=False).transpose(1, 2).contiguous()
                else:
                    cpu_i = idx - self.n_gpu
                    bid = cpu_i & 1
                    if cpu_i + 1 < self.n_cpu:
                        self._prefetch(cpu_i + 1, bid ^ 1, dec_len)
                    cs.wait_event(self.ev_ready[bid])
                    sk, sv = self.stage_k[bid], self.stage_v[bid]
                    sk[:, :, pos:pos + 1, :].copy_(k); sv[:, :, pos:pos + 1, :].copy_(v)
                    self.cpu_k_tail[cpu_i][:, dec_len, :].copy_(k[0, :, 0, :], non_blocking=True)
                    self.cpu_v_tail[cpu_i][:, dec_len, :].copy_(v[0, :, 0, :], non_blocking=True)
                    o = F.scaled_dot_product_attention(q, sk[:, :, :pos + 1, :], sv[:, :, :pos + 1, :], is_causal=False).transpose(1, 2).contiguous()
                    self.ev_done[bid].record(cs)
                hidden = packed.decode_layer_post_attn(l, hidden, o, self.bufs)
            fused_rmsnorm(hidden, packed.final_norm_w, packed.eps, out=hidden)
        self.pos += 1
        return torch.matmul(hidden, packed.lm_head_w.t())

    def close(self):
        self.gpu_k = self.gpu_v = self.cpu_k_tail = self.cpu_v_tail = self.stage_k = self.stage_v = None


class HybridCompressedV3DecoderMultiL:
    """Bit-exact CPU-slab fallback for Head-A2KV v3 ONLY when compressed KV exceeds 26 GiB (i.e. 48L 64K @ 50%!).

    Runs the exact same C++ OpenMP v3 solver (`head_a1_roots_sink` + `select_anchors_v3` + `solve_anchored_v3`
    + `materialize_anchored_pinned` + `build_anchored_head_routes`) into host RAM and streams layer slices
    during decode (~16-32 steps on LongBench-v2), guaranteeing 0 OOM and 100% parity with HeadA2KVv3Engine!
    """

    def __init__(self, packed: PackedOuroBackbone, shared: dict, rkw: dict, max_gen: int, omp_threads: int = 8):
        self.packed = packed
        self.L = packed.num_layers
        self.device = packed.lm_head_w.device
        self.N = int(shared['N'])
        self.pos = self.N
        self.max_gen = int(max_gen)
        self.bufs = packed.alloc_decode_buffers(1, self.device)
        L, H, N = self.L, NUM_HEADS, self.N

        cov_lr = shared['cov_lr']
        peak_lr = shared['peak_lr']
        d6 = shared['d6']
        head_norm = shared['norm2']
        cov_q = float(shared['cov_queries'])
        br = float(rkw.get('prefill_budget_ratio', rkw['budget_ratio']))
        k_scale = float(rkw.get('k_scale', 1.0))
        l0_dual = bool(rkw.get('l0_dual', True))
        l3_boost = float(rkw.get('l3_boost', 1.0))
        metric_nearest = bool(rkw.get('metric_nearest', True))
        amode = str(rkw.get('anchor_mode', 'kv_ha23'))
        if amode == 'auto':
            amode = 'R3' if br >= 0.40 else 'kv_ha23'

        scale_lhk = (1.0 / np.maximum(head_norm, 1e-6)).astype(np.float32)
        if k_scale != 1.0:
            scale_lhk[:, :, 0] *= k_scale
        scale_lhk = np.ascontiguousarray(scale_lhk)

        mass_lhn4 = np.transpose((cov_lr / max(cov_q, 1.0)).astype(np.float32), (0, 2, 3, 1))
        peak_lh = peak_lr.max(axis=1)
        a2_w = str(rkw.get('a2_weight', 'mass'))
        if a2_w == 'mass_peak':
            m_sum = mass_lhn4.sum(axis=-1, keepdims=True)
            m_share = np.where(m_sum > 1e-12, mass_lhn4 / np.maximum(m_sum, 1e-12), 0.25).astype(np.float32)
            beta = float(rkw.get('a2_peak_beta', 0.50))
            m_tot = np.transpose((cov_lr.sum(axis=1) / max(cov_q, 1.0)).astype(np.float32), (0, 1, 2))
            w_tot = (1.0 - beta) * m_tot + beta * peak_lh
            w_lhn4 = np.ascontiguousarray(w_tot[:, :, :, None] * m_share, dtype=np.float32)
        else:
            w_lhn4 = np.ascontiguousarray(mass_lhn4, dtype=np.float32)
        if not bool(rkw.get('use_loop_w', False)):
            w_lhn4 = np.ascontiguousarray(np.broadcast_to(w_lhn4.mean(axis=-1, keepdims=True), w_lhn4.shape), dtype=np.float32)

        pk_eff = peak_lh
        pk_k = int(rkw.get('peak_pool_k', 1))
        if pk_k > 1:
            pt = torch.from_numpy(peak_lh).view(L * H, 1, N)
            pk_eff = F.max_pool1d(pt, kernel_size=pk_k, stride=1, padding=pk_k // 2).view(L, H, N).numpy()

        avail = np.full((L, H, 2, N), 15, dtype=np.uint8)
        eligible = np.ones((L, H, N), dtype=np.uint8)
        recent = min(N, max(int(rkw.get('recent_min', 64)), int(math.ceil(float(rkw.get('recent_frac', 0.05)) * N))))
        sink_end = min(int(rkw.get('sink_tokens', 4)), max(0, N - recent))
        tau = rkw.get('adaptive_tau', 0.99)
        if tau is None:
            roots = eligible.copy()
        else:
            roots = head_a1_roots_sink_cpu_omp(pk_eff, eligible, recent=recent, sink_tokens=sink_end, tau=float(tau), num_threads=omp_threads)

        total_budget_vecs = int(math.floor(L * 4 * H * 2 * N * br))
        l0_mult = 4 if l0_dual else 2
        used_root_vecs = int(roots[0].sum()) * l0_mult + int(roots[1:].sum()) * 2
        if used_root_vecs > total_budget_vecs:
            need_drop = (used_root_vecs - total_budget_vecs + 1) // 2
            prot = np.zeros((L, H, N), dtype=bool)
            if sink_end > 0: prot[:, :, :sink_end] = True
            if recent > 0: prot[:, :, N - recent:] = True
            cand = np.flatnonzero(((roots != 0) & (~prot)).ravel())
            if len(cand) >= need_drop:
                sc_c = pk_eff.ravel()[cand]
                roots.ravel()[cand[np.argpartition(sc_c, min(need_drop, len(cand) - 1))[:need_drop]]] = 0

        anchor_lhk = select_anchors_v3_cpu_omp(d6, scale_lhk, w_lhn4, anchor_mode=amode, l0_dual=l0_dual, l3_boost=l3_boost, num_threads=omp_threads)
        live = np.ascontiguousarray(np.broadcast_to(roots[:, :, None, :], (L, H, 2, N)))
        chosen = solve_anchored_v3_cpu_omp(d6, scale_lhk, w_lhn4, avail, live, anchor_lhk, total_budget_vecs=total_budget_vecs,
                                           l0_dual=l0_dual, l3_boost=l3_boost, metric_nearest=metric_nearest, num_threads=omp_threads)

        counts = _POPCOUNT_LUT[chosen].reshape(L * H * 2, N).sum(axis=1)
        total_vecs = int(counts.sum())
        slice_offs = np.zeros(L * H * 2, dtype=np.int64)
        if len(counts) > 1: slice_offs[1:] = np.cumsum(counts[:-1])
        all_sids = np.arange(total_vecs, dtype=np.int32)
        self.vec_cpu = torch.empty((max(1, total_vecs), HEAD_DIM), dtype=torch.bfloat16)
        own_raw = materialize_anchored_pinned_cpu_omp(shared['kv_src'], chosen, all_sids, slice_offs, self.vec_cpu, num_threads=omp_threads)
        nls, rk_b, rv_b, _, max_nl, _ = build_anchored_head_routes_cpu_omp(
            chosen, own_raw, anchor_lhk, peak_lh, d6=d6 if metric_nearest else None,
            metric_nearest=metric_nearest, num_threads=omp_threads,
        )
        self.nls = nls  # [L, H] int32
        self.rk = torch.from_numpy(np.maximum(rk_b, 0)).long()  # [L, 4, H, max_nl]
        self.rv = torch.from_numpy(np.maximum(rv_b, 0)).long()
        self.max_nl = int(max_nl)
        self.total_vecs = total_vecs
        self.pre_pld = float(total_vecs * HEAD_DIM * 2) / float(packed.full_bytes_per_tok * N)
        self.live_frac = float(nls.sum()) / float(L * H * N)
        self.tail_k = [[torch.empty((H, self.max_gen + 2, HEAD_DIM), device=self.device, dtype=torch.bfloat16) for _ in range(L)] for _ in range(NUM_LOOPS)]
        self.tail_v = [[torch.empty((H, self.max_gen + 2, HEAD_DIM), device=self.device, dtype=torch.bfloat16) for _ in range(L)] for _ in range(NUM_LOOPS)]
        self.dec_n = 0

    @torch.inference_mode()
    def decode_step(self, tok_ids: torch.Tensor) -> torch.Tensor:
        packed, L, pos = self.packed, self.L, self.pos
        pos_ids = torch.tensor([[pos]], device=self.device, dtype=torch.long)
        hidden = packed.embed_tokens(tok_ids).clone()
        cos, sin = packed.rotary_emb(hidden, pos_ids)
        dn = self.dec_n
        mnl = self.max_nl
        tot_k = mnl + dn + 1
        arange_nl = torch.arange(mnl, device=self.device).unsqueeze(0)
        for r in range(NUM_LOOPS):
            for l in range(L):
                q, k, v = packed.decode_layer_pre_attn(l, hidden, cos, sin, self.bufs)
                self.tail_k[r][l][:, dn, :].copy_(k[0, :, 0, :])
                self.tail_v[r][l][:, dn, :].copy_(v[0, :, 0, :])
                if mnl > 0:
                    k_pre = self.vec_cpu[self.rk[l, r]].to(self.device, non_blocking=False)  # [H, mnl, D]
                    v_pre = self.vec_cpu[self.rv[l, r]].to(self.device, non_blocking=False)
                    k_all = torch.cat((k_pre, self.tail_k[r][l][:, :dn + 1, :]), dim=1).unsqueeze(0)
                    v_all = torch.cat((v_pre, self.tail_v[r][l][:, :dn + 1, :]), dim=1).unsqueeze(0)
                    nl_t = torch.from_numpy(self.nls[l]).to(self.device).unsqueeze(1)
                    mask = torch.ones((1, NUM_HEADS, 1, tot_k), device=self.device, dtype=torch.bool)
                    mask[0, :, 0, :mnl] = (arange_nl < nl_t)
                    o = F.scaled_dot_product_attention(q, k_all, v_all, attn_mask=mask, is_causal=False).transpose(1, 2).contiguous()
                    del k_pre, v_pre, k_all, v_all, mask
                else:
                    o = F.scaled_dot_product_attention(q, self.tail_k[r][l][:, :dn + 1, :].unsqueeze(0),
                                                       self.tail_v[r][l][:, :dn + 1, :].unsqueeze(0), is_causal=False).transpose(1, 2).contiguous()
                hidden = packed.decode_layer_post_attn(l, hidden, o, self.bufs)
            fused_rmsnorm(hidden, packed.final_norm_w, packed.eps, out=hidden)
        self.pos += 1
        self.dec_n += 1
        return torch.matmul(hidden, packed.lm_head_w.t())

    def end_payload(self) -> float:
        used_b = (self.total_vecs + self.dec_n * self.L * NUM_LOOPS * NUM_HEADS * 2) * HEAD_DIM * 2
        return float(used_b) / float(self.packed.full_bytes_per_tok * max(1, self.pos))

    def close(self):
        self.vec_cpu = self.rk = self.rv = self.tail_k = self.tail_v = None


class MultiLayerBatchedReuseEngine:
    """Parameterized B-way CUDA-Graph decoder for ALL 4 reuse arms supporting both 24L (B=10) and 48L (B=6)."""

    def __init__(self, packed: PackedOuroBackbone, batch_size: int, cap_len: int):
        self.packed = packed
        self.L = packed.num_layers
        self.B = batch_size
        self.cap_len = cap_len
        self.device = packed.lm_head_w.device
        L = self.L

        self.k_cache = [torch.empty((batch_size, NUM_HEADS, cap_len, HEAD_DIM), device=self.device, dtype=torch.bfloat16) for _ in range(L)]
        self.v_cache = [torch.empty((batch_size, NUM_HEADS, cap_len, HEAD_DIM), device=self.device, dtype=torch.bfloat16) for _ in range(L)]
        self.k_cache3 = [torch.empty((batch_size, NUM_HEADS, cap_len, HEAD_DIM), device=self.device, dtype=torch.bfloat16) for _ in range(L)]
        self.v_cache3 = [torch.empty((batch_size, NUM_HEADS, cap_len, HEAD_DIM), device=self.device, dtype=torch.bfloat16) for _ in range(L)]
        self.ws = DecodeWorkspace(batch_size, NUM_HEADS, cap_len, HEAD_DIM, num_splits=1, device=self.device, alloc_score_buf=False)
        self.bufs = packed.alloc_decode_buffers(batch_size, self.device)
        self.static_tok = torch.zeros((batch_size, 1), device=self.device, dtype=torch.long)
        self.pos_ids = torch.zeros((batch_size, 1), device=self.device, dtype=torch.long)
        self.write_pos = torch.zeros((batch_size,), device=self.device, dtype=torch.int32)
        self.attn_len = torch.ones((batch_size,), device=self.device, dtype=torch.int32)
        self.first_k = [torch.empty((batch_size, NUM_HEADS, 1, HEAD_DIM), device=self.device, dtype=torch.bfloat16) for _ in range(L)]
        self.first_v = [torch.empty((batch_size, NUM_HEADS, 1, HEAD_DIM), device=self.device, dtype=torch.bfloat16) for _ in range(L)]
        self.avg_k = [torch.empty((batch_size, NUM_HEADS, 1, HEAD_DIM), device=self.device, dtype=torch.float32) for _ in range(L)]
        self.avg_v = [torch.empty((batch_size, NUM_HEADS, 1, HEAD_DIM), device=self.device, dtype=torch.float32) for _ in range(L)]
        self.graphs, self.static_logits = {}, {}
        self.pos_ids.zero_(); self.write_pos.fill_(cap_len - 1); self.attn_len.fill_(1)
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
            self.graphs[m], self.static_logits[m] = g, lg

    def _step_body(self, method: str):
        packed, L = self.packed, self.L
        hidden = packed.embed_tokens(self.static_tok).clone()
        cos, sin = packed.rotary_emb(hidden, self.pos_ids)
        if method == 'fts':
            for r in range(NUM_LOOPS):
                for l in range(L):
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
                for l in range(L):
                    q, k, v = packed.decode_layer_pre_attn(l, hidden, cos, sin, self.bufs)
                    batched_append_direct(k, v, self.k_cache[l], self.v_cache[l], self.write_pos)
                    if method == 'first_loop' and r == 0:
                        self.first_k[l].copy_(k); self.first_v[l].copy_(v)
                    elif method == 'averaged':
                        if r == 0:
                            self.avg_k[l].copy_(k); self.avg_v[l].copy_(v)
                        else:
                            self.avg_k[l].add_(k); self.avg_v[l].add_(v)
                    o = cuda_bf16_full_decode_attn(q, self.k_cache[l], self.v_cache[l], self.attn_len, self.ws, packed.scaling)
                    hidden = packed.decode_layer_post_attn(l, hidden, o, self.bufs)
                fused_rmsnorm(hidden, packed.final_norm_w, packed.eps, out=hidden)
            if method == 'first_loop':
                for l in range(L):
                    batched_append_direct(self.first_k[l], self.first_v[l], self.k_cache[l], self.v_cache[l], self.write_pos)
            elif method == 'averaged':
                for l in range(L):
                    batched_append_direct((self.avg_k[l] * 0.25).to(torch.bfloat16), (self.avg_v[l] * 0.25).to(torch.bfloat16),
                                          self.k_cache[l], self.v_cache[l], self.write_pos)
        return torch.matmul(hidden, packed.lm_head_w.t())

    @torch.inference_mode()
    def decode_batch(self, method: str, tokenizer, eos: set, kv0_list, kv3_list, init_logits_list, N_list, max_gen_list, until_list):
        m_cnt, L = len(N_list), self.L
        for b in range(m_cnt):
            Nb = N_list[b]
            for l in range(L):
                self.k_cache[l][b, :, :Nb, :].copy_(kv0_list[b][l][0])
                self.v_cache[l][b, :, :Nb, :].copy_(kv0_list[b][l][1])
                if method == 'fts':
                    self.k_cache3[l][b, :, :Nb, :].copy_(kv3_list[b][l][0])
                    self.v_cache3[l][b, :, :Nb, :].copy_(kv3_list[b][l][1])
        cur_tok = [int(init_logits_list[b][:, -1].argmax(-1).item()) for b in range(m_cnt)]
        gens = [[] for _ in range(m_cnt)]
        seq_lens = list(N_list)
        active = [True] * m_cnt
        tok_cpu = torch.zeros((self.B, 1), dtype=torch.long)
        pos_cpu = torch.zeros((self.B, 1), dtype=torch.long)
        wp_cpu = torch.full((self.B,), self.cap_len - 1, dtype=torch.int32)
        al_cpu = torch.ones((self.B,), dtype=torch.int32)
        for _ in range(max(max_gen_list)):
            any_n = False
            for b in range(m_cnt):
                if not active[b]: continue
                tid = cur_tok[b]
                gens[b].append(tid)
                if tid in eos or len(gens[b]) >= max_gen_list[b]:
                    active[b] = False; continue
                if until_list[b]:
                    txt = tokenizer.decode(gens[b], skip_special_tokens=False)
                    if any(u and u in txt for u in until_list[b]):
                        active[b] = False; continue
                any_n = True
            if not any_n: break
            wp_cpu.fill_(self.cap_len - 1); al_cpu.fill_(1); pos_cpu.zero_(); tok_cpu.zero_()
            for b in range(m_cnt):
                if active[b]:
                    tok_cpu[b, 0] = cur_tok[b]; pos_cpu[b, 0] = seq_lens[b]
                    wp_cpu[b] = seq_lens[b]; al_cpu[b] = seq_lens[b] + 1
            self.static_tok.copy_(tok_cpu, non_blocking=True)
            self.pos_ids.copy_(pos_cpu, non_blocking=True)
            self.write_pos.copy_(wp_cpu, non_blocking=True)
            self.attn_len.copy_(al_cpu, non_blocking=True)
            self.graphs[method].replay()
            next_toks = self.static_logits[method][:, -1].argmax(-1).tolist()
            for b in range(m_cnt):
                if active[b]:
                    seq_lens[b] += 1; cur_tok[b] = int(next_toks[b])
        return [tokenizer.decode(g, skip_special_tokens=True) for g in gens], gens


@torch.inference_mode()
def run_aligned_v3_multi(packed, tokenizer, eos, it, pre_br, fin_br, arm_name, is_thinking, omp_threads, short_eng_box):
    """Exact frozen Head-A2KV v3 matched 1:1 to baseline's (pre_br, fin_br) for 24L or 48L Ouro."""
    t0 = time.perf_counter()
    device = packed.lm_head_w.device
    full_bpt = float(packed.full_bytes_per_tok)
    ids = torch.tensor([it['context_ids']], device=device, dtype=torch.long)
    tail_ids = list(it.get('tail_ids', []))
    N = ids.shape[1]
    is_long = (N >= LONG_THRESH)
    obs_w = 64 if is_long else None
    max_gen = int(it['max_gen'])
    until = list(it.get('until', []))
    tot_len = N + len(tail_ids) + max_gen + 4

    sh = extract_shared_head_v2_prefill(packed, ids, obs_window=obs_w, omp_threads=omp_threads)
    if not is_long:
        if pre_br >= 0.999 and fin_br >= 0.999:
            rkw = dict(
                budget_ratio=1.0, prefill_budget_ratio=1.0, evict_mode='none', global_live_cap=1.0,
                adaptive_tau=None, l0_dual=False, l0_noev=False, l0_boost=1.0, paired_kv=False,
                vnest_kv=False, v_cent123_k1=False, anchor_mode='R3', use_loop_w=False, k_scale=1.0,
                l3_boost=1.0, metric_nearest=True, sink_tokens=0, recent_frac=0.0, recent_min=0,
                a2_weight='mass', a2_peak_beta=0.0, peak_pool_k=1, stats_stride=999999,
            )
            ci = 999999
        else:
            is_low = (fin_br < 0.30)
            rkw = dict(
                budget_ratio=min(1.0, fin_br), prefill_budget_ratio=min(1.0, pre_br),
                evict_mode='global_peak' if is_low else 'none', global_live_cap=0.94, adaptive_tau=None,
                l0_dual=True, l0_noev=(not is_low), l0_boost=1.0, paired_kv=is_low, vnest_kv=False,
                v_cent123_k1=is_low, anchor_mode='ha23' if is_low else ('R3' if pre_br >= 0.40 else 'kv_ha23'),
                use_loop_w=True, k_scale=0.5, l3_boost=1.0, metric_nearest=True, sink_tokens=4,
                recent_frac=0.15, recent_min=12, a2_weight='mass', a2_peak_beta=0.0, peak_pool_k=1, stats_stride=1,
            )
            ci = 32
    else:
        tau_l = 0.95 if fin_br < 0.18 else 0.99
        rkw = dict(
            budget_ratio=min(1.0, fin_br), prefill_budget_ratio=min(1.0, pre_br),
            evict_mode='tau', global_live_cap=1.0, adaptive_tau=tau_l, l0_dual=True, l0_noev=False,
            l0_boost=1.0, paired_kv=False, vnest_kv=False, v_cent123_k1=False, anchor_mode='kv_ha23',
            use_loop_w=False, k_scale=1.0, l3_boost=1.0, metric_nearest=True, sink_tokens=4,
            recent_frac=0.05, recent_min=64, a2_weight='mass_peak', a2_peak_beta=0.50, peak_pool_k=15, stats_stride=4,
        )
        ci = 32

    if tot_len <= 5120:
        need_cap = 3072 if tot_len <= 3072 else 5120
        if short_eng_box[0] is None or short_eng_box[1] < need_cap:
            if short_eng_box[0] is not None:
                short_eng_box[0].close(); short_eng_box[0] = None; torch.cuda.empty_cache()
            short_eng_box[0] = HeadA2KVv3Engine(
                packed, batch_size=1, max_len=need_cap, budget_ratio=1.0,
                evict_mode='none', l0_dual=False, paired_kv=False,
                compress_interval=32, stats_stride=1, omp_threads=omp_threads,
            )
            short_eng_box[1] = need_cap
        eng = short_eng_box[0]
        eng.compress_interval = ci
        eng.reset_for_arm(**rkw)
        own_eng, use_graph = False, True
    elif tot_len * max(rkw['budget_ratio'], rkw['prefill_budget_ratio']) * full_bpt > 26 * (1024 ** 3):
        hdec = HybridCompressedV3DecoderMultiL(packed, sh, rkw, max_gen=len(tail_ids) + max_gen, omp_threads=omp_threads)
        lg = sh['logits']
        for tid_t in tail_ids:
            lg = hdec.decode_step(torch.tensor([[tid_t]], device=device, dtype=torch.long))
        tok = lg[:, -1].argmax(-1, keepdim=True)
        gen = []
        for step in range(max_gen):
            tid = int(tok.item()); gen.append(tid)
            if tid in eos: break
            if until and any(u and u in tokenizer.decode(gen, skip_special_tokens=False) for u in until): break
            if step + 1 < max_gen:
                lg = hdec.decode_step(tok); tok = lg[:, -1].argmax(-1, keepdim=True)
        ans_t, raw_t = _decode_and_extract(tokenizer, gen, is_thinking, it['task'])
        rec = dict(
            idx=it['idx'], doc_id=it['doc_id'], task=it['task'], subtask=it['subtask'],
            method=arm_name, mode='long' if is_long else 'short',
            prompt_tokens=N + len(tail_ids), gen_tokens=len(gen),
            text=ans_t, raw_text=raw_t,
            target_pre_br=round(pre_br, 5), target_fin_br=round(fin_br, 5),
            actual_pre_payload=round(hdec.pre_pld, 5), actual_end_payload=round(hdec.end_payload(), 5),
            prefill_live_pct=round(100.0 * hdec.live_frac, 2), end_live_pct=round(100.0 * hdec.live_frac, 2),
            seconds=round(time.perf_counter() - t0, 3),
        )
        hdec.close(); del hdec, sh
        _trim_host(); torch.cuda.empty_cache()
        return rec
    else:
        eng = HeadA2KVv3Engine(
            packed, batch_size=1, max_len=tot_len,
            budget_ratio=rkw['budget_ratio'], prefill_budget_ratio=rkw['prefill_budget_ratio'],
            evict_mode=rkw['evict_mode'], global_live_cap=rkw['global_live_cap'], adaptive_tau=rkw['adaptive_tau'],
            l0_dual=rkw['l0_dual'], l0_noev=rkw['l0_noev'], paired_kv=rkw['paired_kv'], vnest_kv=False,
            v_cent123_k1=rkw['v_cent123_k1'], anchor_mode=rkw['anchor_mode'], use_loop_w=rkw['use_loop_w'],
            k_scale=rkw['k_scale'], metric_nearest=True, recent_frac=rkw['recent_frac'], recent_min=rkw['recent_min'],
            sink_tokens=rkw['sink_tokens'], a2_weight=rkw['a2_weight'], a2_peak_beta=rkw['a2_peak_beta'],
            obs_window=obs_w, peak_pool_k=rkw['peak_pool_k'], compress_interval=ci, stats_stride=rkw['stats_stride'],
            omp_threads=omp_threads,
        )
        own_eng, use_graph = True, (max_gen > 64)

    lg = eng.load_from_shared_prefill(sh)
    pre_pld = eng.resident_kv_bytes() / (full_bpt * N)
    pre_lv = eng.avg_live_frac()
    for tid_t in tail_ids:
        lg = eng.decode_step(torch.tensor([[tid_t]], device=device, dtype=torch.long), use_graph=use_graph)
    tok = lg[:, -1].argmax(-1, keepdim=True)
    gen = []
    for step in range(max_gen):
        tid = int(tok.item())
        gen.append(tid)
        if tid in eos: break
        if until and any(u and u in tokenizer.decode(gen, skip_special_tokens=False) for u in until):
            break
        if step + 1 < max_gen:
            lg = eng.decode_step(tok, use_graph=use_graph)
            tok = lg[:, -1].argmax(-1, keepdim=True)
    end_pld = eng.resident_kv_bytes() / (full_bpt * max(1, eng.n))
    end_lv = eng.avg_live_frac()
    ans_t, raw_t = _decode_and_extract(tokenizer, gen, is_thinking, it['task'])
    rec = dict(
        idx=it['idx'], doc_id=it['doc_id'], task=it['task'], subtask=it['subtask'],
        method=arm_name, mode='long' if is_long else 'short',
        prompt_tokens=N + len(tail_ids), gen_tokens=len(gen),
        text=ans_t,
        raw_text=raw_t,
        target_pre_br=round(pre_br, 5), target_fin_br=round(fin_br, 5),
        actual_pre_payload=round(pre_pld, 5), actual_end_payload=round(end_pld, 5),
        prefill_live_pct=round(100.0 * pre_lv, 2), end_live_pct=round(100.0 * end_lv, 2),
        seconds=round(time.perf_counter() - t0, 3),
    )
    if own_eng:
        eng.close(); del eng
    del sh
    if N >= 4096:
        _trim_host(); torch.cuda.empty_cache()
    return rec


FROZEN_V4_KW = dict(
    k_weight_mode='mass',
    k_scale_mode='head_norm',
    k_scale=3.5,
    k_centroid=False,
    v_centroid=True,
    restrict_23=False,
    allow_evict=True,
    evict_additive=3,
    evict_c=0.0,
    evict_c2=2.0,
    evict_pk_support_gamma=1.0,
    evict_pk_c=64.0,
    evict_peak_beta=0.0,
    evict_raw_pk=0.0,
    peak_beta=0.15,
    loop_depth_gamma=0.0,
    peak_pool_k=15,
    sink_tokens=4,
    recent_frac=0.05,
    recent_min=16,
)
FROZEN_V4_PREFILL_KW = dict(
    obs_window=512,
    compute_qproj=False,
    obs_decay_tau=64.0,
    obs_decay_bg=0.15,
    obs_unit_mean=True,
    obs_pk_pow=0.50,
)


@torch.inference_mode()
def run_v4_from_shared_multi(packed, tokenizer, eos, sh, it, pre_br, fin_br, arm_name, is_thinking, omp_threads, v4_short_box, v4_kw=None):
    """Run unified zero-branch HeadA2KVv4JointEngine on 24L/48L Base or Thinking Ouro from precomputed `sh`."""
    t_a = time.perf_counter()
    device = packed.lm_head_w.device
    full_bpt = float(packed.full_bytes_per_tok)
    N = int(sh['N'])
    tail_ids = list(it.get('tail_ids', []))
    max_gen = int(it['max_gen'])
    until = list(it.get('until', []))
    tot_len = N + len(tail_ids) + max_gen + 8
    kw = dict(FROZEN_V4_KW if v4_kw is None else v4_kw)

    reusable_lim = 4608 if packed.num_layers <= 24 else 3584
    if tot_len <= reusable_lim:
        need_cap = 3584 if tot_len <= 3584 else reusable_lim
        if v4_short_box[0] is None or v4_short_box[1] < need_cap:
            if v4_short_box[0] is not None:
                v4_short_box[0].close(); v4_short_box[0] = None; torch.cuda.empty_cache()
            v4_short_box[0] = HeadA2KVv4JointEngine(
                packed, max_len=need_cap, budget_ratio=fin_br, prefill_budget_ratio=pre_br,
                slab_ratio_cap=1.0, compress_interval=32, stats_stride=1, omp_threads=omp_threads, **kw,
            )
            v4_short_box[1] = need_cap
        else:
            v4_short_box[0].reset_for_arm(
                budget_ratio=fin_br, prefill_budget_ratio=pre_br,
                compress_interval=32, stats_stride=1, omp_threads=omp_threads, **kw,
            )
        eng, own_eng, use_graph = v4_short_box[0], False, True
    else:
        eng = HeadA2KVv4JointEngine(
            packed, max_len=tot_len, budget_ratio=fin_br, prefill_budget_ratio=pre_br,
            slab_ratio_cap=max(pre_br, fin_br), compress_interval=32, stats_stride=1, omp_threads=omp_threads, **kw,
        )
        own_eng, use_graph = True, (len(tail_ids) + max_gen > 64)

    lg = eng.load_from_shared_prefill(sh)
    pre_st = dict(eng.last_stats)
    pre_pld = eng.resident_kv_bytes() / (full_bpt * N)
    pre_lv = 100.0 * eng.avg_live_frac()
    for tid_t in tail_ids:
        lg = eng.decode_step(torch.tensor([[int(tid_t)]], device=device, dtype=torch.long), use_graph=use_graph)
    tok = lg[:, -1].argmax(-1, keepdim=True)
    gen = []
    for step in range(max_gen):
        tid = int(tok.item())
        gen.append(tid)
        if tid in eos:
            break
        if until and any(u and u in tokenizer.decode(gen, skip_special_tokens=False) for u in until):
            break
        if step + 1 < max_gen:
            lg = eng.decode_step(tok, use_graph=use_graph)
            tok = lg[:, -1].argmax(-1, keepdim=True)
    eng.flush_pending()
    end_pld = eng.resident_kv_bytes() / (full_bpt * max(1, eng.n))
    end_lv = 100.0 * eng.avg_live_frac()
    end_mask = eng.state['mask']
    end_ks = int(_POP4[end_mask[:, :, 0, :]].sum())
    end_vs = int(_POP4[end_mask[:, :, 1, :]].sum())
    end_kp = round(100.0 * end_ks / max(1, end_ks + end_vs), 1)
    ans_t, raw_t = _decode_and_extract(tokenizer, gen, is_thinking, it.get('task', ''))
    rec = dict(
        idx=it['idx'], doc_id=it['doc_id'], task=it.get('task', ''), subtask=it.get('subtask', ''),
        method=arm_name, mode='unified_v4_zero_branch',
        prompt_tokens=N + len(tail_ids), gen_tokens=len(gen),
        text=ans_t, raw_text=raw_t,
        target_pre_br=round(pre_br, 5), target_fin_br=round(fin_br, 5),
        actual_pre_payload=round(pre_pld, 5), actual_end_payload=round(end_pld, 5),
        prefill_live_pct=round(pre_lv, 2), end_live_pct=round(end_lv, 2),
        pre_k_pct=pre_st['k_pct'], pre_v_pct=pre_st['v_pct'],
        end_k_pct=end_kp, end_v_pct=round(100.0 - end_kp, 1),
        anc_k_hist=pre_st['anc_k_hist'], anc_v_hist=pre_st['anc_v_hist'], anc_diff_pct=pre_st['anc_diff_pct'],
        seconds=round(time.perf_counter() - t_a, 3),
    )
    if own_eng:
        eng.close(); del eng
        if N >= 4096:
            torch.cuda.empty_cache()
    return rec


@torch.inference_mode()
def run_pruning_batch_multi(packed, tokenizer, eos, chunk, calibration, is_thinking):
    """Bit-exact batched pruning (H2O, SnapKV-D, R-KV, TriAttention) supporting both 24L and 48L Ouro!"""
    device, L = packed.lm_head_w.device, packed.num_layers
    B_c = len(chunk)
    need_h2o = any(m.startswith('h2o') for _, miss in chunk for m in miss)
    kv_all, scores_all_b, queries_all_b, init_logits_b = [], [], [], []
    N_list, mg_list, un_list = [], [], []
    arm_order, arm_set = [], set()
    for it, miss in chunk:
        for m in miss:
            if m not in arm_set: arm_set.add(m); arm_order.append(m)
        ids = torch.tensor([it['context_ids']], device=device, dtype=torch.long)
        N = ids.shape[1]
        N_list.append(N); mg_list.append(int(it['max_gen'])); un_list.append(list(it.get('until', [])))
        kv_l = [[None] * NUM_LOOPS for _ in range(L)]
        h2o_s = [[None] * NUM_LOOPS for _ in range(L)]
        q_t = [[None] * NUM_LOOPS for _ in range(L)]
        pos_ids = torch.arange(N, device=device).unsqueeze(0)
        hidden = packed.embed_tokens(ids)
        cos, sin = packed.rotary_emb(hidden, pos_ids)
        for r in range(NUM_LOOPS):
            for l in range(L):
                q, k, v = packed.prefill_qkv(l, hidden)
                q, k = _apply_rope(q, k, cos, sin)
                q_t[l][r] = q[0, :, -128:, :].clone()
                if need_h2o:
                    o, _, mh = a2kv_prefill_attn_with_stats(q, k, v, packed.scaling, need_peak=False, return_per_head=True)
                    h2o_s[l][r] = mh[0].to(torch.bfloat16); del mh
                else:
                    o = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).contiguous()
                    h2o_s[l][r] = torch.zeros((NUM_HEADS, N), device=device, dtype=torch.bfloat16)
                del q
                hidden = packed.prefill_post_attn(l, hidden, o); del o
                kv_l[l][r] = (k[0].clone(), v[0].clone()); del k, v
            fused_rmsnorm(hidden, packed.final_norm_w, packed.eps, out=hidden)
        init_logits_b.append(torch.matmul(hidden[:, -1:, :], packed.lm_head_w.t()))
        del hidden, cos, sin, pos_ids
        kv_all.append(kv_l)
        scores_all_b.append([torch.stack(h2o_s[l], dim=0) for l in range(L)])
        queries_all_b.append([torch.stack(q_t[l], dim=0) for l in range(L)])

    results = [{} for _ in range(B_c)]
    for m in arm_order:
        t_a = time.perf_counter()
        algo, cap_div = (m[:-3], 4) if m.endswith('_75') else (m, 2)
        win = {'h2o': 0, 'snapkv_d': 128, 'rkv': 8, 'triattention': 0}[algo]
        sub = [b for b in range(B_c) if m in chunk[b][1]]
        Bs = len(sub)
        max_cap = max(max(1, (N_list[b] + mg_list[b] + 2) // cap_div) + 2 for b in sub) + 1
        K_buf = [torch.empty((Bs, NUM_LOOPS, NUM_HEADS, max_cap, HEAD_DIM), device=device, dtype=torch.bfloat16) for _ in range(L)]
        V_buf = [torch.empty((Bs, NUM_LOOPS, NUM_HEADS, max_cap, HEAD_DIM), device=device, dtype=torch.bfloat16) for _ in range(L)]
        SC_buf = [torch.zeros((Bs, NUM_LOOPS, NUM_HEADS, max_cap), device=device, dtype=torch.bfloat16) for _ in range(L)]
        POS_buf = [torch.zeros((Bs, NUM_LOOPS, NUM_HEADS, max_cap), device=device, dtype=torch.long) for _ in range(L)]
        q_states = [[None] * L for _ in range(Bs)]
        cur_sizes = [0] * Bs
        for si, b in enumerate(sub):
            Nb = N_list[b]
            base_pos = torch.arange(Nb, device=device, dtype=torch.long).expand(NUM_LOOPS, NUM_HEADS, Nb).contiguous()
            sz = 0
            for l in range(L):
                kl = torch.stack([kv_all[b][l][r][0] for r in range(NUM_LOOPS)], dim=0)
                vl = torch.stack([kv_all[b][l][r][1] for r in range(NUM_LOOPS)], dim=0)
                scl = scores_all_b[b][l].clone()
                ql = queries_all_b[b][l][..., -win:, :].clone() if win > 0 else None
                t_st = ({nm: calibration[nm][l] for nm in ('q_real', 'q_imag', 'q_abs')} if algo == 'triattention' else None)
                t_om = (calibration['omega'] if algo == 'triattention' else None)
                kc, vc, scc, posc = compress_layer_bound(algo, cap_div, kl, vl, scl, base_pos.clone(), ql, Nb, t_st, t_om)
                del kl, vl, scl
                sz = kc.shape[2]
                K_buf[l][si, :, :, :sz, :].copy_(kc); V_buf[l][si, :, :, :sz, :].copy_(vc)
                SC_buf[l][si, :, :, :sz].copy_(scc); POS_buf[l][si, :, :, :sz].copy_(posc)
                del kc, vc, scc, posc
                q_states[si][l] = ql
            cur_sizes[si] = sz

        bufs = packed.alloc_decode_buffers(Bs, device)
        cur_q = ([torch.empty((Bs, NUM_LOOPS, NUM_HEADS, 1, HEAD_DIM), device=device, dtype=torch.bfloat16) for _ in range(L)] if win > 0 else None)
        cur_tok = [int(init_logits_b[b][:, -1].argmax(-1).item()) for b in sub]
        gens, ns, mgs, untils, active = [[] for _ in range(Bs)], [N_list[b] for b in sub], [mg_list[b] for b in sub], [un_list[b] for b in sub], [True] * Bs
        b_arange = torch.arange(Bs, device=device, dtype=torch.long)
        tok_cpu, pos_cpu, wp_cpu = torch.zeros((Bs, 1), dtype=torch.long), torch.zeros((Bs, 1), dtype=torch.long), torch.zeros((Bs,), dtype=torch.long)
        tok_gpu, pos_gpu, wp_gpu = torch.zeros((Bs, 1), device=device, dtype=torch.long), torch.zeros((Bs, 1), device=device, dtype=torch.long), torch.zeros((Bs,), device=device, dtype=torch.long)
        for _ in range(max(mgs)):
            any_n = False
            for si in range(Bs):
                if not active[si]: continue
                tid = cur_tok[si]; gens[si].append(tid)
                if tid in eos or len(gens[si]) >= mgs[si]: active[si] = False; continue
                if untils[si] and any(u and u in tokenizer.decode(gens[si], skip_special_tokens=False) for u in untils[si]):
                    active[si] = False; continue
                any_n = True
            if not any_n: break
            M = max(cur_sizes[si] + 1 for si in range(Bs) if active[si])
            mask_cpu = torch.zeros((Bs, 1, 1, M), dtype=torch.bool)
            for si in range(Bs):
                if active[si]:
                    tok_cpu[si, 0] = cur_tok[si]; pos_cpu[si, 0] = ns[si]; wp_cpu[si] = cur_sizes[si]
                    mask_cpu[si, 0, 0, :cur_sizes[si] + 1] = True
                else:
                    tok_cpu[si, 0] = 0; pos_cpu[si, 0] = 0; wp_cpu[si] = max_cap - 1; mask_cpu[si, 0, 0, 0] = True
            tok_gpu.copy_(tok_cpu, non_blocking=True); pos_gpu.copy_(pos_cpu, non_blocking=True); wp_gpu.copy_(wp_cpu, non_blocking=True)
            attn_mask = mask_cpu.to(device, non_blocking=True)
            if algo == 'h2o':
                for si in range(Bs):
                    if active[si]:
                        cs = cur_sizes[si]
                        for l in range(L): SC_buf[l][si, :, :, cs].zero_()
            h_c = packed.embed_tokens(tok_gpu).clone()
            c_c, s_c = packed.rotary_emb(h_c, pos_gpu)
            for r in range(NUM_LOOPS):
                for l in range(L):
                    q, k, v = packed.decode_layer_pre_attn(l, h_c, c_c, s_c, bufs)
                    K_buf[l][b_arange, r, :, wp_gpu, :] = k[:, :, 0, :]
                    V_buf[l][b_arange, r, :, wp_gpu, :] = v[:, :, 0, :]
                    if win > 0: cur_q[l][:, r].copy_(q)
                    kv_k, kv_v = K_buf[l][:, r, :, :M, :], V_buf[l][:, r, :, :M, :]
                    if algo == 'h2o':
                        sa = torch.matmul(q, kv_k.transpose(-1, -2)) * packed.scaling
                        sa.masked_fill_(~attn_mask, float('-inf'))
                        w = torch.softmax(sa, dim=-1, dtype=torch.float32).to(torch.bfloat16)
                        SC_buf[l][:, r, :, :M].add_(w[:, :, 0, :])
                        o = torch.matmul(w, kv_v).transpose(1, 2).contiguous()
                    else:
                        o = F.scaled_dot_product_attention(q, kv_k, kv_v, attn_mask=attn_mask, is_causal=False).transpose(1, 2).contiguous()
                    h_c = packed.decode_layer_post_attn(l, h_c, o, bufs)
                fused_rmsnorm(h_c, packed.final_norm_w, packed.eps, out=h_c)
            next_toks = torch.matmul(h_c, packed.lm_head_w.t())[:, -1].argmax(-1).tolist()
            for si in range(Bs):
                if not active[si]: continue
                old_sz = cur_sizes[si]; new_sz = old_sz + 1; ns[si] += 1
                for l in range(L):
                    POS_buf[l][si, :, :, old_sz].fill_(ns[si] - 1)
                    if win > 0: q_states[si][l] = torch.cat((q_states[si][l], cur_q[l][si]), dim=2)[..., -win:, :].contiguous()
                cur_sizes[si] = new_sz
                cap_now = max(1, ns[si] // cap_div)
                if new_sz > cap_now:
                    for l in range(L):
                        t_st = ({nm: calibration[nm][l] for nm in ('q_real', 'q_imag', 'q_abs')} if algo == 'triattention' else None)
                        t_om = (calibration['omega'] if algo == 'triattention' else None)
                        kc, vc, scc, posc = compress_layer_bound(
                            algo, cap_div, K_buf[l][si, :, :, :new_sz, :], V_buf[l][si, :, :, :new_sz, :],
                            SC_buf[l][si, :, :, :new_sz], POS_buf[l][si, :, :, :new_sz], q_states[si][l], ns[si], t_st, t_om,
                        )
                        K_buf[l][si, :, :, :cap_now, :].copy_(kc); V_buf[l][si, :, :, :cap_now, :].copy_(vc)
                        SC_buf[l][si, :, :, :cap_now].copy_(scc); POS_buf[l][si, :, :, :cap_now].copy_(posc)
                    cur_sizes[si] = cap_now
                cur_tok[si] = int(next_toks[si])
        per_sec = round((time.perf_counter() - t_a) / max(1, Bs), 3)
        pld = 1.0 / float(cap_div)
        for si, b in enumerate(sub):
            it = chunk[b][0]
            ans_t, raw_t = _decode_and_extract(tokenizer, gens[si], is_thinking, it['task'])
            results[b][m] = dict(
                idx=it['idx'], doc_id=it['doc_id'], task=it['task'], subtask=it['subtask'],
                method=m, prompt_tokens=N_list[b], gen_tokens=len(gens[si]),
                text=ans_t,
                raw_text=raw_t,
                actual_pre_payload=pld, actual_end_payload=pld, seconds=per_sec,
            )
        del K_buf, V_buf, SC_buf, POS_buf, q_states, cur_q, bufs
    del kv_all, scores_all_b, queries_all_b, init_logits_b
    return results


@torch.inference_mode()
def run_reuse_long_multi(packed: PackedOuroBackbone, tokenizer, eos: set, it: dict, missing: list[str], is_thinking: bool) -> dict[str, dict]:
    """Long-context & tail_ids cross-loop reuse supporting 24L & 48L up to 64K (with hybrid CPU staging for 48L FTS > 35K!)."""
    device, L = packed.lm_head_w.device, packed.num_layers
    ids = torch.tensor([it['context_ids']], device=device, dtype=torch.long)
    tail_ids = list(it.get('tail_ids', []))
    N, max_gen, until = ids.shape[1], int(it['max_gen']), list(it.get('until', []))
    stage_cpu = (N * L >= 4096 * 24)

    need_fts, need_first, need_last, need_avg = 'fts' in missing, 'first_loop' in missing, 'last_loop' in missing, 'averaged' in missing
    kv_r0 = [None] * L if (need_fts or need_first) else None
    kv_r3 = [None] * L if (need_fts or need_last) else None
    kv_avg = [None] * L if need_avg else None

    pos_ids = torch.arange(N, device=device).unsqueeze(0)
    h = packed.embed_tokens(ids); cos, sin = packed.rotary_emb(h, pos_ids)
    for r in range(NUM_LOOPS):
        for l in range(L):
            q, k, v = packed.prefill_qkv(l, h); q, k = _apply_rope(q, k, cos, sin)
            o = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).contiguous(); del q
            h = packed.prefill_post_attn(l, h, o); del o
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
                    kv_avg[l][0].add_(kf.to('cpu') if stage_cpu else kf)
                    kv_avg[l][1].add_(vf.to('cpu') if stage_cpu else vf)
                del kf, vf
            del k, v, k0, v0
        fused_rmsnorm(h, packed.final_norm_w, packed.eps, out=h)
    init_logits = torch.matmul(h[:, -1:, :], packed.lm_head_w.t())
    del h, cos, sin, pos_ids
    if kv_avg is not None:
        for l in range(L):
            kv_avg[l] = ((kv_avg[l][0] * 0.25).to(torch.bfloat16), (kv_avg[l][1] * 0.25).to(torch.bfloat16))

    bufs = packed.alloc_decode_buffers(1, device)
    pos_step = torch.empty((1, 1), device=device, dtype=torch.long)
    cap = N + len(tail_ids) + max_gen + 2
    slice_bytes = 2 * NUM_HEADS * cap * HEAD_DIM * 2
    out_recs = {}

    for arm in missing:
        t_a = time.perf_counter()
        n_bufs = 2 * L if arm == 'fts' else L
        hybrid = (n_bufs * slice_bytes > 27 * (1024 ** 3))
        if arm == 'fts':
            if not hybrid:
                kc0 = [torch.empty((1, NUM_HEADS, cap, HEAD_DIM), device=device, dtype=torch.bfloat16) for _ in range(L)]
                vc0 = [torch.empty((1, NUM_HEADS, cap, HEAD_DIM), device=device, dtype=torch.bfloat16) for _ in range(L)]
                kc3 = [torch.empty((1, NUM_HEADS, cap, HEAD_DIM), device=device, dtype=torch.bfloat16) for _ in range(L)]
                vc3 = [torch.empty((1, NUM_HEADS, cap, HEAD_DIM), device=device, dtype=torch.bfloat16) for _ in range(L)]
                for l in range(L):
                    kc0[l][0, :, :N, :].copy_(kv_r0[l][0], non_blocking=True); vc0[l][0, :, :N, :].copy_(kv_r0[l][1], non_blocking=True)
                    kc3[l][0, :, :N, :].copy_(kv_r3[l][0], non_blocking=True); vc3[l][0, :, :N, :].copy_(kv_r3[l][1], non_blocking=True)
            else:
                kc0 = [torch.empty((1, NUM_HEADS, cap, HEAD_DIM), dtype=torch.bfloat16) for _ in range(L)]
                vc0 = [torch.empty((1, NUM_HEADS, cap, HEAD_DIM), dtype=torch.bfloat16) for _ in range(L)]
                kc3 = [torch.empty((1, NUM_HEADS, cap, HEAD_DIM), dtype=torch.bfloat16) for _ in range(L)]
                vc3 = [torch.empty((1, NUM_HEADS, cap, HEAD_DIM), dtype=torch.bfloat16) for _ in range(L)]
                for l in range(L):
                    kc0[l][0, :, :N, :].copy_(kv_r0[l][0]); vc0[l][0, :, :N, :].copy_(kv_r0[l][1])
                    kc3[l][0, :, :N, :].copy_(kv_r3[l][0]); vc3[l][0, :, :N, :].copy_(kv_r3[l][1])
        else:
            src_kv = kv_r0 if arm == 'first_loop' else (kv_r3 if arm == 'last_loop' else kv_avg)
            dev_t = 'cpu' if hybrid else device
            kc = [torch.empty((1, NUM_HEADS, cap, HEAD_DIM), device=dev_t, dtype=torch.bfloat16) for _ in range(L)]
            vc = [torch.empty((1, NUM_HEADS, cap, HEAD_DIM), device=dev_t, dtype=torch.bfloat16) for _ in range(L)]
            for l in range(L):
                kc[l][0, :, :N, :].copy_(src_kv[l][0]); vc[l][0, :, :N, :].copy_(src_kv[l][1])

        cur_n, lg = N, init_logits
        def _step_r(tok_t: torch.Tensor) -> torch.Tensor:
            nonlocal cur_n
            pos_step.fill_(cur_n)
            h_c = packed.embed_tokens(tok_t).clone(); c_c, s_c = packed.rotary_emb(h_c, pos_step)
            if arm == 'fts':
                for r in range(NUM_LOOPS):
                    for l in range(L):
                        q, k, v = packed.decode_layer_pre_attn(l, h_c, c_c, s_c, bufs)
                        kb_t, vb_t = (kc0[l], vc0[l]) if r == 0 else (kc3[l], vc3[l])
                        kb_t[:, :, cur_n:cur_n + 1, :].copy_(k.to(kb_t.device)); vb_t[:, :, cur_n:cur_n + 1, :].copy_(v.to(vb_t.device))
                        kg = kb_t[:, :, :cur_n + 1, :].to(device) if hybrid else kb_t[:, :, :cur_n + 1, :]
                        vg = vb_t[:, :, :cur_n + 1, :].to(device) if hybrid else vb_t[:, :, :cur_n + 1, :]
                        o = F.scaled_dot_product_attention(q, kg, vg, is_causal=False).transpose(1, 2).contiguous()
                        h_c = packed.decode_layer_post_attn(l, h_c, o, bufs)
                    fused_rmsnorm(h_c, packed.final_norm_w, packed.eps, out=h_c)
            else:
                saved_k0 = [None] * L if arm == 'first_loop' else None
                saved_v0 = [None] * L if arm == 'first_loop' else None
                sum_k = [None] * L if arm == 'averaged' else None
                sum_v = [None] * L if arm == 'averaged' else None
                for r in range(NUM_LOOPS):
                    for l in range(L):
                        q, k, v = packed.decode_layer_pre_attn(l, h_c, c_c, s_c, bufs)
                        kc[l][:, :, cur_n:cur_n + 1, :].copy_(k.to(kc[l].device)); vc[l][:, :, cur_n:cur_n + 1, :].copy_(v.to(vc[l].device))
                        if arm == 'first_loop' and r == 0:
                            saved_k0[l], saved_v0[l] = k.clone(), v.clone()
                        elif arm == 'averaged':
                            if r == 0: sum_k[l], sum_v[l] = k.float(), v.float()
                            else: sum_k[l].add_(k.float()); sum_v[l].add_(v.float())
                        kg = kc[l][:, :, :cur_n + 1, :].to(device) if hybrid else kc[l][:, :, :cur_n + 1, :]
                        vg = vc[l][:, :, :cur_n + 1, :].to(device) if hybrid else vc[l][:, :, :cur_n + 1, :]
                        o = F.scaled_dot_product_attention(q, kg, vg, is_causal=False).transpose(1, 2).contiguous()
                        h_c = packed.decode_layer_post_attn(l, h_c, o, bufs)
                    fused_rmsnorm(h_c, packed.final_norm_w, packed.eps, out=h_c)
                if arm == 'first_loop':
                    for l in range(L):
                        kc[l][:, :, cur_n:cur_n + 1, :].copy_(saved_k0[l].to(kc[l].device)); vc[l][:, :, cur_n:cur_n + 1, :].copy_(saved_v0[l].to(vc[l].device))
                elif arm == 'averaged':
                    for l in range(L):
                        kc[l][:, :, cur_n:cur_n + 1, :].copy_((sum_k[l] * 0.25).to(kc[l].device, dtype=torch.bfloat16))
                        vc[l][:, :, cur_n:cur_n + 1, :].copy_((sum_v[l] * 0.25).to(vc[l].device, dtype=torch.bfloat16))
            cur_n += 1
            return torch.matmul(h_c, packed.lm_head_w.t())

        for tid_t in tail_ids: lg = _step_r(torch.tensor([[tid_t]], device=device, dtype=torch.long))
        tok, gen = lg[:, -1].argmax(-1, keepdim=True), []
        for step in range(max_gen):
            tid = int(tok.item()); gen.append(tid)
            if tid in eos: break
            if until and any(u and u in tokenizer.decode(gen, skip_special_tokens=False) for u in until): break
            if step + 1 < max_gen: lg = _step_r(tok); tok = lg[:, -1].argmax(-1, keepdim=True)
        ans_t, raw_t = _decode_and_extract(tokenizer, gen, is_thinking, it['task'])
        pld = 0.50 if arm == 'fts' else 0.25
        out_recs[arm] = dict(
            idx=it['idx'], doc_id=it['doc_id'], task=it['task'], subtask=it['subtask'], method=arm,
            prompt_tokens=N + len(tail_ids), gen_tokens=len(gen),
            text=ans_t, raw_text=raw_t,
            actual_pre_payload=pld, actual_end_payload=pld, seconds=round(time.perf_counter() - t_a, 3),
        )
        if arm == 'fts': del kc0, vc0, kc3, vc3
        else: del kc, vc
        if N >= 4096: torch.cuda.empty_cache()
    del kv_r0, kv_r3, kv_avg, bufs
    if N >= 4096: _trim_host()
    return out_recs


@torch.inference_mode()
def run_pruning_long_multi(packed: PackedOuroBackbone, tokenizer, eos: set, it: dict, missing: list[str], calibration: dict | None, is_thinking: bool) -> dict[str, dict]:
    """Long-context & tail_ids pruning (50% & 75%) supporting 24L & 48L up to 64K (CPU-staged prefill + hybrid 48L 50% > 35K!)."""
    device, L = packed.lm_head_w.device, packed.num_layers
    ids = torch.tensor([it['context_ids']], device=device, dtype=torch.long)
    tail_ids = list(it.get('tail_ids', []))
    N, max_gen, until = ids.shape[1], int(it['max_gen']), list(it.get('until', []))
    stage_cpu = (N * L >= 4096 * 24)
    need_h2o = any(m.startswith('h2o') for m in missing)

    kv_list = [[None] * NUM_LOOPS for _ in range(L)]
    h2o_s = [[None] * NUM_LOOPS for _ in range(L)]
    q_t = [[None] * NUM_LOOPS for _ in range(L)]
    pos_ids = torch.arange(N, device=device).unsqueeze(0)
    h = packed.embed_tokens(ids); cos, sin = packed.rotary_emb(h, pos_ids)
    for r in range(NUM_LOOPS):
        for l in range(L):
            q, k, v = packed.prefill_qkv(l, h); q, k = _apply_rope(q, k, cos, sin)
            q_t[l][r] = q[0, :, -128:, :].clone()
            if need_h2o:
                o, _, mh = a2kv_prefill_attn_with_stats(q, k, v, packed.scaling, need_peak=False, return_per_head=True)
                h2o_s[l][r] = mh[0].to(torch.bfloat16); del mh
            else:
                o = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).contiguous()
                h2o_s[l][r] = torch.zeros((NUM_HEADS, N), device=device, dtype=torch.bfloat16)
            del q
            h = packed.prefill_post_attn(l, h, o); del o
            kv_list[l][r] = (k[0].to('cpu') if stage_cpu else k[0].clone(), v[0].to('cpu') if stage_cpu else v[0].clone())
            del k, v
        fused_rmsnorm(h, packed.final_norm_w, packed.eps, out=h)
    init_logits = torch.matmul(h[:, -1:, :], packed.lm_head_w.t())
    del h, cos, sin, pos_ids

    scores_all = [torch.stack(h2o_s[l], dim=0) for l in range(L)]
    queries_all = [torch.stack(q_t[l], dim=0) for l in range(L)]
    out_recs = {}

    for m in missing:
        t_a = time.perf_counter()
        algo, cap_div = (m[:-3], 4) if m.endswith('_75') else (m, 2)
        win = {'h2o': 0, 'snapkv_d': 128, 'rkv': 8, 'triattention': 0}[algo]
        max_cap = max(1, (N + len(tail_ids) + max_gen + 2) // cap_div) + 2
        est_kv_bytes = L * NUM_LOOPS * 2 * NUM_HEADS * max_cap * HEAD_DIM * 2
        hybrid = (est_kv_bytes > 26 * (1024 ** 3))
        buf_dev = 'cpu' if hybrid else device

        k_bufs, v_bufs, sc_bufs, pos_bufs, q_states = [], [], [], [], []
        base_pos = torch.arange(N, device=device, dtype=torch.long).expand(NUM_LOOPS, NUM_HEADS, N).contiguous()
        cur_size = 0
        for l in range(L):
            kl = torch.stack([kv_list[l][r][0].to(device) for r in range(NUM_LOOPS)], dim=0)
            vl = torch.stack([kv_list[l][r][1].to(device) for r in range(NUM_LOOPS)], dim=0)
            scl = scores_all[l].clone()
            ql = queries_all[l][..., -win:, :].clone() if win > 0 else None
            t_st = ({nm: calibration[nm][l] for nm in ('q_real', 'q_imag', 'q_abs')} if algo == 'triattention' else None)
            t_om = (calibration['omega'] if algo == 'triattention' else None)
            kc, vc, scc, posc = compress_layer_bound(algo, cap_div, kl, vl, scl, base_pos.clone(), ql, N, t_st, t_om)
            del kl, vl, scl
            cur_size = kc.shape[2]
            kb = torch.empty((NUM_LOOPS, NUM_HEADS, max_cap, HEAD_DIM), device=buf_dev, dtype=torch.bfloat16)
            vb = torch.empty((NUM_LOOPS, NUM_HEADS, max_cap, HEAD_DIM), device=buf_dev, dtype=torch.bfloat16)
            sb = torch.empty((NUM_LOOPS, NUM_HEADS, max_cap), device=buf_dev, dtype=torch.bfloat16)
            pb = torch.empty((NUM_LOOPS, NUM_HEADS, max_cap), device=buf_dev, dtype=torch.long)
            kb[:, :, :cur_size, :].copy_(kc.to(buf_dev)); vb[:, :, :cur_size, :].copy_(vc.to(buf_dev))
            sb[:, :, :cur_size].copy_(scc.to(buf_dev)); pb[:, :, :cur_size].copy_(posc.to(buf_dev))
            del kc, vc, scc, posc
            k_bufs.append(kb); v_bufs.append(vb); sc_bufs.append(sb); pos_bufs.append(pb); q_states.append(ql)

        bufs = packed.alloc_decode_buffers(1, device)
        pos_step = torch.empty((1, 1), device=device, dtype=torch.long)
        cur_q = ([torch.empty((NUM_LOOPS, NUM_HEADS, 1, HEAD_DIM), device=device, dtype=torch.bfloat16) for _ in range(L)] if win > 0 else None)
        n, lg = N, init_logits

        def _p_step(tok_t: torch.Tensor) -> torch.Tensor:
            nonlocal n, cur_size
            pos_step.fill_(n)
            h_c = packed.embed_tokens(tok_t).clone(); c_c, s_c = packed.rotary_emb(h_c, pos_step)
            new_sz = cur_size + 1
            if algo == 'h2o':
                for l in range(L): sc_bufs[l][:, :, cur_size].zero_()
            for r in range(NUM_LOOPS):
                for l in range(L):
                    q, k, v = packed.decode_layer_pre_attn(l, h_c, c_c, s_c, bufs)
                    k_bufs[l][r, :, cur_size:new_sz, :].copy_(k[0].to(buf_dev))
                    v_bufs[l][r, :, cur_size:new_sz, :].copy_(v[0].to(buf_dev))
                    if win > 0: cur_q[l][r].copy_(q[0])
                    kv_k = k_bufs[l][r, :, :new_sz, :].to(device) if hybrid else k_bufs[l][r, :, :new_sz, :]
                    kv_v = v_bufs[l][r, :, :new_sz, :].to(device) if hybrid else v_bufs[l][r, :, :new_sz, :]
                    if algo == 'h2o':
                        sa = torch.matmul(q[0], kv_k.transpose(-1, -2)) * packed.scaling
                        w = torch.softmax(sa, dim=-1, dtype=torch.float32).to(torch.bfloat16)
                        sc_bufs[l][r, :, :new_sz].add_(w[:, 0, :].to(buf_dev))
                        o = torch.matmul(w, kv_v).transpose(0, 1).unsqueeze(0).contiguous()
                    else:
                        o = F.scaled_dot_product_attention(q, kv_k.unsqueeze(0), kv_v.unsqueeze(0), is_causal=False).transpose(1, 2).contiguous()
                    h_c = packed.decode_layer_post_attn(l, h_c, o, bufs)
                fused_rmsnorm(h_c, packed.final_norm_w, packed.eps, out=h_c)
            n += 1
            for l in range(L):
                pos_bufs[l][:, :, cur_size].fill_(n - 1)
                if win > 0: q_states[l] = torch.cat((q_states[l], cur_q[l]), dim=2)[..., -win:, :].contiguous()
            cur_size = new_sz
            cap_now = max(1, n // cap_div)
            if cur_size > cap_now:
                for l in range(L):
                    t_st = ({nm: calibration[nm][l] for nm in ('q_real', 'q_imag', 'q_abs')} if algo == 'triattention' else None)
                    t_om = (calibration['omega'] if algo == 'triattention' else None)
                    kc, vc, scc, posc = compress_layer_bound(
                        algo, cap_div,
                        k_bufs[l][:, :, :cur_size, :].to(device), v_bufs[l][:, :, :cur_size, :].to(device),
                        sc_bufs[l][:, :, :cur_size].to(device), pos_bufs[l][:, :, :cur_size].to(device),
                        q_states[l], n, t_st, t_om,
                    )
                    k_bufs[l][:, :, :cap_now, :].copy_(kc.to(buf_dev)); v_bufs[l][:, :, :cap_now, :].copy_(vc.to(buf_dev))
                    sc_bufs[l][:, :, :cap_now].copy_(scc.to(buf_dev)); pos_bufs[l][:, :, :cap_now].copy_(posc.to(buf_dev))
                cur_size = cap_now
            return torch.matmul(h_c, packed.lm_head_w.t())

        for tid_t in tail_ids: lg = _p_step(torch.tensor([[tid_t]], device=device, dtype=torch.long))
        tok, gen = lg[:, -1].argmax(-1, keepdim=True), []
        for step in range(max_gen):
            tid = int(tok.item()); gen.append(tid)
            if tid in eos: break
            if until and any(u and u in tokenizer.decode(gen, skip_special_tokens=False) for u in until): break
            if step + 1 < max_gen: lg = _p_step(tok); tok = lg[:, -1].argmax(-1, keepdim=True)
        ans_t, raw_t = _decode_and_extract(tokenizer, gen, is_thinking, it['task'])
        pld = 1.0 / float(cap_div)
        out_recs[m] = dict(
            idx=it['idx'], doc_id=it['doc_id'], task=it['task'], subtask=it['subtask'], method=m,
            prompt_tokens=N + len(tail_ids), gen_tokens=len(gen),
            text=ans_t, raw_text=raw_t,
            actual_pre_payload=pld, actual_end_payload=pld, seconds=round(time.perf_counter() - t_a, 3),
        )
        del k_bufs, v_bufs, sc_bufs, pos_bufs, q_states, cur_q, bufs
        if N >= 4096: torch.cuda.empty_cache()
    del kv_list, scores_all, queries_all
    if N >= 4096: _trim_host()
    return out_recs


@torch.inference_mode()
def run_worker(model_key: str, datasets_list: list[str], suite: str, worker_id: int, num_workers: int,
               omp_threads: int, only_baseline: bool = False, only_aligned: bool = False):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    spec = MODEL_REGISTRY[model_key]
    ckpt = spec['path']
    is_thinking = bool(spec['thinking'])
    res_root = MODEL_RESULTS_DIR[model_key]
    res_root.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(ckpt, trust_remote_code=True, local_files_only=True)

    fl_engine = packed = eos = calibration = loopkv_runner = None
    if suite == 'flashloop' and not only_aligned:
        fl_up = IP / 'flashloop_eval/upstream'
        sys.path.insert(0, str(fl_up))
        from flashloop import FlashLoopConfig, FlashLoopEngine
        from run_flashloop_baseline import measure as fl_measure
        # For 48L models at 32K, fuse_projection_weights=False prevents fused QKV views from pinning 6 GiB of dead Q tensors!
        fl_engine = FlashLoopEngine.from_pretrained(
            str(ckpt),
            config=FlashLoopConfig(kv_reader_backend='triton_row', fuse_projection_weights=(int(spec['num_layers']) < 48)),
        )
        cfg = fl_engine.model.config
        fl_dense_per_tok = cfg.total_ut_steps * cfg.num_hidden_layers * 2 * cfg.num_key_value_heads * cfg.head_dim * 2
        e = fl_engine.model.generation_config.eos_token_id
        eos = set(e if isinstance(e, list) else [e]) | {int(cfg.eos_token_id)}
        if is_thinking:
            eos |= {2, 0}

    if not (suite == 'flashloop' and only_baseline):
        model = AutoModelForCausalLM.from_pretrained(
            ckpt, trust_remote_code=True, local_files_only=True,
            dtype=torch.bfloat16, attn_implementation='sdpa',
        ).cuda().eval()
        packed = PackedOuroBackbone(model, free_unpacked=True)
        e = model.generation_config.eos_token_id
        eos = set(e if isinstance(e, list) else [e]) | {int(model.config.eos_token_id)}
        if is_thinking:
            eos |= {2, 0}

    if suite in ('pruning50', 'pruning75', 'pruning_both'):
        cal_p = CACHE_DIR / f'tri_cal_{model_key}.pt'
        assert cal_p.exists(), f'Missing {cal_p}: run calibrate_triattention_multi.py --model {model_key}'
        cal_raw = torch.load(cal_p, map_location='cpu', weights_only=True)
        calibration = {k: v.to('cuda') for k, v in cal_raw.items() if torch.is_tensor(v)}

    if suite == 'loopkv':
        pp = CACHE_DIR / f'loopkv_{model_key}_plan.json'
        assert pp.exists(), f'Missing {pp}: run profile_loopkv_multi.py --model {model_key}'
        loopkv_runner = LoopKVRunner(packed, json.loads(pp.read_text())['loopkv_m'], use_v_precision=True)

    L = int(spec['num_layers'])
    short_eng_box = [None, 0]
    v4_short_box = [None, 0]
    batched_reuse_eng = None

    SUITE_M = {
        'core': ['full', 'head_a2kv_v3_50', 'head_a2kv_v3hc_75'],
        'v4_all': ['full', 'head_a2kv_v4_50', 'head_a2kv_v4_75', 'fl_v4_champ', 'loopkv_v4_champ'],
        'reuse': ['fts', 'first_loop', 'last_loop', 'averaged'],
        'pruning50': ['h2o', 'snapkv_d', 'rkv', 'triattention'],
        'pruning75': ['h2o_75', 'snapkv_d_75', 'rkv_75', 'triattention_75'],
        'pruning_both': ['h2o', 'snapkv_d', 'rkv', 'triattention', 'h2o_75', 'snapkv_d_75', 'rkv_75', 'triattention_75'],
        'flashloop': (['flashloop'] if not only_aligned else []) + (['fl_v4_champ'] if not only_baseline else []),
        'loopkv': (['loopkv_m'] if not only_aligned else []) + (['loopkv_v4_champ'] if not only_baseline else []),
    }
    methods = SUITE_M[suite]

    for ds in datasets_list:
        items = load_model_dataset(model_key, ds, tokenizer)
        sorted_items = sorted(items, key=lambda it: -(len(it['context_ids']) + len(it.get('tail_ids', [])) + it['max_gen']))
        my_items = [it for k, it in enumerate(sorted_items) if k % num_workers == worker_id]
        for m in methods:
            (res_root / ds / m).mkdir(parents=True, exist_ok=True)
        done_local, t_ds = 0, time.perf_counter()

        # 1. Core suite (full, v3_50, v3_75) with 1x shared prefill + persistent CUDA Graph / Hybrid Full KV!
        if suite == 'core':
            full_bpt = float(packed.full_bytes_per_tok)
            for it in my_items:
                idx = it['idx']
                miss = [m for m in methods if not (res_root / ds / m / f'{idx:04d}.json').exists()]
                if not miss: done_local += 1; continue
                t0 = time.perf_counter()
                ids = torch.tensor([it['context_ids']], device='cuda', dtype=torch.long)
                tail_ids = list(it.get('tail_ids', []))
                N = ids.shape[1]
                max_gen = int(it['max_gen'])
                until = list(it.get('until', []))
                tot_len = N + len(tail_ids) + max_gen + 4
                is_long = (N >= LONG_THRESH)
                obs_w = 64 if is_long else None
                sh = extract_shared_head_v2_prefill(packed, ids, obs_window=obs_w, omp_threads=omp_threads)

                # Full KV: use HybridFullKVDecoderMultiL whenever Full KV exceeds ~20 GiB (i.e. 16K+ on 48L or 32K+ on 24L)
                if 'full' in miss and (tot_len * full_bpt > 20 * (1024 ** 3)):
                    t_a = time.perf_counter()
                    hdec = HybridFullKVDecoderMultiL(packed, sh, max_gen=len(tail_ids) + max_gen, gpu_kv_gb=27.0)
                    lg = sh['logits']
                    for tid_t in tail_ids:
                        lg = hdec.decode_step(torch.tensor([[tid_t]], device='cuda', dtype=torch.long))
                    tok = lg[:, -1].argmax(-1, keepdim=True)
                    gen = []
                    for step in range(max_gen):
                        tid = int(tok.item()); gen.append(tid)
                        if tid in eos: break
                        if until and any(u and u in tokenizer.decode(gen, skip_special_tokens=False) for u in until): break
                        if step + 1 < max_gen:
                            lg = hdec.decode_step(tok); tok = lg[:, -1].argmax(-1, keepdim=True)
                    ans_t, raw_t = _decode_and_extract(tokenizer, gen, is_thinking, ds)
                    rec = dict(
                        idx=idx, doc_id=it['doc_id'], task=ds, subtask=it['subtask'], method='full',
                        mode='long' if is_long else 'short', prompt_tokens=N + len(tail_ids), gen_tokens=len(gen),
                        text=ans_t, raw_text=raw_t,
                        actual_pre_payload=1.0, actual_end_payload=1.0, prefill_live_pct=100.0, end_live_pct=100.0,
                        seconds=round(time.perf_counter() - t_a, 3),
                    )
                    dst = res_root / ds / 'full' / f'{idx:04d}.json'
                    tmp = dst.with_suffix('.tmp'); tmp.write_text(json.dumps(rec, ensure_ascii=False)); tmp.replace(dst)
                    hdec.close(); del hdec; torch.cuda.empty_cache()
                    miss = [m for m in miss if m != 'full']

                if miss:
                    # For 48L 64K where v3_50 exceeds 26 GiB GPU slab, run v3_50 via bit-exact HybridCompressedV3DecoderMultiL
                    # so v3_75 (24 GiB) still runs natively on GPU!
                    if 'head_a2kv_v3_50' in miss and (tot_len * 0.50 * full_bpt > 26 * (1024 ** 3)):
                        t_a = time.perf_counter()
                        rkw50, _ = arm_reset_kwargs('head_a2kv_v3_50', is_long=is_long)
                        hdec50 = HybridCompressedV3DecoderMultiL(packed, sh, rkw50, max_gen=len(tail_ids) + max_gen, omp_threads=omp_threads)
                        lg = sh['logits']
                        for tid_t in tail_ids:
                            lg = hdec50.decode_step(torch.tensor([[tid_t]], device='cuda', dtype=torch.long))
                        tok = lg[:, -1].argmax(-1, keepdim=True)
                        gen = []
                        for step in range(max_gen):
                            tid = int(tok.item()); gen.append(tid)
                            if tid in eos: break
                            if until and any(u and u in tokenizer.decode(gen, skip_special_tokens=False) for u in until): break
                            if step + 1 < max_gen:
                                lg = hdec50.decode_step(tok); tok = lg[:, -1].argmax(-1, keepdim=True)
                        ans_t, raw_t = _decode_and_extract(tokenizer, gen, is_thinking, ds)
                        rec = dict(
                            idx=idx, doc_id=it['doc_id'], task=ds, subtask=it['subtask'], method='head_a2kv_v3_50',
                            mode='long' if is_long else 'short', prompt_tokens=N + len(tail_ids), gen_tokens=len(gen),
                            text=ans_t, raw_text=raw_t,
                            actual_pre_payload=round(hdec50.pre_pld, 5), actual_end_payload=round(hdec50.end_payload(), 5),
                            prefill_live_pct=round(100.0 * hdec50.live_frac, 2), end_live_pct=round(100.0 * hdec50.live_frac, 2),
                            seconds=round(time.perf_counter() - t_a, 3),
                        )
                        dst = res_root / ds / 'head_a2kv_v3_50' / f'{idx:04d}.json'
                        tmp = dst.with_suffix('.tmp'); tmp.write_text(json.dumps(rec, ensure_ascii=False)); tmp.replace(dst)
                        hdec50.close(); del hdec50; torch.cuda.empty_cache()
                        miss = [m for m in miss if m != 'head_a2kv_v3_50']

                if miss:
                    max_br = 1.0 if 'full' in miss else (0.50 if 'head_a2kv_v3_50' in miss else 0.25)
                    if tot_len <= 5120:
                        need_cap = 4096 if tot_len <= 4096 else 5120
                        if short_eng_box[0] is None or short_eng_box[1] < need_cap:
                            if short_eng_box[0] is not None:
                                short_eng_box[0].close(); short_eng_box[0] = None; torch.cuda.empty_cache()
                            short_eng_box[0] = HeadA2KVv3Engine(
                                packed, batch_size=1, max_len=need_cap, budget_ratio=1.0,
                                evict_mode='none', l0_dual=False, paired_kv=False,
                                compress_interval=32, stats_stride=1, omp_threads=omp_threads,
                            )
                            short_eng_box[1] = need_cap
                        eng, own_eng, use_g = short_eng_box[0], False, True
                    else:
                        eng = HeadA2KVv3Engine(
                            packed, batch_size=1, max_len=tot_len, budget_ratio=max_br,
                            evict_mode='tau', adaptive_tau=0.99, l0_dual=False, paired_kv=False,
                            compress_interval=32, stats_stride=4, omp_threads=omp_threads,
                        )
                        own_eng, use_g = True, (max_gen > 64)
                    for m in miss:
                        t_a = time.perf_counter()
                        rkw, ci = arm_reset_kwargs(m, is_long=is_long)
                        eng.compress_interval = ci
                        eng.reset_for_arm(**rkw)
                        lg = eng.load_from_shared_prefill(sh)
                        pre_pld = eng.resident_kv_bytes() / (full_bpt * N)
                        pre_lv = eng.avg_live_frac()
                        for tid_t in tail_ids:
                            lg = eng.decode_step(torch.tensor([[tid_t]], device='cuda', dtype=torch.long), use_graph=use_g)
                        tok = lg[:, -1].argmax(-1, keepdim=True)
                        gen = []
                        for step in range(max_gen):
                            tid = int(tok.item()); gen.append(tid)
                            if tid in eos: break
                            if until and any(u and u in tokenizer.decode(gen, skip_special_tokens=False) for u in until): break
                            if step + 1 < max_gen:
                                lg = eng.decode_step(tok, use_graph=use_g); tok = lg[:, -1].argmax(-1, keepdim=True)
                        end_pld = eng.resident_kv_bytes() / (full_bpt * max(1, eng.n))
                        end_lv = eng.avg_live_frac()
                        ans_t, raw_t = _decode_and_extract(tokenizer, gen, is_thinking, ds)
                        rec = dict(
                            idx=idx, doc_id=it['doc_id'], task=ds, subtask=it['subtask'], method=m,
                            mode='long' if is_long else 'short', prompt_tokens=N + len(tail_ids), gen_tokens=len(gen),
                            text=ans_t, raw_text=raw_t,
                            actual_pre_payload=round(pre_pld, 5), actual_end_payload=round(end_pld, 5),
                            prefill_live_pct=round(100.0 * pre_lv, 2), end_live_pct=round(100.0 * end_lv, 2),
                            seconds=round(time.perf_counter() - t_a, 3),
                        )
                        dst = res_root / ds / m / f'{idx:04d}.json'
                        tmp = dst.with_suffix('.tmp'); tmp.write_text(json.dumps(rec, ensure_ascii=False)); tmp.replace(dst)
                    if own_eng:
                        eng.close(); del eng; torch.cuda.empty_cache()
                del sh
                if N >= 4096: _trim_host()
                done_local += 1
                if (worker_id == 0 and (done_local % 10 == 0 or done_local == len(my_items) or N >= 8192)) or done_local == len(my_items):
                    print(f'  [{model_key} W{worker_id}] core {ds} {done_local}/{len(my_items)} ({time.perf_counter()-t0:.1f}s, elapsed={time.perf_counter()-t_ds:.0f}s)', flush=True)
            continue

        # 1b. Unified Zero-Branch v4 suite (batched CUDA Graph on short + single-engine long!)
        if suite == 'v4_all':
            full_bpt = float(packed.full_bytes_per_tok)
            cap_v4 = 4096 if is_thinking else 3072
            short_v4, long_v4 = [], []
            for it in my_items:
                idx = it['idx']
                fl_p = res_root / ds / 'flashloop' / f'{idx:04d}.json'
                lkv_p = res_root / ds / 'loopkv_m' / f'{idx:04d}.json'
                miss = []
                for m in methods:
                    if (res_root / ds / m / f'{idx:04d}.json').exists():
                        continue
                    if m == 'fl_v4_champ' and (not fl_p.exists()):
                        continue
                    if m == 'loopkv_v4_champ' and (not lkv_p.exists()):
                        continue
                    miss.append(m)
                if not miss:
                    done_local += 1
                    continue
                tot_len = len(it['context_ids']) + len(it.get('tail_ids', [])) + int(it['max_gen']) + 16
                if (not it.get('tail_ids')) and tot_len <= cap_v4:
                    short_v4.append((it, miss))
                else:
                    long_v4.append((it, miss))

            if short_v4:
                need_hi_br = any(m in ('full', 'loopkv_v4_champ') for _, ms in short_v4 for m in ms)
                slab_cap_v4 = 1.0 if need_hi_br else 0.56
                bs_v4 = (3 if (cap_v4 >= 4096 and need_hi_br) else (4 if need_hi_br else 6)) if L >= 48 else (6 if cap_v4 >= 4096 else 8)
                eb4 = HeadA2KVv4BatchedEngine(
                    packed, batch_size=bs_v4, max_len=cap_v4, slab_ratio_cap=slab_cap_v4,
                    compress_interval=32, stats_stride=1, omp_threads=omp_threads, **FROZEN_V4_KW,
                )
                for b0 in range(0, len(short_v4), bs_v4):
                    chunk = short_v4[b0:b0 + bs_v4]
                    t0 = time.perf_counter()
                    shs = [
                        extract_shared_v4j_prefill(
                            packed, torch.tensor([it['context_ids']], device='cuda', dtype=torch.long),
                            omp_threads=omp_threads, **FROZEN_V4_PREFILL_KW,
                        )
                        for it, _ in chunk
                    ]
                    for m in methods:
                        sub = [bi for bi, (_, ms) in enumerate(chunk) if m in ms]
                        if not sub:
                            continue
                        t_a = time.perf_counter()
                        sub_its = [chunk[bi][0] for bi in sub]
                        sub_shs = [shs[bi] for bi in sub]
                        pre_l, fin_l = [], []
                        for it in sub_its:
                            idx = it['idx']
                            if m == 'full':
                                pb, fb = 1.0, 1.0
                            elif m == 'head_a2kv_v4_50':
                                pb, fb = 0.50, 0.50
                            elif m == 'head_a2kv_v4_75':
                                pb, fb = 0.25, 0.25
                            elif m == 'fl_v4_champ':
                                fl_r = json.loads((res_root / ds / 'flashloop' / f'{idx:04d}.json').read_text())
                                pb, fb = min(1.0, float(fl_r['flash_pre_br'])), min(1.0, float(fl_r['flash_fin_br']))
                            elif m == 'loopkv_v4_champ':
                                lkv_r = json.loads((res_root / ds / 'loopkv_m' / f'{idx:04d}.json').read_text())
                                pb, fb = min(1.0, float(lkv_r['loopkv_pre_br'])), min(1.0, float(lkv_r['loopkv_fin_br']))
                            else:
                                raise ValueError(m)
                            pre_l.append(pb); fin_l.append(fb)
                        outs = eb4.generate_batch_from_shared(
                            sub_shs, pre_l, fin_l,
                            [int(it['max_gen']) for it in sub_its],
                            [list(it.get('until', [])) for it in sub_its],
                            tokenizer, eos,
                        )
                        per_s = round((time.perf_counter() - t_a) / max(1, len(sub)), 3)
                        for it, o, pb, fb in zip(sub_its, outs, pre_l, fin_l):
                            idx = it['idx']
                            ans_t, raw_t = _decode_and_extract(tokenizer, o['gen'], is_thinking, ds)
                            pre_st = o['pre_stats']
                            rec_v4 = dict(
                                idx=idx, doc_id=it['doc_id'], task=ds, subtask=it['subtask'], method=m,
                                mode='full_kv' if m == 'full' else 'unified_v4_zero_branch',
                                prompt_tokens=len(it['context_ids']), gen_tokens=len(o['gen']),
                                text=ans_t, raw_text=raw_t,
                                target_pre_br=round(pb, 5), target_fin_br=round(fb, 5),
                                actual_pre_payload=round(o['pre_pld'], 5), actual_end_payload=round(o['end_pld'], 5),
                                prefill_live_pct=round(o['pre_live'], 2), end_live_pct=round(o['end_live'], 2),
                                pre_k_pct=pre_st['k_pct'], pre_v_pct=pre_st['v_pct'],
                                end_k_pct=o['end_k_pct'], end_v_pct=o['end_v_pct'],
                                end_extra_k_pct=o['end_extra_k_pct'],
                                anc_k_hist=pre_st['anc_k_hist'], anc_v_hist=pre_st['anc_v_hist'],
                                anc_diff_pct=pre_st['anc_diff_pct'],
                                seconds=per_s,
                            )
                            if m == 'fl_v4_champ':
                                rec_v4['flash_pre_br'] = round(pb, 5); rec_v4['flash_fin_br'] = round(fb, 5)
                            elif m == 'loopkv_v4_champ':
                                rec_v4['loopkv_pre_br'] = round(pb, 5); rec_v4['loopkv_fin_br'] = round(fb, 5)
                            dst = res_root / ds / m / f'{idx:04d}.json'
                            tmp = dst.with_suffix('.tmp'); tmp.write_text(json.dumps(rec_v4, ensure_ascii=False)); tmp.replace(dst)
                    del shs
                    done_local += len(chunk)
                    if (worker_id == 0 and (done_local % (bs_v4 * 2) < bs_v4 or done_local >= len(my_items))) or done_local >= len(my_items):
                        print(f'  [{model_key} W{worker_id}] v4-batched(B={len(chunk)}) {ds} {done_local}/{len(my_items)} (batch={time.perf_counter()-t0:.1f}s, elapsed={time.perf_counter()-t_ds:.0f}s)', flush=True)
                eb4.close(); del eb4; torch.cuda.empty_cache()

            if long_v4 and v4_short_box[0] is not None:
                v4_short_box[0].close()
                v4_short_box[0] = None
                torch.cuda.empty_cache()

            for it, miss in long_v4:
                idx = it['idx']
                fl_p = res_root / ds / 'flashloop' / f'{idx:04d}.json'
                lkv_p = res_root / ds / 'loopkv_m' / f'{idx:04d}.json'
                t0 = time.perf_counter()
                ids = torch.tensor([it['context_ids']], device='cuda', dtype=torch.long)
                tail_ids = list(it.get('tail_ids', []))
                N = ids.shape[1]
                max_gen = int(it['max_gen'])
                until = list(it.get('until', []))
                tot_len = N + len(tail_ids) + max_gen + 8
                sh = extract_shared_v4j_prefill(packed, ids, omp_threads=omp_threads, **FROZEN_V4_PREFILL_KW)

                if 'full' in miss and (tot_len * full_bpt > 20 * (1024 ** 3)):
                    t_a = time.perf_counter()
                    hdec = HybridFullKVDecoderMultiL(packed, sh, max_gen=len(tail_ids) + max_gen, gpu_kv_gb=27.0)
                    lg = sh['logits']
                    for tid_t in tail_ids:
                        lg = hdec.decode_step(torch.tensor([[tid_t]], device='cuda', dtype=torch.long))
                    tok = lg[:, -1].argmax(-1, keepdim=True); gen = []
                    for step in range(max_gen):
                        tid = int(tok.item()); gen.append(tid)
                        if tid in eos: break
                        if until and any(u and u in tokenizer.decode(gen[-24:], skip_special_tokens=False) for u in until): break
                        if step + 1 < max_gen:
                            lg = hdec.decode_step(tok); tok = lg[:, -1].argmax(-1, keepdim=True)
                    ans_t, raw_t = _decode_and_extract(tokenizer, gen, is_thinking, ds)
                    rec = dict(
                        idx=idx, doc_id=it['doc_id'], task=ds, subtask=it['subtask'], method='full',
                        mode='full_kv', prompt_tokens=N + len(tail_ids), gen_tokens=len(gen),
                        text=ans_t, raw_text=raw_t,
                        actual_pre_payload=1.0, actual_end_payload=1.0, prefill_live_pct=100.0, end_live_pct=100.0,
                        seconds=round(time.perf_counter() - t_a, 3),
                    )
                    dst = res_root / ds / 'full' / f'{idx:04d}.json'
                    tmp = dst.with_suffix('.tmp'); tmp.write_text(json.dumps(rec, ensure_ascii=False)); tmp.replace(dst)
                    hdec.close(); del hdec; torch.cuda.empty_cache()
                    miss = [m for m in miss if m != 'full']

                for m in miss:
                    if m == 'full':
                        pre_br, fin_br = 1.0, 1.0
                    elif m == 'head_a2kv_v4_50':
                        pre_br, fin_br = 0.50, 0.50
                    elif m == 'head_a2kv_v4_75':
                        pre_br, fin_br = 0.25, 0.25
                    elif m == 'fl_v4_champ':
                        fl_r = json.loads(fl_p.read_text())
                        pre_br, fin_br = min(1.0, float(fl_r['flash_pre_br'])), min(1.0, float(fl_r['flash_fin_br']))
                    elif m == 'loopkv_v4_champ':
                        lkv_r = json.loads(lkv_p.read_text())
                        pre_br, fin_br = min(1.0, float(lkv_r['loopkv_pre_br'])), min(1.0, float(lkv_r['loopkv_fin_br']))
                    else:
                        raise ValueError(m)
                    it_m = dict(it); it_m['task'] = ds
                    rec_v4 = run_v4_from_shared_multi(
                        packed, tokenizer, eos, sh, it_m, pre_br, fin_br, m, is_thinking, omp_threads, v4_short_box,
                    )
                    if m == 'fl_v4_champ':
                        rec_v4['flash_pre_br'] = round(pre_br, 5); rec_v4['flash_fin_br'] = round(fin_br, 5)
                    elif m == 'loopkv_v4_champ':
                        rec_v4['loopkv_pre_br'] = round(pre_br, 5); rec_v4['loopkv_fin_br'] = round(fin_br, 5)
                    dst = res_root / ds / m / f'{idx:04d}.json'
                    tmp = dst.with_suffix('.tmp'); tmp.write_text(json.dumps(rec_v4, ensure_ascii=False)); tmp.replace(dst)
                del sh
                if N >= 4096: _trim_host(); torch.cuda.empty_cache()
                done_local += 1
                if (worker_id == 0 and (done_local % 10 == 0 or done_local == len(my_items) or N >= 8192)) or done_local == len(my_items):
                    print(f'  [{model_key} W{worker_id}] v4_all {ds} {done_local}/{len(my_items)} ({time.perf_counter()-t0:.1f}s, elapsed={time.perf_counter()-t_ds:.0f}s)', flush=True)
            continue

        # 2. Reuse suite (batched CUDA Graph on short + CPU-staged long/tail_ids!)
        if suite == 'reuse':
            cap_r = 4096 if is_thinking else 3088
            bs_r = 6 if L >= 48 else 10
            all_p = [(it, [m for m in methods if not (res_root / ds / m / f'{it["idx"]:04d}.json').exists()]) for it in my_items]
            short_p = [(it, ms) for it, ms in all_p if ms and (not it.get('tail_ids')) and (len(it['context_ids']) + it['max_gen'] + 2 <= cap_r)]
            long_p = [(it, ms) for it, ms in all_p if ms and ((it.get('tail_ids')) or (len(it['context_ids']) + it['max_gen'] + 2 > cap_r))]
            if short_p:
                if batched_reuse_eng is None:
                    batched_reuse_eng = MultiLayerBatchedReuseEngine(packed, batch_size=bs_r, cap_len=cap_r)
                for b0 in range(0, len(short_p), bs_r):
                    chunk = short_p[b0:b0 + bs_r]
                    t0 = time.perf_counter()
                    r0_l, r3_l, avg_l, lg_l, N_l, mg_l, un_l, need_a = [], [], [], [], [], [], [], set()
                    for it, ms in chunk:
                        ids_t = torch.tensor([it['context_ids']], device='cuda', dtype=torch.long)
                        N = ids_t.shape[1]
                        pos_ids = torch.arange(N, device='cuda').unsqueeze(0)
                        h = packed.embed_tokens(ids_t); cos, sin = packed.rotary_emb(h, pos_ids)
                        kr0, kr3, kavg = [None] * L, [None] * L, [None] * L
                        for r in range(NUM_LOOPS):
                            for l in range(L):
                                q, k, v = packed.prefill_qkv(l, h); q, k = _apply_rope(q, k, cos, sin)
                                o = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).contiguous(); del q
                                h = packed.prefill_post_attn(l, h, o); del o
                                k0, v0 = k[0], v[0]
                                if r == 0: kr0[l] = (k0.clone(), v0.clone()); kavg[l] = [k0.float(), v0.float()]
                                else:
                                    kavg[l][0].add_(k0.float()); kavg[l][1].add_(v0.float())
                                    if r == 3: kr3[l] = (k0.clone(), v0.clone())
                                del k, v, k0, v0
                            fused_rmsnorm(h, packed.final_norm_w, packed.eps, out=h)
                        lg_l.append(torch.matmul(h[:, -1:, :], packed.lm_head_w.t()))
                        r0_l.append(kr0); r3_l.append(kr3)
                        avg_l.append([((kavg[l][0] * 0.25).to(torch.bfloat16), (kavg[l][1] * 0.25).to(torch.bfloat16)) for l in range(L)])
                        N_l.append(N); mg_l.append(int(it['max_gen'])); un_l.append(list(it.get('until', []))); need_a.update(ms)
                    for arm in ('fts', 'first_loop', 'last_loop', 'averaged'):
                        if arm not in need_a: continue
                        t_a = time.perf_counter()
                        src0 = r0_l if arm in ('fts', 'first_loop') else (r3_l if arm == 'last_loop' else avg_l)
                        texts, gens = batched_reuse_eng.decode_batch(arm, tokenizer, eos, src0, r3_l if arm == 'fts' else None, lg_l, N_l, mg_l, un_l)
                        ps = round((time.perf_counter() - t_a) / max(1, len(chunk)), 3)
                        pld = 0.50 if arm == 'fts' else 0.25
                        for bi, (it, ms) in enumerate(chunk):
                            if arm not in ms: continue
                            ans_t, raw_t = _decode_and_extract(tokenizer, gens[bi], is_thinking, ds)
                            rec = dict(idx=it['idx'], doc_id=it['doc_id'], task=ds, subtask=it['subtask'], method=arm,
                                       prompt_tokens=N_l[bi], gen_tokens=len(gens[bi]),
                                       text=ans_t, raw_text=raw_t,
                                       actual_pre_payload=pld, actual_end_payload=pld, seconds=ps)
                            dst = res_root / ds / arm / f'{it["idx"]:04d}.json'
                            tmp = dst.with_suffix('.tmp'); tmp.write_text(json.dumps(rec, ensure_ascii=False)); tmp.replace(dst)
                    del r0_l, r3_l, avg_l, lg_l
                    done_local += len(chunk)
                    if worker_id == 0 and (done_local % 24 < bs_r or done_local >= len(short_p)):
                        print(f'  [{model_key} W{worker_id}] reuse-batched {ds} {done_local}/{len(short_p)} ({time.perf_counter()-t0:.1f}s)', flush=True)
            if long_p:
                if batched_reuse_eng is not None:
                    del batched_reuse_eng; batched_reuse_eng = None; torch.cuda.empty_cache()
                for li, (it, ms) in enumerate(long_p, 1):
                    t0 = time.perf_counter()
                    recs = run_reuse_long_multi(packed, tokenizer, eos, it, ms, is_thinking)
                    for arm, rec in recs.items():
                        dst = res_root / ds / arm / f'{it["idx"]:04d}.json'
                        tmp = dst.with_suffix('.tmp'); tmp.write_text(json.dumps(rec, ensure_ascii=False)); tmp.replace(dst)
                    if worker_id == 0 and (li % 5 == 0 or li == len(long_p) or len(it['context_ids']) >= 8192):
                        print(f'  [{model_key} W{worker_id}] reuse-long {ds} {li}/{len(long_p)} (N={len(it["context_ids"])}, {time.perf_counter()-t0:.1f}s)', flush=True)
            continue

        # 3. Pruning suite (batched backbone on short + CPU-staged long/tail_ids!)
        if suite in ('pruning50', 'pruning75', 'pruning_both'):
            bs_p = 6 if L >= 48 else 12
            cap_p = 3072 if L >= 48 else 4096
            all_p = [(it, [m for m in methods if not (res_root / ds / m / f'{it["idx"]:04d}.json').exists()]) for it in my_items]
            short_p = [(it, ms) for it, ms in all_p if ms and (not it.get('tail_ids')) and (len(it['context_ids']) + int(it['max_gen']) <= cap_p)]
            long_p = [(it, ms) for it, ms in all_p if ms and ((it.get('tail_ids')) or (len(it['context_ids']) + int(it['max_gen']) > cap_p))]
            i_ptr = 0
            while i_ptr < len(short_p):
                est = len(short_p[i_ptr][0]['context_ids']) + int(short_p[i_ptr][0]['max_gen'])
                bs_now = 4 if est > 2048 else bs_p
                chunk = short_p[i_ptr:i_ptr + bs_now]; i_ptr += len(chunk)
                t0 = time.perf_counter()
                batch_recs = run_pruning_batch_multi(packed, tokenizer, eos, chunk, calibration, is_thinking)
                for (it, _), recs in zip(chunk, batch_recs):
                    for m, rec in recs.items():
                        dst = res_root / ds / m / f'{it["idx"]:04d}.json'
                        tmp = dst.with_suffix('.tmp'); tmp.write_text(json.dumps(rec, ensure_ascii=False)); tmp.replace(dst)
                done_local += len(chunk)
                if worker_id == 0 and (done_local % 24 < len(chunk) or done_local >= len(short_p)):
                    print(f'  [{model_key} W{worker_id}] {suite} {ds} {done_local}/{len(short_p)} (B={len(chunk)}, {time.perf_counter()-t0:.1f}s)', flush=True)
            for li, (it, ms) in enumerate(long_p, 1):
                t0 = time.perf_counter()
                recs = run_pruning_long_multi(packed, tokenizer, eos, it, ms, calibration, is_thinking)
                for m, rec in recs.items():
                    dst = res_root / ds / m / f'{it["idx"]:04d}.json'
                    tmp = dst.with_suffix('.tmp'); tmp.write_text(json.dumps(rec, ensure_ascii=False)); tmp.replace(dst)
                if worker_id == 0 and (li % 5 == 0 or li == len(long_p) or len(it['context_ids']) >= 8192):
                    print(f'  [{model_key} W{worker_id}] {suite}-long {ds} {li}/{len(long_p)} (N={len(it["context_ids"])}, {time.perf_counter()-t0:.1f}s)', flush=True)
            continue

        # 4. LoopKV suite (batched baseline on short + exact 1:1 aligned Head-A2KV v3)
        if suite == 'loopkv':
            if not only_aligned:
                short_l = [it for it in my_items if not (res_root / ds / 'loopkv_m' / f'{it["idx"]:04d}.json').exists()
                           and (not it.get('tail_ids')) and (len(it['context_ids']) + int(it['max_gen']) + 2 <= 4384)]
                i_l = 0
                done_batch_l = 0
                while i_l < len(short_l):
                    n_ctx = len(short_l[i_l]['context_ids'])
                    est_gen = min(int(short_l[i_l]['max_gen']), 1600 if is_thinking else 512)
                    est = n_ctx + est_gen
                    if L >= 48:
                        bs_l = 4 if is_thinking else (6 if (ds == 'math500' or n_ctx > 600) else 14)
                    else:
                        bs_l = 8 if is_thinking else (12 if ds == 'math500' else 20)
                    # Dynamic VRAM safety guard (include PyTorch cached-but-free slabs so B stays at max!)
                    free_gb = (torch.cuda.mem_get_info()[0] + max(0, torch.cuda.memory_reserved() - torch.cuda.memory_allocated())) / (1024 ** 3)
                    est_hist_tok = max(256, max(0, est - 288))
                    per_item_gb = (0.52 if L >= 48 else 0.26) + est_hist_tok * (0.00145 if L >= 48 else 0.00075)
                    bs_safe = max(1, int((free_gb - 4.0) / max(per_item_gb, 0.2)))
                    bs_l = min(bs_l, bs_safe)
                    chunk = short_l[i_l:i_l + bs_l]; i_l += len(chunk)
                    t0 = time.perf_counter()
                    for it, res_l in zip(chunk, loopkv_runner.generate_batch(chunk, tokenizer, eos, return_gen_ids=is_thinking)):
                        gids = res_l.pop('gen_ids', None)
                        rec = dict(idx=it['idx'], doc_id=it['doc_id'], task=ds, subtask=it['subtask'], method='loopkv_m', **res_l)
                        if is_thinking and gids is not None:
                            ans_t, raw_t = _decode_and_extract(tokenizer, gids, True, ds)
                            rec['text'] = ans_t; rec['raw_text'] = raw_t
                        dst = res_root / ds / 'loopkv_m' / f'{it["idx"]:04d}.json'
                        tmp = dst.with_suffix('.tmp'); tmp.write_text(json.dumps(rec, ensure_ascii=False)); tmp.replace(dst)
                    done_batch_l += len(chunk)
                    if worker_id == 0 and (done_batch_l % 24 < len(chunk) or i_l >= len(short_l)):
                        print(f'  [{model_key} W{worker_id}] loopkv_m-batched(B={len(chunk)}) {ds} {done_batch_l}/{len(short_l)} (batch={time.perf_counter()-t0:.1f}s, elapsed={time.perf_counter()-t_ds:.0f}s)', flush=True)
            for it in my_items:
                idx = it['idx']
                b_dst = res_root / ds / 'loopkv_m' / f'{idx:04d}.json'
                if (not only_aligned) and (not b_dst.exists()):
                    res_l = loopkv_runner.generate(it['context_ids'], list(it.get('tail_ids', [])), int(it['max_gen']), list(it.get('until', [])), tokenizer, eos, return_gen_ids=is_thinking)
                    gids = res_l.pop('gen_ids', None)
                    rec = dict(idx=idx, doc_id=it['doc_id'], task=ds, subtask=it['subtask'], method='loopkv_m', **res_l)
                    if is_thinking and gids is not None:
                        ans_t, raw_t = _decode_and_extract(tokenizer, gids, True, ds)
                        rec['text'] = ans_t; rec['raw_text'] = raw_t
                    tmp = b_dst.with_suffix('.tmp'); tmp.write_text(json.dumps(rec, ensure_ascii=False)); tmp.replace(b_dst)
                v4_lkv_dst = res_root / ds / 'loopkv_v4_champ' / f'{idx:04d}.json'
                if (not only_baseline) and (not v4_lkv_dst.exists()):
                    lkv_r = json.loads(b_dst.read_text())
                    sh4 = extract_shared_v4j_prefill(packed, torch.tensor([it['context_ids']], device='cuda', dtype=torch.long), omp_threads=omp_threads, **FROZEN_V4_PREFILL_KW)
                    it_m = dict(it); it_m['task'] = ds
                    rec_v4 = run_v4_from_shared_multi(packed, tokenizer, eos, sh4, it_m, min(1.0, float(lkv_r['loopkv_pre_br'])), min(1.0, float(lkv_r['loopkv_fin_br'])),
                                                      'loopkv_v4_champ', is_thinking, omp_threads, v4_short_box)
                    rec_v4['loopkv_pre_br'] = lkv_r['loopkv_pre_br']; rec_v4['loopkv_fin_br'] = lkv_r['loopkv_fin_br']
                    tmp = v4_lkv_dst.with_suffix('.tmp'); tmp.write_text(json.dumps(rec_v4, ensure_ascii=False)); tmp.replace(v4_lkv_dst)
                    del sh4
                done_local += 1
                if worker_id == 0 and (done_local % 20 == 0 or done_local == len(my_items)):
                    print(f'  [{model_key} W{worker_id}] loopkv {ds} {done_local}/{len(my_items)} (elapsed={time.perf_counter()-t_ds:.0f}s)', flush=True)
            continue

        # 5. FlashLoop suite (official upstream FlashLoopEngine + exact 1:1 aligned Head-A2KV v3)
        if suite == 'flashloop':
            for it in my_items:
                idx = it['idx']
                fl_dst = res_root / ds / 'flashloop' / f'{idx:04d}.json'
                v_dst = res_root / ds / 'fl_v3_champ' / f'{idx:04d}.json'
                if (not only_aligned) and (not fl_dst.exists()):
                    t_f = time.perf_counter()
                    fl_engine.reset()
                    logits = fl_engine.prefill(torch.tensor([it['context_ids']], device='cuda')).logits
                    pre_m = fl_measure(fl_engine.state, fl_dense_per_tok); fin_m = pre_m
                    for tid_t in it.get('tail_ids', []):
                        logits = fl_engine.decode(torch.tensor([[tid_t]], device='cuda')).logits
                        fin_m = fl_measure(fl_engine.state, fl_dense_per_tok)
                    gen = []
                    for step in range(it['max_gen']):
                        nt = logits.argmax(dim=-1, keepdim=True); tid = int(nt.item()); gen.append(tid)
                        if tid in eos: break
                        if it['until'] and any(u and u in tokenizer.decode(gen, skip_special_tokens=False) for u in it['until']): break
                        if step + 1 < it['max_gen']:
                            logits = fl_engine.decode(nt).logits
                            fin_m = fl_measure(fl_engine.state, fl_dense_per_tok)
                    pre_br = float(pre_m['payload_bytes']) / float(pre_m['full_bytes'])
                    fin_br = float(fin_m['payload_bytes']) / float(fin_m['full_bytes'])
                    ans_t, raw_t = _decode_and_extract(tokenizer, gen, is_thinking, ds)
                    rec_fl = dict(
                        idx=idx, doc_id=it['doc_id'], task=ds, subtask=it['subtask'], method='flashloop',
                        prompt_tokens=len(it['context_ids']) + len(it.get('tail_ids', [])), gen_tokens=len(gen),
                        text=ans_t, raw_text=raw_t,
                        flash_pre_br=round(pre_br, 6), flash_fin_br=round(fin_br, 6),
                        actual_pre_payload=round(pre_br, 5), actual_end_payload=round(fin_br, 5),
                        seconds=round(time.perf_counter() - t_f, 3),
                    )
                    tmp = fl_dst.with_suffix('.tmp'); tmp.write_text(json.dumps(rec_fl, ensure_ascii=False)); tmp.replace(fl_dst)
                    fl_engine.reset()
                v4_fl_dst = res_root / ds / 'fl_v4_champ' / f'{idx:04d}.json'
                if (not only_baseline) and (not v4_fl_dst.exists()):
                    fl_r = json.loads(fl_dst.read_text())
                    sh4 = extract_shared_v4j_prefill(packed, torch.tensor([it['context_ids']], device='cuda', dtype=torch.long), omp_threads=omp_threads, **FROZEN_V4_PREFILL_KW)
                    it_m = dict(it); it_m['task'] = ds
                    rec_v4 = run_v4_from_shared_multi(packed, tokenizer, eos, sh4, it_m, min(1.0, float(fl_r['flash_pre_br'])), min(1.0, float(fl_r['flash_fin_br'])),
                                                      'fl_v4_champ', is_thinking, omp_threads, v4_short_box)
                    rec_v4['flash_pre_br'] = fl_r['flash_pre_br']; rec_v4['flash_fin_br'] = fl_r['flash_fin_br']
                    tmp = v4_fl_dst.with_suffix('.tmp'); tmp.write_text(json.dumps(rec_v4, ensure_ascii=False)); tmp.replace(v4_fl_dst)
                    del sh4
                done_local += 1
                if worker_id == 0 and (done_local % 10 == 0 or done_local == len(my_items)):
                    print(f'  [{model_key} W{worker_id}] flashloop {ds} {done_local}/{len(my_items)} (elapsed={time.perf_counter()-t_ds:.0f}s)', flush=True)

    if short_eng_box[0] is not None:
        short_eng_box[0].close()
    if v4_short_box[0] is not None:
        v4_short_box[0].close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', type=str, required=True, choices=('ouro_2.6b', 'ouro_1.4b_thinking', 'ouro_2.6b_thinking'))
    ap.add_argument('--suite', type=str, required=True, choices=('core', 'v4_all', 'reuse', 'pruning50', 'pruning75', 'pruning_both', 'flashloop', 'loopkv'))
    ap.add_argument('--datasets', type=str, required=True)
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
        run_worker(args.model, ds_list, args.suite, args.worker, args.workers, args.omp_threads,
                   only_baseline=args.only_baseline, only_aligned=args.only_aligned)
        return

    for ds in ds_list:
        if ds not in ORIG_DATASETS:
            build_manifest(ds, force=False, lb2_mode='direct_tail')

    gpu_list = [g.strip() for g in args.gpus.split(',') if g.strip()]
    worker_gpus = [g for g in gpu_list for _ in range(args.workers_per_gpu)]
    omp_per_w = min(args.omp_threads, max(2, 96 // max(1, len(worker_gpus))))
    fl_up = str(IP / 'flashloop_eval/upstream')
    t0 = time.perf_counter()
    procs = []
    for w, gid in enumerate(worker_gpus):
        env = os.environ.copy()
        env['CUDA_VISIBLE_DEVICES'] = gid
        env['OMP_NUM_THREADS'] = str(omp_per_w)
        env['OPENBLAS_NUM_THREADS'] = '1'; env['MKL_NUM_THREADS'] = '1'
        env['OMP_WAIT_POLICY'] = 'PASSIVE'; env['GOMP_SPINCOUNT'] = '0'
        if args.suite == 'flashloop':
            env['PYTHONPATH'] = fl_up + (':' + env['PYTHONPATH'] if env.get('PYTHONPATH') else '')
        cmd = [sys.executable, __file__, '--model', args.model, '--suite', args.suite,
               '--datasets', args.datasets, '--omp_threads', str(omp_per_w),
               '--worker', str(w), '--workers', str(len(worker_gpus))]
        if args.only_baseline: cmd.append('--only_baseline')
        if args.only_aligned: cmd.append('--only_aligned')
        procs.append(subprocess.Popen(cmd, env=env))
    codes = [p.wait() for p in procs]
    if any(codes):
        raise RuntimeError(f'Multi-model {args.model} {args.suite} failed: {codes}')

    if 'mbpp_plus' in ds_list:
        mbpp_items = load_orig_dataset('mbpp_plus')
        mbpp_root = MODEL_RESULTS_DIR[args.model] / 'mbpp_plus'
        if mbpp_root.exists():
            for mdir in sorted(mbpp_root.iterdir()):
                if mdir.is_dir():
                    score_mbpp_records_inplace(mdir, mbpp_items, workers=16)

    print(f'\n=== {args.model} {args.suite} Done ({time.perf_counter()-t0:.1f}s) ===', flush=True)


if __name__ == '__main__':
    main()
