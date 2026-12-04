"""Unified Multi-GPU Production Runner for Extended Benchmarks (Pure BF16 Head-A2KV v3 vs Full KV).

Evaluates the EXACT frozen Head-A2KV v3 algorithm (zero per-benchmark hyperparameter tuning!):
  - full           : Exact Full KV (0% compression; Hybrid GPU+Pinned-CPU fallback for 40K-64K > single-A100 VRAM)
  - head_a2kv_v3_50: Exact frozen Head-A2KV v3 50% (Pure BF16, zero quant, zero training)
  - head_a2kv_v3hc_75: Exact frozen Head-A2KV v3 75% (Pure BF16, zero quant, zero training)

Supported extended datasets (`extended_datasets.py`):
  aime24, aime25, arc_c, bbh, longbench_v2, longbench_v1_full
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

_LIBC = None
try:
    _LIBC = ctypes.CDLL('libc.so.6')
except Exception:
    _LIBC = None


def _trim_host_mem():
    gc.collect()
    if _LIBC is not None:
        try:
            _LIBC.malloc_trim(0)
        except Exception:
            pass

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
SYS_DIR = HERE.parent
sys.path.insert(0, str(SYS_DIR))
sys.path.insert(0, str(HERE))

from a2kv_backbone import HEAD_DIM, NUM_HEADS, NUM_LAYERS, NUM_LOOPS, PackedOuroBackbone, fused_rmsnorm
from a2kv_engine import FULL_BYTES_PER_TOK, _apply_rope
from a2kv_head_v2_engine import extract_shared_head_v2_prefill
from a2kv_head_v3 import HeadA2KVv3Engine
from extended_datasets import (
    MODEL_DIR,
    RESULTS_ROOT,
    build_manifest,
    load_extended_dataset,
    score_extended_records,
)

LONG_THRESH = 1024
DEFAULT_ARMS = ('full', 'head_a2kv_v3_50', 'head_a2kv_v3hc_75')


def arm_reset_kwargs(arm: str, is_long: bool) -> tuple[dict, int]:
    """Return (reset_for_arm kwargs, compress_interval) matching exact frozen Head-A2KV v3."""
    if arm == 'full':
        return dict(
            budget_ratio=1.0, prefill_budget_ratio=1.0,
            evict_mode='none', global_live_cap=1.0, adaptive_tau=None,
            l0_dual=False, l0_noev=False, l0_boost=1.0,
            paired_kv=False, vnest_kv=False, v_cent123_k1=False,
            anchor_mode='R3', use_loop_w=False, k_scale=1.0, l3_boost=1.0,
            metric_nearest=True, sink_tokens=0, recent_frac=0.0, recent_min=0,
            a2_weight='mass', a2_peak_beta=0.0, peak_pool_k=1, stats_stride=999999,
        ), 999999

    if not is_long:
        if arm == 'head_a2kv_v3_50':
            return dict(
                budget_ratio=0.50, prefill_budget_ratio=0.50,
                evict_mode='none', global_live_cap=1.0, adaptive_tau=None,
                l0_dual=True, l0_noev=True, l0_boost=1.0,
                paired_kv=False, vnest_kv=False, v_cent123_k1=False,
                anchor_mode='R3', use_loop_w=True, k_scale=0.5, l3_boost=1.0,
                metric_nearest=True, sink_tokens=4, recent_frac=0.15, recent_min=12,
                a2_weight='mass', a2_peak_beta=0.0, peak_pool_k=1, stats_stride=1,
            ), 32
        if arm in ('head_a2kv_v3hc_75', 'head_a2kv_v3_75'):
            return dict(
                budget_ratio=0.25, prefill_budget_ratio=0.25,
                evict_mode='global_peak', global_live_cap=0.94, adaptive_tau=None,
                l0_dual=True, l0_noev=False, l0_boost=1.0,
                paired_kv=True, vnest_kv=False, v_cent123_k1=(arm == 'head_a2kv_v3hc_75'),
                anchor_mode='ha23', use_loop_w=True, k_scale=0.5, l3_boost=1.0,
                metric_nearest=True, sink_tokens=4, recent_frac=0.15, recent_min=12,
                a2_weight='mass', a2_peak_beta=0.0, peak_pool_k=1, stats_stride=1,
            ), 32
    else:
        br = 0.50 if arm == 'head_a2kv_v3_50' else 0.25
        return dict(
            budget_ratio=br, prefill_budget_ratio=br,
            evict_mode='tau', global_live_cap=1.0, adaptive_tau=0.99,
            l0_dual=False, l0_noev=False, l0_boost=1.0,
            paired_kv=False, vnest_kv=False, v_cent123_k1=False,
            anchor_mode='kv_ha23', use_loop_w=False, k_scale=1.0, l3_boost=1.0,
            metric_nearest=True, sink_tokens=4, recent_frac=0.05, recent_min=64,
            a2_weight='mass_peak', a2_peak_beta=0.50, peak_pool_k=15, stats_stride=4,
        ), 32

    raise ValueError(f'Unknown arm: {arm}')


class HybridFullKVDecoder:
    """Bit-exact Full KV decoder for 32K-64K contexts that exceed single-A100 40GB VRAM.

    Keeps as many (r, l) slices GPU-resident as fit within `gpu_kv_gb` (e.g. 29 GiB -> 56..96/96 slices),
    and double-buffered streams ONLY the remaining overflow slices from pinned CPU RAM (`pin_buf`).
    """

    def __init__(self, packed: PackedOuroBackbone, shared: dict, max_gen: int, gpu_kv_gb: float = 29.0):
        self.packed = packed
        self.device = packed.lm_head_w.device
        self.N = int(shared['N'])
        self.max_gen = int(max_gen)
        self.cap = self.N + self.max_gen + 2
        self.pos = self.N
        self.bufs = packed.alloc_decode_buffers(1, self.device)
        assert shared['is_pinned'], 'HybridFullKVDecoder expects pinned shared prefill'
        self.pin_buf = shared['kv_src']  # [24, 2, 4, 16, N, 128] bf16 pinned

        slice_bytes = 2 * NUM_HEADS * self.cap * HEAD_DIM * 2  # K+V bf16 for one (r, l)
        n_total = NUM_LOOPS * NUM_LAYERS  # 96
        # Reserve 2 staging slots (~2 * slice_bytes) when offloading is needed
        avail_bytes = int(gpu_kv_gb * (1024 ** 3))
        if n_total * slice_bytes <= avail_bytes:
            self.n_gpu = n_total
        else:
            self.n_gpu = max(0, (avail_bytes - 2 * slice_bytes) // slice_bytes)

        self.gpu_k = [None] * self.n_gpu
        self.gpu_v = [None] * self.n_gpu
        for idx in range(self.n_gpu):
            r, l = divmod(idx, NUM_LAYERS)
            gk = torch.empty((1, NUM_HEADS, self.cap, HEAD_DIM), device=self.device, dtype=torch.bfloat16)
            gv = torch.empty((1, NUM_HEADS, self.cap, HEAD_DIM), device=self.device, dtype=torch.bfloat16)
            gk[0, :, :self.N, :].copy_(self.pin_buf[l, 0, r], non_blocking=True)
            gv[0, :, :self.N, :].copy_(self.pin_buf[l, 1, r], non_blocking=True)
            self.gpu_k[idx] = gk
            self.gpu_v[idx] = gv

        self.n_cpu = n_total - self.n_gpu
        if self.n_cpu > 0:
            self.cpu_k_tail = [
                torch.empty((NUM_HEADS, self.max_gen + 2, HEAD_DIM), dtype=torch.bfloat16, pin_memory=True)
                for _ in range(self.n_cpu)
            ]
            self.cpu_v_tail = [
                torch.empty((NUM_HEADS, self.max_gen + 2, HEAD_DIM), dtype=torch.bfloat16, pin_memory=True)
                for _ in range(self.n_cpu)
            ]
            self.stage_k = [
                torch.empty((1, NUM_HEADS, self.cap, HEAD_DIM), device=self.device, dtype=torch.bfloat16)
                for _ in range(2)
            ]
            self.stage_v = [
                torch.empty((1, NUM_HEADS, self.cap, HEAD_DIM), device=self.device, dtype=torch.bfloat16)
                for _ in range(2)
            ]
            self.copy_stream = torch.cuda.Stream(device=self.device)
            self.ev_ready = [torch.cuda.Event(), torch.cuda.Event()]
            self.ev_done = [torch.cuda.Event(), torch.cuda.Event()]
        else:
            self.cpu_k_tail = self.cpu_v_tail = self.stage_k = self.stage_v = None
            self.copy_stream = None
        torch.cuda.synchronize()

    def _prefetch_cpu_slice(self, cpu_i: int, buf_id: int, dec_len: int):
        idx = self.n_gpu + cpu_i
        r, l = divmod(idx, NUM_LAYERS)
        with torch.cuda.stream(self.copy_stream):
            self.copy_stream.wait_event(self.ev_done[buf_id])
            self.stage_k[buf_id][0, :, :self.N, :].copy_(self.pin_buf[l, 0, r], non_blocking=True)
            self.stage_v[buf_id][0, :, :self.N, :].copy_(self.pin_buf[l, 1, r], non_blocking=True)
            if dec_len > 0:
                self.stage_k[buf_id][0, :, self.N:self.N + dec_len, :].copy_(
                    self.cpu_k_tail[cpu_i][:, :dec_len, :], non_blocking=True
                )
                self.stage_v[buf_id][0, :, self.N:self.N + dec_len, :].copy_(
                    self.cpu_v_tail[cpu_i][:, :dec_len, :], non_blocking=True
                )
            self.ev_ready[buf_id].record(self.copy_stream)

    @torch.inference_mode()
    def decode_step(self, tok_ids: torch.Tensor) -> torch.Tensor:
        packed = self.packed
        pos = self.pos
        dec_len = pos - self.N
        pos_ids = torch.tensor([[pos]], device=self.device, dtype=torch.long)
        hidden = packed.embed_tokens(tok_ids).clone()
        cos, sin = packed.rotary_emb(hidden, pos_ids)
        compute_stream = torch.cuda.current_stream(self.device)

        if self.n_cpu > 0:
            self.ev_done[0].record(compute_stream)
            self.ev_done[1].record(compute_stream)
            self._prefetch_cpu_slice(0, 0, dec_len)

        for r in range(NUM_LOOPS):
            for l in range(NUM_LAYERS):
                idx = r * NUM_LAYERS + l
                q, k, v = packed.decode_layer_pre_attn(l, hidden, cos, sin, self.bufs)
                if idx < self.n_gpu:
                    gk, gv = self.gpu_k[idx], self.gpu_v[idx]
                    gk[:, :, pos:pos + 1, :].copy_(k)
                    gv[:, :, pos:pos + 1, :].copy_(v)
                    o = F.scaled_dot_product_attention(
                        q, gk[:, :, :pos + 1, :], gv[:, :, :pos + 1, :], is_causal=False
                    ).transpose(1, 2).contiguous()
                else:
                    cpu_i = idx - self.n_gpu
                    buf_id = cpu_i & 1
                    if cpu_i + 1 < self.n_cpu:
                        self._prefetch_cpu_slice(cpu_i + 1, buf_id ^ 1, dec_len)
                    compute_stream.wait_event(self.ev_ready[buf_id])
                    sk, sv = self.stage_k[buf_id], self.stage_v[buf_id]
                    sk[:, :, pos:pos + 1, :].copy_(k)
                    sv[:, :, pos:pos + 1, :].copy_(v)
                    self.cpu_k_tail[cpu_i][:, dec_len, :].copy_(k[0, :, 0, :], non_blocking=True)
                    self.cpu_v_tail[cpu_i][:, dec_len, :].copy_(v[0, :, 0, :], non_blocking=True)
                    o = F.scaled_dot_product_attention(
                        q, sk[:, :, :pos + 1, :], sv[:, :, :pos + 1, :], is_causal=False
                    ).transpose(1, 2).contiguous()
                    self.ev_done[buf_id].record(compute_stream)
                hidden = packed.decode_layer_post_attn(l, hidden, o, self.bufs)
            fused_rmsnorm(hidden, packed.final_norm_w, packed.eps, out=hidden)

        self.pos += 1
        return torch.matmul(hidden, packed.lm_head_w.t())

    def close(self):
        self.gpu_k = None
        self.gpu_v = None
        self.cpu_k_tail = None
        self.cpu_v_tail = None
        self.stage_k = None
        self.stage_v = None


def bucket_for_len(tot_len: int) -> str:
    if tot_len <= 3072:
        return 'b3k'
    if tot_len <= 5120:
        return 'b5k'
    if tot_len <= 16896:
        return 'b16k'
    if tot_len <= 33280:
        return 'b32k'
    return 'b64k'


BUCKET_CAPS = {'b3k': 3072, 'b5k': 5120, 'b16k': 16896, 'b32k': 33280}
BUCKET_ORDER = ('b3k', 'b5k', 'b16k', 'b32k', 'b64k')


@torch.inference_mode()
def run_worker(
    datasets_list: list[str],
    arms: list[str],
    lb2_mode: str,
    worker_id: int,
    num_workers: int,
    omp_threads: int,
):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_DIR, trust_remote_code=True, local_files_only=True,
        dtype=torch.bfloat16, attn_implementation='sdpa',
    ).cuda().eval()
    packed = PackedOuroBackbone(model, free_unpacked=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True, local_files_only=True)
    eos = model.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, list) else [eos])

    for ds in datasets_list:
        items = load_extended_dataset(ds, lb2_mode=lb2_mode)
        for arm in arms:
            (RESULTS_ROOT / ds / arm).mkdir(parents=True, exist_ok=True)

        # Length-balanced sharding: sort descending by (N + tail + max_gen) then stripe across workers!
        sorted_items = sorted(items, key=lambda it: -(len(it['context_ids']) + len(it.get('tail_ids', [])) + it['max_gen']))
        my_items = [it for k, it in enumerate(sorted_items) if k % num_workers == worker_id]

        # Group worker's items into length buckets for zero-realloc persistent CUDA Graph execution
        by_bucket: dict[str, list[dict]] = {b: [] for b in BUCKET_ORDER}
        for it in my_items:
            tot = len(it['context_ids']) + len(it.get('tail_ids', [])) + it['max_gen'] + 4
            by_bucket[bucket_for_len(tot)].append(it)

        done_local = 0
        total_local = len(my_items)
        t_ds = time.perf_counter()

        for bname in BUCKET_ORDER:
            bitems = by_bucket[bname]
            if not bitems:
                continue

            # Filter already-completed items before allocating any bucket engine
            pending_items = []
            for it in bitems:
                idx = it['idx']
                if any(not (RESULTS_ROOT / ds / a / f'{idx:04d}.json').exists() for a in arms):
                    pending_items.append(it)
                else:
                    done_local += 1
            if not pending_items:
                continue

            pers_eng = None
            use_hybrid_full_for_bucket = (bname in ('b16k', 'b32k', 'b64k'))
            if bname in BUCKET_CAPS:
                cap = BUCKET_CAPS[bname]
                # For b16k/b32k, run Full KV via HybridFullKVDecoder (zero 16GB vec_cpu malloc, zero CPU solve!)
                # so pers_eng only needs max_br=0.50 (6.2 GiB at 16K, 12.2 GiB at 32K -> huge VRAM headroom!).
                if use_hybrid_full_for_bucket:
                    v3_arms_req = [a for a in arms if a != 'full']
                    if v3_arms_req:
                        max_br = 0.50 if 'head_a2kv_v3_50' in v3_arms_req else 0.25
                        pers_eng = HeadA2KVv3Engine(
                            packed, batch_size=1, max_len=cap, budget_ratio=max_br,
                            evict_mode='tau', adaptive_tau=0.99, l0_dual=False, l0_noev=False, paired_kv=False,
                            compress_interval=32, stats_stride=4, omp_threads=omp_threads,
                        )
                else:
                    max_br = 1.0 if 'full' in arms else (0.50 if 'head_a2kv_v3_50' in arms else 0.25)
                    pers_eng = HeadA2KVv3Engine(
                        packed, batch_size=1, max_len=cap, budget_ratio=max_br,
                        evict_mode='none', l0_dual=False, l0_noev=False, paired_kv=False,
                        compress_interval=32, stats_stride=1, omp_threads=omp_threads,
                    )

            for it in pending_items:
                idx = it['idx']
                missing = [a for a in arms if not (RESULTS_ROOT / ds / a / f'{idx:04d}.json').exists()]
                if not missing:
                    done_local += 1
                    continue

                ids = torch.tensor([it['context_ids']], device='cuda')
                tail_ids = list(it.get('tail_ids', []))
                N = ids.shape[1]
                is_long = (N >= LONG_THRESH)
                obs_w = 64 if is_long else None
                max_gen = int(it['max_gen'])
                until = list(it.get('until', []))

                t0 = time.perf_counter()
                shared = extract_shared_head_v2_prefill(
                    packed, ids, obs_window=obs_w, omp_threads=omp_threads,
                )

                # For 32K-64K bucket ('b64k'), run Full KV via HybridFullKVDecoder, and v3 arms via 50% engine
                if bname == 'b64k':
                    if 'full' in missing:
                        t_a = time.perf_counter()
                        hdec = HybridFullKVDecoder(packed, shared, max_gen=len(tail_ids) + max_gen, gpu_kv_gb=29.0)
                        lg = shared['logits']
                        for tid_t in tail_ids:
                            lg = hdec.decode_step(torch.tensor([[tid_t]], device='cuda', dtype=torch.long))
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
                                lg = hdec.decode_step(tok)
                                tok = lg[:, -1].argmax(-1, keepdim=True)
                        text = tokenizer.decode(gen, skip_special_tokens=True)
                        rec = dict(
                            idx=idx, doc_id=it['doc_id'], task=it['task'], subtask=it['subtask'],
                            method='full', mode='long', prompt_tokens=N + len(tail_ids), gen_tokens=len(gen), text=text,
                            actual_pre_payload=1.0, actual_end_payload=1.0,
                            prefill_live_pct=100.0, end_live_pct=100.0,
                            n_gpu_slices=hdec.n_gpu,
                            seconds=round(time.perf_counter() - t_a, 3),
                        )
                        dst = RESULTS_ROOT / ds / 'full' / f'{idx:04d}.json'
                        tmp = dst.with_suffix('.tmp')
                        tmp.write_text(json.dumps(rec, ensure_ascii=False))
                        tmp.replace(dst)
                        hdec.close()
                        del hdec
                        gc.collect()
                        torch.cuda.empty_cache()

                    v3_missing = [a for a in missing if a != 'full']
                    if v3_missing:
                        max_br_v3 = 0.50 if 'head_a2kv_v3_50' in v3_missing else 0.25
                        eng64 = HeadA2KVv3Engine(
                            packed, batch_size=1, max_len=N + len(tail_ids) + max_gen + 4,
                            budget_ratio=max_br_v3, evict_mode='tau', adaptive_tau=0.99,
                            l0_dual=False, l0_noev=False, paired_kv=False,
                            anchor_mode='kv_ha23', use_loop_w=False, k_scale=1.0,
                            recent_frac=0.05, recent_min=64, sink_tokens=4,
                            a2_weight='mass_peak', a2_peak_beta=0.50, obs_window=64, peak_pool_k=15,
                            compress_interval=32, stats_stride=4, omp_threads=omp_threads,
                        )
                        use_graph = (max_gen > 128)
                        for arm in v3_missing:
                            t_a = time.perf_counter()
                            rkw, ci = arm_reset_kwargs(arm, is_long=True)
                            eng64.compress_interval = ci
                            eng64.reset_for_arm(**rkw)
                            lg = eng64.load_from_shared_prefill(shared)
                            pre_pld = eng64.resident_kv_bytes() / float(FULL_BYTES_PER_TOK * N)
                            pre_lv = eng64.avg_live_frac()
                            for tid_t in tail_ids:
                                lg = eng64.decode_step(torch.tensor([[tid_t]], device='cuda', dtype=torch.long), use_graph=use_graph)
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
                                    lg = eng64.decode_step(tok, use_graph=use_graph)
                                    tok = lg[:, -1].argmax(-1, keepdim=True)
                            end_pld = eng64.resident_kv_bytes() / float(FULL_BYTES_PER_TOK * max(1, eng64.n))
                            end_lv = eng64.avg_live_frac()
                            text = tokenizer.decode(gen, skip_special_tokens=True)
                            rec = dict(
                                idx=idx, doc_id=it['doc_id'], task=it['task'], subtask=it['subtask'],
                                method=arm, mode='long', prompt_tokens=N + len(tail_ids), gen_tokens=len(gen), text=text,
                                actual_pre_payload=round(pre_pld, 5), actual_end_payload=round(end_pld, 5),
                                prefill_live_pct=round(100.0 * pre_lv, 2), end_live_pct=round(100.0 * end_lv, 2),
                                seconds=round(time.perf_counter() - t_a, 3),
                            )
                            dst = RESULTS_ROOT / ds / arm / f'{idx:04d}.json'
                            tmp = dst.with_suffix('.tmp')
                            tmp.write_text(json.dumps(rec, ensure_ascii=False))
                            tmp.replace(dst)
                        eng64.close()
                        del eng64
                        gc.collect()
                        torch.cuda.empty_cache()
                else:
                    # Persistent CUDA-Graph bucket engine (`b3k`, `b5k`, `b16k`, `b32k`)
                    if use_hybrid_full_for_bucket and 'full' in missing and shared['is_pinned']:
                        t_a = time.perf_counter()
                        # Leave headroom for persistent 50% engine (~6.2 GiB at 16K, ~12.2 GiB at 32K) + 2.8 GiB model
                        gpu_lim = 26.0 if bname == 'b16k' else 20.0
                        hdec = HybridFullKVDecoder(packed, shared, max_gen=len(tail_ids) + max_gen, gpu_kv_gb=gpu_lim)
                        lg = shared['logits']
                        for tid_t in tail_ids:
                            lg = hdec.decode_step(torch.tensor([[tid_t]], device='cuda', dtype=torch.long))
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
                                lg = hdec.decode_step(tok)
                                tok = lg[:, -1].argmax(-1, keepdim=True)
                        text = tokenizer.decode(gen, skip_special_tokens=True)
                        rec = dict(
                            idx=idx, doc_id=it['doc_id'], task=it['task'], subtask=it['subtask'],
                            method='full', mode='long' if is_long else 'short',
                            prompt_tokens=N + len(tail_ids), gen_tokens=len(gen), text=text,
                            actual_pre_payload=1.0, actual_end_payload=1.0,
                            prefill_live_pct=100.0, end_live_pct=100.0,
                            n_gpu_slices=hdec.n_gpu,
                            seconds=round(time.perf_counter() - t_a, 3),
                        )
                        dst = RESULTS_ROOT / ds / 'full' / f'{idx:04d}.json'
                        tmp = dst.with_suffix('.tmp')
                        tmp.write_text(json.dumps(rec, ensure_ascii=False))
                        tmp.replace(dst)
                        hdec.close()
                        del hdec
                        torch.cuda.empty_cache()

                    rem_arms = [a for a in missing if not (use_hybrid_full_for_bucket and a == 'full' and shared['is_pinned'])]
                    for arm in rem_arms:
                        t_a = time.perf_counter()
                        rkw, ci = arm_reset_kwargs(arm, is_long=is_long)
                        pers_eng.compress_interval = ci
                        pers_eng.reset_for_arm(**rkw)
                        lg = pers_eng.load_from_shared_prefill(shared)
                        pre_pld = pers_eng.resident_kv_bytes() / float(FULL_BYTES_PER_TOK * N)
                        pre_lv = pers_eng.avg_live_frac()
                        for tid_t in tail_ids:
                            lg = pers_eng.decode_step(torch.tensor([[tid_t]], device='cuda', dtype=torch.long), use_graph=True)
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
                                lg = pers_eng.decode_step(tok, use_graph=True)
                                tok = lg[:, -1].argmax(-1, keepdim=True)
                        end_pld = pers_eng.resident_kv_bytes() / float(FULL_BYTES_PER_TOK * max(1, pers_eng.n))
                        end_lv = pers_eng.avg_live_frac()
                        text = tokenizer.decode(gen, skip_special_tokens=True)
                        rec = dict(
                            idx=idx, doc_id=it['doc_id'], task=it['task'], subtask=it['subtask'],
                            method=arm, mode='long' if is_long else 'short',
                            prompt_tokens=N + len(tail_ids), gen_tokens=len(gen), text=text,
                            actual_pre_payload=round(pre_pld, 5), actual_end_payload=round(end_pld, 5),
                            prefill_live_pct=round(100.0 * pre_lv, 2), end_live_pct=round(100.0 * end_lv, 2),
                            seconds=round(time.perf_counter() - t_a, 3),
                        )
                        dst = RESULTS_ROOT / ds / arm / f'{idx:04d}.json'
                        tmp = dst.with_suffix('.tmp')
                        tmp.write_text(json.dumps(rec, ensure_ascii=False))
                        tmp.replace(dst)

                del shared
                if N >= 8192:
                    _trim_host_mem()
                done_local += 1
                if (worker_id == 0 and (done_local % 10 == 0 or done_local == total_local or N >= 16384)) or done_local == total_local:
                    print(
                        f'  [W{worker_id}] {ds} ({bname}) {done_local}/{total_local} '
                        f'(N={N}, {time.perf_counter()-t0:.1f}s, elapsed={time.perf_counter()-t_ds:.0f}s)',
                        flush=True,
                    )

            if pers_eng is not None:
                pers_eng.close()
                del pers_eng
                gc.collect()
                torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--datasets', type=str, required=True)
    ap.add_argument('--arms', type=str, default=','.join(DEFAULT_ARMS))
    ap.add_argument('--lb2_mode', type=str, default='direct_tail', choices=('direct_tail', 'chat_tail', 'cot'))
    ap.add_argument('--gpus', type=str, default='0,1,2,3,4,5,6,7')
    ap.add_argument('--workers_per_gpu', type=int, default=1)
    ap.add_argument('--omp_threads', type=int, default=16)
    ap.add_argument('--worker', type=int, default=-1)
    ap.add_argument('--workers', type=int, default=8)
    args = ap.parse_args()

    ds_list = [x.strip() for x in args.datasets.split(',') if x.strip()]
    arms = [x.strip() for x in args.arms.split(',') if x.strip()]

    if args.worker >= 0:
        run_worker(ds_list, arms, args.lb2_mode, args.worker, args.workers, args.omp_threads)
        return

    # Pre-build all frozen manifests once in coordinator before spawning GPU workers
    for ds in ds_list:
        t_m = time.perf_counter()
        mp = build_manifest(ds, force=False, lb2_mode=args.lb2_mode)
        n_it = len(json.loads(mp.read_text()))
        print(f'[Manifest ready] {ds}: {n_it} items ({time.perf_counter()-t_m:.1f}s) -> {mp.name}', flush=True)

    gpu_list = [g.strip() for g in args.gpus.split(',') if g.strip()]
    worker_gpus = [g for g in gpu_list for _ in range(args.workers_per_gpu)]
    n_workers = len(worker_gpus)
    omp_per_worker = min(args.omp_threads, max(4, 128 // max(1, n_workers)))

    t0 = time.perf_counter()
    procs = []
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
        procs.append(subprocess.Popen(
            [
                sys.executable, __file__,
                '--datasets', args.datasets,
                '--arms', args.arms,
                '--lb2_mode', args.lb2_mode,
                '--omp_threads', str(omp_per_worker),
                '--worker', str(w), '--workers', str(n_workers),
            ],
            env=env,
        ))
    codes = [p.wait() for p in procs]
    if any(codes):
        raise RuntimeError(f'Extended worker failed: {codes}')

    elapsed = time.perf_counter() - t0
    print(f'\n=== Extended Benchmarks Done ({elapsed:.1f}s) ===', flush=True)
    summary = {}
    for ds in ds_list:
        items = load_extended_dataset(ds, lb2_mode=args.lb2_mode)
        summary[ds] = {}
        for arm in arms:
            mdir = RESULTS_ROOT / ds / arm
            recs = {int(p.stem): json.loads(p.read_text()) for p in sorted(mdir.glob('*.json'))}
            sc = score_extended_records(ds, items, recs)
            ep = sum(r['actual_end_payload'] for r in recs.values()) / max(1, len(recs))
            el = sum(r['end_live_pct'] for r in recs.values()) / max(1, len(recs))
            sc['end_payload'] = round(ep, 4)
            sc['end_live_pct'] = round(el, 2)
            summary[ds][arm] = sc
            print(
                f'  {ds:18s} | {arm:18s} | done={sc["done"]:4d}/{sc["total"]:4d} | '
                f'score={sc["score"]:6.2f} | pld={ep:.4f} | live={el:5.1f}%',
                flush=True,
            )


if __name__ == '__main__':
    main()
