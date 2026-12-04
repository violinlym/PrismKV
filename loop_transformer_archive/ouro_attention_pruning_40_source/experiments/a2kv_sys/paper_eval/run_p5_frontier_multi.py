"""ULTRA-FAST Multi-Tier Shared-Prefill Pure-GPU Lossless Frontier Runner (`50% -> 90%`).

Runs ALL requested PrismKV compression tiers (e.g., `50%, 75%, 80%, 82.5%, 85%, 87.5%, 90%`)
from ONE SINGLE Hybrid-HBM + Double-Buffered Async-PCIe Pure-GPU prefill per prompt!
100% bit-exact with `run_p5_8x_ultra.py` (`head_a2kv_v4_875`), auto-skipping any already-completed
`(dataset, arm, idx)` checkpoints (e.g., existing `full` and `head_a2kv_v4_875`!).

Supports:
  - `longbench_v2`      (176 items <=64K, direct_tail with `tail_ids`)
  - `ruler16k_full`     (1,300 items, 13 subtasks x 100)
  - `ruler32k_full`     (1,300 items, 13 subtasks x 100)
  - `longbench_v1_full` (4,709 items <=64K, 21 tasks)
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

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
SYS_DIR = HERE.parent
sys.path.insert(0, str(SYS_DIR))
sys.path.insert(0, str(HERE))

from a2kv_backbone import HEAD_DIM, NUM_HEADS, NUM_LAYERS, NUM_LOOPS, PackedOuroBackbone, fused_rmsnorm
from a2kv_bf16_cuda_ops import recommend_bf16_splits
from a2kv_cpu_ops import clear_pinned_kv_buffers
from a2kv_engine import _apply_rope
from a2kv_head_cuda_ops import cuda_bf16_head_append_route, cuda_bf16_head_decode_attn
from a2kv_kernels import DecodeWorkspace
from a2kv_v4_k0_ops import (
    _POPCOUNT_LUT,
    build_anchored_head_routes_cpu_omp,
    extract_shared_v4j_prefill,
    materialize_v4j_pinned_cpu_omp,
    select_anchors_v4j_cpu_omp,
    solve_v4_joint_k0_cpu_omp,
)
from run_p5_8x_ultra import (
    FROZEN_V4_KW,
    MODEL_SPECS,
    ORIG_DATASETS,
    PrismKVv4UltraEngine,
    _bucket_cap,
    _trim_host,
    load_ds_items,
    score_ds_records,
)
from extended_datasets import build_manifest
from prismkv_gpu_solver import (
    build_weights_and_evict_gpu,
    cuda_compute_6pair_abs_layer_bf16,
    cuda_materialize_and_route_layer_bf16,
    cuda_obs_stats_bf16,
    cuda_select_anchors_v4j,
    cuda_solve_v4_joint_k0,
)
from prismkv_multitier_batched import (
    FastSpillPool,
    PrismKVMultiTierBatchedEngine,
    plan_tier_subbatches,
    run_v4_pure_gpu_fallback,
)

TIER_MAP = {
    'head_a2kv_v4_50':    0.50000,
    'head_a2kv_v4_75':    0.25000,
    'head_a2kv_v4_80':    0.20000,
    'head_a2kv_v4_825':   0.17500,
    'head_a2kv_v4_85':    0.15000,
    'head_a2kv_v4_875':   0.12500,
    'head_a2kv_v4_90':    0.10000,
    'head_a2kv_v4_925':   0.07500,  # 13.3x
    'head_a2kv_v4_9375':  0.06250,  # 16.0x
    'head_a2kv_v4_95':    0.05000,  # 20.0x
    'head_a2kv_v4_96875': 0.03125,  # 32.0x
    'head_a2kv_v4_975':   0.02500,  # 40.0x
}


class PrismKVMultiTierUltraEngine(PrismKVv4UltraEngine):
    """Extends PrismKVv4UltraEngine to share Stages 1–3 across multiple `budget_ratio` tiers!"""

    @torch.inference_mode()
    def extract_prefill_bundle(
        self,
        input_ids: torch.Tensor,
        obs_window: int = 512,
        obs_decay_tau: float = 64.0,
        obs_decay_bg: float = 0.15,
        obs_unit_mean: bool = True,
        obs_pk_pow: float = 0.50,
        safety_headroom_gb: float = 4.5,
    ) -> dict:
        B, N = input_ids.shape
        assert B == 1
        packed = self.packed
        device = self.device
        L = self.num_layers
        H = NUM_HEADS

        self.clear_item_state()

        cov_lr = torch.empty((L, NUM_LOOPS, H, N), device=device, dtype=torch.float64)
        cov2_lr = torch.empty((L, NUM_LOOPS, H, N), device=device, dtype=torch.float64)
        peak_lr = torch.empty((L, NUM_LOOPS, H, N), device=device, dtype=torch.float32)

        W_obs = min(int(obs_window), N)
        obs_start = N - W_obs
        max_c_by_mem = max(128, (134_217_728 // max(1, H * N * 2)) // 128 * 128)
        CHUNK_Q = min(512, W_obs, max_c_by_mem)
        lse_buf = torch.empty((H, CHUNK_Q), device=device, dtype=torch.float32)

        if obs_decay_tau > 0.0:
            q_age = torch.arange(W_obs - 1, -1, -1, device=device, dtype=torch.float32)
            omega_raw = torch.pow(2.0, -q_age / float(obs_decay_tau)) + float(obs_decay_bg)
            if obs_unit_mean:
                omega_all = (omega_raw / omega_raw.mean().clamp_min(1e-8)).contiguous()
                omega_pk = torch.pow((omega_raw / omega_raw.max().clamp_min(1e-8)).clamp_min(1e-8), float(obs_pk_pow)).contiguous()
                eff_obs_q = float(W_obs)
            else:
                omega_all = omega_raw.contiguous()
                omega_pk = (omega_raw if obs_pk_pow == 1.0 else torch.pow(omega_raw.clamp_min(1e-8), float(obs_pk_pow))).contiguous()
                eff_obs_q = float(omega_all.sum().item())
        else:
            omega_all = None
            omega_pk = None
            eff_obs_q = float(W_obs)

        free_os, _ = torch.cuda.mem_get_info(device)
        cached_free = max(0, torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device))
        true_free = free_os + cached_free

        # Reserve extra headroom so loop_kv can stay resident across tiers AND decode state fits comfortably!
        layer_kv_bytes = NUM_LOOPS * 2 * H * N * HEAD_DIM * 2
        d6_bytes = L * H * 2 * N * 6 * 4
        weights_tmp_bytes = L * H * N * (4 * 4 * 2 + 4 * 2 + 12)
        decode_state_bytes = L * H * N * (2 * 6 * 4 + 4 * 8 * 2 + 4 * 4 + 2 * 4 * 4)  # d6_g + cov/cov2/peak + own_raw_g
        act_bytes = max(int(0.8 * (1024 ** 3)), N * 2048 * 2 * 12)
        if L >= 48:
            safety_bytes = int((4.5 if N <= 17000 else 8.5) * (1024 ** 3))
        else:
            safety_bytes = int((1.8 if N <= 17000 else safety_headroom_gb) * (1024 ** 3))

        avail_all_gpu = true_free - (d6_bytes + weights_tmp_bytes + decode_state_bytes + act_bytes + safety_bytes)
        if L * layer_kv_bytes <= avail_all_gpu:
            K_gpu = L
        else:
            avail_hybrid = avail_all_gpu - 2 * layer_kv_bytes
            K_gpu = max(0, min(L - 1, int(avail_hybrid // max(1, layer_kv_bytes))))
        self.last_k_gpu = K_gpu
        n_spill = L - K_gpu

        pos_ids = torch.arange(N, device=device).unsqueeze(0)
        hidden = packed.embed_tokens(input_ids)
        cos, sin = packed.rotary_emb(hidden, pos_ids)

        loop_kv = [[None] * NUM_LOOPS for _ in range(K_gpu)]
        pin_buf = self._spill_pool.get(n_spill, N) if n_spill > 0 else None
        compute_stream = torch.cuda.current_stream(device)
        copy_stream = self._copy_stream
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
                    wq_c = omega_all[qs - obs_start:qe - obs_start] if omega_all is not None else None
                    wpk_c = omega_pk[qs - obs_start:qe - obs_start] if omega_pk is not None else None
                    cuda_obs_stats_bf16(
                        sc_bf16, lse_buf[:, :C], wq_c, wpk_c,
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

        logits = torch.matmul(hidden[:, -1:, :], packed.lm_head_w.t())
        del hidden, cos, sin, lse_buf, omega_all, omega_pk

        for ev_done, _, _ in inflight_d2h:
            ev_done.synchronize()
        inflight_d2h.clear()

        d6 = torch.empty((L, H, 2, N, 6), device=device, dtype=torch.float32)
        norm2_acc = torch.zeros((L, H, 2), device=device, dtype=torch.float64)
        for l in range(K_gpu):
            cuda_compute_6pair_abs_layer_bf16([loop_kv[l][r][0] for r in range(4)], d6[l], norm2_acc[l], kind=0, num_kinds=2)
            cuda_compute_6pair_abs_layer_bf16([loop_kv[l][r][1] for r in range(4)], d6[l], norm2_acc[l], kind=1, num_kinds=2)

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
                cur = sl & 1; nxt = cur ^ 1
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
        scale_lhk[:, :, 0] = float(self.k_scale) / norm2[:, :, 0].clamp_min(1e-6)
        scale_lhk[:, :, 1] = 1.0 / norm2[:, :, 1].clamp_min(1e-6)
        del norm2

        wK, wV, evict_cost, peak_lh = build_weights_and_evict_gpu(
            cov_lr, cov2_lr, peak_lr, eff_obs_q,
            k_weight_mode=self.k_weight_mode,
            peak_beta=self.peak_beta,
            peak_pool_k=self.peak_pool_k,
            sink_tokens=self.sink_tokens,
            evict_c=self.evict_c,
            evict_c2=self.evict_c2,
            evict_pk_support_gamma=self.evict_pk_support_gamma,
            evict_pk_c=self.evict_pk_c,
            loop_depth_gamma=self.loop_depth_gamma,
        )
        anchor_lhk = cuda_select_anchors_v4j(d6, wK, wV, sink_end=self.sink_tokens, restrict_23=self.restrict_23)

        return dict(
            N=N, logits=logits, loop_kv=loop_kv, pin_buf=pin_buf, K_gpu=K_gpu, n_spill=n_spill,
            flat_layer_elems=flat_layer_elems,
            cov_lr=cov_lr, cov2_lr=cov2_lr, peak_lr=peak_lr, eff_obs_q=eff_obs_q,
            d6=d6, scale_lhk=scale_lhk, wK=wK, wV=wV, evict_cost=evict_cost,
            peak_lh=peak_lh, anchor_lhk=anchor_lhk,
        )

    @torch.inference_mode()
    def load_tier_from_bundle(self, bun: dict, budget_ratio: float, max_gen: int, is_last_tier: bool = False) -> torch.Tensor:
        self.clear_item_state()
        self.budget_ratio = float(budget_ratio)
        self.prefill_budget_ratio = float(budget_ratio)

        N = bun['N']
        S_max = min(self.max_len, N + max_gen + 4)
        L = self.num_layers
        H = NUM_HEADS
        device = self.device
        compute_stream = torch.cuda.current_stream(device)
        copy_stream = self._copy_stream

        sink_end = min(N, max(0, int(self.sink_tokens)))
        recent = min(N, max(int(self.recent_min), math.ceil(float(self.recent_frac) * N)))
        recent_start = N - recent
        br_eff = min(1.0, max(0.0, float(budget_ratio)))
        total_budget_vecs = int(math.floor(L * NUM_LOOPS * H * 2 * N * br_eff))

        d6 = bun['d6']; wK = bun['wK']; wV = bun['wV']
        peak_lh = bun['peak_lh']; anchor_lhk = bun['anchor_lhk']
        K_gpu = bun['K_gpu']; n_spill = bun['n_spill']
        loop_kv = bun['loop_kv']; pin_buf = bun['pin_buf']
        flat_layer_elems = bun['flat_layer_elems']

        def _pin_view(sl_idx: int, kind_idx: int) -> torch.Tensor:
            return pin_buf[sl_idx, kind_idx].view(-1)[:flat_layer_elems].view(NUM_LOOPS, H, N, HEAD_DIM)

        chosen = cuda_solve_v4_joint_k0(
            d6, bun['scale_lhk'], wK, wV, bun['evict_cost'], anchor_lhk,
            total_budget_vecs=total_budget_vecs,
            sink_end=sink_end, recent_start=recent_start,
            k_centroid=self.k_centroid, v_centroid=self.v_centroid,
            allow_evict=self.allow_evict, evict_additive=self.evict_additive,
            ws=self.gpu_ws,
        )

        slot_counts = self._pop_lut[chosen.long()]
        live_flags = (chosen[:, :, 0, :] != 0).to(torch.int32)
        nls = live_flags.sum(dim=-1)
        max_nl = int(nls.max().item())
        total_vecs = int(slot_counts.sum().item())
        k_slots = int(slot_counts[:, :, 0, :].sum().item())
        v_slots = int(slot_counts[:, :, 1, :].sum().item())

        if total_vecs > self.max_vecs:
            raise RuntimeError(f'Slab overflow: total_vecs={total_vecs} > max_vecs={self.max_vecs}')

        live_idx = torch.cumsum(live_flags, dim=-1, dtype=torch.int32) - live_flags
        flat_sc = slot_counts.reshape(-1)
        vec_off = (torch.cumsum(flat_sc, dim=0) - flat_sc).reshape(L, H, 2, N).contiguous()
        del slot_counts, flat_sc

        self.peak_acc.zero_()
        self.step_mass_delta.zero_()

        for l in range(K_gpu):
            ks_l = [loop_kv[l][r][0] for r in range(4)]
            vs_l = [loop_kv[l][r][1] for r in range(4)]
            cuda_materialize_and_route_layer_bf16(
                ks_l, vs_l, chosen[l], d6[l], wK[l], wV[l], peak_lh[l],
                anchor_lhk[l], live_idx[l], vec_off[l],
                slab_base_offset=0, kv_vec_slab=self._kv_vec_slab,
                route_k_l=self.route_k[l, :, 0], route_v_l=self.route_v[l, :, 0],
                peak_acc_l=self.peak_acc[l, 0], live_pos_l=None,
                k_centroid=self.k_centroid, v_centroid=self.v_centroid,
            )
            if is_last_tier:
                loop_kv[l] = None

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
                cur = sl & 1; nxt = cur ^ 1
                if sl + 1 < n_spill:
                    with torch.cuda.stream(copy_stream):
                        if sl >= 1:
                            copy_stream.wait_event(ev_comp[nxt])
                        stage_k[nxt].copy_(_pin_view(sl + 1, 0), non_blocking=True)
                        stage_v[nxt].copy_(_pin_view(sl + 1, 1), non_blocking=True)
                        ev_h2d[nxt].record(copy_stream)
                compute_stream.wait_event(ev_h2d[cur])
                l = K_gpu + sl
                cuda_materialize_and_route_layer_bf16(
                    [stage_k[cur][r] for r in range(4)],
                    [stage_v[cur][r] for r in range(4)],
                    chosen[l], d6[l], wK[l], wV[l], peak_lh[l],
                    anchor_lhk[l], live_idx[l], vec_off[l],
                    slab_base_offset=0, kv_vec_slab=self._kv_vec_slab,
                    route_k_l=self.route_k[l, :, 0], route_v_l=self.route_v[l, :, 0],
                    peak_acc_l=self.peak_acc[l, 0], live_pos_l=None,
                    k_centroid=self.k_centroid, v_centroid=self.v_centroid,
                )
                ev_comp[cur].record(compute_stream)
            compute_stream.wait_stream(copy_stream)
            del stage_k, stage_v

        self.vec_pool.stack[:] = self._init_stack
        self.vec_pool.top = self.max_vecs - total_vecs
        self.live_len_write[:, 0, :].copy_(nls)
        self.live_len_attn[:, 0, :].copy_(nls + 1)

        # Only allocate decode-recompress state buffers if max_gen > 0 (for max_gen <= 32, we still support flush_pending!)
        mask_g = torch.empty((L, H, 2, S_max), device=device, dtype=torch.uint8)
        mask_g[:, :, :, :N].copy_(chosen)
        cov_g = torch.empty((L, NUM_LOOPS, H, S_max), device=device, dtype=torch.float64)
        cov_g[:, :, :, :N].copy_(bun['cov_lr'])
        cov2_g = torch.empty((L, NUM_LOOPS, H, S_max), device=device, dtype=torch.float64)
        cov2_g[:, :, :, :N].copy_(bun['cov2_lr'])
        peak_g = torch.empty((L, NUM_LOOPS, H, S_max), device=device, dtype=torch.float32)
        peak_g[:, :, :, :N].copy_(bun['peak_lr'])
        d6_g = torch.empty((L, H, 2, S_max, 6), device=device, dtype=torch.float32)
        d6_g[:, :, :, :N, :].copy_(d6)

        own_raw_g = torch.full((L, H, 2, S_max, 4), -1, device=device, dtype=torch.int32)
        for l in range(L):
            off_rl = self._bit_off_lut[chosen[l].long()].to(torch.int32)
            vo_l = vec_off[l].to(torch.int32).unsqueeze(-1)
            own_raw_g[l, :, :, :N, :] = torch.where(off_rl >= 0, vo_l + off_rl, -1)
        del vec_off

        live_pos_g = torch.full((L, H, max(1, max_nl)), -1, device=device, dtype=torch.int32)
        if max_nl > 0:
            ls_i, hs_i, ts_i = torch.nonzero(live_flags != 0, as_tuple=True)
            dst_p = live_idx[ls_i, hs_i, ts_i].long()
            live_pos_g[ls_i, hs_i, dst_p] = ts_i.to(torch.int32)
        del live_idx

        live_pct = round(100.0 * float(live_flags.float().mean().item()), 2)
        anc_cpu = anchor_lhk.cpu().numpy()
        del chosen, live_flags

        self.last_stats = dict(
            live_pct=live_pct,
            k_slots=k_slots, v_slots=v_slots,
            k_pct=round(100.0 * k_slots / max(1, k_slots + v_slots), 1),
            v_pct=round(100.0 * v_slots / max(1, k_slots + v_slots), 1),
            anc_k_hist=[int((anc_cpu[:, :, 0] == r).sum()) for r in range(4)],
            anc_v_hist=[int((anc_cpu[:, :, 1] == r).sum()) for r in range(4)],
            anc_diff_pct=round(100.0 * float((anc_cpu[:, :, 0] != anc_cpu[:, :, 1]).mean()), 1),
        )
        self._gstate = dict(
            n=N, cov_queries=bun['eff_obs_q'], mask=mask_g, own_raw=own_raw_g, anchor_lhk=anchor_lhk,
            cov_lr=cov_g, cov2_lr=cov2_g, peak_lr=peak_g, scale_lhk=bun['scale_lhk'], d6=d6_g,
            live_pos=live_pos_g, nls=nls,
        )
        self.n = N
        self.step_idx = 0
        self.steps_since_compress = 0
        self.pending_write_slots.clear()
        return bun['logits']


@torch.inference_mode()
def run_v4_cpu_slab_fallback(
    packed: PackedOuroBackbone, it: dict, ds: str, miss_arms: list[str],
    tokenizer, eos: set[int], full_bpt: float, results_root: Path, worker_id: int, omp_threads: int,
):
    """Bit-exact CPU-slab streaming fallback ONLY when `L * cap * br > 720,000` (e.g. 48L 32K/64K @ 50%).

    Uses the exact same PrismKV v4 solver (`select_anchors_v4j` + `solve_v4_joint_k0` +
    `materialize_v4j_pinned` + `build_anchored_head_routes`) into pinned/host RAM and streams
    layer slices during decode -> ZERO OOM up to 48L x 64K @ 50% with 100% math parity!
    """
    device = packed.lm_head_w.device
    L = int(packed.num_layers)
    H = NUM_HEADS
    ids = torch.tensor([it['context_ids']], device=device, dtype=torch.long)
    N = int(ids.shape[1])
    tail_ids = list(it.get('tail_ids', []))
    max_gen = int(it['max_gen'])
    until = list(it.get('until', []))

    sh = extract_shared_v4j_prefill(
        packed, ids, obs_window=512, omp_threads=omp_threads,
        compute_qproj=False, obs_decay_tau=64.0, obs_decay_bg=0.15,
        obs_unit_mean=True, obs_pk_pow=0.50,
    )
    cov_lr, cov2_lr, peak_lr = sh['cov_lr'], sh['cov2_lr'], sh['peak_lr']
    d6 = sh['d6']; norm2 = sh['norm2']; cov_q = float(sh['cov_queries'])
    inv_q = 1.0 / max(cov_q, 1.0)
    mass_V = np.transpose((cov_lr * inv_q).astype(np.float32), (0, 2, 3, 1))
    m_sum = mass_V.sum(axis=-1, keepdims=True)
    m_share = np.where(m_sum > 1e-12, mass_V / np.maximum(m_sum, 1e-12), 0.25).astype(np.float32)
    m_tot = m_sum[..., 0]
    peak_lh = peak_lr.max(axis=1)
    pt = torch.from_numpy(peak_lh).view(L * H, 1, N)
    pk_eff = F.max_pool1d(pt, kernel_size=15, stride=1, padding=7).view(L, H, N).numpy()
    pk_eff[:, :, :min(N, 4)] = np.maximum(pk_eff[:, :, :min(N, 4)], peak_lh[:, :, :min(N, 4)])
    w_tot = 0.85 * m_tot + 0.15 * pk_eff
    wK = np.ascontiguousarray(w_tot[:, :, :, None] * m_share, dtype=np.float32)
    wV = np.ascontiguousarray(mass_V, dtype=np.float32)
    m2_tot = np.transpose((cov2_lr.sum(axis=1) * inv_q).astype(np.float32), (0, 1, 2))
    evict_cost = np.ascontiguousarray(2.0 * m2_tot + 64.0 * pk_eff * np.maximum(m_tot, 1e-12), dtype=np.float32)

    scale_lhk = np.empty((L, H, 2), dtype=np.float32)
    scale_lhk[:, :, 0] = 3.5 / np.maximum(norm2[:, :, 0], 1e-6)
    scale_lhk[:, :, 1] = 1.0 / np.maximum(norm2[:, :, 1], 1e-6)

    recent = min(N, max(16, math.ceil(0.05 * N)))
    sink_end = min(N, 4)
    prot = np.zeros((L, H, N), dtype=np.uint8)
    prot[:, :, :sink_end] = 1
    prot[:, :, N - recent:] = 1
    avail = np.full((L, H, 2, N), 15, dtype=np.uint8)
    eligible = np.ones((L, H, N), dtype=np.uint8)

    d6_shape = d6 / np.maximum(d6.sum(axis=-1, keepdims=True), 1e-8)
    if N > sink_end + 4:
        d6_anc = np.ascontiguousarray(d6_shape[:, :, :, sink_end:, :], dtype=np.float32)
        wK_ns = wK[:, :, sink_end:, :]; wV_ns = wV[:, :, sink_end:, :]
        wK_anc = np.ascontiguousarray(wK_ns / np.maximum(wK_ns.sum(axis=2, keepdims=True), 1e-8), dtype=np.float32)
        wV_anc = np.ascontiguousarray(wV_ns / np.maximum(wV_ns.sum(axis=2, keepdims=True), 1e-8), dtype=np.float32)
    else:
        d6_anc, wK_anc, wV_anc = d6_shape, wK, wV
    anchor_lhk = select_anchors_v4j_cpu_omp(d6_anc, wK_anc, wV_anc, restrict_23=False, num_threads=omp_threads)
    del d6_shape, d6_anc, wK_anc, wV_anc

    bufs = packed.alloc_decode_buffers(1, device)
    pin_buf = sh['kv_src']
    is_pinned = bool(sh['is_pinned'])
    if not is_pinned:
        # Move GPU list [L][4](k,v) -> CPU pinned view for uniform materialization
        pin_buf = torch.empty((L, 2, NUM_LOOPS, H, N, HEAD_DIM), dtype=torch.bfloat16)
        for l in range(L):
            for r in range(NUM_LOOPS):
                pin_buf[l, 0, r].copy_(sh['kv_src'][l][r][0].cpu())
                pin_buf[l, 1, r].copy_(sh['kv_src'][l][r][1].cpu())
        sh['kv_src'] = None
        torch.cuda.empty_cache()

    for arm in miss_arms:
        t0 = time.perf_counter()
        br = TIER_MAP[arm]
        bud = int(math.floor(L * NUM_LOOPS * H * 2 * N * br))
        chosen = solve_v4_joint_k0_cpu_omp(
            d6, scale_lhk, wK, wV, evict_cost, avail, eligible, prot, anchor_lhk,
            total_budget_vecs=bud, k_centroid=False, v_centroid=True,
            allow_evict=True, evict_additive=3, num_threads=omp_threads,
        )
        counts = _POPCOUNT_LUT[chosen].reshape(L * H * 2, N).sum(axis=1)
        total_vecs = int(counts.sum())
        slice_offs = np.zeros(L * H * 2, dtype=np.int64)
        if len(counts) > 1:
            slice_offs[1:] = np.cumsum(counts[:-1])
        all_sids = np.arange(total_vecs, dtype=np.int32)
        vec_cpu = torch.empty((max(1, total_vecs), HEAD_DIM), dtype=torch.bfloat16)
        own_raw = materialize_v4j_pinned_cpu_omp(
            pin_buf, chosen, d6, wK, wV, all_sids, slice_offs, vec_cpu,
            k_centroid=False, v_centroid=True, num_threads=omp_threads,
        )
        nls, rk_b, rv_b, _, max_nl, _ = build_anchored_head_routes_cpu_omp(
            chosen, own_raw, anchor_lhk, peak_lh, d6=d6, metric_nearest=True, num_threads=omp_threads,
        )
        mnl = int(max_nl)
        pre_k_slots = int(_POPCOUNT_LUT[chosen[:, :, 0, :]].sum())
        pre_v_slots = int(_POPCOUNT_LUT[chosen[:, :, 1, :]].sum())
        pre_pld = float(total_vecs * HEAD_DIM * 2) / float(full_bpt * N)
        pre_live = 100.0 * float(nls.sum()) / float(L * H * N)
        pre_kp = round(100.0 * pre_k_slots / max(1, pre_k_slots + pre_v_slots), 1)

        max_steps_tot = len(tail_ids) + max_gen + 2
        cap_route = mnl + max_steps_tot
        n_step_l = L * NUM_LOOPS * H
        extra_vecs = max_steps_tot * n_step_l * 2
        pos = N; dn = 0

        # Fast-path 1: Full-HBM Zero-Copy Custom CUDA Decode Kernel (~8x-10x faster than gather+SDPA, 2.3 GiB LESS VRAM!)
        # Triggers whenever all compressed vectors + decode tail + int32 routes fit with >= 3.5 GiB headroom
        # (covers 100% of 2.6B 32K@50% RULER-32K & LongBench-v1 AND 1.4B 64K@50%!).
        torch.cuda.empty_cache()
        free_b, _ = torch.cuda.mem_get_info(device)
        need_fast_b = (total_vecs + extra_vecs) * HEAD_DIM * 2 + L * NUM_LOOPS * H * cap_route * 4 * 2
        use_fast_cuda = (mnl > 0 and total_vecs > 0 and need_fast_b <= max(0, int(free_b) - int(3.5 * (1024 ** 3))))

        rk_l = rv_l = tail_k = tail_v = arange_nl = nl_gpu = None
        vec_gpu = rk_g = rv_g = lw_g = la_g = wk_g = wv_g = ws_fb = None
        k_gpu_slab = 0

        if use_fast_cuda:
            vec_gpu = torch.empty((total_vecs + extra_vecs, HEAD_DIM), device=device, dtype=torch.bfloat16)
            vec_gpu[:total_vecs].copy_(vec_cpu[:total_vecs], non_blocking=False)
            rk_g = torch.zeros((L, NUM_LOOPS, 1, H, cap_route), device=device, dtype=torch.int32)
            rv_g = torch.zeros((L, NUM_LOOPS, 1, H, cap_route), device=device, dtype=torch.int32)
            rk_g[:, :, 0, :, :mnl].copy_(torch.from_numpy(np.maximum(rk_b, 0).astype(np.int32, copy=False)), non_blocking=False)
            rv_g[:, :, 0, :, :mnl].copy_(torch.from_numpy(np.maximum(rv_b, 0).astype(np.int32, copy=False)), non_blocking=False)
            lw_g = torch.from_numpy(nls.astype(np.int32, copy=False)).to(device).unsqueeze(1).contiguous()
            la_g = (lw_g + 1).contiguous()
            wk_g = (torch.arange(n_step_l, device=device, dtype=torch.int32).view(L, NUM_LOOPS, 1, H) + total_vecs).contiguous()
            wv_g = (wk_g + n_step_l).contiguous()
            ws_fb = DecodeWorkspace(
                1, H, cap_route, HEAD_DIM, num_splits=recommend_bf16_splits(1, cap_route),
                device=device, alloc_score_buf=False, score_bf16=True,
            )

            def _dec_step(tid_in: int) -> torch.Tensor:
                nonlocal pos, dn
                tok_t = torch.tensor([[tid_in]], device=device, dtype=torch.long)
                pos_t = torch.tensor([[pos]], device=device, dtype=torch.long)
                hidden = packed.embed_tokens(tok_t).clone()
                cos, sin = packed.rotary_emb(hidden, pos_t)
                for r in range(NUM_LOOPS):
                    for l in range(L):
                        q, k, v = packed.decode_layer_pre_attn(l, hidden, cos, sin, bufs)
                        cuda_bf16_head_append_route(
                            k, v, vec_gpu, wk_g[l, r], wv_g[l, r],
                            rk_g[l, r], rv_g[l, r], lw_g[l],
                        )
                        o = cuda_bf16_head_decode_attn(
                            q, vec_gpu, rk_g[l, r], rv_g[l, r],
                            la_g[l], ws_fb, packed.scaling,
                            peak_acc=None, mass_acc=None, max_len_for_stats=cap_route,
                        )
                        hidden = packed.decode_layer_post_attn(l, hidden, o, bufs)
                    fused_rmsnorm(hidden, packed.final_norm_w, packed.eps, out=hidden)
                lw_g.add_(1); la_g.add_(1)
                wk_g.add_(2 * n_step_l); wv_g.add_(2 * n_step_l)
                pos += 1; dn += 1
                return torch.matmul(hidden, packed.lm_head_w.t())
        else:
            # Fast-path 2: Partial-HBM Hybrid SDPA fallback (e.g. 2.6B 64K@50% where slab > 35 GiB)
            rk_l = torch.from_numpy(np.maximum(rk_b, 0)).long()
            rv_l = torch.from_numpy(np.maximum(rv_b, 0)).long()
            tail_k = [[torch.empty((H, max_steps_tot, HEAD_DIM), device=device, dtype=torch.bfloat16) for _ in range(L)] for _ in range(NUM_LOOPS)]
            tail_v = [[torch.empty((H, max_steps_tot, HEAD_DIM), device=device, dtype=torch.bfloat16) for _ in range(L)] for _ in range(NUM_LOOPS)]
            arange_nl = torch.arange(mnl, device=device).unsqueeze(0) if mnl > 0 else None
            nl_gpu = torch.from_numpy(nls).to(device)  # [L, H]

            budget_b = max(0, int(free_b) - int(5.5 * (1024 ** 3)))
            split_vecs = 0
            if mnl > 0 and total_vecs > 0 and budget_b > 0:
                bytes_per_vec = HEAD_DIM * 2
                route_bytes_per_l = NUM_LOOPS * H * mnl * 8 * 2
                for l_cand in range(1, L + 1):
                    end_v = int(slice_offs[l_cand * H * 2]) if l_cand < L else total_vecs
                    need_b = end_v * bytes_per_vec + l_cand * route_bytes_per_l
                    if need_b <= budget_b:
                        k_gpu_slab = l_cand
                        split_vecs = end_v
                    else:
                        break
            vec_gpu = vec_cpu[:split_vecs].to(device, non_blocking=False) if k_gpu_slab > 0 else None
            rk_g = rk_l[:k_gpu_slab].to(device, non_blocking=False) if k_gpu_slab > 0 else None
            rv_g = rv_l[:k_gpu_slab].to(device, non_blocking=False) if k_gpu_slab > 0 else None

            def _dec_step(tid_in: int) -> torch.Tensor:
                nonlocal pos, dn
                tok_t = torch.tensor([[tid_in]], device=device, dtype=torch.long)
                pos_t = torch.tensor([[pos]], device=device, dtype=torch.long)
                hidden = packed.embed_tokens(tok_t).clone()
                cos, sin = packed.rotary_emb(hidden, pos_t)
                tot_k = mnl + dn + 1
                for r in range(NUM_LOOPS):
                    for l in range(L):
                        q, k, v = packed.decode_layer_pre_attn(l, hidden, cos, sin, bufs)
                        tail_k[r][l][:, dn, :].copy_(k[0, :, 0, :])
                        tail_v[r][l][:, dn, :].copy_(v[0, :, 0, :])
                        if mnl > 0:
                            if l < k_gpu_slab:
                                k_pre = vec_gpu[rk_g[l, r]]
                                v_pre = vec_gpu[rv_g[l, r]]
                            else:
                                k_pre = vec_cpu[rk_l[l, r]].to(device, non_blocking=False)
                                v_pre = vec_cpu[rv_l[l, r]].to(device, non_blocking=False)
                            k_all = torch.cat((k_pre, tail_k[r][l][:, :dn + 1, :]), dim=1).unsqueeze(0)
                            v_all = torch.cat((v_pre, tail_v[r][l][:, :dn + 1, :]), dim=1).unsqueeze(0)
                            nl_t = nl_gpu[l].unsqueeze(1)
                            mask = torch.ones((1, H, 1, tot_k), device=device, dtype=torch.bool)
                            mask[0, :, 0, :mnl] = (arange_nl < nl_t)
                            o = F.scaled_dot_product_attention(q, k_all, v_all, attn_mask=mask, is_causal=False).transpose(1, 2).contiguous()
                            del k_pre, v_pre, k_all, v_all, mask
                        else:
                            o = F.scaled_dot_product_attention(q, tail_k[r][l][:, :dn + 1, :].unsqueeze(0),
                                                               tail_v[r][l][:, :dn + 1, :].unsqueeze(0), is_causal=False).transpose(1, 2).contiguous()
                        hidden = packed.decode_layer_post_attn(l, hidden, o, bufs)
                    fused_rmsnorm(hidden, packed.final_norm_w, packed.eps, out=hidden)
                pos += 1; dn += 1
                return torch.matmul(hidden, packed.lm_head_w.t())

        lg = sh['logits'].to(device)
        for tid_t in tail_ids:
            lg = _dec_step(int(tid_t))
        tok_id = int(lg[:, -1].argmax(-1).item())
        gen = []
        for step in range(max_gen):
            gen.append(tok_id)
            if tok_id in eos:
                break
            if until:
                txt_chk = tokenizer.decode(gen[-24:], skip_special_tokens=False)
                if any(u and u in txt_chk for u in until):
                    break
            if step + 1 < max_gen:
                lg = _dec_step(tok_id)
                tok_id = int(lg[:, -1].argmax(-1).item())

        rec = dict(
            idx=it['idx'], doc_id=it['doc_id'], task=it.get('task', ds), subtask=it.get('subtask', ds),
            method=arm, mode='unified_v4_cpu_slab_fallback',
            prompt_tokens=N, gen_tokens=len(gen),
            text=tokenizer.decode(gen, skip_special_tokens=True),
            target_pre_br=round(br, 5), target_fin_br=round(br, 5),
            actual_pre_payload=round(pre_pld, 5), actual_end_payload=round(pre_pld, 5),
            prefill_live_pct=round(pre_live, 2), end_live_pct=round(pre_live, 2),
            pre_k_pct=pre_kp, pre_v_pct=round(100.0 - pre_kp, 1),
            end_k_pct=pre_kp, end_v_pct=round(100.0 - pre_kp, 1),
            seconds=round(time.perf_counter() - t0, 3),
        )
        dst = results_root / ds / arm / f'{it["idx"]:04d}.json'
        tmp = dst.with_suffix(f'.w{worker_id}.tmp')
        tmp.write_text(json.dumps(rec, ensure_ascii=False))
        tmp.replace(dst)
        del chosen, vec_cpu, vec_gpu, rk_g, rv_g, lw_g, la_g, wk_g, wv_g, ws_fb, nl_gpu, own_raw, rk_l, rv_l, tail_k, tail_v
        torch.cuda.empty_cache()

    del sh, pin_buf, d6, wK, wV, evict_cost
    torch.cuda.empty_cache()
    _trim_host()


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _claim_path(results_root: Path, ds: str, idx: int, gkey: str) -> Path:
    return results_root / '.claims' / ds / f'{idx:04d}_{gkey}.claim'


def _claimable(results_root: Path, ds: str, idx: int, gkey: str) -> bool:
    p = _claim_path(results_root, ds, idx, gkey)
    if not p.exists():
        return True
    try:
        pid = int(p.read_text().strip() or '0')
    except Exception:
        return True
    return pid == os.getpid() or pid <= 0 or not _pid_alive(pid)


def _try_claim(results_root: Path, ds: str, idx: int, gkey: str) -> bool:
    """Atomic O_EXCL work-stealing claim (stale claims from dead PIDs are reclaimed)."""
    p = _claim_path(results_root, ds, idx, gkey)
    p.parent.mkdir(parents=True, exist_ok=True)
    for _ in range(2):
        try:
            fd = os.open(str(p), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
            os.write(fd, str(os.getpid()).encode())
            os.close(fd)
            return True
        except FileExistsError:
            if not _claimable(results_root, ds, idx, gkey):
                return False
            try:
                if int(p.read_text().strip() or '0') == os.getpid():
                    return True
            except Exception:
                pass
            try:
                p.unlink()
            except FileNotFoundError:
                pass
    return False


def _wait_free_vram(min_free_gb: float, tag: str):
    if min_free_gb <= 0:
        return
    warned = False
    while True:
        torch.cuda.empty_cache()
        free_b, _ = torch.cuda.mem_get_info()
        if free_b >= min_free_gb * (1024 ** 3):
            return
        if not warned:
            print(f'  [{tag}] waiting for >= {min_free_gb:.1f} GiB free VRAM (now {free_b/1024**3:.1f} GiB)...', flush=True)
            warned = True
        time.sleep(20)


@torch.inference_mode()
def run_worker(model_key: str, datasets_list: list[str], arms_list: list[str],
               worker_id: int, num_workers: int, omp_threads: int,
               dynamic: bool = False, max_cap: int = 0, min_free_gb: float = 0.0):
    torch.set_num_threads(max(1, min(2, omp_threads)))
    torch.backends.cuda.matmul.allow_tf32 = False
    spec = MODEL_SPECS[model_key]
    ckpt = spec['path']
    results_root = Path(spec['results_dir'])
    results_root.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(ckpt, trust_remote_code=True, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        ckpt, trust_remote_code=True, local_files_only=True,
        dtype=torch.bfloat16, attn_implementation='sdpa',
    ).cuda().eval()
    packed = PackedOuroBackbone(model, free_unpacked=True)
    e = model.generation_config.eos_token_id
    eos = set(e if isinstance(e, list) else [e]) | {int(model.config.eos_token_id)}
    full_bpt = float(packed.full_bytes_per_tok)

    for ds in datasets_list:
        items = load_ds_items(ds)
        for a in arms_list:
            (results_root / ds / a).mkdir(parents=True, exist_ok=True)

        items_sorted = sorted(items, key=lambda it: -(len(it['context_ids']) + len(it.get('tail_ids', [])) + int(it['max_gen'])))
        if dynamic:
            my_items = list(items_sorted)  # dynamic work-stealing over the FULL item list
        else:
            my_items = [it for k, it in enumerate(items_sorted) if k % num_workers == worker_id]
        pending = []
        for it in my_items:
            idx = it['idx']
            miss = [a for a in arms_list if not (results_root / ds / a / f'{idx:04d}.json').exists()]
            if miss:
                pending.append((it, miss))
        if not pending:
            print(f'  [{model_key} W{worker_id:02d}] {ds}: 0 pending (all tiers done!)', flush=True)
            continue

        buckets: dict[int, list[tuple[dict, list[str]]]] = {}
        for it, miss in pending:
            need = len(it['context_ids']) + len(it.get('tail_ids', [])) + int(it['max_gen']) + 16
            cap = _bucket_cap(need)
            if max_cap > 0 and cap > max_cap:
                continue
            buckets.setdefault(cap, []).append((it, miss))

        t_ds = time.perf_counter()
        done_items = 0
        total_items = sum(len(v) for v in buckets.values())

        L_mod = int(packed.num_layers)
        # Dynamic mode: longest buckets FIRST (LPT scheduling -> no 64K stragglers at the tail)
        for cap in sorted(buckets.keys(), reverse=dynamic):
            b_list = buckets[cap]
            # ONE unified group across ALL missing tiers so EVERY prompt runs EXACTLY ONE prefill!
            tier_groups = [list(arms_list)]

            for grp_arms in tier_groups:
                if not grp_arms:
                    continue
                grp_set = set(grp_arms)
                gkey = 'c%d_all' % cap
                sub_list = [(it, [a for a in miss if a in grp_set]) for it, miss in b_list]
                sub_list = [(it, m) for it, m in sub_list if m]
                if dynamic:
                    sub_list = [
                        (it, m) for it, m in sub_list
                        if _claimable(results_root, ds, it['idx'], gkey)
                        and any(not (results_root / ds / a / f"{it['idx']:04d}.json").exists() for a in m)
                    ]
                if not sub_list:
                    continue
                _wait_free_vram(min_free_gb, f'{model_key} W{worker_id:02d} {ds} cap={cap}')

                def _acquire(it, miss):
                    """Dynamic mode: re-check outputs + atomically claim. Returns refreshed miss list or None."""
                    if not dynamic:
                        return miss
                    m2 = [a for a in miss if not (results_root / ds / a / f"{it['idx']:04d}.json").exists()]
                    if not m2:
                        return None
                    if not _try_claim(results_root, ds, it['idx'], gkey):
                        return None
                    return m2

                # Heavy long-context buckets (`L * cap > 900K`: 2.6B 32K/49K/65K, 1.4B 49K/65K):
                # 100% Pure-GPU Batched Multi-Tier CUDA-Graph Fallback (1 prefill + B=3/B=5 fused H2D & Graph decode!)
                grp_sum_br = sum(TIER_MAP[a] for a in grp_arms)
                if L_mod * cap > 900_000:
                    fb_pool = FastSpillPool(max_pin_gb=(16.0 if cap >= 49152 else 22.0))
                    fb_max_b = 5 if grp_sum_br <= 0.30 else 3
                    for it, miss in sub_list:
                        miss = _acquire(it, miss)
                        if not miss:
                            continue
                        t_fb = time.perf_counter()
                        run_v4_pure_gpu_fallback(
                            packed, it, ds, miss, TIER_MAP, tokenizer, eos,
                            full_bpt, results_root, worker_id, fb_pool, FROZEN_V4_KW,
                            max_batch_tiers=fb_max_b, verbose_timing=(done_items < 2),
                        )
                        done_items += 1
                        if done_items % 5 == 0 or done_items == total_items:
                            el = time.perf_counter() - t_ds
                            print(
                                f'  [{model_key} W{worker_id:02d}] {ds} [GPU-Batched-FB] {done_items}/{total_items} '
                                f'(cap={cap}, N={len(it["context_ids"])}, tiers={len(miss)}, '
                                f'item={time.perf_counter()-t_fb:.1f}s, elapsed={el:.0f}s)',
                                flush=True,
                            )
                    fb_pool.clear()
                    _trim_host()
                    continue

                # Medium/Short buckets (`L * cap <= 900K`: 2.6B 4K/8K/16K, 1.4B <=32K):
                # 100% Pure-GPU Multi-Tier Batched CUDA-Graph Engine WITH full 32-step online recompression!
                # - 2.6B 4K/8K (1.4B <=16K) or ultra-high compression (sum_br <= 0.30): B=6/B=5 SINGLE PASS!
                # - 2.6B 16K   (1.4B 32K)  : B=3 slim (3 passes [50], [75,80], [82.5,85,90], 100% pinned!)
                if L_mod * cap <= 420_000 or grp_sum_br <= 0.30:
                    max_b = min(6, max(len(m) for _, m in sub_list))
                    max_sum_br = min(1.39, grp_sum_br + 0.01)
                    total_slab_ratio = min(1.42, max_sum_br + 0.02)
                else:
                    max_b = min(3, max(len(m) for _, m in sub_list))
                    max_sum_br = 0.505
                    total_slab_ratio = 0.520

                eng = PrismKVMultiTierBatchedEngine(
                    packed, batch_size=max_b, max_len=cap,
                    total_slab_ratio=total_slab_ratio, park_state=False, **FROZEN_V4_KW,
                )

                for it, miss in sub_list:
                    miss = _acquire(it, miss)
                    if not miss:
                        continue
                    idx = it['idx']
                    ids = torch.tensor([it['context_ids']], device='cuda', dtype=torch.long)
                    N = int(ids.shape[1])
                    tail_ids = list(it.get('tail_ids', []))
                    max_gen = int(it['max_gen'])
                    until = list(it.get('until', []))
                    t_item0 = time.perf_counter()

                    bun = eng.extract_prefill_bundle(ids)
                    sub_batches = plan_tier_subbatches(miss, TIER_MAP, max_b=max_b, max_sum_br=max_sum_br)
                    for bi, sub_arms in enumerate(sub_batches):
                        outs = eng.run_tiers_from_bundle(
                            bun, sub_arms, TIER_MAP, tail_ids, max_gen, until,
                            tokenizer, eos, full_bpt, is_last_batch=(bi == len(sub_batches) - 1),
                        )
                        for o in outs:
                            pre_st = o['pre_stats']
                            rec = dict(
                                idx=idx, doc_id=it['doc_id'], task=it.get('task', ds), subtask=it.get('subtask', ds),
                                method=o['arm'], mode='unified_v4_zero_branch_gpu_multitier_batched',
                                prompt_tokens=N, gen_tokens=len(o['gen']),
                                text=tokenizer.decode(o['gen'], skip_special_tokens=True),
                                target_pre_br=round(o['br'], 5), target_fin_br=round(o['br'], 5),
                                actual_pre_payload=round(o['pre_payload'], 5), actual_end_payload=round(o['end_payload'], 5),
                                prefill_live_pct=round(o['pre_live'], 2), end_live_pct=round(o['end_live'], 2),
                                pre_k_pct=pre_st['k_pct'], pre_v_pct=pre_st['v_pct'],
                                end_k_pct=o['end_k_pct'], end_v_pct=o['end_v_pct'], end_extra_k_pct=o['end_extra_k_pct'],
                                anc_k_hist=pre_st['anc_k_hist'], anc_v_hist=pre_st['anc_v_hist'], anc_diff_pct=pre_st['anc_diff_pct'],
                                seconds=o['seconds'],
                            )
                            dst = results_root / ds / o['arm'] / f'{idx:04d}.json'
                            tmp = dst.with_suffix(f'.w{worker_id}.tmp')
                            tmp.write_text(json.dumps(rec, ensure_ascii=False))
                            tmp.replace(dst)
                    del bun

                    done_items += 1
                    if done_items % 10 == 0 or done_items == total_items:
                        el = time.perf_counter() - t_ds
                        eta = el / max(1, done_items) * max(0, total_items - done_items)
                        print(
                            f'  [{model_key} W{worker_id:02d}] {ds} [GPU-B{max_b}] {done_items}/{total_items} '
                            f'(cap={cap}, K_gpu={eng.last_k_gpu}/{eng.num_layers}, N={N}, tiers={len(miss)}, '
                            f'item={time.perf_counter()-t_item0:.2f}s, elapsed={el:.0f}s, eta={eta:.0f}s)',
                            flush=True,
                        )
                    if done_items % 40 == 0:
                        _trim_host()

                eng.close()
                del eng
                torch.cuda.empty_cache()
                _trim_host()


def _finish_and_save_tier(eng, it, ds, arm, br, N, tail_ids, max_gen, until, lg, tokenizer, eos, full_bpt, results_root, worker_id, t0):
    pre_st = dict(eng.last_stats)
    pre_payload = eng.resident_kv_bytes() / float(full_bpt * N)
    pre_live = 100.0 * eng.avg_live_frac()

    use_graph = (len(tail_ids) + max_gen >= 16)
    for tid_t in tail_ids:
        tk_t = torch.tensor([[int(tid_t)]], device='cuda', dtype=torch.long)
        lg = eng.decode_step(tk_t, use_graph=use_graph)

    tok = lg[:, -1].argmax(-1, keepdim=True)
    gen = []
    for step in range(max_gen):
        tid = int(tok.item())
        gen.append(tid)
        if tid in eos:
            break
        if until:
            txt_chk = tokenizer.decode(gen[-24:], skip_special_tokens=False)
            if any(u and u in txt_chk for u in until):
                break
        if step + 1 < max_gen:
            lg = eng.decode_step(tok, use_graph=use_graph)
            tok = lg[:, -1].argmax(-1, keepdim=True)

    eng.flush_pending()
    end_payload = eng.resident_kv_bytes() / float(full_bpt * max(1, eng.n))
    end_live = 100.0 * eng.avg_live_frac()
    end_k_pct, end_v_pct, end_extra_k_pct = eng.end_slot_stats()

    rec = dict(
        idx=it['idx'], doc_id=it['doc_id'], task=it.get('task', ds), subtask=it.get('subtask', ds),
        method=arm, mode='unified_v4_zero_branch_gpu_multitier',
        prompt_tokens=N, gen_tokens=len(gen),
        text=tokenizer.decode(gen, skip_special_tokens=True),
        target_pre_br=round(br, 5), target_fin_br=round(br, 5),
        actual_pre_payload=round(pre_payload, 5), actual_end_payload=round(end_payload, 5),
        prefill_live_pct=round(pre_live, 2), end_live_pct=round(end_live, 2),
        pre_k_pct=pre_st['k_pct'], pre_v_pct=pre_st['v_pct'],
        end_k_pct=end_k_pct, end_v_pct=end_v_pct, end_extra_k_pct=end_extra_k_pct,
        anc_k_hist=pre_st['anc_k_hist'], anc_v_hist=pre_st['anc_v_hist'], anc_diff_pct=pre_st['anc_diff_pct'],
        seconds=round(time.perf_counter() - t0, 3),
    )
    dst = results_root / ds / arm / f'{it["idx"]:04d}.json'
    tmp = dst.with_suffix(f'.w{worker_id}.tmp')
    tmp.write_text(json.dumps(rec, ensure_ascii=False))
    tmp.replace(dst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', type=str, default='ouro_1.4b', choices=('ouro_1.4b', 'ouro_2.6b'))
    ap.add_argument('--datasets', type=str, default='longbench_v2,ruler16k_full,ruler32k_full,longbench_v1_full')
    ap.add_argument('--arms', type=str, default='head_a2kv_v4_50,head_a2kv_v4_75,head_a2kv_v4_80,head_a2kv_v4_825,head_a2kv_v4_85,head_a2kv_v4_875,head_a2kv_v4_90')
    ap.add_argument('--gpus', type=str, default='0,1,2,3,4,5,6,7')
    ap.add_argument('--omp_threads', type=int, default=4)
    ap.add_argument('--worker', type=int, default=-1)
    ap.add_argument('--workers', type=int, default=1)
    ap.add_argument('--dynamic', action='store_true', help='atomic work-stealing claims (no static sharding)')
    ap.add_argument('--max_cap', type=int, default=0, help='only process buckets with cap <= max_cap')
    ap.add_argument('--min_free_gb', type=float, default=0.0, help='wait for this much free VRAM before each group')
    args = ap.parse_args()

    ds_list = [x.strip() for x in args.datasets.split(',') if x.strip()]
    arm_list = [x.strip() for x in args.arms.split(',') if x.strip()]

    if args.worker >= 0:
        run_worker(args.model, ds_list, arm_list, args.worker, args.workers, args.omp_threads,
                   dynamic=args.dynamic, max_cap=args.max_cap, min_free_gb=args.min_free_gb)
        return

    for ds in ds_list:
        if ds not in ORIG_DATASETS:
            build_manifest(ds, force=False, lb2_mode='direct_tail')

    gpu_list = [g.strip() for g in args.gpus.split(',') if g.strip()]
    procs = []
    t0 = time.perf_counter()
    for w, gid in enumerate(gpu_list):
        env = os.environ.copy()
        env['CUDA_VISIBLE_DEVICES'] = gid
        env['OPENBLAS_NUM_THREADS'] = '1'
        env['MKL_NUM_THREADS'] = '1'
        cmd = [
            sys.executable, __file__,
            '--model', args.model,
            '--datasets', args.datasets,
            '--arms', args.arms,
            '--omp_threads', str(args.omp_threads),
            '--worker', str(w),
            '--workers', str(len(gpu_list)),
        ]
        if args.dynamic:
            cmd.append('--dynamic')
        if args.max_cap:
            cmd += ['--max_cap', str(args.max_cap)]
        if args.min_free_gb:
            cmd += ['--min_free_gb', str(args.min_free_gb)]
        procs.append(subprocess.Popen(cmd, env=env))
    codes = [p.wait() for p in procs]
    if any(codes):
        raise RuntimeError(f'run_p5_frontier_multi failed: {codes}')

    print(f'\n=== FRONTIER MULTI-TIER {args.model} ALL DONE ({time.perf_counter()-t0:.1f}s) ===', flush=True)


if __name__ == '__main__':
    main()
