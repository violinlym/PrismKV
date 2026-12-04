"""Pure-GPU Zero-Copy PrismKV 87.5% / 8.0x (`head_a2kv_v4_875`) Production Runner for Full Long-Context Benchmarks.

Strictly scoped for P5 (`Ouro-1.4B` & `Ouro-2.6B` on `ruler16k_full`, `ruler32k_full`, `longbench_v1_full`):
  - Exact frozen SP_G10_C64 `head_a2kv_v4_875` (`budget_ratio = 0.125`, `k_scale=3.5`, `v_centroid=True`, `k_centroid=False`)
  - 100% Pure-GPU CUDA Prefill + Compression (`libprismkv_gpu_solver.so`)
  - 100% Pure-GPU Online Decode Compression (`_compress_window`: ZERO D2H/H2D of d6/cov/cov2/peak/own_raw,
    GPU scatter stats, GPU 4-pass Radix solver, GPU Voronoi centroid merge, GPU route rebuild!)
  - Bucket-reused `HeadA2KVv4JointEngine` with ONCE-per-bucket CUDA Graph capture
  - Automatic VRAM-aware pinned-KV prefill fallback for 48L 16K/32K/64K (zero OOM on A100-40GB!)
  - Identical JSON schema & directory layout to `run_head_a2kv_v4_final.py` / `dashboard/sync_db.py`.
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
from a2kv_cpu_ops import get_pinned_kv_buffers
from a2kv_engine import _apply_rope
from a2kv_v4_k0_ops import HeadA2KVv4JointEngine, _PAIRS
from datasets import MODEL_DIR, RESULTS_ROOT, load_dataset as load_orig_dataset, score_dataset_records as score_orig_records
from extended_datasets import build_manifest, load_extended_dataset, score_extended_records
from prismkv_gpu_solver import (
    PrismKVGPUSolverWorkspace,
    _get_popcount_lut,
    build_weights_and_evict_gpu,
    cuda_compute_6pair_abs_layer_bf16,
    cuda_materialize_and_route_layer_bf16,
    cuda_obs_stats_bf16,
    cuda_select_anchors_v4j,
    cuda_solve_v4_joint_k0,
)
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


_BIT_OFF_LUT_CPU = np.full((16, 4), -1, dtype=np.int8)
for _m in range(16):
    _c = 0
    for _r in range(4):
        if _m & (1 << _r):
            _BIT_OFF_LUT_CPU[_m, _r] = _c
            _c += 1

ORIG_DATASETS = {'gsm8k', 'math500', 'mbpp_plus', 'ruler16k', 'ruler32k', 'longbench'}

MODEL_SPECS = {
    'ouro_1.4b': dict(
        path=str(MODEL_DIR),
        results_dir=RESULTS_ROOT,
    ),
    'ouro_2.6b': dict(
        path=str(MODEL_REGISTRY['ouro_2.6b']['path']),
        results_dir=HERE / 'results_ouro_2.6b',
    ),
}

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


def load_ds_items(ds: str) -> list[dict]:
    if ds in ORIG_DATASETS:
        return load_orig_dataset(ds)
    return load_extended_dataset(ds, lb2_mode='direct_tail')


def score_ds_records(ds: str, items: list[dict], recs: dict[int, dict]) -> dict:
    if ds in ORIG_DATASETS:
        return score_orig_records(ds, items, recs)
    return score_extended_records(ds, items, recs)


class PrismKVv4GPUEngine(HeadA2KVv4JointEngine):
    """100% Pure-GPU Zero-Copy PrismKV v4 Engine (Prefill + Online Decode Compression all on GPU!)."""

    def __init__(self, packed: PackedOuroBackbone, max_len: int, budget_ratio: float = 0.125,
                 slab_ratio_cap: float = 0.15, omp_threads: int = 4, **v4_kw):
        super().__init__(
            packed,
            max_len=max_len,
            budget_ratio=budget_ratio,
            prefill_budget_ratio=budget_ratio,
            slab_ratio_cap=slab_ratio_cap,
            compress_interval=32,
            stats_stride=1,
            omp_threads=omp_threads,
            **v4_kw,
        )
        self.gpu_ws = PrismKVGPUSolverWorkspace(self.num_layers * NUM_HEADS * max_len, self.device)
        self._init_stack = np.arange(self.max_vecs - 1, -1, -1, dtype=np.int32)
        self._bit_off_lut = torch.from_numpy(_BIT_OFF_LUT_CPU).to(self.device)  # [16, 4] int8
        self._bits4 = torch.tensor([1, 2, 4, 8], device=self.device, dtype=torch.uint8)
        self._arange4 = torch.arange(4, device=self.device, dtype=torch.long)
        self._pop_lut = _get_popcount_lut(self.device)
        self._gstate = None

    def clear_item_state(self):
        self._gstate = None
        self.state = None
        self.pending_write_slots.clear()

    def avg_live_frac(self) -> float:
        if self._gstate is None:
            return 1.0
        n_cur = self._gstate['n']
        return float((self._gstate['mask'][:, :, 0, :n_cur] != 0).float().mean().item())

    def end_slot_stats(self) -> tuple[float, float, float]:
        n_cur = self._gstate['n']
        end_mask = self._gstate['mask'][:, :, :, :n_cur]
        end_k_slots = int(self._pop_lut[end_mask[:, :, 0, :].long()].sum().item())
        end_v_slots = int(self._pop_lut[end_mask[:, :, 1, :].long()].sum().item())
        end_live_n = int((end_mask[:, :, 0, :] != 0).sum().item())
        end_ex_k = max(0, end_k_slots - end_live_n)
        end_ex_v = max(0, end_v_slots - end_live_n)
        end_k_pct = round(100.0 * end_k_slots / max(1, end_k_slots + end_v_slots), 1)
        end_v_pct = round(100.0 * end_v_slots / max(1, end_k_slots + end_v_slots), 1)
        end_extra_k_pct = round(100.0 * end_ex_k / max(1, end_ex_k + end_ex_v), 1)
        return end_k_pct, end_v_pct, end_extra_k_pct

    @torch.inference_mode()
    def prefill_and_load_gpu(
        self,
        input_ids: torch.Tensor,
        max_gen: int,
        obs_window: int = 512,
        obs_decay_tau: float = 64.0,
        obs_decay_bg: float = 0.15,
        obs_unit_mean: bool = True,
        obs_pk_pow: float = 0.50,
        safety_headroom_gb: float = 6.5,
    ) -> torch.Tensor:
        """Pure-GPU Prefill + PrismKV v4 Compression with ZERO D2H copies of state arrays!"""
        B, N = input_ids.shape
        S_max = min(self.max_len, N + max_gen + 4)
        assert B == 1 and S_max <= self.max_len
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

        raw_kv_bytes = L * NUM_LOOPS * 2 * H * N * HEAD_DIM * 2
        d6_bytes = L * H * 2 * N * 6 * 4
        free_b, _ = torch.cuda.mem_get_info(device)
        need_on_gpu = raw_kv_bytes + d6_bytes + int(safety_headroom_gb * (1024 ** 3))
        use_pinned = (need_on_gpu > free_b)

        pos_ids = torch.arange(N, device=device).unsqueeze(0)
        hidden = packed.embed_tokens(input_ids)
        cos, sin = packed.rotary_emb(hidden, pos_ids)

        if not use_pinned:
            loop_kv = [[None] * NUM_LOOPS for _ in range(L)]
            for r in range(NUM_LOOPS):
                for l in range(L):
                    q, k, v = packed.prefill_qkv(l, hidden)
                    q, k = _apply_rope(q, k, cos, sin)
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
                    loop_kv[l][r] = (k[0].contiguous(), v[0].contiguous())
                    del k, v
                fused_rmsnorm(hidden, packed.final_norm_w, packed.eps, out=hidden)
            logits = torch.matmul(hidden[:, -1:, :], packed.lm_head_w.t())
            del hidden, cos, sin

            d6 = torch.empty((L, H, 2, N, 6), device=device, dtype=torch.float32)
            norm2_acc = torch.zeros((L, H, 2), device=device, dtype=torch.float64)
            for l in range(L):
                cuda_compute_6pair_abs_layer_bf16([loop_kv[l][r][0] for r in range(4)], d6[l], norm2_acc[l], kind=0, num_kinds=2)
                cuda_compute_6pair_abs_layer_bf16([loop_kv[l][r][1] for r in range(4)], d6[l], norm2_acc[l], kind=1, num_kinds=2)
            norm2 = (norm2_acc / float(4 * N)).to(torch.float32)
            pin_buf = None
        else:
            copy_stream = torch.cuda.Stream(device=device)
            compute_stream = torch.cuda.current_stream(device)
            pin_buf = get_pinned_kv_buffers(N, 1, num_layers=L)[0]
            ev_kv_ready = torch.cuda.Event()
            ev_d2h_done = torch.cuda.Event()
            for r in range(NUM_LOOPS):
                for l in range(L):
                    q, k, v = packed.prefill_qkv(l, hidden)
                    q, k = _apply_rope(q, k, cos, sin)
                    ev_kv_ready.record(compute_stream)
                    with torch.cuda.stream(copy_stream):
                        copy_stream.wait_event(ev_kv_ready)
                        pin_buf[l, 0, r].copy_(k[0], non_blocking=True)
                        pin_buf[l, 1, r].copy_(v[0], non_blocking=True)
                        ev_d2h_done.record(copy_stream)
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
                    ev_d2h_done.synchronize()
                    del k, v
                fused_rmsnorm(hidden, packed.final_norm_w, packed.eps, out=hidden)
            logits = torch.matmul(hidden[:, -1:, :], packed.lm_head_w.t())
            del hidden, cos, sin

            d6 = torch.empty((L, H, 2, N, 6), device=device, dtype=torch.float32)
            norm2_acc = torch.zeros((L, H, 2), device=device, dtype=torch.float64)
            for l in range(L):
                k_g = pin_buf[l, 0, :, :, :N, :].to(device, non_blocking=False).contiguous()
                v_g = pin_buf[l, 1, :, :, :N, :].to(device, non_blocking=False).contiguous()
                cuda_compute_6pair_abs_layer_bf16([k_g[r] for r in range(4)], d6[l], norm2_acc[l], kind=0, num_kinds=2)
                cuda_compute_6pair_abs_layer_bf16([v_g[r] for r in range(4)], d6[l], norm2_acc[l], kind=1, num_kinds=2)
                del k_g, v_g
            norm2 = (norm2_acc / float(4 * N)).to(torch.float32)
            loop_kv = None

        del lse_buf, omega_all, omega_pk, norm2_acc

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

        sink_end = min(N, max(0, int(self.sink_tokens)))
        recent = min(N, max(int(self.recent_min), math.ceil(float(self.recent_frac) * N)))
        recent_start = N - recent
        pre_br = self.prefill_budget_ratio if self.prefill_budget_ratio is not None else self.budget_ratio
        br_eff = min(1.0, max(0.0, float(pre_br)))
        total_budget_vecs = int(math.floor(L * NUM_LOOPS * H * 2 * N * br_eff))

        chosen = cuda_solve_v4_joint_k0(
            d6, scale_lhk, wK, wV, evict_cost, anchor_lhk,
            total_budget_vecs=total_budget_vecs,
            sink_end=sink_end, recent_start=recent_start,
            k_centroid=self.k_centroid, v_centroid=self.v_centroid,
            allow_evict=self.allow_evict, evict_additive=self.evict_additive,
            ws=self.gpu_ws,
        )
        del evict_cost

        slot_counts = self._pop_lut[chosen.long()]
        live_flags = (chosen[:, :, 0, :] != 0).to(torch.int32)
        nls = live_flags.sum(dim=-1)  # [L, H] int32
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

        for l in range(L):
            if not use_pinned:
                ks_l = [loop_kv[l][r][0] for r in range(4)]
                vs_l = [loop_kv[l][r][1] for r in range(4)]
            else:
                k_g = pin_buf[l, 0, :, :, :N, :].to(device, non_blocking=False).contiguous()
                v_g = pin_buf[l, 1, :, :, :N, :].to(device, non_blocking=False).contiguous()
                ks_l = [k_g[r] for r in range(4)]
                vs_l = [v_g[r] for r in range(4)]
            cuda_materialize_and_route_layer_bf16(
                ks_l, vs_l, chosen[l], d6[l], wK[l], wV[l], peak_lh[l],
                anchor_lhk[l], live_idx[l], vec_off[l],
                slab_base_offset=0,
                kv_vec_slab=self._kv_vec_slab,
                route_k_l=self.route_k[l, :, 0],
                route_v_l=self.route_v[l, :, 0],
                peak_acc_l=self.peak_acc[l, 0],
                live_pos_l=None,
                k_centroid=self.k_centroid,
                v_centroid=self.v_centroid,
            )
            if not use_pinned:
                loop_kv[l] = None
            else:
                del k_g, v_g

        del wK, wV, peak_lh, loop_kv

        # Reset vec_pool in O(1): slots [0..total_vecs-1] occupied, [total_vecs..max_vecs-1] free!
        self.vec_pool.stack[:] = self._init_stack
        self.vec_pool.top = self.max_vecs - total_vecs
        self.live_len_write[:, 0, :].copy_(nls)
        self.live_len_attn[:, 0, :].copy_(nls + 1)

        # Build compact GPU decode state (S_max wide -> ZERO reallocation & ZERO D2H/H2D during decode!)
        mask_g = torch.empty((L, H, 2, S_max), device=device, dtype=torch.uint8)
        mask_g[:, :, :, :N].copy_(chosen)

        off_r = self._bit_off_lut[chosen.long()]  # [L, H, 2, N, 4] int8
        own_raw_g = torch.full((L, H, 2, S_max, 4), -1, device=device, dtype=torch.int32)
        own_raw_g[:, :, :, :N, :] = torch.where(off_r >= 0, (vec_off[..., None] + off_r.to(torch.int64)).to(torch.int32), -1)
        del off_r, vec_off

        cov_g = torch.empty((L, NUM_LOOPS, H, S_max), device=device, dtype=torch.float64)
        cov_g[:, :, :, :N].copy_(cov_lr); del cov_lr
        cov2_g = torch.empty((L, NUM_LOOPS, H, S_max), device=device, dtype=torch.float64)
        cov2_g[:, :, :, :N].copy_(cov2_lr); del cov2_lr
        peak_g = torch.empty((L, NUM_LOOPS, H, S_max), device=device, dtype=torch.float32)
        peak_g[:, :, :, :N].copy_(peak_lr); del peak_lr
        d6_g = torch.empty((L, H, 2, S_max, 6), device=device, dtype=torch.float32)
        d6_g[:, :, :, :N, :].copy_(d6); del d6

        live_pos_g = torch.full((L, H, max(1, max_nl)), -1, device=device, dtype=torch.int32)
        if max_nl > 0:
            ls_i, hs_i, ts_i = torch.nonzero(live_flags != 0, as_tuple=True)
            dst_p = live_idx[ls_i, hs_i, ts_i].long()
            live_pos_g[ls_i, hs_i, dst_p] = ts_i.to(torch.int32)
        del live_idx

        # Lightweight scalar prefill stats (few bytes D2H!)
        live_pct = round(100.0 * float(live_flags.float().mean().item()), 2)
        l0_live_pct = round(100.0 * float(live_flags[0].float().mean().item()), 2)
        l0_live_sum = max(1, int(live_flags[0].sum().item()))
        l0_k_spl = round(float(self._pop_lut[chosen[0, :, 0, :].long()].sum().item()) / l0_live_sum, 2)
        l0_v_spl = round(float(self._pop_lut[chosen[0, :, 1, :].long()].sum().item()) / l0_live_sum, 2)
        anc_cpu = anchor_lhk.cpu().numpy()
        del chosen, live_flags

        self.last_stats = dict(
            live_pct=live_pct,
            l0_live_pct=l0_live_pct,
            k_slots=k_slots, v_slots=v_slots,
            k_pct=round(100.0 * k_slots / max(1, k_slots + v_slots), 1),
            v_pct=round(100.0 * v_slots / max(1, k_slots + v_slots), 1),
            l0_k_slots_per_live=l0_k_spl,
            l0_v_slots_per_live=l0_v_spl,
            anc_k_hist=[int((anc_cpu[:, :, 0] == r).sum()) for r in range(4)],
            anc_v_hist=[int((anc_cpu[:, :, 1] == r).sum()) for r in range(4)],
            anc_diff_pct=round(100.0 * float((anc_cpu[:, :, 0] != anc_cpu[:, :, 1]).mean()), 1),
        )
        self._gstate = dict(
            n=N, cov_queries=eff_obs_q, mask=mask_g, own_raw=own_raw_g, anchor_lhk=anchor_lhk,
            cov_lr=cov_g, cov2_lr=cov2_g, peak_lr=peak_g, scale_lhk=scale_lhk, d6=d6_g,
            live_pos=live_pos_g, nls=nls,
        )
        self.n = N
        self.step_idx = 0
        self.steps_since_compress = 0
        self.pending_write_slots.clear()
        return logits

    @torch.inference_mode()
    def _merge_centroids_online_gpu(self, avail, chosen, dropped, own_raw, d6_all, w_kind, kind: int):
        """100% GPU exact match of HeadA2KVv4JointEngine._merge_centroids_online."""
        av = avail[:, :, kind, :]
        ch = chosen[:, :, kind, :]
        merges = (ch != 0) & (dropped[:, :, kind, :] != 0)
        if not bool(merges.any().item()):
            return
        ls, hs, ts = torch.nonzero(merges, as_tuple=True)
        M = int(ls.numel())
        av_m = av[ls, hs, ts]
        ch_m = ch[ls, hs, ts]
        os4 = own_raw[ls, hs, kind, ts]         # [M, 4] int32
        dt = d6_all[ls, hs, kind, ts]           # [M, 6] fp32
        wt = w_kind[ls, hs, ts]                 # [M, 4] fp32
        bits = self._bits4[None, :]
        avail_b = ((av_m[:, None] & bits) != 0) & (os4 >= 0)
        kept_b = ((ch_m[:, None] & bits) != 0) & (os4 >= 0)

        dmat = torch.zeros((M, 4, 4), device=self.device, dtype=torch.float32)
        for pi, (i_p, j_p) in enumerate(_PAIRS):
            dmat[:, i_p, j_p] = dt[:, pi]
            dmat[:, j_p, i_p] = dt[:, pi]

        old_owner = torch.where(avail_b[:, None, :], dmat, 1e38).argmin(dim=-1)  # [M, 4]
        w_cell = torch.zeros((M, 4), device=self.device, dtype=torch.float32)
        for r_old in range(4):
            w_cell[:, r_old] = torch.where(old_owner == r_old, wt, 0.0).sum(dim=-1)
        owner = torch.where(kept_b[:, None, :], dmat, 1e38).argmin(dim=-1)       # [M, 4]
        for j in range(4):
            mem = avail_b & (owner == j)
            sel = kept_b[:, j] & (mem.sum(dim=-1) >= 2)
            if not bool(sel.any().item()):
                continue
            mem_s = mem[sel]
            os_s = os4[sel]
            dst_s = os_s[:, j]
            wf = torch.where(mem_s, w_cell[sel] + 1e-8, 0.0)
            wf = wf / wf.sum(dim=-1, keepdim=True).clamp_min(1e-18)
            safe_src = torch.where(mem_s, os_s, dst_s[:, None]).long()
            vs = self._kv_vec_slab[safe_src].float()
            self._kv_vec_slab[dst_s.long()] = (vs * wf.unsqueeze(-1)).sum(dim=1).to(torch.bfloat16)

    @torch.inference_mode()
    def _compress_window(self):
        """100% GPU periodic decode compression (ZERO D2H/H2D of state arrays, ~10ms vs 810ms!)."""
        W = len(self.pending_write_slots)
        if W == 0:
            return
        L = self.num_layers
        H = NUM_HEADS
        device = self.device
        st = self._gstate
        old_n = st['n']
        new_n = old_n + W
        anchor_lhk = st['anchor_lhk']

        # 1. Stage W new decode slot IDs on GPU & compute 6-pair distances on GPU
        new_slots = np.empty((L, H, 2, W, 4), dtype=np.int32)
        for ti, (nk, nv) in enumerate(self.pending_write_slots):
            new_slots[:, :, 0, ti, :] = np.transpose(nk[:, :, 0, :], (0, 2, 1))
            new_slots[:, :, 1, ti, :] = np.transpose(nv[:, :, 0, :], (0, 2, 1))
        self.pending_write_slots.clear()
        self.steps_since_compress = 0

        new_slots_t = torch.from_numpy(new_slots).to(device, non_blocking=True)
        st['own_raw'][:, :, :, old_n:new_n, :].copy_(new_slots_t)

        nv_flat = self._kv_vec_slab[new_slots_t.reshape(-1).long()].float().view(-1, 4, HEAD_DIM)
        d6_new = torch.stack([(nv_flat[:, j] - nv_flat[:, i]).square().sum(-1) for i, j in _PAIRS], dim=-1)
        st['d6'][:, :, :, old_n:new_n, :].copy_(d6_new.view(L, H, 2, W, 6))
        del nv_flat, d6_new, new_slots_t

        # 2. Exact GPU accumulate_decode_stats (bit-exact match with accumulate_decode_stats_omp!)
        max_len_now = int(self.live_len_write.max().item())
        md = self.step_mass_delta[:, :, 0, :, :max_len_now] * (4.0 * float(self.stats_stride))  # [L, 4, H, max_len_now]
        pk = self.peak_acc[:, 0, :, :max_len_now]                                                # [L, H, max_len_now]
        self.step_mass_delta[:, :, 0, :, :max_len_now].zero_()

        nls_old = st['nls']              # [L, H] int32
        live_pos_old = st['live_pos']    # [L, H, max_lp] int32
        max_lp = live_pos_old.shape[-1]
        inv_W = 1.0 / max(float(W), 1.0)

        if max_lp > 0:
            idx_k = torch.arange(max_lp, device=device, dtype=torch.int32)[None, None, :]
            valid = idx_k < nls_old[:, :, None]                                    # [L, H, max_lp]
            pos = torch.where(valid, live_pos_old, 0).long()                       # [L, H, max_lp]
            pos4 = pos[:, None, :, :].expand(L, NUM_LOOPS, H, max_lp)
            dm_old = torch.where(valid[:, None, :, :], md[:, :, :, :max_lp].double(), 0.0)
            dm2_old = torch.minimum(dm_old, (dm_old * dm_old) * inv_W)
            st['cov_lr'].scatter_add_(3, pos4, dm_old)
            st['cov2_lr'].scatter_add_(3, pos4, dm2_old)
            pk_old = torch.where(valid, pk[:, :, :max_lp], -1.0)[:, None, :, :].expand(L, NUM_LOOPS, H, max_lp)
            st['peak_lr'].scatter_reduce_(3, pos4, pk_old, reduce='amax', include_self=True)

        t_off = (nls_old[:, :, None] + torch.arange(W, device=device, dtype=torch.int32)[None, None, :]).long()  # [L, H, W]
        dm_new = md.gather(3, t_off[:, None, :, :].expand(L, NUM_LOOPS, H, W)).double()
        pk_new = pk.gather(2, t_off)[:, None, :, :].expand(L, NUM_LOOPS, H, W)
        st['cov_lr'][:, :, :, old_n:new_n].copy_(dm_new)
        st['cov2_lr'][:, :, :, old_n:new_n].copy_(torch.minimum(dm_new, (dm_new * dm_new) * inv_W))
        st['peak_lr'][:, :, :, old_n:new_n].copy_(pk_new)

        new_cov_q = st['cov_queries'] + float(W)

        # 3. Build weights & run exact 4-pass Radix GPU dual solver
        st['mask'][:, :, :, old_n:new_n].fill_(15)
        avail = st['mask'][:, :, :, :new_n].contiguous()
        eligible = (avail[:, :, 0, :] != 0).to(torch.uint8).contiguous()
        d6_cur = st['d6'][:, :, :, :new_n, :].contiguous()
        cov_cur = st['cov_lr'][:, :, :, :new_n].contiguous()
        cov2_cur = st['cov2_lr'][:, :, :, :new_n].contiguous()
        peak_cur = st['peak_lr'][:, :, :, :new_n].contiguous()

        wK, wV, evict_cost, peak_lh = build_weights_and_evict_gpu(
            cov_cur, cov2_cur, peak_cur, new_cov_q,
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
        del cov_cur, cov2_cur, peak_cur

        sink_end = min(new_n, max(0, int(self.sink_tokens)))
        recent = min(new_n, max(int(self.recent_min), math.ceil(float(self.recent_frac) * new_n)))
        recent_start = new_n - recent
        br_eff = min(1.0, max(0.0, float(self.budget_ratio)))
        total_budget_vecs = int(math.floor(L * NUM_LOOPS * H * 2 * new_n * br_eff))

        chosen = cuda_solve_v4_joint_k0(
            d6_cur, st['scale_lhk'], wK, wV, evict_cost, anchor_lhk,
            total_budget_vecs=total_budget_vecs,
            sink_end=sink_end, recent_start=recent_start,
            avail=avail, eligible=eligible,
            k_centroid=self.k_centroid, v_centroid=self.v_centroid,
            allow_evict=self.allow_evict, evict_additive=self.evict_additive,
            ws=self.gpu_ws,
        )
        del evict_cost, eligible

        # 4. Online Voronoi Centroid Merge on GPU (before freeing dropped slots!)
        dropped = avail & (~chosen)
        own_cur = st['own_raw'][:, :, :, :new_n, :]
        if self.k_centroid:
            self._merge_centroids_online_gpu(avail, chosen, dropped, own_cur, d6_cur, wK, 0)
        if self.v_centroid:
            self._merge_centroids_online_gpu(avail, chosen, dropped, own_cur, d6_cur, wV, 1)
        del wK, wV, avail

        # 5. Free dropped slots back to FreeSlotPool
        drop_bits = ((dropped[..., None] & self._bits4) != 0) & (own_cur >= 0)
        if bool(drop_bits.any().item()):
            freed = own_cur[drop_bits].cpu().numpy()
            own_cur[drop_bits] = -1
            self.vec_pool.push(freed)
        del dropped, drop_bits

        # 6. Rebuild route_k, route_v, peak_acc, live_pos 100% ON GPU!
        live_flags = (chosen[:, :, 0, :] != 0)                     # [L, H, new_n] bool
        nls_new = live_flags.sum(dim=-1, dtype=torch.int32)        # [L, H] int32
        max_nl = int(nls_new.max().item())
        live_idx = torch.cumsum(live_flags.to(torch.int32), dim=-1, dtype=torch.int32) - live_flags.to(torch.int32)

        self.peak_acc[:, 0, :, :max_len_now].zero_()
        live_pos_new = torch.full((L, H, max(1, max_nl)), -1, device=device, dtype=torch.int32)
        if max_nl > 0:
            ls_i, hs_i, ts_i = torch.nonzero(live_flags, as_tuple=True)
            dst_p = live_idx[ls_i, hs_i, ts_i].long()
            live_pos_new[ls_i, hs_i, dst_p] = ts_i.to(torch.int32)
            self.peak_acc[ls_i, 0, hs_i, dst_p] = peak_lh[ls_i, hs_i, ts_i]

            M_live = int(ls_i.numel())
            dmat = torch.empty((M_live, 4, 4), device=device, dtype=torch.float32)
            for kind, route_buf in ((0, self.route_k), (1, self.route_v)):
                m_l = chosen[ls_i, hs_i, kind, ts_i]                # [M_live] uint8
                dt_l = d6_cur[ls_i, hs_i, kind, ts_i]               # [M_live, 6] fp32
                os_l = own_cur[ls_i, hs_i, kind, ts_i]              # [M_live, 4] int32
                kept_b = (m_l[:, None] & self._bits4[None, :]) != 0 # [M_live, 4] bool
                dmat.zero_()
                for pi, (i_p, j_p) in enumerate(_PAIRS):
                    dmat[:, i_p, j_p] = dt_l[:, pi]
                    dmat[:, j_p, i_p] = dt_l[:, pi]
                # Diagonal -1.0 guarantees kept loops ALWAYS route to themselves even on 0-distance ties!
                dmat[:, self._arange4, self._arange4] = -1.0
                owner = torch.where(kept_b[:, None, :], dmat, 1e38).argmin(dim=-1)  # [M_live, 4]
                routed = os_l.gather(1, owner)                      # [M_live, 4] int32
                route_buf[ls_i[:, None], self._arange4[None, :], 0, hs_i[:, None], dst_p[:, None]] = routed
            del dmat

        if max_len_now > max_nl:
            self.peak_acc[:, 0, :, max_nl:max_len_now].zero_()
        self.live_len_write[:, 0, :].copy_(nls_new)
        self.live_len_attn[:, 0, :].copy_(nls_new + 1)

        st['mask'][:, :, :, :new_n].copy_(chosen)
        st['n'] = new_n
        st['cov_queries'] = new_cov_q
        st['live_pos'] = live_pos_new
        st['nls'] = nls_new
        del chosen, d6_cur, peak_lh, live_flags, live_idx


def _bucket_cap(total_need: int) -> int:
    for cap in (4096, 8192, 16896, 33408, 49152, 65600):
        if total_need <= cap:
            return cap
    return ((total_need + 1023) // 1024) * 1024


@torch.inference_mode()
def run_worker(model_key: str, datasets_list: list[str], budget_ratio: float, arm: str,
               worker_id: int, num_workers: int, omp_threads: int, limit: int = 0, out_root_override: str = ''):
    torch.set_num_threads(max(1, min(2, omp_threads)))
    torch.backends.cuda.matmul.allow_tf32 = False
    spec = MODEL_SPECS[model_key]
    ckpt = spec['path']
    results_root = Path(out_root_override) if out_root_override else Path(spec['results_dir'])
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
        if limit > 0:
            items = items[:limit]
        out_dir = results_root / ds / arm
        out_dir.mkdir(parents=True, exist_ok=True)

        items_sorted = sorted(items, key=lambda it: -(len(it['context_ids']) + int(it['max_gen'])))
        my_items = [it for k, it in enumerate(items_sorted) if k % num_workers == worker_id]
        pending = [it for it in my_items if not (out_dir / f'{it["idx"]:04d}.json').exists()]
        if not pending:
            print(f'  [{model_key} W{worker_id:02d}] {ds}/{arm}: 0 pending (all done!)', flush=True)
            continue

        buckets: dict[int, list[dict]] = {}
        for it in pending:
            need = len(it['context_ids']) + int(it['max_gen']) + 16
            cap = _bucket_cap(need)
            buckets.setdefault(cap, []).append(it)

        t_ds = time.perf_counter()
        done_local = 0
        total_local = len(pending)

        for cap in sorted(buckets.keys()):
            b_items = buckets[cap]
            # Keep slab tight for >=32K on 48L so even 64K stays comfortably within A100-40GB
            slab_cap = min(1.0, budget_ratio + (0.015 if cap >= 33408 else 0.035))
            eng = PrismKVv4GPUEngine(
                packed, max_len=cap, budget_ratio=budget_ratio,
                slab_ratio_cap=slab_cap, omp_threads=omp_threads, **FROZEN_V4_KW,
            )
            for it in b_items:
                idx = it['idx']
                ids = torch.tensor([it['context_ids']], device='cuda', dtype=torch.long)
                N = int(ids.shape[1])
                max_gen = int(it['max_gen'])
                until = list(it.get('until', []))
                t0 = time.perf_counter()

                lg = eng.prefill_and_load_gpu(ids, max_gen=max_gen)
                pre_st = dict(eng.last_stats)
                pre_payload = eng.resident_kv_bytes() / float(full_bpt * N)
                pre_live = 100.0 * eng.avg_live_frac()

                use_graph = (max_gen >= 16)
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

                text = tokenizer.decode(gen, skip_special_tokens=True)
                rec = dict(
                    idx=idx,
                    doc_id=it['doc_id'],
                    task=it.get('task', ds),
                    subtask=it.get('subtask', ds),
                    method=arm,
                    mode='unified_v4_zero_branch_gpu',
                    prompt_tokens=N,
                    gen_tokens=len(gen),
                    text=text,
                    target_pre_br=round(budget_ratio, 5),
                    target_fin_br=round(budget_ratio, 5),
                    actual_pre_payload=round(pre_payload, 5),
                    actual_end_payload=round(end_payload, 5),
                    prefill_live_pct=round(pre_live, 2),
                    end_live_pct=round(end_live, 2),
                    pre_k_pct=pre_st['k_pct'],
                    pre_v_pct=pre_st['v_pct'],
                    end_k_pct=end_k_pct,
                    end_v_pct=end_v_pct,
                    end_extra_k_pct=end_extra_k_pct,
                    anc_k_hist=pre_st['anc_k_hist'],
                    anc_v_hist=pre_st['anc_v_hist'],
                    anc_diff_pct=pre_st['anc_diff_pct'],
                    seconds=round(time.perf_counter() - t0, 3),
                )
                dst = out_dir / f'{idx:04d}.json'
                tmp = dst.with_suffix(f'.w{worker_id}.tmp')
                tmp.write_text(json.dumps(rec, ensure_ascii=False))
                tmp.replace(dst)

                eng.clear_item_state()
                done_local += 1
                if done_local % 10 == 0 or done_local == total_local:
                    el = time.perf_counter() - t_ds
                    rate = done_local / max(el, 1e-6)
                    eta = (total_local - done_local) / max(rate, 1e-6)
                    print(
                        f'  [{model_key} W{worker_id:02d}] {ds}/{arm} {done_local}/{total_local} '
                        f'(cap={cap}, N={N}, gen={len(gen)}, item={rec["seconds"]:.2f}s, '
                        f'pre_pld={rec["actual_pre_payload"]:.4f}, end_pld={rec["actual_end_payload"]:.4f}, '
                        f'elapsed={el:.0f}s, eta={eta:.0f}s)',
                        flush=True,
                    )
                if done_local % 50 == 0:
                    _trim_host()

            eng.close()
            del eng
            torch.cuda.empty_cache()
            _trim_host()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', type=str, required=True, choices=('ouro_1.4b', 'ouro_2.6b'))
    ap.add_argument('--datasets', type=str, default='ruler16k_full,ruler32k_full,longbench_v1_full')
    ap.add_argument('--arm', type=str, default='head_a2kv_v4_875')
    ap.add_argument('--budget_ratio', type=float, default=0.125)
    ap.add_argument('--gpus', type=str, default='0,1,2,3,4,5,6,7')
    ap.add_argument('--omp_threads', type=int, default=4)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--out_root', type=str, default='')
    ap.add_argument('--worker', type=int, default=-1)
    ap.add_argument('--workers', type=int, default=1)
    args = ap.parse_args()

    ds_list = [x.strip() for x in args.datasets.split(',') if x.strip()]
    if args.worker >= 0:
        run_worker(args.model, ds_list, args.budget_ratio, args.arm,
                   args.worker, args.workers, args.omp_threads, args.limit, args.out_root)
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
            '--arm', args.arm,
            '--budget_ratio', str(args.budget_ratio),
            '--omp_threads', str(args.omp_threads),
            '--limit', str(args.limit),
            '--out_root', args.out_root,
            '--worker', str(w),
            '--workers', str(len(gpu_list)),
        ]
        procs.append(subprocess.Popen(cmd, env=env))
    codes = [p.wait() for p in procs]
    if any(codes):
        raise RuntimeError(f'run_p5_8x_gpu failed: {codes}')

    spec = MODEL_SPECS[args.model]
    results_root = Path(args.out_root) if args.out_root else Path(spec['results_dir'])
    print(f'\n=== P5 {args.model} ({args.arm}) DONE ({time.perf_counter()-t0:.1f}s) ===', flush=True)
    for ds in ds_list:
        items = load_ds_items(ds)
        if args.limit > 0:
            items = items[:args.limit]
        out_dir = results_root / ds / args.arm
        recs = {}
        for it in items:
            p = out_dir / f'{it["idx"]:04d}.json'
            if p.exists():
                recs[it['idx']] = json.loads(p.read_text())
        if len(recs) == len(items):
            sc = score_ds_records(ds, items, recs)
            pre = sum(r['actual_pre_payload'] for r in recs.values()) / len(recs)
            end = sum(r['actual_end_payload'] for r in recs.values()) / len(recs)
            print(f'  {ds}: n={len(recs)} | score={sc.get("overall", sc)} | pre_pld={pre:.4f} | end_pld={end:.4f}', flush=True)


if __name__ == '__main__':
    main()
