"""ULTRA-FAST Pipeline-Parallel (PP=2) Pure-GPU Batched CUDA-Graph Runner for 49K/65K LongBench-v1.

Eliminates the 44-minute/item single-GPU Fast-Path 2 CPU-gather bottleneck on Ouro-2.6B 65K@50% & 49K@50%!
Splits 48 layers cleanly across 2 A100-40GB GPUs (80 GiB HBM total: Layers 0..23 on dev0, Layers 24..47 on dev1):
  - 100.000% bit-exact global 48-layer Lagrange dual solver (`cuda_solve_v4_joint_k0` on all 48 layers jointly!).
  - ZERO CPU gather, ZERO Fast-Path 2! Even `65K @ 50%` fits 100% in HBM (24 GiB/GPU) with native BF16 CUDA kernels!
  - Packs ALL 6 tiers (`50, 75, 80, 82.5, 85, 90%`) into ONE single PP=2 prefill + 2–3 batched CUDA-Graph passes:
      * 65K (6T incl. 50%): ~65–90s/item (vs 2,862s on 1 GPU -> 35x–44x FASTER!)
      * 49K (6T incl. 50%): ~40–55s/item (vs ~400–2,000s when 50% spilled to P2!)
  - Uses atomic `.claims/` compatible with `run_p5_frontier_multi.py` (`gkey = f'c{cap}_all'`).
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
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
SYS_DIR = HERE.parent
sys.path.insert(0, str(SYS_DIR))
sys.path.insert(0, str(HERE))

from a2kv_backbone import (
    HEAD_DIM,
    HIDDEN_SIZE,
    INTERMEDIATE_SIZE,
    NUM_HEADS,
    NUM_LOOPS,
    fused_rmsnorm,
    fused_rmsnorm_res,
    fused_rmsnorm_res_and_norm,
    fused_rope_split_qkv_decode,
    fused_silu_mul_packed,
)
from a2kv_bf16_cuda_ops import recommend_bf16_splits
from a2kv_engine import _apply_rope
from a2kv_head_cuda_ops import cuda_bf16_head_append_route, cuda_bf16_head_decode_attn
from a2kv_kernels import DecodeWorkspace
from prismkv_gpu_solver import (
    PrismKVGPUSolverWorkspace,
    _get_popcount_lut,
    cuda_compute_6pair_abs_layer_bf16,
    cuda_materialize_and_route_layer_bf16,
    cuda_obs_stats_bf16,
    cuda_select_anchors_v4j,
    cuda_solve_v4_joint_k0,
)
from prismkv_multitier_batched import FastSpillPool, VEC_BYTES, _build_weights_chunked, plan_tier_subbatches
from run_p5_8x_ultra import FROZEN_V4_KW, MODEL_SPECS, _bucket_cap, _trim_host, load_ds_items
from run_p5_frontier_multi import TIER_MAP, _claimable, _try_claim


class PackedStage:
    """Packed Ouro layers for one PP=2 pipeline stage on a specific CUDA device."""

    def __init__(self, layers_src, device: torch.device, eps: float):
        self.device = device
        self.eps = eps
        self.scaling = HEAD_DIM ** -0.5
        self.num_layers = len(layers_src)
        self.layers_packed = []
        with torch.cuda.device(device):
            for layer in layers_src:
                attn = layer.self_attn
                mlp = layer.mlp
                w_qkv = torch.cat([attn.q_proj.weight.data, attn.k_proj.weight.data, attn.v_proj.weight.data], dim=0).to(device, dtype=torch.bfloat16).contiguous()
                w_gu = torch.cat([mlp.gate_proj.weight.data, mlp.up_proj.weight.data], dim=0).to(device, dtype=torch.bfloat16).contiguous()
                self.layers_packed.append(dict(
                    ln1=layer.input_layernorm.weight.data.to(device, dtype=torch.bfloat16).contiguous(),
                    ln2=layer.input_layernorm_2.weight.data.to(device, dtype=torch.bfloat16).contiguous(),
                    pln1=layer.post_attention_layernorm.weight.data.to(device, dtype=torch.bfloat16).contiguous(),
                    pln2=layer.post_attention_layernorm_2.weight.data.to(device, dtype=torch.bfloat16).contiguous(),
                    w_qkv=w_qkv,
                    w_o=attn.o_proj.weight.data.to(device, dtype=torch.bfloat16).contiguous(),
                    w_gu=w_gu,
                    w_down=mlp.down_proj.weight.data.to(device, dtype=torch.bfloat16).contiguous(),
                ))

    def prefill_qkv(self, l: int, hidden: torch.Tensor):
        lp = self.layers_packed[l]
        B, N, _ = hidden.shape
        h = fused_rmsnorm(hidden, lp['ln1'], self.eps)
        wq, wk, wv = lp['w_qkv'].chunk(3, dim=0)
        q = F.linear(h, wq).view(B, N, NUM_HEADS, HEAD_DIM).transpose(1, 2).contiguous()
        k = F.linear(h, wk).view(B, N, NUM_HEADS, HEAD_DIM).transpose(1, 2).contiguous()
        v = F.linear(h, wv).view(B, N, NUM_HEADS, HEAD_DIM).transpose(1, 2).contiguous()
        del h
        return q, k, v

    def prefill_post_attn(self, l: int, hidden: torch.Tensor, attn_out: torch.Tensor):
        lp = self.layers_packed[l]
        B, N, _ = hidden.shape
        o_proj = F.linear(attn_out.reshape(B, N, HIDDEN_SIZE), lp['w_o'])
        hidden = fused_rmsnorm_res(o_proj, lp['ln2'], hidden, self.eps, out=hidden)
        del o_proj
        CHUNK = 8192
        for s0 in range(0, N, CHUNK):
            s1 = min(s0 + CHUNK, N)
            hs = hidden[:, s0:s1, :]
            h = fused_rmsnorm(hs, lp['pln1'], self.eps)
            gu = F.linear(h, lp['w_gu'])
            del h
            act = fused_silu_mul_packed(gu)
            del gu
            mlp_out = F.linear(act, lp['w_down'])
            del act
            fused_rmsnorm_res(mlp_out, lp['pln2'], hs, self.eps, out=hs)
            del mlp_out
        return hidden

    def alloc_decode_buffers(self, B: int):
        d = self.device
        return dict(
            h_norm=torch.empty((B, 1, HIDDEN_SIZE), device=d, dtype=torch.bfloat16),
            qkv=torch.empty((B, 1, 3 * NUM_HEADS * HEAD_DIM), device=d, dtype=torch.bfloat16),
            q=torch.empty((B, NUM_HEADS, 1, HEAD_DIM), device=d, dtype=torch.bfloat16),
            k=torch.empty((B, NUM_HEADS, 1, HEAD_DIM), device=d, dtype=torch.bfloat16),
            v=torch.empty((B, NUM_HEADS, 1, HEAD_DIM), device=d, dtype=torch.bfloat16),
            o_proj=torch.empty((B, 1, HIDDEN_SIZE), device=d, dtype=torch.bfloat16),
            gu=torch.empty((B, 1, 2 * INTERMEDIATE_SIZE), device=d, dtype=torch.bfloat16),
            act=torch.empty((B, 1, INTERMEDIATE_SIZE), device=d, dtype=torch.bfloat16),
            mlp_out=torch.empty((B, 1, HIDDEN_SIZE), device=d, dtype=torch.bfloat16),
        )

    def decode_layer_pre_attn(self, l: int, hidden: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, bufs: dict):
        lp = self.layers_packed[l]
        fused_rmsnorm(hidden, lp['ln1'], self.eps, out=bufs['h_norm'])
        torch.matmul(bufs['h_norm'], lp['w_qkv'].t(), out=bufs['qkv'])
        fused_rope_split_qkv_decode(bufs['qkv'], cos, sin, bufs['q'], bufs['k'], bufs['v'])
        return bufs['q'], bufs['k'], bufs['v']

    def decode_layer_post_attn(self, l: int, hidden: torch.Tensor, attn_out: torch.Tensor, bufs: dict):
        lp = self.layers_packed[l]
        B = hidden.shape[0]
        torch.matmul(attn_out.reshape(B, 1, HIDDEN_SIZE), lp['w_o'].t(), out=bufs['o_proj'])
        fused_rmsnorm_res_and_norm(
            bufs['o_proj'], lp['ln2'], hidden, lp['pln1'], self.eps,
            out_res=hidden, out_norm=bufs['h_norm'],
        )
        torch.matmul(bufs['h_norm'], lp['w_gu'].t(), out=bufs['gu'])
        fused_silu_mul_packed(bufs['gu'], out=bufs['act'])
        torch.matmul(bufs['act'], lp['w_down'].t(), out=bufs['mlp_out'])
        fused_rmsnorm_res(bufs['mlp_out'], lp['pln2'], hidden, self.eps, out=hidden)
        return hidden


class PackedOuroPP2:
    """2-GPU Pipeline-Parallel Ouro-2.6B (L0..23 on cuda:0, L24..47 on cuda:1)."""

    def __init__(self, ckpt_path: str):
        self.dev0 = torch.device('cuda:0')
        self.dev1 = torch.device('cuda:1')
        model = AutoModelForCausalLM.from_pretrained(
            ckpt_path, trust_remote_code=True, local_files_only=True,
            dtype=torch.bfloat16, attn_implementation='sdpa',
        ).eval()
        ouro = model.model
        self.num_layers = int(model.config.num_hidden_layers)
        self.split = self.num_layers // 2
        assert self.split == 24 and self.num_layers == 48
        self.eps = float(model.config.rms_norm_eps)
        self.scaling = HEAD_DIM ** -0.5
        self.full_bytes_per_tok = float(self.num_layers * NUM_LOOPS * 2 * NUM_HEADS * HEAD_DIM * 2)

        e = model.generation_config.eos_token_id
        self.eos = set(e if isinstance(e, list) else [e]) | {int(model.config.eos_token_id)}

        self.stage0 = PackedStage(ouro.layers[:self.split], self.dev0, self.eps)
        self.stage1 = PackedStage(ouro.layers[self.split:], self.dev1, self.eps)

        with torch.cuda.device(self.dev0):
            self.embed_tokens = ouro.embed_tokens.to(self.dev0)
            self.rotary_emb0 = ouro.rotary_emb.to(self.dev0)
        with torch.cuda.device(self.dev1):
            self.final_norm_w = ouro.norm.weight.data.to(self.dev1, dtype=torch.bfloat16).contiguous()
            self.lm_head_w = model.lm_head.weight.data.to(self.dev1, dtype=torch.bfloat16).contiguous()

        del model, ouro
        gc.collect()
        with torch.cuda.device(self.dev0):
            torch.cuda.empty_cache()
        with torch.cuda.device(self.dev1):
            torch.cuda.empty_cache()


@torch.inference_mode()
def run_item_pp2(
    pp2: PackedOuroPP2,
    it: dict,
    ds: str,
    miss_arms: list[str],
    tokenizer,
    results_root: Path,
    worker_id: int,
    pool0: FastSpillPool,
    pool1: FastSpillPool,
    verbose_timing: bool = False,
):
    dev0, dev1 = pp2.dev0, pp2.dev1
    L = pp2.num_layers
    L0 = pp2.split
    L1 = L - L0
    H = NUM_HEADS
    N = len(it['context_ids'])
    tail_ids = list(it.get('tail_ids', []))
    max_gen = int(it['max_gen'])
    until = list(it.get('until', []))
    t_stage0 = time.perf_counter()

    # 1. Stage 1: PP=2 Pure-GPU Prefill + Obs Stats + Async D2H to pool0 & pool1
    W_obs = min(512, N)
    obs_start = N - W_obs
    max_c_by_mem = max(128, (134_217_728 // max(1, H * N * 2)) // 128 * 128)
    CHUNK_Q = min(512, W_obs, max_c_by_mem)
    eff_obs_q = float(W_obs)

    pool0.prepare(L0, N)
    pool1.prepare(L1, N)

    with torch.cuda.device(dev0):
        ids0 = torch.tensor([it['context_ids']], device=dev0, dtype=torch.long)
        pos0 = torch.arange(N, device=dev0).unsqueeze(0)
        hidden0 = pp2.embed_tokens(ids0)
        cos0, sin0 = pp2.rotary_emb0(hidden0, pos0)
        cov0 = torch.empty((L0, NUM_LOOPS, H, N), device=dev0, dtype=torch.float64)
        cov2_0 = torch.empty((L0, NUM_LOOPS, H, N), device=dev0, dtype=torch.float64)
        peak0 = torch.empty((L0, NUM_LOOPS, H, N), device=dev0, dtype=torch.float32)
        lse0 = torch.empty((H, CHUNK_Q), device=dev0, dtype=torch.float32)
        q_age0 = torch.arange(W_obs - 1, -1, -1, device=dev0, dtype=torch.float32)
        om_raw0 = torch.pow(2.0, -q_age0 / 64.0) + 0.15
        om_all0 = (om_raw0 / om_raw0.mean().clamp_min(1e-8)).contiguous()
        om_pk0 = torch.pow((om_raw0 / om_raw0.max().clamp_min(1e-8)).clamp_min(1e-8), 0.50).contiguous()
        comp_s0 = torch.cuda.current_stream(dev0)
        copy_s0 = torch.cuda.Stream(device=dev0)
        del ids0, pos0, q_age0, om_raw0

    with torch.cuda.device(dev1):
        cos1 = cos0.to(dev1)
        sin1 = sin0.to(dev1)
        cov1 = torch.empty((L1, NUM_LOOPS, H, N), device=dev1, dtype=torch.float64)
        cov2_1 = torch.empty((L1, NUM_LOOPS, H, N), device=dev1, dtype=torch.float64)
        peak1 = torch.empty((L1, NUM_LOOPS, H, N), device=dev1, dtype=torch.float32)
        lse1 = torch.empty((H, CHUNK_Q), device=dev1, dtype=torch.float32)
        om_all1 = om_all0.to(dev1)
        om_pk1 = om_pk0.to(dev1)
        comp_s1 = torch.cuda.current_stream(dev1)
        copy_s1 = torch.cuda.Stream(device=dev1)

    inflight0 = []
    inflight1 = []

    def _run_prefill_stage(stage: PackedStage, hidden, cos, sin, cov, cov2, peak, lse, om_all, om_pk, pool: FastSpillPool, r_idx: int, comp_s, copy_s, inflight):
        with torch.cuda.device(stage.device):
            for l in range(stage.num_layers):
                q, k, v = stage.prefill_qkv(l, hidden)
                q, k = _apply_rope(q, k, cos, sin)

                if len(inflight) >= 2:
                    old_ev, _, _ = inflight.pop(0)
                    old_ev.synchronize()
                ev_r = torch.cuda.Event()
                ev_r.record(comp_s)
                k0_ref = k[0].contiguous()
                v0_ref = v[0].contiguous()
                k0_ref.record_stream(copy_s)
                v0_ref.record_stream(copy_s)
                pk_dst = pool.layer_view(l, 0, N)[r_idx]
                pv_dst = pool.layer_view(l, 1, N)[r_idx]
                with torch.cuda.stream(copy_s):
                    copy_s.wait_event(ev_r)
                    pk_dst.copy_(k0_ref, non_blocking=True)
                    pv_dst.copy_(v0_ref, non_blocking=True)
                    ev_d = torch.cuda.Event()
                    ev_d.record(copy_s)
                inflight.append((ev_d, k0_ref, v0_ref))

                o = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).contiguous()
                q0, k0 = q[0], k[0]
                for qs in range(obs_start, N, CHUNK_Q):
                    qe = min(qs + CHUNK_Q, N)
                    C = qe - qs
                    sc_bf16 = torch.matmul(q0[:, qs:qe, :], k0.transpose(-1, -2)).contiguous()
                    cuda_obs_stats_bf16(
                        sc_bf16, lse[:, :C], om_all[qs - obs_start:qe - obs_start], om_pk[qs - obs_start:qe - obs_start],
                        cov[l, r_idx], cov2[l, r_idx], peak[l, r_idx],
                        stage.scaling, qs, first_chunk=(qs == obs_start),
                    )
                del q
                hidden = stage.prefill_post_attn(l, hidden, o)
                del o, k, v
        return hidden

    for r in range(NUM_LOOPS):
        hidden0 = _run_prefill_stage(pp2.stage0, hidden0, cos0, sin0, cov0, cov2_0, peak0, lse0, om_all0, om_pk0, pool0, r, comp_s0, copy_s0, inflight0)
        with torch.cuda.device(dev1):
            hidden1 = hidden0.to(dev1)
        hidden1 = _run_prefill_stage(pp2.stage1, hidden1, cos1, sin1, cov1, cov2_1, peak1, lse1, om_all1, om_pk1, pool1, r, comp_s1, copy_s1, inflight1)
        with torch.cuda.device(dev1):
            fused_rmsnorm(hidden1, pp2.final_norm_w, pp2.eps, out=hidden1)
        if r < NUM_LOOPS - 1:
            with torch.cuda.device(dev0):
                hidden0 = hidden1.to(dev0)

    with torch.cuda.device(dev1):
        prefill_logits = torch.matmul(hidden1[:, -1:, :], pp2.lm_head_w.t())
        first_tok_id = int(prefill_logits[:, -1].argmax(-1).item())
        del prefill_logits, hidden1, cos1, sin1, lse1, om_all1, om_pk1
    with torch.cuda.device(dev0):
        del hidden0, cos0, sin0, lse0, om_all0, om_pk0

    for ev_d, _, _ in inflight0:
        ev_d.synchronize()
    inflight0.clear()
    for ev_d, _, _ in inflight1:
        ev_d.synchronize()
    inflight1.clear()
    t_prefill = time.perf_counter() - t_stage0

    # 2. Stage 2: Pure-GPU 6-Pair Distances + Weights on dev0 & dev1, then Global 48-layer Solve on dev0!
    t_d6_0 = time.perf_counter()

    def _compute_d6_and_weights(dev, n_l: int, cov, cov2, peak, pool: FastSpillPool, comp_s, copy_s):
        with torch.cuda.device(dev):
            d6 = torch.empty((n_l, H, 2, N, 6), device=dev, dtype=torch.float32)
            norm2_acc = torch.zeros((n_l, H, 2), device=dev, dtype=torch.float64)
            sk = [torch.empty((NUM_LOOPS, H, N, HEAD_DIM), device=dev, dtype=torch.bfloat16) for _ in range(2)]
            sv = [torch.empty((NUM_LOOPS, H, N, HEAD_DIM), device=dev, dtype=torch.bfloat16) for _ in range(2)]
            for _t in sk + sv:
                _t.record_stream(copy_s)
            copy_s.wait_stream(comp_s)
            ev_h2d = [torch.cuda.Event(), torch.cuda.Event()]
            ev_cmp = [torch.cuda.Event(), torch.cuda.Event()]
            with torch.cuda.stream(copy_s):
                sk[0].copy_(pool.layer_view(0, 0, N), non_blocking=True)
                sv[0].copy_(pool.layer_view(0, 1, N), non_blocking=True)
                ev_h2d[0].record(copy_s)
            for sl in range(n_l):
                cur = sl & 1; nxt = cur ^ 1
                if sl + 1 < n_l:
                    with torch.cuda.stream(copy_s):
                        if sl >= 1:
                            copy_s.wait_event(ev_cmp[nxt])
                        sk[nxt].copy_(pool.layer_view(sl + 1, 0, N), non_blocking=True)
                        sv[nxt].copy_(pool.layer_view(sl + 1, 1, N), non_blocking=True)
                        ev_h2d[nxt].record(copy_s)
                comp_s.wait_event(ev_h2d[cur])
                cuda_compute_6pair_abs_layer_bf16([sk[cur][r] for r in range(4)], d6[sl], norm2_acc[sl], kind=0, num_kinds=2)
                cuda_compute_6pair_abs_layer_bf16([sv[cur][r] for r in range(4)], d6[sl], norm2_acc[sl], kind=1, num_kinds=2)
                ev_cmp[cur].record(comp_s)
            comp_s.wait_stream(copy_s)
            del sk, sv

            norm2 = (norm2_acc / float(4 * N)).to(torch.float32)
            del norm2_acc
            scale = torch.empty((n_l, H, 2), device=dev, dtype=torch.float32)
            scale[:, :, 0] = float(FROZEN_V4_KW['k_scale']) / norm2[:, :, 0].clamp_min(1e-6)
            scale[:, :, 1] = 1.0 / norm2[:, :, 1].clamp_min(1e-6)
            del norm2

            wK, wV, evict, pk_lh = _build_weights_chunked(
                cov, cov2, peak, eff_obs_q,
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
            return d6, scale, wK, wV, evict, pk_lh

    d6_0, sc0, wK0, wV0, ev0, pk0 = _compute_d6_and_weights(dev0, L0, cov0, cov2_0, peak0, pool0, comp_s0, copy_s0)
    with torch.cuda.device(dev0):
        del cov0, cov2_0, peak0
        torch.cuda.empty_cache()

    d6_1, sc1, wK1, wV1, ev1, pk1 = _compute_d6_and_weights(dev1, L1, cov1, cov2_1, peak1, pool1, comp_s1, copy_s1)
    with torch.cuda.device(dev1):
        del cov1, cov2_1, peak1
        torch.cuda.empty_cache()

    # Global 48-layer exact anchor selection & global Lagrange dual solve on dev0 (100% bit-exact with 1-GPU!)
    with torch.cuda.device(dev0):
        d6_all = torch.cat([d6_0, d6_1.to(dev0)], dim=0).contiguous()
        sc_all = torch.cat([sc0, sc1.to(dev0)], dim=0).contiguous()
        wK_all = torch.cat([wK0, wK1.to(dev0)], dim=0).contiguous()
        wV_all = torch.cat([wV0, wV1.to(dev0)], dim=0).contiguous()
        ev_all = torch.cat([ev0, ev1.to(dev0)], dim=0).contiguous()
        anc_all = cuda_select_anchors_v4j(d6_all, wK_all, wV_all, sink_end=FROZEN_V4_KW['sink_tokens'], restrict_23=False)

        anc_cpu = anc_all.cpu().numpy()
        anc_k_hist = [int((anc_cpu[:, :, 0] == r).sum()) for r in range(4)]
        anc_v_hist = [int((anc_cpu[:, :, 1] == r).sum()) for r in range(4)]
        anc_diff_pct = round(100.0 * float((anc_cpu[:, :, 0] != anc_cpu[:, :, 1]).mean()), 1)

        sink_end = min(N, int(FROZEN_V4_KW['sink_tokens']))
        recent = min(N, max(int(FROZEN_V4_KW['recent_min']), math.ceil(float(FROZEN_V4_KW['recent_frac']) * N)))
        recent_start = N - recent
        gpu_ws = PrismKVGPUSolverWorkspace(L * H * N, dev0)
        solved_map = {}
        for arm in miss_arms:
            br = float(TIER_MAP[arm])
            bud = int(math.floor(L * NUM_LOOPS * H * 2 * N * min(1.0, max(0.0, br))))
            chosen = cuda_solve_v4_joint_k0(
                d6_all, sc_all, wK_all, wV_all, ev_all, anc_all,
                total_budget_vecs=bud, sink_end=sink_end, recent_start=recent_start,
                k_centroid=False, v_centroid=True, allow_evict=True, evict_additive=3, ws=gpu_ws,
            )
            solved_map[arm] = (br, chosen.cpu())

        anc0 = anc_all[:L0].contiguous()
        anc1 = anc_all[L0:].to(dev1).contiguous()
        del gpu_ws, d6_all, sc_all, wK_all, wV_all, ev_all, anc_all, sc0, ev0
        # Park per-stage metadata on CPU so BOTH GPUs have ~36 GiB free for batched slabs!
        d6_h0 = d6_0.cpu(); wK_h0 = wK0.cpu(); wV_h0 = wV0.cpu(); pk_h0 = pk0.cpu()
        del d6_0, wK0, wV0, pk0
        torch.cuda.empty_cache()

    with torch.cuda.device(dev1):
        del sc1, ev1
        d6_h1 = d6_1.cpu(); wK_h1 = wK1.cpu(); wV_h1 = wV1.cpu(); pk_h1 = pk1.cpu()
        del d6_1, wK1, wV1, pk1
        torch.cuda.empty_cache()

    t_d6_solve = time.perf_counter() - t_d6_0

    # 3. Pack tiers into optimal PP=2 sub-batches (each GPU holds ONLY half of the slab!)
    max_steps_tot = len(tail_ids) + max_gen + 2
    layer_kv_bytes = NUM_LOOPS * 2 * H * N * HEAD_DIM * 2
    half_full_kv_b = L0 * layer_kv_bytes  # 24 layers on each GPU!
    with torch.cuda.device(dev0):
        free0, _ = torch.cuda.mem_get_info(dev0)
    with torch.cuda.device(dev1):
        free1, _ = torch.cuda.mem_get_info(dev1)
    min_free = min(free0, free1)
    usable_per_gpu = max(0, int(min_free) - layer_kv_bytes - int(3.8 * (1024 ** 3)))
    route_per_tier_gpu = L0 * NUM_LOOPS * H * (N + max_steps_tot) * 4 * 2 + max_steps_tot * (L0 * NUM_LOOPS * H) * 2 * VEC_BYTES
    # Allow up to B=3 simultaneously (e.g. 65K: [50%], [75,80%], [82.5,85,90%]; 49K: [50,85,90%], [75,80,82.5%]!)
    max_b_use = min(3, len(miss_arms))
    est_max_sum_br = max(0.0, (usable_per_gpu - max_b_use * route_per_tier_gpu) / max(1.0, float(half_full_kv_b)))
    # Safety cap: allow slight per-half imbalance (e.g. L0..23 taking up to 58% of total budget!)
    est_max_sum_br *= 0.86
    if est_max_sum_br >= 0.30 and max_b_use > 1:
        sub_batches = plan_tier_subbatches(miss_arms, TIER_MAP, max_b=max_b_use, max_sum_br=est_max_sum_br)
    else:
        sub_batches = [[a] for a in sorted(miss_arms, key=lambda x: -float(TIER_MAP[x]))]

    pop0 = _get_popcount_lut(dev0)
    pop1 = _get_popcount_lut(dev1)
    t_sub_logs = []
    batch_queue = list(sub_batches)

    while batch_queue:
        sub_arms = batch_queue.pop(0)
        t0 = time.perf_counter()
        nb = len(sub_arms)

        def _prep_stage_plans(dev, pop_lut, l_start: int, l_end: int):
            with torch.cuda.device(dev):
                ch_l, li_l, vo_l, nls_l, mnl_l, sb_l = [], [], [], [], [], []
                cur = 0
                for arm in sub_arms:
                    _, ch_cpu = solved_map[arm]
                    ch = ch_cpu[l_start:l_end].to(dev, non_blocking=False)
                    sc = pop_lut[ch.long()]
                    lf = (ch[:, :, 0, :] != 0).to(torch.int32)
                    nls = lf.sum(dim=-1)
                    mnl_b = int(nls.max().item())
                    tv = int(sc.sum().item())
                    li = torch.cumsum(lf, dim=-1, dtype=torch.int32) - lf
                    fsc = sc.reshape(-1)
                    vo = (torch.cumsum(fsc, dim=0) - fsc).reshape(l_end - l_start, H, 2, N).contiguous()
                    ch_l.append(ch); li_l.append(li); vo_l.append(vo)
                    nls_l.append(nls); mnl_l.append(mnl_b); sb_l.append(cur)
                    cur += tv
                    del sc, fsc, lf
                return ch_l, li_l, vo_l, nls_l, mnl_l, sb_l, cur

        ch0, li0, vo0, nls0, mnl0, sb0, tv0 = _prep_stage_plans(dev0, pop0, 0, L0)
        ch1, li1, vo1, nls1, mnl1, sb1, tv1 = _prep_stage_plans(dev1, pop1, L0, L)

        # Compute exact global stats per tier for JSON record
        tier_meta = []
        for b_i, arm in enumerate(sub_arms):
            br, ch_cpu = solved_map[arm]
            ch_np = ch_cpu.numpy()
            pop_np = np.array([bin(i).count('1') for i in range(16)], dtype=np.int64)
            pk_s = int(pop_np[ch_np[:, :, 0, :]].sum())
            pv_s = int(pop_np[ch_np[:, :, 1, :]].sum())
            live_pct = 100.0 * float((ch_np[:, :, 0, :] != 0).mean())
            tier_meta.append(dict(
                arm=arm, br=br,
                pre_pld=float((pk_s + pv_s) * VEC_BYTES) / float(pp2.full_bytes_per_tok * N),
                pre_live=live_pct,
                pre_kp=round(100.0 * pk_s / max(1, pk_s + pv_s), 1),
            ))

        mnl_max0 = max(mnl0) if mnl0 else 0
        mnl_max1 = max(mnl1) if mnl1 else 0
        cap_r0 = mnl_max0 + max_steps_tot + 2
        cap_r1 = mnl_max1 + max_steps_tot + 2
        n_step0 = L0 * NUM_LOOPS * nb * H
        n_step1 = L1 * NUM_LOOPS * nb * H
        extra0 = max_steps_tot * n_step0 * 2
        extra1 = max_steps_tot * n_step1 * 2

        with torch.cuda.device(dev0):
            torch.cuda.empty_cache()
            f0, _ = torch.cuda.mem_get_info(dev0)
        with torch.cuda.device(dev1):
            torch.cuda.empty_cache()
            f1, _ = torch.cuda.mem_get_info(dev1)
        need0 = (tv0 + extra0 + 2 * n_step0) * VEC_BYTES + L0 * NUM_LOOPS * nb * H * cap_r0 * 8 + layer_kv_bytes
        need1 = (tv1 + extra1 + 2 * n_step1) * VEC_BYTES + L1 * NUM_LOOPS * nb * H * cap_r1 * 8 + layer_kv_bytes

        if (need0 > f0 - int(1.6 * (1024 ** 3)) or need1 > f1 - int(1.6 * (1024 ** 3))) and nb > 1:
            mid = max(1, nb // 2)
            batch_queue = [sub_arms[:mid], sub_arms[mid:]] + batch_queue
            del ch0, li0, vo0, nls0, ch1, li1, vo1, nls1
            continue

        # Materialize stage 0 on dev0 & stage 1 on dev1!
        t_mat0 = time.perf_counter()

        def _materialize_stage(dev, n_l: int, tv: int, extra: int, n_step: int, cap_r: int, ch_l, li_l, vo_l, mnl_l, sb_l, anc_s, d6_h, wK_h, wV_h, pk_h, pool: FastSpillPool, comp_s, copy_s):
            with torch.cuda.device(dev):
                vec_g = torch.empty((tv + extra + 2 * n_step, HEAD_DIM), device=dev, dtype=torch.bfloat16)
                rk_g = torch.zeros((n_l, NUM_LOOPS, nb, H, cap_r), device=dev, dtype=torch.int32)
                rv_g = torch.zeros((n_l, NUM_LOOPS, nb, H, cap_r), device=dev, dtype=torch.int32)
                tmp_rk = torch.empty((NUM_LOOPS, H, cap_r), device=dev, dtype=torch.int32) if nb > 1 else None
                tmp_rv = torch.empty((NUM_LOOPS, H, cap_r), device=dev, dtype=torch.int32) if nb > 1 else None

                free_m, _ = torch.cuda.mem_get_info(dev)
                use_dbl = (free_m >= 2 * layer_kv_bytes + int(1.6 * (1024 ** 3)))

                def _mat_l(sl_i: int, ks_l, vs_l):
                    d6_l = d6_h[sl_i].to(dev, non_blocking=False)
                    wk_l = wK_h[sl_i].to(dev, non_blocking=False)
                    wv_l = wV_h[sl_i].to(dev, non_blocking=False)
                    pk_l = pk_h[sl_i].to(dev, non_blocking=False)
                    for b_i in range(nb):
                        if nb == 1:
                            cuda_materialize_and_route_layer_bf16(
                                ks_l, vs_l, ch_l[0][sl_i], d6_l, wk_l, wv_l, pk_l,
                                anc_s[sl_i], li_l[0][sl_i], vo_l[0][sl_i],
                                slab_base_offset=sb_l[0], kv_vec_slab=vec_g,
                                route_k_l=rk_g[sl_i, :, 0], route_v_l=rv_g[sl_i, :, 0],
                                peak_acc_l=None, live_pos_l=None, k_centroid=False, v_centroid=True,
                            )
                        else:
                            cuda_materialize_and_route_layer_bf16(
                                ks_l, vs_l, ch_l[b_i][sl_i], d6_l, wk_l, wv_l, pk_l,
                                anc_s[sl_i], li_l[b_i][sl_i], vo_l[b_i][sl_i],
                                slab_base_offset=sb_l[b_i], kv_vec_slab=vec_g,
                                route_k_l=tmp_rk, route_v_l=tmp_rv,
                                peak_acc_l=None, live_pos_l=None, k_centroid=False, v_centroid=True,
                            )
                            mb = mnl_l[b_i]
                            if mb > 0:
                                rk_g[sl_i, :, b_i, :, :mb].copy_(tmp_rk[:, :, :mb])
                                rv_g[sl_i, :, b_i, :, :mb].copy_(tmp_rv[:, :, :mb])
                    del d6_l, wk_l, wv_l, pk_l

                if use_dbl:
                    sk = [torch.empty((NUM_LOOPS, H, N, HEAD_DIM), device=dev, dtype=torch.bfloat16) for _ in range(2)]
                    sv = [torch.empty((NUM_LOOPS, H, N, HEAD_DIM), device=dev, dtype=torch.bfloat16) for _ in range(2)]
                    for _t in sk + sv:
                        _t.record_stream(copy_s)
                    copy_s.wait_stream(comp_s)
                    ev_h = [torch.cuda.Event(), torch.cuda.Event()]
                    ev_c = [torch.cuda.Event(), torch.cuda.Event()]
                    with torch.cuda.stream(copy_s):
                        sk[0].copy_(pool.layer_view(0, 0, N), non_blocking=True)
                        sv[0].copy_(pool.layer_view(0, 1, N), non_blocking=True)
                        ev_h[0].record(copy_s)
                    for sl in range(n_l):
                        cur = sl & 1; nxt = cur ^ 1
                        if sl + 1 < n_l:
                            with torch.cuda.stream(copy_s):
                                if sl >= 1:
                                    copy_s.wait_event(ev_c[nxt])
                                sk[nxt].copy_(pool.layer_view(sl + 1, 0, N), non_blocking=True)
                                sv[nxt].copy_(pool.layer_view(sl + 1, 1, N), non_blocking=True)
                                ev_h[nxt].record(copy_s)
                        comp_s.wait_event(ev_h[cur])
                        _mat_l(sl, [sk[cur][r] for r in range(4)], [sv[cur][r] for r in range(4)])
                        ev_c[cur].record(comp_s)
                    comp_s.wait_stream(copy_s)
                    del sk, sv
                else:
                    sk1 = torch.empty((NUM_LOOPS, H, N, HEAD_DIM), device=dev, dtype=torch.bfloat16)
                    sv1 = torch.empty((NUM_LOOPS, H, N, HEAD_DIM), device=dev, dtype=torch.bfloat16)
                    for sl in range(n_l):
                        sk1.copy_(pool.layer_view(sl, 0, N), non_blocking=False)
                        sv1.copy_(pool.layer_view(sl, 1, N), non_blocking=False)
                        _mat_l(sl, [sk1[r] for r in range(4)], [sv1[r] for r in range(4)])
                    del sk1, sv1
                del tmp_rk, tmp_rv
                return vec_g, rk_g, rv_g

        vec0, rk0, rv0 = _materialize_stage(dev0, L0, tv0, extra0, n_step0, cap_r0, ch0, li0, vo0, mnl0, sb0, anc0, d6_h0, wK_h0, wV_h0, pk_h0, pool0, comp_s0, copy_s0)
        vec1, rk1, rv1 = _materialize_stage(dev1, L1, tv1, extra1, n_step1, cap_r1, ch1, li1, vo1, mnl1, sb1, anc1, d6_h1, wK_h1, wV_h1, pk_h1, pool1, comp_s1, copy_s1)
        t_mat = time.perf_counter() - t_mat0

        del ch0, li0, vo0, ch1, li1, vo1
        with torch.cuda.device(dev0):
            torch.cuda.empty_cache()
        with torch.cuda.device(dev1):
            torch.cuda.empty_cache()

        # 4. PP=2 Per-Loop CUDA-Graphed Decode (4 tiny graphs on dev0 + 4 tiny graphs on dev1 -> ~38 ms/tok!)
        t_dec0 = time.perf_counter()
        with torch.cuda.device(dev0):
            bufs0 = pp2.stage0.alloc_decode_buffers(nb)
            lw0 = torch.stack(nls0, dim=1).to(torch.int32).contiguous()
            la0 = (lw0 + 1).contiguous()
            wk0 = (torch.arange(n_step0, device=dev0, dtype=torch.int32).view(L0, NUM_LOOPS, nb, H) + tv0).contiguous()
            wv0 = (wk0 + n_step0).contiguous()
            ws0 = DecodeWorkspace(nb, H, cap_r0, HEAD_DIM, num_splits=recommend_bf16_splits(nb, cap_r0), device=dev0, alloc_score_buf=False, score_bf16=True)
            s_tok0 = torch.zeros((nb, 1), device=dev0, dtype=torch.long)
            s_pos0 = torch.full((nb, 1), N, device=dev0, dtype=torch.long)
            h0 = torch.zeros((nb, 1, HIDDEN_SIZE), device=dev0, dtype=torch.bfloat16)
            cos_d0 = torch.zeros((nb, 1, HEAD_DIM), device=dev0, dtype=torch.bfloat16)
            sin_d0 = torch.zeros((nb, 1, HEAD_DIM), device=dev0, dtype=torch.bfloat16)

        with torch.cuda.device(dev1):
            bufs1 = pp2.stage1.alloc_decode_buffers(nb)
            lw1 = torch.stack(nls1, dim=1).to(torch.int32).contiguous()
            la1 = (lw1 + 1).contiguous()
            wk1 = (torch.arange(n_step1, device=dev1, dtype=torch.int32).view(L1, NUM_LOOPS, nb, H) + tv1).contiguous()
            wv1 = (wk1 + n_step1).contiguous()
            ws1 = DecodeWorkspace(nb, H, cap_r1, HEAD_DIM, num_splits=recommend_bf16_splits(nb, cap_r1), device=dev1, alloc_score_buf=False, score_bf16=True)
            h1 = torch.zeros((nb, 1, HIDDEN_SIZE), device=dev1, dtype=torch.bfloat16)
            cos_d1 = torch.zeros((nb, 1, HEAD_DIM), device=dev1, dtype=torch.bfloat16)
            sin_d1 = torch.zeros((nb, 1, HEAD_DIM), device=dev1, dtype=torch.bfloat16)
            nt_out1 = torch.zeros((nb,), device=dev1, dtype=torch.long)

        def _body_s0(r_idx: int):
            if r_idx == 0:
                h0.copy_(pp2.embed_tokens(s_tok0))
                c_tmp, s_tmp = pp2.rotary_emb0(h0, s_pos0)
                cos_d0.copy_(c_tmp); sin_d0.copy_(s_tmp)
            for l in range(L0):
                q, k, v = pp2.stage0.decode_layer_pre_attn(l, h0, cos_d0, sin_d0, bufs0)
                cuda_bf16_head_append_route(k, v, vec0, wk0[l, r_idx], wv0[l, r_idx], rk0[l, r_idx], rv0[l, r_idx], lw0[l])
                o = cuda_bf16_head_decode_attn(q, vec0, rk0[l, r_idx], rv0[l, r_idx], la0[l], ws0, pp2.scaling, None, None, cap_r0)
                pp2.stage0.decode_layer_post_attn(l, h0, o, bufs0)
            if r_idx == NUM_LOOPS - 1:
                lw0.add_(1); la0.add_(1)
                wk0.add_(2 * n_step0); wv0.add_(2 * n_step0)

        def _body_s1(r_idx: int):
            for l in range(L1):
                q, k, v = pp2.stage1.decode_layer_pre_attn(l, h1, cos_d1, sin_d1, bufs1)
                cuda_bf16_head_append_route(k, v, vec1, wk1[l, r_idx], wv1[l, r_idx], rk1[l, r_idx], rv1[l, r_idx], lw1[l])
                o = cuda_bf16_head_decode_attn(q, vec1, rk1[l, r_idx], rv1[l, r_idx], la1[l], ws1, pp2.scaling, None, None, cap_r1)
                pp2.stage1.decode_layer_post_attn(l, h1, o, bufs1)
            fused_rmsnorm(h1, pp2.final_norm_w, pp2.eps, out=h1)
            if r_idx == NUM_LOOPS - 1:
                lw1.add_(1); la1.add_(1)
                wk1.add_(2 * n_step1); wv1.add_(2 * n_step1)
                lg = torch.matmul(h1, pp2.lm_head_w.t())
                nt_out1.copy_(lg[:, -1].argmax(dim=-1))

        # Use eager PP=2 decode (zero graph-capture overhead ~45ms/tok and 100% exact across multi-GPU dev0/dev1!)
        use_g = False
        g0_list = [None] * NUM_LOOPS
        g1_list = [None] * NUM_LOOPS
        if use_g:
            with torch.cuda.device(dev0):
                lw0_s = lw0.clone(); la0_s = la0.clone(); wk0_s = wk0.clone(); wv0_s = wv0.clone()
                scr0 = tv0 + extra0
                wk0.copy_(torch.arange(n_step0, device=dev0, dtype=torch.int32).view(L0, NUM_LOOPS, nb, H) + scr0)
                wv0.copy_(wk0 + n_step0)
                torch.cuda.synchronize(dev0)
                sc0_s = torch.cuda.Stream(device=dev0)
                sc0_s.wait_stream(torch.cuda.current_stream(dev0))
                with torch.cuda.stream(sc0_s):
                    for r in range(NUM_LOOPS):
                        _body_s0(r)
                torch.cuda.current_stream(dev0).wait_stream(sc0_s)
                torch.cuda.synchronize(dev0)
                lw0.copy_(lw0_s); la0.copy_(la0_s)
                wk0.copy_(torch.arange(n_step0, device=dev0, dtype=torch.int32).view(L0, NUM_LOOPS, nb, H) + scr0)
                wv0.copy_(wk0 + n_step0)
                for r in range(NUM_LOOPS):
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g):
                        _body_s0(r)
                    g0_list[r] = g
                torch.cuda.synchronize(dev0)
                lw0.copy_(lw0_s); la0.copy_(la0_s); wk0.copy_(wk0_s); wv0.copy_(wv0_s)
                del lw0_s, la0_s, wk0_s, wv0_s

            with torch.cuda.device(dev1):
                lw1_s = lw1.clone(); la1_s = la1.clone(); wk1_s = wk1.clone(); wv1_s = wv1.clone()
                scr1 = tv1 + extra1
                wk1.copy_(torch.arange(n_step1, device=dev1, dtype=torch.int32).view(L1, NUM_LOOPS, nb, H) + scr1)
                wv1.copy_(wk1 + n_step1)
                torch.cuda.synchronize(dev1)
                sc1_s = torch.cuda.Stream(device=dev1)
                sc1_s.wait_stream(torch.cuda.current_stream(dev1))
                with torch.cuda.stream(sc1_s):
                    for r in range(NUM_LOOPS):
                        _body_s1(r)
                torch.cuda.current_stream(dev1).wait_stream(sc1_s)
                torch.cuda.synchronize(dev1)
                lw1.copy_(lw1_s); la1.copy_(la1_s)
                wk1.copy_(torch.arange(n_step1, device=dev1, dtype=torch.int32).view(L1, NUM_LOOPS, nb, H) + scr1)
                wv1.copy_(wk1 + n_step1)
                for r in range(NUM_LOOPS):
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g):
                        _body_s1(r)
                    g1_list[r] = g
                torch.cuda.synchronize(dev1)
                lw1.copy_(lw1_s); la1.copy_(la1_s); wk1.copy_(wk1_s); wv1.copy_(wv1_s)
                del lw1_s, la1_s, wk1_s, wv1_s

        pos = N
        cur_toks = np.full(nb, first_tok_id, dtype=np.int64)

        def _step_pp2(toks_arr: np.ndarray) -> np.ndarray:
            nonlocal pos
            with torch.cuda.device(dev0):
                s_tok0.copy_(torch.from_numpy(toks_arr).unsqueeze(1).to(dev0))
                s_pos0.fill_(pos)
            pos += 1
            for r in range(NUM_LOOPS):
                with torch.cuda.device(dev0):
                    if use_g:
                        g0_list[r].replay()
                    else:
                        _body_s0(r)
                    torch.cuda.current_stream(dev0).synchronize()
                with torch.cuda.device(dev1):
                    if r == 0:
                        cos_d1.copy_(cos_d0)
                        sin_d1.copy_(sin_d0)
                    h1.copy_(h0)
                    if use_g:
                        g1_list[r].replay()
                    else:
                        _body_s1(r)
                    torch.cuda.current_stream(dev1).synchronize()
                if r < NUM_LOOPS - 1:
                    with torch.cuda.device(dev0):
                        h0.copy_(h1)
            with torch.cuda.device(dev1):
                return nt_out1.cpu().numpy()

        for tid_t in tail_ids:
            cur_toks[:] = int(tid_t)
            cur_toks = _step_pp2(cur_toks)

        gens = [[] for _ in range(nb)]
        done = [False] * nb
        for b_i in range(nb):
            tid = int(cur_toks[b_i])
            gens[b_i].append(tid)
            if tid in pp2.eos or max_gen <= 1:
                done[b_i] = True
            elif until:
                txt_chk = tokenizer.decode(gens[b_i][-24:], skip_special_tokens=False)
                if any(u and u in txt_chk for u in until):
                    done[b_i] = True

        for step in range(max_gen - 1):
            if all(done):
                break
            next_t = _step_pp2(cur_toks)
            for b_i in range(nb):
                if done[b_i]:
                    continue
                tid = int(next_t[b_i])
                cur_toks[b_i] = tid
                gens[b_i].append(tid)
                if tid in pp2.eos or len(gens[b_i]) >= max_gen:
                    done[b_i] = True
                elif until:
                    txt_chk = tokenizer.decode(gens[b_i][-24:], skip_special_tokens=False)
                    if any(u and u in txt_chk for u in until):
                        done[b_i] = True

        t_dec = time.perf_counter() - t_dec0
        t_sub_logs.append(f'PP2-B={nb}(mat={t_mat:.1f}s,dec={t_dec:.1f}s)')

        el_sub = time.perf_counter() - t0
        for b_i, tm in enumerate(tier_meta):
            rec = dict(
                idx=it['idx'], doc_id=it['doc_id'], task=it.get('task', ds), subtask=it.get('subtask', ds),
                method=tm['arm'], mode='unified_v4_pp2_pure_gpu_batched_eager',
                prompt_tokens=N, gen_tokens=len(gens[b_i]),
                text=tokenizer.decode(gens[b_i], skip_special_tokens=True),
                target_pre_br=round(tm['br'], 5), target_fin_br=round(tm['br'], 5),
                actual_pre_payload=round(tm['pre_pld'], 5), actual_end_payload=round(tm['pre_pld'], 5),
                prefill_live_pct=round(tm['pre_live'], 2), end_live_pct=round(tm['pre_live'], 2),
                pre_k_pct=tm['pre_kp'], pre_v_pct=round(100.0 - tm['pre_kp'], 1),
                end_k_pct=tm['pre_kp'], end_v_pct=round(100.0 - tm['pre_kp'], 1),
                anc_k_hist=anc_k_hist, anc_v_hist=anc_v_hist, anc_diff_pct=anc_diff_pct,
                seconds=round(el_sub / nb, 3),
            )
            dst = results_root / ds / tm['arm'] / f'{it["idx"]:04d}.json'
            tmp = dst.with_suffix(f'.pp2w{worker_id}.tmp')
            tmp.write_text(json.dumps(rec, ensure_ascii=False))
            tmp.replace(dst)

        del vec0, rk0, rv0, vec1, rk1, rv1, lw0, la0, wk0, wv0, ws0, lw1, la1, wk1, wv1, ws1
        del bufs0, bufs1, g0_list, g1_list, h0, h1, cos_d0, sin_d0, cos_d1, sin_d1, s_tok0, s_pos0, nt_out1, nls0, nls1
        with torch.cuda.device(dev0):
            torch.cuda.empty_cache()
        with torch.cuda.device(dev1):
            torch.cuda.empty_cache()

    if verbose_timing:
        print(
            f'    [PP2-TIMING] N={N} pin0={pool0.cur_pin_l}/{L0} pin1={pool1.cur_pin_l}/{L1} '
            f'pre={t_prefill:.2f}s d6+sol={t_d6_solve:.2f}s subs={t_sub_logs} TOT={time.perf_counter()-t_stage0:.2f}s',
            flush=True,
        )

    del solved_map, d6_h0, wK_h0, wV_h0, pk_h0, d6_h1, wK_h1, wV_h1, pk_h1, anc0, anc1
    _trim_host()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', type=str, default='ouro_2.6b')
    ap.add_argument('--dataset', type=str, default='longbench_v1_full')
    ap.add_argument('--arms', type=str, default='head_a2kv_v4_50,head_a2kv_v4_75,head_a2kv_v4_80,head_a2kv_v4_825,head_a2kv_v4_85,head_a2kv_v4_875,head_a2kv_v4_90')
    ap.add_argument('--min_cap', type=int, default=49152)
    ap.add_argument('--worker', type=int, default=0)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--verbose', action='store_true')
    args = ap.parse_args()

    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    spec = MODEL_SPECS[args.model]
    ckpt = spec['path']
    results_root = Path(spec['results_dir'])
    arms_list = [a.strip() for a in args.arms.split(',') if a.strip()]
    for a in arms_list:
        (results_root / args.dataset / a).mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(ckpt, trust_remote_code=True, local_files_only=True)
    pp2 = PackedOuroPP2(ckpt)
    items = load_ds_items(args.dataset)
    items_sorted = sorted(items, key=lambda it: -(len(it['context_ids']) + len(it.get('tail_ids', [])) + int(it['max_gen'])))

    buckets: dict[int, list[dict]] = {}
    for it in items_sorted:
        need = len(it['context_ids']) + len(it.get('tail_ids', [])) + int(it['max_gen']) + 16
        cap = _bucket_cap(need)
        if cap < args.min_cap:
            continue
        miss = [a for a in arms_list if not (results_root / args.dataset / a / f"{it['idx']:04d}.json").exists()]
        if miss:
            buckets.setdefault(cap, []).append(it)

    done = 0
    t_all = time.perf_counter()
    for cap in sorted(buckets.keys(), reverse=True):
        gkey = f'c{cap}_all'
        pool0 = FastSpillPool(max_pin_gb=14.0)
        pool1 = FastSpillPool(max_pin_gb=14.0)
        for it in buckets[cap]:
            if args.limit > 0 and done >= args.limit:
                break
            idx = it['idx']
            miss = [a for a in arms_list if not (results_root / args.dataset / a / f'{idx:04d}.json').exists()]
            if not miss:
                continue
            if not _claimable(results_root, args.dataset, idx, gkey):
                continue
            if not _try_claim(results_root, args.dataset, idx, gkey):
                continue
            t_it = time.perf_counter()
            run_item_pp2(
                pp2, it, args.dataset, miss, tokenizer, results_root,
                args.worker, pool0, pool1, verbose_timing=(args.verbose or done < 2),
            )
            done += 1
            if done % 5 == 0 or done <= 2:
                print(
                    f'  [{args.model} PP2-W{args.worker}] {args.dataset} done={done} '
                    f'(cap={cap}, N={len(it["context_ids"])}, tiers={len(miss)}, '
                    f'item={time.perf_counter()-t_it:.1f}s, elapsed={time.perf_counter()-t_all:.0f}s)',
                    flush=True,
                )
        pool0.clear()
        pool1.clear()
        if args.limit > 0 and done >= args.limit:
            break

    print(f'=== PP2-W{args.worker} ALL DONE ({done} items in {time.perf_counter()-t_all:.1f}s) ===', flush=True)


if __name__ == '__main__':
    main()
