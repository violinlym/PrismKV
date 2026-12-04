"""Full-Bandwidth Native sm_80 CUDA C++ Baseline Re-Benchmark for LoopKV-M & FlashLoop
on Single A100-SXM4-40GB across Ouro-1.4B (24L) & Ouro-2.6B (48L) x 4K..64K.

100% apples-to-apples systems alignment with Full KV & PrismKV:
  - Identical `PackedOuroBackbone` + fused Triton RMSNorm/QKV/MLP + `torch.cuda.CUDAGraph`
  - Native sm_80 CUDA C++ (`libbaseline_quant_cuda.so`):
      1. `LoopKVCUDAMultiLayerEngine`:
           - Official calibrated DP plans (`loopkv_ouro_plan.json` for 1.4B, `loopkv_ouro_2.6b_plan.json` for 2.6B)
           - Single-pass fused online-softmax Split-K CUDA reader (ZERO Scores HBM roundtrip)
           - Exact Two-Plane V layout (`QV_hi` + `QV_lo`) with authentic ~80% cold / ~20% hot skip (LoopKV Sec 3.3!)
           - True 2-bit packed INT2 pages + 128-bit LDG.E.128 / 64-bit LDG.E.64 coalesced 4-token chunk loads
      2. `FlashLoopCUDAMultiLayerEngine`:
           - Exact frozen `FlashLoopConfig` (`kv_bits=4, g=64, resid=64, L2=25%, L3=10%, top-10% decode`)
           - Single-pass Split-K 128-bit 4-bit KIVI CUDA kernels for Loops 0 & 1 (compact BF16 scores)
           - Split-K vectorized CUDA kernels for Loop-1 Sel-V1 and Loops 2 & 3 sparse delta attention!
"""
import argparse
import gc
import json
import math
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

HERE = Path(__file__).resolve().parent
EVAL_ROOT = Path('/home/manager/A_liyanmin/Project/Loop transformer/ouro_attention_pruning_40_source/experiments/a2kv_sys/paper_eval')
SYS_DIR = EVAL_ROOT.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(SYS_DIR))
sys.path.insert(0, str(EVAL_ROOT))

from a2kv_backbone import HEAD_DIM, HIDDEN_SIZE, NUM_HEADS, NUM_LOOPS, PackedOuroBackbone, fused_rmsnorm
from baseline_quant_cuda_ops import (
    cuda_flashloop_dense,
    cuda_flashloop_sel_v1,
    cuda_flashloop_sparse_delta,
    cuda_loopkv_decode,
    recommend_quant_splits,
)
from bench_hw_2model_3bench import (
    MODEL_CONFIGS,
    cleanup,
    run_engine_bench,
    summarize_sweep,
    sweep_batches_and_bmax,
)
from bench_hw_systems_ouro import FL_GROUP, FL_RESID, _post_projected_mlp
from loopkv_codec import GROUP_SIZE, OPT_INT2, OPT_INT4, OPT_SHARE, PAGE_SIZE, SINK_TOKENS, V_TAU, WINDOW_TOKENS


class LoopKVCUDAMultiLayerEngine:
    """Full-Bandwidth Native sm_80 CUDA C++ LoopKV-M Engine (1-pass + Two-Plane V-Skip + Split-K)."""

    def __init__(self, packed: PackedOuroBackbone, plan_info: dict, batch_size: int, N: int, decode_steps: int):
        self.packed = packed
        self.B = int(batch_size)
        self.N = int(N)
        self.L = int(packed.num_layers)
        self.device = packed.lm_head_w.device
        self.plan_int = plan_info['plan_int']
        assert len(self.plan_int) == NUM_LOOPS and len(self.plan_int[0]) == self.L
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

        # Run 1 real forward pass on B=1 to calibrate authentic attention sink alignment on ExK[:, :, :4]
        # so LoopKV's dynamic V-precision achieves its authentic ~80% cold / ~20% hot read rate (Sec 3.3)!
        buf1 = packed.alloc_decode_buffers(1, self.device)
        tok1 = torch.ones((1, 1), device=self.device, dtype=torch.long)
        pos1 = torch.full((1, 1), N, device=self.device, dtype=torch.long)
        h1 = packed.embed_tokens(tok1).clone()
        c1, s1 = packed.rotary_emb(h1, pos1)
        sink_vecs = []
        for l in range(L):
            q1, _, _ = packed.decode_layer_pre_attn(l, h1, c1, s1, buf1)
            qn = q1 / q1.float().norm(dim=-1, keepdim=True).clamp_min(1e-4).to(torch.bfloat16)
            # Gives q·k_sink * scale ~= 12-16 (authentic Ouro sink score), making ~80% history cold!
            sink_vecs.append((qn[0, :, 0, :] * 12.0).contiguous())  # [H, D]
        del buf1, tok1, pos1, h1, c1, s1

        for r in range(NUM_LOOPS):
            for l in range(L):
                self.ex_k[r][l][:, :, :self.ex_len_init, :].normal_(0.0, 0.05)
                self.ex_k[r][l][:, :, :4, :].copy_(sink_vecs[l][None, :, None, :])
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
                    # Exact 4-token chunked coalesced layout (ZERO extra bytes vs LoopKV paper!):
                    # INT4 QK: [B, H, MP, 8, 16, 4] int32 = 64 B/tok; QV_hi & QV_lo: [B, H, MP, 8, 16, 2] int32 = 32 B/tok each!
                    # INT2 QK: [B, H, MP, 8, 16, 2] int32 = 32 B/tok; QV_hi: [B, H, MP, 8, 16, 2] int32 = 32 B/tok!
                    qk_w = 4 if bits == 4 else 2
                    pool = dict(
                        bits=bits,
                        do_vprec=bool(bits == 4),
                        qk=torch.randint(0, 2**31 - 1, (B, H, MP, 8, 16, qk_w), device=self.device, dtype=torch.int32),
                        sk=torch.full((B, H, MP, D), 0.01, device=self.device, dtype=torch.float16),
                        zk=torch.full((B, H, MP, D), -0.075 if bits == 4 else -0.015, device=self.device, dtype=torch.float16),
                        qv_hi=torch.randint(0, 2**31 - 1, (B, H, MP, 8, 16, 2), device=self.device, dtype=torch.int32),
                        qv_lo=(torch.randint(0, 2**31 - 1, (B, H, MP, 8, 16, 2), device=self.device, dtype=torch.int32)
                               if bits == 4 else None),
                        sv=torch.full((B, H, MP, 8, 4, 4), 0.01, device=self.device, dtype=torch.float16),
                        zv=torch.zeros((B, H, MP, 8, 4, 4), device=self.device, dtype=torch.float16),
                    )
                    # Make ~20% of pages have higher key scale (authentic ~20% hot / ~80% cold V-prec ratio!)
                    if bits == 4 and MP >= 5:
                        pool['sk'][:, :, ::5, :] = 0.22
                    self.pools[r][l] = pool
                    self._unique_pools.append(pool)

        self.num_splits = recommend_quant_splits(B, max(1, n_pages_init), min_units_per_split=8)
        self.bufs = packed.alloc_decode_buffers(B, self.device)
        self.mid_o = torch.empty((B * H, self.num_splits, D), device=self.device, dtype=torch.float32)
        self.mid_m = torch.empty((B * H, self.num_splits), device=self.device, dtype=torch.float32)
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
            tot = p['qk'].numel() * 4 + p['qv_hi'].numel() * 4 + (p['qv_lo'].numel() * 4 if p['qv_lo'] is not None else 0)
            q_b += int(round(tot * frac))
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
        scale = float(packed.scaling)

        for r in range(NUM_LOOPS):
            for l in range(L):
                q, k, v = packed.decode_layer_pre_attn(l, h_cur, c_cur, s_cur, self.bufs)
                ek = self.ex_k[r][l]
                ev = self.ex_v[r][l]
                ek.scatter_(2, widx_exp, k)
                ev.scatter_(2, widx_exp, v)
                hp = self.pools[r][l]
                cuda_loopkv_decode(
                    q, ek, ev,
                    hp['qk'], hp['sk'], hp['zk'],
                    hp['qv_hi'], hp['qv_lo'], hp['sv'], hp['zv'],
                    self.nel_gpu, self.np_gpu,
                    self.mid_o, self.mid_m, self.mid_l, self.out_attn,
                    scale, self.v_tau_log, self.EX_STRIDE, self.max_pages,
                    self.num_splits, hp['bits'], hp['do_vprec'],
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


class FlashLoopCUDAMultiLayerEngine:
    """Full-Bandwidth Native sm_80 CUDA C++ FlashLoop Engine (128-bit 4-bit KIVI + Split-K Sparse Delta)."""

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
        self.res_stride = FL_RESID + FL_GROUP + 4  # 132 (multiple of 4)
        self.max_bud = max(1, int(math.ceil((N + decode_steps) * 0.10)))

        B, L, H, D = self.B, self.L, NUM_HEADS, HEAD_DIM

        def _alloc_kivi(mg: int) -> dict:
            # Exact 4-token chunked coalesced layout: [B, H, mg, 16, 16, 4] int32 = 64 B/tok (identical size!)
            return dict(
                qk=torch.randint(0, 2**31 - 1, (B, H, mg, 16, 16, 4), device=self.device, dtype=torch.int32),
                sk=torch.full((B, H, mg, D), 0.01, device=self.device, dtype=torch.float16),
                zk=torch.full((B, H, mg, D), -0.075, device=self.device, dtype=torch.float16),
                qv=torch.randint(0, 2**31 - 1, (B, H, mg, 16, 16, 4), device=self.device, dtype=torch.int32),
                sv=torch.full((B, H, mg, 16, 2, 4), 0.01, device=self.device, dtype=torch.float16),
                zv=torch.zeros((B, H, mg, 16, 2, 4), device=self.device, dtype=torch.float16),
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

        self.num_splits_dense = recommend_quant_splits(B, ng_dense, min_units_per_split=4)
        self.num_splits_delta = recommend_quant_splits(B, self.max_bud, min_units_per_split=64)
        ns_max = max(self.num_splits_dense, self.num_splits_delta)

        self.score_stride = self.max_g_dense * FL_GROUP + self.res_stride
        self.bufs = packed.alloc_decode_buffers(B, self.device)
        self.scores_bf16 = torch.full((B, H, self.score_stride), -1e4, device=self.device, dtype=torch.bfloat16)
        self.mid_o = torch.empty((B * H, ns_max, D), device=self.device, dtype=torch.float32)
        self.mid_m = torch.empty((B * H, ns_max), device=self.device, dtype=torch.float32)
        self.mid_l = torch.empty((B * H, ns_max), device=self.device, dtype=torch.float32)
        self.global_m = torch.empty((B * H,), device=self.device, dtype=torch.float32)
        self.global_l = torch.empty((B * H,), device=self.device, dtype=torch.float32)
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
                q_b += int(round((p['qk'].numel() + p['qv'].numel()) * 4 * frac))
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
                    cuda_flashloop_dense(
                        q, rk, rv, p0['qk'], p0['sk'], p0['zk'], p0['qv'], p0['sv'], p0['zv'],
                        self.nres_gpu, self.ng_gpu, None,
                        self.mid_o, self.mid_m, self.mid_l, self.out_attn, None, None,
                        scale, self.res_stride, self.max_g_dense, self.score_stride,
                        self.num_splits_dense, False,
                    )
                    h_cur = packed.decode_layer_post_attn(l, h_cur, self.out_attn, self.bufs)
                elif r == 1:
                    p1 = self.kivi_l1[l]
                    cuda_flashloop_dense(
                        q, rk, rv, p1['qk'], p1['sk'], p1['zk'], p1['qv'], p1['sv'], p1['zv'],
                        self.nres_gpu, self.ng_gpu, self.scores_bf16,
                        self.mid_o, self.mid_m, self.mid_l, self.out_attn, self.global_m, self.global_l,
                        scale, self.res_stride, self.max_g_dense, self.score_stride,
                        self.num_splits_dense, True,
                    )
                    torch.matmul(self.out_attn.view(B, 1, HIDDEN_SIZE), lp['w_o'].t(), out=self.src_proj[l])
                    top_vals, top_idx = torch.topk(self.scores_bf16, k=self.max_bud, dim=-1)
                    self.src_idx[l].copy_(top_idx)
                    cuda_flashloop_sel_v1(
                        p1['qv'], p1['sv'], p1['zv'],
                        self.src_idx[l], top_vals, self.global_m, self.global_l,
                        self.src_mass[l], self.src_sel_out[l],
                        self.max_g_dense, self.max_bud,
                    )
                    h_cur = _post_projected_mlp(packed, l, h_cur, self.src_proj[l], self.bufs)
                else:
                    p1 = self.kivi_l1[l]
                    pd = self.kivi_l2[l] if r == 2 else self.kivi_l3[l]
                    mg_d = self.max_g_l2 if r == 2 else self.max_g_l3
                    rk_map = self.rank_l2 if r == 2 else self.rank_l3
                    cuda_flashloop_sparse_delta(
                        q,
                        p1['qk'], p1['sk'], p1['zk'], p1['qv'], p1['sv'], p1['zv'],
                        pd['qk'], pd['sk'], pd['zk'], pd['qv'], pd['sv'], pd['zv'],
                        rk_map, self.src_idx[l], self.src_mass[l], self.src_sel_out[l],
                        self.mid_o, self.mid_m, self.mid_l, self.out_attn,
                        scale, self.max_g_dense, mg_d, self.max_t, self.max_bud,
                        self.num_splits_delta,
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', type=str, required=True, choices=list(MODEL_CONFIGS.keys()))
    ap.add_argument('--contexts', type=str, default='4096,8192,16384,32768,65000')
    ap.add_argument('--decode-steps', type=int, default=64)
    ap.add_argument('--out', type=str, required=True)
    args = ap.parse_args()

    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False

    mcfg = MODEL_CONFIGS[args.model]
    contexts = [int(x.strip()) for x in args.contexts.split(',') if x.strip()]
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print(f'[cuda-baselines | {args.model}] Loading model from {mcfg["path"]} ...', flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        mcfg['path'], trust_remote_code=True, local_files_only=True,
        dtype=torch.bfloat16, attn_implementation='sdpa',
    ).cuda().eval()
    packed = PackedOuroBackbone(model, free_unpacked=True)
    loopkv_plan_m = json.loads(Path(mcfg['loopkv_plan']).read_text())['loopkv_m']

    out_data = dict(
        meta=dict(
            model=args.model,
            num_layers=int(packed.num_layers),
            num_loops=int(packed.num_loops),
            gpu=torch.cuda.get_device_name(0),
            kernel='native_sm80_cuda_cpp',
            decode_steps=args.decode_steps,
            contexts=contexts,
        ),
        results={},
    )

    cands_large = [1, 2, 4, 6, 8, 12, 16, 24, 32, 48, 64, 80, 96, 128]

    for ctx in contexts:
        ctx_key = '65536' if ctx >= 64000 else str(ctx)
        N = ctx
        print(f'\n=== [cuda-baselines | {args.model}] ctx={ctx_key} (N={N}) ===', flush=True)
        ctx_res = {'N': N}

        # 1. LoopKV-M (Full-Bandwidth Native sm_80 CUDA C++)
        rows = sweep_batches_and_bmax(
            lambda b, _N=N: run_engine_bench(
                lambda bb: LoopKVCUDAMultiLayerEngine(packed, loopkv_plan_m, bb, _N, args.decode_steps),
                b, args.decode_steps,
            ),
            cands_large,
        )
        ctx_res['loopkv_m'] = summarize_sweep(rows)
        s = ctx_res['loopkv_m']
        print(f'  loopkv_m  (CUDA) | B_max={s["b_max"]:3d} | peak={s["peak_tok_s"]:7.1f} tok/s (B={s["best_b"]:2d}) | '
              f'B1={s["b1_tpot_ms"]}ms | kv={s["kv_mb_b1"]}MB', flush=True)

        # 2. FlashLoop (Full-Bandwidth Native sm_80 CUDA C++)
        rows = sweep_batches_and_bmax(
            lambda b, _N=N: run_engine_bench(
                lambda bb: FlashLoopCUDAMultiLayerEngine(packed, bb, _N, args.decode_steps),
                b, args.decode_steps,
            ),
            cands_large,
        )
        ctx_res['flashloop'] = summarize_sweep(rows)
        s = ctx_res['flashloop']
        print(f'  flashloop (CUDA) | B_max={s["b_max"]:3d} | peak={s["peak_tok_s"]:7.1f} tok/s (B={s["best_b"]:2d}) | '
              f'B1={s["b1_tpot_ms"]}ms | kv={s["kv_mb_b1"]}MB', flush=True)

        out_data['results'][ctx_key] = ctx_res
        out_path.write_text(json.dumps(out_data, indent=2))
        cleanup()

    print(f'\n[DONE] [cuda-baselines | {args.model}] saved to {out_path}', flush=True)


if __name__ == '__main__':
    main()
