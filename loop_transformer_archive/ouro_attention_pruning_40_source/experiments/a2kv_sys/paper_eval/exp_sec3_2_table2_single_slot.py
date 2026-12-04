"""Paper Section 3.2 Table 2: Unified Single-Slot (Centroid vs. Exact) One-Sided Cross-Loop Probe.

Evaluates Ouro-1.4B (R=4) and Ouro-2.6B (R=4) on the exact same 64 GSM8K sequences
(27,288 valid tokens, 6,656 answer-generation tokens; seed=42, max_seq=512; single
Teacher-Forcing forward pass, no autoregressive generation).

Consistency with Section 3.1 Table 1 (`exp_sec3_1_table1_fast.py`):
  - Post-RoPE KV replacement (`q, k = _apply_rope(q, k, cos, sin)` before caching/compression).
  - Causal attention mass W_full[l][r, h, i] = sum_{t=i}^{N-1} A^{(r)}_{l, h, t, i}
    with strict causal masking (no future-token leakage in softmax), identical to
    `a2kv_prefill_attn_with_stats`.
  - Normalized cross-loop weights:
      omega[r, h, i] = W[r, h, i] / max(sum_{r'=0}^3 W[r', h, i], 1e-12).
  - End-to-end causal teacher-forcing forward pass (`_causal_past_attn`): token t attends
    to strictly past s < t via compressed (K_hat, V_hat) and to itself s == t via its
    freshly computed (K_cur, V_cur).

Configurations (1 sanity check + 6 single-slot experiments):
  0. full_kv                     (4:4) : Sanity check (state_drift == 0.0, logit_kl < 1e-9)
  1. centroid_k_full_v           (1:4) : K = sum_r omega_r K_r (bf16), V = Full
  2. exact_k_m1_4loop_avg_full_v (1:4) : 4 independent runs keeping single loop r in {0,1,2,3} K, arithmetic mean
  3. exact_k_m1_attnsel_full_v   (1:4) : Per-token dynamic r* = argmax_r omega_r exact K, V = Full
  4. full_k_centroid_v           (4:1) : K = Full, V = sum_r omega_r V_r (bf16) with identical omega_r
  5. full_k_exact_v_m1_4loop_avg (4:1) : 4 independent runs keeping single loop r in {0,1,2,3} V, arithmetic mean
  6. full_k_exact_v_m1_attnsel   (4:1) : K = Full, per-token dynamic r* = argmax_r omega_r exact V

Metrics (strictly 2 metrics):
  1. state_drift : Mean 1 - cos(X^{(r)}, X_hat^{(r)}) over all layers, heads, loops r=0..3,
                   and all valid tokens (K drift for Exps 1-3, V drift for Exps 4-6, 0.0 for Exp 0).
  2. logit_kl    : Forward KL(P_full || P_comp) in nats (FP32 log_softmax), reporting both
                   `all_tokens_kl` and `gen_only_kl`.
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
from a2kv_engine import _apply_rope
from a2kv_kernels import a2kv_prefill_attn_with_stats
from datasets import MODEL_DIR as OURO_14B_DIR
from exp_sec3_2_logit_kl import _causal_past_attn, _load_64_sequences
from profile_loopkv_multi import MODEL_REGISTRY

OUT_DIR = HERE / 'sec3_probes'
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _eval_teacher_forcing_pass(
    packed: PackedOuroBackbone,
    L: int,
    h_emb: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    k_cache: list[torch.Tensor],
    v_cache: list[torch.Tensor],
    scaling: float,
    tril_strict: torch.Tensor,
    diag_mask: torch.Tensor,
    log_p_full: torch.Tensor,
    prompt_len: int,
) -> tuple[float, float]:
    """Run one end-to-end causal Teacher-Forcing forward pass and return (kl_all_sum, kl_gen_sum) in nats."""
    N = h_emb.shape[1]
    hc = h_emb.clone()
    for r in range(NUM_LOOPS):
        for l in range(L):
            q, k, v = packed.prefill_qkv(l, hc)
            q, k = _apply_rope(q, k, cos, sin)
            o = _causal_past_attn(
                q, k, v,
                k_cache[l][r:r + 1], v_cache[l][r:r + 1],
                scaling, tril_strict, diag_mask,
            )
            hc = packed.prefill_post_attn(l, hc, o)
        fused_rmsnorm(hc, packed.final_norm_w, packed.eps, out=hc)
    zc = torch.matmul(hc[0], packed.lm_head_w.t()).float()  # [N, V] fp32
    log_p_c = F.log_softmax(zc, dim=-1)
    # Forward KL(P_full || P_comp) = sum_v P_full(v) * (log P_full(v) - log P_comp(v))
    kl_all = F.kl_div(log_p_c, log_p_full, log_target=True, reduction='sum').item()
    kl_gen = (
        F.kl_div(log_p_c[prompt_len:], log_p_full[prompt_len:], log_target=True, reduction='sum').item()
        if prompt_len < N else 0.0
    )
    return kl_all, kl_gen


@torch.inference_mode()
def run_single_model(model_key: str, num_samples: int = 64, seed: int = 42, max_seq: int = 512) -> dict:
    t0 = time.perf_counter()
    ckpt = str(OURO_14B_DIR) if model_key == 'ouro_1.4b' else MODEL_REGISTRY[model_key]['path']
    print(f'=== [{model_key}] Loading from {ckpt} ===', flush=True)
    tokenizer = AutoTokenizer.from_pretrained(ckpt, trust_remote_code=True, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        ckpt, trust_remote_code=True, local_files_only=True,
        dtype=torch.bfloat16, attn_implementation='sdpa',
    ).cuda().eval()
    packed = PackedOuroBackbone(model, free_unpacked=True)
    L = int(packed.num_layers)
    dev = torch.device('cuda')
    scaling = float(packed.scaling)

    seqs = _load_64_sequences(model_key, tokenizer, num_samples, seed, max_seq)
    total_tokens_expected = sum(len(s[0]) for s in seqs)
    gen_tokens_expected = sum(max(0, len(s[0]) - s[1]) for s in seqs)
    print(
        f'[{model_key}] Loaded {len(seqs)} GSM8K sequences '
        f'(total_tokens={total_tokens_expected}, gen_tokens={gen_tokens_expected}, '
        f'mean_len={total_tokens_expected / len(seqs):.2f})',
        flush=True,
    )
    if num_samples == 64 and seed == 42 and max_seq == 512:
        assert total_tokens_expected == 27288, f'Expected 27288 tokens, got {total_tokens_expected}'

    # All atomic runs (sanity + 12 atomic runs forming the 6 configs)
    ATOMIC_RUNS = [
        'full_kv',
        'centroid_k_full_v',
        'exact_k_r0_full_v',
        'exact_k_r1_full_v',
        'exact_k_r2_full_v',
        'exact_k_r3_full_v',
        'exact_k_m1_attnsel_full_v',
        'full_k_centroid_v',
        'full_k_exact_v_r0',
        'full_k_exact_v_r1',
        'full_k_exact_v_r2',
        'full_k_exact_v_r3',
        'full_k_exact_v_m1_attnsel',
    ]
    acc = {
        k: dict(drift_sum=0.0, drift_cnt=0, kl_all_sum=0.0, kl_gen_sum=0.0, n_tok=0, n_gen_tok=0)
        for k in ATOMIC_RUNS
    }

    sec31_omega_max_diff = 0.0

    for si, (ids, prompt_len) in enumerate(seqs):
        N = len(ids)
        ids_t = torch.tensor([ids], device=dev, dtype=torch.long)
        pos_ids = torch.arange(N, device=dev).unsqueeze(0)
        h_emb = packed.embed_tokens(ids_t)
        cos, sin = packed.rotary_emb(h_emb, pos_ids)

        tril_full = torch.tril(torch.ones((N, N), device=dev, dtype=torch.bool))
        tril_strict = torch.tril(torch.ones((N, N), device=dev, dtype=torch.bool), diagonal=-1)
        diag_mask = torch.eye(N, device=dev, dtype=torch.bool)

        # ---- Pass 1: Full KV baseline (capture z_full, post-RoPE K_full, V_full, causal mass W_full) ----
        K_full = [torch.empty((NUM_LOOPS, NUM_HEADS, N, HEAD_DIM), device=dev, dtype=torch.bfloat16) for _ in range(L)]
        V_full = [torch.empty((NUM_LOOPS, NUM_HEADS, N, HEAD_DIM), device=dev, dtype=torch.bfloat16) for _ in range(L)]
        W_full = [torch.empty((NUM_LOOPS, NUM_HEADS, N), device=dev, dtype=torch.float32) for _ in range(L)]
        W_sec31_chk = (
            torch.empty((NUM_LOOPS, NUM_HEADS, N), device=dev, dtype=torch.float32)
            if si == 0 else None
        )

        h = h_emb.clone()
        for r in range(NUM_LOOPS):
            for l in range(L):
                q, k, v = packed.prefill_qkv(l, h)
                q, k = _apply_rope(q, k, cos, sin)  # Post-RoPE!
                K_full[l][r].copy_(k[0])
                V_full[l][r].copy_(v[0])
                # Exact causal attention mass W[r, h, i] = sum_{t=i}^{N-1} A^{(r)}_{h, t, i}
                sc = torch.matmul(q[0].float(), k[0].float().transpose(-1, -2)) * scaling
                sc.masked_fill_(~tril_full.unsqueeze(0), float('-inf'))
                p = torch.softmax(sc, dim=-1)  # [H, N, N] fp32
                W_full[l][r].copy_(p.sum(dim=1))
                if si == 0 and l == 0:
                    _, _, mh_31 = a2kv_prefill_attn_with_stats(q, k, v, scaling, need_peak=False, return_per_head=True)
                    W_sec31_chk[r].copy_(mh_31[0].float())
                o = _causal_past_attn(q, k, v, k, v, scaling, tril_strict, diag_mask)
                h = packed.prefill_post_attn(l, h, o)
            fused_rmsnorm(h, packed.final_norm_w, packed.eps, out=h)

        if si == 0:
            w_ref = W_full[0] / W_full[0].sum(dim=0, keepdim=True).clamp_min(1e-12)
            w_31 = W_sec31_chk / W_sec31_chk.sum(dim=0, keepdim=True).clamp_min(1e-12)
            sec31_omega_max_diff = (w_ref - w_31).abs().max().item()
            print(
                f'[{model_key}] Sec3.1 weight-parity check (sample 0, layer 0): '
                f'max|omega_fp32 - omega_sec31_triton| = {sec31_omega_max_diff:.3e}',
                flush=True,
            )

        z_full = torch.matmul(h[0], packed.lm_head_w.t()).float()  # [N, V] fp32
        log_p_full = F.log_softmax(z_full, dim=-1)

        # ---- Build all single-slot compressed caches & accumulate exact token-weighted state_drift ----
        K_cen = [None] * L
        K_rs = [[None] * L for _ in range(NUM_LOOPS)]
        K_asel = [None] * L

        V_cen = [None] * L
        V_rs = [[None] * L for _ in range(NUM_LOOPS)]
        V_asel = [None] * L

        elem_cnt_layer = NUM_LOOPS * NUM_HEADS * N

        for l in range(L):
            kf = K_full[l].float()  # [4, H, N, D]
            vf = V_full[l].float()  # [4, H, N, D]
            wf = W_full[l]          # [4, H, N]

            # Identical normalized cross-loop weights omega_i^{(r)} for both K and V
            omega = wf / wf.sum(dim=0, keepdim=True).clamp_min(1e-12)  # [4, H, N]
            r_star = omega.argmax(dim=0)                               # [H, N]
            idx_exp = r_star.unsqueeze(0).unsqueeze(-1).expand(1, NUM_HEADS, N, HEAD_DIM)

            # 1. Centroid-K & 4. Centroid-V (bf16 broadcast to all 4 loops)
            kc_1 = (omega.unsqueeze(-1) * kf).sum(dim=0, keepdim=True).to(torch.bfloat16)
            vc_1 = (omega.unsqueeze(-1) * vf).sum(dim=0, keepdim=True).to(torch.bfloat16)
            K_cen[l] = kc_1.expand(NUM_LOOPS, -1, -1, -1).contiguous()
            V_cen[l] = vc_1.expand(NUM_LOOPS, -1, -1, -1).contiguous()

            # 2. Exact-K (r=0..3) & 5. Exact-V (r=0..3)
            for r0 in range(NUM_LOOPS):
                K_rs[r0][l] = K_full[l][r0:r0 + 1].expand(NUM_LOOPS, -1, -1, -1).contiguous()
                V_rs[r0][l] = V_full[l][r0:r0 + 1].expand(NUM_LOOPS, -1, -1, -1).contiguous()

            # 3. Exact-K (Attn-Sel) & 6. Exact-V (Attn-Sel)
            K_asel[l] = K_full[l].gather(0, idx_exp).expand(NUM_LOOPS, -1, -1, -1).contiguous()
            V_asel[l] = V_full[l].gather(0, idx_exp).expand(NUM_LOOPS, -1, -1, -1).contiguous()

            def _add_drift(run_key: str, x_full_bf16: torch.Tensor, x_full_f32: torch.Tensor, x_hat_bf16: torch.Tensor):
                # Exact cosine drift 1 - cos(X^{(r)}, X_hat^{(r)}) summed over all (r, h, t)
                same_vec = (x_full_bf16 == x_hat_bf16).all(dim=-1)
                cos_d = (1.0 - F.cosine_similarity(x_full_f32, x_hat_bf16.float(), dim=-1)).clamp_min(0.0)
                cos_d = torch.where(same_vec, torch.zeros_like(cos_d), cos_d)
                acc[run_key]['drift_sum'] += cos_d.sum().item()
                acc[run_key]['drift_cnt'] += elem_cnt_layer

            # Exp 0 sanity: identical cache -> genuinely verified 0.0 drift
            _add_drift('full_kv', K_full[l], kf, K_full[l])

            # Exps 1-3: K drift
            _add_drift('centroid_k_full_v', K_full[l], kf, K_cen[l])
            for r0 in range(NUM_LOOPS):
                _add_drift(f'exact_k_r{r0}_full_v', K_full[l], kf, K_rs[r0][l])
            _add_drift('exact_k_m1_attnsel_full_v', K_full[l], kf, K_asel[l])

            # Exps 4-6: V drift
            _add_drift('full_k_centroid_v', V_full[l], vf, V_cen[l])
            for r0 in range(NUM_LOOPS):
                _add_drift(f'full_k_exact_v_r{r0}', V_full[l], vf, V_rs[r0][l])
            _add_drift('full_k_exact_v_m1_attnsel', V_full[l], vf, V_asel[l])

        # ---- Pass 2: All 13 end-to-end Teacher-Forcing forward passes ----
        pass_specs = [
            ('full_kv',                   K_full,  V_full),
            ('centroid_k_full_v',         K_cen,   V_full),
            ('exact_k_r0_full_v',         K_rs[0], V_full),
            ('exact_k_r1_full_v',         K_rs[1], V_full),
            ('exact_k_r2_full_v',         K_rs[2], V_full),
            ('exact_k_r3_full_v',         K_rs[3], V_full),
            ('exact_k_m1_attnsel_full_v', K_asel,  V_full),
            ('full_k_centroid_v',         K_full,  V_cen),
            ('full_k_exact_v_r0',         K_full,  V_rs[0]),
            ('full_k_exact_v_r1',         K_full,  V_rs[1]),
            ('full_k_exact_v_r2',         K_full,  V_rs[2]),
            ('full_k_exact_v_r3',         K_full,  V_rs[3]),
            ('full_k_exact_v_m1_attnsel', K_full,  V_asel),
        ]

        n_gen = max(0, N - prompt_len)
        for run_key, kc_list, vc_list in pass_specs:
            kl_all, kl_gen = _eval_teacher_forcing_pass(
                packed, L, h_emb, cos, sin,
                kc_list, vc_list, scaling, tril_strict, diag_mask,
                log_p_full, prompt_len,
            )
            st = acc[run_key]
            st['kl_all_sum'] += kl_all
            st['kl_gen_sum'] += kl_gen
            st['n_tok'] += N
            st['n_gen_tok'] += n_gen

        del K_full, V_full, W_full, K_cen, K_rs, K_asel, V_cen, V_rs, V_asel, z_full, log_p_full
        if (si + 1) % 16 == 0 or (si + 1) == len(seqs):
            print(f'  [{model_key}] {si + 1}/{len(seqs)} samples done ({time.perf_counter() - t0:.1f}s)', flush=True)

    # ---- Summarize metrics ----
    def _summarize_atomic(run_key: str, drift_side: str) -> dict:
        st = acc[run_key]
        return {
            'drift_side': drift_side,
            'state_drift': round(st['drift_sum'] / max(1, st['drift_cnt']), 6),
            'all_tokens_kl': round(st['kl_all_sum'] / max(1, st['n_tok']), 6),
            'gen_only_kl': round(st['kl_gen_sum'] / max(1, st['n_gen_tok']), 6),
            'raw_state_drift': st['drift_sum'] / max(1, st['drift_cnt']),
            'raw_all_tokens_kl': st['kl_all_sum'] / max(1, st['n_tok']),
            'raw_gen_only_kl': st['kl_gen_sum'] / max(1, st['n_gen_tok']),
        }

    sanity = _summarize_atomic('full_kv', 'none')
    assert sanity['raw_state_drift'] == 0.0, f'Sanity state_drift != 0: {sanity}'
    assert sanity['raw_all_tokens_kl'] < 1e-9, f'Sanity all_tokens_kl >= 1e-9: {sanity}'
    assert sanity['raw_gen_only_kl'] < 1e-9, f'Sanity gen_only_kl >= 1e-9: {sanity}'
    print(
        f'[{model_key}] Sanity check PASSED: state_drift={sanity["raw_state_drift"]:.2e}, '
        f'all_tokens_kl={sanity["raw_all_tokens_kl"]:.2e}, gen_only_kl={sanity["raw_gen_only_kl"]:.2e}',
        flush=True,
    )

    k_loops = {f'r{r0}': _summarize_atomic(f'exact_k_r{r0}_full_v', 'K') for r0 in range(NUM_LOOPS)}
    v_loops = {f'r{r0}': _summarize_atomic(f'full_k_exact_v_r{r0}', 'V') for r0 in range(NUM_LOOPS)}

    def _avg_4loops(loop_dict: dict, drift_side: str) -> dict:
        d_raw = sum(loop_dict[f'r{r0}']['raw_state_drift'] for r0 in range(NUM_LOOPS)) / NUM_LOOPS
        a_raw = sum(loop_dict[f'r{r0}']['raw_all_tokens_kl'] for r0 in range(NUM_LOOPS)) / NUM_LOOPS
        g_raw = sum(loop_dict[f'r{r0}']['raw_gen_only_kl'] for r0 in range(NUM_LOOPS)) / NUM_LOOPS
        return {
            'drift_side': drift_side,
            'state_drift': round(d_raw, 6),
            'all_tokens_kl': round(a_raw, 6),
            'gen_only_kl': round(g_raw, 6),
            'raw_state_drift': d_raw,
            'raw_all_tokens_kl': a_raw,
            'raw_gen_only_kl': g_raw,
            'per_loop': loop_dict,
        }

    results = {
        'full_kv': sanity,
        'centroid_k_full_v': _summarize_atomic('centroid_k_full_v', 'K'),
        'exact_k_m1_4loop_avg_full_v': _avg_4loops(k_loops, 'K'),
        'exact_k_m1_attnsel_full_v': _summarize_atomic('exact_k_m1_attnsel_full_v', 'K'),
        'full_k_centroid_v': _summarize_atomic('full_k_centroid_v', 'V'),
        'full_k_exact_v_m1_4loop_avg': _avg_4loops(v_loops, 'V'),
        'full_k_exact_v_m1_attnsel': _summarize_atomic('full_k_exact_v_m1_attnsel', 'V'),
    }

    payload = {
        'model': model_key,
        'num_layers': L,
        'num_heads': NUM_HEADS,
        'num_loops': NUM_LOOPS,
        'dataset': 'gsm8k',
        'num_samples': len(seqs),
        'seed': seed,
        'max_seq': max_seq,
        'total_tokens': acc['full_kv']['n_tok'],
        'gen_tokens': acc['full_kv']['n_gen_tok'],
        'mean_seq_len': round(acc['full_kv']['n_tok'] / len(seqs), 2),
        'kv_placement': 'post_rope',
        'weight_definition': 'causal_softmax_colsum_loop_normalized_matching_sec3_1',
        'sec31_omega_max_abs_diff_sample0_layer0': sec31_omega_max_diff,
        'elapsed_s': round(time.perf_counter() - t0, 2),
        'results': results,
    }

    out_single = OUT_DIR / f'table2_single_slot_{model_key}_gsm8k_{num_samples}.json'
    out_single.write_text(json.dumps(payload, indent=2))
    print(f'[{model_key}] Saved -> {out_single} ({payload["elapsed_s"]:.1f}s)', flush=True)
    return payload


def print_markdown_table(combined: dict):
    rows = [
        ('full_kv',                     '0. Full KV (4:4) [Sanity]',               '—'),
        ('centroid_k_full_v',           '1. Centroid-K, Full-V (1:4)',             'K'),
        ('exact_k_m1_4loop_avg_full_v', '2. Exact-K (M_K=1, 4-loop avg), Full-V (1:4)', 'K'),
        ('exact_k_m1_attnsel_full_v',   '3. Exact-K (M_K=1, Attn-Sel), Full-V (1:4)',   'K'),
        ('full_k_centroid_v',           '4. Full-K, Centroid-V (4:1)',             'V'),
        ('full_k_exact_v_m1_4loop_avg', '5. Full-K, Exact-V (M_V=1, 4-loop avg) (4:1)', 'V'),
        ('full_k_exact_v_m1_attnsel',   '6. Full-K, Exact-V (M_V=1, Attn-Sel) (4:1)',   'V'),
    ]
    m14 = combined['models']['ouro_1.4b']['results']
    m26 = combined['models']['ouro_2.6b']['results']

    print('\n### Section 3.2 Table 2 — Single-Slot `Centroid` vs. `Exact` Teacher-Forcing Probe (64 GSM8K, 27,288 tokens)\n')
    print('| Config | Drift Side | 1.4B State Drift | 1.4B All-Tok KL (nat) | 1.4B Gen-Only KL (nat) | 2.6B State Drift | 2.6B All-Tok KL (nat) | 2.6B Gen-Only KL (nat) |')
    print('| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |')
    for key, label, side in rows:
        a = m14[key]
        b = m26[key]
        if key == 'full_kv':
            print(
                f'| {label} | {side} | {a["raw_state_drift"]:.1f} | {a["raw_all_tokens_kl"]:.2e} | {a["raw_gen_only_kl"]:.2e} '
                f'| {b["raw_state_drift"]:.1f} | {b["raw_all_tokens_kl"]:.2e} | {b["raw_gen_only_kl"]:.2e} |'
            )
        else:
            print(
                f'| {label} | {side} | {a["state_drift"]:.4f} | {a["all_tokens_kl"]:.4f} | {a["gen_only_kl"]:.4f} '
                f'| {b["state_drift"]:.4f} | {b["all_tokens_kl"]:.4f} | {b["gen_only_kl"]:.4f} |'
            )

    print('\n#### Per-Loop Breakdown (`r = 0, 1, 2, 3`) for 4-Loop Avg Configs\n')
    print('| Config | Loop | 1.4B Drift | 1.4B All KL | 1.4B Gen KL | 2.6B Drift | 2.6B All KL | 2.6B Gen KL |')
    print('| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |')
    for cfg_key, short_lbl in (
        ('exact_k_m1_4loop_avg_full_v', 'Exact-K (1:4)'),
        ('full_k_exact_v_m1_4loop_avg', 'Exact-V (4:1)'),
    ):
        for r0 in range(NUM_LOOPS):
            rk = f'r{r0}'
            a = m14[cfg_key]['per_loop'][rk]
            b = m26[cfg_key]['per_loop'][rk]
            print(
                f'| {short_lbl} | r={r0} | {a["state_drift"]:.4f} | {a["all_tokens_kl"]:.4f} | {a["gen_only_kl"]:.4f} '
                f'| {b["state_drift"]:.4f} | {b["all_tokens_kl"]:.4f} | {b["gen_only_kl"]:.4f} |'
            )
    print('', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', type=str, default=None, choices=('ouro_1.4b', 'ouro_2.6b'))
    ap.add_argument('--gpus', type=str, default=None, help='e.g. "0,3" to run Ouro-1.4B and Ouro-2.6B in parallel')
    ap.add_argument('--num_samples', type=int, default=64)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--max_seq', type=int, default=512)
    args = ap.parse_args()

    if args.model is not None:
        run_single_model(args.model, args.num_samples, args.seed, args.max_seq)
        return

    models = ['ouro_1.4b', 'ouro_2.6b']
    if args.gpus is not None:
        gpu_list = [g.strip() for g in args.gpus.split(',') if g.strip()]
        if len(gpu_list) >= 2:
            procs = []
            for m, g in zip(models, gpu_list[:2]):
                env = os.environ.copy()
                env['CUDA_VISIBLE_DEVICES'] = g
                cmd = [
                    sys.executable, __file__,
                    '--model', m,
                    '--num_samples', str(args.num_samples),
                    '--seed', str(args.seed),
                    '--max_seq', str(args.max_seq),
                ]
                print(f'Launching {m} on GPU {g}...', flush=True)
                procs.append((m, subprocess.Popen(cmd, env=env)))
            for m, p in procs:
                rc = p.wait()
                if rc != 0:
                    raise RuntimeError(f'Worker {m} failed with exit code {rc}')
            payloads = {
                m: json.loads((OUT_DIR / f'table2_single_slot_{m}_gsm8k_{args.num_samples}.json').read_text())
                for m in models
            }
        else:
            os.environ['CUDA_VISIBLE_DEVICES'] = gpu_list[0]
            payloads = {m: run_single_model(m, args.num_samples, args.seed, args.max_seq) for m in models}
    else:
        payloads = {m: run_single_model(m, args.num_samples, args.seed, args.max_seq) for m in models}

    combined = {
        'experiment': 'section_3_2_table2_single_slot_centroid_vs_exact',
        'dataset': 'gsm8k',
        'num_samples': args.num_samples,
        'seed': args.seed,
        'max_seq': args.max_seq,
        'total_tokens': payloads['ouro_1.4b']['total_tokens'],
        'gen_tokens': payloads['ouro_1.4b']['gen_tokens'],
        'kv_placement': 'post_rope',
        'weight_definition': 'causal_softmax_colsum_loop_normalized_matching_sec3_1',
        'models': payloads,
    }
    out_all = OUT_DIR / f'table2_single_slot_centroid_vs_exact_{args.num_samples}.json'
    out_all.write_text(json.dumps(combined, indent=2))
    print(f'Saved combined JSON -> {out_all}', flush=True)
    print_markdown_table(combined)


if __name__ == '__main__':
    main()
