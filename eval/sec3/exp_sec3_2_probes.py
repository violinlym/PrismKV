"""Section 3.2 Mechanistic Probes (Figure + Table 2) for PrismKV Paper:
  1. Cross-loop K/V convergence evolution curves: cos(k^(r), k^(R)) and cos(v^(r), v^(R))
     for r = 1..R across all layers & heads (RoPE-invariant; verified pre/post-RoPE!).
  2. KIVI-Table-2-style Raw Tensor Error vs. Downstream Attention Error:
     - Key Raw Error ||K - K_hat||_F / ||K||_F vs Key Attention Weight Error ||A - A_hat||_F / ||A||_F
       for Avg-K, First-Loop K, Last-Loop K, Exact-K (M_K=1 anchor), Exact-K (M_K=2 / M_K=4,8 PrismKV).
     - Value Raw Error ||V - V_hat||_F / ||V||_F vs Value Attention Output Error ||AV - A V_hat||_F / ||AV||_F
       for Uniform Avg-V, Centroid-V (attention-weighted Voronoi centroid), First-Loop V, Last-Loop V, Exact-V (M_V=1).

Supports: ouro_2.6b_thinking (R=4), ouro_2.6b (R=4), huginn_3.5b (R=32).
"""
import argparse
import json
import math
import random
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
from a2kv_engine import _apply_rope
from huginn_eval_suite import CKPT_DIR as HUGINN_CKPT, H_CORE, H_DIM, H_HEADS, H_LOOPS, HuginnRunner, build_huginn_items
from profile_loopkv_multi import MODEL_REGISTRY
from run_ouro_multi_model import MODEL_RESULTS_DIR, load_model_dataset


def _select_exact_k_approx(K_l: torch.Tensor, W_l: torch.Tensor, m_k: int) -> torch.Tensor:
    """Select m_k exact loops per (head, token) using PrismKV greedy on-manifold selection with per-head anchor.

    Args:
        K_l: [R, H, N, D] fp32
        W_l: [R, H, N] fp32 (attention mass weights)
        m_k: number of exact loops kept per token (1 <= m_k < R)
    Returns:
        K_hat: [R, H, N, D] fp32 (each loop r mapped to its nearest kept exact loop in S_{h,t})
    """
    R, H, N, D = K_l.shape
    # Pairwise squared distances [H, N, R, R]
    # K_hnrd: [H, N, R, D]
    X = K_l.permute(1, 2, 0, 3).contiguous()  # [H, N, R, D]
    W = W_l.permute(1, 2, 0).contiguous()     # [H, N, R]
    norm2 = (X * X).sum(dim=-1)               # [H, N, R]
    # dist2[h, n, r, j] = ||X[r] - X[j]||^2
    dist2 = (norm2.unsqueeze(-1) + norm2.unsqueeze(-2) - 2.0 * torch.matmul(X, X.transpose(-1, -2))).clamp_min(0.0)

    # 1. Per-head optimal single anchor a* in {0..R-1} minimizing sum_{n, r} W[h,n,r] * dist2[h,n,r,a]
    cost_a = (W.unsqueeze(-1) * dist2).sum(dim=(1, 2))  # [H, R]
    anchor_h = cost_a.argmin(dim=-1)                    # [H]

    if m_k == 1:
        # Gather K_l[anchor_h[h], h, :, :] for every loop r
        idx_a = anchor_h.view(H, 1, 1, 1).expand(H, N, 1, D)
        k_anc = X.gather(2, idx_a)  # [H, N, 1, D]
        return k_anc.expand(H, N, R, D).permute(2, 0, 1, 3).contiguous()

    # 2. For m_k >= 2: start with S = {anchor_h}, greedily add (m_k - 1) loops maximizing weighted error reduction
    # cur_min_d2[h, n, r] = min_{j in S} dist2[h, n, r, j]
    idx0 = anchor_h.view(H, 1, 1, 1).expand(H, N, R, 1)
    cur_min = dist2.gather(3, idx0).squeeze(-1)  # [H, N, R]
    best_j = anchor_h.view(H, 1, 1).expand(H, N, R).clone()  # [H, N, R] loop index in S

    for _ in range(m_k - 1):
        # Gain of adding candidate c for each (h, n): sum_r W[h,n,r] * max(0, cur_min[h,n,r] - dist2[h,n,r,c])
        improv = (cur_min.unsqueeze(-1) - dist2).clamp_min(0.0)  # [H, N, R, R]
        gain = (W.unsqueeze(-1) * improv).sum(dim=2)             # [H, N, R]
        c_new = gain.argmax(dim=-1)                              # [H, N]
        d_new = dist2.gather(3, c_new.view(H, N, 1, 1).expand(H, N, R, 1)).squeeze(-1)  # [H, N, R]
        better = d_new < cur_min
        cur_min = torch.where(better, d_new, cur_min)
        best_j = torch.where(better, c_new.unsqueeze(-1).expand(H, N, R), best_j)

    # Gather X[h, n, best_j[h, n, r], :] -> [H, N, R, D] -> [R, H, N, D]
    k_hat = X.gather(2, best_j.unsqueeze(-1).expand(H, N, R, D))
    return k_hat.permute(2, 0, 1, 3).contiguous()


@torch.inference_mode()
def analyze_layer_sample(
    Q_l: torch.Tensor,   # [R, H, N, D] fp32
    K_l: torch.Tensor,   # [R, H, N, D] fp32 (post-RoPE)
    V_l: torch.Tensor,   # [R, H, N, D] fp32
    scaling: float,
    mk_list: list[int],
    acc: dict,
):
    """Accumulate Figure evolution stats + exact Table 2 Frobenius relative errors for one (sample, layer)."""
    R, H, N, D = Q_l.shape
    dev = Q_l.device
    causal = torch.tril(torch.ones((N, N), device=dev, dtype=torch.bool))

    # --- A. Evolution curves: cos(x^(r), x^(R)) and cos(x^(r), x^(r-1)) ---
    k_last = K_l[-1]  # [H, N, D]
    v_last = V_l[-1]
    kn_last = k_last.norm(dim=-1).clamp_min(1e-12)
    vn_last = v_last.norm(dim=-1).clamp_min(1e-12)
    for r in range(R):
        kr, vr = K_l[r], V_l[r]
        kn = kr.norm(dim=-1).clamp_min(1e-12)
        vn = vr.norm(dim=-1).clamp_min(1e-12)
        ck = ((kr * k_last).sum(dim=-1) / (kn * kn_last)).mean().item()
        cv = ((vr * v_last).sum(dim=-1) / (vn * vn_last)).mean().item()
        acc['cos_k_to_last'][r] += ck
        acc['cos_v_to_last'][r] += cv
        acc['norm_k_rel'][r] += (kn / kn_last).mean().item()
        acc['norm_v_rel'][r] += (vn / vn_last).mean().item()
        if r > 0:
            kp, vp = K_l[r - 1], V_l[r - 1]
            ck_a = ((kr * kp).sum(dim=-1) / (kn * kp.norm(dim=-1).clamp_min(1e-12))).mean().item()
            cv_a = ((vr * vp).sum(dim=-1) / (vn * vp.norm(dim=-1).clamp_min(1e-12))).mean().item()
            acc['cos_k_adj'][r] += ck_a
            acc['cos_v_adj'][r] += cv_a
    acc['n_layer_samples'] += 1

    # --- B. Exact attention weights A^(r) and attention mass W^(r) ---
    # Compute loop-by-loop to keep VRAM tiny even for Huginn (R=32, H=55, N=900)!
    W_l = torch.empty((R, H, N), device=dev, dtype=torch.float32)
    # Also cache exact A^(r) and O^(r) if R <= 8, else recompute cleanly on the fly to save VRAM
    cache_A = (R <= 8)
    A_list = [None] * R
    O_list = [None] * R
    for r in range(R):
        sc = torch.matmul(Q_l[r], K_l[r].transpose(-1, -2)) * scaling  # [H, N, N]
        sc.masked_fill_(~causal.unsqueeze(0), float('-inf'))
        A_r = torch.softmax(sc, dim=-1)  # [H, N, N]
        W_l[r] = A_r.sum(dim=1)          # [H, N] token attention mass
        if cache_A:
            A_list[r] = A_r
            O_list[r] = torch.matmul(A_r, V_l[r])  # [H, N, D]
        else:
            del A_r
        del sc

    # --- C. Build candidate K_hat and V_hat ---
    K_avg = K_l.mean(dim=0, keepdim=True).expand(R, H, N, D)
    K_first = K_l[0:1].expand(R, H, N, D)
    K_last = K_l[-1:].expand(R, H, N, D)
    k_methods = {
        'avg_k': K_avg,
        'first_k': K_first,
        'last_k': K_last,
    }
    for mk in mk_list:
        k_methods[f'exact_k_m{mk}'] = _select_exact_k_approx(K_l, W_l, m_k=mk)

    V_avg = V_l.mean(dim=0, keepdim=True).expand(R, H, N, D)
    V_first = V_l[0:1].expand(R, H, N, D)
    V_last = V_l[-1:].expand(R, H, N, D)
    # PrismKV attention-weighted Voronoi Centroid-V: sum_r w_{t,r} v_t^(r) / sum_r w_{t,r}
    w_sum = W_l.sum(dim=0, keepdim=True).clamp_min(1e-12)  # [1, H, N]
    V_cent = ((W_l.unsqueeze(-1) * V_l).sum(dim=0, keepdim=True) / w_sum.unsqueeze(-1)).expand(R, H, N, D)
    V_exact1 = _select_exact_k_approx(V_l, W_l, m_k=1)
    v_methods = {
        'avg_v': V_avg,
        'centroid_v': V_cent,
        'first_v': V_first,
        'last_v': V_last,
        'exact_v_m1': V_exact1,
    }

    # --- D. Evaluate Frobenius relative errors across ALL loops r=0..R-1 and ALL heads h=0..H-1 ---
    for r in range(R):
        Kr, Vr, Qr = K_l[r], V_l[r], Q_l[r]
        if cache_A:
            A_r, O_r = A_list[r], O_list[r]
        else:
            sc = torch.matmul(Qr, Kr.transpose(-1, -2)) * scaling
            sc.masked_fill_(~causal.unsqueeze(0), float('-inf'))
            A_r = torch.softmax(sc, dim=-1)
            O_r = torch.matmul(A_r, Vr)
            del sc

        k_norm = torch.linalg.matrix_norm(Kr, ord='fro').clamp_min(1e-12)  # [H]
        v_norm = torch.linalg.matrix_norm(Vr, ord='fro').clamp_min(1e-12)  # [H]
        a_norm = torch.linalg.matrix_norm(A_r, ord='fro').clamp_min(1e-12) # [H]
        o_norm = torch.linalg.matrix_norm(O_r, ord='fro').clamp_min(1e-12) # [H]

        for name, Kh_all in k_methods.items():
            Kh = Kh_all[r]
            raw_err = (torch.linalg.matrix_norm(Kr - Kh, ord='fro') / k_norm).mean().item()
            norm_rat = (torch.linalg.matrix_norm(Kh, ord='fro') / k_norm).mean().item()
            sc_h = torch.matmul(Qr, Kh.transpose(-1, -2)) * scaling
            sc_h.masked_fill_(~causal.unsqueeze(0), float('-inf'))
            A_h = torch.softmax(sc_h, dim=-1)
            attn_err = (torch.linalg.matrix_norm(A_r - A_h, ord='fro') / a_norm).mean().item()
            O_kh = torch.matmul(A_h, Vr)
            out_err_k = (torch.linalg.matrix_norm(O_r - O_kh, ord='fro') / o_norm).mean().item()
            del sc_h, A_h, O_kh
            acc['k_raw'][name] += raw_err
            acc['k_attn'][name] += attn_err
            acc['k_out'][name] += out_err_k
            acc['k_norm_ratio'][name] += norm_rat

        for name, Vh_all in v_methods.items():
            Vh = Vh_all[r]
            raw_err = (torch.linalg.matrix_norm(Vr - Vh, ord='fro') / v_norm).mean().item()
            O_vh = torch.matmul(A_r, Vh)
            out_err_v = (torch.linalg.matrix_norm(O_r - O_vh, ord='fro') / o_norm).mean().item()
            del O_vh
            acc['v_raw'][name] += raw_err
            acc['v_out'][name] += out_err_v

        if not cache_A:
            del A_r, O_r
        acc['n_loop_layer_samples'] += 1


def _init_acc(R: int, mk_list: list[int]) -> dict:
    k_names = ['avg_k', 'first_k', 'last_k'] + [f'exact_k_m{m}' for m in mk_list]
    v_names = ['avg_v', 'centroid_v', 'first_v', 'last_v', 'exact_v_m1']
    return dict(
        R=R,
        n_layer_samples=0,
        n_loop_layer_samples=0,
        cos_k_to_last=[0.0] * R,
        cos_v_to_last=[0.0] * R,
        cos_k_adj=[0.0] * R,
        cos_v_adj=[0.0] * R,
        norm_k_rel=[0.0] * R,
        norm_v_rel=[0.0] * R,
        k_raw={k: 0.0 for k in k_names},
        k_attn={k: 0.0 for k in k_names},
        k_out={k: 0.0 for k in k_names},
        k_norm_ratio={k: 0.0 for k in k_names},
        v_raw={v: 0.0 for v in v_names},
        v_out={v: 0.0 for v in v_names},
    )


def _finalize_acc(acc: dict) -> dict:
    nl = max(1, acc['n_layer_samples'])
    nll = max(1, acc['n_loop_layer_samples'])
    R = acc['R']
    return dict(
        R=R,
        n_layer_samples=nl,
        n_loop_layer_samples=nll,
        evolution=dict(
            loops=list(range(1, R + 1)),
            cos_k_to_last=[round(x / nl, 6) for x in acc['cos_k_to_last']],
            cos_v_to_last=[round(x / nl, 6) for x in acc['cos_v_to_last']],
            cos_k_adj=[None if i == 0 else round(acc['cos_k_adj'][i] / nl, 6) for i in range(R)],
            cos_v_adj=[None if i == 0 else round(acc['cos_v_adj'][i] / nl, 6) for i in range(R)],
            norm_k_rel=[round(x / nl, 6) for x in acc['norm_k_rel']],
            norm_v_rel=[round(x / nl, 6) for x in acc['norm_v_rel']],
        ),
        table2_key={
            k: dict(
                raw_err=round(acc['k_raw'][k] / nll, 6),
                attn_weight_err=round(acc['k_attn'][k] / nll, 6),
                attn_out_err=round(acc['k_out'][k] / nll, 6),
                norm_ratio=round(acc['k_norm_ratio'][k] / nll, 6),
            )
            for k in acc['k_raw']
        },
        table2_value={
            v: dict(
                raw_err=round(acc['v_raw'][v] / nll, 6),
                attn_out_err=round(acc['v_out'][v] / nll, 6),
            )
            for v in acc['v_raw']
        },
    )


@torch.inference_mode()
def run_ouro(model_key: str, num_samples: int, seed: int, include_cot: bool, max_seq: int):
    from datasets import MODEL_DIR as OURO_14B_DIR
    ref_model = 'ouro_2.6b' if model_key == 'ouro_1.4b' else model_key
    ckpt = str(OURO_14B_DIR) if model_key == 'ouro_1.4b' else MODEL_REGISTRY[model_key]['path']
    tok = AutoTokenizer.from_pretrained(ckpt, trust_remote_code=True, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        ckpt, trust_remote_code=True, local_files_only=True, dtype=torch.bfloat16, attn_implementation='sdpa',
    ).cuda().eval()
    packed = PackedOuroBackbone(model, free_unpacked=True)
    L = packed.num_layers
    R = NUM_LOOPS
    mk_list = [1, 2]

    items = load_model_dataset(ref_model, 'gsm8k', tok)
    rng = random.Random(seed)
    chosen = rng.sample(items, min(num_samples, len(items)))

    # Optionally append saved Full-KV generated CoT tokens
    full_dir = MODEL_RESULTS_DIR[ref_model] / 'gsm8k' / 'full'
    seqs = []
    for it in chosen:
        ids = list(it['context_ids'])
        if include_cot:
            fp = full_dir / f'{it["idx"]:04d}.json'
            if fp.exists():
                rec = json.loads(fp.read_text())
                gen_txt = rec.get('raw_text') or rec.get('text') or ''
                if gen_txt:
                    ids = ids + tok.encode(gen_txt, add_special_tokens=False)
        if len(ids) > max_seq:
            ids = ids[:max_seq]
        seqs.append((it['idx'], ids))

    acc = _init_acc(R, mk_list)
    t0 = time.perf_counter()
    for si, (idx, ids) in enumerate(seqs, 1):
        N = len(ids)
        ids_t = torch.tensor([ids], device='cuda', dtype=torch.long)
        pos_ids = torch.arange(N, device='cuda').unsqueeze(0)
        hidden = packed.embed_tokens(ids_t)
        cos, sin = packed.rotary_emb(hidden, pos_ids)

        Q_all = [[None] * R for _ in range(L)]
        K_all = [[None] * R for _ in range(L)]
        V_all = [[None] * R for _ in range(L)]
        for r in range(R):
            for l in range(L):
                q, k, v = packed.prefill_qkv(l, hidden)
                q, k = _apply_rope(q, k, cos, sin)
                o = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).contiguous()
                hidden = packed.prefill_post_attn(l, hidden, o)
                Q_all[l][r] = q[0].float()
                K_all[l][r] = k[0].float()
                V_all[l][r] = v[0].float()
                del q, k, v, o
            fused_rmsnorm(hidden, packed.final_norm_w, packed.eps, out=hidden)
        del hidden, cos, sin, pos_ids

        for l in range(L):
            Ql = torch.stack(Q_all[l], dim=0)
            Kl = torch.stack(K_all[l], dim=0)
            Vl = torch.stack(V_all[l], dim=0)
            analyze_layer_sample(Ql, Kl, Vl, float(packed.scaling), mk_list, acc)
            Q_all[l] = K_all[l] = V_all[l] = None
            del Ql, Kl, Vl
        if si % 16 == 0 or si == len(seqs):
            print(f'[{model_key} cot={include_cot}] {si}/{len(seqs)} (N={N}, elapsed={time.perf_counter()-t0:.1f}s)', flush=True)

    return _finalize_acc(acc)


@torch.inference_mode()
def run_huginn(num_samples: int, seed: int, max_seq: int):
    tok = AutoTokenizer.from_pretrained(HUGINN_CKPT, trust_remote_code=True, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        HUGINN_CKPT, trust_remote_code=True, local_files_only=True, dtype=torch.bfloat16,
    ).cuda().eval()
    runner = HuginnRunner(model, tok)
    items = build_huginn_items('gsm8k', tok)
    rng = random.Random(seed)
    chosen = rng.sample(items, min(num_samples, len(items)))

    R = H_LOOPS  # 32
    mk_list = [1, 4, 8]
    acc = _init_acc(R, mk_list)
    t0 = time.perf_counter()

    for si, it in enumerate(chosen, 1):
        ids = it['context_ids'][:max_seq]
        N = len(ids)
        ids_t = torch.tensor([ids], device='cuda', dtype=torch.long)
        freqs = runner.freqs_cis[:, :N]
        emb = runner.tr.wte(ids_t) * runner.emb_scale
        for blk in runner.tr.prelude:
            q, k, v = runner._block_qkv(blk, emb, freqs)
            o = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            emb = runner._block_post(blk, emb, o)
            del q, k, v, o

        x = runner.det_init_state(emb.shape, seed=int(it['idx']) * 100003)
        Q_core = torch.empty((H_CORE, R, H_HEADS, N, H_DIM), device='cuda', dtype=torch.bfloat16)
        K_core = torch.empty((H_CORE, R, H_HEADS, N, H_DIM), device='cuda', dtype=torch.bfloat16)
        V_core = torch.empty((H_CORE, R, H_HEADS, N, H_DIM), device='cuda', dtype=torch.bfloat16)
        for r in range(R):
            x = runner.tr.adapter(torch.cat([x, emb], dim=-1))
            for l, blk in enumerate(runner.tr.core_block):
                q, k, v = runner._block_qkv(blk, x, freqs)
                Q_core[l, r].copy_(q[0])
                K_core[l, r].copy_(k[0])
                V_core[l, r].copy_(v[0])
                o = F.scaled_dot_product_attention(q, k, v, is_causal=True)
                x = runner._block_post(blk, x, o)
                del q, k, v, o

        for l in range(H_CORE):
            analyze_layer_sample(
                Q_core[l].float(), K_core[l].float(), V_core[l].float(),
                float(runner.scaling), mk_list, acc,
            )
        del Q_core, K_core, V_core, emb, x
        if si % 8 == 0 or si == len(chosen):
            print(f'[huginn_3.5b] {si}/{len(chosen)} (N={N}, elapsed={time.perf_counter()-t0:.1f}s)', flush=True)

    return _finalize_acc(acc)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', type=str, required=True, choices=('ouro_1.4b', 'ouro_2.6b', 'ouro_2.6b_thinking', 'huginn_3.5b'))
    ap.add_argument('--num_samples', type=int, default=64)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--include_cot', action='store_true')
    ap.add_argument('--max_seq', type=int, default=512)
    ap.add_argument('--out', type=str, required=True)
    args = ap.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = False
    if args.model == 'huginn_3.5b':
        res = run_huginn(args.num_samples, args.seed, args.max_seq)
    else:
        res = run_ouro(args.model, args.num_samples, args.seed, args.include_cot, args.max_seq)

    res['model'] = args.model
    res['num_samples'] = args.num_samples
    res['seed'] = args.seed
    res['include_cot'] = args.include_cot
    res['max_seq'] = args.max_seq

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2))
    print(f'Saved {out_p}', flush=True)
    print('=== Evolution ===')
    print('  cos_k_to_last:', res['evolution']['cos_k_to_last'])
    print('  cos_v_to_last:', res['evolution']['cos_v_to_last'])
    print('=== Table 2 KEY ===')
    for k, v in res['table2_key'].items():
        print(f'  {k:14s}: raw={v["raw_err"]*100:6.2f}% | attn_W={v["attn_weight_err"]*100:6.2f}% | attn_O={v["attn_out_err"]*100:6.2f}% | norm_ratio={v["norm_ratio"]:.4f}')
    print('=== Table 2 VALUE ===')
    for k, v in res['table2_value'].items():
        print(f'  {k:14s}: raw={v["raw_err"]*100:6.2f}% | attn_O={v["attn_out_err"]*100:6.2f}%')


if __name__ == '__main__':
    main()
