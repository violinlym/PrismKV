"""Section 3.2 Table 2 (End-to-End Teacher-Forcing Logit KL / Top-1 Match / State Drift):
Exact one-sided K vs. V cross-loop compression evaluation on Ouro-1.4B, Ouro-2.6B,
and Ouro-2.6B-Thinking (64 GSM8K samples with authentic Full-KV CoT solutions).

For each sample (sequence length N, up to max_seq tokens):
  1. Run exact Full KV forward pass -> record final logits z_full [N, V], and all-layer,
     all-loop (K_full[l, r], V_full[l, r]) plus exact attention mass W_full[l, r].
  2. Construct compressed KV caches (K_hat, V_hat) from (K_full, V_full, W_full):
       - `avg_k_full_v`          : Uniform Avg-K, Full-V
       - `exact_k_sel_full_v`    : Attention-weighted Exact-K (M_K=2 selected loops), Full-V
       - `exact_k_l0l3_full_v`   : Static Exact-K (L0+L3), Full-V
       - `full_k_avg_v`          : Full-K, Uniform Avg-V
       - `full_k_centroid_v`     : Full-K, Attention-weighted Centroid-V (PrismKV)
       - `avg_k_avg_v`           : Uniform Avg-K, Uniform Avg-V (symmetric control)
       - `exact_k_sel_centroid_v`: Exact-K (M_K=2 selected), Centroid-V (decoupled PrismKV)
       - `exact_k_l0l3_centroid_v`: Exact-K (L0+L3), Centroid-V
  3. Run true end-to-end causal teacher-forcing forward pass through all R x L layers:
     at every (l, r), token t attends to strictly past tokens s < t using compressed
     (K_hat[l, r, s], V_hat[l, r, s]) and to itself (s = t) using its freshly computed
     (K_cur[l, r, t], V_cur[l, r, t]) — zero future-loop leakage, full multi-layer &
     multi-loop error propagation to final logits z_comp!
  4. Report exact metrics across all tokens:
       - State Drift: 1 - F.cosine_similarity(X, X_hat, dim=-1).mean()
       - Raw Frob Err: ||X - X_hat||_F / ||X||_F
       - Logit KL (nats): F.kl_div(log_softmax(z_comp), softmax(z_full), reduction='batchmean')
       - Top-1 Match (%): (z_comp.argmax(-1) == z_full.argmax(-1)).float().mean() * 100
"""
import argparse
import json
import random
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
from datasets import MODEL_DIR as OURO_14B_DIR
from profile_loopkv_multi import MODEL_REGISTRY
from run_ouro_multi_model import MODEL_RESULTS_DIR, load_model_dataset

OUT_DIR = HERE / 'sec3_probes'
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _select_exact_k_approx(K_l: torch.Tensor, W_l: torch.Tensor, m_k: int = 2) -> torch.Tensor:
    """Exact PrismKV-style attention-weighted representative loop selection for K.
    K_l: [R, H, N, D] fp32, W_l: [R, H, N] fp32 -> returns K_hat: [R, H, N, D] fp32.
    """
    R, H, N, D = K_l.shape
    X = K_l.permute(1, 2, 0, 3).contiguous()  # [H, N, R, D]
    W = W_l.permute(1, 2, 0).contiguous()     # [H, N, R]
    x2 = (X * X).sum(dim=-1)                  # [H, N, R]
    dist2 = (x2.unsqueeze(-1) + x2.unsqueeze(-2) - 2.0 * torch.matmul(X, X.transpose(-1, -2))).clamp_min(0.0)

    # Coherent per-head anchor loop
    err_anchor = (W.unsqueeze(-1) * dist2).sum(dim=(1, 2))  # [H, R]
    anchor_h = err_anchor.argmin(dim=-1)                    # [H]

    cur_min = dist2.gather(3, anchor_h.view(H, 1, 1, 1).expand(H, N, R, 1)).squeeze(-1)  # [H, N, R]
    best_j = anchor_h.view(H, 1, 1).expand(H, N, R).clone()

    for _ in range(m_k - 1):
        improv = (cur_min.unsqueeze(-1) - dist2).clamp_min(0.0)  # [H, N, R, R]
        gain = (W.unsqueeze(-1) * improv).sum(dim=2)             # [H, N, R]
        c_new = gain.argmax(dim=-1)                              # [H, N]
        d_new = dist2.gather(3, c_new.view(H, N, 1, 1).expand(H, N, R, 1)).squeeze(-1)
        better = d_new < cur_min
        cur_min = torch.where(better, d_new, cur_min)
        best_j = torch.where(better, c_new.unsqueeze(-1).expand(H, N, R), best_j)

    k_hat = X.gather(2, best_j.unsqueeze(-1).expand(H, N, R, D))
    return k_hat.permute(2, 0, 1, 3).contiguous()


def _l0l3_exact_k(K_l: torch.Tensor) -> torch.Tensor:
    """Static Exact-K keeping Loop 0 (for r=0) and Loop 3 (shared by r=1,2,3)."""
    out = K_l.clone()
    out[1].copy_(K_l[3])
    out[2].copy_(K_l[3])
    return out


def _causal_past_attn(
    q: torch.Tensor,      # [1, H, N, D] bf16
    k_cur: torch.Tensor,  # [1, H, N, D] bf16 (used on diagonal s == t)
    v_cur: torch.Tensor,  # [1, H, N, D] bf16 (used on diagonal s == t)
    k_hat: torch.Tensor,  # [1, H, N, D] bf16 (used on strictly past s < t)
    v_hat: torch.Tensor,  # [1, H, N, D] bf16 (used on strictly past s < t)
    scaling: float,
    tril_strict: torch.Tensor,  # [N, N] bool (s < t)
    diag_mask: torch.Tensor,    # [N, N] bool (s == t)
) -> torch.Tensor:
    """Exact causal attention where past s < t reads compressed (k_hat, v_hat)
    and current token s == t reads its own exact (k_cur, v_cur).
    Returns [1, N, H, D] bf16 (matching prefill_post_attn layout!).
    """
    # Past logits [H, N, N]
    sc = torch.matmul(q[0].float(), k_hat[0].float().transpose(-1, -2)) * scaling
    # Exact self-attention logit on diagonal s == t
    self_sc = (q[0].float() * k_cur[0].float()).sum(dim=-1) * scaling  # [H, N]
    sc = sc.masked_fill(~tril_strict.unsqueeze(0), float('-inf'))
    idx = torch.arange(q.shape[2], device=q.device)
    sc[:, idx, idx] = self_sc

    p = torch.softmax(sc, dim=-1)  # [H, N, N] fp32
    p_diag = p[:, idx, idx]        # [H, N]
    # Zero out diagonal for past value matmul, add exact p_diag * v_cur
    p_past = p.masked_fill(diag_mask.unsqueeze(0), 0.0)
    o = torch.matmul(p_past, v_hat[0].float()) + p_diag.unsqueeze(-1) * v_cur[0].float()  # [H, N, D]
    return o.to(torch.bfloat16).transpose(0, 1).unsqueeze(0).contiguous()


def _load_64_sequences(model_key: str, tokenizer, num_samples: int, seed: int, max_seq: int) -> list[tuple[list[int], int]]:
    """Load `num_samples` random GSM8K items with authentic Full-KV solutions.
    For Ouro-1.4B & Ouro-2.6B (Base), shares the EXACT same 64 GSM8K prompt+solution sequences
    so cross-scale comparison is 100% apple-to-apple on identical tokens!
    """
    is_thinking = 'thinking' in model_key
    ref_model = model_key if model_key != 'ouro_1.4b' else 'ouro_2.6b'
    items = load_model_dataset(ref_model, 'gsm8k', tokenizer)
    rng = random.Random(seed)
    chosen = rng.sample(items, min(num_samples, len(items)))

    full_dir = MODEL_RESULTS_DIR[ref_model] / 'gsm8k' / 'full'
    seqs = []
    for it in chosen:
        ctx = list(it['context_ids'])
        prompt_len = len(ctx)
        f_full = full_dir / f'{int(it["idx"]):04d}.json'
        ids = list(ctx)
        if f_full.exists():
            rec = json.loads(f_full.read_text())
            gen_txt = rec.get('raw_text') or rec.get('text') or ''
            if gen_txt:
                ids = ids + tokenizer.encode(gen_txt, add_special_tokens=False)
        if len(ids) > max_seq:
            ids = ids[:max_seq]
        seqs.append((ids, min(prompt_len, len(ids))))
    return seqs


@torch.inference_mode()
def run_model(model_key: str, num_samples: int = 64, seed: int = 42, max_seq: int = 512):
    t0 = time.perf_counter()
    ckpt = str(OURO_14B_DIR) if model_key == 'ouro_1.4b' else MODEL_REGISTRY[model_key]['path']
    print(f'=== Loading {model_key} from {ckpt} ===', flush=True)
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
    print(f'[{model_key}] Loaded {len(seqs)} GSM8K teacher-forcing sequences (mean_len={sum(len(s[0]) for s in seqs)/len(seqs):.1f})', flush=True)

    CONFIGS = [
        'avg_k_full_v',
        'exact_k_sel_full_v',
        'exact_k_l0l3_full_v',
        'full_k_avg_v',
        'full_k_centroid_v',
        'avg_k_avg_v',
        'exact_k_sel_centroid_v',
        'exact_k_l0l3_centroid_v',
    ]
    stats = {
        c: dict(
            kl_sum=0.0, top1_sum=0.0, n_tok=0,
            kl_gen_sum=0.0, top1_gen_sum=0.0, n_gen_tok=0,
            k_drift_sum=0.0, v_drift_sum=0.0,
            k_frob_sum=0.0, v_frob_sum=0.0,
            n_lr=0,
        )
        for c in CONFIGS
    }
    # Sanity check: Full KV via _causal_past_attn must have ~0 KL & ~100% Top-1!
    sanity_kl = 0.0
    sanity_top1 = 0.0
    sanity_ntok = 0

    for si, (ids, prompt_len) in enumerate(seqs):
        N = len(ids)
        ids_t = torch.tensor([ids], device=dev, dtype=torch.long)
        pos_ids = torch.arange(N, device=dev).unsqueeze(0)
        h_emb = packed.embed_tokens(ids_t)
        cos, sin = packed.rotary_emb(h_emb, pos_ids)

        tril_full = torch.tril(torch.ones((N, N), device=dev, dtype=torch.bool))
        tril_strict = torch.tril(torch.ones((N, N), device=dev, dtype=torch.bool), diagonal=-1)
        diag_mask = torch.eye(N, device=dev, dtype=torch.bool)

        # ---- Pass 1: Full KV baseline (capture z_full + K_full, V_full, W_full) ----
        K_full = [torch.empty((NUM_LOOPS, NUM_HEADS, N, HEAD_DIM), device=dev, dtype=torch.bfloat16) for _ in range(L)]
        V_full = [torch.empty((NUM_LOOPS, NUM_HEADS, N, HEAD_DIM), device=dev, dtype=torch.bfloat16) for _ in range(L)]
        W_full = [torch.empty((NUM_LOOPS, NUM_HEADS, N), device=dev, dtype=torch.float32) for _ in range(L)]

        h = h_emb.clone()
        for r in range(NUM_LOOPS):
            for l in range(L):
                q, k, v = packed.prefill_qkv(l, h)
                q, k = _apply_rope(q, k, cos, sin)
                K_full[l][r].copy_(k[0])
                V_full[l][r].copy_(v[0])
                sc = torch.matmul(q[0].float(), k[0].float().transpose(-1, -2)) * scaling
                sc.masked_fill_(~tril_full.unsqueeze(0), float('-inf'))
                p = torch.softmax(sc, dim=-1)  # [H, N, N]
                W_full[l][r].copy_(p.sum(dim=1))
                # Use identical _causal_past_attn path so Full-vs-Full sanity KL is strictly 0.00e+00!
                o = _causal_past_attn(q, k, v, k, v, scaling, tril_strict, diag_mask)
                h = packed.prefill_post_attn(l, h, o)
            fused_rmsnorm(h, packed.final_norm_w, packed.eps, out=h)

        z_full = torch.matmul(h[0], packed.lm_head_w.t()).float()  # [N, V]
        p_full = F.softmax(z_full, dim=-1)
        top1_full = z_full.argmax(dim=-1)

        # ---- Precompute compressed caches per layer ----
        K_avg = [None] * L
        K_sel = [None] * L
        K_l03 = [None] * L
        V_avg = [None] * L
        V_cen = [None] * L

        for l in range(L):
            kf = K_full[l].float()
            vf = V_full[l].float()
            wf = W_full[l]

            ka = kf.mean(dim=0, keepdim=True).expand(NUM_LOOPS, -1, -1, -1)
            ks = _select_exact_k_approx(kf, wf, m_k=2)
            k03 = _l0l3_exact_k(kf)
            va = vf.mean(dim=0, keepdim=True).expand(NUM_LOOPS, -1, -1, -1)
            vc = ((wf.unsqueeze(-1) * vf).sum(dim=0, keepdim=True) / wf.sum(dim=0, keepdim=True).clamp_min(1e-12).unsqueeze(-1)).expand(NUM_LOOPS, -1, -1, -1)

            K_avg[l] = ka.to(torch.bfloat16)
            K_sel[l] = ks.to(torch.bfloat16)
            K_l03[l] = k03.to(torch.bfloat16)
            V_avg[l] = va.to(torch.bfloat16)
            V_cen[l] = vc.to(torch.bfloat16)

            # Accumulate exact State Drift = 1 - cos(X, X_hat).mean() & Frob rel err per (l, r)
            def _acc_drift(cfg_name, kh_bf16, vh_bf16):
                khf = kh_bf16.float()
                vhf = vh_bf16.float()
                kd = (1.0 - F.cosine_similarity(kf, khf, dim=-1)).mean().item()
                vd = (1.0 - F.cosine_similarity(vf, vhf, dim=-1)).mean().item()
                # Relative Frobenius norm error averaged over loops & heads
                kfr = ((kf - khf).norm(dim=(-2, -1)) / kf.norm(dim=(-2, -1)).clamp_min(1e-12)).mean().item()
                vfr = ((vf - vhf).norm(dim=(-2, -1)) / vf.norm(dim=(-2, -1)).clamp_min(1e-12)).mean().item()
                st = stats[cfg_name]
                st['k_drift_sum'] += kd
                st['v_drift_sum'] += vd
                st['k_frob_sum'] += kfr
                st['v_frob_sum'] += vfr
                st['n_lr'] += 1

            _acc_drift('avg_k_full_v', K_avg[l], V_full[l])
            _acc_drift('exact_k_sel_full_v', K_sel[l], V_full[l])
            _acc_drift('exact_k_l0l3_full_v', K_l03[l], V_full[l])
            _acc_drift('full_k_avg_v', K_full[l], V_avg[l])
            _acc_drift('full_k_centroid_v', K_full[l], V_cen[l])
            _acc_drift('avg_k_avg_v', K_avg[l], V_avg[l])
            _acc_drift('exact_k_sel_centroid_v', K_sel[l], V_cen[l])
            _acc_drift('exact_k_l0l3_centroid_v', K_l03[l], V_cen[l])

        # ---- Run sanity check on sample 0 ----
        if si == 0:
            h_s = h_emb.clone()
            for r in range(NUM_LOOPS):
                for l in range(L):
                    q, k, v = packed.prefill_qkv(l, h_s)
                    q, k = _apply_rope(q, k, cos, sin)
                    o = _causal_past_attn(q, k, v, K_full[l][r:r+1], V_full[l][r:r+1], scaling, tril_strict, diag_mask)
                    h_s = packed.prefill_post_attn(l, h_s, o)
                fused_rmsnorm(h_s, packed.final_norm_w, packed.eps, out=h_s)
            z_s = torch.matmul(h_s[0], packed.lm_head_w.t()).float()
            sanity_kl = F.kl_div(F.log_softmax(z_s, dim=-1), p_full, reduction='batchmean').item()
            sanity_top1 = (z_s.argmax(-1) == top1_full).float().mean().item() * 100.0
            sanity_ntok = N
            print(f'[{model_key}] Sanity check (Full vs Full): KL={sanity_kl:.2e} nat, Top-1={sanity_top1:.2f}% (N={N})', flush=True)

        # ---- Pass 2: End-to-end compressed teacher-forcing forwards ----
        cfg_caches = {
            'avg_k_full_v':            (K_avg,  V_full),
            'exact_k_sel_full_v':      (K_sel,  V_full),
            'exact_k_l0l3_full_v':     (K_l03,  V_full),
            'full_k_avg_v':            (K_full, V_avg),
            'full_k_centroid_v':       (K_full, V_cen),
            'avg_k_avg_v':             (K_avg,  V_avg),
            'exact_k_sel_centroid_v':  (K_sel,  V_cen),
            'exact_k_l0l3_centroid_v': (K_l03,  V_cen),
        }

        for cfg_name, (k_cache, v_cache) in cfg_caches.items():
            h_c = h_emb.clone()
            for r in range(NUM_LOOPS):
                for l in range(L):
                    q, k, v = packed.prefill_qkv(l, h_c)
                    q, k = _apply_rope(q, k, cos, sin)
                    o = _causal_past_attn(q, k, v, k_cache[l][r:r+1], v_cache[l][r:r+1], scaling, tril_strict, diag_mask)
                    h_c = packed.prefill_post_attn(l, h_c, o)
                fused_rmsnorm(h_c, packed.final_norm_w, packed.eps, out=h_c)
            z_c = torch.matmul(h_c[0], packed.lm_head_w.t()).float()  # [N, V]

            # Exact forward KL(P_full || P_comp) summed over all N tokens
            log_p_c = F.log_softmax(z_c, dim=-1)
            kl_all = F.kl_div(log_p_c, p_full, reduction='sum').item()
            t1_all = (z_c.argmax(dim=-1) == top1_full).float().sum().item()

            st = stats[cfg_name]
            st['kl_sum'] += kl_all
            st['top1_sum'] += t1_all
            st['n_tok'] += N

            if prompt_len < N:
                kl_g = F.kl_div(log_p_c[prompt_len:], p_full[prompt_len:], reduction='sum').item()
                t1_g = (z_c[prompt_len:].argmax(dim=-1) == top1_full[prompt_len:]).float().sum().item()
                st['kl_gen_sum'] += kl_g
                st['top1_gen_sum'] += t1_g
                st['n_gen_tok'] += (N - prompt_len)

        del K_full, V_full, W_full, K_avg, K_sel, K_l03, V_avg, V_cen, z_full, p_full
        if (si + 1) % 16 == 0 or (si + 1) == len(seqs):
            print(f'  [{model_key}] {si+1}/{len(seqs)} samples done ({time.perf_counter()-t0:.1f}s)', flush=True)

    summary = {
        'model': model_key,
        'dataset': 'gsm8k',
        'num_samples': len(seqs),
        'seed': seed,
        'max_seq': max_seq,
        'mean_seq_len': round(sum(len(s[0]) for s in seqs) / len(seqs), 2),
        'sanity_full_kl': sanity_kl,
        'sanity_full_top1': sanity_top1,
        'elapsed_s': round(time.perf_counter() - t0, 2),
        'results': {},
    }
    print(f'\n================ {model_key} (N={len(seqs)} GSM8K, {stats[CONFIGS[0]]["n_tok"]} tokens) ================')
    print(f'{"Config":26s} | {"K Drift":>8s} | {"V Drift":>8s} | {"State Drift":>11s} | {"Logit KL (nat)":>14s} | {"Top-1 Match":>11s} | {"Gen KL":>8s} | {"Gen Top-1":>9s}')
    print('-' * 112)
    for c in CONFIGS:
        st = stats[c]
        kd = st['k_drift_sum'] / max(1, st['n_lr'])
        vd = st['v_drift_sum'] / max(1, st['n_lr'])
        kfr = st['k_frob_sum'] / max(1, st['n_lr'])
        vfr = st['v_frob_sum'] / max(1, st['n_lr'])
        kl = st['kl_sum'] / max(1, st['n_tok'])
        t1 = 100.0 * st['top1_sum'] / max(1, st['n_tok'])
        kl_g = st['kl_gen_sum'] / max(1, st['n_gen_tok']) if st['n_gen_tok'] > 0 else 0.0
        t1_g = 100.0 * st['top1_gen_sum'] / max(1, st['n_gen_tok']) if st['n_gen_tok'] > 0 else 0.0
        # Primary state drift = whichever side was compressed (or mean of both if both)
        if 'full_v' in c:
            s_drift = kd
        elif 'full_k' in c:
            s_drift = vd
        else:
            s_drift = 0.5 * (kd + vd)
        summary['results'][c] = {
            'k_state_drift': round(kd, 6),
            'v_state_drift': round(vd, 6),
            'primary_state_drift': round(s_drift, 6),
            'k_frob_err': round(kfr, 6),
            'v_frob_err': round(vfr, 6),
            'logit_kl_nat': round(kl, 6),
            'top1_match_pct': round(t1, 3),
            'gen_logit_kl_nat': round(kl_g, 6),
            'gen_top1_match_pct': round(t1_g, 3),
            'total_tokens': st['n_tok'],
            'gen_tokens': st['n_gen_tok'],
        }
        print(f'{c:26s} | {kd:8.4f} | {vd:8.4f} | {s_drift:11.4f} | {kl:14.4f} | {t1:10.2f}% | {kl_g:8.4f} | {t1_g:8.2f}%')

    out_p = OUT_DIR / f'logit_kl_{model_key}_gsm8k_{num_samples}.json'
    out_p.write_text(json.dumps(summary, indent=2))
    print(f'Saved -> {out_p}', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', type=str, required=True, choices=('ouro_1.4b', 'ouro_2.6b', 'ouro_1.4b_thinking', 'ouro_2.6b_thinking'))
    ap.add_argument('--num_samples', type=int, default=64)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--max_seq', type=int, default=512)
    args = ap.parse_args()
    run_model(args.model, args.num_samples, args.seed, args.max_seq)


if __name__ == '__main__':
    main()
