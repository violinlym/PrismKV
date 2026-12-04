"""Fast 60-second Controlled KL Ablation for Head-A2KV v3:
Tests:
  1. Unified Joint A1+A2 Global Convex-Hull Solver over k in {0, 1, 2, 3, 4} (slots in {0, 2..8})
     across all 384 heads simultaneously (drains dead Sink/Local heads to feed Reasoning/Copy heads!).
  2. Exact Per-Loop Attention-Weighted Routing Cost w[l,h,r,t] vs loop-averaged w[l,h,t].
  3. Budget-aware / Loop-3 boosted Anchor Selection (kv_ha23 vs R3 vs l3_boost) at 50% & 75%.
  4. K/V asymmetric perturbation weighting (k_scale).
Evaluates exact 4-step next-token Logit KL vs Full KV on GSM8K + MATH500 + MBPP+ at br=0.50 and br=0.25!
"""
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

HERE = Path(__file__).resolve().parent
SYS_DIR = HERE.parent
sys.path.insert(0, str(SYS_DIR))
sys.path.insert(0, str(HERE))

from a2kv_backbone import HEAD_DIM, NUM_HEADS, NUM_LAYERS, NUM_LOOPS, PackedOuroBackbone
from a2kv_head_v2_anchored import HeadA2KVv2AnchoredEngine, select_coherent_anchors
from a2kv_head_v2_engine import extract_shared_head_v2_prefill
from datasets import MODEL_DIR, load_dataset

_PAIR_IDX = [
    [-1, 0, 1, 2],
    [0, -1, 3, 4],
    [1, 3, -1, 5],
    [2, 4, 5, -1],
]
_LEGAL_MASKS = [[m for m in range(1, 16) if (m & (1 << a))] for a in range(4)]
_POP = [bin(m).count('1') for m in range(16)]


def solve_joint_a1_a2_numpy(
    d6: np.ndarray,         # [L, H, 2, N, 6]
    head_norm: np.ndarray,  # [L, H, 2]
    tok_norm: np.ndarray,   # [L, H, 2, N] mean_r ||X||^2
    mass_lr: np.ndarray,    # [L, 4, H, N] per-loop mass
    br: float,
    anchor_mode: str = 'kv_ha23',
    use_per_loop_w: bool = False,
    gamma_evict: float = 2.0,
    evict_mode: str = 'norm',  # 'norm' (w * ||X||^2/E) or 'flat' (w * 2)
    l3_boost: float = 1.0,
    k_scale: float = 1.0,
    sink: int = 4,
    recent_min: int = 4,
    recent_frac: float = 0.0,
    allow_evict: bool = True,
):
    """Exact global Lagrangian convex-hull solver over (k_K, k_V) in {(0,0)} U ({1..4} x {1..4}) per (l,h,t)!
    Total slots per token s in {0, 2, 3, 4, 5, 6, 7, 8}.
    """
    L, H, _, N, _ = d6.shape
    mass_lhr = np.transpose(mass_lr, (0, 2, 3, 1)).astype(np.float32)  # [L, H, N, 4]
    mass_lh = mass_lhr.mean(axis=-1)  # [L, H, N]

    # Normalized d6: [L, H, 2, N, 6]
    d_sc = d6 / np.maximum(head_norm[:, :, :, None, None], 1e-6)
    if k_scale != 1.0:
        d_sc = d_sc.copy()
        d_sc[:, :, 0] *= float(k_scale)

    # Select coherent anchor per (L, H, 2)
    anchor_lhk = select_coherent_anchors(d_sc, mass_lh, anchor_mode, l3_boost)

    # Compute best_e[L, H, 2, N, 5] and best_m[L, H, 2, N, 5] for k in 1..4
    best_e = np.full((L, H, 2, N, 5), 1e30, dtype=np.float32)
    best_m = np.zeros((L, H, 2, N, 5), dtype=np.uint8)
    w_r_full = mass_lhr if use_per_loop_w else np.broadcast_to(mass_lh[..., None], (L, H, N, 4))

    for l in range(L):
        for h in range(H):
            wr = w_r_full[l, h]  # [N, 4]
            for kind in range(2):
                a = int(anchor_lhk[l, h, kind])
                c = d_sc[l, h, kind]  # [N, 6]
                be = best_e[l, h, kind]
                bm = best_m[l, h, kind]
                for m in _LEGAL_MASKS[a]:
                    k = _POP[m]
                    err = np.zeros(N, dtype=np.float32)
                    kept = [j for j in range(4) if (m & (1 << j))]
                    for r in range(4):
                        if m & (1 << r):
                            continue
                        if len(kept) == 1:
                            dr = c[:, _PAIR_IDX[r][kept[0]]]
                        else:
                            dr = np.minimum.reduce([c[:, _PAIR_IDX[r][j]] for j in kept])
                        mult = float(l3_boost) if r == 3 else 1.0
                        err += (wr[:, r] * mult) * dr
                    upd = err < be[:, k]
                    be[upd, k] = err[upd]
                    bm[upd, k] = m

    # Combine K and V per token (l, h, t) into exact joint curve over total slots s in {0, 2, 3, 4, 5, 6, 7, 8}!
    # For s in 2..8: min_{kK+kV=s, kK>=1, kV>=1} (best_e_K[kK] + best_e_V[kV])
    M = L * H * N
    eK = best_e[:, :, 0].reshape(M, 5)
    eV = best_e[:, :, 1].reshape(M, 5)
    mK = best_m[:, :, 0].reshape(M, 5)
    mV = best_m[:, :, 1].reshape(M, 5)

    joint_e = np.full((M, 9), 1e30, dtype=np.float32)
    joint_kK = np.ones((M, 9), dtype=np.uint8)
    joint_kV = np.ones((M, 9), dtype=np.uint8)

    # s = 0 (evict token: both K & V dropped!)
    if allow_evict:
        w_sum = w_r_full.sum(axis=-1).reshape(M)  # sum over 4 loops = 4 * mass_lh
        if evict_mode == 'norm':
            tn_sc = (tok_norm / np.maximum(head_norm[:, :, :, None], 1e-6))
            e_ev = (float(gamma_evict) * w_sum * (tn_sc[:, :, 1].reshape(M) + float(k_scale) * tn_sc[:, :, 0].reshape(M))).astype(np.float32)
        else:
            e_ev = (float(gamma_evict) * w_sum * (1.0 + float(k_scale))).astype(np.float32)
        # Protect sink and recent tokens (infinite eviction cost!)
        prot = np.zeros((L, H, N), dtype=bool)
        if sink > 0:
            prot[:, :, :min(N, sink)] = True
        rec = min(N, max(recent_min, math.ceil(recent_frac * N)))
        if rec > 0:
            prot[:, :, N - rec:] = True
        e_ev[prot.reshape(M)] = 1e30
        joint_e[:, 0] = e_ev
        joint_kK[:, 0] = 0
        joint_kV[:, 0] = 0

    for kK in range(1, 5):
        for kV in range(1, 5):
            s = kK + kV
            tot = eK[:, kK] + eV[:, kV]
            upd = tot < joint_e[:, s]
            joint_e[upd, s] = tot[upd]
            joint_kK[upd, s] = kK
            joint_kV[upd, s] = kV

    # Exact Lagrangian dual binary search over s in {0, 2, 3, 4, 5, 6, 7, 8}
    S_VALS = np.array([0, 2, 3, 4, 5, 6, 7, 8], dtype=np.float32)
    E_S = joint_e[:, [0, 2, 3, 4, 5, 6, 7, 8]]  # [M, 8]
    budget_slots = int(math.floor(L * 4 * H * 2 * N * br))

    lo, hi = 0.0, float(np.max(E_S[:, 1])) * 4.0 + float(np.max(np.where(E_S[:, 0] < 1e29, E_S[:, 0], 0.0))) + 1.0
    for _ in range(44):
        mid = 0.5 * (lo + hi)
        idx = np.argmin(E_S + mid * S_VALS[None, :], axis=-1)
        used = int(S_VALS[idx].sum())
        if used > budget_slots:
            lo = mid
        else:
            hi = mid
    idx = np.argmin(E_S + hi * S_VALS[None, :], axis=-1)
    chosen_s = S_VALS[idx].astype(np.int32)
    c_kK = joint_kK[np.arange(M), chosen_s]
    c_kV = joint_kV[np.arange(M), chosen_s]

    chosen = np.zeros((L, H, 2, N), dtype=np.uint8)
    chosen[:, :, 0] = np.where(c_kK > 0, mK[np.arange(M), c_kK], 0).reshape(L, H, N)
    chosen[:, :, 1] = np.where(c_kV > 0, mV[np.arange(M), c_kV], 0).reshape(L, H, N)
    live_frac = float((chosen_s > 0).mean())
    avg_k = float(chosen_s[chosen_s > 0].mean() * 0.5) if np.any(chosen_s > 0) else 0.0
    payload = float(chosen_s.sum()) / float(L * 4 * H * 2 * N)
    return chosen, anchor_lhk, live_frac, avg_k, payload


@torch.inference_mode()
def eval_4step_kl(packed, sh, full_logits4, full_toks4, chosen, anchor_lhk, metric_nearest=True):
    """Load exact chosen masks into HeadA2KVv2AnchoredEngine and compute mean 4-step KL vs Full KV."""
    N = sh['N']
    eng = HeadA2KVv2AnchoredEngine(
        packed, batch_size=1, max_len=N + 8, budget_ratio=1.0, prefill_budget_ratio=1.0,
        adaptive_tau=None, anchor_mode='kv_ha23', cost_mode='head_norm',
        metric_nearest=metric_nearest, compress_interval=32, stats_stride=4, omp_threads=8,
    )
    lkv = sh['kv_src']
    own_raw = np.full((NUM_LAYERS, NUM_HEADS, 2, N, 4), -1, dtype=np.int32)
    for l in range(NUM_LAYERS):
        for kind in range(2):
            for r in range(4):
                sel = (chosen[l, :, kind, :] & (1 << r)) != 0
                hs, ts = np.nonzero(sel)
                if len(hs) == 0:
                    continue
                sids = eng.vec_pool.pop(len(hs))
                own_raw[l, hs, kind, ts, r] = sids
                eng._kv_vec_slab[torch.from_numpy(sids).cuda().long()] = lkv[l][r][kind][
                    torch.from_numpy(hs).cuda().long(), torch.from_numpy(ts).cuda().long()
                ]
    from a2kv_centroid_ops import build_anchored_head_routes_cpu_omp
    peak_lh = sh['peak_lr'].max(axis=1)
    nls, rk_b, rv_b, pk_b, max_nl, _ = build_anchored_head_routes_cpu_omp(
        chosen, own_raw, anchor_lhk, peak_lh, d6=sh['d6'], metric_nearest=metric_nearest, num_threads=8
    )
    eng.peak_acc.zero_()
    eng.step_mass_delta.zero_()
    if max_nl > 0:
        eng.route_k[:, :, 0, :, :max_nl].copy_(torch.from_numpy(rk_b), non_blocking=True)
        eng.route_v[:, :, 0, :, :max_nl].copy_(torch.from_numpy(rv_b), non_blocking=True)
    nls_t = torch.from_numpy(nls).cuda()
    eng.live_len_write[:, 0, :].copy_(nls_t)
    eng.live_len_attn[:, 0, :].copy_(nls_t + 1)
    eng.n = N

    kls = []
    for step in range(4):
        tok_in = full_toks4[step]
        lg = eng.decode_step(tok_in, use_graph=False)[0, -1].float()
        ref = full_logits4[step].float()
        p = F.softmax(ref, dim=-1)
        kl = F.kl_div(F.log_softmax(lg, dim=-1), p, reduction='sum').item()
        kls.append(kl)
    eng.close()
    del eng
    return float(np.mean(kls))


@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_DIR, trust_remote_code=True, local_files_only=True,
        dtype=torch.bfloat16, attn_implementation='sdpa',
    ).cuda().eval()
    packed = PackedOuroBackbone(model, free_unpacked=True)

    # Load 8 items each from GSM8K, MATH500, MBPP+ = 24 items
    samples = []
    for ds in ('gsm8k', 'math500', 'mbpp_plus'):
        for it in load_dataset(ds)[:8]:
            ids = torch.tensor([it['context_ids']], device='cuda')
            sh = extract_shared_head_v2_prefill(packed, ids, obs_window=None, omp_threads=8)
            N = sh['N']
            # Compute tok_norm
            lkv = sh['kv_src']
            tn = np.empty((NUM_LAYERS, NUM_HEADS, 2, N), dtype=np.float32)
            for l in range(NUM_LAYERS):
                ks = torch.stack([lkv[l][r][0] for r in range(4)], dim=1).float()
                vs = torch.stack([lkv[l][r][1] for r in range(4)], dim=1).float()
                tn[l] = torch.stack([ks, vs], dim=1).square().sum(-1).mean(dim=2).clamp_min(1e-6).cpu().numpy()
            sh['tok_norm'] = tn
            # Exact Full KV 4-step reference logits
            eng_f = HeadA2KVv2AnchoredEngine(packed, 1, N + 8, budget_ratio=1.0, adaptive_tau=None, omp_threads=8)
            lg = eng_f.load_from_shared_prefill(sh)
            tok = lg[:, -1].argmax(-1, keepdim=True)
            toks4, logits4 = [], []
            for _ in range(4):
                toks4.append(tok.clone())
                lg = eng_f.decode_step(tok, use_graph=False)
                logits4.append(lg[0, -1].clone())
                tok = lg[:, -1].argmax(-1, keepdim=True)
            eng_f.close()
            del eng_f
            samples.append((ds, sh, logits4, toks4))
    print(f'Prepared {len(samples)} reference samples (8 GSM8K + 8 MATH500 + 8 MBPP+).', flush=True)

    for br in (0.50, 0.25):
        print(f'\n==================== BUDGET br={br:.2f} ({int(round((1-br)*100))}% comp) ====================', flush=True)
        # First measure v2 baseline exact KL
        v2_kls = {'gsm8k': [], 'math500': [], 'mbpp_plus': []}
        v2_lives = []
        for ds, sh, l4, t4 in samples:
            eng = HeadA2KVv2AnchoredEngine(
                packed, 1, sh['N'] + 8, budget_ratio=br, adaptive_tau=0.995,
                anchor_mode='kv_ha23', cost_mode='head_norm', metric_nearest=True,
                recent_frac=0.20, recent_min=16, sink_tokens=4, omp_threads=8,
            )
            eng.load_from_shared_prefill(sh)
            kls = []
            for step in range(4):
                lg = eng.decode_step(t4[step], use_graph=False)[0, -1].float()
                p = F.softmax(l4[step].float(), dim=-1)
                kls.append(F.kl_div(F.log_softmax(lg, dim=-1), p, reduction='sum').item())
            v2_kls[ds].append(float(np.mean(kls)))
            v2_lives.append(eng.avg_live_frac())
            eng.close()
            del eng
        g, m, b = np.mean(v2_kls['gsm8k']), np.mean(v2_kls['math500']), np.mean(v2_kls['mbpp_plus'])
        print(f'  {"v2_baseline (t995)":32s} | KL: GSM={g:.5f} MATH={m:.5f} MBPP={b:.5f} -> Avg={(g+m+b)/3:.5f} | live={100*np.mean(v2_lives):5.1f}%', flush=True)

        configs = [
            ('no_evict_kv23_avgW',          dict(anchor_mode='kv_ha23', use_per_loop_w=False, allow_evict=False, l3_boost=1.0, k_scale=1.0)),
            ('no_evict_R3_avgW',            dict(anchor_mode='R3',      use_per_loop_w=False, allow_evict=False, l3_boost=1.0, k_scale=1.0)),
            ('no_evict_kv23_loopW',         dict(anchor_mode='kv_ha23', use_per_loop_w=True,  allow_evict=False, l3_boost=1.0, k_scale=1.0)),
            ('no_evict_R3_loopW',           dict(anchor_mode='R3',      use_per_loop_w=True,  allow_evict=False, l3_boost=1.0, k_scale=1.0)),
            ('joint_kv23_avgW_g0.5',        dict(anchor_mode='kv_ha23', use_per_loop_w=False, allow_evict=True,  gamma_evict=0.5)),
            ('joint_kv23_avgW_g1.0',        dict(anchor_mode='kv_ha23', use_per_loop_w=False, allow_evict=True,  gamma_evict=1.0)),
            ('joint_kv23_avgW_g2.0',        dict(anchor_mode='kv_ha23', use_per_loop_w=False, allow_evict=True,  gamma_evict=2.0)),
            ('joint_kv23_avgW_g4.0',        dict(anchor_mode='kv_ha23', use_per_loop_w=False, allow_evict=True,  gamma_evict=4.0)),
            ('joint_kv23_avgW_g8.0',        dict(anchor_mode='kv_ha23', use_per_loop_w=False, allow_evict=True,  gamma_evict=8.0)),
            ('joint_kv23_loopW_g1.0',       dict(anchor_mode='kv_ha23', use_per_loop_w=True,  allow_evict=True,  gamma_evict=1.0)),
            ('joint_kv23_loopW_g2.0',       dict(anchor_mode='kv_ha23', use_per_loop_w=True,  allow_evict=True,  gamma_evict=2.0)),
            ('joint_kv23_loopW_g4.0',       dict(anchor_mode='kv_ha23', use_per_loop_w=True,  allow_evict=True,  gamma_evict=4.0)),
            ('joint_R3_loopW_g2.0',         dict(anchor_mode='R3',      use_per_loop_w=True,  allow_evict=True,  gamma_evict=2.0)),
            ('joint_R3_loopW_g4.0',         dict(anchor_mode='R3',      use_per_loop_w=True,  allow_evict=True,  gamma_evict=4.0)),
            ('joint_kv23_loopW_g2_l3b2',    dict(anchor_mode='kv_ha23', use_per_loop_w=True,  allow_evict=True,  gamma_evict=2.0, l3_boost=2.0)),
            ('joint_kv23_loopW_g2_ks0.5',   dict(anchor_mode='kv_ha23', use_per_loop_w=True,  allow_evict=True,  gamma_evict=2.0, k_scale=0.5)),
            ('joint_kv23_loopW_g2_ks2.0',   dict(anchor_mode='kv_ha23', use_per_loop_w=True,  allow_evict=True,  gamma_evict=2.0, k_scale=2.0)),
            ('joint_kv23_flat_g2.0',        dict(anchor_mode='kv_ha23', use_per_loop_w=True,  allow_evict=True,  gamma_evict=2.0, evict_mode='flat')),
        ]
        for cname, kw in configs:
            dk = {'gsm8k': [], 'math500': [], 'mbpp_plus': []}
            lvs, aks, plds = [], [], []
            for ds, sh, l4, t4 in samples:
                mass_lr = (sh['cov_lr'] / max(sh['cov_queries'], 1.0)).astype(np.float32)
                chosen, anc, lv, ak, pld = solve_joint_a1_a2_numpy(
                    sh['d6'], sh['norm2'], sh['tok_norm'], mass_lr, br, **kw
                )
                kl = eval_4step_kl(packed, sh, l4, t4, chosen, anc, metric_nearest=True)
                dk[ds].append(kl); lvs.append(lv); aks.append(ak); plds.append(pld)
            g, m, b = np.mean(dk['gsm8k']), np.mean(dk['math500']), np.mean(dk['mbpp_plus'])
            print(
                f'  {cname:32s} | KL: GSM={g:.5f} MATH={m:.5f} MBPP={b:.5f} -> Avg={(g+m+b)/3:.5f} '
                f'| live={100*np.mean(lvs):5.1f}% avg_k={np.mean(aks):.2f} pld={np.mean(plds):.3f}',
                flush=True,
            )


if __name__ == '__main__':
    main()
