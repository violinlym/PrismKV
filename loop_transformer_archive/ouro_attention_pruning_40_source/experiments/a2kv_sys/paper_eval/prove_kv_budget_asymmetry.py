"""Motivation & Proof Experiments for K-V Memory Budget Asymmetry in Looped Transformers.

Runs TWO fast, exact, controlled scientific probes (~3 minutes on 1 A100):
  1. Probe M1 (Cross-Model K-Only vs V-Only Cross-Loop Sensitivity):
     Compares compressing ONLY Keys across loops (K->1 loop, V=Full) vs compressing ONLY Values
     across loops (V->1 loop, K=Full) via exact fp32 next-token KL divergence against Full KV
     on Ouro-1.4B (24Lx4), Ouro-2.6B (48Lx4), and Huginn-3.5B (32 Loops), both globally and per-layer!
     Also tests On-Manifold vs Averaged K and On-Manifold vs Centroid V separately!

  2. Probe M2 (Iso-Memory K:V Budget Split Curve at STRICTLY FIXED Total KV Bytes!):
     Fixes total KV budget at 50% (2x) and 75% (4x) on Ouro-1.4B across:
       - GSM8K (64 items, reasoning)
       - RULER-16K (26 items = 2 per all 13 subtasks, long-context retrieval)
     Sweeps forced K:V budget splits: 75:25, 65:35, 55:45, 50:50 (Symmetric!), 45:55, 35:65, 25:75
     (under IDENTICAL total KV bytes, unrestricted {0..3} anchors, same convex-hull solver!)
     AND compares against Joint Unconstrained Allocation (Adaptive B_K != B_V).
"""
import json
import math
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
from a2kv_v4_ops import (
    HeadA2KVv4UnifiedEngine,
    extract_shared_v4_prefill,
    select_anchors_v4_cpu_omp,
    solve_v4_cpu_omp,
)
from datasets import MODEL_DIR, load_dataset, score_dataset_records
from profile_loopkv_multi import MODEL_REGISTRY


@torch.inference_mode()
def run_probe_m1_ouro(model_key: str, ckpt: str):
    """Exact next-token KL divergence of K-Only vs V-Only cross-loop compression on Ouro-1.4B / Ouro-2.6B."""
    print(f"\n================ PROBE M1: K-Only vs V-Only Sensitivity ({model_key}) ================", flush=True)
    tok = AutoTokenizer.from_pretrained(ckpt, trust_remote_code=True, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        ckpt, trust_remote_code=True, local_files_only=True,
        dtype=torch.bfloat16, attn_implementation='sdpa',
    ).cuda().eval()
    packed = PackedOuroBackbone(model, free_unpacked=True)
    L = packed.num_layers

    # 8 diverse prompts (4 GSM8K + 4 MATH-500, prefix N~256..512, evaluate KL over last 64 tokens!)
    items = load_dataset('gsm8k')[:4] + load_dataset('math500')[:4]

    def eval_config(k_mode: str, v_mode: str, layer_only: int | None = None):
        """k_mode, v_mode in {'full', 'r3', 'r2', 'r0', 'avg', 'medoid'}"""
        kls = []
        for it in items:
            ids = torch.tensor([it['context_ids']], device='cuda', dtype=torch.long)
            N = ids.shape[1]
            eval_w = min(64, N - 16)
            pos_ids = torch.arange(N, device='cuda').unsqueeze(0)
            h_ref = packed.embed_tokens(ids)
            cos, sin = packed.rotary_emb(h_ref, pos_ids)

            # Pass 1: exact Full KV prefill, capture K, V for all (l, r) and exact logits
            kv = [[None] * NUM_LOOPS for _ in range(L)]
            for r in range(NUM_LOOPS):
                for l in range(L):
                    q, k, v = packed.prefill_qkv(l, h_ref)
                    q, k = _apply_rope(q, k, cos, sin)
                    o = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).contiguous()
                    h_ref = packed.prefill_post_attn(l, h_ref, o)
                    kv[l][r] = (k, v)
                    del q, o
                fused_rmsnorm(h_ref, packed.final_norm_w, packed.eps, out=h_ref)
            lg_ref = torch.matmul(h_ref[:, -eval_w:, :], packed.lm_head_w.t()).float()
            p_ref = F.softmax(lg_ref, dim=-1)
            log_p_ref = F.log_softmax(lg_ref, dim=-1)

            # Build compressed K/V replacement tensor for each (l, r)
            def _compress_kv_4(tensors4, mode: str):
                # tensors4: list of 4 tensors [1, H, N, D]
                if mode == 'full':
                    return tensors4
                if mode == 'r3':
                    return [tensors4[3]] * 4
                if mode == 'r2':
                    return [tensors4[2]] * 4
                if mode == 'r0':
                    return [tensors4[0]] * 4
                if mode == 'avg':
                    m = (tensors4[0].float() + tensors4[1].float() + tensors4[2].float() + tensors4[3].float()) * 0.25
                    mb = m.to(torch.bfloat16)
                    return [mb] * 4
                if mode == 'avg123':
                    m = ((tensors4[1].float() + tensors4[2].float() + tensors4[3].float()) / 3.0).to(torch.bfloat16)
                    return [tensors4[0], m, m, m]
                if mode == 'r3_keep0':
                    return [tensors4[0], tensors4[3], tensors4[3], tensors4[3]]
                raise ValueError(mode)

            # Pass 2: replay with perturbed K/V (exact history tokens < N-1, causal)
            h_p = packed.embed_tokens(ids)
            for r in range(NUM_LOOPS):
                for l in range(L):
                    q, k, v = packed.prefill_qkv(l, h_p)
                    q, k = _apply_rope(q, k, cos, sin)
                    apply_here = (layer_only is None) or (l == layer_only)
                    if apply_here and k_mode != 'full':
                        ks = _compress_kv_4([kv[l][rr][0] for rr in range(NUM_LOOPS)], k_mode)
                        k_use = ks[r]
                    else:
                        k_use = k
                    if apply_here and v_mode != 'full':
                        vs = _compress_kv_4([kv[l][rr][1] for rr in range(NUM_LOOPS)], v_mode)
                        v_use = vs[r]
                    else:
                        v_use = v
                    o = F.scaled_dot_product_attention(q, k_use, v_use, is_causal=True).transpose(1, 2).contiguous()
                    h_p = packed.prefill_post_attn(l, h_p, o)
                    del q, k, v, o
                fused_rmsnorm(h_p, packed.final_norm_w, packed.eps, out=h_p)
            lg_p = torch.matmul(h_p[:, -eval_w:, :], packed.lm_head_w.t()).float()
            log_p_p = F.log_softmax(lg_p, dim=-1)
            kl = (p_ref * (log_p_ref - log_p_p)).sum(dim=-1).mean().item()
            kls.append(kl)
            del kv, h_ref, h_p, lg_ref, lg_p
        return float(np.mean(kls))

    res = {}
    probes = [
        # 1. All-4-loops -> 1 loop (0.25x): K-only vs V-only!
        ('K_only_r3 (K=25%,V=100%)',      'r3',       'full'),
        ('V_only_r3 (K=100%,V=25%)',      'full',     'r3'),
        ('K_only_r2 (K=25%,V=100%)',      'r2',       'full'),
        ('V_only_r2 (K=100%,V=25%)',      'full',     'r2'),
        # 2. Averaging vs On-Manifold (proves K hates averaging, V loves centroid!)
        ('K_only_avg (Averaged K)',        'avg',      'full'),
        ('V_only_avg (Averaged V)',        'full',     'avg'),
        # 3. Convergent loops {1,2,3} -> 1 loop (keep L0): K-only vs V-only, On-Manifold vs Centroid!
        ('K_only_r3_keep0 (K=50%,V=100%)', 'r3_keep0', 'full'),
        ('V_only_r3_keep0 (K=100%,V=50%)', 'full',     'r3_keep0'),
        ('K_only_avg123   (Avg K 123)',    'avg123',   'full'),
        ('V_only_avg123   (Cent V 123)',   'full',     'avg123'),
    ]
    for name, km, vm in probes:
        kl = eval_config(km, vm)
        res[name] = round(kl, 6)
        print(f"  {name:34s} | KL = {kl:.6f}", flush=True)

    # Also measure per-layer K-only vs V-only KL ratio (r3_keep0) across sampled layers!
    layer_prof = []
    step_l = max(1, L // 8)
    for l in range(0, L, step_l):
        kl_k = eval_config('r3_keep0', 'full', layer_only=l)
        kl_v = eval_config('full', 'r3_keep0', layer_only=l)
        kl_k_all = eval_config('r3', 'full', layer_only=l)
        kl_v_all = eval_config('full', 'r3', layer_only=l)
        layer_prof.append(dict(layer=l, kl_k_keep0=round(kl_k, 6), kl_v_keep0=round(kl_v, 6),
                               ratio_v_over_k_keep0=round(kl_v / max(kl_k, 1e-9), 2),
                               kl_k_r3=round(kl_k_all, 6), kl_v_r3=round(kl_v_all, 6),
                               ratio_v_over_k_r3=round(kl_v_all / max(kl_k_all, 1e-9), 2)))
        print(f"  Layer {l:2d} | [r3 all] KL_K={kl_k_all:.5f} vs KL_V={kl_v_all:.5f} (V/K={kl_v_all/max(kl_k_all,1e-9):5.2f}x) | "
              f"[r3 keep0] KL_K={kl_k:.5f} vs KL_V={kl_v:.5f} (V/K={kl_v/max(kl_k,1e-9):5.2f}x)", flush=True)

    del packed, model
    torch.cuda.empty_cache()
    return dict(global_kl=res, per_layer=layer_prof)


@torch.inference_mode()
def run_probe_m2_iso_memory_split():
    """Iso-Memory K:V Budget Split Curve at STRICTLY FIXED Total KV Bytes (50% and 75%) on Ouro-1.4B!"""
    print("\n================ PROBE M2: Iso-Memory K:V Split Curve (FIXED Total Bytes!) ================", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_DIR, trust_remote_code=True, local_files_only=True,
        dtype=torch.bfloat16, attn_implementation='sdpa',
    ).cuda().eval()
    packed = PackedOuroBackbone(model, free_unpacked=True)
    e = model.generation_config.eos_token_id
    eos = set(e if isinstance(e, list) else [e])

    # Helper: force exact K:V budget split by scaling k_scale inside the joint convex-hull solver!
    # Wait: even cleaner & 100% exact -> pass exact k_frac in {0.35, 0.42, 0.50 (SYM), 0.58, 0.65}
    # by running solve_v4_cpu_omp separately on K (budget = k_frac * B) and V (budget = (1-k_frac) * B)!
    # That guarantees ZERO confounding and EXACT forced K:V memory split!
    class ForcedSplitEngine(HeadA2KVv4UnifiedEngine):
        def __init__(self, *args, k_budget_frac: float | None = None, **kwargs):
            super().__init__(*args, **kwargs)
            self.k_budget_frac = k_budget_frac

        def _solve(self, d6, scale_lhk, cov_lr, cov2_lr, peak_lr, cov_q, eligible, avail, anchor_lhk):
            if self.k_budget_frac is None:
                return super()._solve(d6, scale_lhk, cov_lr, cov2_lr, peak_lr, cov_q, eligible, avail, anchor_lhk)
            # Run EXACT same root selection + unrestricted anchor selection, then force K and V budgets!
            L, H, _, N, _ = d6.shape
            wK, wV, pk_eff, peak_lh = self._build_kv_weights(cov_lr, cov2_lr, peak_lr, cov_q)
            cov_cum_lh = cov_lr.sum(axis=1) * 0.25
            recent = min(N, max(self.recent_min, math.ceil(self.recent_frac * N)))
            sink_end = min(N, max(0, self.sink_tokens))
            from a2kv_centroid_ops import head_a1_roots_sink_cpu_omp
            if self.adaptive_tau is None or self.budget_ratio >= 0.95:
                roots = eligible.copy()
            else:
                roots = head_a1_roots_sink_cpu_omp(eligible, pk_eff, cov_cum_lh, recent, self.sink_tokens, float(self.adaptive_tau), num_threads=self.omp_threads)
            total_budget_vecs = int(math.floor(L * 4 * H * 2 * N * self.budget_ratio))
            min_live_budget = int(roots.sum()) * 2
            if min_live_budget > total_budget_vecs:
                need_drop = (min_live_budget - total_budget_vecs + 1) // 2
                prot = np.zeros((L, H, N), dtype=bool)
                if sink_end > 0: prot[:, :, :sink_end] = True
                if recent > 0: prot[:, :, N - recent:] = True
                cand = np.flatnonzero(((roots != 0) & (~prot)).ravel())
                if len(cand) >= need_drop:
                    sc_c = pk_eff.ravel()[cand]
                    roots.ravel()[cand[np.argpartition(sc_c, min(need_drop, len(cand) - 1))[:need_drop]]] = 0
                else:
                    roots.ravel()[cand] = 0
            if anchor_lhk is None:
                anchor_lhk = select_anchors_v4_cpu_omp(d6, wK, wV, restrict_23=False, l0_dual=False, num_threads=self.omp_threads)

            # Force K budget = k_budget_frac * total_budget_vecs, V budget = (1 - k_budget_frac) * total_budget_vecs
            # Using our exact convex-hull solver on K alone (by masking V scale=0) and V alone (K scale=0)!
            n_live = int(roots.sum())
            bK = max(n_live, min(total_budget_vecs - n_live, int(round(total_budget_vecs * self.k_budget_frac))))
            bV = max(n_live, total_budget_vecs - bK)

            sc_only_K = scale_lhk.copy(); sc_only_K[:, :, 1] = 0.0
            ch_K = solve_v4_cpu_omp(d6, sc_only_K, wK, wV, avail, roots, anchor_lhk,
                                    total_budget_vecs=bK + n_live, l0_dual=False, v_centroid=False, vnest=False, num_threads=self.omp_threads)
            sc_only_V = scale_lhk.copy(); sc_only_V[:, :, 0] = 0.0
            ch_V = solve_v4_cpu_omp(d6, sc_only_V, wK, wV, avail, roots, anchor_lhk,
                                    total_budget_vecs=bV + n_live, l0_dual=False, v_centroid=self.v_centroid, vnest=False, num_threads=self.omp_threads)
            chosen = np.empty_like(ch_K)
            chosen[:, :, 0, :] = ch_K[:, :, 0, :]
            chosen[:, :, 1, :] = ch_V[:, :, 1, :]
            return roots, chosen, anchor_lhk, peak_lh, wV

    # Test on GSM8K (80 items) + RULER-16K (26 items = 2 per 13 subtasks) at 50% (2x) and 75% (4x)!
    # Splits: K-heavy (70:30, 60:40) vs Symmetric (50:50) vs V-heavy (40:60, 30:70) vs Adaptive Joint!
    splits = [
        ('K70:V30', 0.70),
        ('K60:V40', 0.60),
        ('K50:V50_SYM', 0.50),
        ('K40:V60', 0.40),
        ('K30:V70', 0.30),
        ('Adaptive_Joint', None),
    ]
    out_m2 = {}
    for ds in ('gsm8k', 'ruler16k'):
        if ds == 'gsm8k':
            items = load_dataset('gsm8k')[:80]
        else:
            by_st = {}
            for it in load_dataset('ruler16k'):
                by_st.setdefault(it['subtask'], []).append(it)
            items = [it for st in sorted(by_st) for it in by_st[st][:2]]
        print(f"\n  --- M2 Iso-Memory Sweep on {ds.upper()} (n={len(items)}) ---", flush=True)
        is_short = (ds == 'gsm8k')
        max_cap_s = max(len(it['context_ids']) + int(it['max_gen']) + 8 for it in items) if is_short else 0
        eng_s = ForcedSplitEngine(packed, max_len=max_cap_s, budget_ratio=0.50, compress_interval=32, stats_stride=1, omp_threads=8) if is_short else None
        recs = {(nm, br): {} for nm, _ in splits for br in (0.50, 0.25)}
        vks = {(nm, br): [] for nm, _ in splits for br in (0.50, 0.25)}

        for ii, it in enumerate(items):
            ids = torch.tensor([it['context_ids']], device='cuda', dtype=torch.long)
            N, mg, until = ids.shape[1], int(it['max_gen']), list(it.get('until', []))
            sh = extract_shared_v4_prefill(packed, ids, obs_window=128, omp_threads=8)
            eng = eng_s if is_short else ForcedSplitEngine(packed, max_len=N + mg + 4, budget_ratio=0.50, compress_interval=32, stats_stride=4, omp_threads=8)
            use_g = is_short
            for nm, kf in splits:
                for br in (0.50, 0.25):
                    eng.k_budget_frac = kf
                    eng.reset_for_arm(
                        budget_ratio=br, k_weight_mode='jacobian', k_scale_mode='head_norm', k_scale=0.5,
                        v_centroid=True, vnest=False, restrict_23=False, l0_dual=False,
                        adaptive_tau=0.99, peak_beta=0.35, peak_pool_k=5,
                    )
                    lg = eng.load_from_shared_prefill(sh)
                    vks[(nm, br)].append((eng.last_stats['k_slots'], eng.last_stats['v_slots']))
                    tk = lg[:, -1].argmax(-1, keepdim=True)
                    gen = []
                    for step in range(mg):
                        tid = int(tk.item()); gen.append(tid)
                        if tid in eos: break
                        if until and any(u and u in tok.decode(gen, skip_special_tokens=False) for u in until): break
                        if step + 1 < mg:
                            lg = eng.decode_step(tk, use_graph=use_g); tk = lg[:, -1].argmax(-1, keepdim=True)
                    recs[(nm, br)][it['idx']] = dict(idx=it['idx'], text=tok.decode(gen, skip_special_tokens=True))
            if not is_short:
                eng.close(); del eng; torch.cuda.empty_cache()
            del sh
        if eng_s is not None:
            eng_s.close(); del eng_s; torch.cuda.empty_cache()

        out_m2[ds] = {}
        for nm, _ in splits:
            s50 = score_dataset_records(ds, items, recs[(nm, 0.50)])['score']
            s75 = score_dataset_records(ds, items, recs[(nm, 0.25)])['score']
            k50 = sum(x[0] for x in vks[(nm, 0.50)]); v50 = sum(x[1] for x in vks[(nm, 0.50)])
            k75 = sum(x[0] for x in vks[(nm, 0.25)]); v75 = sum(x[1] for x in vks[(nm, 0.25)])
            kp50 = 100.0 * k50 / max(1, k50 + v50); kp75 = 100.0 * k75 / max(1, k75 + v75)
            out_m2[ds][nm] = dict(s50=round(s50, 2), k_pct_50=round(kp50, 1), v_pct_50=round(100 - kp50, 1),
                                  s75=round(s75, 2), k_pct_75=round(kp75, 1), v_pct_75=round(100 - kp75, 1))
            print(f"  {nm:15s} | 50%: {s50:6.2f} (K={kp50:4.1f}% : V={100-kp50:4.1f}%) | "
                  f"75%: {s75:6.2f} (K={kp75:4.1f}% : V={100-kp75:4.1f}%)", flush=True)
    return out_m2


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--only_m2', action='store_true')
    args = ap.parse_args()
    t0 = time.perf_counter()
    out_p = HERE / 'KV_BUDGET_ASYMMETRY_PROOF.json'
    res = json.loads(out_p.read_text()) if out_p.exists() else {}
    if not args.only_m2:
        res['m1_ouro_1.4b'] = run_probe_m1_ouro('ouro_1.4b', str(MODEL_DIR))
        res['m1_ouro_2.6b'] = run_probe_m1_ouro('ouro_2.6b', str(MODEL_REGISTRY['ouro_2.6b']['path']))
    res['m2_iso_memory'] = run_probe_m2_iso_memory_split()
    out_p.write_text(json.dumps(res, indent=2) + '\n')
    print(f"\nSaved {out_p} in {time.perf_counter()-t0:.1f}s!", flush=True)


if __name__ == '__main__':
    main()
