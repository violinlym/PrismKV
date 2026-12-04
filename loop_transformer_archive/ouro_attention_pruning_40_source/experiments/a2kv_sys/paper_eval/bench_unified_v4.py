"""Fast Controlled Design Sweep for ZERO-BRANCH, UNRESTRICTED-ANCHOR Unified K-V Asymmetric Method (v4).

Evaluates 5 completely unified (ZERO `if N >= 1024`, ZERO `if br < 0.30`, ZERO `{2,3}` restriction!)
candidates directly against exact Full KV & current branched v3 on identical item subsets across:
  - Short reasoning : GSM8K (150 items), MATH-500 (80 items)
  - Long context    : RULER-16K (39 items = 3/subtask x 13 subtasks), LongBench (all 64 items)
at BOTH 50% (2x) AND 75% (4x) Pure BF16 compression!
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
SYS_DIR = HERE.parent
sys.path.insert(0, str(SYS_DIR))
sys.path.insert(0, str(HERE))

from a2kv_backbone import PackedOuroBackbone
from a2kv_engine import FULL_BYTES_PER_TOK
from a2kv_v4_ops import HeadA2KVv4UnifiedEngine, extract_shared_v4_prefill
from datasets import MODEL_DIR, RESULTS_ROOT, load_dataset, score_dataset_records


# 6 ZERO-BRANCH UNIFIED CANDIDATES (identical config across ALL datasets, lengths, and compression ratios!)
# ALL use UNRESTRICTED independent K & V anchors a_K, a_V in {0, 1, 2, 3} and ZERO `if N >= 1024` / `if br < 0.30`!
CANDIDATES = {
    # 0. Symmetric Control: unrestricted {0..3} anchors, wK=wV=alpha, 1:1 head_norm, On-Manifold K & V
    'U0_sym_ctrl': dict(
        k_weight_mode='mass', k_scale_mode='head_norm', k_scale=1.0, center_key_diff=False,
        v_centroid=False, vnest=False, restrict_23=False, l0_dual=False,
        adaptive_tau=0.99, peak_beta=0.0, peak_pool_k=1,
    ),
    # 1. Pure Zero-Hyperparam First-Principles Physics:
    #    Softmax Shift-Invariant Centered-K + Jacobian wK=alpha*(1-alpha) + physics s_K + On-Manifold K vs Centroid V!
    'U1_shift_phys': dict(
        k_weight_mode='jacobian', k_scale_mode='physics', k_scale=1.0, center_key_diff=True,
        v_centroid=True, vnest=False, restrict_23=False, l0_dual=False,
        adaptive_tau=0.99, peak_beta=0.0, peak_pool_k=1,
    ),
    # 2. Shift-Invariant Centered-K + Jacobian + Head-Norm 0.5 + Centroid V
    'U2_shift_hn05': dict(
        k_weight_mode='jacobian', k_scale_mode='head_norm', k_scale=0.5, center_key_diff=True,
        v_centroid=True, vnest=False, restrict_23=False, l0_dual=False,
        adaptive_tau=0.99, peak_beta=0.0, peak_pool_k=1,
    ),
    # 3. Shift-Invariant Centered-K + Jacobian + Head-Norm 0.25 (strong V-over-K budget priority!) + Centroid V
    'U3_shift_hn25': dict(
        k_weight_mode='jacobian', k_scale_mode='head_norm', k_scale=0.25, center_key_diff=True,
        v_centroid=True, vnest=False, restrict_23=False, l0_dual=False,
        adaptive_tau=0.99, peak_beta=0.0, peak_pool_k=1,
    ),
    # 4. Shift-Invariant Centered-K + Jacobian + Head-Norm 0.35 + Unified Gentle Peak (beta=0.35, pool=5)
    'U4_shift_pk': dict(
        k_weight_mode='jacobian', k_scale_mode='head_norm', k_scale=0.35, center_key_diff=True,
        v_centroid=True, vnest=False, restrict_23=False, l0_dual=False,
        adaptive_tau=0.99, peak_beta=0.35, peak_pool_k=5,
    ),
    # 5. Value-Nested (mask_K subseteq mask_V) + Shift-Invariant Centered-K + Jacobian + Centroid V + Unified Peak!
    'U5_vnest_pk': dict(
        k_weight_mode='jacobian', k_scale_mode='head_norm', k_scale=0.35, center_key_diff=True,
        v_centroid=True, vnest=True, restrict_23=False, l0_dual=False,
        adaptive_tau=0.99, peak_beta=0.35, peak_pool_k=5,
    ),
}


def pick_items(ds: str):
    items = load_dataset(ds)
    if ds == 'gsm8k':
        return items[:100]
    if ds == 'math500':
        return items[:60]
    if ds == 'ruler16k':
        # 3 items per subtask across all 13 subtasks = 39 items!
        by_st = {}
        for it in items:
            by_st.setdefault(it['subtask'], []).append(it)
        out = []
        for st in sorted(by_st):
            out.extend(by_st[st][:3])
        return out
    if ds == 'longbench':
        return items  # all 64
    raise ValueError(ds)


def load_ref_scores(ds: str, items: list[dict]) -> dict[str, float]:
    out = {}
    for m in ('full', 'head_a2kv_v3_50', 'head_a2kv_v3hc_75'):
        mdir = RESULTS_ROOT / ds / m
        recs = {}
        for it in items:
            p = mdir / f"{it['idx']:04d}.json"
            if p.exists():
                recs[it['idx']] = json.loads(p.read_text())
        if len(recs) == len(items):
            out[m] = score_dataset_records(ds, items, recs)['score']
    return out


@torch.inference_mode()
def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--datasets', type=str, default='gsm8k,math500,ruler16k,longbench')
    ap.add_argument('--out', type=str, default=str(HERE / 'UNIFIED_V4_DESIGN_SWEEP.json'))
    args = ap.parse_args()
    ds_list = [x.strip() for x in args.datasets.split(',') if x.strip()]

    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    t_start = time.perf_counter()

    tok = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_DIR, trust_remote_code=True, local_files_only=True,
        dtype=torch.bfloat16, attn_implementation='sdpa',
    ).cuda().eval()
    packed = PackedOuroBackbone(model, free_unpacked=True)
    e = model.generation_config.eos_token_id
    eos = set(e if isinstance(e, list) else [e])

    summary = {}
    for ds in ds_list:
        items = pick_items(ds)
        refs = load_ref_scores(ds, items)
        print(f"\n================ {ds.upper()} (n={len(items)}) ================", flush=True)
        print(f"  REF: full={refs.get('full', 0):.2f} | v3_50={refs.get('head_a2kv_v3_50', 0):.2f} | v3_75={refs.get('head_a2kv_v3hc_75', 0):.2f}", flush=True)

        max_tot = max(len(it['context_ids']) + int(it['max_gen']) + 4 for it in items)
        is_short_cap = (max_tot <= 3072)
        eng_50 = None
        if is_short_cap:
            eng_50 = HeadA2KVv4UnifiedEngine(packed, max_len=3072, budget_ratio=0.50, compress_interval=32, stats_stride=1, omp_threads=10)

        recs_all = {(cn, br): {} for cn in CANDIDATES for br in (0.50, 0.25)}
        stats_all = {(cn, br): [] for cn in CANDIDATES for br in (0.50, 0.25)}

        t_ds = time.perf_counter()
        for ii, it in enumerate(items):
            ids = torch.tensor([it['context_ids']], device='cuda', dtype=torch.long)
            N = ids.shape[1]
            max_gen = int(it['max_gen'])
            until = list(it.get('until', []))
            sh = extract_shared_v4_prefill(packed, ids, obs_window=128, omp_threads=10)

            if ii == 0:
                normV2 = np.maximum(sh['norm2'][:, :, 1], 1e-6)
                normK2 = np.maximum(sh['norm2'][:, :, 0], 1e-6)
                phys_ratio = (sh['resv2_lr'].mean(axis=1) / normV2) * (sh['q2_lr'].mean(axis=1) / (128.0 * 128.0)) * normK2
                cent_ratio = sh['d6_k_cent'].mean(axis=(1, 2, 3)) / np.maximum(sh['d6'][:, :, 0].mean(axis=(1, 2, 3)), 1e-6)
                print(f"  [Physics Check N={N}] median(s_K_phys*normK2)={np.median(phys_ratio):.3f} | Softmax-Centered dK/raw_dK: L0={cent_ratio[0]:.3f}, median={np.median(cent_ratio):.3f}", flush=True)

            if is_short_cap:
                eng = eng_50
                use_g = True
                own_eng = False
            else:
                eng = HeadA2KVv4UnifiedEngine(packed, max_len=N + max_gen + 4, budget_ratio=0.50, compress_interval=32, stats_stride=4, omp_threads=10)
                use_g = (max_gen > 64)
                own_eng = True

            for cn, cfg in CANDIDATES.items():
                for br in (0.50, 0.25):
                    eng.reset_for_arm(budget_ratio=br, **cfg)
                    lg = eng.load_from_shared_prefill(sh)
                    st = dict(eng.last_stats)
                    tk = lg[:, -1].argmax(-1, keepdim=True)
                    gen = []
                    for step in range(max_gen):
                        tid = int(tk.item()); gen.append(tid)
                        if tid in eos: break
                        if until and any(u and u in tok.decode(gen, skip_special_tokens=False) for u in until): break
                        if step + 1 < max_gen:
                            lg = eng.decode_step(tk, use_graph=use_g)
                            tk = lg[:, -1].argmax(-1, keepdim=True)
                    end_pld = eng.resident_kv_bytes() / float(FULL_BYTES_PER_TOK * max(1, eng.n))
                    st['end_pld'] = end_pld
                    stats_all[(cn, br)].append(st)
                    recs_all[(cn, br)][it['idx']] = dict(idx=it['idx'], text=tok.decode(gen, skip_special_tokens=True))

            if own_eng:
                eng.close(); del eng; torch.cuda.empty_cache()
            del sh
            if (ii + 1) % 10 == 0 or (ii + 1) == len(items):
                print(f"  [{ds}] {ii+1}/{len(items)} ({time.perf_counter()-t_ds:.1f}s)", flush=True)

        if eng_50 is not None:
            eng_50.close(); del eng_50; torch.cuda.empty_cache()

        summary[ds] = dict(ref=refs, cands={})
        print(f"\n  --- {ds.upper()} SUMMARY (n={len(items)}) ---", flush=True)
        for cn in CANDIDATES:
            s50 = score_dataset_records(ds, items, recs_all[(cn, 0.50)])['score']
            s75 = score_dataset_records(ds, items, recs_all[(cn, 0.25)])['score']
            p50 = float(np.mean([x['end_pld'] for x in stats_all[(cn, 0.50)]]))
            p75 = float(np.mean([x['end_pld'] for x in stats_all[(cn, 0.25)]]))
            vk50 = float(np.mean([x['v_over_k'] for x in stats_all[(cn, 0.50)]]))
            vk75 = float(np.mean([x['v_over_k'] for x in stats_all[(cn, 0.25)]]))
            lv75 = float(np.mean([x['live_pct'] for x in stats_all[(cn, 0.25)]]))
            ad75 = float(np.mean([x['anc_diff_pct'] for x in stats_all[(cn, 0.25)]]))
            ak_h = np.mean([x['anc_k_hist'] for x in stats_all[(cn, 0.25)]], axis=0)
            av_h = np.mean([x['anc_v_hist'] for x in stats_all[(cn, 0.25)]], axis=0)
            summary[ds]['cands'][cn] = dict(
                s50=round(s50, 2), s75=round(s75, 2), p50=round(p50, 4), p75=round(p75, 4),
                vk50=round(vk50, 3), vk75=round(vk75, 3), lv75=round(lv75, 1), anc_diff_pct=round(ad75, 1),
                anc_k=[round(float(x), 1) for x in ak_h], anc_v=[round(float(x), 1) for x in av_h],
            )
            print(
                f"  {cn:12s} | 50%={s50:6.2f} (pld={p50:.3f}, V/K={vk50:.2f}) | "
                f"75%={s75:6.2f} (pld={p75:.3f}, V/K={vk75:.2f}, live={lv75:.1f}%, anc_diff={ad75:.1f}%, "
                f"aK={np.round(ak_h,0).astype(int).tolist()}, aV={np.round(av_h,0).astype(int).tolist()})",
                flush=True,
            )

    out_p = Path(args.out)
    out_p.write_text(json.dumps(summary, indent=2) + '\n')
    print(f"\nSaved {out_p} in {time.perf_counter()-t_start:.1f}s!", flush=True)


if __name__ == '__main__':
    main()
