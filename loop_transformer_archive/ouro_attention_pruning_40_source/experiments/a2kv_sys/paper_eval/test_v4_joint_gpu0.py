"""Fast GPU-0 Validation of Exact Anisotropic Query-Projected Key + Voronoi Centroid V + Unified Joint k=0 Solver.

Tests on GSM8K (48 items) + RULER-16K (26 items = 2/subtask) at BOTH 50% (2x) and 75% (4x),
including the 2x2 Geometry Ablation (On-Manifold K vs Centroid K x On-Manifold V vs Centroid V)
and direct comparison against exact Full KV and Branched v3 on the EXACT same items!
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
from a2kv_v4_k0_ops import HeadA2KVv4JointEngine, extract_shared_v4j_prefill
from datasets import MODEL_DIR, RESULTS_ROOT, load_dataset, score_dataset_records

ARMS = {
    # 0. PURE ZERO-HYPERPARAM EXACT FIRST-PRINCIPLES: Q-projected shift-inv On-Manifold K + Centroid V + Joint k=0
    'J0_QProj_Exact': dict(
        k_weight_mode='mass', k_scale_mode='qproj', k_scale=1.0,
        k_centroid=False, v_centroid=True, allow_evict=True,
        evict_c=1.0, evict_peak_beta=0.0, peak_beta=0.0, peak_pool_k=1,
    ),
    # 1. Exact QProj + gentle peak protection + evict_c=2.0
    'J1_QProj_Ev2Pk': dict(
        k_weight_mode='mass', k_scale_mode='qproj', k_scale=1.0,
        k_centroid=False, v_centroid=True, allow_evict=True,
        evict_c=2.0, evict_peak_beta=0.25, peak_beta=0.25, peak_pool_k=5,
    ),
    # 2. Exact QProj + gentle peak protection + evict_c=4.0
    'J2_QProj_Ev4Pk': dict(
        k_weight_mode='mass', k_scale_mode='qproj', k_scale=1.0,
        k_centroid=False, v_centroid=True, allow_evict=True,
        evict_c=4.0, evict_peak_beta=0.25, peak_beta=0.25, peak_pool_k=5,
    ),
    # 3. 2x2 Ablation: Centroid K + Centroid V (proves Key hates cross-loop averaging!)
    'J3_CentK_CentV': dict(
        k_weight_mode='mass', k_scale_mode='qproj', k_scale=1.0,
        k_centroid=True, v_centroid=True, allow_evict=True,
        evict_c=2.0, evict_peak_beta=0.25, peak_beta=0.25, peak_pool_k=5,
    ),
    # 4. 2x2 Ablation: On-Manifold K + On-Manifold V (proves Centroid V unlocks K>V gain!)
    'J4_ManK_ManV': dict(
        k_weight_mode='mass', k_scale_mode='qproj', k_scale=1.0,
        k_centroid=False, v_centroid=False, allow_evict=True,
        evict_c=2.0, evict_peak_beta=0.25, peak_beta=0.25, peak_pool_k=5,
    ),
    # 5. Control: No token eviction (s>=2 always)
    'J5_NoEvict': dict(
        k_weight_mode='mass', k_scale_mode='qproj', k_scale=1.0,
        k_centroid=False, v_centroid=True, allow_evict=False,
        evict_c=2.0, evict_peak_beta=0.25, peak_beta=0.25, peak_pool_k=5,
    ),
}


def pick_items(ds: str):
    items = load_dataset(ds)
    if ds == 'gsm8k':
        return items[:48]
    if ds == 'ruler16k':
        by_st = {}
        for it in items:
            by_st.setdefault(it['subtask'], []).append(it)
        return [it for st in sorted(by_st) for it in by_st[st][:2]]  # 26 items
    raise ValueError(ds)


def load_refs(ds: str, items: list[dict]) -> dict[str, float]:
    out = {}
    for m in ('full', 'head_a2kv_v3_50', 'head_a2kv_v3hc_75', 'flashloop', 'loopkv_m'):
        mdir = RESULTS_ROOT / ds / m
        recs = {it['idx']: json.loads((mdir / f"{it['idx']:04d}.json").read_text())
                for it in items if (mdir / f"{it['idx']:04d}.json").exists()}
        if len(recs) == len(items):
            out[m] = score_dataset_records(ds, items, recs)['score']
    return out


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    tok = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_DIR, trust_remote_code=True, local_files_only=True,
        dtype=torch.bfloat16, attn_implementation='sdpa',
    ).cuda().eval()
    packed = PackedOuroBackbone(model, free_unpacked=True)
    e = model.generation_config.eos_token_id
    eos = set(e if isinstance(e, list) else [e])

    summary = {}
    for ds in ('gsm8k', 'ruler16k'):
        t0 = time.perf_counter()
        items = pick_items(ds)
        refs = load_refs(ds, items)
        is_short = (ds == 'gsm8k')
        max_cap_s = max(len(it['context_ids']) + int(it['max_gen']) + 8 for it in items) if is_short else 0
        eng_s = HeadA2KVv4JointEngine(packed, max_len=max_cap_s, budget_ratio=0.50, compress_interval=32, stats_stride=1, omp_threads=8) if is_short else None

        recs = {(an, br): {} for an in ARMS for br in (0.50, 0.25)}
        sts = {(an, br): [] for an in ARMS for br in (0.50, 0.25)}
        for idx_i, it in enumerate(items):
            ids = torch.tensor([it['context_ids']], device='cuda', dtype=torch.long)
            N, mg, until = ids.shape[1], int(it['max_gen']), list(it.get('until', []))
            sh = extract_shared_v4j_prefill(packed, ids, obs_window=128, omp_threads=8)
            eng = eng_s if is_short else HeadA2KVv4JointEngine(packed, max_len=N + mg + 4, budget_ratio=0.50, compress_interval=32, stats_stride=4, omp_threads=8)
            use_g = is_short or (mg > 64)
            for an, cfg in ARMS.items():
                for br in (0.50, 0.25):
                    eng.reset_for_arm(budget_ratio=br, **cfg)
                    lg = eng.load_from_shared_prefill(sh)
                    st = dict(eng.last_stats)
                    tk = lg[:, -1].argmax(-1, keepdim=True)
                    gen = []
                    for step in range(mg):
                        tid = int(tk.item()); gen.append(tid)
                        if tid in eos: break
                        if until and any(u and u in tok.decode(gen, skip_special_tokens=False) for u in until): break
                        if step + 1 < mg:
                            lg = eng.decode_step(tk, use_graph=use_g); tk = lg[:, -1].argmax(-1, keepdim=True)
                    st['end_pld'] = round(eng.resident_kv_bytes() / float(FULL_BYTES_PER_TOK * max(1, eng.n)), 4)
                    recs[(an, br)][it['idx']] = dict(idx=it['idx'], text=tok.decode(gen, skip_special_tokens=True))
                    sts[(an, br)].append(st)
            if not is_short:
                eng.close(); del eng; torch.cuda.empty_cache()
            del sh
            if (idx_i + 1) % 16 == 0 or (idx_i + 1) == len(items):
                print(f'  [{ds}] {idx_i+1}/{len(items)} ({time.perf_counter()-t0:.1f}s)', flush=True)
        if eng_s is not None:
            eng_s.close(); del eng_s

        print(f'\n================ V4-JOINT EXACT Q-PROJ + CENTROID V: {ds.upper()} (n={len(items)}, {time.perf_counter()-t0:.1f}s) ================', flush=True)
        print('  REFS: ' + ' | '.join(f'{k}={v:.2f}' for k, v in refs.items()), flush=True)
        summary[ds] = dict(ref=refs, arms={})
        for an in ARMS:
            s50 = score_dataset_records(ds, items, recs[(an, 0.50)])['score']
            s75 = score_dataset_records(ds, items, recs[(an, 0.25)])['score']
            k50 = np.mean([x['k_pct'] for x in sts[(an, 0.50)]])
            k75 = np.mean([x['k_pct'] for x in sts[(an, 0.25)]])
            lv50 = np.mean([x['live_pct'] for x in sts[(an, 0.50)]])
            lv75 = np.mean([x['live_pct'] for x in sts[(an, 0.25)]])
            p50 = np.mean([x['end_pld'] for x in sts[(an, 0.50)]])
            p75 = np.mean([x['end_pld'] for x in sts[(an, 0.25)]])
            l0k75 = np.mean([x['l0_k_slots_per_live'] for x in sts[(an, 0.25)]])
            l0v75 = np.mean([x['l0_v_slots_per_live'] for x in sts[(an, 0.25)]])
            summary[ds]['arms'][an] = dict(
                s50=round(s50, 2), k50=round(float(k50), 1), lv50=round(float(lv50), 1), p50=round(float(p50), 4),
                s75=round(s75, 2), k75=round(float(k75), 1), lv75=round(float(lv75), 1), p75=round(float(p75), 4),
            )
            print(
                f'  {an:15s} | 50%={s50:6.2f} (K={k50:4.1f}%:V={100-k50:4.1f}%, live={lv50:5.1f}%, pld={p50:.3f}) | '
                f'75%={s75:6.2f} (K={k75:4.1f}%:V={100-k75:4.1f}%, live={lv75:5.1f}%, L0_KV={l0k75:.2f}/{l0v75:.2f}, pld={p75:.3f})',
                flush=True,
            )
    (HERE / 'V4_JOINT_GPU0_RESULTS.json').write_text(json.dumps(summary, indent=2) + '\n')


if __name__ == '__main__':
    main()
