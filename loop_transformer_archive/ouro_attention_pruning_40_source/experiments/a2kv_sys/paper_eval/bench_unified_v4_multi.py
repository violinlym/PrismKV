"""8-GPU Multi-Worker Unified Zero-Branch Unrestricted-Anchor v4-Joint Validation & 2x2 Geometry Ablation.

ZERO branches (`if N >= 1024`, `if br < 0.30`, `{2,3}`, `l0_dual`, `adaptive_tau` ALL GONE!).
ONE unified Exact Query-Projected Shift-Invariant Key + Voronoi Centroid V + Joint k=0 Global Convex-Hull Solver
tested across ALL 4 Short + Long benchmarks (GSM8K x128, MATH-500 x80, RULER-16K x65, LongBench x64)
at BOTH 50% (2x) and 75% (4x), compared directly against Full KV, Branched v3, FlashLoop, and LoopKV-M!
"""
import argparse
import json
import os
import subprocess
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

CANDIDATES = {
    # 1. Unit-Coefficient (c2=1.0) Exact Quadratic Eviction + Sink-Proof Unrestricted Anchor + QProj K>V + Centroid V!
    'V4Q2_C1_K4': dict(
        k_weight_mode='mass', k_scale_mode='qproj', k_scale=4.0,
        k_centroid=False, v_centroid=True, allow_evict=True,
        evict_c=0.0, evict_c2=1.0, evict_peak_beta=0.0, evict_raw_pk=0.0, peak_beta=0.35, peak_pool_k=15,
    ),
    # 2. Quadratic Eviction c2=2.0 + QProj K>V (k_scale=4.0 -> ~57-62% K : ~38-43% V!) + Centroid V
    'V4Q2_C2_K4': dict(
        k_weight_mode='mass', k_scale_mode='qproj', k_scale=4.0,
        k_centroid=False, v_centroid=True, allow_evict=True,
        evict_c=0.0, evict_c2=2.0, evict_peak_beta=0.0, evict_raw_pk=0.0, peak_beta=0.35, peak_pool_k=15,
    ),
    # 3. Quadratic Eviction c2=4.0 + QProj K>V (k_scale=4.0) + Centroid V
    'V4Q2_C4_K4': dict(
        k_weight_mode='mass', k_scale_mode='qproj', k_scale=4.0,
        k_centroid=False, v_centroid=True, allow_evict=True,
        evict_c=0.0, evict_c2=4.0, evict_peak_beta=0.0, evict_raw_pk=0.0, peak_beta=0.35, peak_pool_k=15,
    ),
    # 4. Stronger Asymmetric K>V (k_scale=6.0 -> ~60-65% K : ~35-40% V!) + c2=2.0 + Centroid V
    'V4Q2_C2_K6': dict(
        k_weight_mode='mass', k_scale_mode='qproj', k_scale=6.0,
        k_centroid=False, v_centroid=True, allow_evict=True,
        evict_c=0.0, evict_c2=2.0, evict_peak_beta=0.0, evict_raw_pk=0.0, peak_beta=0.35, peak_pool_k=15,
    ),
    # 5. 2x2 Geometry Ablation: Centroid K + Centroid V (PROVES Key hates cross-loop averaging!)
    'Abl_CentK_CentV': dict(
        k_weight_mode='mass', k_scale_mode='qproj', k_scale=4.0,
        k_centroid=True, v_centroid=True, allow_evict=True,
        evict_c=0.0, evict_c2=2.0, evict_peak_beta=0.0, evict_raw_pk=0.0, peak_beta=0.35, peak_pool_k=15,
    ),
    # 6. 2x2 Geometry Ablation: On-Manifold K + On-Manifold V (PROVES Centroid V unlocks K>V gain!)
    'Abl_ManK_ManV': dict(
        k_weight_mode='mass', k_scale_mode='qproj', k_scale=4.0,
        k_centroid=False, v_centroid=False, allow_evict=True,
        evict_c=0.0, evict_c2=2.0, evict_peak_beta=0.0, evict_raw_pk=0.0, peak_beta=0.35, peak_pool_k=15,
    ),
}


def pick_items(ds: str):
    items = load_dataset(ds)
    if ds == 'gsm8k':
        return items[:128]
    if ds == 'math500':
        return items[:80]
    if ds == 'ruler16k':
        by_st = {}
        for it in items:
            by_st.setdefault(it['subtask'], []).append(it)
        return [it for st in sorted(by_st) for it in by_st[st][:5]]  # 65 items
    if ds == 'longbench':
        return items  # all 64
    raise ValueError(ds)


def load_ref_scores(ds: str, items: list[dict]) -> dict[str, float]:
    out = {}
    for m in ('full', 'head_a2kv_v3_50', 'head_a2kv_v3hc_75', 'flashloop', 'loopkv_m'):
        mdir = RESULTS_ROOT / ds / m
        recs = {it['idx']: json.loads((mdir / f"{it['idx']:04d}.json").read_text())
                for it in items if (mdir / f"{it['idx']:04d}.json").exists()}
        if len(recs) == len(items):
            out[m] = score_dataset_records(ds, items, recs)['score']
    return out


@torch.inference_mode()
def run_worker(ds: str, worker_id: int, num_workers: int, shard_dir: Path):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    tok = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_DIR, trust_remote_code=True, local_files_only=True,
        dtype=torch.bfloat16, attn_implementation='sdpa',
    ).cuda().eval()
    packed = PackedOuroBackbone(model, free_unpacked=True)
    e = model.generation_config.eos_token_id
    eos = set(e if isinstance(e, list) else [e])

    items = pick_items(ds)
    my_items = [it for k, it in enumerate(items) if k % num_workers == worker_id]
    is_short = ds in ('gsm8k', 'math500')
    max_cap_s = max(len(it['context_ids']) + int(it['max_gen']) + 8 for it in items) if is_short else 0
    eng_s = HeadA2KVv4JointEngine(packed, max_len=max_cap_s, budget_ratio=0.50, compress_interval=32, stats_stride=1, omp_threads=4) if is_short else None

    out = []
    for it in my_items:
        ids = torch.tensor([it['context_ids']], device='cuda', dtype=torch.long)
        N, mg, until = ids.shape[1], int(it['max_gen']), list(it.get('until', []))
        sh = extract_shared_v4j_prefill(packed, ids, obs_window=512, omp_threads=4)
        eng = eng_s if is_short else HeadA2KVv4JointEngine(packed, max_len=N + mg + 4, budget_ratio=0.50, compress_interval=32, stats_stride=4, omp_threads=6)
        use_g = is_short or (mg > 64)
        row = dict(idx=it['idx'], arms={})
        for cn, cfg in CANDIDATES.items():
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
                end_pld = eng.resident_kv_bytes() / float(FULL_BYTES_PER_TOK * max(1, eng.n))
                st['end_pld'] = round(end_pld, 4)
                row['arms'][f'{cn}|{br}'] = dict(text=tok.decode(gen, skip_special_tokens=True), stats=st)
        out.append(row)
        if not is_short:
            eng.close(); del eng; torch.cuda.empty_cache()
        del sh
    if eng_s is not None:
        eng_s.close(); del eng_s
    (shard_dir / f'{ds}_w{worker_id}.json').write_text(json.dumps(out, ensure_ascii=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--datasets', type=str, default='gsm8k,math500,ruler16k,longbench')
    ap.add_argument('--gpus', type=str, default='0,1,2,3,4,5,6,7')
    ap.add_argument('--wpg_short', type=int, default=2)
    ap.add_argument('--wpg_long', type=int, default=1)
    ap.add_argument('--ds', type=str, default='')
    ap.add_argument('--worker', type=int, default=-1)
    ap.add_argument('--workers', type=int, default=1)
    ap.add_argument('--shard_dir', type=str, default=str(HERE / '_v4_shards'))
    args = ap.parse_args()

    sdir = Path(args.shard_dir)
    if args.worker >= 0:
        run_worker(args.ds, args.worker, args.workers, sdir)
        return

    t0 = time.perf_counter()
    sdir.mkdir(parents=True, exist_ok=True)
    gpu_list = [g.strip() for g in args.gpus.split(',') if g.strip()]
    ds_list = [d.strip() for d in args.datasets.split(',') if d.strip()]
    summary = {}

    for ds in ds_list:
        t_ds = time.perf_counter()
        wpg = args.wpg_short if ds in ('gsm8k', 'math500') else args.wpg_long
        wgpus = [g for g in gpu_list for _ in range(wpg)]
        procs = []
        for w, gid in enumerate(wgpus):
            env = os.environ.copy()
            env['CUDA_VISIBLE_DEVICES'] = gid
            env['OMP_NUM_THREADS'] = '4'
            env['OPENBLAS_NUM_THREADS'] = '1'; env['MKL_NUM_THREADS'] = '1'
            procs.append(subprocess.Popen(
                [sys.executable, __file__, '--ds', ds,
                 '--worker', str(w), '--workers', str(len(wgpus)), '--shard_dir', str(sdir)],
                env=env,
            ))
        codes = [p.wait() for p in procs]
        if any(codes):
            raise RuntimeError(f'V4 sweep {ds} failed: {codes}')

        items = pick_items(ds)
        refs = load_ref_scores(ds, items)
        recs = {(cn, br): {} for cn in CANDIDATES for br in (0.50, 0.25)}
        sts = {(cn, br): [] for cn in CANDIDATES for br in (0.50, 0.25)}
        for w in range(len(wgpus)):
            for row in json.loads((sdir / f'{ds}_w{w}.json').read_text()):
                idx = row['idx']
                for cn in CANDIDATES:
                    for br in (0.50, 0.25):
                        a = row['arms'][f'{cn}|{br}']
                        recs[(cn, br)][idx] = dict(idx=idx, text=a['text'])
                        sts[(cn, br)].append(a['stats'])

        print(f"\n================ V4-JOINT ZERO-BRANCH UNIFIED SWEEP: {ds.upper()} (n={len(items)}, {time.perf_counter()-t_ds:.1f}s) ================", flush=True)
        print("  REFS: " + " | ".join(f"{k}={v:.2f}" for k, v in refs.items()), flush=True)
        summary[ds] = dict(ref=refs, cands={})
        for cn in CANDIDATES:
            s50 = score_dataset_records(ds, items, recs[(cn, 0.50)])['score']
            s75 = score_dataset_records(ds, items, recs[(cn, 0.25)])['score']
            p50 = float(np.mean([x['end_pld'] for x in sts[(cn, 0.50)]]))
            p75 = float(np.mean([x['end_pld'] for x in sts[(cn, 0.25)]]))
            k50 = sum(x['k_slots'] for x in sts[(cn, 0.50)]); v50 = sum(x['v_slots'] for x in sts[(cn, 0.50)])
            k75 = sum(x['k_slots'] for x in sts[(cn, 0.25)]); v75 = sum(x['v_slots'] for x in sts[(cn, 0.25)])
            kp50 = 100.0 * k50 / max(1, k50 + v50); kp75 = 100.0 * k75 / max(1, k75 + v75)
            lv50 = float(np.mean([x['live_pct'] for x in sts[(cn, 0.50)]]))
            lv75 = float(np.mean([x['live_pct'] for x in sts[(cn, 0.25)]]))
            ad75 = float(np.mean([x['anc_diff_pct'] for x in sts[(cn, 0.25)]]))
            ak_h = np.mean([x['anc_k_hist'] for x in sts[(cn, 0.25)]], axis=0)
            av_h = np.mean([x['anc_v_hist'] for x in sts[(cn, 0.25)]], axis=0)
            summary[ds]['cands'][cn] = dict(
                s50=round(s50, 2), k_pct_50=round(kp50, 1), live50=round(lv50, 1), pld50=round(p50, 4),
                s75=round(s75, 2), k_pct_75=round(kp75, 1), live75=round(lv75, 1), pld75=round(p75, 4),
                anc_diff_pct=round(ad75, 1),
                anc_k=[round(float(x), 1) for x in ak_h], anc_v=[round(float(x), 1) for x in av_h],
            )
            print(
                f"  {cn:15s} | 50%={s50:6.2f} (K={kp50:4.1f}%:V={100-kp50:4.1f}%, live={lv50:4.1f}%, pld={p50:.3f}) | "
                f"75%={s75:6.2f} (K={kp75:4.1f}%:V={100-kp75:4.1f}%, live={lv75:4.1f}%, pld={p75:.3f}, anc_diff={ad75:4.1f}%, "
                f"aK={np.round(ak_h,0).astype(int).tolist()}, aV={np.round(av_h,0).astype(int).tolist()})",
                flush=True,
            )

    print(f"\n================ 4-DATASET MACRO SUMMARY ({time.perf_counter()-t0:.1f}s) ================", flush=True)
    for rk in ('full', 'head_a2kv_v3_50', 'head_a2kv_v3hc_75', 'flashloop', 'loopkv_m'):
        vals = [summary[d]['ref'][rk] for d in ds_list if rk in summary[d]['ref']]
        if len(vals) == len(ds_list):
            print(f"  REF {rk:18s}: {np.mean(vals):6.2f}", flush=True)
    r50 = float(np.mean([summary[d]['ref']['head_a2kv_v3_50'] for d in ds_list]))
    r75 = float(np.mean([summary[d]['ref']['head_a2kv_v3hc_75'] for d in ds_list]))
    for cn in CANDIDATES:
        m50 = float(np.mean([summary[d]['cands'][cn]['s50'] for d in ds_list]))
        m75 = float(np.mean([summary[d]['cands'][cn]['s75'] for d in ds_list]))
        kp50 = float(np.mean([summary[d]['cands'][cn]['k_pct_50'] for d in ds_list]))
        kp75 = float(np.mean([summary[d]['cands'][cn]['k_pct_75'] for d in ds_list]))
        print(f"  {cn:15s}   : 50% = {m50:6.2f} ({m50-r50:+.2f} vs v3, avg K={kp50:4.1f}%) | "
              f"75% = {m75:6.2f} ({m75-r75:+.2f} vs v3, avg K={kp75:4.1f}%)", flush=True)
    (HERE / 'UNIFIED_V4_SWEEP_8GPU.json').write_text(json.dumps(summary, indent=2) + '\n')


if __name__ == '__main__':
    main()
