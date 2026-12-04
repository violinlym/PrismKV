"""8-GPU 4-Dataset Gate Verification for Unified Zero-Branch Head-A2KV v4-Exp32 (`head_norm` + Exp32 Recency + Voronoi Centroid V).

Evaluates 3 clean zero-branch candidates + 2x2 geometric operator ablations on identical 4-dataset slices:
  - GSM8K (128), MATH-500 (80), RULER-16K (65), LongBench (64) @ 50% (br=0.50) AND 75% (br=0.25)
Uses 2 workers/GPU (16 workers) on short reasoning datasets and 1 worker/GPU (8 workers, longest-first balanced)
on 16K/LongBench, finishing all 337 items x 10 arms in ~25 minutes.
"""
import argparse
import gc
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
from a2kv_v4_k0_ops import HeadA2KVv4JointEngine, _POPCOUNT_LUT, extract_shared_v4j_prefill
from datasets import MODEL_DIR, RESULTS_ROOT, load_dataset, score_dataset_records

SLICES = [
    ('gsm8k', 128),
    ('math500', 80),
    ('ruler16k', 65),
    ('longbench', 64),
]

CANDS = [
    ('V4E_K30_C6_P20',      dict(k_scale=3.0, evict_c2=6.0, peak_beta=0.20, evict_raw_pk=0.000, k_centroid=False, v_centroid=True)),
    ('V4E_K30_C4_P10_R003', dict(k_scale=3.0, evict_c2=4.0, peak_beta=0.10, evict_raw_pk=0.003, k_centroid=False, v_centroid=True)),
    ('V4E_K35_C6_P15',      dict(k_scale=3.5, evict_c2=6.0, peak_beta=0.15, evict_raw_pk=0.000, k_centroid=False, v_centroid=True)),
    ('Abl_CentK_CentV',     dict(k_scale=3.0, evict_c2=6.0, peak_beta=0.20, evict_raw_pk=0.000, k_centroid=True,  v_centroid=True)),
    ('Abl_ManK_ManV',       dict(k_scale=3.0, evict_c2=6.0, peak_beta=0.20, evict_raw_pk=0.000, k_centroid=False, v_centroid=False)),
]

SHARD_DIR = HERE / '_v4e_gate_shards'
OUT_JSON = HERE / 'UNIFIED_V4E_GATE_8GPU.json'


def _select_items(ds: str, limit: int) -> list[dict]:
    items = load_dataset(ds)
    if len(items) <= limit:
        return items
    step = len(items) / float(limit)
    return [items[int(i * step)] for i in range(limit)]


@torch.inference_mode()
def run_worker(ds_list: list[str], worker_id: int, num_workers: int, omp_threads: int):
    torch.set_num_threads(max(1, min(2, omp_threads)))
    torch.backends.cuda.matmul.allow_tf32 = False
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_DIR, trust_remote_code=True, local_files_only=True,
        dtype=torch.bfloat16, attn_implementation='sdpa',
    ).cuda().eval()
    packed = PackedOuroBackbone(model, free_unpacked=True)
    eos = model.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, list) else [eos])
    full_bpt = float(packed.full_bytes_per_tok)

    SHARD_DIR.mkdir(parents=True, exist_ok=True)
    slice_map = dict(SLICES)
    reusable_eng = None
    REUSABLE_CAP = 3072

    for ds in ds_list:
        items = _select_items(ds, slice_map[ds])
        # Longest-first round-robin load balancing across workers!
        items_sorted = sorted(items, key=lambda x: -(len(x['context_ids']) + int(x['max_gen'])))
        my_items = [it for k, it in enumerate(items_sorted) if k % num_workers == worker_id]
        t_ds = time.perf_counter()
        for li, it in enumerate(my_items):
            idx = int(it['idx'])
            out_p = SHARD_DIR / f'{ds}_{idx:04d}.json'
            if out_p.exists():
                continue

            ids = torch.tensor([it['context_ids']], device='cuda', dtype=torch.long)
            N = ids.shape[1]
            max_gen = int(it['max_gen'])
            until = list(it.get('until', []))
            total_need = N + max_gen + 16

            shared = extract_shared_v4j_prefill(
                packed, ids, obs_window=512, omp_threads=omp_threads,
                compute_qproj=False, obs_decay_tau=32.0, obs_decay_bg=0.05,
            )

            item_res = {}
            own_eng = False
            if total_need <= REUSABLE_CAP:
                if reusable_eng is None:
                    reusable_eng = HeadA2KVv4JointEngine(
                        packed, max_len=REUSABLE_CAP, budget_ratio=0.50, slab_ratio_cap=0.55,
                        k_weight_mode='mass', k_scale_mode='head_norm', k_scale=3.0,
                        k_centroid=False, v_centroid=True, restrict_23=False,
                        allow_evict=True, evict_additive=1, evict_c=0.0, evict_c2=6.0,
                        peak_beta=0.20, peak_pool_k=15, sink_tokens=4, recent_frac=0.05, recent_min=16,
                        compress_interval=32, stats_stride=1, omp_threads=omp_threads,
                    )
                eng = reusable_eng
                use_graph = True
            else:
                eng = HeadA2KVv4JointEngine(
                    packed, max_len=total_need, budget_ratio=0.50, slab_ratio_cap=0.52,
                    k_weight_mode='mass', k_scale_mode='head_norm', k_scale=3.0,
                    k_centroid=False, v_centroid=True, restrict_23=False,
                    allow_evict=True, evict_additive=1, evict_c=0.0, evict_c2=6.0,
                    peak_beta=0.20, peak_pool_k=15, sink_tokens=4, recent_frac=0.05, recent_min=16,
                    compress_interval=32, stats_stride=1, omp_threads=omp_threads,
                )
                own_eng = True
                use_graph = (max_gen > 64)

            for cname, ckw in CANDS:
                for br, tag in ((0.50, '50'), (0.25, '75')):
                    eng.reset_for_arm(
                        budget_ratio=br, prefill_budget_ratio=br,
                        k_weight_mode='mass', k_scale_mode='head_norm',
                        restrict_23=False, allow_evict=True, evict_additive=1,
                        evict_c=0.0, evict_peak_beta=0.0, peak_pool_k=15,
                        sink_tokens=4, recent_frac=0.05, recent_min=16,
                        **ckw,
                    )
                    lg = eng.load_from_shared_prefill(shared)
                    pre_st = dict(eng.last_stats)

                    tok = lg[:, -1].argmax(-1, keepdim=True)
                    gen = []
                    for step in range(max_gen):
                        tid = int(tok.item())
                        gen.append(tid)
                        if tid in eos:
                            break
                        if until:
                            txt_chk = tokenizer.decode(gen, skip_special_tokens=False)
                            if any(u and u in txt_chk for u in until):
                                break
                        if step + 1 < max_gen:
                            lg = eng.decode_step(tok, use_graph=use_graph)
                            tok = lg[:, -1].argmax(-1, keepdim=True)

                    eng.flush_pending()
                    pld = eng.resident_kv_bytes() / float(full_bpt * max(1, eng.n))
                    m = eng.state['mask']
                    lv = 100.0 * float((m[:, :, 0, :] != 0).mean())
                    ks = int(_POPCOUNT_LUT[m[:, :, 0, :]].sum())
                    vs = int(_POPCOUNT_LUT[m[:, :, 1, :]].sum())
                    kp = 100.0 * ks / max(1, ks + vs)
                    live_n = int((m[:, :, 0, :] != 0).sum())
                    ek = max(0, ks - live_n)
                    ev = max(0, vs - live_n)
                    ekp = 100.0 * ek / max(1, ek + ev)

                    item_res[f'{cname}_{tag}'] = dict(
                        idx=idx, doc_id=it['doc_id'], task=it.get('task', ds), subtask=it.get('subtask', ds),
                        text=tokenizer.decode(gen, skip_special_tokens=True),
                        pld=round(pld, 5), live=round(lv, 2), k_pct=round(kp, 1), extra_k_pct=round(ekp, 1),
                        anc_k=pre_st['anc_k_hist'], anc_v=pre_st['anc_v_hist'], anc_diff_pct=pre_st['anc_diff_pct'],
                    )

            if own_eng:
                eng.close()
                del eng
            del shared
            if N >= 4096:
                gc.collect()
                torch.cuda.empty_cache()

            tmp = out_p.with_suffix(f'.w{worker_id}.tmp')
            tmp.write_text(json.dumps(item_res, ensure_ascii=False))
            tmp.replace(out_p)
            if worker_id == 0 and ((li + 1) % 4 == 0 or (li + 1) == len(my_items) or N >= 4096):
                print(f'  [W00] {ds} {li+1}/{len(my_items)} (N={N}, elapsed={time.perf_counter()-t_ds:.0f}s)', flush=True)

    if reusable_eng is not None:
        reusable_eng.close()
        del reusable_eng


def aggregate_and_report():
    report = {}
    for ds, limit in SLICES:
        items = _select_items(ds, limit)
        refs = {}
        for arm in ('head_a2kv_v3_50', 'head_a2kv_v3hc_75', 'loopkv_m', 'flashloop'):
            recs = {}
            for it in items:
                p = RESULTS_ROOT / ds / arm / f"{it['idx']:04d}.json"
                if p.exists():
                    recs[it['idx']] = json.loads(p.read_text())
            if len(recs) == len(items):
                refs[arm] = round(score_dataset_records(ds, items, recs)['score'], 2)

        cands_out = {}
        all_shards = {}
        for it in items:
            p = SHARD_DIR / f"{ds}_{it['idx']:04d}.json"
            if p.exists():
                all_shards[it['idx']] = json.loads(p.read_text())

        for cname, _ in CANDS:
            r50 = {idx: d[f'{cname}_50'] for idx, d in all_shards.items() if f'{cname}_50' in d}
            r75 = {idx: d[f'{cname}_75'] for idx, d in all_shards.items() if f'{cname}_75' in d}
            s50 = round(score_dataset_records(ds, items, r50)['score'], 2) if len(r50) == len(items) else None
            s75 = round(score_dataset_records(ds, items, r75)['score'], 2) if len(r75) == len(items) else None
            cands_out[cname] = dict(
                n=len(r50), s50=s50,
                k_pct_50=round(float(np.mean([v['k_pct'] for v in r50.values()])), 1),
                extra_k_50=round(float(np.mean([v['extra_k_pct'] for v in r50.values()])), 1),
                live50=round(float(np.mean([v['live'] for v in r50.values()])), 1),
                pld50=round(float(np.mean([v['pld'] for v in r50.values()])), 4),
                s75=s75,
                k_pct_75=round(float(np.mean([v['k_pct'] for v in r75.values()])), 1),
                extra_k_75=round(float(np.mean([v['extra_k_pct'] for v in r75.values()])), 1),
                live75=round(float(np.mean([v['live'] for v in r75.values()])), 1),
                pld75=round(float(np.mean([v['pld'] for v in r75.values()])), 4),
                anc_diff_pct=round(float(np.mean([v['anc_diff_pct'] for v in r50.values()])), 1),
                anc_k=[round(float(np.mean([v['anc_k'][r] for v in r50.values()])), 1) for r in range(4)],
                anc_v=[round(float(np.mean([v['anc_v'][r] for v in r50.values()])), 1) for r in range(4)],
            )
        report[ds] = dict(n=len(items), ref=refs, cands=cands_out)

    macro = dict(ref={}, cands={})
    for arm in ('head_a2kv_v3_50', 'head_a2kv_v3hc_75', 'loopkv_m', 'flashloop'):
        vals = [report[ds]['ref'][arm] for ds, _ in SLICES if arm in report[ds]['ref']]
        if len(vals) == len(SLICES):
            macro['ref'][arm] = round(float(np.mean(vals)), 2)
    for cname, _ in CANDS:
        v50 = [report[ds]['cands'][cname]['s50'] for ds, _ in SLICES if report[ds]['cands'][cname]['s50'] is not None]
        v75 = [report[ds]['cands'][cname]['s75'] for ds, _ in SLICES if report[ds]['cands'][cname]['s75'] is not None]
        macro['cands'][cname] = dict(
            avg50=round(float(np.mean(v50)), 2) if len(v50) == len(SLICES) else None,
            avg75=round(float(np.mean(v75)), 2) if len(v75) == len(SLICES) else None,
            k50=round(float(np.mean([report[ds]['cands'][cname]['k_pct_50'] for ds, _ in SLICES])), 1),
            ek50=round(float(np.mean([report[ds]['cands'][cname]['extra_k_50'] for ds, _ in SLICES])), 1),
            k75=round(float(np.mean([report[ds]['cands'][cname]['k_pct_75'] for ds, _ in SLICES])), 1),
            ek75=round(float(np.mean([report[ds]['cands'][cname]['extra_k_75'] for ds, _ in SLICES])), 1),
            pld50=round(float(np.mean([report[ds]['cands'][cname]['pld50'] for ds, _ in SLICES])), 4),
            pld75=round(float(np.mean([report[ds]['cands'][cname]['pld75'] for ds, _ in SLICES])), 4),
        )
    report['macro4'] = macro
    OUT_JSON.write_text(json.dumps(report, indent=2))

    print('\n=== 4-DATASET GATE SUMMARY: EXP32 ZERO-BRANCH V4E ===', flush=True)
    print(f"REFS: {macro['ref']}", flush=True)
    for ds, _ in SLICES:
        print(f"\n[{ds.upper()}] REFS={report[ds]['ref']}", flush=True)
        for cname, _ in CANDS:
            c = report[ds]['cands'][cname]
            print(
                f"  {cname:20s} | 50%={c['s50']:5.2f} (K={c['k_pct_50']:4.1f}% ek={c['extra_k_50']:4.1f}% lv={c['live50']:4.1f}% pld={c['pld50']:.4f})"
                f" | 75%={c['s75']:5.2f} (K={c['k_pct_75']:4.1f}% ek={c['extra_k_75']:4.1f}% lv={c['live75']:4.1f}% pld={c['pld75']:.4f})"
                f" | ancK0={c['anc_k'][0]:.1f} ancV0={c['anc_v'][0]:.1f}",
                flush=True,
            )
    print('\n[MACRO-4 AVG]', flush=True)
    for cname, _ in CANDS:
        m = macro['cands'][cname]
        print(
            f"  {cname:20s} | avg50={m['avg50']:5.2f} (K={m['k50']:4.1f}% ek={m['ek50']:4.1f}% pld={m['pld50']:.4f})"
            f" | avg75={m['avg75']:5.2f} (K={m['k75']:4.1f}% ek={m['ek75']:4.1f}% pld={m['pld75']:.4f})",
            flush=True,
        )


def _launch_stage(ds_list: list[str], gpus: list[str], wpg: int, omp_threads: int):
    procs = []
    worker_gpus = [g for g in gpus for _ in range(wpg)]
    ds_arg = ','.join(ds_list)
    for wi, g in enumerate(worker_gpus):
        env = os.environ.copy()
        env['CUDA_VISIBLE_DEVICES'] = g
        env['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
        env['OMP_WAIT_POLICY'] = 'PASSIVE'
        env['GOMP_SPINCOUNT'] = '0'
        env['OPENBLAS_NUM_THREADS'] = '1'
        env['MKL_NUM_THREADS'] = '1'
        cmd = [
            sys.executable, __file__,
            '--datasets', ds_arg,
            '--worker', str(wi), '--num_workers', str(len(worker_gpus)), '--omp_threads', str(omp_threads),
        ]
        procs.append(subprocess.Popen(cmd, env=env))
    rc = 0
    for p in procs:
        r = p.wait()
        if r != 0:
            rc = r
    if rc != 0:
        raise SystemExit(f'Stage {ds_arg} failed with rc={rc}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gpus', type=str, default='0,1,2,3,4,5,6,7')
    ap.add_argument('--datasets', type=str, default='gsm8k,math500,ruler16k,longbench')
    ap.add_argument('--worker', type=int, default=-1)
    ap.add_argument('--num_workers', type=int, default=8)
    ap.add_argument('--omp_threads', type=int, default=4)
    ap.add_argument('--aggregate_only', action='store_true')
    args = ap.parse_args()

    if args.aggregate_only:
        aggregate_and_report()
        return

    ds_list = [x.strip() for x in args.datasets.split(',') if x.strip()]
    if args.worker >= 0:
        run_worker(ds_list, args.worker, args.num_workers, args.omp_threads)
        return

    gpus = [g.strip() for g in args.gpus.split(',') if g.strip()]
    t0 = time.perf_counter()
    short_ds = [d for d in ds_list if d in ('gsm8k', 'math500')]
    long_ds = [d for d in ds_list if d not in ('gsm8k', 'math500')]
    if short_ds:
        print(f'=== Stage 1 (2 workers/GPU = {len(gpus)*2} workers): {short_ds} ===', flush=True)
        _launch_stage(short_ds, gpus, wpg=2, omp_threads=4)
    if long_ds:
        print(f'=== Stage 2 (1 worker/GPU = {len(gpus)} workers, longest-first): {long_ds} ===', flush=True)
        _launch_stage(long_ds, gpus, wpg=1, omp_threads=6)
    print(f'All stages finished in {time.perf_counter()-t0:.1f}s', flush=True)
    aggregate_and_report()


if __name__ == '__main__':
    main()
