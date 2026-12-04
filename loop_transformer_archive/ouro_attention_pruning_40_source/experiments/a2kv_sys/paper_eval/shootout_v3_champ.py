"""Final 8-GPU Championship Shootout for Head-A2KV v3 (75% & 50% Pure BF16).
Sweeps the exact 75% Pareto frontier (live_cap in {0.88, 0.84, 0.78}) for BOTH:
  - Paired K-V (mask_K == mask_V, already hit 65.00 at gl92 vs v2_75 63.33!)
  - Value-Nested K-V (mask_K subseteq mask_V, 2x Value upgrade density, zero K>V desync!)
Plus tests Value-Nested at 50% (all-time lowest 8-step KL 0.00529!) vs v3_50_R3_indep (68.33).
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
SYS_DIR = HERE.parent
sys.path.insert(0, str(SYS_DIR))
sys.path.insert(0, str(HERE))

from a2kv_backbone import PackedOuroBackbone
from a2kv_engine import FULL_BYTES_PER_TOK
from a2kv_head_v2_engine import extract_shared_head_v2_prefill
from a2kv_head_v3 import HeadA2KVv3Engine
from datasets import (
    MODEL_DIR,
    RESULTS_ROOT,
    load_dataset,
    score_dataset_records,
    score_mbpp_records_inplace,
)

SHOOTOUT_DIR = RESULTS_ROOT / '_shootout_v3_champ'

ARMS = {
    'vn50_ha23_ks05':  dict(br=0.50, evict='none',        cap=1.00, paired=False, vnest=True,  l0d=True, anchor='ha23', ks=0.5, lw=True, rec_f=0.15, rec_m=12),
    'vn50_R3_ks05':    dict(br=0.50, evict='none',        cap=1.00, paired=False, vnest=True,  l0d=True, anchor='R3',   ks=0.5, lw=True, rec_f=0.15, rec_m=12),
    'p75_gl88_ks05':   dict(br=0.25, evict='global_peak', cap=0.88, paired=True,  vnest=False, l0d=True, anchor='ha23', ks=0.5, lw=True, rec_f=0.15, rec_m=12),
    'p75_gl84_ks05':   dict(br=0.25, evict='global_peak', cap=0.84, paired=True,  vnest=False, l0d=True, anchor='ha23', ks=0.5, lw=True, rec_f=0.15, rec_m=12),
    'p75_gl78_ks05':   dict(br=0.25, evict='global_peak', cap=0.78, paired=True,  vnest=False, l0d=True, anchor='ha23', ks=0.5, lw=True, rec_f=0.15, rec_m=12),
    'vn75_gl92_ks05':  dict(br=0.25, evict='global_peak', cap=0.92, paired=False, vnest=True,  l0d=True, anchor='ha23', ks=0.5, lw=True, rec_f=0.15, rec_m=12),
    'vn75_gl88_ks05':  dict(br=0.25, evict='global_peak', cap=0.88, paired=False, vnest=True,  l0d=True, anchor='ha23', ks=0.5, lw=True, rec_f=0.15, rec_m=12),
    'vn75_gl84_ks05':  dict(br=0.25, evict='global_peak', cap=0.84, paired=False, vnest=True,  l0d=True, anchor='ha23', ks=0.5, lw=True, rec_f=0.15, rec_m=12),
}


@torch.inference_mode()
def run_worker(ds_list: list[str], n_items: int, arm_names: list[str], worker_id: int, num_workers: int, omp_threads: int):
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_DIR, trust_remote_code=True, local_files_only=True,
        dtype=torch.bfloat16, attn_implementation='sdpa',
    ).cuda().eval()
    packed = PackedOuroBackbone(model, free_unpacked=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True, local_files_only=True)
    eos = model.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, list) else [eos])

    eng = HeadA2KVv3Engine(
        packed, batch_size=1, max_len=3072, budget_ratio=0.55, prefill_budget_ratio=0.55,
        evict_mode='none', l0_dual=True, l0_noev=False, paired_kv=False, vnest_kv=True,
        anchor_mode='ha23', use_loop_w=True, k_scale=0.5, metric_nearest=True,
        recent_frac=0.15, recent_min=12, sink_tokens=4,
        compress_interval=32, stats_stride=1, omp_threads=omp_threads,
    )

    for ds in ds_list:
        items = load_dataset(ds)[:n_items]
        my_items = [it for k, it in enumerate(items) if k % num_workers == worker_id]
        for arm in arm_names:
            (SHOOTOUT_DIR / ds / arm).mkdir(parents=True, exist_ok=True)

        for it in my_items:
            idx = it['idx']
            missing = [a for a in arm_names if not (SHOOTOUT_DIR / ds / a / f'{idx:04d}.json').exists()]
            if not missing:
                continue
            ids = torch.tensor([it['context_ids']], device='cuda')
            N = ids.shape[1]
            max_gen = it['max_gen']
            until = it['until']
            sh = extract_shared_head_v2_prefill(packed, ids, obs_window=None, omp_threads=omp_threads)

            for arm in missing:
                sp = ARMS[arm]
                eng.reset_for_arm(
                    budget_ratio=sp['br'], prefill_budget_ratio=sp['br'],
                    evict_mode=sp['evict'], global_live_cap=sp['cap'], adaptive_tau=None,
                    l0_dual=sp['l0d'], l0_noev=(sp['evict'] == 'none'), l0_boost=1.0,
                    paired_kv=sp['paired'], vnest_kv=sp['vnest'],
                    anchor_mode=sp['anchor'], use_loop_w=sp['lw'], k_scale=sp['ks'],
                    l3_boost=1.0, metric_nearest=True,
                    sink_tokens=4, recent_frac=sp['rec_f'], recent_min=sp['rec_m'],
                    a2_weight='mass', a2_peak_beta=0.0, peak_pool_k=1, stats_stride=1,
                )
                lg = eng.load_from_shared_prefill(sh)
                pre_pld = eng.resident_kv_bytes() / float(FULL_BYTES_PER_TOK * N)
                pre_lv = eng.avg_live_frac()
                tok = lg[:, -1].argmax(-1, keepdim=True)
                gen = []
                for step in range(max_gen):
                    tid = int(tok.item())
                    gen.append(tid)
                    if tid in eos:
                        break
                    if until:
                        txt = tokenizer.decode(gen, skip_special_tokens=False)
                        if any(u and u in txt for u in until):
                            break
                    if step + 1 < max_gen:
                        lg = eng.decode_step(tok, use_graph=True)
                        tok = lg[:, -1].argmax(-1, keepdim=True)
                end_pld = eng.resident_kv_bytes() / float(FULL_BYTES_PER_TOK * max(1, eng.n))
                end_lv = eng.avg_live_frac()
                text = tokenizer.decode(gen, skip_special_tokens=True)

                rec = dict(
                    idx=idx, doc_id=it['doc_id'], task=it['task'], subtask=it['subtask'],
                    method=arm, prompt_tokens=N, gen_tokens=len(gen), text=text,
                    actual_pre_payload=round(pre_pld, 5), actual_end_payload=round(end_pld, 5),
                    prefill_live_pct=round(100.0 * pre_lv, 2), end_live_pct=round(100.0 * end_lv, 2),
                )
                dst = SHOOTOUT_DIR / ds / arm / f'{idx:04d}.json'
                tmp = dst.with_suffix('.tmp')
                tmp.write_text(json.dumps(rec, ensure_ascii=False))
                tmp.replace(dst)
            del sh
    eng.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--datasets', type=str, default='gsm8k,math500,mbpp_plus')
    ap.add_argument('--n_items', type=int, default=60)
    ap.add_argument('--arms', type=str, default=','.join(ARMS.keys()))
    ap.add_argument('--gpus', type=str, default='0,1,2,3,4,5,6,7')
    ap.add_argument('--workers_per_gpu', type=int, default=2)
    ap.add_argument('--omp_threads', type=int, default=8)
    ap.add_argument('--worker', type=int, default=-1)
    ap.add_argument('--workers', type=int, default=16)
    args = ap.parse_args()

    ds_list = [x.strip() for x in args.datasets.split(',') if x.strip()]
    arm_names = [x.strip() for x in args.arms.split(',') if x.strip()]

    if args.worker >= 0:
        run_worker(ds_list, args.n_items, arm_names, args.worker, args.workers, args.omp_threads)
        return

    gpu_list = [g.strip() for g in args.gpus.split(',') if g.strip()]
    worker_gpus = [g for g in gpu_list for _ in range(args.workers_per_gpu)]
    n_workers = len(worker_gpus)
    omp_per_w = min(args.omp_threads, max(4, 128 // max(1, n_workers)))
    t0 = time.perf_counter()
    procs = []
    for w, gid in enumerate(worker_gpus):
        env = os.environ.copy()
        env['CUDA_VISIBLE_DEVICES'] = gid
        procs.append(subprocess.Popen(
            [sys.executable, __file__,
             '--datasets', args.datasets, '--n_items', str(args.n_items),
             '--arms', ','.join(arm_names), '--omp_threads', str(omp_per_w),
             '--worker', str(w), '--workers', str(n_workers)],
            env=env,
        ))
    codes = [p.wait() for p in procs]
    if any(codes):
        raise RuntimeError(f'Worker failed: {codes}')

    print(f'\n=== HEAD-A2KV V3 CHAMPIONSHIP SHOOTOUT (first {args.n_items} items/DS, {time.perf_counter()-t0:.1f}s) ===', flush=True)
    all_rows = {}
    for ds in ds_list:
        items = load_dataset(ds)[:args.n_items]
        item_ids = {it['idx'] for it in items}
        for bname, bdir in [
            ('v2_50', RESULTS_ROOT / ds / 'head_a2kv_v2_50'),
            ('v3_50_R3_indep', RESULTS_ROOT / '_shootout_v3' / ds / 'v3_50_R3'),
            ('v2_75', RESULTS_ROOT / ds / 'head_a2kv_v2_75'),
            ('p75_gl92_ks05', RESULTS_ROOT / '_shootout_v3_paired' / ds / 'p75_gl92_l0d_ks05'),
        ]:
            if bdir.exists():
                recs = {int(p.stem): json.loads(p.read_text()) for p in sorted(bdir.glob('*.json')) if int(p.stem) in item_ids}
                sc = score_dataset_records(ds, items, recs)
                ep = sum(r.get('actual_end_payload', 0.0) for r in recs.values()) / max(1, len(recs))
                el = sum(r.get('end_live_pct', 0.0) for r in recs.values()) / max(1, len(recs))
                all_rows.setdefault(bname, {})[ds] = (sc['score'], ep, el)
        for arm in arm_names:
            mdir = SHOOTOUT_DIR / ds / arm
            if ds == 'mbpp_plus':
                score_mbpp_records_inplace(mdir, items, workers=16)
            recs = {int(p.stem): json.loads(p.read_text()) for p in sorted(mdir.glob('*.json')) if int(p.stem) in item_ids}
            sc = score_dataset_records(ds, items, recs)
            ep = sum(r['actual_end_payload'] for r in recs.values()) / max(1, len(recs))
            el = sum(r['end_live_pct'] for r in recs.values()) / max(1, len(recs))
            all_rows.setdefault(arm, {})[ds] = (sc['score'], ep, el)

    print(f'  {"Method":18s} | {"GSM8K":>7s} | {"MATH500":>7s} | {"MBPP+":>7s} | {"3-DS Avg":>8s} | {"EndPld":>6s} | {"Live%":>6s}')
    print('  ' + '-' * 74)
    order = ['v2_50', 'v3_50_R3_indep', 'vn50_R3_ks05', 'vn50_ha23_ks05',
             'v2_75', 'p75_gl92_ks05', 'p75_gl88_ks05', 'p75_gl84_ks05', 'p75_gl78_ks05',
             'vn75_gl92_ks05', 'vn75_gl88_ks05', 'vn75_gl84_ks05']
    for mname in order:
        if mname not in all_rows:
            continue
        row = all_rows[mname]
        g = row.get('gsm8k', (0, 0, 0))[0]
        m = row.get('math500', (0, 0, 0))[0]
        b = row.get('mbpp_plus', (0, 0, 0))[0]
        avg = (g + m + b) / 3.0
        pld = sum(row[d][1] for d in ds_list) / len(ds_list)
        lv = sum(row[d][2] for d in ds_list) / len(ds_list)
        print(f'  {mname:18s} | {g:7.2f} | {m:7.2f} | {b:7.2f} | {avg:8.2f} | {pld:6.4f} | {lv:5.1f}%')


if __name__ == '__main__':
    main()
