"""Head-to-Head Protocol A (Per-Request Endpoint-Matched Budget) Evaluation: Head-A2KV v3 vs FlashLoop.

Evaluates our Pure-BF16 Head-A2KV v3 across ALL 6 benchmarks (GSM8K, MATH500, MBPP+, LongBench,
RULER-16K, RULER-32K) under the EXACT Protocol A per-request matched-budget contract:
  - prefill_budget_ratio = FlashLoop's exact prefill logical payload fraction on that request
  - decode_budget_ratio  = FlashLoop's exact final logical payload fraction on that request
"""
import argparse
import gc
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
    IP,
    MODEL_DIR,
    RESULTS_ROOT,
    load_dataset,
    score_dataset_records,
    score_mbpp_records_inplace,
)
from run_head_a2kv_flashloop_matched import build_flash_endpoints_map

LONG_THRESH = 1024


@torch.inference_mode()
def run_worker(
    datasets_list: list[str],
    arm: str,
    args,
    worker_id: int,
    num_workers: int,
    omp_threads: int,
):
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

    short_eng = None

    for ds in datasets_list:
        items = load_dataset(ds)
        ep_map = build_flash_endpoints_map(ds, items)
        my_items = [it for k, it in enumerate(items) if k % num_workers == worker_id]
        (RESULTS_ROOT / ds / arm).mkdir(parents=True, exist_ok=True)

        done_local = 0
        t_ds = time.perf_counter()
        for it in my_items:
            idx = it['idx']
            dst = RESULTS_ROOT / ds / arm / f'{idx:04d}.json'
            if dst.exists():
                done_local += 1
                continue

            ids = torch.tensor([it['context_ids']], device='cuda')
            N = ids.shape[1]
            is_long = (N >= LONG_THRESH)
            obs_w = 64 if is_long else None
            fl_pre, fl_fin = ep_map[idx]
            max_gen = it['max_gen']
            until = it['until']

            t0 = time.perf_counter()
            sh = extract_shared_head_v2_prefill(packed, ids, obs_window=obs_w, omp_threads=omp_threads)

            if not is_long and (N + max_gen + 4 <= 3072):
                eff_pre = min(fl_pre, args.cap_pre_br) if args.cap_pre_br > 0 else fl_pre
                eff_fin = min(fl_fin, args.cap_dec_br) if args.cap_dec_br > 0 else fl_fin
                is_low_br = (eff_fin < args.noev_br_thresh)
                ev_mode = args.evict_low if is_low_br else 'none'
                use_paired = bool(args.paired_low) if is_low_br else bool(args.paired_hi)
                if args.anchor_short == 'auto_pre':
                    anc_mode = 'R3' if eff_pre >= args.r3_br_thresh else 'kv_ha23'
                elif args.anchor_short == 'auto_fin':
                    anc_mode = 'R3' if eff_fin >= args.r3_br_thresh else 'kv_ha23'
                else:
                    anc_mode = args.anchor_short
                if short_eng is None:
                    short_eng = HeadA2KVv3Engine(
                        packed, batch_size=1, max_len=3072, budget_ratio=1.0, prefill_budget_ratio=1.0,
                        evict_mode=ev_mode, global_live_cap=args.live_cap_low, adaptive_tau=0.995,
                        l0_dual=True, l0_noev=(not is_low_br), paired_kv=use_paired, vnest_kv=False,
                        anchor_mode=anc_mode, use_loop_w=True, k_scale=args.k_scale, metric_nearest=True,
                        recent_frac=0.15, recent_min=12, sink_tokens=args.sink,
                        a2_weight='mass', a2_peak_beta=0.0, obs_window=None, peak_pool_k=1,
                        compress_interval=32, stats_stride=1, omp_threads=omp_threads,
                    )
                short_eng.reset_for_arm(
                    budget_ratio=eff_fin, prefill_budget_ratio=eff_pre,
                    evict_mode=ev_mode, global_live_cap=args.live_cap_low, adaptive_tau=0.995,
                    l0_dual=True, l0_noev=(not is_low_br), l0_boost=1.0,
                    paired_kv=use_paired, vnest_kv=False, anchor_mode=anc_mode,
                    use_loop_w=True, k_scale=args.k_scale, l3_boost=1.0, metric_nearest=True,
                    sink_tokens=args.sink, recent_frac=0.15, recent_min=12,
                    a2_weight='mass', a2_peak_beta=0.0, peak_pool_k=1, stats_stride=1,
                )
                eng = short_eng
                own_eng = False
                use_graph = True
            else:
                tau_l = args.tau_long_low if fl_fin < 0.22 else args.tau_long_hi
                eng = HeadA2KVv3Engine(
                    packed, batch_size=1, max_len=N + max_gen + 4,
                    budget_ratio=fl_fin, prefill_budget_ratio=fl_pre,
                    evict_mode='tau' if is_long else ('none' if fl_fin >= args.noev_br_thresh else args.evict_low),
                    global_live_cap=1.0 if is_long else args.live_cap_low,
                    adaptive_tau=tau_l if is_long else 0.995,
                    l0_dual=bool(args.l0_dual_long) if is_long else True,
                    l0_noev=False if is_long else True,
                    paired_kv=False, vnest_kv=False,
                    anchor_mode='kv_ha23',
                    use_loop_w=bool(args.lw_long) if is_long else True,
                    k_scale=args.ks_long if is_long else args.k_scale,
                    metric_nearest=True,
                    recent_frac=0.05 if is_long else 0.15,
                    recent_min=64 if is_long else 12,
                    sink_tokens=args.sink,
                    a2_weight='mass_peak' if is_long else 'mass',
                    a2_peak_beta=0.50 if is_long else 0.0,
                    obs_window=obs_w,
                    peak_pool_k=15 if is_long else 1,
                    compress_interval=32, stats_stride=4 if is_long else 1,
                    omp_threads=omp_threads,
                )
                own_eng = True
                use_graph = (max_gen > 128)

            t_a = time.perf_counter()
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
                    lg = eng.decode_step(tok, use_graph=use_graph)
                    tok = lg[:, -1].argmax(-1, keepdim=True)
            end_pld = eng.resident_kv_bytes() / float(FULL_BYTES_PER_TOK * max(1, eng.n))
            end_lv = eng.avg_live_frac()
            text = tokenizer.decode(gen, skip_special_tokens=True)

            rec = dict(
                idx=idx, doc_id=it['doc_id'], task=it['task'], subtask=it['subtask'],
                method=arm, mode='long' if is_long else 'short',
                prompt_tokens=N, gen_tokens=len(gen), text=text,
                flash_pre_br=round(fl_pre, 5), flash_fin_br=round(fl_fin, 5),
                actual_pre_payload=round(pre_pld, 5), actual_end_payload=round(end_pld, 5),
                prefill_live_pct=round(100.0 * pre_lv, 2), end_live_pct=round(100.0 * end_lv, 2),
                seconds=round(time.perf_counter() - t_a, 3),
            )
            tmp = dst.with_suffix('.tmp')
            tmp.write_text(json.dumps(rec, ensure_ascii=False))
            tmp.replace(dst)
            if own_eng:
                eng.close()
                del eng
                if N >= 4096:
                    torch.cuda.empty_cache()
            del sh
            if N >= 4096:
                gc.collect()
                torch.cuda.empty_cache()
            done_local += 1
            if (worker_id == 0 and (done_local % 15 == 0 or done_local == len(my_items) or N >= 4096)) or done_local == len(my_items):
                print(
                    f'  [W{worker_id}] {arm} {ds} {done_local}/{len(my_items)} '
                    f'(N={N}, fl={fl_pre:.3f}->{fl_fin:.3f}, {time.perf_counter()-t0:.1f}s, elapsed={time.perf_counter()-t_ds:.0f}s)',
                    flush=True,
                )

    if short_eng is not None:
        short_eng.close()
        del short_eng


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--datasets', type=str, default='gsm8k,math500,mbpp_plus,longbench,ruler16k,ruler32k')
    ap.add_argument('--arm', type=str, default='fl_v3')
    ap.add_argument('--gpus', type=str, default='0,1,2,3,4,5,6,7')
    ap.add_argument('--workers_per_gpu', type=int, default=1)
    ap.add_argument('--noev_br_thresh', type=float, default=0.30)
    ap.add_argument('--evict_low', type=str, default='global_peak')
    ap.add_argument('--live_cap_low', type=float, default=0.92)
    ap.add_argument('--paired_low', type=int, default=1)
    ap.add_argument('--paired_hi', type=int, default=0)
    ap.add_argument('--anchor_short', type=str, default='auto_pre')
    ap.add_argument('--r3_br_thresh', type=float, default=0.40)
    ap.add_argument('--cap_pre_br', type=float, default=0.0)
    ap.add_argument('--cap_dec_br', type=float, default=0.0)
    ap.add_argument('--tau_long_low', type=float, default=0.95)
    ap.add_argument('--tau_long_hi', type=float, default=0.96)
    ap.add_argument('--l0_dual_long', type=int, default=0)
    ap.add_argument('--ks_long', type=float, default=1.0)
    ap.add_argument('--lw_long', type=int, default=0)
    ap.add_argument('--k_scale', type=float, default=0.5)
    ap.add_argument('--sink', type=int, default=4)
    ap.add_argument('--omp_threads', type=int, default=16)
    ap.add_argument('--worker', type=int, default=-1)
    ap.add_argument('--workers', type=int, default=8)
    args = ap.parse_args()

    ds_list = [x.strip() for x in args.datasets.split(',') if x.strip()]

    if args.worker >= 0:
        run_worker(ds_list, args.arm, args, args.worker, args.workers, args.omp_threads)
        return

    gpu_list = [g.strip() for g in args.gpus.split(',') if g.strip()]
    worker_gpus = [g for g in gpu_list for _ in range(args.workers_per_gpu)]
    n_workers = len(worker_gpus)
    omp_per_worker = min(args.omp_threads, max(4, 128 // max(1, n_workers)))
    t0 = time.perf_counter()
    procs = []
    for w, gid in enumerate(worker_gpus):
        env = os.environ.copy()
        env['CUDA_VISIBLE_DEVICES'] = gid
        procs.append(subprocess.Popen(
            [sys.executable, __file__,
             '--datasets', args.datasets, '--arm', args.arm,
             '--noev_br_thresh', str(args.noev_br_thresh),
             '--evict_low', args.evict_low, '--live_cap_low', str(args.live_cap_low),
             '--paired_low', str(args.paired_low), '--paired_hi', str(args.paired_hi),
             '--anchor_short', args.anchor_short, '--r3_br_thresh', str(args.r3_br_thresh),
             '--cap_pre_br', str(args.cap_pre_br), '--cap_dec_br', str(args.cap_dec_br),
             '--tau_long_low', str(args.tau_long_low), '--tau_long_hi', str(args.tau_long_hi),
             '--l0_dual_long', str(args.l0_dual_long),
             '--ks_long', str(args.ks_long), '--lw_long', str(args.lw_long),
             '--k_scale', str(args.k_scale), '--sink', str(args.sink),
             '--omp_threads', str(omp_per_worker),
             '--worker', str(w), '--workers', str(n_workers)],
            env=env,
        ))
    codes = [p.wait() for p in procs]
    if any(codes):
        raise RuntimeError(f'Head-A2KV v3 FlashLoop worker failed: {codes}')

    elapsed = time.perf_counter() - t0
    print(f'\n=== Head-A2KV v3 [{args.arm}] vs FlashLoop Protocol A Done ({elapsed:.1f}s) ===', flush=True)
    fl_frozen = json.loads((IP / 'flashloop_eval/REPORT.json').read_text())
    sum_path = HERE / 'FLASHLOOP_PROTOCOL_A_SUMMARY.json'
    summary = json.loads(sum_path.read_text()) if sum_path.exists() else {'datasets': {}}
    fl_scores, v3_scores = [], []
    for ds in ds_list:
        items = load_dataset(ds)
        ep_map = build_flash_endpoints_map(ds, items)
        fl_pre_avg = sum(v[0] for v in ep_map.values()) / len(ep_map)
        fl_fin_avg = sum(v[1] for v in ep_map.values()) / len(ep_map)
        if ds in ('gsm8k', 'math500'):
            fl_score = 100.0 * fl_frozen[ds]['accuracy']
            fl_done = fl_frozen[ds]['total']
        else:
            fdir = RESULTS_ROOT / ds / 'flashloop'
            if ds == 'mbpp_plus':
                score_mbpp_records_inplace(fdir, items, workers=16)
            frecs = {int(p.stem): json.loads(p.read_text()) for p in sorted(fdir.glob('*.json'))}
            fsc = score_dataset_records(ds, items, frecs)
            fl_score = fsc['score']
            fl_done = fsc['done']
        mdir = RESULTS_ROOT / ds / args.arm
        if ds == 'mbpp_plus':
            score_mbpp_records_inplace(mdir, items, workers=16)
        recs = {int(p.stem): json.loads(p.read_text()) for p in sorted(mdir.glob('*.json'))}
        sc = score_dataset_records(ds, items, recs)
        pp = sum(r['actual_pre_payload'] for r in recs.values()) / max(1, len(recs))
        ep = sum(r['actual_end_payload'] for r in recs.values()) / max(1, len(recs))
        el = sum(r['end_live_pct'] for r in recs.values()) / max(1, len(recs))
        summary['datasets'].setdefault(ds, {'flashloop': dict(done=fl_done, total=len(items), score=fl_score, pre_payload=fl_pre_avg, final_payload=fl_fin_avg), 'arms': {}})
        summary['datasets'][ds]['arms'][args.arm] = dict(
            done=sc['done'], total=sc['total'], score=sc['score'],
            pre_payload=pp, end_payload=ep, end_live_pct=el,
        )
        fl_scores.append(fl_score); v3_scores.append(sc['score'])
        print(
            f'  {ds:10s} | FlashLoop={fl_score:6.2f} | {args.arm}={sc["score"]:6.2f} (delta={sc["score"]-fl_score:+6.2f}) '
            f'| pld={pp:.4f}->{ep:.4f} (fl={fl_pre_avg:.4f}->{fl_fin_avg:.4f}) | live={el:5.1f}%',
            flush=True,
        )
    if len(fl_scores) == 6:
        print(f'  6-DS AVG   | FlashLoop={sum(fl_scores)/6:6.2f} | {args.arm}={sum(v3_scores)/6:6.2f} (delta={(sum(v3_scores)-sum(fl_scores))/6:+6.2f})', flush=True)
    sum_path.write_text(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
