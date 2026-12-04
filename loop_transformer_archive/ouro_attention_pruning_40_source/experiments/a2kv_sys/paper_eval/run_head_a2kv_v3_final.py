"""Full 6-Dataset Production Runner for Head-A2KV v3 (50% & 75% Compression, Pure BF16).

Unified Multi-Dimensional KV Asymmetry Framework (Pure BF16, Zero Quantization, Zero Training):
  1. Layer x Loop Asymmetry: Bipartite Layer-0 Embedding-Boundary Dual Anchor ({0, a})
  2. K vs V Asymmetry: Asymmetric Value-weighted routing (k_scale=0.5) + Paired/Coherent routing
  3. Cross-Head Asymmetry: Head-Granular A1 + Global Convex-Hull A2 with Per-Loop Attention Mass w_{l,h,r,t}
  4. Token vs Loop Redundancy Asymmetry:
       - Short contexts (N < 1024): High token retention (100% at 50%, ~92% at 75%), full-resolution decode stats (stride=1)
       - Long contexts (N >= 1024): Aggressive haystack denoising (tau_long, peak_pool_k=15, Sink(4)) -> high-loop fidelity on surviving needles + 4-5x FLOPs reduction!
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
    MODEL_DIR,
    RESULTS_ROOT,
    load_dataset,
    score_dataset_records,
    score_mbpp_records_inplace,
)

LONG_THRESH = 1024


def build_arm_specs(args):
    tag = args.tag
    return {
        f'head_a2kv_{tag}_50': dict(
            br=0.50,
            short_evict='none',
            short_live_cap=1.0,
            short_tau=None,
            short_paired=bool(args.paired_50),
            short_vnest=bool(args.vnest_50),
            short_l0_dual=True,
            short_l0_noev=True,
            short_l0_boost=1.0,
            short_anchor=args.anchor_50,
            short_ks=args.ks_50,
            short_lw=bool(args.lw_50),
            short_rec_f=0.15,
            short_rec_m=12,
            long_tau=args.tau_long_50,
            long_paired=bool(args.paired_long),
            long_l0_dual=bool(args.l0_dual_long),
            long_anchor=args.anchor_long,
            long_ks=args.ks_long,
            long_lw=bool(args.lw_long),
            sink=args.sink,
        ),
        f'head_a2kv_{tag}_75': dict(
            br=0.25,
            short_evict=args.evict_75,
            short_live_cap=args.live_cap_75,
            short_tau=args.tau_75,
            short_paired=bool(args.paired_75),
            short_vnest=bool(args.vnest_75),
            short_v_cent123=bool(args.v_cent123_75),
            short_l0_dual=bool(args.l0_dual_75),
            short_l0_noev=bool(args.l0_noev_75),
            short_l0_boost=args.l0_boost_75,
            short_anchor=args.anchor_75,
            short_ks=args.ks_75,
            short_lw=bool(args.lw_75),
            short_rec_f=args.rec_f_75,
            short_rec_m=args.rec_m_75,
            long_tau=args.tau_long_75,
            long_paired=bool(args.paired_long),
            long_l0_dual=bool(args.l0_dual_long),
            long_anchor=args.anchor_long,
            long_ks=args.ks_long,
            long_lw=bool(args.lw_long),
            sink=args.sink,
        ),
    }


@torch.inference_mode()
def run_worker(
    datasets_list: list[str],
    arm_names: list[str],
    arm_specs: dict,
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
        my_items = [it for k, it in enumerate(items) if k % num_workers == worker_id]
        for arm in arm_names:
            (RESULTS_ROOT / ds / arm).mkdir(parents=True, exist_ok=True)

        done_local = 0
        t_ds = time.perf_counter()
        for it in my_items:
            idx = it['idx']
            missing = [a for a in arm_names if not (RESULTS_ROOT / ds / a / f'{idx:04d}.json').exists()]
            if not missing:
                done_local += 1
                continue

            ids = torch.tensor([it['context_ids']], device='cuda')
            N = ids.shape[1]
            is_long = (N >= LONG_THRESH)
            obs_w = 64 if is_long else None
            max_gen = it['max_gen']
            until = it['until']

            t0 = time.perf_counter()
            shared = extract_shared_head_v2_prefill(packed, ids, obs_window=obs_w, omp_threads=omp_threads)

            for arm in missing:
                sp = arm_specs[arm]
                t_a = time.perf_counter()
                if not is_long and (N + max_gen + 4 <= 3072):
                    if short_eng is None:
                        short_eng = HeadA2KVv3Engine(
                            packed, batch_size=1, max_len=3072, budget_ratio=0.55,
                            evict_mode=sp['short_evict'], global_live_cap=sp['short_live_cap'],
                            adaptive_tau=sp['short_tau'], l0_dual=sp['short_l0_dual'],
                            l0_noev=sp['short_l0_noev'], l0_boost=sp['short_l0_boost'],
                            paired_kv=sp['short_paired'], vnest_kv=sp['short_vnest'],
                            v_cent123_k1=sp.get('short_v_cent123', False),
                            anchor_mode=sp['short_anchor'], use_loop_w=sp['short_lw'],
                            k_scale=sp['short_ks'], metric_nearest=True,
                            recent_frac=sp['short_rec_f'], recent_min=sp['short_rec_m'],
                            sink_tokens=sp['sink'],
                            a2_weight='mass', a2_peak_beta=0.0, obs_window=None, peak_pool_k=1,
                            compress_interval=32, stats_stride=1, omp_threads=omp_threads,
                        )
                    short_eng.reset_for_arm(
                        budget_ratio=sp['br'], prefill_budget_ratio=sp['br'],
                        evict_mode=sp['short_evict'], global_live_cap=sp['short_live_cap'],
                        adaptive_tau=sp['short_tau'], l0_dual=sp['short_l0_dual'],
                        l0_noev=sp['short_l0_noev'], l0_boost=sp['short_l0_boost'],
                        paired_kv=sp['short_paired'], vnest_kv=sp['short_vnest'],
                        v_cent123_k1=sp.get('short_v_cent123', False),
                        anchor_mode=sp['short_anchor'], use_loop_w=sp['short_lw'],
                        k_scale=sp['short_ks'], l3_boost=1.0, metric_nearest=True,
                        sink_tokens=sp['sink'], recent_frac=sp['short_rec_f'], recent_min=sp['short_rec_m'],
                        a2_weight='mass', a2_peak_beta=0.0, peak_pool_k=1, stats_stride=1,
                    )
                    eng = short_eng
                    own_eng = False
                    use_graph = True
                else:
                    eng = HeadA2KVv3Engine(
                        packed, batch_size=1, max_len=N + max_gen + 4,
                        budget_ratio=sp['br'],
                        evict_mode='tau' if is_long else sp['short_evict'],
                        global_live_cap=1.0 if is_long else sp['short_live_cap'],
                        adaptive_tau=sp['long_tau'] if is_long else sp['short_tau'],
                        l0_dual=sp['long_l0_dual'] if is_long else sp['short_l0_dual'],
                        l0_noev=False if is_long else sp['short_l0_noev'],
                        l0_boost=1.0 if is_long else sp['short_l0_boost'],
                        paired_kv=sp['long_paired'] if is_long else sp['short_paired'],
                        vnest_kv=False if is_long else sp['short_vnest'],
                        anchor_mode=sp['long_anchor'] if is_long else sp['short_anchor'],
                        use_loop_w=sp['long_lw'] if is_long else sp['short_lw'],
                        k_scale=sp['long_ks'] if is_long else sp['short_ks'],
                        metric_nearest=True,
                        recent_frac=0.05 if is_long else sp['short_rec_f'],
                        recent_min=64 if is_long else sp['short_rec_m'],
                        sink_tokens=sp['sink'],
                        a2_weight='mass_peak' if is_long else 'mass',
                        a2_peak_beta=0.50 if is_long else 0.0,
                        obs_window=obs_w,
                        peak_pool_k=15 if is_long else 1,
                        compress_interval=32,
                        stats_stride=4 if is_long else 1,
                        omp_threads=omp_threads,
                    )
                    own_eng = True
                    use_graph = (max_gen > 128)

                lg = eng.load_from_shared_prefill(shared)
                pre_payload = eng.resident_kv_bytes() / float(FULL_BYTES_PER_TOK * N)
                pre_live = eng.avg_live_frac()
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
                end_payload = eng.resident_kv_bytes() / float(FULL_BYTES_PER_TOK * max(1, eng.n))
                end_live = eng.avg_live_frac()
                text = tokenizer.decode(gen, skip_special_tokens=True)

                rec = dict(
                    idx=idx, doc_id=it['doc_id'], task=it['task'], subtask=it['subtask'],
                    method=arm, mode='long' if is_long else 'short',
                    prompt_tokens=N, gen_tokens=len(gen), text=text,
                    actual_pre_payload=round(pre_payload, 5),
                    actual_end_payload=round(end_payload, 5),
                    prefill_live_pct=round(100.0 * pre_live, 2),
                    end_live_pct=round(100.0 * end_live, 2),
                    seconds=round(time.perf_counter() - t_a, 3),
                )
                dst = RESULTS_ROOT / ds / arm / f'{idx:04d}.json'
                tmp = dst.with_suffix('.tmp')
                tmp.write_text(json.dumps(rec, ensure_ascii=False))
                tmp.replace(dst)
                if own_eng:
                    eng.close()
                    del eng
                    if N >= 4096:
                        torch.cuda.empty_cache()

            del shared
            if N >= 4096:
                gc.collect()
                torch.cuda.empty_cache()
            done_local += 1
            if (worker_id == 0 and (done_local % 15 == 0 or done_local == len(my_items) or N >= 4096)) or done_local == len(my_items):
                print(
                    f'  [W{worker_id}] v3 {ds} {done_local}/{len(my_items)} '
                    f'(N={N}, {time.perf_counter()-t0:.1f}s, elapsed={time.perf_counter()-t_ds:.0f}s)',
                    flush=True,
                )

    if short_eng is not None:
        short_eng.close()
        del short_eng


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--datasets', type=str, default='gsm8k,math500,mbpp_plus,longbench,ruler16k,ruler32k')
    ap.add_argument('--gpus', type=str, default='0,1,2,3,4,5,6,7')
    ap.add_argument('--workers_per_gpu', type=int, default=1)
    # 50% short defaults
    ap.add_argument('--anchor_50', type=str, default='R3')
    ap.add_argument('--paired_50', type=int, default=0)
    ap.add_argument('--vnest_50', type=int, default=0)
    ap.add_argument('--ks_50', type=float, default=0.5)
    ap.add_argument('--lw_50', type=int, default=1)
    # 75% short defaults
    ap.add_argument('--anchor_75', type=str, default='ha23')
    ap.add_argument('--evict_75', type=str, default='global_peak')
    ap.add_argument('--live_cap_75', type=float, default=0.92)
    ap.add_argument('--tau_75', type=float, default=0.995)
    ap.add_argument('--paired_75', type=int, default=1)
    ap.add_argument('--vnest_75', type=int, default=0)
    ap.add_argument('--v_cent123_75', type=int, default=0)
    ap.add_argument('--l0_dual_75', type=int, default=1)
    ap.add_argument('--l0_noev_75', type=int, default=0)
    ap.add_argument('--l0_boost_75', type=float, default=1.0)
    ap.add_argument('--ks_75', type=float, default=0.5)
    ap.add_argument('--lw_75', type=int, default=1)
    ap.add_argument('--rec_f_75', type=float, default=0.15)
    ap.add_argument('--rec_m_75', type=int, default=12)
    # Long context defaults
    ap.add_argument('--anchor_long', type=str, default='kv_ha23')
    ap.add_argument('--tau_long_50', type=float, default=0.96)
    ap.add_argument('--tau_long_75', type=float, default=0.96)
    ap.add_argument('--paired_long', type=int, default=0)
    ap.add_argument('--l0_dual_long', type=int, default=0)
    ap.add_argument('--ks_long', type=float, default=1.0)
    ap.add_argument('--lw_long', type=int, default=0)
    ap.add_argument('--sink', type=int, default=4)
    ap.add_argument('--tag', type=str, default='v3')
    ap.add_argument('--arms', type=str, default='')
    ap.add_argument('--omp_threads', type=int, default=16)
    ap.add_argument('--worker', type=int, default=-1)
    ap.add_argument('--workers', type=int, default=8)
    args = ap.parse_args()

    ds_list = [x.strip() for x in args.datasets.split(',') if x.strip()]
    arm_specs = build_arm_specs(args)
    arm_names = [x.strip() for x in args.arms.split(',') if x.strip()] if args.arms else list(arm_specs.keys())
    for a in arm_names:
        assert a in arm_specs, f'Unknown arm {a}, valid={list(arm_specs.keys())}'

    if args.worker >= 0:
        run_worker(ds_list, arm_names, arm_specs, args.worker, args.workers, args.omp_threads)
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
             '--datasets', args.datasets,
             '--anchor_50', args.anchor_50, '--paired_50', str(args.paired_50), '--vnest_50', str(args.vnest_50),
             '--ks_50', str(args.ks_50), '--lw_50', str(args.lw_50),
             '--anchor_75', args.anchor_75, '--evict_75', args.evict_75, '--live_cap_75', str(args.live_cap_75),
             '--tau_75', str(args.tau_75), '--paired_75', str(args.paired_75), '--vnest_75', str(args.vnest_75),
             '--v_cent123_75', str(args.v_cent123_75),
             '--l0_dual_75', str(args.l0_dual_75), '--l0_noev_75', str(args.l0_noev_75), '--l0_boost_75', str(args.l0_boost_75),
             '--ks_75', str(args.ks_75), '--lw_75', str(args.lw_75),
             '--rec_f_75', str(args.rec_f_75), '--rec_m_75', str(args.rec_m_75),
             '--anchor_long', args.anchor_long, '--tau_long_50', str(args.tau_long_50), '--tau_long_75', str(args.tau_long_75),
             '--paired_long', str(args.paired_long), '--l0_dual_long', str(args.l0_dual_long),
             '--ks_long', str(args.ks_long), '--lw_long', str(args.lw_long),
             '--sink', str(args.sink), '--tag', args.tag,
             '--arms', ','.join(arm_names),
             '--omp_threads', str(omp_per_worker),
             '--worker', str(w), '--workers', str(n_workers)],
            env=env,
        ))
    codes = [p.wait() for p in procs]
    if any(codes):
        raise RuntimeError(f'Head-A2KV v3 worker failed: {codes}')

    elapsed = time.perf_counter() - t0
    print(f'\n=== Head-A2KV {args.tag} Done ({elapsed:.1f}s) ===', flush=True)
    for ds in ds_list:
        items = load_dataset(ds)
        for arm in arm_names:
            mdir = RESULTS_ROOT / ds / arm
            if ds == 'mbpp_plus':
                score_mbpp_records_inplace(mdir, items, workers=16)
            recs = {int(p.stem): json.loads(p.read_text()) for p in sorted(mdir.glob('*.json'))}
            sc = score_dataset_records(ds, items, recs)
            ep = sum(r['actual_end_payload'] for r in recs.values()) / max(1, len(recs))
            el = sum(r['end_live_pct'] for r in recs.values()) / max(1, len(recs))
            print(
                f'  {ds:10s} | {arm:18s} | done={sc["done"]}/{sc["total"]} | '
                f'score={sc["score"]:6.2f} | payload={ep:.4f} | live={el:5.1f}%',
                flush=True,
            )


if __name__ == '__main__':
    main()
