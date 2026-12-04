"""Full 6-Dataset Production Runner for Head-A2KV v2 (50% & 75% Compression, Pure BF16).

Supports:
  - Unified Head-Coherent Convergent Anchor Routing (`ha23` / `kv_ha23`)
  - Head-Normalized First-Order Output-Perturbation Cost (`head_norm`)
  - Mandatory Attention Sink Protection (`sink_tokens=4`)
  - Persistent CUDA Graph reuse across ALL short-context requests (16 workers on 8x A100!)
  - Pinned-memory streaming prefill + native sm_80 BF16 Flash-Decoding on 16K/32K (8 workers on 8x A100!)
  - Shared prefill extraction for 50% & 75% arms (2x faster!)
  - Atomic JSON per-item checkpointing & resume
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
from a2kv_head_v2_anchored import HeadA2KVv2AnchoredEngine
from a2kv_head_v2_engine import extract_shared_head_v2_prefill
from datasets import (
    MODEL_DIR,
    RESULTS_ROOT,
    load_dataset,
    score_dataset_records,
    score_mbpp_records_inplace,
)

LONG_THRESH = 1024


def build_arm_specs(tau_short: float, tau_long: float, anchor_mode: str, metric_nearest: bool, sink: int, tag: str):
    return {
        f'head_a2kv_{tag}_50': dict(br=0.50, tau_short=tau_short, tau_long=tau_long, anchor=anchor_mode, nearest=metric_nearest, sink=sink),
        f'head_a2kv_{tag}_75': dict(br=0.25, tau_short=tau_short, tau_long=tau_long, anchor=anchor_mode, nearest=metric_nearest, sink=sink),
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

    # Persistent engine for short datasets (reuses ONE CUDA Graph across all items & arms!)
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
                tau_eff = sp['tau_long'] if is_long else sp['tau_short']
                t_a = time.perf_counter()
                if not is_long and (N + max_gen + 4 <= 3072):
                    if short_eng is None:
                        short_eng = HeadA2KVv2AnchoredEngine(
                            packed, batch_size=1, max_len=3072, budget_ratio=0.55,
                            adaptive_tau=tau_eff, anchor_mode=sp['anchor'],
                            cost_mode='head_norm', metric_nearest=sp['nearest'],
                            recent_frac=0.20, recent_min=16, sink_tokens=sp['sink'],
                            a2_weight='mass', a2_peak_beta=0.0, obs_window=None, peak_pool_k=1,
                            compress_interval=32, stats_stride=4, omp_threads=omp_threads,
                        )
                    short_eng.reset_for_arm(
                        sp['br'], sp['br'], tau_eff, sp['anchor'], 'head_norm',
                        sp['nearest'], sp['sink'], 1.0, 0.20, 16, 'mass', 0.0, 1,
                    )
                    eng = short_eng
                    own_eng = False
                    use_graph = True
                else:
                    eng = HeadA2KVv2AnchoredEngine(
                        packed, batch_size=1, max_len=N + max_gen + 4,
                        budget_ratio=sp['br'], adaptive_tau=tau_eff,
                        anchor_mode=sp['anchor'], cost_mode='head_norm',
                        metric_nearest=sp['nearest'],
                        recent_frac=0.05 if is_long else 0.20,
                        recent_min=64 if is_long else 16,
                        sink_tokens=sp['sink'],
                        a2_weight='mass_peak' if is_long else 'mass',
                        a2_peak_beta=0.50 if is_long else 0.0,
                        obs_window=obs_w,
                        peak_pool_k=15 if is_long else 1,
                        compress_interval=32, stats_stride=4, omp_threads=omp_threads,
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
                    f'  [W{worker_id}] v2 {ds} {done_local}/{len(my_items)} '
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
    ap.add_argument('--tau_short', type=float, default=0.995)
    ap.add_argument('--tau_long', type=float, default=0.99)
    ap.add_argument('--anchor_mode', type=str, default='kv_ha23')
    ap.add_argument('--metric_nearest', type=int, default=1)
    ap.add_argument('--sink', type=int, default=4)
    ap.add_argument('--tag', type=str, default='v2')
    ap.add_argument('--arms', type=str, default='')
    ap.add_argument('--omp_threads', type=int, default=16)
    ap.add_argument('--worker', type=int, default=-1)
    ap.add_argument('--workers', type=int, default=8)
    args = ap.parse_args()

    ds_list = [x.strip() for x in args.datasets.split(',') if x.strip()]
    arm_specs = build_arm_specs(args.tau_short, args.tau_long, args.anchor_mode, bool(args.metric_nearest), args.sink, args.tag)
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
             '--tau_short', str(args.tau_short), '--tau_long', str(args.tau_long),
             '--anchor_mode', args.anchor_mode,
             '--metric_nearest', str(args.metric_nearest),
             '--sink', str(args.sink), '--tag', args.tag,
             '--arms', ','.join(arm_names),
             '--omp_threads', str(omp_per_worker),
             '--worker', str(w), '--workers', str(n_workers)],
            env=env,
        ))
    codes = [p.wait() for p in procs]
    if any(codes):
        raise RuntimeError(f'Head-A2KV v2 worker failed: {codes}')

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
            extra = f' | NIAH-8={sc["niah_8"]:5.2f}' if 'niah_8' in sc else ''
            print(
                f'  {ds:10s} | {arm:18s} | done={sc["done"]}/{sc["total"]} | '
                f'score={sc["score"]:6.2f}{extra} | payload={ep:.4f} | live={el:5.1f}%',
                flush=True,
            )


if __name__ == '__main__':
    main()
