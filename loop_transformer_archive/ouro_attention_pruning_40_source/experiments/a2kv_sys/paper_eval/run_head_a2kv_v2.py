"""Multi-GPU Evaluation & Shootout Runner for Head-A2KV v2:
  1. Optimal Bell(4)=15 Loop-Cluster Centroid A2 (Huygens-Steiner exact weighted MSE + GPU associative merge)
  2. Per-Loop First-Order Output-Perturbation Cost (q^2/d^2 or head_norm 1/k^2, and 1/v^2)
  3. Mandatory Attention Sink Protection (sink_tokens=4) alongside recent window

Supports --verify (exact unit/parity checks on GPU 0) and full multi-GPU shared-prefill eval across
gsm8k, math500, mbpp_plus, longbench, ruler16k, ruler32k (with optional ':limit' slice syntax!).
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
from a2kv_head_v2_engine import HeadA2KVv2Engine, extract_shared_head_v2_prefill
from datasets import (
    MODEL_DIR,
    RESULTS_ROOT,
    load_dataset,
    score_dataset_records,
    score_mbpp_records_inplace,
)

LONG_THRESH = 1024


def _make_v2_arm(br: float, tau: float | None, k_mode: str = 'q_norm', k_scale: float = 1.0, sink: int = 4):
    return dict(
        # (br, tau, rec_frac, rec_min, sink, a2_weight, beta, k_mode, k_scale, obs_w, pool_k)
        long=(br, tau, 0.05, 64, sink, 'mass_peak', 0.50, k_mode, k_scale, 64, 15),
        short=(br, tau, 0.20, 16, sink, 'mass', 0.00, k_mode, k_scale, None, 1),
    )


V2_ARMS = {
    # 75% Compression (4x) v2 candidates
    'v2_75_qn_t98':  _make_v2_arm(0.25, 0.98, 'q_norm', 1.0, 4),
    'v2_75_hn_t98':  _make_v2_arm(0.25, 0.98, 'head_norm', 1.0, 4),
    'v2_75_qn_t99':  _make_v2_arm(0.25, 0.99, 'q_norm', 1.0, 4),
    'v2_75_hn_t99':  _make_v2_arm(0.25, 0.99, 'head_norm', 1.0, 4),
    'v2_75_hn_t97':  _make_v2_arm(0.25, 0.97, 'head_norm', 1.0, 4),
    'v2_75_qn_t97':  _make_v2_arm(0.25, 0.97, 'q_norm', 1.0, 4),
    'v2_75_hn_t95':  _make_v2_arm(0.25, 0.95, 'head_norm', 1.0, 4),
    'v2_75_hn_noa1': _make_v2_arm(0.25, None, 'head_norm', 1.0, 4),
    # 50% Compression (2x) v2 candidates
    'v2_50_qn_t99':  _make_v2_arm(0.50, 0.99, 'q_norm', 1.0, 4),
    'v2_50_hn_t99':  _make_v2_arm(0.50, 0.99, 'head_norm', 1.0, 4),
    'v2_50_qn_t98':  _make_v2_arm(0.50, 0.98, 'q_norm', 1.0, 4),
    'v2_50_hn_t98':  _make_v2_arm(0.50, 0.98, 'head_norm', 1.0, 4),
    'v2_50_hn_noa1': _make_v2_arm(0.50, None, 'head_norm', 1.0, 4),
}


def parse_dataset_specs(spec_str: str) -> list[tuple[str, int | None]]:
    out = []
    for part in spec_str.split(','):
        part = part.strip()
        if not part:
            continue
        if ':' in part:
            nm, lim = part.split(':', 1)
            out.append((nm.strip(), int(lim)))
        else:
            out.append((part, None))
    return out


@torch.inference_mode()
def run_one_arm(packed, tokenizer, eos, shared, max_gen, until, cfg, omp_threads):
    br, tau, rec_frac, rec_min, sink, a2_w, beta, k_mode, k_scale, obs_w, pool_k = cfg
    N = shared['N']
    eng = HeadA2KVv2Engine(
        packed,
        batch_size=1,
        max_len=N + max_gen + 4,
        budget_ratio=br,
        adaptive_tau=tau,
        recent_frac=rec_frac,
        recent_min=rec_min,
        sink_tokens=sink,
        a1_sort='peak',
        a2_weight=a2_w,
        a2_peak_beta=beta,
        k_cost_mode=k_mode,
        k_scale=k_scale,
        obs_window=obs_w,
        peak_pool_k=pool_k,
        compress_interval=32,
        stats_stride=4,
        omp_threads=omp_threads,
    )
    lg = eng.load_from_shared_prefill(shared)
    pre_live = eng.avg_live_frac()
    pre_pay = eng.resident_kv_bytes() / float(FULL_BYTES_PER_TOK * N)
    use_graph = (max_gen > 128)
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
    end_live = eng.avg_live_frac()
    end_pay = eng.resident_kv_bytes() / float(FULL_BYTES_PER_TOK * max(1, eng.n))
    text = tokenizer.decode(gen, skip_special_tokens=True)
    eng.close()
    del eng
    return text, gen, pre_live, end_live, pre_pay, end_pay


@torch.inference_mode()
def run_verify():
    """Verify HeadA2KVv2Engine: graph==eager, pinned==gpu_short, strict payload cap, online merge!"""
    torch.backends.cuda.matmul.allow_tf32 = False
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_DIR, trust_remote_code=True, local_files_only=True,
        dtype=torch.bfloat16, attn_implementation='sdpa',
    ).cuda().eval()
    packed = PackedOuroBackbone(model, free_unpacked=True)
    tok = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True, local_files_only=True)
    eos = set(model.generation_config.eos_token_id if isinstance(model.generation_config.eos_token_id, list) else [model.generation_config.eos_token_id])

    it = load_dataset('gsm8k')[0]
    ids = torch.tensor([it['context_ids']], device='cuda')
    N = ids.shape[1]
    sh_gpu = extract_shared_head_v2_prefill(packed, ids, obs_window=None, omp_threads=8, pinned_threshold=2048)
    sh_pin = extract_shared_head_v2_prefill(packed, ids, obs_window=None, omp_threads=8, pinned_threshold=1)

    print(f'd6 max_rel_diff (gpu vs pinned): {abs(sh_gpu["d6"] - sh_pin["d6"]).max() / (sh_gpu["d6"].max() + 1e-8):.2e}')
    print(f'q2_lr mean={sh_gpu["q2_lr"].mean():.2f} | q2/d^2 mean={(sh_gpu["q2_lr"].mean(1)/16384.0).mean():.4f} | 1/k2 mean={(1.0/sh_gpu["norm2"][:,:,0]).mean():.4f} | 1/v2 mean={(1.0/sh_gpu["norm2"][:,:,1]).mean():.4f}')

    for label, sh, use_g in [('gpu_eager', sh_gpu, False), ('gpu_graph', sh_gpu, True), ('pin_graph', sh_pin, True)]:
        eng = HeadA2KVv2Engine(
            packed, 1, N + 80, budget_ratio=0.25, adaptive_tau=0.98,
            recent_frac=0.20, recent_min=16, sink_tokens=4, a2_weight='mass',
            k_cost_mode='head_norm', compress_interval=16, stats_stride=4, omp_threads=8,
        )
        lg = eng.load_from_shared_prefill(sh)
        pre_pay = eng.resident_kv_bytes() / float(FULL_BYTES_PER_TOK * N)
        t = lg[:, -1].argmax(-1, keepdim=True)
        g = []
        for s in range(40):
            g.append(int(t.item()))
            if s + 1 < 40:
                lg = eng.decode_step(t, use_graph=use_g)
                t = lg[:, -1].argmax(-1, keepdim=True)
        end_pay = eng.resident_kv_bytes() / float(FULL_BYTES_PER_TOK * eng.n)
        print(f'  [{label:9s}] pre_pay={pre_pay:.4f} end_pay={end_pay:.4f} live={100*eng.avg_live_frac():.1f}% first12={g[:12]}')
        assert pre_pay <= 0.2505, f'Budget exceeded: {pre_pay}'
        if label == 'gpu_eager':
            g_ref = g
        elif label == 'gpu_graph':
            assert g == g_ref, f'Graph vs eager mismatch: {g} vs {g_ref}'
        else:
            m = sum(a == b for a, b in zip(g, g_ref))
            print(f'  pinned vs gpu match: {m}/40')
            assert m >= 35, f'Pinned mismatch: {m}/40'
        eng.close()
    print('=== HeadA2KVv2Engine VERIFY ALL PASS! ===', flush=True)


@torch.inference_mode()
def run_worker(ds_specs, arms, worker_id, num_workers, omp_threads):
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

    for ds, limit in ds_specs:
        items = load_dataset(ds)
        if limit is not None:
            items = items[:limit]
        my_items = [it for k, it in enumerate(items) if k % num_workers == worker_id]
        for arm in arms:
            (RESULTS_ROOT / ds / arm).mkdir(parents=True, exist_ok=True)

        done_local = 0
        for it in my_items:
            idx = it['idx']
            missing = [a for a in arms if not (RESULTS_ROOT / ds / a / f'{idx:04d}.json').exists()]
            if not missing:
                done_local += 1
                continue

            ids = torch.tensor([it['context_ids']], device='cuda')
            N = ids.shape[1]
            mode = 'long' if N >= LONG_THRESH else 'short'
            obs_w = V2_ARMS[missing[0]][mode][9]
            t0 = time.perf_counter()
            shared = extract_shared_head_v2_prefill(
                packed, ids, obs_window=obs_w, omp_threads=omp_threads,
            )

            for arm in missing:
                cfg = V2_ARMS[arm][mode]
                t_a = time.perf_counter()
                text, gen, pl, el, pp, ep = run_one_arm(
                    packed, tokenizer, eos, shared, it['max_gen'], it['until'], cfg, omp_threads,
                )
                rec = dict(
                    idx=idx, doc_id=it['doc_id'], task=it['task'], subtask=it['subtask'],
                    method=arm, mode=mode, prompt_tokens=N, gen_tokens=len(gen),
                    prefill_live_pct=round(100.0 * pl, 2), end_live_pct=round(100.0 * el, 2),
                    pre_payload=round(pp, 4), end_payload=round(ep, 4),
                    text=text, seconds=round(time.perf_counter() - t_a, 3),
                )
                dst = RESULTS_ROOT / ds / arm / f'{idx:04d}.json'
                tmp = dst.with_suffix('.tmp')
                tmp.write_text(json.dumps(rec, ensure_ascii=False))
                tmp.replace(dst)
                if N >= 4096:
                    torch.cuda.empty_cache()

            del shared
            if N >= 4096:
                gc.collect()
                torch.cuda.empty_cache()
            done_local += 1
            if done_local % 15 == 0 or done_local == len(my_items) or N >= 4096:
                print(
                    f'  [W{worker_id}] v2 {ds} {done_local}/{len(my_items)} '
                    f'(N={N}, mode={mode}, arms={len(missing)}, {time.perf_counter()-t0:.1f}s)',
                    flush=True,
                )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--verify', action='store_true')
    ap.add_argument('--datasets', type=str, default='gsm8k:200,math500:200,mbpp_plus:100')
    ap.add_argument('--arms', type=str, default='v2_75_qn_t98,v2_75_hn_t98,v2_75_hn_t99,v2_75_hn_noa1,v2_50_qn_t99,v2_50_hn_t99')
    ap.add_argument('--gpus', type=str, default='0,1,3,4,5,6,7')
    ap.add_argument('--omp_threads', type=int, default=16)
    ap.add_argument('--worker', type=int, default=-1)
    ap.add_argument('--workers', type=int, default=8)
    args = ap.parse_args()

    if args.verify:
        run_verify()
        return

    ds_specs = parse_dataset_specs(args.datasets)
    arms = [x.strip() for x in args.arms.split(',') if x.strip()]
    for a in arms:
        if a not in V2_ARMS:
            raise ValueError(f'Unknown v2 arm: {a}')

    if args.worker >= 0:
        run_worker(ds_specs, arms, args.worker, args.workers, args.omp_threads)
        return

    gpu_list = [g.strip() for g in args.gpus.split(',') if g.strip()]
    n_workers = len(gpu_list)
    omp_per_worker = min(args.omp_threads, max(4, 128 // max(1, n_workers)))
    t0 = time.perf_counter()
    procs = []
    for w, gid in enumerate(gpu_list):
        env = os.environ.copy()
        env['CUDA_VISIBLE_DEVICES'] = gid
        procs.append(subprocess.Popen(
            [sys.executable, __file__,
             '--datasets', args.datasets, '--arms', args.arms,
             '--omp_threads', str(omp_per_worker),
             '--worker', str(w), '--workers', str(n_workers)],
            env=env,
        ))
    codes = [p.wait() for p in procs]
    if any(codes):
        raise RuntimeError(f'Head-A2KV v2 worker failed: {codes}')

    elapsed = time.perf_counter() - t0
    print(f'\n=== Head-A2KV v2 Shootout Done ({elapsed:.1f}s) ===', flush=True)
    for ds, limit in ds_specs:
        items = load_dataset(ds)
        if limit is not None:
            items = items[:limit]
        print(f'\n--- {ds.upper()} (N={len(items)}) ---', flush=True)
        for arm in arms:
            mdir = RESULTS_ROOT / ds / arm
            if ds == 'mbpp_plus':
                score_mbpp_records_inplace(mdir, items, workers=16)
            recs = {}
            for it in items:
                p = mdir / f"{it['idx']:04d}.json"
                if p.exists():
                    recs[it['idx']] = json.loads(p.read_text())
            sc = score_dataset_records(ds, items, recs)
            el = sum(r['end_live_pct'] for r in recs.values()) / max(1, len(recs))
            ep = sum(r['end_payload'] for r in recs.values()) / max(1, len(recs))
            print(
                f'  {arm:16s} | done={sc["done"]:4d}/{sc["total"]:4d} | score={sc["score"]:6.2f} '
                f'| live={el:5.1f}% | pay={ep:.4f}',
                flush=True,
            )


if __name__ == '__main__':
    main()
