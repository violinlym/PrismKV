"""Head-to-Head Protocol A (Per-Request Endpoint-Matched Budget) Evaluation: Head-A2KV vs FlashLoop.

Evaluates our Pure-BF16 Head-A2KV across ALL 6 benchmarks (GSM8K, MATH500, MBPP+, LongBench,
RULER-16K, RULER-32K) under the EXACT Protocol A per-request matched-budget contract:
  - For every request idx:
      prefill_budget_ratio = FlashLoop's exact prefill logical payload fraction on that request
      decode_budget_ratio  = FlashLoop's exact final logical payload fraction on that request
  - FlashLoop endpoint sources:
      * gsm8k (1319) & math500 (500): frozen independent-prototypes/flashloop_eval/results/formal/*.json
      * mbpp_plus (378), longbench (64), ruler16k (130), ruler32k (130): paper_eval/results/<ds>/flashloop/*.json
  - Arms (unified single-tau across all 6 datasets, ZERO per-task tuning!):
      * fl_per_req_t99 : Head-A2KV (tau=0.99) — Wave 1 optimal 50% threshold
      * fl_per_req_t98 : Head-A2KV (tau=0.98) — Wave 1 optimal 75% threshold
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
from a2kv_head_engine import HeadA2KVEngine, extract_shared_head_prefill
from a2kv_head_v2_anchored import HeadA2KVv2AnchoredEngine
from a2kv_head_v2_engine import extract_shared_head_v2_prefill
from datasets import (
    EXP,
    IP,
    MODEL_DIR,
    RESULTS_ROOT,
    load_dataset,
    score_dataset_records,
    score_mbpp_records_inplace,
)

FLASH_FORMAL = IP / 'flashloop_eval/results/formal'
MANIFEST2197 = EXP / 'anchor_route50_payload_full/manifest2197.json'
LONG_THRESH = 1024

ARMS_MAP = {
    'fl_per_req_t99': (0.99, 0.99),
    'fl_per_req_t98': (0.98, 0.98),
    'fl_per_req_noa1': (None, None),
    'fl_v2_t99': (0.99, 0.99),
    'fl_v2_opt': (0.995, 0.99),
    'fl_v2_ba': (0.995, 'budget_aware'),
}


def logical_trace(row: dict):
    """Exact logical_trace from frozen adaptive_a1_flashloop_per_request/flash_trace.py."""
    prompt = row['prompt_tokens']
    tail = prompt - max(0, (prompt - 64) // 64 * 64)
    capacity = tail
    dense_per_token = row['kv_trace'][0]['full_bytes'] // prompt
    for step, record in enumerate(row['kv_trace']):
        if step:
            tail += 1
            if tail > capacity:
                capacity = min(128, max(tail, capacity + 16))
            if tail >= 128:
                tail -= 64
                capacity = min(capacity, tail + 16)
        spare = (capacity - tail) * dense_per_token
        if 'reserved_payload_bytes' in record:
            assert record['reserved_payload_bytes'] == spare
            yield record
        else:
            assert record['payload_bytes'] >= spare
            yield dict(record, payload_bytes=record['payload_bytes'] - spare,
                       reserved_payload_bytes=spare)


def build_flash_endpoints_map(ds: str, items: list[dict]) -> dict[int, tuple[float, float]]:
    """Return {idx: (fl_pre_br, fl_fin_br)} for every item in dataset ds."""
    if ds in ('gsm8k', 'math500'):
        docs = json.loads(MANIFEST2197.read_text())
        m_indices = [m_i for m_i, d in enumerate(docs) if d['task'] == ds]
        assert len(m_indices) == len(items)
        out = {}
        for it, m_i in zip(items, m_indices):
            ref = json.loads((FLASH_FORMAL / f'{m_i:04d}.json').read_text())
            N = len(it['context_ids'])
            assert ref['prompt_tokens'] == N
            trace = list(logical_trace(ref))
            pre = min(1.0, float(trace[0]['payload_bytes']) / float(FULL_BYTES_PER_TOK * N))
            fin = min(1.0, float(trace[-1]['payload_bytes']) / float(trace[-1]['full_bytes']))
            out[it['idx']] = (pre, fin)
        return out

    mdir = RESULTS_ROOT / ds / 'flashloop'
    out = {}
    for it in items:
        p = mdir / f"{it['idx']:04d}.json"
        if not p.exists():
            raise FileNotFoundError(f'Missing FlashLoop baseline record: {p}')
        ref = json.loads(p.read_text())
        assert ref['prompt_tokens'] == len(it['context_ids'])
        out[it['idx']] = (min(1.0, float(ref['flash_pre_br'])), min(1.0, float(ref['flash_fin_br'])))
    return out


@torch.inference_mode()
def run_arm(packed, tokenizer, eos, shared, max_gen, until, pre_br, dec_br, tau, is_long, omp_threads,
            use_v2=False, anchor_mode='kv_ha23', metric_nearest=True, sink=4, short_eng=None):
    N = shared['N']
    if is_long:
        rec_frac, rec_min, a2_w, beta, obs_w, pool_k = 0.05, 64, 'mass_peak', 0.50, 64, 15
    else:
        rec_frac, rec_min, a2_w, beta, obs_w, pool_k = 0.20, 16, 'mass', 0.00, None, 1

    own_eng = True
    if use_v2 and (not is_long) and (short_eng is not None) and (N + max_gen + 4 <= 3072):
        short_eng.reset_for_arm(
            dec_br, pre_br, tau, anchor_mode, 'head_norm', metric_nearest, sink,
            1.0, rec_frac, rec_min, a2_w, beta, pool_k,
        )
        eng = short_eng
        own_eng = False
        use_graph = True
    elif use_v2:
        eng = HeadA2KVv2AnchoredEngine(
            packed,
            batch_size=1,
            max_len=N + max_gen + 4,
            budget_ratio=dec_br,
            prefill_budget_ratio=pre_br,
            adaptive_tau=tau,
            anchor_mode=anchor_mode,
            cost_mode='head_norm',
            metric_nearest=metric_nearest,
            recent_frac=rec_frac,
            recent_min=rec_min,
            sink_tokens=sink,
            a2_weight=a2_w,
            a2_peak_beta=beta,
            obs_window=obs_w,
            peak_pool_k=pool_k,
            compress_interval=32,
            stats_stride=4,
            omp_threads=omp_threads,
        )
        use_graph = (max_gen > 128)
    else:
        eng = HeadA2KVEngine(
            packed,
            batch_size=1,
            max_len=N + max_gen + 4,
            budget_ratio=dec_br,
            prefill_budget_ratio=pre_br,
            adaptive_tau=tau,
            recent_frac=rec_frac,
            recent_min=rec_min,
            a1_sort='peak',
            a2_weight=a2_w,
            a2_peak_beta=beta,
            obs_window=obs_w,
            peak_pool_k=pool_k,
            compress_interval=32,
            async_compress=True,
            stats_stride=4,
            omp_threads=omp_threads,
        )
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
    if (not use_v2) and eng._bg_future is not None:
        eng._apply_bg_compression_if_ready(wait=True)
    end_payload = eng.resident_kv_bytes() / float(FULL_BYTES_PER_TOK * max(1, eng.n))
    end_live = eng.avg_live_frac()
    text = tokenizer.decode(gen, skip_special_tokens=True)
    if own_eng:
        eng.close()
        del eng
    return text, gen, pre_payload, end_payload, pre_live, end_live


@torch.inference_mode()
def run_worker(datasets_list: list[str], arms: list[str], worker_id: int, num_workers: int, omp_threads: int,
               anchor_mode: str = 'kv_ha23', metric_nearest: bool = True, sink: int = 4):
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

    has_v2 = any(a.startswith('fl_v2_') for a in arms)
    has_v1 = any(not a.startswith('fl_v2_') for a in arms)
    short_eng = None

    for ds in datasets_list:
        items = load_dataset(ds)
        ep_map = build_flash_endpoints_map(ds, items)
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
            is_long = (N >= LONG_THRESH)
            obs_w = 64 if is_long else None
            fl_pre, fl_fin = ep_map[idx]

            t0 = time.perf_counter()
            sh_v1 = extract_shared_head_prefill(packed, ids, obs_window=obs_w, omp_threads=omp_threads) if (has_v1 and any(not a.startswith('fl_v2_') for a in missing)) else None
            sh_v2 = extract_shared_head_v2_prefill(packed, ids, obs_window=obs_w, omp_threads=omp_threads) if (has_v2 and any(a.startswith('fl_v2_') for a in missing)) else None
            if has_v2 and (not is_long) and short_eng is None and (N + it['max_gen'] + 4 <= 3072):
                short_eng = HeadA2KVv2AnchoredEngine(
                    packed, batch_size=1, max_len=3072, budget_ratio=1.0, prefill_budget_ratio=1.0,
                    adaptive_tau=0.995, anchor_mode=anchor_mode, cost_mode='head_norm',
                    metric_nearest=metric_nearest, recent_frac=0.20, recent_min=16, sink_tokens=sink,
                    a2_weight='mass', a2_peak_beta=0.0, obs_window=None, peak_pool_k=1,
                    compress_interval=32, stats_stride=4, omp_threads=omp_threads,
                )
            for arm in missing:
                tau_s, tau_l = ARMS_MAP[arm]
                if is_long:
                    if tau_l == 'budget_aware':
                        # Budget-aware long-context tau: guarantee avg k >= 2.0 exact BF16 loop versions even at br ~ 0.15!
                        tau = 0.95 if fl_fin < 0.22 else 0.99
                    else:
                        tau = tau_l
                else:
                    tau = tau_s
                is_v2 = arm.startswith('fl_v2_')
                t_a = time.perf_counter()
                text, gen, pp, ep, pl, el = run_arm(
                    packed, tokenizer, eos, sh_v2 if is_v2 else sh_v1, it['max_gen'], it['until'],
                    fl_pre, fl_fin, tau, is_long, omp_threads,
                    use_v2=is_v2, anchor_mode=anchor_mode, metric_nearest=metric_nearest, sink=sink,
                    short_eng=short_eng if (is_v2 and not is_long) else None,
                )
                rec = dict(
                    idx=idx, doc_id=it['doc_id'], task=it['task'], subtask=it['subtask'],
                    method=arm, mode='long' if is_long else 'short',
                    prompt_tokens=N, gen_tokens=len(gen), text=text,
                    flash_pre_br=round(fl_pre, 5), flash_fin_br=round(fl_fin, 5),
                    actual_pre_payload=round(pp, 5), actual_end_payload=round(ep, 5),
                    prefill_live_pct=round(100.0 * pl, 2), end_live_pct=round(100.0 * el, 2),
                    seconds=round(time.perf_counter() - t_a, 3),
                )
                dst = RESULTS_ROOT / ds / arm / f'{idx:04d}.json'
                tmp = dst.with_suffix('.tmp')
                tmp.write_text(json.dumps(rec, ensure_ascii=False))
                tmp.replace(dst)
                if N >= 4096:
                    torch.cuda.empty_cache()

            del sh_v1, sh_v2
            if N >= 4096:
                gc.collect()
                torch.cuda.empty_cache()
            done_local += 1
            if done_local % 15 == 0 or done_local == len(my_items) or N >= 4096:
                print(
                    f'  [W{worker_id}] fl_matched {ds} {done_local}/{len(my_items)} '
                    f'(N={N}, fl={fl_pre:.3f}->{fl_fin:.3f}, {time.perf_counter()-t0:.1f}s)',
                    flush=True,
                )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--datasets', type=str, default='gsm8k,math500,mbpp_plus,longbench,ruler16k,ruler32k')
    ap.add_argument('--arms', type=str, default='fl_v2_t99')
    ap.add_argument('--gpus', type=str, default='0,1,2,3,4,5,6,7')
    ap.add_argument('--workers_per_gpu', type=int, default=1)
    ap.add_argument('--anchor_mode', type=str, default='ha23')
    ap.add_argument('--metric_nearest', type=int, default=0)
    ap.add_argument('--sink', type=int, default=4)
    ap.add_argument('--omp_threads', type=int, default=16)
    ap.add_argument('--worker', type=int, default=-1)
    ap.add_argument('--workers', type=int, default=8)
    args = ap.parse_args()

    ds_list = [x.strip() for x in args.datasets.split(',') if x.strip()]
    arms = [x.strip() for x in args.arms.split(',') if x.strip()]
    for a in arms:
        if a not in ARMS_MAP:
            raise ValueError(f'Unknown arm: {a}')

    if args.worker >= 0:
        run_worker(ds_list, arms, args.worker, args.workers, args.omp_threads,
                   args.anchor_mode, bool(args.metric_nearest), args.sink)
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
             '--datasets', args.datasets, '--arms', args.arms,
             '--anchor_mode', args.anchor_mode, '--metric_nearest', str(args.metric_nearest),
             '--sink', str(args.sink),
             '--omp_threads', str(omp_per_worker),
             '--worker', str(w), '--workers', str(n_workers)],
            env=env,
        ))
    codes = [p.wait() for p in procs]
    if any(codes):
        raise RuntimeError(f'FlashLoop-matched worker failed: {codes}')

    elapsed = time.perf_counter() - t0
    print(f'\n=== Head-A2KV vs FlashLoop Protocol A Done ({elapsed:.1f}s) ===', flush=True)
    fl_frozen = json.loads((IP / 'flashloop_eval/REPORT.json').read_text())
    summary = {'elapsed_s': elapsed, 'datasets': {}}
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
        print(f'\n--- {ds.upper()} (N={len(items)}, FlashLoop payload: pre={fl_pre_avg:.4f}, final={fl_fin_avg:.4f} / comp={100*(1-fl_fin_avg):.2f}%) ---', flush=True)
        print(f'  FlashLoop (4-bit + sparse)    : done={fl_done}/{len(items)} | score={fl_score:6.2f}', flush=True)
        summary['datasets'][ds] = {
            'flashloop': dict(done=fl_done, total=len(items), score=fl_score, pre_payload=fl_pre_avg, final_payload=fl_fin_avg),
            'arms': {},
        }
        for arm in arms:
            mdir = RESULTS_ROOT / ds / arm
            if ds == 'mbpp_plus':
                score_mbpp_records_inplace(mdir, items, workers=16)
            recs = {int(p.stem): json.loads(p.read_text()) for p in sorted(mdir.glob('*.json'))}
            sc = score_dataset_records(ds, items, recs)
            pp = sum(r['actual_pre_payload'] for r in recs.values()) / max(1, len(recs))
            ep = sum(r['actual_end_payload'] for r in recs.values()) / max(1, len(recs))
            el = sum(r['end_live_pct'] for r in recs.values()) / max(1, len(recs))
            summary['datasets'][ds]['arms'][arm] = dict(
                done=sc['done'], total=sc['total'], score=sc['score'],
                pre_payload=pp, end_payload=ep, end_live_pct=el,
            )
            print(
                f'  Head-A2KV [{arm:15s}]    : done={sc["done"]}/{sc["total"]} | score={sc["score"]:6.2f} '
                f'| payload={pp:.4f}->{ep:.4f} | live={el:5.1f}%',
                flush=True,
            )
    (HERE / 'FLASHLOOP_PROTOCOL_A_SUMMARY.json').write_text(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
