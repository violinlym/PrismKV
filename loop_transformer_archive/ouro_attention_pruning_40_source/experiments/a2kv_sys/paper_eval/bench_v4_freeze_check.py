"""Fast 8-GPU Post-Bugfix Freeze Check for Unified Zero-Branch Head-A2KV v4.

Verifies the 2 final post-fix candidates (decode shift-invariance fix + causal loop depth gamma + balanced eviction)
across GSM8K (128), RULER-16K (65), LongBench (64), and MATH-500 (80) before freezing for full 5-model production.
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
from bench_unified_v4_multi import load_ref_scores, pick_items
from datasets import MODEL_DIR, score_dataset_records

CANDIDATES = {
    'V4F_K45_C8_G45': dict(
        k_weight_mode='mass', k_scale_mode='qproj', k_scale=4.5,
        k_centroid=False, v_centroid=True, allow_evict=True,
        evict_c=0.25, evict_c2=8.0, peak_beta=0.35, loop_depth_gamma=0.45, peak_pool_k=15,
    ),
    'V4F_K35_C12_G45': dict(
        k_weight_mode='mass', k_scale_mode='qproj', k_scale=3.5,
        k_centroid=False, v_centroid=True, allow_evict=True,
        evict_c=0.40, evict_c2=12.0, peak_beta=0.35, loop_depth_gamma=0.45, peak_pool_k=15,
    ),
}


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
    max_cap_s = max(len(it['context_ids']) + int(it['max_gen']) + 16 for it in items) if is_short else 0
    eng_s = HeadA2KVv4JointEngine(
        packed, max_len=max_cap_s, budget_ratio=0.50, slab_ratio_cap=1.0,
        compress_interval=32, stats_stride=1, omp_threads=4,
    ) if is_short else None

    out = []
    for it in my_items:
        ids = torch.tensor([it['context_ids']], device='cuda', dtype=torch.long)
        N, mg, until = ids.shape[1], int(it['max_gen']), list(it.get('until', []))
        sh = extract_shared_v4j_prefill(packed, ids, obs_window=512, omp_threads=4)
        eng = eng_s if is_short else HeadA2KVv4JointEngine(
            packed, max_len=N + mg + 16, budget_ratio=0.50, slab_ratio_cap=0.55,
            compress_interval=32, stats_stride=1, omp_threads=6,
        )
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
                    if tid in eos:
                        break
                    if until and any(u and u in tok.decode(gen, skip_special_tokens=False) for u in until):
                        break
                    if step + 1 < mg:
                        lg = eng.decode_step(tk, use_graph=use_g)
                        tk = lg[:, -1].argmax(-1, keepdim=True)
                eng.flush_pending()
                st['end_pld'] = round(eng.resident_kv_bytes() / float(FULL_BYTES_PER_TOK * max(1, eng.n)), 4)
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
    ap.add_argument('--datasets', type=str, default='gsm8k,ruler16k,longbench,math500')
    ap.add_argument('--gpus', type=str, default='0,1,2,3,4,5,6,7')
    ap.add_argument('--wpg_short', type=int, default=3)
    ap.add_argument('--wpg_long', type=int, default=2)
    ap.add_argument('--ds', type=str, default='')
    ap.add_argument('--worker', type=int, default=-1)
    ap.add_argument('--workers', type=int, default=1)
    ap.add_argument('--shard_dir', type=str, default=str(HERE / '_v4f_shards'))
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
                [sys.executable, __file__, '--ds', ds, '--worker', str(w), '--workers', str(len(wgpus)), '--shard_dir', str(sdir)],
                env=env,
            ))
        codes = [p.wait() for p in procs]
        if any(codes):
            raise RuntimeError(f'V4F check {ds} failed: {codes}')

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

        print(f'\n=== V4F FREEZE CHECK: {ds.upper()} (n={len(items)}, {time.perf_counter()-t_ds:.1f}s) ===', flush=True)
        print('  REFS: ' + ' | '.join(f'{k}={v:.2f}' for k, v in refs.items()), flush=True)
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
            summary[ds]['cands'][cn] = dict(
                s50=round(s50, 2), k_pct_50=round(kp50, 1), live50=round(lv50, 1), pld50=round(p50, 4),
                s75=round(s75, 2), k_pct_75=round(kp75, 1), live75=round(lv75, 1), pld75=round(p75, 4),
            )
            print(
                f'  {cn:16s} | 50%={s50:6.2f} (K={kp50:4.1f}%:V={100-kp50:4.1f}%, live={lv50:4.1f}%, pld={p50:.4f}) '
                f'| 75%={s75:6.2f} (K={kp75:4.1f}%:V={100-kp75:4.1f}%, live={lv75:4.1f}%, pld={p75:.4f})',
                flush=True,
            )
    (HERE / 'UNIFIED_V4F_CHECK_8GPU.json').write_text(json.dumps(summary, indent=2) + '\n')


if __name__ == '__main__':
    main()
