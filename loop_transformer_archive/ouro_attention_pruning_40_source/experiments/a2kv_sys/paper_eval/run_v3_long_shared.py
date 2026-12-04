"""Single-Pass Shared-Prefill Long-Context Production Runner for Head-A2KV v3 (50%, 75%, Protocol A).
Extracts each 16K/32K pinned prefill ONCE and evaluates all three official v3 long-context arms
(`head_a2kv_v3_50`, `head_a2kv_v3hc_75`, `fl_v3_champ`) cleanly with HeadA2KVv3Engine across 8 A100 GPUs.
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
from datasets import MODEL_DIR, RESULTS_ROOT, load_dataset, score_dataset_records
from run_head_a2kv_flashloop_matched import build_flash_endpoints_map

ARMS = ('head_a2kv_v3_50', 'head_a2kv_v3hc_75', 'fl_v3_champ')


@torch.inference_mode()
def run_worker(ds_list: list[str], worker_id: int, num_workers: int, omp_threads: int):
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

    for ds in ds_list:
        items = load_dataset(ds)
        ep_map = build_flash_endpoints_map(ds, items)
        my_items = [it for k, it in enumerate(items) if k % num_workers == worker_id]
        for arm in ARMS + ('head_a2kv_v3_75',):
            (RESULTS_ROOT / ds / arm).mkdir(parents=True, exist_ok=True)

        done_local = 0
        t_ds = time.perf_counter()
        for it in my_items:
            idx = it['idx']
            missing = [a for a in ARMS if not (RESULTS_ROOT / ds / a / f'{idx:04d}.json').exists()]
            if not missing:
                done_local += 1
                continue

            ids = torch.tensor([it['context_ids']], device='cuda')
            N = ids.shape[1]
            max_gen = it['max_gen']
            until = it['until']
            fl_pre, fl_fin = ep_map[idx]

            t0 = time.perf_counter()
            shared = extract_shared_head_v2_prefill(packed, ids, obs_window=64, omp_threads=omp_threads)

            for arm in missing:
                if arm == 'head_a2kv_v3_50':
                    pre_br, dec_br, tau = 0.50, 0.50, 0.99
                elif arm == 'head_a2kv_v3hc_75':
                    pre_br, dec_br, tau = 0.25, 0.25, 0.99
                else:
                    pre_br, dec_br = fl_pre, fl_fin
                    tau = 0.95 if fl_fin < 0.22 else 0.99

                t_a = time.perf_counter()
                eng = HeadA2KVv3Engine(
                    packed, batch_size=1, max_len=N + max_gen + 4,
                    budget_ratio=dec_br, prefill_budget_ratio=pre_br,
                    evict_mode='tau', adaptive_tau=tau,
                    l0_dual=False, l0_noev=False, paired_kv=False, vnest_kv=False, v_cent123_k1=False,
                    anchor_mode='kv_ha23', use_loop_w=False, k_scale=1.0, metric_nearest=True,
                    recent_frac=0.05, recent_min=64, sink_tokens=4,
                    a2_weight='mass_peak', a2_peak_beta=0.50, obs_window=64, peak_pool_k=15,
                    compress_interval=32, stats_stride=4, omp_threads=omp_threads,
                )
                lg = eng.load_from_shared_prefill(shared)
                pre_pld = eng.resident_kv_bytes() / float(FULL_BYTES_PER_TOK * N)
                pre_lv = eng.avg_live_frac()
                tok = lg[:, -1].argmax(-1, keepdim=True)
                gen = []
                use_graph = (max_gen > 128)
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
                    method=arm, mode='long', prompt_tokens=N, gen_tokens=len(gen), text=text,
                    actual_pre_payload=round(pre_pld, 5), actual_end_payload=round(end_pld, 5),
                    prefill_live_pct=round(100.0 * pre_lv, 2), end_live_pct=round(100.0 * end_lv, 2),
                    seconds=round(time.perf_counter() - t_a, 3),
                )
                if arm == 'fl_v3_champ':
                    rec['flash_pre_br'] = round(fl_pre, 5)
                    rec['flash_fin_br'] = round(fl_fin, 5)
                dst = RESULTS_ROOT / ds / arm / f'{idx:04d}.json'
                tmp = dst.with_suffix('.tmp')
                tmp.write_text(json.dumps(rec, ensure_ascii=False))
                tmp.replace(dst)

                # Mirror identical long-context 75% config into head_a2kv_v3_75 as well
                if arm == 'head_a2kv_v3hc_75':
                    rec2 = dict(rec, method='head_a2kv_v3_75')
                    dst2 = RESULTS_ROOT / ds / 'head_a2kv_v3_75' / f'{idx:04d}.json'
                    tmp2 = dst2.with_suffix('.tmp')
                    tmp2.write_text(json.dumps(rec2, ensure_ascii=False))
                    tmp2.replace(dst2)

                eng.close()
                del eng
                if N >= 4096:
                    torch.cuda.empty_cache()

            del shared
            if N >= 4096:
                gc.collect()
                torch.cuda.empty_cache()
            done_local += 1
            if worker_id == 0 or done_local == len(my_items):
                print(
                    f'  [W{worker_id}] v3_long {ds} {done_local}/{len(my_items)} '
                    f'(N={N}, {time.perf_counter()-t0:.1f}s, elapsed={time.perf_counter()-t_ds:.0f}s)',
                    flush=True,
                )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--datasets', type=str, default='ruler16k,longbench,ruler32k')
    ap.add_argument('--gpus', type=str, default='0,1,2,3,4,5,6,7')
    ap.add_argument('--omp_threads', type=int, default=8)
    ap.add_argument('--worker', type=int, default=-1)
    ap.add_argument('--workers', type=int, default=8)
    args = ap.parse_args()

    ds_list = [x.strip() for x in args.datasets.split(',') if x.strip()]
    if args.worker >= 0:
        run_worker(ds_list, args.worker, args.workers, args.omp_threads)
        return

    gpu_list = [g.strip() for g in args.gpus.split(',') if g.strip()]
    n_workers = len(gpu_list)
    t0 = time.perf_counter()
    procs = []
    for w, gid in enumerate(gpu_list):
        env = os.environ.copy()
        env['CUDA_VISIBLE_DEVICES'] = gid
        procs.append(subprocess.Popen(
            [sys.executable, __file__,
             '--datasets', args.datasets, '--omp_threads', str(args.omp_threads),
             '--worker', str(w), '--workers', str(n_workers)],
            env=env,
        ))
    codes = [p.wait() for p in procs]
    if any(codes):
        raise RuntimeError(f'Long shared worker failed: {codes}')

    print(f'\n=== Head-A2KV v3 Long Shared Done ({time.perf_counter()-t0:.1f}s) ===', flush=True)
    for ds in ds_list:
        items = load_dataset(ds)
        for arm in ARMS:
            mdir = RESULTS_ROOT / ds / arm
            recs = {int(p.stem): json.loads(p.read_text()) for p in sorted(mdir.glob('*.json'))}
            sc = score_dataset_records(ds, items, recs)
            ep = sum(r['actual_end_payload'] for r in recs.values()) / max(1, len(recs))
            el = sum(r['end_live_pct'] for r in recs.values()) / max(1, len(recs))
            print(f'  {ds:10s} | {arm:18s} | done={sc["done"]}/{sc["total"]} | score={sc["score"]:6.2f} | pld={ep:.4f} | live={el:5.1f}%', flush=True)


if __name__ == '__main__':
    main()
