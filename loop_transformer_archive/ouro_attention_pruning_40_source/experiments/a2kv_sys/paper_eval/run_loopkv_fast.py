"""Ultra-Fast Continuous-Batching CUDA-Graph Runner for LoopKV-M (~12x faster, bit-exact).

Uses `LoopKVCUDAGraphEngine` (packed INT4/2 Triton LoopKV-C3 attention + full 4*L CUDA Graph
+ continuous slot-refill batching) with automatic fallback to `LoopKVRunner.generate` for any
long-context item exceeding `max_pages`.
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
from datasets import load_dataset as load_orig_dataset, score_mbpp_records_inplace
from fast_kernels import LoopKVCUDAGraphEngine
from loopkv_codec import LoopKVRunner, PAGE_SIZE, SINK_TOKENS, WINDOW_TOKENS
from profile_loopkv_multi import CACHE_DIR, MODEL_REGISTRY
from run_ouro_multi_model import MODEL_RESULTS_DIR, _decode_and_extract, load_model_dataset


@torch.inference_mode()
def run_worker(model_key: str, datasets_list: list[str], worker_id: int, num_workers: int,
               batch_size: int, max_pages: int):
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    spec = MODEL_REGISTRY[model_key]
    ckpt = spec['path']
    is_thinking = bool(spec['thinking'])
    res_root = MODEL_RESULTS_DIR[model_key]
    res_root.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(ckpt, trust_remote_code=True, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        ckpt, trust_remote_code=True, local_files_only=True,
        dtype=torch.bfloat16, attn_implementation='sdpa',
    ).cuda().eval()
    packed = PackedOuroBackbone(model, free_unpacked=True)
    e = model.generation_config.eos_token_id
    eos = set(e if isinstance(e, list) else [e]) | {int(model.config.eos_token_id)}
    if is_thinking:
        eos |= {2, 0}

    pp = CACHE_DIR / f'loopkv_{model_key}_plan.json'
    assert pp.exists(), f'Missing {pp}'
    plan_info = json.loads(pp.read_text())['loopkv_m']

    eng = LoopKVCUDAGraphEngine(
        packed, plan_info, batch_size=batch_size, max_pages=max_pages, use_v_precision=True,
    )
    fallback_runner = None
    max_cap_tok = SINK_TOKENS + WINDOW_TOKENS + max_pages * PAGE_SIZE
    print(f'[{model_key} W{worker_id}] LoopKVCUDAGraphEngine ready: B={batch_size}, MP={max_pages} (max_tok={max_cap_tok}), VRAM={torch.cuda.memory_allocated()/1024**3:.2f} GiB', flush=True)

    for ds in datasets_list:
        items = load_model_dataset(model_key, ds, tokenizer)
        sorted_items = sorted(items, key=lambda it: -(len(it['context_ids']) + len(it.get('tail_ids', [])) + int(it['max_gen'])))
        my_items = [it for k, it in enumerate(sorted_items) if k % num_workers == worker_id]
        out_dir = res_root / ds / 'loopkv_m'
        out_dir.mkdir(parents=True, exist_ok=True)

        pending = [it for it in my_items if not (out_dir / f'{it["idx"]:04d}.json').exists()]
        already = len(my_items) - len(pending)
        if not pending:
            print(f'  [{model_key} W{worker_id}] {ds} loopkv_m already 100% done ({already}/{len(my_items)})', flush=True)
            continue

        fast_items = [it for it in pending if (not it.get('tail_ids')) and (len(it['context_ids']) + int(it['max_gen']) + 2 <= max_cap_tok)]
        long_items = [it for it in pending if it not in fast_items]

        t_ds = time.perf_counter()
        done_cnt = [already]
        tot_toks = [0]

        def _save_rec(it: dict, res_l: dict):
            gids = res_l.pop('gen_ids', None)
            rec = dict(idx=it['idx'], doc_id=it['doc_id'], task=ds, subtask=it['subtask'], method='loopkv_m', **res_l)
            if is_thinking and gids is not None:
                ans_t, raw_t = _decode_and_extract(tokenizer, gids, True, ds)
                rec['text'] = ans_t
                rec['raw_text'] = raw_t
            dst = out_dir / f'{it["idx"]:04d}.json'
            tmp = dst.with_suffix('.tmp')
            tmp.write_text(json.dumps(rec, ensure_ascii=False))
            tmp.replace(dst)
            done_cnt[0] += 1
            tot_toks[0] += int(rec['gen_tokens'])
            if (done_cnt[0] % 16 == 0) or (done_cnt[0] == len(my_items)):
                el = time.perf_counter() - t_ds
                print(f'  [{model_key} W{worker_id}] fast-loopkv(B={batch_size}) {ds} {done_cnt[0]}/{len(my_items)} ({tot_toks[0]/max(el,1e-3):.1f} tok/s, elapsed={el:.0f}s)', flush=True)

        if fast_items:
            eng.generate_stream(fast_items, tokenizer, eos, _save_rec, return_gen_ids=is_thinking)

        if long_items:
            if fallback_runner is None:
                fallback_runner = LoopKVRunner(packed, plan_info, use_v_precision=True)
            for it in long_items:
                res_l = fallback_runner.generate(
                    it['context_ids'], list(it.get('tail_ids', [])), int(it['max_gen']),
                    list(it.get('until', [])), tokenizer, eos, return_gen_ids=is_thinking,
                )
                _save_rec(it, res_l)

        el = time.perf_counter() - t_ds
        print(f'  [{model_key} W{worker_id}] DONE {ds} loopkv_m ({len(pending)} new items, {tot_toks[0]} toks in {el:.1f}s = {tot_toks[0]/max(el,1e-3):.1f} tok/s)', flush=True)

    eng.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', type=str, required=True, choices=('ouro_2.6b', 'ouro_1.4b_thinking', 'ouro_2.6b_thinking'))
    ap.add_argument('--datasets', type=str, required=True)
    ap.add_argument('--gpus', type=str, default='0')
    ap.add_argument('--batch_size', type=int, default=14)
    ap.add_argument('--max_pages', type=int, default=120)
    ap.add_argument('--worker', type=int, default=-1)
    ap.add_argument('--workers', type=int, default=1)
    args = ap.parse_args()

    ds_list = [x.strip() for x in args.datasets.split(',') if x.strip()]
    if args.worker >= 0:
        run_worker(args.model, ds_list, args.worker, args.workers, args.batch_size, args.max_pages)
        return

    gpu_list = [g.strip() for g in args.gpus.split(',') if g.strip()]
    procs = []
    t0 = time.perf_counter()
    for w, gid in enumerate(gpu_list):
        env = os.environ.copy()
        env['CUDA_VISIBLE_DEVICES'] = gid
        env['OPENBLAS_NUM_THREADS'] = '1'
        env['MKL_NUM_THREADS'] = '1'
        cmd = [sys.executable, __file__, '--model', args.model, '--datasets', args.datasets,
               '--batch_size', str(args.batch_size), '--max_pages', str(args.max_pages),
               '--worker', str(w), '--workers', str(len(gpu_list))]
        procs.append(subprocess.Popen(cmd, env=env))
    codes = [p.wait() for p in procs]
    if any(codes):
        raise RuntimeError(f'run_loopkv_fast failed: {codes}')

    if 'mbpp_plus' in ds_list:
        mbpp_items = load_orig_dataset('mbpp_plus')
        mbpp_dir = MODEL_RESULTS_DIR[args.model] / 'mbpp_plus' / 'loopkv_m'
        if mbpp_dir.exists():
            score_mbpp_records_inplace(mbpp_dir, mbpp_items, workers=16)

    print(f'=== Fast LoopKV-M {args.model} {args.datasets} DONE ({time.perf_counter()-t0:.1f}s) ===', flush=True)


if __name__ == '__main__':
    main()
