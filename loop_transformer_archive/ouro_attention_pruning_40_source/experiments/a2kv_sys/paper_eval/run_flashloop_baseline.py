"""Multi-GPU runner for frozen upstream FlashLoopEngine (triton_row) across MBPP+, LongBench, RULER-16K, RULER-32K.

Reuses frozen GSM8K (1319) + MATH500 (500) from independent-prototypes/flashloop_eval/results/formal/*.json.
Records exact per-item prefill & final logical payload fractions (exact `measure` + `logical_trace` contract)
so Head-A2KV Protocol A can match FlashLoop's per-request KV payload bytes 1-to-1!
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
from transformers import AutoTokenizer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from datasets import IP, MODEL_DIR, RESULTS_ROOT, load_dataset, score_dataset_records, score_mbpp_records_inplace

FLASHLOOP_UPSTREAM = IP / 'flashloop_eval/upstream'
sys.path.insert(0, str(FLASHLOOP_UPSTREAM))


def tensor_bytes(t):
    return t.numel() * t.element_size()


def measure(state, dense_per_token):
    payload = 0
    reserved = 0
    for layer in state.cache.layers:
        payload += sum(tensor_bytes(stream.payload) for stream in
                       (*layer._packed_keys, *layer._packed_values) if stream is not None)
        payload += sum(tensor_bytes(tensor) for tensor in
                       (*layer._tail_keys, *layer._tail_values,
                        *layer._absolute_keys, *layer._absolute_values) if tensor is not None)
        reserved += sum(tensor_bytes(tensor[:, :, layer.tail_tokens:, :])
                        for tensor in (*layer._tail_keys, *layer._tail_values))
    total = state.cache.storage_bytes
    assert 0 < payload <= total
    return dict(
        payload_bytes=payload - reserved,
        reserved_payload_bytes=reserved,
        metadata_bytes=total - payload,
        total_bytes=total,
        full_bytes=dense_per_token * state.next_position,
    )


@torch.inference_mode()
def run_worker(datasets_list: list[str], worker_id: int, num_workers: int):
    from flashloop import FlashLoopConfig, FlashLoopEngine

    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    engine = FlashLoopEngine.from_pretrained(
        str(MODEL_DIR), config=FlashLoopConfig(kv_reader_backend='triton_row')
    )
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True, local_files_only=True)
    cfg = engine.model.config
    dense_per_token = cfg.total_ut_steps * cfg.num_hidden_layers * 2 * cfg.num_key_value_heads * cfg.head_dim * 2
    eos = engine.model.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, list) else [eos])

    for ds in datasets_list:
        items = load_dataset(ds)
        my_items = [it for k, it in enumerate(items) if k % num_workers == worker_id]
        mdir = RESULTS_ROOT / ds / 'flashloop'
        mdir.mkdir(parents=True, exist_ok=True)
        done_local = 0
        for it in my_items:
            idx = it['idx']
            dst = mdir / f'{idx:04d}.json'
            if dst.exists():
                done_local += 1
                continue

            ids = it['context_ids']
            N = len(ids)
            max_gen = it['max_gen']
            until = it['until']
            t0 = time.perf_counter()
            engine.reset()
            logits = engine.prefill(torch.tensor([ids], device='cuda')).logits
            pre_m = measure(engine.state, dense_per_token)
            fin_m = pre_m
            generated = []
            for step in range(max_gen):
                next_token = logits.argmax(dim=-1, keepdim=True)
                tok_id = int(next_token.item())
                generated.append(tok_id)
                if tok_id in eos:
                    break
                if until:
                    txt = tokenizer.decode(generated, skip_special_tokens=False)
                    if any(u and u in txt for u in until):
                        break
                if step + 1 < max_gen:
                    logits = engine.decode(next_token).logits
                    fin_m = measure(engine.state, dense_per_token)

            text = tokenizer.decode(generated, skip_special_tokens=True)
            pre_frac = float(pre_m['payload_bytes']) / float(pre_m['full_bytes'])
            fin_frac = float(fin_m['payload_bytes']) / float(fin_m['full_bytes'])
            rec = dict(
                idx=idx, doc_id=it['doc_id'], task=it['task'], subtask=it['subtask'],
                method='flashloop', prompt_tokens=N, gen_tokens=len(generated), text=text,
                prefill_measure=pre_m, final_measure=fin_m,
                flash_pre_br=round(pre_frac, 6), flash_fin_br=round(fin_frac, 6),
                seconds=round(time.perf_counter() - t0, 3),
            )
            tmp = dst.with_suffix('.tmp')
            tmp.write_text(json.dumps(rec, ensure_ascii=False))
            tmp.replace(dst)
            engine.reset()
            if N >= 4096:
                gc.collect()
                torch.cuda.empty_cache()
            done_local += 1
            if done_local % 10 == 0 or done_local == len(my_items) or N >= 4096:
                print(
                    f'  [W{worker_id}] flashloop {ds} {done_local}/{len(my_items)} '
                    f'(N={N}, pre={pre_frac:.3f}, fin={fin_frac:.3f}, {rec["seconds"]:.1f}s)',
                    flush=True,
                )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--datasets', type=str, default='mbpp_plus,longbench,ruler16k,ruler32k')
    ap.add_argument('--gpus', type=str, default='0,1,2,3,4,5,6,7')
    ap.add_argument('--worker', type=int, default=-1)
    ap.add_argument('--workers', type=int, default=8)
    args = ap.parse_args()

    ds_list = [x.strip() for x in args.datasets.split(',') if x.strip()]
    if args.worker >= 0:
        run_worker(ds_list, args.worker, args.workers)
        return

    gpu_list = [g.strip() for g in args.gpus.split(',') if g.strip()]
    n_workers = len(gpu_list)
    t0 = time.perf_counter()
    procs = []
    for w, gid in enumerate(gpu_list):
        env = os.environ.copy()
        env['CUDA_VISIBLE_DEVICES'] = gid
        env['PYTHONPATH'] = str(FLASHLOOP_UPSTREAM) + (':' + env['PYTHONPATH'] if env.get('PYTHONPATH') else '')
        procs.append(subprocess.Popen(
            [sys.executable, __file__, '--datasets', args.datasets,
             '--worker', str(w), '--workers', str(n_workers)],
            env=env,
        ))
    codes = [p.wait() for p in procs]
    if any(codes):
        raise RuntimeError(f'FlashLoop worker failed: {codes}')

    elapsed = time.perf_counter() - t0
    print(f'\n=== FlashLoop Baseline Done ({elapsed:.1f}s) ===', flush=True)
    for ds in ds_list:
        items = load_dataset(ds)
        mdir = RESULTS_ROOT / ds / 'flashloop'
        if ds == 'mbpp_plus':
            score_mbpp_records_inplace(mdir, items, workers=16)
        recs = {int(p.stem): json.loads(p.read_text()) for p in sorted(mdir.glob('*.json'))}
        sc = score_dataset_records(ds, items, recs)
        avg_pre = sum(r['flash_pre_br'] for r in recs.values()) / max(1, len(recs))
        avg_fin = sum(r['flash_fin_br'] for r in recs.values()) / max(1, len(recs))
        print(
            f'  {ds:10s} | flashloop    | done={sc["done"]}/{sc["total"]} | '
            f'score={sc["score"]:6.2f} | pre={avg_pre:.4f} fin={avg_fin:.4f}',
            flush=True,
        )


if __name__ == '__main__':
    main()
