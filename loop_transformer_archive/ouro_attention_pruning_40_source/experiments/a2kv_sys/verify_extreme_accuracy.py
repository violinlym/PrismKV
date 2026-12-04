"""Step 3 Multi-GPU Accuracy Gate: Verify Full KV vs A2KV (BF16, K8V4, K4V4) on GSM8K + MATH500."""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from a2kv_backbone import PackedOuroBackbone
from a2kv_extreme_engine import A2KVExtremeEngine, FullKVOuroFastEngine

HERE = Path(__file__).resolve().parent
ROOT = Path('/home/manager/A_liyanmin/Project/Loop transformer')
MODEL = ROOT / 'independent-prototypes/model'
EXP50 = ROOT / 'ouro_attention_pruning_40_source/experiments/anchor_route50_payload_full'
sys.path.insert(0, str(ROOT / 'ouro_attention_pruning_40_source/experiments/adaptive_a1_tau90_full'))
from score_full import correct

ARMS = [
    ('Full_BF16',    'full',   1.00, None, 'bf16'),
    ('A2KV50_BF16',  'a2kv',   0.50, None, 'bf16'),
    ('A2KV50_K8V4',  'a2kv',   0.50, None, 'k8v4'),
    ('A2KV50_K4V4',  'a2kv',   0.50, None, 'k4v4'),
    ('A2KV75_K8V4',  'a2kv',   0.25, 0.95, 'k8v4'),
    ('A2KV75_K4V4',  'a2kv',   0.25, 0.95, 'k4v4'),
]


@torch.inference_mode()
def run_worker(worker_id: int, num_workers: int, n_gsm: int, n_math: int):
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, trust_remote_code=True, local_files_only=True,
        dtype=torch.bfloat16, attn_implementation='sdpa'
    ).cuda().eval()
    packed = PackedOuroBackbone(model)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True, local_files_only=True)
    eos = model.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, list) else [eos])

    docs = json.loads((EXP50 / 'manifest2197.json').read_text())
    gsm_docs = [d for d in docs if d['task'] == 'gsm8k'][:n_gsm]
    math_docs = [d for d in docs if d['task'] == 'math500'][:n_math]
    all_items = gsm_docs + math_docs
    my_items = [d for i, d in enumerate(all_items) if i % num_workers == worker_id]

    out_records = []
    for doc in my_items:
        ids = torch.tensor([doc['context_ids']], device='cuda')
        max_gen = doc['generation_kwargs']['max_gen_toks']
        until = doc['generation_kwargs']['until']
        row = dict(task=doc['task'], doc_id=doc['doc_id'], results={})

        for name, kind, br, tau, prec in ARMS:
            # For MATH500 75%, keep tau=0.95 (or 0.97 — let's use 0.97 on math500 matching handoff!)
            use_tau = (0.97 if (tau is not None and doc['task'] == 'math500') else tau)
            if kind == 'full':
                eng = FullKVOuroFastEngine(packed, batch_size=1, max_len=ids.shape[1] + max_gen + 4)
            else:
                eng = A2KVExtremeEngine(
                    packed, batch_size=1, max_len=ids.shape[1] + max_gen + 4,
                    budget_ratio=br, adaptive_tau=use_tau, precision=prec,
                    compress_interval=32, async_compress=True, stats_stride=4,
                )
            lg = eng.prefill(ids)
            tok = lg[:, -1].argmax(-1, keepdim=True)
            gen = []
            for step in range(max_gen):
                tid = int(tok.item())
                gen.append(tid)
                if tid in eos:
                    break
                txt = tokenizer.decode(gen, skip_special_tokens=False)
                if any(u in txt for u in until):
                    break
                if step + 1 < max_gen:
                    lg = eng.decode_step(tok)
                    tok = lg[:, -1].argmax(-1, keepdim=True)
            text = tokenizer.decode(gen, skip_special_tokens=True)
            _, passed = correct(doc['task'], text, doc['gold'], doc)
            row['results'][name] = bool(passed)
            eng.close()
            del eng
        out_records.append(row)

    out_path = HERE / 'results' / f'acc_shard_{worker_id}.json'
    out_path.write_text(json.dumps(out_records))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--worker', type=int, default=-1)
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--n_gsm', type=int, default=64)
    p.add_argument('--n_math', type=int, default=48)
    args = p.parse_args()

    if args.worker >= 0:
        run_worker(args.worker, args.workers, args.n_gsm, args.n_math)
        return

    t0 = time.perf_counter()
    procs = []
    for w in range(args.workers):
        env = os.environ.copy()
        env['CUDA_VISIBLE_DEVICES'] = str(w)
        procs.append(subprocess.Popen(
            [sys.executable, __file__, '--worker', str(w), '--workers', str(args.workers),
             '--n_gsm', str(args.n_gsm), '--n_math', str(args.n_math)],
            env=env,
        ))
    codes = [pr.wait() for pr in procs]
    if any(codes):
        raise RuntimeError(f'Worker failed: {codes}')

    all_rows = []
    for w in range(args.workers):
        all_rows.extend(json.loads((HERE / 'results' / f'acc_shard_{w}.json').read_text()))

    elapsed = time.perf_counter() - t0
    print(f'\n=== Step 3 Accuracy Gate (8x A100, elapsed={elapsed:.1f}s) ===', flush=True)
    for task, total in [('gsm8k', args.n_gsm), ('math500', args.n_math)]:
        sub = [r for r in all_rows if r['task'] == task]
        print(f'\nTask: {task} (N={len(sub)})', flush=True)
        for name, *_ in ARMS:
            c = sum(int(r['results'][name]) for r in sub)
            print(f'  {name:14s}: {c:3d}/{len(sub)} ({100*c/len(sub):5.1f}%)', flush=True)


if __name__ == '__main__':
    main()
