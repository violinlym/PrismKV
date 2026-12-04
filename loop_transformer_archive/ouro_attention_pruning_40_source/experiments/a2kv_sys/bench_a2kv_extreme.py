"""Step 4 Ultimate A2KV Extreme Benchmark on A100-40GB.

Measures:
  1. Single-request (B=1) Memory Reduction & Speedup across N in {311, 4096, 8192, 16384}
  2. Multi-request Fixed-40GB Max Serving Throughput across N in {4096, 8192, 16384}
Comparing:
  - Full_KV_Fast_Graph (PackedOuroBackbone + Triton + CUDA Graph — strongest BF16 ceiling!)
  - A2KV50_BF16_Async, A2KV75_BF16_Async (Pure BF16)
  - A2KV50_K8V4_Async, A2KV75_K8V4_Async (Dual-Axis Asymmetric: K=INT8, V=INT4)
  - A2KV50_K4V4_Async, A2KV75_K4V4_Async (Ultra-Compact INT4)
"""
import argparse
import csv
import gc
import json
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

from a2kv_backbone import PackedOuroBackbone
from a2kv_extreme_engine import A2KVExtremeEngine, FullKVOuroFastEngine

HERE = Path(__file__).resolve().parent
ROOT = Path('/home/manager/A_liyanmin/Project/Loop transformer')
MODEL = ROOT / 'independent-prototypes/model'
EXP50 = ROOT / 'ouro_attention_pruning_40_source/experiments/anchor_route50_payload_full'
RESULTS = HERE / 'results'
RESULTS.mkdir(parents=True, exist_ok=True)


def stamp():
    torch.cuda.synchronize()
    return time.perf_counter()


def cleanup():
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()


def make_prompt(base_ids: torch.Tensor, N: int, B: int) -> torch.Tensor:
    one = base_ids[:, :N] if N <= base_ids.shape[1] else base_ids.repeat(1, (N // base_ids.shape[1]) + 1)[:, :N]
    return one.repeat(B, 1).contiguous()


@torch.inference_mode()
def bench_full(packed, ids, decode_steps):
    B, N = ids.shape
    cleanup()
    t0 = stamp()
    eng = FullKVOuroFastEngine(packed, batch_size=B, max_len=N + decode_steps + 2)
    lg = eng.prefill(ids)
    tok = lg[:, -1].argmax(-1, keepdim=True)
    eng.capture_decode_graph()
    t1 = stamp()
    for _ in range(decode_steps):
        lg = eng.decode_step(tok)
        tok = lg[:, -1].argmax(-1, keepdim=True)
    t2 = stamp()
    dec_s = t2 - t1
    res = dict(
        status='OK', prefill_ms=(t1 - t0) * 1e3,
        tpot_ms=dec_s * 1e3 / decode_steps,
        throughput_tok_s=(B * decode_steps) / dec_s,
        kv_mb=eng.kv_bytes() / 1e6, meta_mb=0.0,
        peak_mb=torch.cuda.max_memory_allocated() / 1e6,
    )
    eng.close(); del eng; cleanup()
    return res


@torch.inference_mode()
def bench_a2kv(packed, ids, decode_steps, br, tau, prec):
    B, N = ids.shape
    cleanup()
    t0 = stamp()
    eng = A2KVExtremeEngine(
        packed, batch_size=B, max_len=N + decode_steps + 2,
        budget_ratio=br, adaptive_tau=tau, precision=prec,
        compress_interval=32, async_compress=True, stats_stride=4,
    )
    lg = eng.prefill(ids)
    tok = lg[:, -1].argmax(-1, keepdim=True)
    eng.capture_decode_graph()
    t1 = stamp()
    for _ in range(decode_steps):
        lg = eng.decode_step(tok)
        tok = lg[:, -1].argmax(-1, keepdim=True)
    # Wait for any trailing background compression so accounting is honest
    eng._apply_bg_compression_if_ready(wait=True)
    t2 = stamp()
    dec_s = t2 - t1
    res = dict(
        status='OK', prefill_ms=(t1 - t0) * 1e3,
        tpot_ms=dec_s * 1e3 / decode_steps,
        throughput_tok_s=(B * decode_steps) / dec_s,
        kv_mb=eng.resident_kv_bytes() / 1e6,
        meta_mb=eng.gpu_metadata_bytes() / 1e6,
        peak_mb=torch.cuda.max_memory_allocated() / 1e6,
    )
    eng.close(); del eng; cleanup()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', choices=('b1', 'serving'), required=True)
    ap.add_argument('--ctx', type=int, default=4096)
    args = ap.parse_args()

    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, trust_remote_code=True, local_files_only=True,
        dtype=torch.bfloat16, attn_implementation='sdpa'
    ).cuda().eval()
    packed = PackedOuroBackbone(model)

    docs = json.loads((EXP50 / 'manifest2197.json').read_text())
    gsm = next(d for d in docs if d['task'] == 'gsm8k' and 300 <= len(d['context_ids']) <= 360)
    base = torch.tensor([gsm['context_ids']], device='cuda')

    # Warmup
    _ = bench_full(packed, base, 4)
    _ = bench_a2kv(packed, base, 4, 0.50, None, 'k8v4')
    _ = bench_a2kv(packed, base, 4, 0.50, None, 'k4v4')

    DECODE_STEPS = 64
    fields = ['context_len', 'batch', 'decode_steps', 'method', 'status',
              'prefill_ms', 'tpot_ms', 'throughput_tok_s', 'kv_mb', 'meta_mb', 'peak_mb']

    if args.stage == 'b1':
        rows = []
        arms = [
            ('Full_KV_Fast',  None, None, None),
            ('A2KV50_BF16',   0.50, None, 'bf16'),
            ('A2KV75_BF16',   0.25, 0.95, 'bf16'),
            ('A2KV50_K8V4',   0.50, None, 'k8v4'),
            ('A2KV50_K4V4',   0.50, None, 'k4v4'),
            ('A2KV75_K8V4',   0.25, 0.95, 'k8v4'),
            ('A2KV75_K4V4',   0.25, 0.95, 'k4v4'),
        ]
        print('=== EXTREME EXP A: SINGLE-REQUEST (B=1) MEMORY & SPEED ===', flush=True)
        for N in [311, 4096, 8192, 16384]:
            ids = make_prompt(base, N, 1)
            print(f'\n--- N={N}, B=1 ---', flush=True)
            for name, br, tau, prec in arms:
                r = bench_full(packed, ids, DECODE_STEPS) if br is None else bench_a2kv(packed, ids, DECODE_STEPS, br, tau, prec)
                print(f"  {name:14s} | decode={r['tpot_ms']:5.2f}ms/tok ({r['throughput_tok_s']:6.2f} tok/s) | "
                      f"kv={r['kv_mb']:7.1f}MB meta={r['meta_mb']:5.1f}MB peak={r['peak_mb']:7.1f}MB", flush=True)
                rows.append(dict(context_len=N, batch=1, decode_steps=DECODE_STEPS, method=name, **r))
        with (RESULTS / 'extreme_b1.csv').open('w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)
        return

    # Serving sweep for a single context length (run 4K/8K/16K in parallel on GPUs 0/1/2!)
    N = args.ctx
    sweep_map = {
        4096: [
            ('Full_KV_Fast', None, None, None, [1, 4, 8, 10, 11]),
            ('A2KV50_BF16',  0.50, None, 'bf16', [8, 16, 18, 20]),
            ('A2KV75_BF16',  0.25, 0.95, 'bf16', [16, 32, 36, 40]),
            ('A2KV50_K8V4',  0.50, None, 'k8v4', [8, 16, 24, 32, 40, 44, 48]),
            ('A2KV50_K4V4',  0.50, None, 'k4v4', [16, 32, 48, 56, 64, 72]),
            ('A2KV75_K8V4',  0.25, 0.95, 'k8v4', [16, 32, 48, 64, 72, 80]),
            ('A2KV75_K4V4',  0.25, 0.95, 'k4v4', [32, 64, 80, 96, 112]),
        ],
        8192: [
            ('Full_KV_Fast', None, None, None, [1, 2, 4, 5]),
            ('A2KV50_BF16',  0.50, None, 'bf16', [4, 8, 9, 10]),
            ('A2KV75_BF16',  0.25, 0.95, 'bf16', [8, 16, 18, 20]),
            ('A2KV50_K8V4',  0.50, None, 'k8v4', [4, 8, 16, 20, 22, 24]),
            ('A2KV50_K4V4',  0.50, None, 'k4v4', [8, 16, 24, 28, 32, 36]),
            ('A2KV75_K8V4',  0.25, 0.95, 'k8v4', [8, 16, 24, 32, 36, 40]),
            ('A2KV75_K4V4',  0.25, 0.95, 'k4v4', [16, 32, 40, 48, 56]),
        ],
        16384: [
            ('Full_KV_Fast', None, None, None, [1, 2]),
            ('A2KV50_BF16',  0.50, None, 'bf16', [2, 4, 5]),
            ('A2KV75_BF16',  0.25, 0.95, 'bf16', [4, 8, 9]),
            ('A2KV50_K8V4',  0.50, None, 'k8v4', [2, 4, 8, 10, 11, 12]),
            ('A2KV50_K4V4',  0.50, None, 'k4v4', [4, 8, 12, 14, 16, 18]),
            ('A2KV75_K8V4',  0.25, 0.95, 'k8v4', [4, 8, 12, 16, 18, 20]),
            ('A2KV75_K4V4',  0.25, 0.95, 'k4v4', [8, 16, 20, 24, 28, 32]),
        ],
    }

    rows = []
    print(f'=== EXTREME EXP B: 40GB SERVING SWEEP N={N} ===', flush=True)
    for name, br, tau, prec, batches in sweep_map[N]:
        for B in batches:
            ids = make_prompt(base, N, B)
            try:
                r = bench_full(packed, ids, DECODE_STEPS) if br is None else bench_a2kv(packed, ids, DECODE_STEPS, br, tau, prec)
                print(f"  {name:14s} B={B:3d} | TPOT={r['tpot_ms']:6.2f}ms | THRU={r['throughput_tok_s']:7.1f} tok/s | "
                      f"kv={r['kv_mb']/1e3:5.2f}GB peak={r['peak_mb']/1e3:5.2f}GB", flush=True)
                rows.append(dict(context_len=N, batch=B, decode_steps=DECODE_STEPS, method=name, **r))
            except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
                cleanup()
                print(f"  {name:14s} B={B:3d} | OOM ({str(e)[:55]})", flush=True)
                break
    with (RESULTS / f'extreme_serving_{N}.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)


if __name__ == '__main__':
    main()
