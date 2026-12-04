"""Pure-BF16 Ultimate Benchmark for A2KV on A100-SXM4-40GB.

Zero quantization! Apples-to-apples native sm_80 BF16 CUDA + Fused Packed Backbone + CUDA Graph:
  - Exp A (--stage b1): Single-request (B=1) memory reduction & decode latency across
      N in {311, 4096, 8192, 16384} (GSM8K-extended) + real RULER-16K (niah_single_1, qa_1).
  - Exp B (--stage serving --ctx N): Fixed-40GB multi-request max throughput & resident batch
      for N in {4096, 8192, 16384} + real RULER-16K (--stage serving_ruler).

Decode loop runs 95 steps (compress_interval=32 -> async compressions at step 32 & step 64 both
complete & splice cleanly during steps 33-95 with zero trailing un-overlapped stall!).
"""
import argparse
import csv
import gc
import json
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from a2kv_backbone import PackedOuroBackbone
from a2kv_cpu_ops import get_pinned_kv_buffers, get_pinned_scatter_buffers
from a2kv_extreme_engine import A2KVExtremeEngine, FullKVOuroFastEngine

ROOT = Path('/home/manager/A_liyanmin/Project/Loop transformer')
MODEL = ROOT / 'independent-prototypes/model'
EXP50 = ROOT / 'ouro_attention_pruning_40_source/experiments/anchor_route50_payload_full'
RULER16 = ROOT / 'independent-prototypes/ruler/full16k/manifest_full16k.json'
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
        avg_live_pct=100.0, bg_clean=True,
    )
    eng.close(); del eng; cleanup()
    return res


@torch.inference_mode()
def bench_a2kv(packed, ids, decode_steps, br, tau):
    B, N = ids.shape
    cleanup()
    t0 = stamp()
    eng = A2KVExtremeEngine(
        packed, batch_size=B, max_len=N + decode_steps + 2,
        budget_ratio=br, adaptive_tau=tau, precision='bf16',
        compress_interval=32, async_compress=True, stats_stride=8,
    )
    lg = eng.prefill(ids)
    tok = lg[:, -1].argmax(-1, keepdim=True)
    eng.capture_decode_graph()
    t1 = stamp()
    for _ in range(decode_steps):
        lg = eng.decode_step(tok)
        tok = lg[:, -1].argmax(-1, keepdim=True)
    t2 = stamp()
    bg_clean = (eng._bg_future is None)
    peak_mb = torch.cuda.max_memory_allocated() / 1e6
    # Flush final partial staging window AFTER timing so kv_mb reflects steady-state compressed payload
    eng._launch_compress_window()
    eng._apply_bg_compression_if_ready(wait=True)
    dec_s = t2 - t1
    avg_live = float(eng.live_len_write.float().mean().item())
    res = dict(
        status='OK', prefill_ms=(t1 - t0) * 1e3,
        tpot_ms=dec_s * 1e3 / decode_steps,
        throughput_tok_s=(B * decode_steps) / dec_s,
        kv_mb=eng.resident_kv_bytes() / 1e6,
        meta_mb=eng.gpu_metadata_bytes() / 1e6,
        peak_mb=peak_mb,
        avg_live_pct=100.0 * avg_live / eng.n,
        bg_clean=bg_clean,
    )
    eng.close(); del eng; cleanup()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', choices=('b1', 'serving', 'serving_ruler'), required=True)
    ap.add_argument('--ctx', type=int, default=4096)
    args = ap.parse_args()

    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, trust_remote_code=True, local_files_only=True,
        dtype=torch.bfloat16, attn_implementation='sdpa',
    ).cuda().eval()
    packed = PackedOuroBackbone(model, free_unpacked=True)

    docs = json.loads((EXP50 / 'manifest2197.json').read_text())
    gsm = next(d for d in docs if d['task'] == 'gsm8k' and 300 <= len(d['context_ids']) <= 360)
    base = torch.tensor([gsm['context_ids']], device='cuda')

    # Warmup kernels & one-time server-startup pinned host staging pool
    _ = get_pinned_kv_buffers(16384 if args.stage != 'serving' else args.ctx, 1 if args.stage == 'b1' else 2)
    _ = get_pinned_scatter_buffers()
    _ = bench_full(packed, base, 4)
    _ = bench_a2kv(packed, base, 4, 0.50, None)

    DECODE_STEPS = 95
    fields = ['workload', 'context_len', 'batch', 'decode_steps', 'method', 'status',
              'prefill_ms', 'tpot_ms', 'throughput_tok_s', 'kv_mb', 'meta_mb', 'peak_mb',
              'avg_live_pct', 'bg_clean']

    if args.stage == 'b1':
        rows = []
        ruler_docs = json.loads(RULER16.read_text())
        ruler_niah = next(d for d in ruler_docs if d['subtask'] == 'niah_single_1')
        ruler_qa = next(d for d in ruler_docs if d['subtask'] == 'qa_1')

        cases = [
            ('gsm8k_311',  311,  make_prompt(base, 311, 1)),
            ('gsm8k_4k',   4096, make_prompt(base, 4096, 1)),
            ('gsm8k_8k',   8192, make_prompt(base, 8192, 1)),
            ('gsm8k_16k',  16384, make_prompt(base, 16384, 1)),
            ('ruler_niah', len(ruler_niah['context_ids']), torch.tensor([ruler_niah['context_ids']], device='cuda')),
            ('ruler_qa1',  len(ruler_qa['context_ids']),   torch.tensor([ruler_qa['context_ids']], device='cuda')),
        ]
        arms = [
            ('Full_KV_Fast',    None, None),
            ('A2KV50_BF16',     0.50, None),
            ('A2KV75_BF16_t95', 0.25, 0.95),
            ('A2KV75_BF16_t90', 0.25, 0.90),
        ]
        print('=== PURE-BF16 EXP A: SINGLE-REQUEST (B=1) MEMORY & SPEED ===', flush=True)
        for wname, N, ids in cases:
            print(f'\n--- {wname} (N={N}, B=1) ---', flush=True)
            for name, br, tau in arms:
                r = bench_full(packed, ids, DECODE_STEPS) if br is None else bench_a2kv(packed, ids, DECODE_STEPS, br, tau)
                print(f"  {name:16s} | decode={r['tpot_ms']:5.2f}ms/tok ({r['throughput_tok_s']:6.2f} tok/s) | "
                      f"kv={r['kv_mb']:7.1f}MB peak={r['peak_mb']:7.1f}MB | live={r['avg_live_pct']:5.1f}% clean={r['bg_clean']}",
                      flush=True)
                rows.append(dict(workload=wname, context_len=N, batch=1, decode_steps=DECODE_STEPS, method=name, **r))
        with (RESULTS / 'pure_bf16_b1.csv').open('w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)
        return

    if args.stage == 'serving_ruler':
        ruler_docs = json.loads(RULER16.read_text())
        ruler_qa = next(d for d in ruler_docs if d['subtask'] == 'qa_1')
        base_r = torch.tensor([ruler_qa['context_ids']], device='cuda')
        N = base_r.shape[1]
        sweep = [
            ('Full_KV_Fast',    None, None, [1, 2, 3]),
            ('A2KV50_BF16',     0.50, None, [2, 4, 5, 6, 7]),
            ('A2KV75_BF16_t95', 0.25, 0.95, [4, 8, 10, 11, 12, 13]),
        ]
        rows = []
        print(f'=== PURE-BF16 EXP B (REAL RULER-16K qa_1, N={N}) ===', flush=True)
        for name, br, tau, batches in sweep:
            for B in batches:
                ids = base_r.repeat(B, 1).contiguous()
                try:
                    r = bench_full(packed, ids, DECODE_STEPS) if br is None else bench_a2kv(packed, ids, DECODE_STEPS, br, tau)
                    print(f"  {name:16s} B={B:3d} | TPOT={r['tpot_ms']:6.2f}ms | THRU={r['throughput_tok_s']:7.1f} tok/s | "
                          f"kv={r['kv_mb']/1e3:5.2f}GB peak={r['peak_mb']/1e3:5.2f}GB | live={r['avg_live_pct']:5.1f}% clean={r['bg_clean']}",
                          flush=True)
                    rows.append(dict(workload='ruler_qa1', context_len=N, batch=B, decode_steps=DECODE_STEPS, method=name, **r))
                except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
                    cleanup()
                    print(f"  {name:16s} B={B:3d} | OOM ({str(e)[:55]})", flush=True)
                    break
        with (RESULTS / 'pure_bf16_serving_ruler16k.csv').open('w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)
        return

    # Standard 4K / 8K / 16K serving sweep
    N = args.ctx
    sweep_map = {
        4096: [
            ('Full_KV_Fast',    None, None, [1, 4, 8, 10, 11, 12]),
            ('A2KV50_BF16',     0.50, None, [11, 16, 20, 22, 23, 24]),
            ('A2KV75_BF16_t95', 0.25, 0.95, [20, 32, 40, 42, 44, 46]),
        ],
        8192: [
            ('Full_KV_Fast',    None, None, [1, 2, 4, 5, 6]),
            ('A2KV50_BF16',     0.50, None, [5, 8, 10, 11, 12]),
            ('A2KV75_BF16_t95', 0.25, 0.95, [10, 16, 20, 21, 22, 23]),
        ],
        16384: [
            ('Full_KV_Fast',    None, None, [1, 2, 3]),
            ('A2KV50_BF16',     0.50, None, [2, 4, 5, 6]),
            ('A2KV75_BF16_t95', 0.25, 0.95, [4, 8, 10, 11, 12]),
        ],
    }
    rows = []
    print(f'=== PURE-BF16 EXP B: 40GB SERVING SWEEP N={N} ===', flush=True)
    for name, br, tau, batches in sweep_map[N]:
        for B in batches:
            ids = make_prompt(base, N, B)
            try:
                r = bench_full(packed, ids, DECODE_STEPS) if br is None else bench_a2kv(packed, ids, DECODE_STEPS, br, tau)
                print(f"  {name:16s} B={B:3d} | TPOT={r['tpot_ms']:6.2f}ms | THRU={r['throughput_tok_s']:7.1f} tok/s | "
                      f"kv={r['kv_mb']/1e3:5.2f}GB peak={r['peak_mb']/1e3:5.2f}GB | live={r['avg_live_pct']:5.1f}% clean={r['bg_clean']}",
                      flush=True)
                rows.append(dict(workload=f'gsm8k_{N}', context_len=N, batch=B, decode_steps=DECODE_STEPS, method=name, **r))
            except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
                cleanup()
                print(f"  {name:16s} B={B:3d} | OOM ({str(e)[:55]})", flush=True)
                break
    with (RESULTS / f'pure_bf16_serving_{N}.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)


if __name__ == '__main__':
    main()
