"""Step 4 End-to-End Speedup & Max-Resident-Batch Serving Throughput Benchmark on A100-40GB.

Measures:
  Exp A: Batch=1 Latency, Memory & Speedup vs Prototype across N in {311, 4096, 8192, 16384}
         (Full KV Opt+Graph, A2KV-50% W=1/W=32, A2KV-75% W=1/W=32; decode_steps=64 so W=32
          includes 2 full compression rounds in total decode time!)
  Exp B: Fixed 40GB A100 VRAM Max-Resident-Batch Serving Throughput at N in {4096, 8192, 16384}
         comparing Full KV Opt+Graph vs A2KV-50% (W=32) vs A2KV-75% (W=32).

Outputs:
  results/step4_latency_b1.csv
  results/step4_throughput_serving.csv
"""
import csv
import gc
import json
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

from a2kv_engine import A2KVOuroEngine, FullKVOuroEngine, FULL_BYTES_PER_TOK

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
    if N <= base_ids.shape[1]:
        one = base_ids[:, :N]
    else:
        reps = (N // base_ids.shape[1]) + 1
        one = base_ids.repeat(1, reps)[:, :N]
    return one.repeat(B, 1).contiguous()


@torch.inference_mode()
def bench_full_opt(model, ids, decode_steps):
    B, N = ids.shape
    cleanup()
    t0 = stamp()
    eng = FullKVOuroEngine(model, batch_size=B, max_len=N + decode_steps + 2)
    lg = eng.prefill(ids)
    tok = lg[:, -1].argmax(-1, keepdim=True)
    eng.capture_decode_graph()
    t1 = stamp()

    for _ in range(decode_steps):
        lg = eng.decode_step(tok, use_graph=True)
        tok = lg[:, -1].argmax(-1, keepdim=True)
    t2 = stamp()

    dec_s = t2 - t1
    res = dict(
        status='OK',
        prefill_ms=(t1 - t0) * 1e3,
        tpot_ms=dec_s * 1e3 / decode_steps,
        throughput_tok_s=(B * decode_steps) / dec_s,
        kv_mb=eng.kv_bytes() / 1e6,
        meta_mb=0.0,
        peak_mb=torch.cuda.max_memory_allocated() / 1e6,
        avg_live_pct=100.0,
    )
    eng.close()
    del eng
    cleanup()
    return res


@torch.inference_mode()
def bench_a2kv_opt(model, ids, decode_steps, budget_ratio, adaptive_tau, compress_interval):
    B, N = ids.shape
    cleanup()
    t0 = stamp()
    eng = A2KVOuroEngine(
        model, batch_size=B, max_len=N + decode_steps + 2,
        budget_ratio=budget_ratio, adaptive_tau=adaptive_tau,
        compress_interval=compress_interval, use_cuda_graph=True,
    )
    lg = eng.prefill(ids)
    tok = lg[:, -1].argmax(-1, keepdim=True)
    eng.capture_decode_graph()
    t1 = stamp()

    for _ in range(decode_steps):
        lg = eng.decode_step(tok)
        tok = lg[:, -1].argmax(-1, keepdim=True)
    t2 = stamp()

    dec_s = t2 - t1
    avg_live = float(eng.live_len_write.float().mean().item()) / (N + decode_steps) * 100.0
    res = dict(
        status='OK',
        prefill_ms=(t1 - t0) * 1e3,
        tpot_ms=dec_s * 1e3 / decode_steps,
        throughput_tok_s=(B * decode_steps) / dec_s,
        kv_mb=eng.resident_kv_bytes() / 1e6,
        meta_mb=eng.gpu_metadata_bytes() / 1e6,
        peak_mb=torch.cuda.max_memory_allocated() / 1e6,
        avg_live_pct=avg_live,
    )
    eng.close()
    del eng
    cleanup()
    return res


def main():
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, trust_remote_code=True, local_files_only=True,
        dtype=torch.bfloat16, attn_implementation='sdpa'
    ).cuda().eval()

    docs = json.loads((EXP50 / 'manifest2197.json').read_text())
    gsm_doc = next(d for d in docs if d['task'] == 'gsm8k' and 300 <= len(d['context_ids']) <= 360)
    base_ids = torch.tensor([gsm_doc['context_ids']], device='cuda')

    # Warmup Triton JIT
    _ = bench_full_opt(model, base_ids, 4)
    _ = bench_a2kv_opt(model, base_ids, 4, 0.50, None, 32)

    # =========================================================================
    # Experiment A: Batch=1 Latency & Memory across N = 311, 4096, 8192, 16384
    # =========================================================================
    DECODE_STEPS = 64  # Exact multiple of W=32 -> includes 2 full compressions!
    rows_b1 = []
    print('================ EXP A: BATCH=1 LATENCY & MEMORY (64 decode steps) ================', flush=True)
    for N in [311, 4096, 8192, 16384]:
        ids = make_prompt(base_ids, N, 1)
        print(f'\n--- N={N}, B=1 ---', flush=True)
        arms = [
            ('Full_KV_Opt_Graph', lambda: bench_full_opt(model, ids, DECODE_STEPS)),
            ('A2KV50_Opt_W1',     lambda: bench_a2kv_opt(model, ids, DECODE_STEPS, 0.50, None, 1)),
            ('A2KV50_Opt_W32',    lambda: bench_a2kv_opt(model, ids, DECODE_STEPS, 0.50, None, 32)),
            ('A2KV75_Opt_W1',     lambda: bench_a2kv_opt(model, ids, DECODE_STEPS, 0.25, 0.95, 1)),
            ('A2KV75_Opt_W32',    lambda: bench_a2kv_opt(model, ids, DECODE_STEPS, 0.25, 0.95, 32)),
        ]
        for name, fn in arms:
            try:
                r = fn()
                print(f"  {name:20s} | prefill+g={r['prefill_ms']:7.1f}ms | decode={r['tpot_ms']:6.2f}ms/tok "
                      f"({r['throughput_tok_s']:6.2f} tok/s) | kv={r['kv_mb']:7.1f}MB meta={r['meta_mb']:5.1f}MB "
                      f"peak={r['peak_mb']:7.1f}MB | live={r['avg_live_pct']:5.1f}%", flush=True)
                rows_b1.append(dict(context_len=N, batch=1, decode_steps=DECODE_STEPS, method=name, **r))
            except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
                cleanup()
                print(f"  {name:20s} | FAILED: {str(e)[:80]}", flush=True)
                rows_b1.append(dict(context_len=N, batch=1, decode_steps=DECODE_STEPS, method=name, status='OOM',
                                    prefill_ms='', tpot_ms='', throughput_tok_s='', kv_mb='', meta_mb='', peak_mb='', avg_live_pct=''))

    fields = ['context_len', 'batch', 'decode_steps', 'method', 'status',
              'prefill_ms', 'tpot_ms', 'throughput_tok_s', 'kv_mb', 'meta_mb', 'peak_mb', 'avg_live_pct']
    with (RESULTS / 'step4_latency_b1.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows_b1)

    # =========================================================================
    # Experiment B: Fixed 40GB A100 Serving Throughput (Max-Resident-Batch Sweep)
    # =========================================================================
    rows_srv = []
    print('\n================ EXP B: FIXED 40GB SERVING THROUGHPUT SWEEP (64 decode steps) ================', flush=True)
    sweeps = {
        4096: {
            'Full_KV_Opt_Graph': [1, 4, 8, 10, 11, 12],
            'A2KV50_Opt_W32':    [1, 8, 16, 18, 20, 22],
            'A2KV75_Opt_W32':    [1, 8, 16, 24, 32, 36, 40, 44],
        },
        8192: {
            'Full_KV_Opt_Graph': [1, 2, 4, 5, 6],
            'A2KV50_Opt_W32':    [1, 4, 8, 9, 10, 11],
            'A2KV75_Opt_W32':    [1, 4, 8, 16, 18, 20, 22],
        },
        16384: {
            'Full_KV_Opt_Graph': [1, 2, 3],
            'A2KV50_Opt_W32':    [1, 2, 4, 5, 6],
            'A2KV75_Opt_W32':    [1, 2, 4, 8, 9, 10, 11],
        },
    }

    for N, method_batches in sweeps.items():
        print(f'\n--- Serving Sweep N={N} on 1x A100-40GB ---', flush=True)
        for name, batches in method_batches.items():
            for B in batches:
                ids = make_prompt(base_ids, N, B)
                try:
                    if name == 'Full_KV_Opt_Graph':
                        r = bench_full_opt(model, ids, DECODE_STEPS)
                    elif name == 'A2KV50_Opt_W32':
                        r = bench_a2kv_opt(model, ids, DECODE_STEPS, 0.50, None, 32)
                    else:
                        r = bench_a2kv_opt(model, ids, DECODE_STEPS, 0.25, 0.95, 32)
                    print(f"  {name:18s} B={B:2d} | TPOT={r['tpot_ms']:6.2f}ms | "
                          f"THRU={r['throughput_tok_s']:7.1f} tok/s | kv={r['kv_mb']/1e3:5.2f}GB "
                          f"peak={r['peak_mb']/1e3:5.2f}GB | live={r['avg_live_pct']:5.1f}%", flush=True)
                    rows_srv.append(dict(context_len=N, batch=B, decode_steps=DECODE_STEPS, method=name, **r))
                except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
                    cleanup()
                    print(f"  {name:18s} B={B:2d} | OOM ({str(e)[:60]})", flush=True)
                    rows_srv.append(dict(context_len=N, batch=B, decode_steps=DECODE_STEPS, method=name, status='OOM',
                                         prefill_ms='', tpot_ms='', throughput_tok_s='', kv_mb='', meta_mb='', peak_mb='', avg_live_pct=''))
                    break  # Larger batches will also OOM

    with (RESULTS / 'step4_throughput_serving.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows_srv)
    print('\nSaved Exp A & Exp B CSVs!', flush=True)


if __name__ == '__main__':
    main()
