"""Sustained Long-Context (32K & 64K) Decode & End-to-End Throughput Benchmark on A100-40GB.

Runs 255 continuous decode steps (triggering 7 full W=32 async compressions at steps 32..224!)
to verify sustained decode throughput, zero compression stalls (bg_clean=True), peak VRAM,
and real measured end-to-end throughput across 32K (N=32768) and 64K (N=65024 / 65536).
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
    one = base_ids.repeat(1, (N // base_ids.shape[1]) + 1)[:, :N]
    return one.repeat(B, 1).contiguous()


@torch.inference_mode()
def run_arm(packed, ids, decode_steps, br, tau):
    B, N = ids.shape
    cleanup()
    t_init0 = stamp()
    if br is None:
        eng = FullKVOuroFastEngine(packed, batch_size=B, max_len=N + decode_steps + 2)
    else:
        eng = A2KVExtremeEngine(
            packed, batch_size=B, max_len=N + decode_steps + 2,
            budget_ratio=br, adaptive_tau=tau, precision='bf16',
            compress_interval=32, async_compress=True, stats_stride=8,
        )
    t_pre0 = stamp()
    lg = eng.prefill(ids)
    tok = lg[:, -1].argmax(-1, keepdim=True)
    t_pre1 = stamp()
    eng.capture_decode_graph()
    t_dec0 = stamp()

    # Measure sustained decoding in 64-step segments to prove zero slowdown/stall over time!
    seg_tpot = []
    t_seg = t_dec0
    for s in range(decode_steps):
        lg = eng.decode_step(tok)
        tok = lg[:, -1].argmax(-1, keepdim=True)
        if (s + 1) % 64 == 0:
            t_now = stamp()
            seg_tpot.append((t_now - t_seg) * 1e3 / 64.0)
            t_seg = t_now
    t_dec1 = stamp()

    bg_clean = True if br is None else (eng._bg_future is None)
    peak_mb = torch.cuda.max_memory_allocated() / 1e6
    if br is not None:
        eng._launch_compress_window()
        eng._apply_bg_compression_if_ready(wait=True)
        kv_mb = eng.resident_kv_bytes() / 1e6
        meta_mb = eng.gpu_metadata_bytes() / 1e6
        avg_live = 100.0 * float(eng.live_len_write.float().mean().item()) / eng.n
    else:
        kv_mb = eng.kv_bytes() / 1e6
        meta_mb = 0.0
        avg_live = 100.0

    pre_s = t_pre1 - t_pre0
    dec_s = t_dec1 - t_dec0
    e2e_s = pre_s + dec_s
    res = dict(
        status='OK',
        splits=eng.ws.num_splits,
        prefill_ms=pre_s * 1e3,
        tpot_ms=dec_s * 1e3 / decode_steps,
        decode_tok_s=(B * decode_steps) / dec_s,
        e2e_tok_s=(B * decode_steps) / e2e_s,
        seg_tpot_ms=','.join(f'{x:.1f}' for x in seg_tpot),
        kv_mb=kv_mb,
        meta_mb=meta_mb,
        peak_mb=peak_mb,
        avg_live_pct=avg_live,
        bg_clean=bg_clean,
    )
    eng.close(); del eng; cleanup()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ctx', type=int, choices=(32768, 65536), required=True)
    ap.add_argument('--steps', type=int, default=255)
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

    N = args.ctx
    # Pre-warm server-startup pinned staging buffers (2 buffers for B>1 pipelining)
    t_p0 = time.perf_counter()
    _ = get_pinned_kv_buffers(N, 2)
    _ = get_pinned_scatter_buffers()
    print(f'[Startup N={N}] Pre-allocated 2x{N} pinned staging pool in {(time.perf_counter()-t_p0)*1e3:.0f} ms', flush=True)

    # Warmup kernels at 2048
    ids_w = make_prompt(base, 2048, 1)
    _ = run_arm(packed, ids_w, 4, None, None)
    _ = run_arm(packed, ids_w, 4, 0.50, None)
    _ = run_arm(packed, ids_w, 4, 0.25, 0.95)

    if N == 32768:
        sweep = [
            ('Full_KV_Fast',    None, None, [1, 2]),
            ('A2KV50_BF16',     0.50, None, [1, 2, 3]),
            ('A2KV75_BF16_t95', 0.25, 0.95, [1, 2, 4, 5, 6]),
        ]
    else:
        sweep = [
            ('Full_KV_Fast',    None, None, [1]),
            ('A2KV50_BF16',     0.50, None, [1, 2]),
            ('A2KV75_BF16_t95', 0.25, 0.95, [1, 2, 3]),
        ]

    fields = ['context_len', 'batch', 'decode_steps', 'method', 'status', 'splits',
              'prefill_ms', 'tpot_ms', 'decode_tok_s', 'e2e_tok_s', 'seg_tpot_ms',
              'kv_mb', 'meta_mb', 'peak_mb', 'avg_live_pct', 'bg_clean']
    rows = []
    print(f'\n=== SUSTAINED DECODING & E2E BENCHMARK: N={N}, STEPS={args.steps} (7 async compressions) ===', flush=True)
    for name, br, tau, batches in sweep:
        for B in batches:
            ids = make_prompt(base, N, B)
            try:
                r = run_arm(packed, ids, args.steps, br, tau)
                print(f"  {name:16s} B={B:2d} (sp={r['splits']:2d}) | pre={r['prefill_ms']/1e3:5.2f}s | "
                      f"TPOT={r['tpot_ms']:6.2f}ms [{r['seg_tpot_ms']}] | "
                      f"DEC={r['decode_tok_s']:6.2f} tok/s | E2E({args.steps})={r['e2e_tok_s']:6.2f} tok/s | "
                      f"kv={r['kv_mb']/1e3:5.2f}GB peak={r['peak_mb']/1e3:5.2f}GB clean={r['bg_clean']}",
                      flush=True)
                rows.append(dict(context_len=N, batch=B, decode_steps=args.steps, method=name, **r))
            except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
                cleanup()
                print(f"  {name:16s} B={B:2d} | OOM ({str(e)[:65]})", flush=True)
                rows.append(dict(context_len=N, batch=B, decode_steps=args.steps, method=name, status='OOM'))
                break

    out_csv = RESULTS / f'pure_bf16_sustained_{N}.csv'
    with out_csv.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)
    print(f'Saved -> {out_csv}', flush=True)


if __name__ == '__main__':
    main()
