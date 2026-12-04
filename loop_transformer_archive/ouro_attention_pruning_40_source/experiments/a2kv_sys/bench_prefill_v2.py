"""Benchmark New Zero-Waste Prefill Pipeline (TTFT & Peak VRAM) for B=1 and Max-Batch Serving."""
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


def sync_t():
    torch.cuda.synchronize()
    return time.perf_counter()


def cleanup():
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()


@torch.inference_mode()
def main():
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

    # One-time server startup warmup: Triton kernels + pinned host staging pool
    t_pin0 = time.perf_counter()
    _ = get_pinned_kv_buffers(16384, 2)
    _ = get_pinned_scatter_buffers()
    print(f'[Startup] Pre-allocated reusable pinned staging pool (2 x 16K) in {(time.perf_counter()-t_pin0)*1e3:.0f} ms', flush=True)

    # Warmup kernels at 2048 so JIT is excluded
    ids_w = base.repeat(1, (2048 // base.shape[1]) + 1)[:, :2048].contiguous()
    ef = FullKVOuroFastEngine(packed, 1, 2048 + 4); _ = ef.prefill(ids_w); ef.close(); del ef
    for br, tau in [(0.50, None), (0.25, 0.95)]:
        e0 = A2KVExtremeEngine(packed, 1, 2048 + 4, br, tau, 'bf16', 32, True, 8)
        _ = e0.prefill(ids_w); e0.close(); del e0
    cleanup()

    print('\n=== 1. Single-Request (B=1) Pure Prefill TTFT & Peak VRAM ===', flush=True)
    for N in [4096, 8192, 16384]:
        ids = base.repeat(1, (N // base.shape[1]) + 1)[:, :N].contiguous()
        cleanup()
        ef = FullKVOuroFastEngine(packed, 1, N + 97)
        t0 = sync_t(); _ = ef.prefill(ids); t_full = (sync_t() - t0) * 1e3
        pk_full = torch.cuda.max_memory_allocated() / 1e6
        ef.close(); del ef

        results = {}
        for name, br, tau in [('A2KV-50%', 0.50, None), ('A2KV-75%', 0.25, 0.95)]:
            cleanup()
            eng = A2KVExtremeEngine(packed, 1, N + 97, br, tau, 'bf16', 32, True, 8)
            t0 = sync_t(); _ = eng.prefill(ids); dt = (sync_t() - t0) * 1e3
            pk = torch.cuda.max_memory_allocated() / 1e6
            kv = eng.resident_kv_bytes() / 1e6
            results[name] = (dt, pk, kv)
            eng.close(); del eng

        print(f'N={N:5d} | Full_KV: {t_full:7.1f} ms (peak {pk_full:7.1f} MB) | '
              f'A2KV-50%: {results["A2KV-50%"][0]:7.1f} ms ({results["A2KV-50%"][0]/t_full:.2f}x, peak {results["A2KV-50%"][1]:7.1f} MB) | '
              f'A2KV-75%: {results["A2KV-75%"][0]:7.1f} ms ({results["A2KV-75%"][0]/t_full:.2f}x, peak {results["A2KV-75%"][1]:7.1f} MB)',
              flush=True)

    print('\n=== 2. Multi-Request Serving Prefill (Pipelined B>1) ===', flush=True)
    for N, B50, B75, BF in [(4096, 22, 44, 11), (8192, 11, 22, 5), (16384, 5, 11, 2)]:
        ids1 = base.repeat(1, (N // base.shape[1]) + 1)[:, :N].contiguous()
        cleanup()
        ef = FullKVOuroFastEngine(packed, BF, N + 97)
        t0 = sync_t(); _ = ef.prefill(ids1.repeat(BF, 1)); t_f = (sync_t() - t0) * 1e3
        ef.close(); del ef

        cleanup()
        e50 = A2KVExtremeEngine(packed, B50, N + 97, 0.50, None, 'bf16', 32, True, 8)
        t0 = sync_t(); _ = e50.prefill(ids1.repeat(B50, 1)); t_50 = (sync_t() - t0) * 1e3
        pk_50 = torch.cuda.max_memory_allocated() / 1e6
        e50.close(); del e50

        cleanup()
        e75 = A2KVExtremeEngine(packed, B75, N + 97, 0.25, 0.95, 'bf16', 32, True, 8)
        t0 = sync_t(); _ = e75.prefill(ids1.repeat(B75, 1)); t_75 = (sync_t() - t0) * 1e3
        pk_75 = torch.cuda.max_memory_allocated() / 1e6
        e75.close(); del e75

        print(f'N={N:5d} | Full B={BF:2d}: {t_f:7.1f} ms ({t_f/BF:6.1f} ms/req) | '
              f'A2KV-50% B={B50:2d}: {t_50:7.1f} ms ({t_50/B50:6.1f} ms/req, {(t_50/B50)/(t_f/BF):.2f}x/req, peak {pk_50/1e3:.2f} GB) | '
              f'A2KV-75% B={B75:2d}: {t_75:7.1f} ms ({t_75/B75:6.1f} ms/req, {(t_75/B75)/(t_f/BF):.2f}x/req, peak {pk_75/1e3:.2f} GB)',
              flush=True)


if __name__ == '__main__':
    main()
