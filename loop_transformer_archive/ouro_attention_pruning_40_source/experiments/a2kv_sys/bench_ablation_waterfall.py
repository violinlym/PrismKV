"""Component-by-component Ablation Waterfall for A2KV-50% & A2KV-75% on A100-40GB (N=4096, B=1 and B=8).

Isolates the exact contribution of each system optimization:
  0. Original Prototype (Eager + Gather/Expand + Repack + Serial CPU A2)
  1. + Unified Slab Pool & Fused Triton Kernel (W=1 exact, no CUDA Graph)
  2. + Whole-Step CUDA Graph (W=1 exact)
  3. + Window-Batched Co-Design (W=32 + Parallel Multi-Core A2 + Head-Major Slab + CUDA Graph)
"""
import gc
import json
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

from a2kv_engine import A2KVOuroEngine, FullKVOuroEngine

HERE = Path(__file__).resolve().parent
ROOT = Path('/home/manager/A_liyanmin/Project/Loop transformer')
MODEL = ROOT / 'independent-prototypes/model'
EXP50 = ROOT / 'ouro_attention_pruning_40_source/experiments/anchor_route50_payload_full'


def stamp():
    torch.cuda.synchronize()
    return time.perf_counter()


@torch.inference_mode()
def run_arm(model, ids, steps, br, tau, W, graph):
    B, N = ids.shape
    gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    eng = A2KVOuroEngine(model, B, N + steps + 2, budget_ratio=br, adaptive_tau=tau,
                         compress_interval=W, use_cuda_graph=graph)
    lg = eng.prefill(ids)
    tok = lg[:, -1].argmax(-1, keepdim=True)
    if graph:
        eng.capture_decode_graph()
    t0 = stamp()
    for _ in range(steps):
        lg = eng.decode_step(tok)
        tok = lg[:, -1].argmax(-1, keepdim=True)
    t1 = stamp()
    dec_s = t1 - t0
    res = (dec_s * 1e3 / steps, (B * steps) / dec_s, torch.cuda.max_memory_allocated() / 1e6)
    eng.close(); del eng; gc.collect(); torch.cuda.empty_cache()
    return res


def main():
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, trust_remote_code=True, local_files_only=True,
        dtype=torch.bfloat16, attn_implementation='sdpa'
    ).cuda().eval()

    docs = json.loads((EXP50 / 'manifest2197.json').read_text())
    gsm = next(d for d in docs if d['task'] == 'gsm8k' and 300 <= len(d['context_ids']) <= 360)
    base = torch.tensor([gsm['context_ids']], device='cuda')
    N = 4096
    ids1 = base.repeat(1, (N // base.shape[1]) + 1)[:, :N].contiguous()
    STEPS = 64

    # Warmup
    _ = run_arm(model, base, 4, 0.50, None, 32, True)

    print('=== Ablation Waterfall at N=4096, B=1 (64 decode steps) ===', flush=True)
    for label, br, tau, W, gr in [
        ('A2KV-50% Slab+Triton (W=1, noGraph)', 0.50, None, 1, False),
        ('A2KV-50% + CUDA Graph (W=1 exact)',   0.50, None, 1, True),
        ('A2KV-50% + Window W=32 + Graph',      0.50, None, 32, True),
        ('A2KV-75% Slab+Triton (W=1, noGraph)', 0.25, 0.95, 1, False),
        ('A2KV-75% + CUDA Graph (W=1 exact)',   0.25, 0.95, 1, True),
        ('A2KV-75% + Window W=32 + Graph',      0.25, 0.95, 32, True),
    ]:
        ms, tps, pk = run_arm(model, ids1, STEPS, br, tau, W, gr)
        print(f'  {label:38s} | {ms:6.2f} ms/tok ({tps:6.2f} tok/s) | peak={pk:7.1f} MB', flush=True)


if __name__ == '__main__':
    main()
