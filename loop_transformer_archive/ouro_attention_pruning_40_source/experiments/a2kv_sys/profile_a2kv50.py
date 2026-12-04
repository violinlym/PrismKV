"""Surgical Profiler for A2KV-50% vs Full_KV_Fast across 4K, 8K, 16K.

Measures exact breakdown of:
  1. graph_nostat vs graph_stat GPU replay time
  2. Per-loop (r=0,1,2,3) & per-component (backbone / append / attn / stats) GPU time
  3. Host overhead per step: slot pop/H2D, _launch_compress_window, _apply_bg_compression_if_ready
  4. Slab access contiguity (fraction of adjacent tokens with |slot[t+1] - slot[t]| == 1)
  5. Exact VRAM budget breakdown (model, budget slab, staging slab, routes, stats, prefill spike)
"""
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from a2kv_backbone import NUM_LAYERS, NUM_LOOPS, PackedOuroBackbone
from a2kv_bf16_cuda_ops import cuda_bf16_append_route, cuda_bf16_decode_attn
from a2kv_extreme_engine import A2KVExtremeEngine, FullKVOuroFastEngine

ROOT = Path('/home/manager/A_liyanmin/Project/Loop transformer')
MODEL = ROOT / 'independent-prototypes/model'
EXP50 = ROOT / 'ouro_attention_pruning_40_source/experiments/anchor_route50_payload_full'


def cuda_ms(fn, reps=10):
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    s.record()
    for _ in range(reps):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / reps


@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, trust_remote_code=True, local_files_only=True,
        dtype=torch.bfloat16, attn_implementation='sdpa',
    ).cuda().eval()
    packed = PackedOuroBackbone(model, free_unpacked=True)
    free0, total0 = torch.cuda.mem_get_info()
    print(f'GPU Total={total0/1e9:.3f}GB ({total0/1024**3:.2f}GiB) | After Model Free={free0/1e9:.3f}GB ({free0/1024**3:.2f}GiB) | Model={torch.cuda.memory_allocated()/1e9:.3f}GB', flush=True)

    docs = json.loads((EXP50 / 'manifest2197.json').read_text())
    gsm = next(d for d in docs if d['task'] == 'gsm8k' and 300 <= len(d['context_ids']) <= 360)
    base = torch.tensor([gsm['context_ids']], device='cuda')

    def make_ids(N, B):
        one = base.repeat(1, (N // base.shape[1]) + 1)[:, :N]
        return one.repeat(B, 1).contiguous()

    cases = [
        (4096, 11, 22),
        (8192, 5, 11),
        (16384, 2, 5),
    ]

    for N, B_full, B_50 in cases:
        print(f'\n==================== N={N} (Full B={B_full} vs A2KV-50% B={B_50}) ====================', flush=True)
        # 1. Profile Full_KV_Fast at B_full
        gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        eng_f = FullKVOuroFastEngine(packed, B_full, N + 97)
        lg = eng_f.prefill(make_ids(N, B_full))
        tok = lg[:, -1].argmax(-1, keepdim=True)
        eng_f.capture_decode_graph()
        t_full_graph = cuda_ms(lambda: eng_f.graph.replay(), reps=20)
        # Measure pure attention time for Full KV across 96 layers
        q_d = torch.randn((B_full, 16, 1, 128), device='cuda', dtype=torch.bfloat16)
        from a2kv_bf16_cuda_ops import cuda_bf16_full_decode_attn
        def run_full_attn():
            for idx in range(96):
                cuda_bf16_full_decode_attn(q_d, eng_f.k_cache[idx], eng_f.v_cache[idx],
                                           eng_f.static_attn_len, eng_f.ws, packed.scaling)
        t_full_attn = cuda_ms(run_full_attn, reps=10)
        kv_bytes_full = B_full * (N + 1) * 768 * 1024
        print(f'  Full_KV (B={B_full:2d}, splits={eng_f.ws.num_splits:2d}): graph={t_full_graph:6.2f}ms | '
              f'attn96={t_full_attn:6.2f}ms ({kv_bytes_full/t_full_attn/1e6:6.1f} GB/s) | '
              f'backbone+append={t_full_graph-t_full_attn:5.2f}ms | peak={torch.cuda.max_memory_allocated()/1e9:.2f}GB', flush=True)
        eng_f.close(); del eng_f

        # 2. Profile A2KV-50% at BOTH B_full (same-B) and B_50 (max-B)
        for B in [B_full, B_50]:
            gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
            eng = A2KVExtremeEngine(packed, B, N + 97, 0.50, None, 'bf16', 32, True, 8)
            slab_gb = eng._kv_slab_hm.numel() * 2 / 1e9
            budget_gb = B * (N + 97) * 768 * 1024 * 0.50 / 1e9
            staging_gb = slab_gb - budget_gb
            meta_gb = eng.gpu_metadata_bytes() / 1e9
            ws_gb = eng.ws.nbytes() / 1e9
            lg = eng.prefill(make_ids(N, B))
            tok = lg[:, -1].argmax(-1, keepdim=True)
            eng.capture_decode_graph()

            saved_w = eng.live_len_write.clone()
            saved_a = eng.live_len_attn.clone()
            def _replay_nostat():
                eng.live_len_write.copy_(saved_w); eng.live_len_attn.copy_(saved_a)
                eng.graph_nostat.replay()
            def _replay_stat():
                eng.live_len_write.copy_(saved_w); eng.live_len_attn.copy_(saved_a)
                eng.graph_stat.replay()
            t_nostat = cuda_ms(_replay_nostat, reps=20)
            t_stat = cuda_ms(_replay_stat, reps=20)
            eng.live_len_write.copy_(saved_w)
            eng.live_len_attn.copy_(saved_a)
            eng.step_mass_delta.zero_()
            t_avg_gpu = 0.875 * t_nostat + 0.125 * t_stat

            # Measure attention per loop r=0,1,2,3 (no stats) & contiguity!
            q_d = torch.randn((B, 16, 1, 128), device='cuda', dtype=torch.bfloat16)
            loop_ms = []
            loop_contig = []
            for r in range(NUM_LOOPS):
                def run_r(rr=r):
                    for l in range(NUM_LAYERS):
                        cuda_bf16_decode_attn(q_d, eng._kv_slab_hm, eng.route_k[l, rr], eng.route_v[l, rr],
                                              eng.live_len_attn[l], eng.ws, packed.scaling)
                loop_ms.append(cuda_ms(run_r, reps=10))
                rk0 = eng.route_k[:, r, 0, :N].cpu().numpy()
                rv0 = eng.route_v[:, r, 0, :N].cpu().numpy()
                ck = float((np.diff(rk0, axis=1) == 1).mean())
                cv = float((np.diff(rv0, axis=1) == 1).mean())
                loop_contig.append((ck, cv))

            # Measure end-to-end 95 steps wall time + component host time!
            t_launch = 0.0
            t_splice = 0.0
            orig_launch = eng._launch_compress_window
            orig_apply = eng._apply_bg_compression_if_ready
            def wrapped_launch():
                nonlocal t_launch
                torch.cuda.synchronize(); a = time.perf_counter()
                orig_launch()
                torch.cuda.synchronize(); t_launch += (time.perf_counter() - a) * 1e3
            def wrapped_apply(wait=False):
                nonlocal t_splice
                if eng._bg_future is not None and (wait or eng._bg_future.done()):
                    torch.cuda.synchronize(); a = time.perf_counter()
                    orig_apply(wait=wait)
                    torch.cuda.synchronize(); t_splice += (time.perf_counter() - a) * 1e3
                else:
                    orig_apply(wait=wait)
            eng._launch_compress_window = wrapped_launch
            eng._apply_bg_compression_if_ready = wrapped_apply

            torch.cuda.synchronize(); w0 = time.perf_counter()
            for _ in range(95):
                lg = eng.decode_step(tok)
                tok = lg[:, -1].argmax(-1, keepdim=True)
            torch.cuda.synchronize(); w1 = time.perf_counter()
            tpot_wall = (w1 - w0) * 1e3 / 95
            attn_sum = sum(loop_ms)
            kv_bytes_50 = B * (N + 1) * 768 * 1024

            print(f'  A2KV-50% (B={B:2d}, splits={eng.ws.num_splits:2d}): wall={tpot_wall:6.2f}ms ({B*1000/tpot_wall:5.1f} tok/s) | '
                  f'gpu_avg={t_avg_gpu:6.2f}ms (nostat={t_nostat:5.2f} stat={t_stat:5.2f}) | '
                  f'host_overhead={tpot_wall-t_avg_gpu:5.2f}ms (launch={t_launch/95:.2f} splice={t_splice/95:.2f})', flush=True)
            print(f'    attn96={attn_sum:6.2f}ms ({kv_bytes_50/attn_sum/1e6:6.1f} GB/s) | '
                  f'per-loop ms=[r0:{loop_ms[0]:.2f}, r1:{loop_ms[1]:.2f}, r2:{loop_ms[2]:.2f}, r3:{loop_ms[3]:.2f}] | '
                  f'backbone+app={t_nostat-attn_sum:.2f}ms', flush=True)
            print(f'    contig(K,V)=[r0:({loop_contig[0][0]:.2f},{loop_contig[0][1]:.2f}), '
                  f'r1:({loop_contig[1][0]:.2f},{loop_contig[1][1]:.2f}), '
                  f'r2:({loop_contig[2][0]:.2f},{loop_contig[2][1]:.2f}), '
                  f'r3:({loop_contig[3][0]:.2f},{loop_contig[3][1]:.2f})]', flush=True)
            print(f'    VRAM: peak={torch.cuda.max_memory_allocated()/1e9:.2f}GB | slab={slab_gb:.2f}GB (budget={budget_gb:.2f} + staging={staging_gb:.2f}) | '
                  f'meta={meta_gb:.2f}GB ws={ws_gb:.3f}GB', flush=True)
            eng._launch_compress_window = None
            eng._apply_bg_compression_if_ready = None
            eng.close(); del eng; del orig_launch, orig_apply, wrapped_launch, wrapped_apply, q_d, lg, tok
            gc.collect(); torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
