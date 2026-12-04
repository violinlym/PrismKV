"""Numerical correctness & HBM bandwidth microbenchmark for A2KV Triton kernels."""
import math
import time
import torch
import torch.nn.functional as F

from a2kv_kernels import (
    DecodeWorkspace,
    a2kv_append_kv_and_route,
    a2kv_decode_attn,
    a2kv_prefill_attn_with_stats,
    full_kv_decode_attn,
)


def test_decode_parity():
    torch.manual_seed(42)
    B, H, D = 4, 16, 128
    MAX_LEN = 2048
    N_live_list = [513, 1024, 1500, 2000]
    NUM_SLOTS = 8000
    scale = D ** -0.5

    kv_slab = torch.randn((NUM_SLOTS, H, D), device='cuda', dtype=torch.bfloat16) * 0.5
    q = torch.randn((B, H, 1, D), device='cuda', dtype=torch.bfloat16) * 0.5
    route_k = torch.randint(0, NUM_SLOTS, (B, MAX_LEN), device='cuda', dtype=torch.int32)
    route_v = torch.randint(0, NUM_SLOTS, (B, MAX_LEN), device='cuda', dtype=torch.int32)
    live_len = torch.tensor(N_live_list, device='cuda', dtype=torch.int32)

    ws = DecodeWorkspace(B, H, MAX_LEN, D, num_splits=16)
    peak_acc = torch.zeros((B, MAX_LEN), device='cuda', dtype=torch.float32)
    mass_acc = torch.zeros((B, MAX_LEN), device='cuda', dtype=torch.float32)

    out_tri = a2kv_decode_attn(q, kv_slab, route_k, route_v, live_len, ws, scale,
                               peak_acc=peak_acc, mass_acc=mass_acc)

    # Exact PyTorch FP32 reference per batch item (with independent K and V routing!)
    max_o_err = 0.0
    max_pk_err = 0.0
    max_ms_err = 0.0
    for b in range(B):
        nl = N_live_list[b]
        kb = kv_slab[route_k[b, :nl].long()].permute(1, 0, 2).float()  # [H, nl, D]
        vb = kv_slab[route_v[b, :nl].long()].permute(1, 0, 2).float()
        qb = q[b, :, 0, :].float()  # [H, D]
        s = torch.einsum('hd,hnd->hn', qb, kb) * scale
        p = torch.softmax(s, dim=-1)
        o_ref = torch.einsum('hn,hnd->hd', p, vb).to(torch.bfloat16)
        pk_ref = p.amax(dim=0)
        ms_ref = p.sum(dim=0) / (4.0 * H)

        max_o_err = max(max_o_err, (out_tri[b, 0].float() - o_ref.float()).abs().max().item())
        max_pk_err = max(max_pk_err, (peak_acc[b, :nl] - pk_ref).abs().max().item())
        max_ms_err = max(max_ms_err, (mass_acc[b, :nl] - ms_ref).abs().max().item())

    print(f'[Decode Dual-Indirection Parity] max_out_err={max_o_err:.5f}, max_peak_err={max_pk_err:.6f}, max_mass_err={max_ms_err:.6f}')
    assert max_o_err < 2e-2, f'Decode out error too high: {max_o_err}'
    assert max_pk_err < 1e-4, f'Decode peak error too high: {max_pk_err}'
    assert max_ms_err < 1e-4, f'Decode mass error too high: {max_ms_err}'


def test_prefill_parity():
    torch.manual_seed(7)
    B, H, N, D = 1, 16, 1024, 128
    scale = D ** -0.5
    q = torch.randn((B, H, N, D), device='cuda', dtype=torch.bfloat16) * 0.4
    k = torch.randn((B, H, N, D), device='cuda', dtype=torch.bfloat16) * 0.4
    v = torch.randn((B, H, N, D), device='cuda', dtype=torch.bfloat16) * 0.4

    out_tri, pk_tri, mh_tri, cm_tri = a2kv_prefill_attn_with_stats(q, k, v, scale)

    # Eager reference
    mask = torch.triu(torch.full((N, N), float('-inf'), device='cuda'), diagonal=1)
    s = torch.matmul(q, k.transpose(2, 3)) * scale + mask
    w = torch.softmax(s, dim=-1, dtype=torch.float32)
    o_ref = torch.matmul(w.to(torch.bfloat16), v).transpose(1, 2).contiguous()
    pk_ref = w.amax((1, 2))
    mh_ref = w.sum(2)
    cm_ref = w.sum((1, 2)) / (H * N * 4.0)

    o_err = (out_tri.float() - o_ref.float()).abs().max().item()
    pk_err = (pk_tri - pk_ref).abs().max().item()
    mh_err = (mh_tri - mh_ref).abs().max().item()
    cm_err = (cm_tri - cm_ref).abs().max().item()
    print(f'[Prefill Flash+Stats Parity N={N}] out_err={o_err:.5f}, peak_err={pk_err:.6f}, mass_h_err={mh_err:.5f}, cov_err={cm_err:.6f}')
    assert o_err < 2e-2
    assert pk_err < 5e-3
    assert cm_err < 5e-4


def bench_decode_bandwidth():
    print('\n=== Decode Kernel Microbenchmark on A100-40GB (H=16, D=128, BF16) ===')
    H, D = 16, 128
    scale = D ** -0.5
    for B, N in [(1, 4096), (1, 16384), (8, 8192), (10, 16384)]:
        q = torch.randn((B, H, 1, D), device='cuda', dtype=torch.bfloat16)
        k_full = torch.randn((B, H, N, D), device='cuda', dtype=torch.bfloat16)
        v_full = torch.randn((B, H, N, D), device='cuda', dtype=torch.bfloat16)
        seq_t = torch.full((B,), N, device='cuda', dtype=torch.int32)
        ws = DecodeWorkspace(B, H, N, D, num_splits=16)

        # Slab sized to 50% of slots (asymmetric sharing!)
        num_slots = max(N, int(B * N * 1.1))
        kv_slab = torch.randn((num_slots, H, D), device='cuda', dtype=torch.bfloat16)
        # Realistic A2KV pattern: K mostly sequential roots, V scattered extra+roots
        base_r = torch.arange(N, device='cuda', dtype=torch.int32)[None, :].expand(B, N).contiguous()
        route_k = base_r.clone()
        route_v = torch.randint(0, num_slots, (B, N), device='cuda', dtype=torch.int32)
        peak_acc = torch.zeros((B, N), device='cuda', dtype=torch.float32)
        mass_acc = torch.zeros((B, N), device='cuda', dtype=torch.float32)

        bytes_logical = B * 2 * H * N * D * 2  # bytes of K+V logically read

        def bench(fn, iters=50):
            for _ in range(10):
                fn()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(iters):
                fn()
            torch.cuda.synchronize()
            return (time.perf_counter() - t0) / iters * 1e3

        t_sdpa = bench(lambda: F.scaled_dot_product_attention(q, k_full, v_full))
        t_full = bench(lambda: full_kv_decode_attn(q, k_full, v_full, seq_t, ws, scale))
        t_a2_nostat = bench(lambda: a2kv_decode_attn(q, kv_slab, route_k, route_v, seq_t, ws, scale))
        t_a2_stat = bench(lambda: a2kv_decode_attn(q, kv_slab, route_k, route_v, seq_t, ws, scale, peak_acc, mass_acc))

        # 75% pruned live_len (70% alive)
        seq_70 = torch.full((B,), int(N * 0.70), device='cuda', dtype=torch.int32)
        t_a2_70 = bench(lambda: a2kv_decode_attn(q, kv_slab, route_k, route_v, seq_70, ws, scale, peak_acc, mass_acc))

        def bw(ms): return (bytes_logical / (ms * 1e-3)) / 1e9
        print(f'B={B:2d}, N={N:5d} | PyTorch SDPA: {t_sdpa:.3f}ms ({bw(t_sdpa):6.0f} GB/s) | '
              f'Triton Full: {t_full:.3f}ms ({bw(t_full):6.0f} GB/s) | '
              f'A2KV(noStat): {t_a2_nostat:.3f}ms ({bw(t_a2_nostat):6.0f} GB/s) | '
              f'A2KV(+Stat): {t_a2_stat:.3f}ms ({bw(t_a2_stat):6.0f} GB/s) | '
              f'A2KV-70%live: {t_a2_70:.3f}ms')


def bench_prefill_16k():
    print('\n=== Prefill Flash+Stats 16K Memory & Speed Test ===')
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    B, H, N, D = 1, 16, 16384, 128
    q = torch.randn((B, H, N, D), device='cuda', dtype=torch.bfloat16)
    k = torch.randn((B, H, N, D), device='cuda', dtype=torch.bfloat16)
    v = torch.randn((B, H, N, D), device='cuda', dtype=torch.bfloat16)
    scale = D ** -0.5
    # Warmup
    _ = a2kv_prefill_attn_with_stats(q, k, v, scale)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    o, pk, mh, cm = a2kv_prefill_attn_with_stats(q, k, v, scale)
    torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) * 1e3
    peak_mb = torch.cuda.max_memory_allocated() / 1e6
    print(f'N=16384 1-layer Flash-Prefill+Stats: {ms:.2f}ms | peak_mem={peak_mb:.1f}MB (vs Eager ~26,000 MB!)')


if __name__ == '__main__':
    test_decode_parity()
    test_prefill_parity()
    bench_decode_bandwidth()
    bench_prefill_16k()
