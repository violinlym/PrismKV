"""Unit & End-to-End Parity Verification for Head-Granular A2KV (HeadA2KVEngine)."""
import math
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from a2kv_backbone import PackedOuroBackbone
from a2kv_cpu_ops import compute_6pair_head_cpu_omp
from a2kv_engine import FULL_BYTES_PER_TOK
from a2kv_head_cuda_ops import (
    cuda_bf16_head_append_route,
    cuda_bf16_head_decode_attn,
    cuda_scatter_vec_slab,
    cuda_splice_pending_head_routes,
)
from a2kv_head_engine import HeadA2KVEngine, _compute_6pair_head_batched
from a2kv_kernels import DecodeWorkspace

ROOT = Path('/home/manager/A_liyanmin/Project/Loop transformer')
MODEL = ROOT / 'independent-prototypes/model'


def test_cuda_head_kernels():
    print('1. Testing liba2kv_head_cuda.so vs PyTorch FP32 eager ref...')
    torch.manual_seed(0)
    B, H, D, MAX_LEN, MAX_VECS = 3, 16, 128, 300, 32768
    slab = torch.randn((MAX_VECS, D), device='cuda', dtype=torch.bfloat16)
    route_k = torch.randint(0, MAX_VECS, (B, H, MAX_LEN), device='cuda', dtype=torch.int32)
    route_v = torch.randint(0, MAX_VECS, (B, H, MAX_LEN), device='cuda', dtype=torch.int32)
    live_len = torch.randint(1, 220, (B, H), device='cuda', dtype=torch.int32)
    q = torch.randn((B, H, 1, D), device='cuda', dtype=torch.bfloat16)
    scaling = 1.0 / math.sqrt(D)

    # Test append + scatter first
    k_new = torch.randn((B, H, 1, D), device='cuda', dtype=torch.bfloat16)
    v_new = torch.randn((B, H, 1, D), device='cuda', dtype=torch.bfloat16)
    wk = torch.randint(0, MAX_VECS, (B, H), device='cuda', dtype=torch.int32)
    wv = torch.randint(0, MAX_VECS, (B, H), device='cuda', dtype=torch.int32)
    cuda_bf16_head_append_route(k_new, v_new, slab, wk, wv, route_k, route_v, live_len)
    attn_len = live_len + 1

    # Verify append wrote exact vectors & route entries
    for b in range(B):
        for h in range(H):
            pos = int(live_len[b, h].item())
            ks = int(wk[b, h].item())
            vs = int(wv[b, h].item())
            assert int(route_k[b, h, pos].item()) == ks
            assert int(route_v[b, h, pos].item()) == vs
            assert torch.equal(slab[ks], k_new[b, h, 0])
            assert torch.equal(slab[vs], v_new[b, h, 0])

    # Test scatter_vec_slab
    src_sc = torch.randn((173, D), device='cuda', dtype=torch.bfloat16)
    sids_sc = torch.randperm(MAX_VECS, device='cuda', dtype=torch.int32)[:173]
    cuda_scatter_vec_slab(src_sc, sids_sc, slab, 173)
    assert torch.equal(slab[sids_sc.long()], src_sc)

    # Test decode_bf16_head_attn for both NUM_SPLITS=1 (DIRECT_OUT) and NUM_SPLITS=4 (Split-K)
    for nsp in (1, 4):
        ws = DecodeWorkspace(B, H, MAX_LEN, D, num_splits=nsp, device='cuda',
                             alloc_score_buf=True, score_bf16=True)
        pk_acc = torch.zeros((B, H, MAX_LEN), device='cuda', dtype=torch.float32)
        ms_acc = torch.zeros((B, H, MAX_LEN), device='cuda', dtype=torch.float32)
        out = cuda_bf16_head_decode_attn(
            q, slab, route_k, route_v, attn_len, ws, scaling,
            peak_acc=pk_acc, mass_acc=ms_acc, max_len_for_stats=MAX_LEN,
        )
        out_nostat = cuda_bf16_head_decode_attn(
            q, slab, route_k, route_v, attn_len, ws, scaling,
            peak_acc=None, mass_acc=None,
        )
        assert torch.equal(out, out_nostat), f'stat vs nostat mismatch (nsp={nsp})'

        max_o_err, max_pk_err, max_ms_err = 0.0, 0.0, 0.0
        for b in range(B):
            for h in range(H):
                L_bh = int(attn_len[b, h].item())
                K_bh = slab[route_k[b, h, :L_bh].long()].float()
                V_bh = slab[route_v[b, h, :L_bh].long()].float()
                sc = (K_bh @ q[b, h, 0].float()) * scaling
                p = torch.softmax(sc, dim=0)
                o_ref = (p[:, None] * V_bh).sum(dim=0)
                max_o_err = max(max_o_err, float((out[b, 0, h].float() - o_ref).abs().max().item()))
                max_pk_err = max(max_pk_err, float((pk_acc[b, h, :L_bh] - p).abs().max().item()))
                max_ms_err = max(max_ms_err, float((ms_acc[b, h, :L_bh] - p * 0.25).abs().max().item()))
        print(f'   [splits={nsp}] out_err={max_o_err:.6f} pk_err={max_pk_err:.6f} ms_err={max_ms_err:.6f}')
        assert max_o_err < 2e-2 and max_pk_err < 5e-3 and max_ms_err < 2e-3

    # Test splice_pending_head_routes
    L_t, P = 4, 5
    rk4 = torch.zeros((L_t, 4, B, H, MAX_LEN), device='cuda', dtype=torch.int32)
    rv4 = torch.zeros((L_t, 4, B, H, MAX_LEN), device='cuda', dtype=torch.int32)
    pk4 = torch.ones((L_t, B, H, MAX_LEN), device='cuda', dtype=torch.float32)
    pend_k = torch.randint(1, 999, (L_t, 4, B, H, P), device='cuda', dtype=torch.int32)
    pend_v = torch.randint(1, 999, (L_t, 4, B, H, P), device='cuda', dtype=torch.int32)
    nls = torch.randint(10, 100, (L_t, B, H), device='cuda', dtype=torch.int32)
    cuda_splice_pending_head_routes(rk4, rv4, pk4, pend_k, pend_v, nls)
    for l in range(L_t):
        for b in range(B):
            for h in range(H):
                nl = int(nls[l, b, h].item())
                assert torch.equal(rk4[l, :, b, h, nl:nl + P], pend_k[l, :, b, h, :])
                assert torch.equal(rv4[l, :, b, h, nl:nl + P], pend_v[l, :, b, h, :])
                assert float(pk4[l, b, h, nl:nl + P].abs().max().item()) == 0.0
    print('   PASS: all liba2kv_head_cuda.so kernels verified!')


def test_cpu_6pair_head():
    print('2. Testing compute_6pair_head_cpu_omp vs GPU FP32 ref...')
    torch.manual_seed(1)
    L, N = 24, 257
    kv = torch.randn((L, 2, 4, 16, N, 128), dtype=torch.bfloat16)
    cpu_res = compute_6pair_head_cpu_omp(kv, N, num_threads=16)  # [L, H, 2, N, 6]
    # GPU ref: permute [L, 2, 4, H, N, D] -> [L, H, 2, 4, N, D]
    gpu_res = _compute_6pair_head_batched(kv.cuda().permute(0, 3, 1, 2, 4, 5)).cpu().numpy()
    err = float(np.abs(cpu_res - gpu_res).max())
    rel = float(np.abs(cpu_res - gpu_res).max() / (np.abs(gpu_res).max() + 1e-12))
    print(f'   6-pair head max_abs_err={err:.2e}, max_rel_err={rel:.2e}')
    assert rel < 1e-4
    print('   PASS: C++ AVX2+OpenMP 6-pair per-head residual exact!')


@torch.inference_mode()
def test_engine_parity_and_caps():
    print('3. Testing HeadA2KVEngine GPU-short vs Pinned-stream parity + strict caps + decode compression...')
    torch.backends.cuda.matmul.allow_tf32 = False
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, trust_remote_code=True, local_files_only=True,
        dtype=torch.bfloat16, attn_implementation='sdpa',
    ).cuda().eval()
    packed = PackedOuroBackbone(model, free_unpacked=True)

    torch.manual_seed(42)
    N = 512
    ids = torch.randint(100, 10000, (1, N), device='cuda', dtype=torch.long)

    for br, tau, a2w in ((0.50, 0.95, 'mass'), (0.50, 0.95, 'mass_peak'), (0.25, 0.95, 'mass')):
        eng_gpu = HeadA2KVEngine(
            packed, batch_size=1, max_len=N + 80,
            budget_ratio=br, adaptive_tau=tau, a2_weight=a2w,
            compress_interval=32, async_compress=False, stats_stride=4,
            omp_threads=16, pinned_threshold=100000,
        )
        eng_pin = HeadA2KVEngine(
            packed, batch_size=1, max_len=N + 80,
            budget_ratio=br, adaptive_tau=tau, a2_weight=a2w,
            compress_interval=32, async_compress=False, stats_stride=4,
            omp_threads=16, pinned_threshold=1,
        )
        lg_g = eng_gpu.prefill(ids)
        lg_p = eng_pin.prefill(ids)

        mask_diff = int(np.count_nonzero(eng_gpu.req_state[0]['mask'] != eng_pin.req_state[0]['mask']))
        lg_diff = float((lg_g - lg_p).abs().max().item())
        cap = int(math.floor(FULL_BYTES_PER_TOK * N * br))
        res_g = eng_gpu.resident_kv_bytes()
        res_p = eng_pin.resident_kv_bytes()
        assert res_g <= cap and res_p <= cap, f'Payload cap violated: {res_g}/{res_p} > {cap}'
        assert mask_diff == 0, f'GPU vs Pinned mask diff = {mask_diff}!'
        assert lg_diff == 0.0, f'GPU vs Pinned prefill logits diff = {lg_diff}!'

        # Run 40 decode steps (crossing compress_interval=32!)
        tok_g = lg_g[:, -1].argmax(-1, keepdim=True)
        tok_p = lg_p[:, -1].argmax(-1, keepdim=True)
        max_step_diff = 0.0
        for step in range(40):
            lg_g = eng_gpu.decode_step(tok_g)
            lg_p = eng_pin.decode_step(tok_p)
            max_step_diff = max(max_step_diff, float((lg_g - lg_p).abs().max().item()))
            tok_g = lg_g[:, -1].argmax(-1, keepdim=True)
            tok_p = lg_p[:, -1].argmax(-1, keepdim=True)
            assert int(tok_g.item()) == int(tok_p.item()), f'Token diverged at step {step}!'
            if step == 31:  # right after compression!
                cap_n = int(math.floor(FULL_BYTES_PER_TOK * (N + 32) * br))
                assert eng_gpu.resident_kv_bytes() <= cap_n
                assert eng_pin.resident_kv_bytes() <= cap_n

        print(f'   [br={br:.2f} tau={tau} {a2w:9s}] mask_diff={mask_diff} max_decode_diff={max_step_diff:.6f} '
              f'payload={res_g / (FULL_BYTES_PER_TOK * N) * 100:.2f}% avg_live={eng_gpu.avg_live_frac() * 100:.1f}%')
        eng_gpu.close()
        eng_pin.close()
    print('ALL HEAD-A2KV VERIFICATION TESTS PASSED!')


if __name__ == '__main__':
    test_cuda_head_kernels()
    test_cpu_6pair_head()
    test_engine_parity_and_caps()
