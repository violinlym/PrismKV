"""Comprehensive Pure-BF16 Parity & Payload Verification Suite."""
import json
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from a2kv_backbone import PackedOuroBackbone
from a2kv_bf16_cuda_ops import (
    cuda_bf16_append_direct,
    cuda_bf16_append_route,
    cuda_bf16_decode_attn,
    cuda_bf16_full_decode_attn,
)
from a2kv_extreme_engine import A2KVExtremeEngine, FullKVOuroFastEngine
from a2kv_kernels import DecodeWorkspace, a2kv_decode_attn, full_kv_decode_attn

ROOT = Path('/home/manager/A_liyanmin/Project/Loop transformer')
MODEL = ROOT / 'independent-prototypes/model'
EXP50 = ROOT / 'ouro_attention_pruning_40_source/experiments/anchor_route50_payload_full'


@torch.inference_mode()
def test_kernels():
    print('=== 1. Unit Testing Native sm_80 BF16 CUDA Kernels ===', flush=True)
    torch.manual_seed(0)
    H, D = 16, 128
    for B, N, splits in [(1, 311, 32), (2, 1025, 16), (4, 2048, 8), (28, 513, 1)]:
        max_len = N + 8
        max_slots = B * (N + 16) * 2
        slab_hm = torch.randn((H, max_slots, D), device='cuda', dtype=torch.bfloat16)
        slab_sm = slab_hm.transpose(0, 1)
        q = torch.randn((B, H, 1, D), device='cuda', dtype=torch.bfloat16)
        k_new = torch.randn((B, H, 1, D), device='cuda', dtype=torch.bfloat16)
        v_new = torch.randn((B, H, 1, D), device='cuda', dtype=torch.bfloat16)
        rk = torch.randint(0, max_slots, (B, max_len), device='cuda', dtype=torch.int32)
        rv = torch.randint(0, max_slots, (B, max_len), device='cuda', dtype=torch.int32)
        perm = torch.randperm(max_slots, device='cuda', dtype=torch.int32)
        wk = perm[:B].contiguous()
        wv = perm[B:2 * B].contiguous()
        ll_w = torch.full((B,), N - 1, device='cuda', dtype=torch.int32)
        ll_a = torch.full((B,), N, device='cuda', dtype=torch.int32)

        cuda_bf16_append_route(k_new, v_new, slab_hm, wk, wv, rk, rv, ll_w)
        # Verify append wrote exact k_new/v_new & routes
        for b in range(B):
            assert rk[b, N - 1].item() == wk[b].item()
            assert rv[b, N - 1].item() == wv[b].item()
            assert (slab_hm[:, wk[b].item(), :] - k_new[b, :, 0, :]).abs().max().item() == 0.0
            assert (slab_hm[:, wv[b].item(), :] - v_new[b, :, 0, :]).abs().max().item() == 0.0

        ws_cu = DecodeWorkspace(B, H, max_len, D, num_splits=splits, device='cuda')
        ws_tr = DecodeWorkspace(B, H, max_len, D, num_splits=max(splits, 4), device='cuda')
        pk_cu = torch.zeros((B, max_len), device='cuda', dtype=torch.float32)
        ms_cu = torch.zeros((B, max_len), device='cuda', dtype=torch.float32)
        pk_tr = torch.zeros((B, max_len), device='cuda', dtype=torch.float32)
        ms_tr = torch.zeros((B, max_len), device='cuda', dtype=torch.float32)

        o_cu = cuda_bf16_decode_attn(q, slab_hm, rk, rv, ll_a, ws_cu, D ** -0.5, pk_cu, ms_cu, max_len)
        o_tr = a2kv_decode_attn(q, slab_sm, rk, rv, ll_a, ws_tr, D ** -0.5, pk_tr, ms_tr, max_len)
        err_o = (o_cu.float() - o_tr.float()).abs().max().item()
        err_pk = (pk_cu - pk_tr).abs().max().item()
        err_ms = (ms_cu - ms_tr).abs().max().item()
        print(f'  Dual-Indir B={B:2d} N={N:4d} splits={splits:2d} | out_err={err_o:.6f} pk_err={err_pk:.6f} ms_err={err_ms:.6f}', flush=True)
        assert err_o < 1e-2 and err_pk < 1e-2 and err_ms < 5e-3

        # Direct contiguous Full KV kernel test
        kc = torch.randn((B, H, max_len, D), device='cuda', dtype=torch.bfloat16)
        vc = torch.randn((B, H, max_len, D), device='cuda', dtype=torch.bfloat16)
        wpos = torch.tensor([N - 1], device='cuda', dtype=torch.int32)
        cuda_bf16_append_direct(k_new, v_new, kc, vc, wpos)
        assert (kc[:, :, N - 1, :] - k_new[:, :, 0, :]).abs().max().item() == 0.0
        assert (vc[:, :, N - 1, :] - v_new[:, :, 0, :]).abs().max().item() == 0.0
        o_fc = cuda_bf16_full_decode_attn(q, kc, vc, ll_a, ws_cu, D ** -0.5)
        o_ft = full_kv_decode_attn(q, kc, vc, ll_a, ws_tr, D ** -0.5)
        err_f = (o_fc.float() - o_ft.float()).abs().max().item()
        print(f'  DirectFull B={B:2d} N={N:4d} splits={splits:2d} | out_err={err_f:.6f}', flush=True)
        assert err_f < 1e-2


@torch.inference_mode()
def test_e2e():
    print('\n=== 2. End-to-End Model Parity, Freed-Weight VRAM & Payload Caps ===', flush=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, trust_remote_code=True, local_files_only=True,
        dtype=torch.bfloat16, attn_implementation='sdpa',
    ).cuda().eval()

    docs = json.loads((EXP50 / 'manifest2197.json').read_text())
    gsm = next(d for d in docs if d['task'] == 'gsm8k' and 300 <= len(d['context_ids']) <= 360)
    ids = torch.tensor([gsm['context_ids']], device='cuda')
    N = ids.shape[1]

    # Reference HuggingFace greedy tokens (33 tokens) BEFORE freeing unpacked weights
    ref_out = model.generate(ids, max_new_tokens=33, do_sample=False)
    ref_toks = ref_out[0, N:].tolist()
    mem_before = torch.cuda.memory_allocated() / 1e6

    packed = PackedOuroBackbone(model, free_unpacked=True)
    mem_after = torch.cuda.memory_allocated() / 1e6
    print(f'  Model VRAM: before pack={mem_before:.1f} MB -> after pack+free={mem_after:.1f} MB (saved {mem_before - mem_after:+.1f} MB)', flush=True)

    # FullKVOuroFastEngine parity
    eng_f = FullKVOuroFastEngine(packed, batch_size=1, max_len=N + 64)
    lg = eng_f.prefill(ids)
    tok = lg[:, -1].argmax(-1, keepdim=True)
    got_f = [tok.item()]
    for _ in range(32):
        lg = eng_f.decode_step(tok)
        tok = lg[:, -1].argmax(-1, keepdim=True)
        got_f.append(tok.item())
    match_f = sum(a == b for a, b in zip(ref_toks, got_f))
    print(f'  Full_KV_Fast vs HF ref: {match_f}/33 exact match', flush=True)
    del eng_f; torch.cuda.empty_cache()

    # A2KV-50% & A2KV-75% parity + strict payload ratio check
    for name, br, tau, W, async_c, stride in [
        ('A2KV50_exact_W1',   0.50, None,  1, False, 1),
        ('A2KV50_async_W32',  0.50, None, 32, True,  4),
        ('A2KV75_async_W32',  0.25, 0.95, 32, True,  4),
    ]:
        eng = A2KVExtremeEngine(packed, batch_size=1, max_len=N + 128,
                                budget_ratio=br, adaptive_tau=tau, precision='bf16',
                                compress_interval=W, async_compress=async_c, stats_stride=stride)
        lg = eng.prefill(ids)
        tok = lg[:, -1].argmax(-1, keepdim=True)
        got = [tok.item()]
        for _ in range(64):
            lg = eng.decode_step(tok)
            tok = lg[:, -1].argmax(-1, keepdim=True)
            got.append(tok.item())
        eng._apply_bg_compression_if_ready(wait=True)
        ratio = eng.resident_kv_bytes() / (768 * 1024 * eng.n)
        match = sum(a == b for a, b in zip(ref_toks, got[:33]))
        print(f'  {name:18s} | match_vs_HF={match:2d}/33 | resident_ratio={ratio:.4f} (cap={br:.2f})', flush=True)
        assert ratio <= br + 1e-4, f'Payload cap violated: {ratio} > {br}'
        eng.close(); del eng; torch.cuda.empty_cache()

    # Cross-batch invariance check at B=28 (exercises NUM_SPLITS=1 DIRECT_OUT path!)
    for B_test in [4, 28]:
        ids_b = ids.repeat(B_test, 1)
        eng = A2KVExtremeEngine(packed, batch_size=B_test, max_len=N + 64,
                                budget_ratio=0.25, adaptive_tau=0.95, precision='bf16',
                                compress_interval=32, async_compress=True, stats_stride=4)
        lg = eng.prefill(ids_b)
        tok = lg[:, -1].argmax(-1, keepdim=True)
        max_diff = 0.0
        for _ in range(35):
            lg = eng.decode_step(tok)
            diff = (lg - lg[0:1]).abs().max().item()
            max_diff = max(max_diff, diff)
            tok = lg[:, -1].argmax(-1, keepdim=True)
        print(f'  Cross-batch invariance B={B_test:2d} (splits={eng.ws.num_splits:2d}) | max_logit_diff={max_diff:.6f}', flush=True)
        assert max_diff < 1e-4
        eng.close(); del eng; torch.cuda.empty_cache()

    # Long-context pinned-streaming prefill parity & multi-request pipeline check (N=2048)
    ids_long = ids.repeat(1, (2048 // N) + 1)[:, :2048].contiguous()
    for name, br, tau in [('Long2K_A2KV50', 0.50, None), ('Long2K_A2KV75', 0.25, 0.95)]:
        e_gpu = A2KVExtremeEngine(packed, batch_size=1, max_len=2048 + 40,
                                  budget_ratio=br, adaptive_tau=tau, precision='bf16',
                                  compress_interval=32, async_compress=True, stats_stride=8)
        lg_gpu = e_gpu._prefill_gpu_short(ids_long)
        e_gpu.n = 2048
        tok_g = lg_gpu[:, -1].argmax(-1, keepdim=True)
        lg_g1 = e_gpu.decode_step(tok_g)
        mask_gpu = e_gpu.req_state[0]['mask'].copy()
        e_gpu.close(); del e_gpu; torch.cuda.empty_cache()

        # Same-B=1 exact parity (same splits=16, same GEMM)
        e_pin1 = A2KVExtremeEngine(packed, batch_size=1, max_len=2048 + 40,
                                   budget_ratio=br, adaptive_tau=tau, precision='bf16',
                                   compress_interval=32, async_compress=True, stats_stride=8)
        lg_p1_pre = e_pin1.prefill(ids_long)
        lg_p1_dec = e_pin1.decode_step(lg_p1_pre[:, -1].argmax(-1, keepdim=True))
        mask_diff_frac = float((e_pin1.req_state[0]['mask'] != mask_gpu).mean())
        diff_pre = (lg_p1_pre - lg_gpu).abs().max().item()
        diff_dec = (lg_p1_dec - lg_g1).abs().max().item()
        e_pin1.close(); del e_pin1; torch.cuda.empty_cache()

        # Pipelined B=2 cross-request invariance + payload cap check
        e_pin2 = A2KVExtremeEngine(packed, batch_size=2, max_len=2048 + 40,
                                   budget_ratio=br, adaptive_tau=tau, precision='bf16',
                                   compress_interval=32, async_compress=True, stats_stride=8)
        lg_p2_pre = e_pin2.prefill(ids_long.repeat(2, 1))
        lg_p2_dec = e_pin2.decode_step(lg_p2_pre[:, -1].argmax(-1, keepdim=True))
        diff_b01 = (lg_p2_dec[0] - lg_p2_dec[1]).abs().max().item()
        ratio = e_pin2.resident_kv_bytes() / (2 * 768 * 1024 * e_pin2.n)
        print(f'  {name:14s} pinned vs GPU | pre_diff={diff_pre:.6f} dec1_diff={diff_dec:.6f} '
              f'mask_diff={mask_diff_frac:.6f} B2_b01_diff={diff_b01:.6f} ratio={ratio:.4f}', flush=True)
        assert diff_pre < 1e-4 and diff_dec <= 0.125 and diff_b01 < 1e-4
        assert mask_diff_frac < 1e-4 and ratio <= br + 0.01
        e_pin2.close(); del e_pin2; torch.cuda.empty_cache()

    print('\nALL PURE-BF16 CHECKS PASSED!', flush=True)


if __name__ == '__main__':
    test_kernels()
    test_e2e()
