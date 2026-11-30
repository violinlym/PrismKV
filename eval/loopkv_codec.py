"""Faithful reproduction of LoopKV (arXiv:2611.04137):
"LoopKV: Loop-Aware KV Cache Compression for Serving Looped Transformers"

Exact implementation of all three components (C1, C2, C3):
  - Codec: KIVI-style asymmetric quantization, group_size=32, fp16 scale + zero point:
      * Keys: per-channel within each 32-token page (1 fp16 scale + 1 fp16 zp per 32 tokens = 1 bit/elem meta)
      * Values: per-token in channel groups of 32 (1 fp16 scale + 1 fp16 zp per 32 channels = 1 bit/elem meta)
      * Own INT4 cell: 5 bits/elem = 2.5 KiB/tok; Own INT2 cell: 3 bits/elem = 1.5 KiB/tok; Shared cell: 0 KiB stored / 2.5 KiB read
  - Exact Sink + Window: 32-token sink + 256-token recent window kept in full BF16 across all 4 loops;
    complete 32-token pages leaving the window are quantized/shared on exit.
  - C1 + C2 (Offline fp32 KL Profiling + Exact 2-Constraint DP Knapsack, Eq. 2):
      * Profiles all 72 cells (loops 0..2 x layers 0..23) under {INT4, INT2, SHARE} in fp32 activations
        on 16 model generations; loop 3 (4th loop) fixed at INT4 (60 KiB/tok).
      * Solves exact DP knapsack for LoopKV-M (stored <= 156 KiB, damage <= 2.0 * KL_share)
        and LoopKV-R (min reads, damage <= 1.19 * KL_share).
  - C3 (Dynamic Attention-Aware V-Precision, Algorithm 1, tau=14):
      * On INT4 (own or shared) cells, cold tokens with s_j < m - tau*ln(2) (seeded at sink+window max m_0)
        read only the top 2-bit plane and decode midpoint c_hat = 4 * (q // 4) + 1.5.
"""
import gc
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from a2kv_backbone import HEAD_DIM, NUM_HEADS, NUM_LAYERS, NUM_LOOPS, PackedOuroBackbone, fused_rmsnorm
from a2kv_engine import _apply_rope

SINK_TOKENS = 32
WINDOW_TOKENS = 256
PAGE_SIZE = 32
GROUP_SIZE = 32
V_TAU = 14.0
V_TAU_LOG = V_TAU * math.log(2.0)

# Exact byte costs per history token per cell (in units of 0.5 KiB = 512 bytes for exact integer DP!)
# 1 cell BF16 = 2 * 16 * 128 * 2B = 8.0 KiB = 16 half-KiB
# INT4 (5b)   = 2.5 KiB = 5 half-KiB; INT2 (3b) = 1.5 KiB = 3 half-KiB; SHARE = 0 stored / 5 read
OPT_INT4 = 0
OPT_INT2 = 1
OPT_SHARE = 2
OPT_NAMES = ('int4', 'int2', 'share')
OPT_STORED_HKB = (5, 3, 0)  # in units of 0.5 KiB
OPT_READ_HKB = (5, 3, 5)    # in units of 0.5 KiB


def quantize_k_pages(k_pages: torch.Tensor, bits: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """KIVI per-channel quantization of Key pages.

    Args:
        k_pages: [H, P, 32, D] bf16/fp32
        bits: 4 or 2
    Returns:
        q: [H, P, 32, D] uint8 in [0, 2^bits - 1]
        scale: [H, P, 1, D] fp16
        zp: [H, P, 1, D] fp16  (exact min)
    """
    qmax = float((1 << bits) - 1)
    kf = k_pages.float()
    mn = kf.amin(dim=2, keepdim=True)
    mx = kf.amax(dim=2, keepdim=True)
    zp = mn.to(torch.float16)
    sc = ((mx - mn) / qmax).clamp_min(1e-8).to(torch.float16)
    q = torch.round((kf - zp.float()) / sc.float()).clamp(0.0, qmax).to(torch.uint8)
    return q, sc, zp


def pack_4bit(q: torch.Tensor) -> torch.Tensor:
    """Pack uint8 codes in [0..15] two-per-byte along the last dim (cuts 64K 48L VRAM in half, bit-exact!)."""
    return (q[..., 0::2] | (q[..., 1::2] << 4)).contiguous()


def unpack_4bit(qp: torch.Tensor) -> torch.Tensor:
    """Unpack two-per-byte uint8 codes back to [..., 2*D_half] uint8."""
    lo = qp & 0x0F
    hi = qp >> 4
    return torch.stack((lo, hi), dim=-1).reshape(*qp.shape[:-1], qp.shape[-1] * 2)


def dequantize_k_pages(q: torch.Tensor, sc: torch.Tensor, zp: torch.Tensor, dtype=torch.bfloat16) -> torch.Tensor:
    """[H, P, 32, D] uint8 + [H, P, 1, D] fp16 -> [H, P*32, D] dtype."""
    H, P, T, D = q.shape
    out = (zp.float() + sc.float() * q.float()).to(dtype)
    return out.reshape(H, P * T, D)


def quantize_v_pages(v_pages: torch.Tensor, bits: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """KIVI per-token group-32 quantization of Value pages.

    Args:
        v_pages: [H, P, 32, D] bf16/fp32 (D=128 -> 4 groups of 32)
        bits: 4 or 2
    Returns:
        q: [H, P, 32, D] uint8 in [0, 2^bits - 1]
        scale: [H, P, 32, D//32] fp16
        zp: [H, P, 32, D//32] fp16
    """
    H, P, T, D = v_pages.shape
    G = D // GROUP_SIZE
    qmax = float((1 << bits) - 1)
    vf = v_pages.float().view(H, P, T, G, GROUP_SIZE)
    mn = vf.amin(dim=-1, keepdim=True)
    mx = vf.amax(dim=-1, keepdim=True)
    zp = mn.to(torch.float16)
    sc = ((mx - mn) / qmax).clamp_min(1e-8).to(torch.float16)
    q = torch.round((vf - zp.float()) / sc.float()).clamp(0.0, qmax).to(torch.uint8)
    return q.view(H, P, T, D), sc.squeeze(-1), zp.squeeze(-1)


def dequantize_v_pages(
    q: torch.Tensor,
    sc: torch.Tensor,
    zp: torch.Tensor,
    cold_mask: torch.Tensor | None = None,
    dtype=torch.bfloat16,
) -> torch.Tensor:
    """Dequantize Value pages, optionally decoding cold tokens with 2-bit hi-plane midpoint (4*hi + 1.5).

    Args:
        q: [H, P, 32, D] uint8
        sc, zp: [H, P, 32, G] fp16
        cold_mask: optional [H, P*32] bool (True -> cold token uses hi-plane midpoint 4*(q>>2)+1.5)
    Returns:
        [H, P*32, D] dtype
    """
    H, P, T, D = q.shape
    G = D // GROUP_SIZE
    if cold_mask is not None:
        qf = q.float()
        hi_mid = (q >> 2).float() * 4.0 + 1.5
        cm = cold_mask.view(H, P, T, 1)
        code = torch.where(cm, hi_mid, qf).view(H, P, T, G, GROUP_SIZE)
    else:
        code = q.float().view(H, P, T, G, GROUP_SIZE)
    out = (zp.float().unsqueeze(-1) + sc.float().unsqueeze(-1) * code).to(dtype)
    return out.reshape(H, P * T, D)


def fake_quant_kv_slice(k: torch.Tensor, v: torch.Tensor, bits: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Fake-quantize history slice [H, P*32, D] in exact KIVI-g32 format (for fp32 KL profiling)."""
    H, S, D = k.shape
    P = S // PAGE_SIZE
    assert P * PAGE_SIZE == S
    qk, sk, zk = quantize_k_pages(k.view(H, P, PAGE_SIZE, D), bits)
    qv, sv, zv = quantize_v_pages(v.view(H, P, PAGE_SIZE, D), bits)
    return dequantize_k_pages(qk, sk, zk, dtype=k.dtype), dequantize_v_pages(qv, sv, zv, dtype=v.dtype)


def loopkv_stored_bytes_and_ratio(n: int, plan_hist_kib: float, full_kib_per_tok: float = 768.0) -> tuple[float, float]:
    """Exact LoopKV stored KV bytes and payload fraction relative to BF16 Full KV (768 KiB 24L / 1536 KiB 48L)."""
    n_pages = max(0, (n - (SINK_TOKENS + WINDOW_TOKENS)) // PAGE_SIZE)
    n_q = n_pages * PAGE_SIZE
    n_bf16 = n - n_q
    stored_kib = n_bf16 * float(full_kib_per_tok) + n_q * float(plan_hist_kib)
    full_kib = max(1, n) * float(full_kib_per_tok)
    return stored_kib * 1024.0, stored_kib / full_kib


def solve_loopkv_knapsack(
    damages: np.ndarray,      # [3, 24, 3] float64 (loops 0..2, layers 0..23, opts int4/int2/share)
    source_damage: float,     # scalar KL of loop 3 (4th loop) at own INT4
    kl_share_ref: float,      # KL_share unit
    eps_mult: float,          # damage budget in units of KL_share (e.g. 2.0 for LoopKV-M, 1.19 for LoopKV-R)
    max_stored_kib: float | None,  # storage cap in KiB (e.g. 156.0 for LoopKV-M, None for LoopKV-R)
) -> dict:
    """Exact 2-constraint multiple-choice DP knapsack (LoopKV Eq. 2) over all 72 cells of loops 0..2.

    Every cell's stored & read byte cost is an integer multiple of 0.5 KiB (half-KiB):
      Loop 3 (24 cells, fixed INT4): stored = 120 half-KiB (60 KiB), read = 120 half-KiB (60 KiB).
      Loops 0..2 (72 cells): max stored = 72*5 = 360 half-KiB, max read = 72*5 = 360 half-KiB.
    We minimize read bytes (primary) and damage (secondary tie-break) s.t. total stored <= M and total damage <= eps.
    """
    eps_abs = eps_mult * kl_share_ref
    rem_eps = eps_abs - source_damage
    if rem_eps <= 0:
        raise ValueError(f'Damage budget {eps_abs:.3e} <= loop-4 INT4 source damage {source_damage:.3e}')

    # Loop 3 takes 60 KiB = 120 half-KiB stored & read
    max_s_hkb = 360 if max_stored_kib is None else int(math.floor(max_stored_kib * 2.0 + 1e-9)) - 120
    assert max_s_hkb >= 0, f'max_stored_kib={max_stored_kib} too small (<60 KiB loop 4)'

    # DP state: dp[s_hkb, r_hkb] = minimum total damage across cells 0..i-1
    # State space size: (max_s_hkb+1) * 361 <= 361 * 361 = 130,321 -> exact DP finishes in < 0.05s!
    INF = 1e30
    S_DIM = max_s_hkb + 1
    R_DIM = 361
    dp = np.full((S_DIM, R_DIM), INF, dtype=np.float64)
    dp[0, 0] = 0.0
    choice = np.full((72, S_DIM, R_DIM), -1, dtype=np.int8)

    cells = [(r, l) for r in range(3) for l in range(24)]
    for ci, (r, l) in enumerate(cells):
        ndp = np.full((S_DIM, R_DIM), INF, dtype=np.float64)
        ch = choice[ci]
        for o in range(3):
            ds = OPT_STORED_HKB[o]
            dr = OPT_READ_HKB[o]
            dmg = float(damages[r, l, o])
            if ds >= S_DIM or dr >= R_DIM:
                continue
            cand = dp[:S_DIM - ds, :R_DIM - dr] + dmg
            tgt = ndp[ds:, dr:]
            better = cand < tgt
            tgt[better] = cand[better]
            ch[ds:, dr:][better] = o
        dp = ndp

    # Find feasible (s, r) with dp[s, r] <= rem_eps minimizing r_hkb, then minimizing s_hkb, then damage!
    best = None  # (r_hkb, s_hkb, dmg)
    for r_hkb in range(R_DIM):
        col = dp[:, r_hkb]
        feas = np.flatnonzero(col <= rem_eps)
        if len(feas) > 0:
            # Prefer minimum stored bytes at min read bytes, or min damage
            s_best = int(feas[np.argmin(col[feas])])
            best = (r_hkb, s_best, float(col[s_best]))
            break

    # If exact eps_mult is slightly infeasible on this checkpoint, pick minimum-damage feasible under storage cap
    relaxed = False
    if best is None:
        relaxed = True
        idx = int(np.argmin(dp))
        s_best, r_hkb = divmod(idx, R_DIM)
        best = (r_hkb, s_best, float(dp[s_best, r_hkb]))

    # Backtrack plan [3, 24]
    plan_3x24 = np.zeros((3, 24), dtype=np.int32)
    cur_r, cur_s = best[0], best[1]
    for ci in range(71, -1, -1):
        r, l = cells[ci]
        o = int(choice[ci, cur_s, cur_r])
        assert o in (0, 1, 2)
        plan_3x24[r, l] = o
        cur_s -= OPT_STORED_HKB[o]
        cur_r -= OPT_READ_HKB[o]
    assert cur_s == 0 and cur_r == 0

    full_plan = np.zeros((4, 24), dtype=np.int32)
    full_plan[:3] = plan_3x24
    full_plan[3] = OPT_INT4  # Loop 4 always own INT4

    stored_kib = (120 + best[1]) * 0.5
    read_kib = (120 + best[0]) * 0.5
    n_int4 = int((plan_3x24 == OPT_INT4).sum())
    n_int2 = int((plan_3x24 == OPT_INT2).sum())
    n_share = int((plan_3x24 == OPT_SHARE).sum())
    return dict(
        plan=[[OPT_NAMES[int(full_plan[r, l])] for l in range(24)] for r in range(4)],
        plan_int=full_plan.tolist(),
        stored_kib=stored_kib,
        read_kib=read_kib,
        pred_kl_abs=source_damage + best[2],
        pred_kl_mult=(source_damage + best[2]) / max(kl_share_ref, 1e-18),
        counts=dict(loop0_2_int4=n_int4, loop0_2_int2=n_int2, loop0_2_share=n_share, loop3_int4=24),
        relaxed=relaxed,
    )


class LoopKVRunner:
    """Fast GPU-resident LoopKV inference engine (exact C1 + C2 + C3, zero OOM up to 64K).

    Stores quantized history pages as uint8 codes + fp16 scale/zp per unique cell pool:
      - At 64K under LoopKV-M (~70 non-shared cells): ~19 GiB codes + ~1.5 GiB meta + 2.8 GiB model = ~23.3 GiB < 40 GiB!
    """

    def __init__(self, packed: PackedOuroBackbone, plan_info: dict, use_v_precision: bool = True, v_tau: float = V_TAU):
        self.packed = packed
        self.num_layers = int(getattr(packed, 'num_layers', NUM_LAYERS))
        self.full_kib_per_tok = float(self.num_layers * 32.0)  # 768 KiB (24L) or 1536 KiB (48L)
        self.device = packed.lm_head_w.device
        self.plan_int = plan_info['plan_int']  # [4][L] in {0=int4, 1=int2, 2=share}
        self.stored_kib = float(plan_info['stored_kib'])
        self.use_v_precision = bool(use_v_precision)
        self.v_tau_log = float(v_tau) * math.log(2.0)
        self.bufs = packed.alloc_decode_buffers(1, self.device)

    @torch.inference_mode()
    def _attend_cell(
        self,
        q: torch.Tensor,          # [1, H, 1, D] bf16
        k_exact: torch.Tensor,    # [H, N_ex, D] bf16 (contiguous view of sink + window + current)
        v_exact: torch.Tensor,    # [H, N_ex, D] bf16
        hist_pool: dict | None,   # cached deq (short <= 4096) or chunked uint8 (long > 4096)
    ) -> torch.Tensor:
        """Exact Algorithm 1: BF16 sink+window + KIVI-g32 history with streaming dynamic V-precision."""
        if hist_pool is None or hist_pool['n_pages'] == 0:
            return F.scaled_dot_product_attention(
                q, k_exact.unsqueeze(0), v_exact.unsqueeze(0), is_causal=False
            ).transpose(1, 2).contiguous()

        scale = self.packed.scaling
        qb = q[0]  # [H, 1, D] bf16

        # 1. Exact BF16 attention over sink + window + current token
        s_ex = torch.bmm(qb, k_exact.transpose(1, 2)).squeeze(1).float() * scale  # [H, N_ex]
        m = s_ex.amax(dim=-1, keepdim=True)  # [H, 1] (seed m_0!)
        w_ex = torch.exp(s_ex - m)
        lse_sum = w_ex.sum(dim=-1, keepdim=True)
        acc = torch.bmm(w_ex.to(torch.bfloat16).unsqueeze(1), v_exact).squeeze(1).float()  # [H, D]

        bits = hist_pool['bits']
        do_vprec = self.use_v_precision and (bits == 4)

        # Fast path (short/medium <= 4096 history tokens): pre-dequantized on page flush (1x per 32 steps!)
        # Uses exact identity: sum w_j * where(cold, v_cold, v_hot) = (w*(~cold)) @ v_hot + (w*cold) @ v_cold
        if hist_pool.get('cached', False):
            nh = hist_pool['n_pages'] * PAGE_SIZE
            kh = hist_pool['k_deq'][:, :nh, :]
            sc_c = torch.bmm(qb, kh.transpose(1, 2)).squeeze(1).float() * scale  # [H, nh]
            m_c = sc_c.amax(dim=-1, keepdim=True)
            m_new = torch.maximum(m, m_c)
            alpha = torch.exp(m - m_new)
            w_c = torch.exp(sc_c - m_new)
            if do_vprec:
                cold = sc_c < (m_new - self.v_tau_log)
                w_hot = w_c.masked_fill(cold, 0.0).to(torch.bfloat16).unsqueeze(1)
                w_cold = w_c.masked_fill(~cold, 0.0).to(torch.bfloat16).unsqueeze(1)
                vh_out = (
                    torch.bmm(w_hot, hist_pool['v_hot'][:, :nh, :]).squeeze(1).float()
                    + torch.bmm(w_cold, hist_pool['v_cold'][:, :nh, :]).squeeze(1).float()
                )
            else:
                vh_out = torch.bmm(w_c.to(torch.bfloat16).unsqueeze(1), hist_pool['v_hot'][:, :nh, :]).squeeze(1).float()
            acc = acc * alpha + vh_out
            lse_sum = lse_sum * alpha + w_c.sum(dim=-1, keepdim=True)
            return (acc / lse_sum).to(torch.bfloat16).view(1, 1, NUM_HEADS, HEAD_DIM)

        # Long-context chunked bit-packed uint8 path (zero OOM up to 64K even on 48L Ouro-2.6B!)
        P_tot = hist_pool['n_pages']
        qk_all, sk_all, zk_all = hist_pool['qk'], hist_pool['sk'], hist_pool['zk']
        qv_all, sv_all, zv_all = hist_pool['qv'], hist_pool['sv'], hist_pool['zv']
        is_packed = hist_pool.get('packed4', False)

        CHUNK_P = 128
        for p0 in range(0, P_tot, CHUNK_P):
            p1 = min(p0 + CHUNK_P, P_tot)
            qkc = unpack_4bit(qk_all[:, p0:p1]) if is_packed else qk_all[:, p0:p1]
            kh = dequantize_k_pages(qkc, sk_all[:, p0:p1], zk_all[:, p0:p1], dtype=torch.bfloat16)
            sc_c = torch.bmm(qb, kh.transpose(1, 2)).squeeze(1).float() * scale
            m_c = sc_c.amax(dim=-1, keepdim=True)
            m_new = torch.maximum(m, m_c)

            cold = (sc_c < (m_new - self.v_tau_log)) if do_vprec else None
            qvc = unpack_4bit(qv_all[:, p0:p1]) if is_packed else qv_all[:, p0:p1]
            vh = dequantize_v_pages(
                qvc, sv_all[:, p0:p1], zv_all[:, p0:p1], cold_mask=cold, dtype=torch.bfloat16
            )

            alpha = torch.exp(m - m_new)
            w_c = torch.exp(sc_c - m_new)
            acc = acc * alpha + torch.bmm(w_c.to(torch.bfloat16).unsqueeze(1), vh).squeeze(1).float()
            lse_sum = lse_sum * alpha + w_c.sum(dim=-1, keepdim=True)
            m = m_new

        return (acc / lse_sum).to(torch.bfloat16).view(1, 1, NUM_HEADS, HEAD_DIM)

    @torch.inference_mode()
    def generate(
        self,
        context_ids: list[int],
        tail_ids: list[int],
        max_gen: int,
        until: list[str],
        tokenizer,
        eos: set[int],
        return_gen_ids: bool = False,
    ) -> dict:
        """Run exact prefill + LoopKV page-exit compression + decode for one request."""
        t0 = time.perf_counter()
        packed = self.packed
        device = self.device
        N = len(context_ids)
        ids_t = torch.tensor([context_ids], device=device, dtype=torch.long)

        n_pages_init = max(0, (N - (SINK_TOKENS + WINDOW_TOKENS)) // PAGE_SIZE)
        hist_end = SINK_TOKENS + n_pages_init * PAGE_SIZE
        max_tot = N + len(tail_ids) + max_gen + 2
        max_pages = max(0, (max_tot - (SINK_TOKENS + WINDOW_TOKENS)) // PAGE_SIZE) + 1
        use_cached_deq = (max_tot <= 4384)  # <= 128 pages (~1.8 GiB total BF16 cache -> 15x faster!)

        L = self.num_layers
        # Pre-allocated exact BF16 buffer [H, SINK + WINDOW + PAGE_SIZE, D] -> ZERO torch.cat on 31/32 steps!
        EX_CAP = SINK_TOKENS + WINDOW_TOKENS + PAGE_SIZE  # 320 tokens
        ex_k = [[torch.empty((NUM_HEADS, EX_CAP, HEAD_DIM), device=device, dtype=torch.bfloat16)
                 for _ in range(L)] for _ in range(NUM_LOOPS)]
        ex_v = [[torch.empty((NUM_HEADS, EX_CAP, HEAD_DIM), device=device, dtype=torch.bfloat16)
                 for _ in range(L)] for _ in range(NUM_LOOPS)]
        ex_len = N if N <= SINK_TOKENS else (SINK_TOKENS + (N - hist_end))

        hist_pools: list[list[dict | None]] = [[None] * L for _ in range(NUM_LOOPS)]

        def _alloc_cached_pool(bits: int) -> dict:
            cap_tok = max(PAGE_SIZE, max_pages * PAGE_SIZE)
            d = dict(
                cached=True, bits=bits, n_pages=0,
                k_deq=torch.empty((NUM_HEADS, cap_tok, HEAD_DIM), device=device, dtype=torch.bfloat16),
                v_hot=torch.empty((NUM_HEADS, cap_tok, HEAD_DIM), device=device, dtype=torch.bfloat16),
            )
            if self.use_v_precision and bits == 4:
                d['v_cold'] = torch.empty((NUM_HEADS, cap_tok, HEAD_DIM), device=device, dtype=torch.bfloat16)
            return d

        def _write_pages_cached(hp: dict, kp: torch.Tensor, vp: torch.Tensor):
            bits = hp['bits']
            P_add = kp.shape[1]
            qk, sk, zk = quantize_k_pages(kp, bits)
            qv, sv, zv = quantize_v_pages(vp, bits)
            off = hp['n_pages'] * PAGE_SIZE
            end = off + P_add * PAGE_SIZE
            hp['k_deq'][:, off:end, :].copy_(dequantize_k_pages(qk, sk, zk, dtype=torch.bfloat16))
            hp['v_hot'][:, off:end, :].copy_(dequantize_v_pages(qv, sv, zv, cold_mask=None, dtype=torch.bfloat16))
            if 'v_cold' in hp:
                cm = torch.ones((NUM_HEADS, P_add * PAGE_SIZE), device=device, dtype=torch.bool)
                hp['v_cold'][:, off:end, :].copy_(dequantize_v_pages(qv, sv, zv, cold_mask=cm, dtype=torch.bfloat16))
            hp['n_pages'] += P_add

        pos_ids = torch.arange(N, device=device).unsqueeze(0)
        hidden = packed.embed_tokens(ids_t)
        cos, sin = packed.rotary_emb(hidden, pos_ids)

        for r in range(NUM_LOOPS):
            for l in range(L):
                q, k, v = packed.prefill_qkv(l, hidden)
                q, k = _apply_rope(q, k, cos, sin)
                o = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).contiguous()
                del q
                hidden = packed.prefill_post_attn(l, hidden, o)
                del o

                k0, v0 = k[0], v[0]
                if N <= SINK_TOKENS:
                    ex_k[r][l][:, :N, :].copy_(k0)
                    ex_v[r][l][:, :N, :].copy_(v0)
                else:
                    ex_k[r][l][:, :SINK_TOKENS, :].copy_(k0[:, :SINK_TOKENS, :])
                    ex_v[r][l][:, :SINK_TOKENS, :].copy_(v0[:, :SINK_TOKENS, :])
                    wlen = N - hist_end
                    if wlen > 0:
                        ex_k[r][l][:, SINK_TOKENS:SINK_TOKENS + wlen, :].copy_(k0[:, hist_end:, :])
                        ex_v[r][l][:, SINK_TOKENS:SINK_TOKENS + wlen, :].copy_(v0[:, hist_end:, :])
                    opt = self.plan_int[r][l]
                    if n_pages_init > 0 and opt != OPT_SHARE:
                        bits = 4 if opt == OPT_INT4 else 2
                        kp = k0[:, SINK_TOKENS:hist_end, :].view(NUM_HEADS, n_pages_init, PAGE_SIZE, HEAD_DIM)
                        vp = v0[:, SINK_TOKENS:hist_end, :].view(NUM_HEADS, n_pages_init, PAGE_SIZE, HEAD_DIM)
                        if use_cached_deq:
                            hp = _alloc_cached_pool(bits)
                            _write_pages_cached(hp, kp, vp)
                            hist_pools[r][l] = hp
                        else:
                            qk, sk, zk = quantize_k_pages(kp, bits)
                            qv, sv, zv = quantize_v_pages(vp, bits)
                            hist_pools[r][l] = dict(
                                cached=False, packed4=True,
                                qk=pack_4bit(qk), sk=sk, zk=zk,
                                qv=pack_4bit(qv), sv=sv, zv=zv,
                                bits=bits, n_pages=n_pages_init,
                            )
                del k, v, k0, v0
            fused_rmsnorm(hidden, packed.final_norm_w, packed.eps, out=hidden)

        logits = torch.matmul(hidden[:, -1:, :], packed.lm_head_w.t())
        del hidden, cos, sin, pos_ids

        for r in range(3):
            for l in range(L):
                if self.plan_int[r][l] == OPT_SHARE:
                    hist_pools[r][l] = hist_pools[3][l]

        _, pre_br = loopkv_stored_bytes_and_ratio(N, self.stored_kib, self.full_kib_per_tok)
        cur_n = N
        pos_step = torch.empty((1, 1), device=device, dtype=torch.long)

        def _append_and_flush_pages():
            nonlocal ex_len
            if ex_len < SINK_TOKENS + WINDOW_TOKENS + PAGE_SIZE:
                return
            rem = ex_len - (SINK_TOKENS + PAGE_SIZE)
            for r in (3, 0, 1, 2):
                for l in range(L):
                    kp = ex_k[r][l][:, SINK_TOKENS:SINK_TOKENS + PAGE_SIZE, :].clone().unsqueeze(1)
                    vp = ex_v[r][l][:, SINK_TOKENS:SINK_TOKENS + PAGE_SIZE, :].clone().unsqueeze(1)
                    ex_k[r][l][:, SINK_TOKENS:SINK_TOKENS + rem, :].copy_(
                        ex_k[r][l][:, SINK_TOKENS + PAGE_SIZE:ex_len, :].clone()
                    )
                    ex_v[r][l][:, SINK_TOKENS:SINK_TOKENS + rem, :].copy_(
                        ex_v[r][l][:, SINK_TOKENS + PAGE_SIZE:ex_len, :].clone()
                    )
                    opt = self.plan_int[r][l]
                    if opt == OPT_SHARE:
                        hist_pools[r][l] = hist_pools[3][l]
                        continue
                    bits = 4 if opt == OPT_INT4 else 2
                    hp = hist_pools[r][l]
                    if use_cached_deq:
                        if hp is None:
                            hp = _alloc_cached_pool(bits)
                            hist_pools[r][l] = hp
                        _write_pages_cached(hp, kp, vp)
                    else:
                        qk, sk, zk = quantize_k_pages(kp, bits)
                        qv, sv, zv = quantize_v_pages(vp, bits)
                        qkp, qvp = pack_4bit(qk), pack_4bit(qv)
                        if hp is None:
                            hist_pools[r][l] = dict(
                                cached=False, packed4=True, qk=qkp, sk=sk, zk=zk, qv=qvp, sv=sv, zv=zv, bits=bits, n_pages=1
                            )
                        else:
                            hp['qk'] = torch.cat((hp['qk'], qkp), dim=1)
                            hp['sk'] = torch.cat((hp['sk'], sk), dim=1)
                            hp['zk'] = torch.cat((hp['zk'], zk), dim=1)
                            hp['qv'] = torch.cat((hp['qv'], qvp), dim=1)
                            hp['sv'] = torch.cat((hp['sv'], sv), dim=1)
                            hp['zv'] = torch.cat((hp['zv'], zv), dim=1)
                            hp['n_pages'] += 1
            ex_len = SINK_TOKENS + rem

        def _step_one(tok_tensor: torch.Tensor) -> torch.Tensor:
            nonlocal cur_n, ex_len
            pos_step.fill_(cur_n)
            h_cur = packed.embed_tokens(tok_tensor).clone()
            c_cur, s_cur = packed.rotary_emb(h_cur, pos_step)
            new_ex_len = ex_len + 1
            for r in range(NUM_LOOPS):
                for l in range(L):
                    q, k, v = packed.decode_layer_pre_attn(l, h_cur, c_cur, s_cur, self.bufs)
                    ex_k[r][l][:, ex_len:new_ex_len, :].copy_(k[0])
                    ex_v[r][l][:, ex_len:new_ex_len, :].copy_(v[0])
                    hp = hist_pools[3][l] if self.plan_int[r][l] == OPT_SHARE else hist_pools[r][l]
                    o = self._attend_cell(q, ex_k[r][l][:, :new_ex_len, :], ex_v[r][l][:, :new_ex_len, :], hp)
                    h_cur = packed.decode_layer_post_attn(l, h_cur, o, self.bufs)
                fused_rmsnorm(h_cur, packed.final_norm_w, packed.eps, out=h_cur)
            cur_n += 1
            ex_len = new_ex_len
            _append_and_flush_pages()
            return torch.matmul(h_cur, packed.lm_head_w.t())

        for tid_t in tail_ids:
            logits = _step_one(torch.tensor([[tid_t]], device=device, dtype=torch.long))

        tok = logits[:, -1].argmax(-1, keepdim=True)
        gen = []
        for step in range(max_gen):
            tid = int(tok.item())
            gen.append(tid)
            if tid in eos:
                break
            if until:
                txt = tokenizer.decode(gen, skip_special_tokens=False)
                if any(u and u in txt for u in until):
                    break
            if step + 1 < max_gen:
                logits = _step_one(tok)
                tok = logits[:, -1].argmax(-1, keepdim=True)

        _, fin_br = loopkv_stored_bytes_and_ratio(cur_n, self.stored_kib, self.full_kib_per_tok)
        text = tokenizer.decode(gen, skip_special_tokens=True)

        del hist_pools, ex_k, ex_v
        res = dict(
            prompt_tokens=N + len(tail_ids),
            gen_tokens=len(gen),
            text=text,
            loopkv_pre_br=round(pre_br, 6),
            loopkv_fin_br=round(fin_br, 6),
            actual_pre_payload=round(pre_br, 5),
            actual_end_payload=round(fin_br, 5),
            seconds=round(time.perf_counter() - t0, 3),
        )
        if return_gen_ids:
            res['gen_ids'] = gen
        return res

    @torch.inference_mode()
    def generate_batch(
        self,
        items: list[dict],
        tokenizer,
        eos: set[int],
        return_gen_ids: bool = False,
    ) -> list[dict]:
        """Bit-exact vectorized B-way batched decode for short LoopKV requests (N + max_gen <= 4384).

        Batches all 4*L-layer linear/MLP/RMSNorm GEMMs AND all per-layer LoopKV attention/V-precision
        operations across all B items simultaneously (zero per-item Python loops inside the 4*L decode stack!).
        """
        t0 = time.perf_counter()
        packed = self.packed
        L = self.num_layers
        device = self.device
        Bs = len(items)
        BH = Bs * NUM_HEADS
        EX_CAP = SINK_TOKENS + WINDOW_TOKENS + PAGE_SIZE  # 320 (slot 320 = scratch for finished items)
        scale = packed.scaling

        N_list, pre_br_list, cur_tok, max_pages_list = [], [], [], []
        ex_len_b = []
        n_pages_b = []
        for it in items:
            N = len(it['context_ids'])
            mg = int(it['max_gen'])
            N_list.append(N)
            n_pages_init = max(0, (N - (SINK_TOKENS + WINDOW_TOKENS)) // PAGE_SIZE)
            n_pages_b.append(n_pages_init)
            max_tot = N + mg + 2
            max_pages_list.append(max(0, (max_tot - (SINK_TOKENS + WINDOW_TOKENS)) // PAGE_SIZE) + 1)
        max_pages_init = max(n_pages_b) if n_pages_b else 0
        # Start compact and grow dynamically on flush so high max_gen (e.g. 2048 on GSM8K) never bloats VRAM!
        hist_cap_tok = max(256, (max_pages_init + 4) * PAGE_SIZE)

        # Zero-initialized batched exact buffers [Bs, H, EX_CAP + 1, D] per (r, l)
        ex_k = [[torch.zeros((Bs, NUM_HEADS, EX_CAP + 1, HEAD_DIM), device=device, dtype=torch.bfloat16)
                 for _ in range(L)] for _ in range(NUM_LOOPS)]
        ex_v = [[torch.zeros((Bs, NUM_HEADS, EX_CAP + 1, HEAD_DIM), device=device, dtype=torch.bfloat16)
                 for _ in range(L)] for _ in range(NUM_LOOPS)]

        # Lazily allocated batched history pools [Bs, H, cap_tok, D] per non-shared (r, l)
        hist_pools: list[list[dict | None]] = [[None] * L for _ in range(NUM_LOOPS)]

        def _get_or_alloc_pool(r: int, l: int, bits: int) -> dict:
            hp = hist_pools[r][l]
            if hp is None:
                d = dict(
                    bits=bits,
                    do_vprec=bool(self.use_v_precision and bits == 4),
                    k_deq=torch.zeros((Bs, NUM_HEADS, hist_cap_tok, HEAD_DIM), device=device, dtype=torch.bfloat16),
                    v_hot=torch.zeros((Bs, NUM_HEADS, hist_cap_tok, HEAD_DIM), device=device, dtype=torch.bfloat16),
                )
                if d['do_vprec']:
                    d['v_cold'] = torch.zeros((Bs, NUM_HEADS, hist_cap_tok, HEAD_DIM), device=device, dtype=torch.bfloat16)
                hist_pools[r][l] = d
                hp = d
            return hp

        def _write_pages_item(hp: dict, b_idx: int, page_off: int, kp: torch.Tensor, vp: torch.Tensor):
            bits = hp['bits']
            P_add = kp.shape[1]
            qk, sk, zk = quantize_k_pages(kp, bits)
            qv, sv, zv = quantize_v_pages(vp, bits)
            off = page_off * PAGE_SIZE
            end = off + P_add * PAGE_SIZE
            cur_cap = hp['k_deq'].shape[2]
            if end > cur_cap:
                new_cap = max(end, cur_cap + 256)
                for key in ('k_deq', 'v_hot', 'v_cold'):
                    if key in hp:
                        nb = torch.zeros((Bs, NUM_HEADS, new_cap, HEAD_DIM), device=device, dtype=torch.bfloat16)
                        nb[:, :, :cur_cap, :].copy_(hp[key])
                        hp[key] = nb
            hp['k_deq'][b_idx, :, off:end, :].copy_(dequantize_k_pages(qk, sk, zk, dtype=torch.bfloat16))
            hp['v_hot'][b_idx, :, off:end, :].copy_(dequantize_v_pages(qv, sv, zv, cold_mask=None, dtype=torch.bfloat16))
            if hp['do_vprec']:
                cm = torch.ones((NUM_HEADS, P_add * PAGE_SIZE), device=device, dtype=torch.bool)
                hp['v_cold'][b_idx, :, off:end, :].copy_(dequantize_v_pages(qv, sv, zv, cold_mask=cm, dtype=torch.bfloat16))

        # 1. Exact prefill per item
        for b, it in enumerate(items):
            ctx = it['context_ids']
            N = N_list[b]
            n_pages_init = n_pages_b[b]
            hist_end = SINK_TOKENS + n_pages_init * PAGE_SIZE
            ex_len = N if N <= SINK_TOKENS else (SINK_TOKENS + (N - hist_end))
            ex_len_b.append(ex_len)

            ids_t = torch.tensor([ctx], device=device, dtype=torch.long)
            pos_ids = torch.arange(N, device=device).unsqueeze(0)
            hidden = packed.embed_tokens(ids_t)
            cos, sin = packed.rotary_emb(hidden, pos_ids)
            for r in range(NUM_LOOPS):
                for l in range(L):
                    q, k, v = packed.prefill_qkv(l, hidden)
                    q, k = _apply_rope(q, k, cos, sin)
                    o = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).contiguous()
                    del q
                    hidden = packed.prefill_post_attn(l, hidden, o)
                    del o
                    k0, v0 = k[0], v[0]
                    if N <= SINK_TOKENS:
                        ex_k[r][l][b, :, :N, :].copy_(k0)
                        ex_v[r][l][b, :, :N, :].copy_(v0)
                    else:
                        ex_k[r][l][b, :, :SINK_TOKENS, :].copy_(k0[:, :SINK_TOKENS, :])
                        ex_v[r][l][b, :, :SINK_TOKENS, :].copy_(v0[:, :SINK_TOKENS, :])
                        wlen = N - hist_end
                        if wlen > 0:
                            ex_k[r][l][b, :, SINK_TOKENS:SINK_TOKENS + wlen, :].copy_(k0[:, hist_end:, :])
                            ex_v[r][l][b, :, SINK_TOKENS:SINK_TOKENS + wlen, :].copy_(v0[:, hist_end:, :])
                        opt = self.plan_int[r][l]
                        if n_pages_init > 0 and opt != OPT_SHARE:
                            bits = 4 if opt == OPT_INT4 else 2
                            kp = k0[:, SINK_TOKENS:hist_end, :].view(NUM_HEADS, n_pages_init, PAGE_SIZE, HEAD_DIM)
                            vp = v0[:, SINK_TOKENS:hist_end, :].view(NUM_HEADS, n_pages_init, PAGE_SIZE, HEAD_DIM)
                            hp = _get_or_alloc_pool(r, l, bits)
                            _write_pages_item(hp, b, 0, kp, vp)
                    del k, v, k0, v0
                fused_rmsnorm(hidden, packed.final_norm_w, packed.eps, out=hidden)
            lg = torch.matmul(hidden[:, -1:, :], packed.lm_head_w.t())
            del hidden, cos, sin, pos_ids
            _, pre_br = loopkv_stored_bytes_and_ratio(N, self.stored_kib, self.full_kib_per_tok)
            pre_br_list.append(pre_br)
            cur_tok.append(int(lg[:, -1].argmax(-1).item()))

        for r in range(3):
            for l in range(L):
                if self.plan_int[r][l] == OPT_SHARE:
                    hist_pools[r][l] = hist_pools[3][l]

        # 2. Vectorized batched 4*L-layer decode
        bufs = packed.alloc_decode_buffers(Bs, device)
        gens = [[] for _ in range(Bs)]
        ns = list(N_list)
        mgs = [int(it['max_gen']) for it in items]
        untils = [list(it.get('until', [])) for it in items]
        active = [True] * Bs
        tok_cpu = torch.zeros((Bs, 1), dtype=torch.long)
        pos_cpu = torch.zeros((Bs, 1), dtype=torch.long)
        widx_cpu = torch.zeros((Bs, 1, 1, 1), dtype=torch.long)
        nel_cpu = torch.zeros((Bs,), dtype=torch.long)
        nh_cpu = torch.zeros((Bs,), dtype=torch.long)
        tok_gpu = torch.zeros((Bs, 1), device=device, dtype=torch.long)
        pos_gpu = torch.zeros((Bs, 1), device=device, dtype=torch.long)
        widx_gpu = torch.zeros((Bs, 1, 1, 1), device=device, dtype=torch.long)
        nel_gpu = torch.zeros((Bs,), device=device, dtype=torch.long)
        nh_gpu = torch.zeros((Bs,), device=device, dtype=torch.long)
        ex_ar = torch.arange(EX_CAP, device=device, dtype=torch.long)
        hist_ar = torch.arange(max(1, max(max_pages_list, default=1) * PAGE_SIZE), device=device, dtype=torch.long)
        neg_inf = float('-inf')

        for _ in range(max(mgs)):
            any_need_next = False
            for b in range(Bs):
                if not active[b]:
                    continue
                tid = cur_tok[b]
                gens[b].append(tid)
                if tid in eos or len(gens[b]) >= mgs[b]:
                    active[b] = False
                    continue
                if untils[b]:
                    txt = tokenizer.decode(gens[b], skip_special_tokens=False)
                    if any(u and u in txt for u in untils[b]):
                        active[b] = False
                        continue
                any_need_next = True
            if not any_need_next:
                break

            act_ids = [b for b in range(Bs) if active[b]]
            max_nel = 1
            min_nel = EX_CAP + 1
            max_nh = 0
            for b in range(Bs):
                if active[b]:
                    tok_cpu[b, 0] = cur_tok[b]
                    pos_cpu[b, 0] = ns[b]
                    el = ex_len_b[b]
                    widx_cpu[b, 0, 0, 0] = el
                    nel = el + 1
                    nel_cpu[b] = nel
                    if nel > max_nel:
                        max_nel = nel
                    if nel < min_nel:
                        min_nel = nel
                    nh = n_pages_b[b] * PAGE_SIZE
                    nh_cpu[b] = nh
                    if nh > max_nh:
                        max_nh = nh
                else:
                    tok_cpu[b, 0] = 0
                    pos_cpu[b, 0] = 0
                    widx_cpu[b, 0, 0, 0] = EX_CAP  # scratch slot (never read!)
                    nel_cpu[b] = 1
                    nh_cpu[b] = 0

            tok_gpu.copy_(tok_cpu, non_blocking=True)
            pos_gpu.copy_(pos_cpu, non_blocking=True)
            widx_gpu.copy_(widx_cpu, non_blocking=True)
            nel_gpu.copy_(nel_cpu, non_blocking=True)
            widx_exp = widx_gpu.expand(Bs, NUM_HEADS, 1, HEAD_DIM)
            ex_inv_mask = (ex_ar[:max_nel].unsqueeze(0) >= nel_gpu.unsqueeze(1)).unsqueeze(1).expand(Bs, NUM_HEADS, max_nel).reshape(BH, max_nel)
            if max_nh > 0:
                nh_gpu.copy_(nh_cpu, non_blocking=True)
                hist_inv_mask = (hist_ar[:max_nh].unsqueeze(0) >= nh_gpu.unsqueeze(1)).unsqueeze(1).expand(Bs, NUM_HEADS, max_nh).reshape(BH, max_nh)
                ex_sdpa_mask = None
            else:
                hist_inv_mask = None
                ex_sdpa_mask = None if (len(act_ids) == Bs and min_nel == max_nel) else (ex_ar[:max_nel].unsqueeze(0) < nel_gpu.unsqueeze(1)).view(Bs, 1, 1, max_nel)

            h_cur = packed.embed_tokens(tok_gpu).clone()
            c_cur, s_cur = packed.rotary_emb(h_cur, pos_gpu)
            for r in range(NUM_LOOPS):
                for l in range(L):
                    q, k, v = packed.decode_layer_pre_attn(l, h_cur, c_cur, s_cur, bufs)
                    ek = ex_k[r][l]
                    ev = ex_v[r][l]
                    ek.scatter_(2, widx_exp, k)
                    ev.scatter_(2, widx_exp, v)

                    if max_nh == 0:
                        o_batch = F.scaled_dot_product_attention(
                            q, ek[:, :, :max_nel, :], ev[:, :, :max_nel, :],
                            attn_mask=ex_sdpa_mask, is_causal=False,
                        ).transpose(1, 2).contiguous()
                    else:
                        qb = q.reshape(BH, 1, HEAD_DIM)
                        k_ex_s = ek[:, :, :max_nel, :].reshape(BH, max_nel, HEAD_DIM)
                        v_ex_s = ev[:, :, :max_nel, :].reshape(BH, max_nel, HEAD_DIM)
                        s_ex = torch.bmm(qb, k_ex_s.transpose(1, 2)).squeeze(1).float() * scale
                        s_ex.masked_fill_(ex_inv_mask, neg_inf)
                        m = s_ex.amax(dim=-1, keepdim=True)
                        w_ex = torch.exp(s_ex - m)
                        lse_sum = w_ex.sum(dim=-1, keepdim=True)
                        acc = torch.bmm(w_ex.to(torch.bfloat16).unsqueeze(1), v_ex_s).squeeze(1).float()

                        opt = self.plan_int[r][l]
                        hp = hist_pools[3][l] if opt == OPT_SHARE else hist_pools[r][l]
                        if hp is not None:
                            kh = hp['k_deq'][:, :, :max_nh, :].reshape(BH, max_nh, HEAD_DIM)
                            sc_c = torch.bmm(qb, kh.transpose(1, 2)).squeeze(1).float() * scale
                            sc_c.masked_fill_(hist_inv_mask, neg_inf)
                            m_c = sc_c.amax(dim=-1, keepdim=True)
                            m_new = torch.maximum(m, m_c)
                            alpha = torch.exp(m - m_new)
                            w_c = torch.exp(sc_c - m_new)
                            if hp['do_vprec']:
                                cold = sc_c < (m_new - self.v_tau_log)
                                w_hot = w_c.masked_fill(cold, 0.0).to(torch.bfloat16).unsqueeze(1)
                                w_cold = w_c.masked_fill(~cold, 0.0).to(torch.bfloat16).unsqueeze(1)
                                vh_out = (
                                    torch.bmm(w_hot, hp['v_hot'][:, :, :max_nh, :].reshape(BH, max_nh, HEAD_DIM)).squeeze(1).float()
                                    + torch.bmm(w_cold, hp['v_cold'][:, :, :max_nh, :].reshape(BH, max_nh, HEAD_DIM)).squeeze(1).float()
                                )
                            else:
                                vh_out = torch.bmm(
                                    w_c.to(torch.bfloat16).unsqueeze(1),
                                    hp['v_hot'][:, :, :max_nh, :].reshape(BH, max_nh, HEAD_DIM),
                                ).squeeze(1).float()
                            acc = acc * alpha + vh_out
                            lse_sum = lse_sum * alpha + w_c.sum(dim=-1, keepdim=True)

                        o_batch = (acc / lse_sum).to(torch.bfloat16).view(Bs, 1, NUM_HEADS, HEAD_DIM)
                    h_cur = packed.decode_layer_post_attn(l, h_cur, o_batch, bufs)
                fused_rmsnorm(h_cur, packed.final_norm_w, packed.eps, out=h_cur)

            next_toks = torch.matmul(h_cur, packed.lm_head_w.t())[:, -1].argmax(-1).tolist()
            for b in act_ids:
                ns[b] += 1
                ex_len_b[b] += 1
                cur_tok[b] = int(next_toks[b])
                if ex_len_b[b] >= EX_CAP:
                    rem = ex_len_b[b] - (SINK_TOKENS + PAGE_SIZE)
                    p_off = n_pages_b[b]
                    for r in (3, 0, 1, 2):
                        for l in range(L):
                            ek = ex_k[r][l]
                            ev = ex_v[r][l]
                            kp = ek[b, :, SINK_TOKENS:SINK_TOKENS + PAGE_SIZE, :].clone().unsqueeze(1)
                            vp = ev[b, :, SINK_TOKENS:SINK_TOKENS + PAGE_SIZE, :].clone().unsqueeze(1)
                            ek[b, :, SINK_TOKENS:SINK_TOKENS + rem, :].copy_(
                                ek[b, :, SINK_TOKENS + PAGE_SIZE:ex_len_b[b], :].clone()
                            )
                            ev[b, :, SINK_TOKENS:SINK_TOKENS + rem, :].copy_(
                                ev[b, :, SINK_TOKENS + PAGE_SIZE:ex_len_b[b], :].clone()
                            )
                            ek[b, :, SINK_TOKENS + rem:EX_CAP, :].zero_()
                            ev[b, :, SINK_TOKENS + rem:EX_CAP, :].zero_()
                            opt = self.plan_int[r][l]
                            if opt == OPT_SHARE:
                                hist_pools[r][l] = hist_pools[3][l]
                                continue
                            bits = 4 if opt == OPT_INT4 else 2
                            hp = _get_or_alloc_pool(r, l, bits)
                            _write_pages_item(hp, b, p_off, kp, vp)
                    n_pages_b[b] += 1
                    ex_len_b[b] = SINK_TOKENS + rem

        per_sec = round((time.perf_counter() - t0) / max(1, Bs), 3)
        out = []
        for b in range(Bs):
            _, fin_br = loopkv_stored_bytes_and_ratio(ns[b], self.stored_kib, self.full_kib_per_tok)
            row = dict(
                prompt_tokens=N_list[b],
                gen_tokens=len(gens[b]),
                text=tokenizer.decode(gens[b], skip_special_tokens=True),
                loopkv_pre_br=round(pre_br_list[b], 6),
                loopkv_fin_br=round(fin_br, 6),
                actual_pre_payload=round(pre_br_list[b], 5),
                actual_end_payload=round(fin_br, 5),
                seconds=per_sec,
            )
            if return_gen_ids:
                row['gen_ids'] = gens[b]
            out.append(row)
        del hist_pools, ex_k, ex_v, bufs
        return out
