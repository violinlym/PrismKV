"""Unified Offline fp32 Single-Cell KL Profiler & Exact 2-Constraint DP Knapsack for LoopKV (arXiv:2611.04137)
across ALL 4 Additional Campaign Models:
  - ouro_1.4b_thinking : 24L x 4 Loops (16H x 128), LoopKV-M cap = 156.0 KiB/tok (20.31%)
  - ouro_2.6b          : 48L x 4 Loops (16H x 128), LoopKV-M cap = 312.0 KiB/tok (20.31%)
  - ouro_2.6b_thinking : 48L x 4 Loops (16H x 128), LoopKV-M cap = 312.0 KiB/tok (20.31%)
  - huginn_3.5b        : 2 Prelude + 4x32 Core + 2 Coda (55H x 96), LoopKV §5.7 / Table 18 (tau=10)

Generates 16 model-authentic MATH-500 calibration trajectories if not cached, profiles every compressible
(loop, layer) cell under {INT4, INT2, SHARE(last_loop INT4)} in exact fp32 activations, solves exact
multiple-choice DP knapsack Eq. (2), and saves `paper_eval/data_cache/loopkv_<model>_plan.json`.
"""
import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
SYS_DIR = HERE.parent
sys.path.insert(0, str(SYS_DIR))
sys.path.insert(0, str(HERE))

from a2kv_engine import _apply_rope
from datasets import load_dataset as load_orig_dataset
from loopkv_codec import (
    OPT_INT2,
    OPT_INT4,
    OPT_NAMES,
    OPT_READ_HKB,
    OPT_SHARE,
    OPT_STORED_HKB,
    PAGE_SIZE,
    SINK_TOKENS,
    WINDOW_TOKENS,
    fake_quant_kv_slice,
)

CKPT_ROOT = HERE / 'checkpoints'
CACHE_DIR = HERE / 'data_cache'
CACHE_DIR.mkdir(parents=True, exist_ok=True)

MODEL_REGISTRY = {
    'ouro_1.4b_thinking': dict(
        path=CKPT_ROOT / 'ouro_1.4b_thinking', family='ouro', thinking=True,
        num_layers=24, num_loops=4, num_heads=16, head_dim=128,
        unit_bytes=512.0, max_stored_units=312,  # 312 * 0.5 KiB = 156.0 KiB/tok (20.31% of 768 KiB)
    ),
    'ouro_2.6b': dict(
        path=CKPT_ROOT / 'ouro_2.6b', family='ouro', thinking=False,
        num_layers=48, num_loops=4, num_heads=16, head_dim=128,
        unit_bytes=512.0, max_stored_units=624,  # 624 * 0.5 KiB = 312.0 KiB/tok (20.31% of 1536 KiB)
    ),
    'ouro_2.6b_thinking': dict(
        path=CKPT_ROOT / 'ouro_2.6b_thinking', family='ouro', thinking=True,
        num_layers=48, num_loops=4, num_heads=16, head_dim=128,
        unit_bytes=512.0, max_stored_units=624,  # 312.0 KiB/tok
    ),
    'huginn_3.5b': dict(
        path=CKPT_ROOT / 'huginn_3.5b', family='huginn', thinking=False,
        num_layers=4, num_loops=32, num_heads=55, head_dim=96,
        # 1 cell BF16 = 2*55*96*2B = 21120 B; 1 unit = 1 bit/elem = 1320 B (INT4=5u, INT2=3u, SHARE=0u stored/5u read)
        # 132 total layers (2 Pre + 128 Core + 2 Coda) = 132*16 = 2112 units BF16.
        # Pre(2)+Coda(2) kept BF16 = 4*16 = 64 units; Loop 31 (4 core) fixed INT4 = 20 units.
        # Target LoopKV-M 20.31% of 2112 units = 429 units total -> 365 units across 128 core cells (345 across 124)!
        unit_bytes=1320.0, max_stored_units=365,
    ),
}


def solve_general_loopkv_knapsack(
    damages: np.ndarray,        # [R_comp, L, 3] float64 (loops 0..R-2, layers 0..L-1, opts int4/int2/share)
    source_damage: float,       # scalar KL of last loop (fixed INT4)
    kl_share_ref: float,        # KL_share normalization unit
    eps_mult: float,            # damage budget in units of KL_share (e.g. 2.0 for LoopKV-M)
    max_stored_units: int | None,  # storage cap in 1-bit/elem cell units across ALL R*L core cells (incl. last loop)
    unit_bytes: float,
) -> dict:
    """Exact 2-constraint multiple-choice DP knapsack (LoopKV Eq. 2) for arbitrary (R, L)."""
    R_comp, L, _ = damages.shape
    R_tot = R_comp + 1
    n_cells = R_comp * L
    last_loop_units = L * 5  # Last loop (L cells) fixed at own INT4 (5 units/cell)

    eps_abs = eps_mult * kl_share_ref
    rem_eps = eps_abs - source_damage
    if rem_eps <= 0:
        rem_eps = 1e-12

    max_s = (n_cells * 5) if max_stored_units is None else max(0, int(max_stored_units) - last_loop_units)
    max_r = n_cells * 5
    S_DIM = max_s + 1
    R_DIM = max_r + 1

    # When state space is large (e.g. 48L -> 144 cells, S<=400, R<=720 -> 288k states), exact DP still runs in <0.25s!
    INF = 1e30
    dp = np.full((S_DIM, R_DIM), INF, dtype=np.float64)
    dp[0, 0] = 0.0
    choice = np.full((n_cells, S_DIM, R_DIM), -1, dtype=np.int8)

    cells = [(r, l) for r in range(R_comp) for l in range(L)]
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

    best = None
    for r_u in range(R_DIM):
        col = dp[:, r_u]
        feas = np.flatnonzero(col <= rem_eps)
        if len(feas) > 0:
            s_best = int(feas[np.argmin(col[feas])])
            best = (r_u, s_best, float(col[s_best]))
            break

    relaxed = False
    if best is None:
        relaxed = True
        idx = int(np.argmin(dp))
        s_best, r_u = divmod(idx, R_DIM)
        best = (r_u, s_best, float(dp[s_best, r_u]))

    plan_comp = np.zeros((R_comp, L), dtype=np.int32)
    cur_r, cur_s = best[0], best[1]
    for ci in range(n_cells - 1, -1, -1):
        r, l = cells[ci]
        o = int(choice[ci, cur_s, cur_r])
        assert o in (0, 1, 2)
        plan_comp[r, l] = o
        cur_s -= OPT_STORED_HKB[o]
        cur_r -= OPT_READ_HKB[o]
    assert cur_s == 0 and cur_r == 0

    full_plan = np.zeros((R_tot, L), dtype=np.int32)
    full_plan[:R_comp] = plan_comp
    full_plan[R_comp] = OPT_INT4

    stored_kib = (last_loop_units + best[1]) * unit_bytes / 1024.0
    read_kib = (last_loop_units + best[0]) * unit_bytes / 1024.0
    return dict(
        plan=[[OPT_NAMES[int(full_plan[r, l])] for l in range(L)] for r in range(R_tot)],
        plan_int=full_plan.tolist(),
        stored_kib=round(stored_kib, 3),
        read_kib=round(read_kib, 3),
        stored_units=int(last_loop_units + best[1]),
        read_units=int(last_loop_units + best[0]),
        pred_kl_abs=source_damage + best[2],
        pred_kl_mult=(source_damage + best[2]) / max(kl_share_ref, 1e-18),
        counts=dict(
            comp_int4=int((plan_comp == OPT_INT4).sum()),
            comp_int2=int((plan_comp == OPT_INT2).sum()),
            comp_share=int((plan_comp == OPT_SHARE).sum()),
            last_loop_int4=L,
        ),
        relaxed=relaxed,
    )


def kl_exact_vs_approx(ref_logp: torch.Tensor, approx_logits: torch.Tensor) -> float:
    p = ref_logp.exp()
    approx_logp = F.log_softmax(approx_logits.float(), dim=-1)
    return float((p * (ref_logp - approx_logp)).sum(dim=-1).clamp_min(0.0).mean().item())


@torch.inference_mode()
def build_calibration_docs(model_key: str, n_docs: int = 16) -> list[list[int]]:
    """Generate or load 16 model-authentic MATH-500 calibration trajectories (N in [640, 1024])."""
    cache_path = CACHE_DIR / f'loopkv_cal_docs_{model_key}.json'
    if cache_path.exists():
        docs = json.loads(cache_path.read_text())
        if len(docs) >= n_docs:
            return docs[:n_docs]

    spec = MODEL_REGISTRY[model_key]
    ckpt = spec['path']
    tok = AutoTokenizer.from_pretrained(ckpt, trust_remote_code=True, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        ckpt, trust_remote_code=True, local_files_only=True,
        dtype=torch.bfloat16, attn_implementation='sdpa',
    ).cuda().eval()

    math_items = load_orig_dataset('math500')
    docs = []
    for it in math_items[:120]:
        q_txt = it['raw'].get('doc', {}).get('problem') or it['raw'].get('prompt', '')
        if not q_txt:
            q_txt = tok.decode(it['context_ids'], skip_special_tokens=True)
        if spec['family'] == 'ouro' and spec['thinking']:
            msgs = [{'role': 'user', 'content': f'{q_txt}\nPlease reason step by step, and put your final answer within \\boxed{{}}.'}]
            prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True)
            ids = tok.encode(prompt, add_special_tokens=False)
        elif spec['family'] == 'huginn':
            msgs = [{'role': 'user', 'content': f'{q_txt}\nSolve step by step.'}]
            prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            ids = tok.encode(prompt, add_special_tokens=False)
        else:
            # Ouro-2.6B base uses exact same tokenizer as Ouro-1.4B!
            ids = list(it['context_ids'])

        inp = torch.tensor([ids], device='cuda', dtype=torch.long)
        need_new = max(128, min(768, 960 - len(ids)))
        if spec['family'] == 'huginn':
            torch.manual_seed(0)
            out = model.generate(
                inp, max_new_tokens=need_new, do_sample=False,
                pad_token_id=tok.pad_token_id or tok.eos_token_id,
            )[0].tolist()
        else:
            out = model.generate(
                inp, max_new_tokens=need_new, do_sample=False,
                pad_token_id=tok.eos_token_id,
            )[0].tolist()

        if len(out) >= 640:
            docs.append(out[:1024])
            print(f'  [cal {model_key}] collected {len(docs)}/{n_docs} (len={len(docs[-1])})', flush=True)
        if len(docs) >= n_docs:
            break

    del model
    torch.cuda.empty_cache()
    assert len(docs) >= n_docs, f'Only collected {len(docs)}/{n_docs} calibration docs for {model_key}'
    cache_path.write_text(json.dumps(docs))
    return docs


@torch.inference_mode()
def forward_ouro_fp32_override(model_fp32, input_ids, override_fn, num_layers, num_loops, num_heads, head_dim,
                               w_eval=128, base_kv=None, need_base_kv=False):
    ouro = model_fp32.model
    N = input_ids.shape[1]
    device = input_ids.device
    n_pages = max(0, (N - (SINK_TOKENS + WINDOW_TOKENS)) // PAGE_SIZE)
    hist_end = SINK_TOKENS + n_pages * PAGE_SIZE
    q_start = max(hist_end, N - w_eval)
    q_len = N - q_start

    pos_ids = torch.arange(N, device=device).unsqueeze(0)
    hidden = ouro.embed_tokens(input_ids).float()
    cos, sin = ouro.rotary_emb(hidden, pos_ids)
    cos, sin = cos.float(), sin.float()
    qp = torch.arange(q_start, N, device=device)[:, None]
    kp = torch.arange(N, device=device)[None, :]
    causal_q = (kp <= qp)
    saved_kv = [[None] * num_layers for _ in range(num_loops)] if need_base_kv else None

    if base_kv is None:
        for r in range(num_loops):
            for l in range(num_layers):
                layer = ouro.layers[l]
                res = hidden
                h = layer.input_layernorm(hidden)
                attn = layer.self_attn
                q = attn.q_proj(h).view(1, N, num_heads, head_dim).transpose(1, 2)
                k = attn.k_proj(h).view(1, N, num_heads, head_dim).transpose(1, 2)
                v = attn.v_proj(h).view(1, N, num_heads, head_dim).transpose(1, 2)
                q, k = _apply_rope(q, k, cos, sin)
                if need_base_kv:
                    saved_kv[r][l] = (k[0].clone(), v[0].clone())
                o = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).contiguous().view(1, N, -1)
                hidden = res + layer.input_layernorm_2(attn.o_proj(o))
                hidden = hidden + layer.post_attention_layernorm_2(layer.mlp(layer.post_attention_layernorm(hidden)))
            hidden = ouro.norm(hidden)
        return model_fp32.lm_head(hidden[:, q_start:, :]).float()[0], saved_kv

    hidden_q = hidden[:, q_start:, :].contiguous()
    cos_q, sin_q = cos[:, q_start:, :], sin[:, q_start:, :]
    for r in range(num_loops):
        for l in range(num_layers):
            layer = ouro.layers[l]
            res = hidden_q
            h = layer.input_layernorm(hidden_q)
            attn = layer.self_attn
            q = attn.q_proj(h).view(1, q_len, num_heads, head_dim).transpose(1, 2)
            k_suf = attn.k_proj(h).view(1, q_len, num_heads, head_dim).transpose(1, 2)
            v_suf = attn.v_proj(h).view(1, q_len, num_heads, head_dim).transpose(1, 2)
            q, k_suf = _apply_rope(q, k_suf, cos_q, sin_q)
            k_pre, v_pre = base_kv[r][l]
            ov = override_fn(r, l)
            if ov is not None:
                kh_ov, vh_ov = ov
                k_all = torch.cat((k_pre[:, :SINK_TOKENS, :], kh_ov, k_pre[:, hist_end:q_start, :], k_suf[0]), dim=1)
                v_all = torch.cat((v_pre[:, :SINK_TOKENS, :], vh_ov, v_pre[:, hist_end:q_start, :], v_suf[0]), dim=1)
            else:
                k_all = torch.cat((k_pre[:, :q_start, :], k_suf[0]), dim=1)
                v_all = torch.cat((v_pre[:, :q_start, :], v_suf[0]), dim=1)
            o = F.scaled_dot_product_attention(
                q, k_all.unsqueeze(0), v_all.unsqueeze(0), attn_mask=causal_q
            ).transpose(1, 2).contiguous().view(1, q_len, -1)
            hidden_q = res + layer.input_layernorm_2(attn.o_proj(o))
            hidden_q = hidden_q + layer.post_attention_layernorm_2(layer.mlp(layer.post_attention_layernorm(hidden_q)))
        hidden_q = ouro.norm(hidden_q)
    return model_fp32.lm_head(hidden_q).float()[0], None


def _huginn_apply_rope(q, k, freqs_cis):
    """q, k: [B, S, H, D]; freqs_cis: [1, S, 1, D//2, 2]. Matches raven_modeling_minimal.py verbatim."""
    qk_r2 = torch.cat([q, k], dim=2).unflatten(dim=-1, sizes=(-1, 2)).float()
    rot = torch.stack([
        qk_r2[..., 0] * freqs_cis[..., 0] - qk_r2[..., 1] * freqs_cis[..., 1],
        qk_r2[..., 1] * freqs_cis[..., 0] + qk_r2[..., 0] * freqs_cis[..., 1],
    ], dim=-1).flatten(3)
    return torch.split(rot.type_as(q), q.shape[2], dim=2)


@torch.inference_mode()
def forward_huginn_fp32_override(model_fp32, input_ids, init_state, override_fn,
                                 w_eval=128, base_cache=None, need_base_cache=False):
    """Exact fp32 Huginn-3.5B forward pass supporting suffix-only history overrides on any (r, l) core cell."""
    tr = model_fp32.transformer
    cfg = model_fp32.config
    N = input_ids.shape[1]
    R = cfg.mean_recurrence          # 32
    L_core = cfg.n_layers_in_recurrent_block  # 4
    H = cfg.num_attention_heads      # 55
    D = cfg.head_dim                 # 96
    device = input_ids.device

    n_pages = max(0, (N - (SINK_TOKENS + WINDOW_TOKENS)) // PAGE_SIZE)
    hist_end = SINK_TOKENS + n_pages * PAGE_SIZE
    q_start = max(hist_end, N - w_eval)
    q_len = N - q_start
    freqs_all = model_fp32.freqs_cis[:, :N].to(device)
    freqs_q = freqs_all[:, q_start:]
    qp = torch.arange(q_start, N, device=device)[:, None]
    kp = torch.arange(N, device=device)[None, :]
    causal_q = (kp <= qp)

    def _sandwich_full(block, x, freqs):
        h = block.norm_1(x)
        q, k, v = block.attn.Wqkv(h).split(block.attn.chunks, dim=2)
        q = q.view(1, N, H, D)
        k = k.view(1, N, H, D)
        v = v.view(1, N, H, D)
        if cfg.qk_bias:
            qb, kb = block.attn.qk_bias.split(1, dim=0)
            q, k = q + qb, k + kb
        q, k = _huginn_apply_rope(q, k, freqs)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(1, N, -1).contiguous()
        x = block.norm_2(block.attn.proj(y) + x)
        x = block.norm_4(block.mlp(block.norm_3(x)) + x)
        return x, (k[0].clone(), v[0].clone())

    def _sandwich_suffix(block, x_q, freqs_s, kv_pre, ov):
        h = block.norm_1(x_q)
        q, ks, vs = block.attn.Wqkv(h).split(block.attn.chunks, dim=2)
        q = q.view(1, q_len, H, D)
        ks = ks.view(1, q_len, H, D)
        vs = vs.view(1, q_len, H, D)
        if cfg.qk_bias:
            qb, kb = block.attn.qk_bias.split(1, dim=0)
            q, ks = q + qb, ks + kb
        q, ks = _huginn_apply_rope(q, ks, freqs_s)
        q, ks, vs = q.transpose(1, 2), ks.transpose(1, 2), vs.transpose(1, 2)
        k_pre, v_pre = kv_pre
        if ov is not None:
            kh_ov, vh_ov = ov
            k_all = torch.cat((k_pre[:, :SINK_TOKENS, :], kh_ov, k_pre[:, hist_end:q_start, :], ks[0]), dim=1)
            v_all = torch.cat((v_pre[:, :SINK_TOKENS, :], vh_ov, v_pre[:, hist_end:q_start, :], vs[0]), dim=1)
        else:
            k_all = torch.cat((k_pre[:, :q_start, :], ks[0]), dim=1)
            v_all = torch.cat((v_pre[:, :q_start, :], vs[0]), dim=1)
        y = F.scaled_dot_product_attention(
            q, k_all.unsqueeze(0), v_all.unsqueeze(0), attn_mask=causal_q
        ).transpose(1, 2).reshape(1, q_len, -1).contiguous()
        x_q = block.norm_2(block.attn.proj(y) + x_q)
        x_q = block.norm_4(block.mlp(block.norm_3(x_q)) + x_q)
        return x_q

    if base_cache is None:
        emb = tr.wte(input_ids).float() * model_fp32.emb_scale
        pre_kv = []
        for blk in tr.prelude:
            emb, kv = _sandwich_full(blk, emb, freqs_all)
            pre_kv.append(kv)
        x = init_state.clone()
        core_kv = [[None] * L_core for _ in range(R)]
        for r in range(R):
            x = tr.adapter(torch.cat([x, emb], dim=-1))
            for l, blk in enumerate(tr.core_block):
                x, kv = _sandwich_full(blk, x, freqs_all)
                core_kv[r][l] = kv
        x = tr.ln_f(x)
        coda_kv = []
        for blk in tr.coda:
            x, kv = _sandwich_full(blk, x, freqs_all)
            coda_kv.append(kv)
        x = tr.ln_f(x)
        logits = model_fp32.lm_head(x[:, q_start:, :]).float()[0]
        cache = dict(emb_q=emb[:, q_start:, :].contiguous(), pre_kv=pre_kv, core_kv=core_kv, coda_kv=coda_kv) if need_base_cache else None
        return logits, cache

    # Suffix-only fast pass (prelude is untouched -> reuse emb_q directly!)
    emb_q = base_cache['emb_q']
    x_q = init_state[:, q_start:, :].clone()
    for r in range(R):
        x_q = tr.adapter(torch.cat([x_q, emb_q], dim=-1))
        for l, blk in enumerate(tr.core_block):
            x_q = _sandwich_suffix(blk, x_q, freqs_q, base_cache['core_kv'][r][l], override_fn(r, l))
    x_q = tr.ln_f(x_q)
    for ci, blk in enumerate(tr.coda):
        x_q = _sandwich_suffix(blk, x_q, freqs_q, base_cache['coda_kv'][ci], None)
    x_q = tr.ln_f(x_q)
    return model_fp32.lm_head(x_q).float()[0], None


@torch.inference_mode()
def run_worker(model_key: str, worker_id: int, num_workers: int, out_dir: Path, n_docs: int):
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    spec = MODEL_REGISTRY[model_key]
    docs = json.loads((CACHE_DIR / f'loopkv_cal_docs_{model_key}.json').read_text())[:n_docs]

    model = AutoModelForCausalLM.from_pretrained(
        spec['path'], trust_remote_code=True, local_files_only=True,
        dtype=torch.float32, attn_implementation='sdpa',
    ).cuda().eval()

    R = spec['num_loops']
    L = spec['num_layers']
    my_doc_ids = [i for i in range(len(docs)) if i % num_workers == worker_id]

    for di in my_doc_ids:
        dst = out_dir / f'doc_{di:02d}.json'
        if dst.exists():
            continue
        t0 = time.perf_counter()
        seq = docs[di]
        N = len(seq)
        n_pages = max(0, (N - (SINK_TOKENS + WINDOW_TOKENS)) // PAGE_SIZE)
        hist_end = SINK_TOKENS + n_pages * PAGE_SIZE
        ids_t = torch.tensor([seq], device='cuda', dtype=torch.long)

        if spec['family'] == 'ouro':
            ref_logits, base_kv = forward_ouro_fp32_override(
                model, ids_t, lambda r, l: None, L, R, spec['num_heads'], spec['head_dim'],
                w_eval=128, need_base_kv=True,
            )
            ref_logp = F.log_softmax(ref_logits.float(), dim=-1)
            q4_kv = [[None] * L for _ in range(R)]
            q2_kv = [[None] * L for _ in range(R)]
            for r in range(R):
                for l in range(L):
                    kh = base_kv[r][l][0][:, SINK_TOKENS:hist_end, :]
                    vh = base_kv[r][l][1][:, SINK_TOKENS:hist_end, :]
                    q4_kv[r][l] = fake_quant_kv_slice(kh, vh, 4)
                    if r < R - 1:
                        q2_kv[r][l] = fake_quant_kv_slice(kh, vh, 2)

            lg_sh, _ = forward_ouro_fp32_override(
                model, ids_t,
                lambda r, l: (base_kv[R - 1][l][0][:, SINK_TOKENS:hist_end, :], base_kv[R - 1][l][1][:, SINK_TOKENS:hist_end, :]) if r == R - 2 else None,
                L, R, spec['num_heads'], spec['head_dim'], w_eval=128, base_kv=base_kv,
            )
            kl_share = kl_exact_vs_approx(ref_logp, lg_sh)

            lg_src, _ = forward_ouro_fp32_override(
                model, ids_t,
                lambda r, l: q4_kv[R - 1][l] if r == R - 1 else None,
                L, R, spec['num_heads'], spec['head_dim'], w_eval=128, base_kv=base_kv,
            )
            src_dmg = kl_exact_vs_approx(ref_logp, lg_src)

            dmg = np.zeros((R - 1, L, 3), dtype=np.float64)
            for r in range(R - 1):
                for l in range(L):
                    for o, kv_ov in ((OPT_INT4, q4_kv[r][l]), (OPT_INT2, q2_kv[r][l]), (OPT_SHARE, q4_kv[R - 1][l])):
                        lg_c, _ = forward_ouro_fp32_override(
                            model, ids_t,
                            lambda rr, ll, _r=r, _l=l, _ov=kv_ov: _ov if (rr == _r and ll == _l) else None,
                            L, R, spec['num_heads'], spec['head_dim'], w_eval=128, base_kv=base_kv,
                        )
                        dmg[r, l, o] = kl_exact_vs_approx(ref_logp, lg_c)
            del base_kv, q4_kv, q2_kv
        else:
            # Huginn-3.5B (R=32, L=4 core blocks, deterministic latent init seeded by doc_idx)
            torch.manual_seed(di)
            emb0 = model.transformer.wte(ids_t).float() * model.emb_scale
            init_state = model.initialize_state(emb0, scale=1.0)
            del emb0
            ref_logits, base_cache = forward_huginn_fp32_override(
                model, ids_t, init_state, lambda r, l: None, w_eval=128, need_base_cache=True,
            )
            ref_logp = F.log_softmax(ref_logits.float(), dim=-1)
            core_kv = base_cache['core_kv']
            q4_kv = [[None] * L for _ in range(R)]
            q2_kv = [[None] * L for _ in range(R)]
            for r in range(R):
                for l in range(L):
                    kh = core_kv[r][l][0][:, SINK_TOKENS:hist_end, :]
                    vh = core_kv[r][l][1][:, SINK_TOKENS:hist_end, :]
                    q4_kv[r][l] = fake_quant_kv_slice(kh, vh, 4)
                    if r < R - 1:
                        q2_kv[r][l] = fake_quant_kv_slice(kh, vh, 2)

            lg_sh, _ = forward_huginn_fp32_override(
                model, ids_t, init_state,
                lambda r, l: (core_kv[R - 1][l][0][:, SINK_TOKENS:hist_end, :], core_kv[R - 1][l][1][:, SINK_TOKENS:hist_end, :]) if r == R - 2 else None,
                w_eval=128, base_cache=base_cache,
            )
            kl_share = kl_exact_vs_approx(ref_logp, lg_sh)

            lg_src, _ = forward_huginn_fp32_override(
                model, ids_t, init_state,
                lambda r, l: q4_kv[R - 1][l] if r == R - 1 else None,
                w_eval=128, base_cache=base_cache,
            )
            src_dmg = kl_exact_vs_approx(ref_logp, lg_src)

            dmg = np.zeros((R - 1, L, 3), dtype=np.float64)
            for r in range(R - 1):
                for l in range(L):
                    for o, kv_ov in ((OPT_INT4, q4_kv[r][l]), (OPT_INT2, q2_kv[r][l]), (OPT_SHARE, q4_kv[R - 1][l])):
                        lg_c, _ = forward_huginn_fp32_override(
                            model, ids_t, init_state,
                            lambda rr, ll, _r=r, _l=l, _ov=kv_ov: _ov if (rr == _r and ll == _l) else None,
                            w_eval=128, base_cache=base_cache,
                        )
                        dmg[r, l, o] = kl_exact_vs_approx(ref_logp, lg_c)
            del base_cache, q4_kv, q2_kv, init_state

        rec = dict(
            doc_idx=di, N=N, n_pages=n_pages,
            kl_share=kl_share, source_damage=src_dmg, damages=dmg.tolist(),
            seconds=round(time.perf_counter() - t0, 2),
        )
        tmp = dst.with_suffix('.tmp')
        tmp.write_text(json.dumps(rec))
        tmp.replace(dst)
        print(f'  [W{worker_id}] {model_key} LoopKV doc {di:02d} (N={N}): KL_share={kl_share:.3e}, src={src_dmg:.3e} ({rec["seconds"]}s)', flush=True)
        torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', type=str, required=True, choices=list(MODEL_REGISTRY.keys()))
    ap.add_argument('--n_docs', type=int, default=16)
    ap.add_argument('--gpus', type=str, default='0,1,2,3,4,5,6,7')
    ap.add_argument('--worker', type=int, default=-1)
    ap.add_argument('--workers', type=int, default=8)
    args = ap.parse_args()

    out_dir = CACHE_DIR / f'loopkv_profile_docs_{args.model}'
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.worker >= 0:
        run_worker(args.model, args.worker, args.workers, out_dir, args.n_docs)
        return

    gpu_list = [g.strip() for g in args.gpus.split(',') if g.strip()]
    # Build 16 calibration docs on first GPU if not cached
    os.environ['CUDA_VISIBLE_DEVICES'] = gpu_list[0]
    build_calibration_docs(args.model, n_docs=args.n_docs)

    t0 = time.perf_counter()
    procs = []
    for w, gid in enumerate(gpu_list):
        env = os.environ.copy()
        env['CUDA_VISIBLE_DEVICES'] = gid
        env['OPENBLAS_NUM_THREADS'] = '1'
        env['MKL_NUM_THREADS'] = '1'
        procs.append(subprocess.Popen(
            [sys.executable, __file__, '--model', args.model, '--n_docs', str(args.n_docs),
             '--worker', str(w), '--workers', str(len(gpu_list))],
            env=env,
        ))
    codes = [p.wait() for p in procs]
    if any(codes):
        raise RuntimeError(f'LoopKV multi-model profiler failed: {codes}')

    spec = MODEL_REGISTRY[args.model]
    recs = [json.loads((out_dir / f'doc_{di:02d}.json').read_text()) for di in range(args.n_docs)]
    kl_share_mean = float(np.mean([r['kl_share'] for r in recs]))
    src_dmg_mean = float(np.mean([r['source_damage'] for r in recs]))
    dmg_mean = np.mean([np.array(r['damages'], dtype=np.float64) for r in recs], axis=0)

    plan_m = solve_general_loopkv_knapsack(
        dmg_mean, src_dmg_mean, kl_share_mean, eps_mult=2.0,
        max_stored_units=spec['max_stored_units'], unit_bytes=spec['unit_bytes'],
    )
    plan_r = solve_general_loopkv_knapsack(
        dmg_mean, src_dmg_mean, kl_share_mean, eps_mult=1.19,
        max_stored_units=None, unit_bytes=spec['unit_bytes'],
    )
    # Per-loop share damage profile (for paper figure comparing Ouro Loop-0 vs Huginn Last-Loop sensitivity!)
    per_loop_share_kl = [round(float(dmg_mean[r, :, OPT_SHARE].sum() / max(kl_share_mean, 1e-18)), 3) for r in range(dmg_mean.shape[0])]

    plan_out = dict(
        model=args.model,
        n_docs=len(recs),
        num_layers=spec['num_layers'],
        num_loops=spec['num_loops'],
        kl_share_mean=kl_share_mean,
        source_damage_mean=src_dmg_mean,
        per_loop_share_kl_mult=per_loop_share_kl,
        damages_mean=dmg_mean.tolist(),
        loopkv_m=plan_m,
        loopkv_r=plan_r,
        elapsed_seconds=round(time.perf_counter() - t0, 1),
    )
    out_path = CACHE_DIR / f'loopkv_{args.model}_plan.json'
    out_path.write_text(json.dumps(plan_out, indent=2) + '\n')
    print(f'\n=== LoopKV {args.model} Profile & Knapsack Done ({time.perf_counter()-t0:.1f}s) ===')
    print(f'  KL_share = {kl_share_mean:.4e}, Last-Loop INT4 = {src_dmg_mean:.4e} ({src_dmg_mean/max(kl_share_mean,1e-18):.3f}x)')
    print(f'  Per-loop SHARE KL mult (r=0..{dmg_mean.shape[0]-1}): {per_loop_share_kl}')
    print(f'  LoopKV-M : stored={plan_m["stored_kib"]:.1f} KiB/tok, read={plan_m["read_kib"]:.1f} KiB/tok, counts={plan_m["counts"]}')
    print(f'  Saved -> {out_path}')


if __name__ == '__main__':
    main()
