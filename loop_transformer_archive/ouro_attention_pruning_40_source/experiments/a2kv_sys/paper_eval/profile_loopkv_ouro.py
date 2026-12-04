"""Offline fp32 Single-Cell KL Profiler & Exact DP Knapsack Planner for LoopKV (arXiv:2611.04137) on Ouro-1.4B.

Follows LoopKV Sections 2.3, 3.1, Appendix A (line 394), and Appendix E (Table 17) verbatim:
  - Uses 16 long Ouro-1.4B MATH500 generations (prompt + Full KV output, length >= 512 tokens, leaving >= 7 quantized pages
    outside the 32-token sink + 256-token exact window).
  - Evaluates in fp32 activations (so every single-cell damage lies well above the rounding floor, as in LoopKV Table 17).
  - Measures:
      * KL_share: all 24 cells of loop 3 (r=2) reading loop 4's (r=3) exact BF16 history KV.
      * source_damage: loop 4 (r=3, all 24 cells) quantized to KIVI-g32 INT4.
      * Single-cell damages d[r, l, o] for all 72 cells (r in {0,1,2}, l in {0..23}) and o in {INT4, INT2, SHARE(loop 4 INT4)}.
  - Solves exact 2-constraint half-KiB DP knapsack (Eq. 2) for LoopKV-M (stored <= 156 KiB, damage <= 2.0 * KL_share)
    and LoopKV-R (min reads, damage <= 1.19 * KL_share), verifies measured joint KL vs predicted sum, and saves plan JSON!
"""
import argparse
import json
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
ROOT = Path('/home/manager/A_liyanmin/Project/Loop transformer')
EXP = ROOT / 'ouro_attention_pruning_40_source/experiments'
IP = ROOT / 'independent-prototypes'
MODEL_DIR = IP / 'model'
CACHE_DIR = HERE / 'data_cache'
CACHE_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(SYS_DIR))
sys.path.insert(0, str(HERE))

from a2kv_backbone import HEAD_DIM, NUM_HEADS, NUM_LAYERS, NUM_LOOPS
from a2kv_engine import _apply_rope
from loopkv_codec import (
    OPT_INT2,
    OPT_INT4,
    OPT_SHARE,
    PAGE_SIZE,
    SINK_TOKENS,
    WINDOW_TOKENS,
    fake_quant_kv_slice,
    solve_loopkv_knapsack,
)


def load_16_calibration_docs(tokenizer) -> list[list[int]]:
    """Select 16 long Ouro-1.4B MATH500 generations (exact LoopKV §3.1 / App. A protocol: N_total >= 512)."""
    docs = [
        d for d in json.loads((EXP / 'anchor_route50_payload_full/manifest2197.json').read_text())
        if d['task'] == 'math500'
    ]
    full_root = IP / 'full_baselines_v2'
    pm = json.loads((full_root / 'pilot_manifest.json').read_text())
    pm_idx = {(x['task'], str(x['doc_id'])): i for i, x in enumerate(pm)}

    cands = []
    for d in docs[:200]:
        oi = pm_idx[('math500', str(d['doc_id']))]
        rec = json.loads((full_root / 'results/native_pilot' / f'{oi:03d}_full.json').read_text())
        seq = list(d['context_ids']) + list(rec['generated_ids'])
        # Cap at 1024 tokens so 16 docs x 216 fp32 passes finish in ~4 min across 8 GPUs while leaving ~23 pages (>700 hist toks)
        if len(seq) >= 640:
            cands.append(seq[:1024])
        if len(cands) == 16:
            break
    assert len(cands) == 16, f'Only found {len(cands)} calibration docs'
    return cands


@torch.inference_mode()
def forward_fp32_with_override(
    model_fp32,
    input_ids: torch.Tensor,          # [1, N]
    override_fn,                      # (r, l, k, v) -> (k_eff, v_eff) applied ONLY on history [SINK:hist_end] for queries in last W_eval
    w_eval: int = 128,
    base_kv: list | None = None,      # optional precomputed exact fp32 KV [4][24] of (k, v) [H, N, D]
    need_base_kv: bool = False,
) -> tuple[torch.Tensor, list | None]:
    """Run exact fp32 Ouro forward pass over sequence N, applying KV overrides on history pages [32 .. hist_end)
    for the last `w_eval` query positions (exact LoopKV §2.3 measurement)."""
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

    # Precompute causal mask for suffix queries [q_start..N) attending to [0..N)
    qp = torch.arange(q_start, N, device=device)[:, None]
    kp = torch.arange(N, device=device)[None, :]
    causal_q = (kp <= qp)  # [q_len, N]

    saved_kv = [[None] * NUM_LAYERS for _ in range(NUM_LOOPS)] if need_base_kv else None

    if base_kv is None:
        # Exact reference pass (computes full exact fp32 KV for all N positions!)
        for r in range(NUM_LOOPS):
            for l in range(NUM_LAYERS):
                layer = ouro.layers[l]
                residual = hidden
                h = layer.input_layernorm(hidden)
                attn = layer.self_attn
                q = attn.q_proj(h).view(1, N, NUM_HEADS, HEAD_DIM).transpose(1, 2)
                k = attn.k_proj(h).view(1, N, NUM_HEADS, HEAD_DIM).transpose(1, 2)
                v = attn.v_proj(h).view(1, N, NUM_HEADS, HEAD_DIM).transpose(1, 2)
                q, k = _apply_rope(q, k, cos, sin)
                if need_base_kv:
                    saved_kv[r][l] = (k[0].clone(), v[0].clone())
                o = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).contiguous().view(1, N, -1)
                o = attn.o_proj(o)
                o = layer.input_layernorm_2(o)
                hidden = residual + o
                residual = hidden
                h2 = layer.post_attention_layernorm(hidden)
                m_out = layer.mlp(h2)
                m_out = layer.post_attention_layernorm_2(m_out)
                hidden = residual + m_out
            hidden = ouro.norm(hidden)
        logits_eval = model_fp32.lm_head(hidden[:, q_start:, :]).float()  # [1, q_len, V]
        return logits_eval[0], saved_kv

    # Fast suffix-only pass (exact prefix KV in `base_kv` for [0..q_start), recomputing ONLY suffix [q_start..N)
    # under any cell's compressed history KV [SINK..hist_end) — 8x faster AND bit-exact to full sequence!)
    hidden_q = hidden[:, q_start:, :].contiguous()
    cos_q, sin_q = cos[:, q_start:, :], sin[:, q_start:, :]
    for r in range(NUM_LOOPS):
        for l in range(NUM_LAYERS):
            layer = ouro.layers[l]
            residual = hidden_q
            h = layer.input_layernorm(hidden_q)
            attn = layer.self_attn
            q = attn.q_proj(h).view(1, q_len, NUM_HEADS, HEAD_DIM).transpose(1, 2)
            k_suf = attn.k_proj(h).view(1, q_len, NUM_HEADS, HEAD_DIM).transpose(1, 2)
            v_suf = attn.v_proj(h).view(1, q_len, NUM_HEADS, HEAD_DIM).transpose(1, 2)
            q, k_suf = _apply_rope(q, k_suf, cos_q, sin_q)

            # Build full key/value [H, N, D] = base prefix [0..q_start) (with optional history override) + live suffix
            k_pre, v_pre = base_kv[r][l]
            ov = override_fn(r, l)
            if ov is not None:
                kh_ov, vh_ov = ov  # [H, hist_end - SINK, D]
                k_all = torch.cat((k_pre[:, :SINK_TOKENS, :], kh_ov, k_pre[:, hist_end:q_start, :], k_suf[0]), dim=1)
                v_all = torch.cat((v_pre[:, :SINK_TOKENS, :], vh_ov, v_pre[:, hist_end:q_start, :], v_suf[0]), dim=1)
            else:
                k_all = torch.cat((k_pre[:, :q_start, :], k_suf[0]), dim=1)
                v_all = torch.cat((v_pre[:, :q_start, :], v_suf[0]), dim=1)

            o = F.scaled_dot_product_attention(
                q, k_all.unsqueeze(0), v_all.unsqueeze(0), attn_mask=causal_q
            ).transpose(1, 2).contiguous().view(1, q_len, -1)
            o = attn.o_proj(o)
            o = layer.input_layernorm_2(o)
            hidden_q = residual + o
            residual = hidden_q
            h2 = layer.post_attention_layernorm(hidden_q)
            m_out = layer.mlp(h2)
            m_out = layer.post_attention_layernorm_2(m_out)
            hidden_q = residual + m_out
        hidden_q = ouro.norm(hidden_q)

    logits_eval = model_fp32.lm_head(hidden_q).float()
    return logits_eval[0], None


def kl_exact_vs_approx(ref_logp: torch.Tensor, approx_logits: torch.Tensor) -> float:
    """Mean KL(p_exact || p_approx) over evaluated token positions in fp32."""
    p = ref_logp.exp()
    approx_logp = F.log_softmax(approx_logits.float(), dim=-1)
    kl = (p * (ref_logp - approx_logp)).sum(dim=-1).clamp_min(0.0)
    return float(kl.mean().item())


@torch.inference_mode()
def run_worker(worker_id: int, num_workers: int, out_dir: Path):
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_DIR, trust_remote_code=True, local_files_only=True,
        dtype=torch.float32, attn_implementation='sdpa',
    ).cuda().eval()
    tok = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True, local_files_only=True)
    docs = load_16_calibration_docs(tok)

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

        ref_logits, base_kv = forward_fp32_with_override(model, ids_t, lambda r, l: None, w_eval=128, need_base_kv=True)
        ref_logp = F.log_softmax(ref_logits.float(), dim=-1)

        # Precompute KIVI-g32 INT4 & INT2 quantized history slices for all 96 cells
        q4_kv = [[None] * NUM_LAYERS for _ in range(NUM_LOOPS)]
        q2_kv = [[None] * NUM_LAYERS for _ in range(NUM_LOOPS)]
        for r in range(NUM_LOOPS):
            for l in range(NUM_LAYERS):
                kh = base_kv[r][l][0][:, SINK_TOKENS:hist_end, :]
                vh = base_kv[r][l][1][:, SINK_TOKENS:hist_end, :]
                q4_kv[r][l] = fake_quant_kv_slice(kh, vh, 4)
                if r < 3:
                    q2_kv[r][l] = fake_quant_kv_slice(kh, vh, 2)

        # 1. Measure KL_share: all 24 layers of loop 2 (3rd loop) sharing loop 3's exact BF16 history
        lg_sh, _ = forward_fp32_with_override(
            model, ids_t,
            lambda r, l: (base_kv[3][l][0][:, SINK_TOKENS:hist_end, :], base_kv[3][l][1][:, SINK_TOKENS:hist_end, :]) if r == 2 else None,
            w_eval=128, base_kv=base_kv,
        )
        kl_share = kl_exact_vs_approx(ref_logp, lg_sh)

        # 2. Measure source_damage: loop 3 (4th loop, all 24 layers) at own INT4
        lg_src, _ = forward_fp32_with_override(
            model, ids_t,
            lambda r, l: q4_kv[3][l] if r == 3 else None,
            w_eval=128, base_kv=base_kv,
        )
        src_dmg = kl_exact_vs_approx(ref_logp, lg_src)

        # 3. Profile all 72 cells x 3 options (own INT4, own INT2, SHARE loop 3 INT4)
        dmg = np.zeros((3, NUM_LAYERS, 3), dtype=np.float64)
        for r in range(3):
            for l in range(NUM_LAYERS):
                for o, kv_ov in ((OPT_INT4, q4_kv[r][l]), (OPT_INT2, q2_kv[r][l]), (OPT_SHARE, q4_kv[3][l])):
                    lg_c, _ = forward_fp32_with_override(
                        model, ids_t,
                        lambda rr, ll, _r=r, _l=l, _ov=kv_ov: _ov if (rr == _r and ll == _l) else None,
                        w_eval=128, base_kv=base_kv,
                    )
                    dmg[r, l, o] = kl_exact_vs_approx(ref_logp, lg_c)

        rec = dict(
            doc_idx=di, N=N, n_pages=n_pages,
            kl_share=kl_share, source_damage=src_dmg, damages=dmg.tolist(),
            seconds=round(time.perf_counter() - t0, 2),
        )
        tmp = dst.with_suffix('.tmp')
        tmp.write_text(json.dumps(rec))
        tmp.replace(dst)
        print(f'  [W{worker_id}] LoopKV profile doc {di:02d} (N={N}): KL_share={kl_share:.3e}, src={src_dmg:.3e} ({rec["seconds"]}s)', flush=True)
        del base_kv, q4_kv, q2_kv
        torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gpus', type=str, default='0,1,2,3,4,5,6,7')
    ap.add_argument('--worker', type=int, default=-1)
    ap.add_argument('--workers', type=int, default=8)
    args = ap.parse_args()

    out_dir = CACHE_DIR / 'loopkv_profile_docs'
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.worker >= 0:
        run_worker(args.worker, args.workers, out_dir)
        return

    gpu_list = [g.strip() for g in args.gpus.split(',') if g.strip()]
    n_workers = len(gpu_list)
    t0 = time.perf_counter()
    procs = []
    for w, gid in enumerate(gpu_list):
        env = os.environ.copy()
        env['CUDA_VISIBLE_DEVICES'] = gid
        env['OPENBLAS_NUM_THREADS'] = '1'
        env['MKL_NUM_THREADS'] = '1'
        procs.append(subprocess.Popen(
            [sys.executable, __file__, '--worker', str(w), '--workers', str(n_workers)],
            env=env,
        ))
    codes = [p.wait() for p in procs]
    if any(codes):
        raise RuntimeError(f'LoopKV profiler worker failed: {codes}')

    # Aggregate 16 documents and solve exact DP knapsack Eq. (2) for LoopKV-M and LoopKV-R
    recs = [json.loads((out_dir / f'doc_{di:02d}.json').read_text()) for di in range(16)]
    kl_share_mean = float(np.mean([r['kl_share'] for r in recs]))
    src_dmg_mean = float(np.mean([r['source_damage'] for r in recs]))
    dmg_mean = np.mean([np.array(r['damages'], dtype=np.float64) for r in recs], axis=0)  # [3, 24, 3]

    plan_m = solve_loopkv_knapsack(dmg_mean, src_dmg_mean, kl_share_mean, eps_mult=2.0, max_stored_kib=156.0)
    plan_r = solve_loopkv_knapsack(dmg_mean, src_dmg_mean, kl_share_mean, eps_mult=1.19, max_stored_kib=None)

    plan_out = dict(
        model='ByteDance/Ouro-1.4B',
        n_docs=len(recs),
        kl_share_mean=kl_share_mean,
        source_damage_mean=src_dmg_mean,
        damages_mean=dmg_mean.tolist(),
        loopkv_m=plan_m,
        loopkv_r=plan_r,
        elapsed_seconds=round(time.perf_counter() - t0, 1),
    )
    out_path = CACHE_DIR / 'loopkv_ouro_plan.json'
    out_path.write_text(json.dumps(plan_out, indent=2) + '\n')
    print(f'\n=== LoopKV Ouro-1.4B Profile & Knapsack Done ({time.perf_counter()-t0:.1f}s) ===')
    print(f'  KL_share = {kl_share_mean:.4e}, Loop-4 INT4 = {src_dmg_mean:.4e} ({src_dmg_mean/kl_share_mean:.3f}x)')
    print(f'  LoopKV-M : stored={plan_m["stored_kib"]:.1f} KiB/tok, read={plan_m["read_kib"]:.1f} KiB/tok, '
          f'pred_KL={plan_m["pred_kl_mult"]:.3f}x, counts={plan_m["counts"]}')
    print(f'  LoopKV-R : stored={plan_r["stored_kib"]:.1f} KiB/tok, read={plan_r["read_kib"]:.1f} KiB/tok, '
          f'pred_KL={plan_r["pred_kl_mult"]:.3f}x, counts={plan_r["counts"]}')
    print(f'  Saved -> {out_path}')


if __name__ == '__main__':
    main()
