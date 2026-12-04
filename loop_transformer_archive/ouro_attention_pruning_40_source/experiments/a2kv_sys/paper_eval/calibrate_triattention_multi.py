"""TriAttention RoPE Query-Statistics Calibrator for ALL 4 Additional Models:
  - ouro_1.4b_thinking (24L x 4Loops, 16H x 128, rope_theta=1e6)
  - ouro_2.6b          (48L x 4Loops, 16H x 128, rope_theta=1e6)
  - ouro_2.6b_thinking (48L x 4Loops, 16H x 128, rope_theta=1e6)
  - huginn_3.5b        (4 Core x 32Loops, 55H x 96, rope_base=50000, interleaved complex RoPE)

Produces `{q_real, q_imag, q_abs, omega}` matching `ouro_tri_calibration.pt` verbatim so
`tri_scores_fast` runs identically across all 5 models. Finishes in ~15 seconds on 1 GPU!
"""
import argparse
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
SYS_DIR = HERE.parent
sys.path.insert(0, str(SYS_DIR))
sys.path.insert(0, str(HERE))

from a2kv_engine import _apply_rope
from datasets import load_dataset as load_orig_dataset
from profile_loopkv_multi import MODEL_REGISTRY, _huginn_apply_rope

CACHE_DIR = HERE / 'data_cache'
CACHE_DIR.mkdir(parents=True, exist_ok=True)


@torch.inference_mode()
def calibrate_model(model_key: str, n_docs: int = 32):
    t0 = time.perf_counter()
    spec = MODEL_REGISTRY[model_key]
    ckpt = spec['path']
    tok = AutoTokenizer.from_pretrained(ckpt, trust_remote_code=True, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        ckpt, trust_remote_code=True, local_files_only=True,
        dtype=torch.bfloat16, attn_implementation='sdpa',
    ).cuda().eval()

    L = spec['num_layers']
    R = spec['num_loops']
    H = spec['num_heads']
    D = spec['head_dim']
    half = D // 2

    q_real = torch.zeros((L, R, H, half), device='cuda', dtype=torch.float64)
    q_imag = torch.zeros((L, R, H, half), device='cuda', dtype=torch.float64)
    q_abs = torch.zeros((L, R, H, half), device='cuda', dtype=torch.float64)
    tot_toks = 0

    items = load_orig_dataset('math500')[:n_docs]
    for idx, it in enumerate(items):
        q_txt = it['raw'].get('doc', {}).get('problem') or tok.decode(it['context_ids'], skip_special_tokens=True)
        if spec['family'] == 'ouro' and spec['thinking']:
            prompt = tok.apply_chat_template([{'role': 'user', 'content': q_txt}], tokenize=False, add_generation_prompt=True, enable_thinking=True)
            ids = tok.encode(prompt, add_special_tokens=False)[:512]
        elif spec['family'] == 'huginn':
            prompt = tok.apply_chat_template([{'role': 'user', 'content': q_txt}], tokenize=False, add_generation_prompt=True)
            ids = tok.encode(prompt, add_special_tokens=False)[:512]
        else:
            ids = list(it['context_ids'])[:512]

        ids_t = torch.tensor([ids], device='cuda', dtype=torch.long)
        N = ids_t.shape[1]
        tot_toks += N

        if spec['family'] == 'ouro':
            ouro = model.model
            pos_ids = torch.arange(N, device='cuda').unsqueeze(0)
            hidden = ouro.embed_tokens(ids_t)
            cos, sin = ouro.rotary_emb(hidden, pos_ids)
            for r in range(R):
                for l in range(L):
                    layer = ouro.layers[l]
                    res = hidden
                    h = layer.input_layernorm(hidden)
                    attn = layer.self_attn
                    q = attn.q_proj(h).view(1, N, H, D).transpose(1, 2)
                    k = attn.k_proj(h).view(1, N, H, D).transpose(1, 2)
                    v = attn.v_proj(h).view(1, N, H, D).transpose(1, 2)
                    # Pre-RoPE query statistics (half-split convention matching Ouro & tri_scores_fast)
                    qf = q[0].float()  # [H, N, D]
                    qr, qi = qf[..., :half], qf[..., half:]
                    q_real[l, r] += qr.sum(dim=1).double()
                    q_imag[l, r] += qi.sum(dim=1).double()
                    q_abs[l, r] += torch.sqrt(qr * qr + qi * qi).sum(dim=1).double()
                    q, k = _apply_rope(q, k, cos, sin)
                    o = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).contiguous().view(1, N, -1)
                    hidden = res + layer.input_layernorm_2(attn.o_proj(o))
                    hidden = hidden + layer.post_attention_layernorm_2(layer.mlp(layer.post_attention_layernorm(hidden)))
                hidden = ouro.norm(hidden)
        else:
            # Huginn-3.5B: interleaved complex RoPE (even=real, odd=imag)
            tr = model.transformer
            cfg = model.config
            freqs = model.freqs_cis[:, :N].to('cuda')
            emb = tr.wte(ids_t) * model.emb_scale
            for blk in tr.prelude:
                h = blk.norm_1(emb)
                q, k, v = blk.attn.Wqkv(h).split(blk.attn.chunks, dim=2)
                q, k, v = q.view(1, N, H, D), k.view(1, N, H, D), v.view(1, N, H, D)
                if cfg.qk_bias:
                    qb, kb = blk.attn.qk_bias.split(1, dim=0)
                    q, k = (q + qb).to(q.dtype), (k + kb).to(k.dtype)
                q, k = _huginn_apply_rope(q, k, freqs)
                y = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True).transpose(1, 2).reshape(1, N, -1).contiguous()
                emb = blk.norm_2(blk.attn.proj(y) + emb)
                emb = blk.norm_4(blk.mlp(blk.norm_3(emb)) + emb)

            torch.manual_seed(idx)
            x = model.initialize_state(emb, scale=1.0)
            for r in range(R):
                x = tr.adapter(torch.cat([x, emb], dim=-1))
                for l, blk in enumerate(tr.core_block):
                    h = blk.norm_1(x)
                    q, k, v = blk.attn.Wqkv(h).split(blk.attn.chunks, dim=2)
                    q, k, v = q.view(1, N, H, D), k.view(1, N, H, D), v.view(1, N, H, D)
                    if cfg.qk_bias:
                        qb, kb = blk.attn.qk_bias.split(1, dim=0)
                        q, k = (q + qb).to(q.dtype), (k + kb).to(k.dtype)
                    qf = q[0].transpose(0, 1).float()  # [H, N, D]
                    qr, qi = qf[..., 0::2], qf[..., 1::2]
                    q_real[l, r] += qr.sum(dim=1).double()
                    q_imag[l, r] += qi.sum(dim=1).double()
                    q_abs[l, r] += torch.sqrt(qr * qr + qi * qi).sum(dim=1).double()
                    q, k = _huginn_apply_rope(q, k, freqs)
                    y = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True).transpose(1, 2).reshape(1, N, -1).contiguous()
                    x = blk.norm_2(blk.attn.proj(y) + x)
                    x = blk.norm_4(blk.mlp(blk.norm_3(x)) + x)

    theta = float(getattr(model.config, 'rope_theta', getattr(model.config, 'rope_base', 1000000.0)))
    omega = 1.0 / (theta ** (torch.arange(0, D, 2, dtype=torch.float32) / float(D)))

    out = dict(
        q_real=(q_real / float(tot_toks)).float().cpu(),
        q_imag=(q_imag / float(tot_toks)).float().cpu(),
        q_abs=(q_abs / float(tot_toks)).float().cpu(),
        omega=omega.float().cpu(),
        interleaved_rope=(spec['family'] == 'huginn'),
    )
    out_path = CACHE_DIR / f'tri_cal_{model_key}.pt'
    torch.save(out, out_path)
    print(f'[TriCal {model_key}] Saved {out_path} ({tot_toks} toks, {time.perf_counter()-t0:.1f}s)', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', type=str, required=True, choices=list(MODEL_REGISTRY.keys()))
    ap.add_argument('--n_docs', type=int, default=32)
    args = ap.parse_args()
    calibrate_model(args.model, n_docs=args.n_docs)


if __name__ == '__main__':
    main()
