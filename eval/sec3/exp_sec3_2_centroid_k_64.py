"""Exact 64-sample Centroid-K probe (matching exp_sec3_2_logit_kl.py & exp_sec3_2_probes.py verbatim)
for Ouro-1.4B and Ouro-2.6B on the identical 64 GSM8K sequences (27,288 tokens, seed=42, max_seq=512).

Computes BOTH:
  - End-to-end Teacher-Forcing: State Drift (1 - cos), Logit KL (nat), Top-1 Match (%), Gen KL/Top-1
  - Layer/Head Attention Frobenius: Raw Err, Attn-Weight Err, Attn-Output Err, Norm Ratio
for `centroid_k_full_v` (plus `exact_k_m1_full_v` for completeness), and merges directly into
the saved 64-sample JSONs!
"""
import argparse
import json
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

from a2kv_backbone import HEAD_DIM, NUM_HEADS, NUM_LOOPS, PackedOuroBackbone, fused_rmsnorm
from a2kv_engine import _apply_rope
from datasets import MODEL_DIR as OURO_14B_DIR
from exp_sec3_2_logit_kl import _causal_past_attn, _load_64_sequences, _select_exact_k_approx
from profile_loopkv_multi import MODEL_REGISTRY

OUT_DIR = HERE / 'sec3_probes'


@torch.inference_mode()
def run_one(model_key: str, num_samples: int = 64, seed: int = 42, max_seq: int = 512):
    t0 = time.perf_counter()
    ckpt = str(OURO_14B_DIR) if model_key == 'ouro_1.4b' else MODEL_REGISTRY[model_key]['path']
    tok = AutoTokenizer.from_pretrained(ckpt, trust_remote_code=True, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        ckpt, trust_remote_code=True, local_files_only=True,
        dtype=torch.bfloat16, attn_implementation='sdpa',
    ).cuda().eval()
    packed = PackedOuroBackbone(model, free_unpacked=True)
    L = int(packed.num_layers)
    dev = torch.device('cuda')
    scaling = float(packed.scaling)

    seqs = _load_64_sequences(model_key, tok, num_samples, seed, max_seq)
    print(f'[{model_key}] Loaded {len(seqs)} sequences (tot_tok={sum(len(s[0]) for s in seqs)})', flush=True)

    CONFIGS = ['centroid_k_full_v', 'exact_k_m1_full_v']
    st = {
        c: dict(
            k_drift=0.0, raw_err=0.0, attn_w_err=0.0, attn_o_err=0.0, norm_ratio=0.0,
            kl_sum=0.0, top1_sum=0.0, n_tok=0,
            kl_gen_sum=0.0, top1_gen_sum=0.0, n_gen_tok=0,
            n_lr=0,
        )
        for c in CONFIGS
    }

    for si, (ids, prompt_len) in enumerate(seqs):
        N = len(ids)
        ids_t = torch.tensor([ids], device=dev, dtype=torch.long)
        pos_ids = torch.arange(N, device=dev).unsqueeze(0)
        h_emb = packed.embed_tokens(ids_t)
        cos, sin = packed.rotary_emb(h_emb, pos_ids)

        tril_full = torch.tril(torch.ones((N, N), device=dev, dtype=torch.bool))
        tril_strict = torch.tril(torch.ones((N, N), device=dev, dtype=torch.bool), diagonal=-1)
        diag_mask = torch.eye(N, device=dev, dtype=torch.bool)

        Q_full = [torch.empty((NUM_LOOPS, NUM_HEADS, N, HEAD_DIM), device=dev, dtype=torch.bfloat16) for _ in range(L)]
        K_full = [torch.empty((NUM_LOOPS, NUM_HEADS, N, HEAD_DIM), device=dev, dtype=torch.bfloat16) for _ in range(L)]
        V_full = [torch.empty((NUM_LOOPS, NUM_HEADS, N, HEAD_DIM), device=dev, dtype=torch.bfloat16) for _ in range(L)]
        W_full = [torch.empty((NUM_LOOPS, NUM_HEADS, N), device=dev, dtype=torch.float32) for _ in range(L)]

        h = h_emb.clone()
        for r in range(NUM_LOOPS):
            for l in range(L):
                q, k, v = packed.prefill_qkv(l, h)
                q, k = _apply_rope(q, k, cos, sin)
                Q_full[l][r].copy_(q[0])
                K_full[l][r].copy_(k[0])
                V_full[l][r].copy_(v[0])
                sc = torch.matmul(q[0].float(), k[0].float().transpose(-1, -2)) * scaling
                sc.masked_fill_(~tril_full.unsqueeze(0), float('-inf'))
                p = torch.softmax(sc, dim=-1)
                W_full[l][r].copy_(p.sum(dim=1))
                o = _causal_past_attn(q, k, v, k, v, scaling, tril_strict, diag_mask)
                h = packed.prefill_post_attn(l, h, o)
            fused_rmsnorm(h, packed.final_norm_w, packed.eps, out=h)

        z_full = torch.matmul(h[0], packed.lm_head_w.t()).float()
        p_full = F.softmax(z_full, dim=-1)
        top1_full = z_full.argmax(dim=-1)

        K_cen = [None] * L
        K_m1 = [None] * L
        for l in range(L):
            qf = Q_full[l].float()
            kf = K_full[l].float()
            vf = V_full[l].float()
            wf = W_full[l]
            ws = wf.sum(dim=0, keepdim=True).clamp_min(1e-12).unsqueeze(-1)
            kc = ((wf.unsqueeze(-1) * kf).sum(dim=0, keepdim=True) / ws).expand(NUM_LOOPS, -1, -1, -1)
            km1 = _select_exact_k_approx(kf, wf, m_k=1)

            K_cen[l] = kc.to(torch.bfloat16)
            K_m1[l] = km1.to(torch.bfloat16)

            # Layer/head attention Frobenius errors
            A_l = []
            O_l = []
            for r in range(NUM_LOOPS):
                sc = torch.matmul(qf[r], kf[r].transpose(-1, -2)) * scaling
                sc.masked_fill_(~tril_full.unsqueeze(0), float('-inf'))
                ar = torch.softmax(sc, dim=-1)
                A_l.append(ar)
                O_l.append(torch.matmul(ar, vf[r]))

            for cname, k_bf16 in (('centroid_k_full_v', K_cen[l]), ('exact_k_m1_full_v', K_m1[l])):
                khf = k_bf16.float()
                d = st[cname]
                d['k_drift'] += (1.0 - F.cosine_similarity(kf, khf, dim=-1)).mean().item()
                d['raw_err'] += ((kf - khf).norm(dim=(-2, -1)) / kf.norm(dim=(-2, -1)).clamp_min(1e-12)).mean().item()
                d['norm_ratio'] += (khf.norm(dim=-1) / kf.norm(dim=-1).clamp_min(1e-12)).mean().item()
                aw_e = 0.0
                ao_e = 0.0
                for r in range(NUM_LOOPS):
                    sc = torch.matmul(qf[r], khf[r].transpose(-1, -2)) * scaling
                    sc.masked_fill_(~tril_full.unsqueeze(0), float('-inf'))
                    ah = torch.softmax(sc, dim=-1)
                    oh = torch.matmul(ah, vf[r])
                    aw_e += ((A_l[r] - ah).norm(dim=(-2, -1)) / A_l[r].norm(dim=(-2, -1)).clamp_min(1e-12)).mean().item()
                    ao_e += ((O_l[r] - oh).norm(dim=(-2, -1)) / O_l[r].norm(dim=(-2, -1)).clamp_min(1e-12)).mean().item()
                d['attn_w_err'] += aw_e / float(NUM_LOOPS)
                d['attn_o_err'] += ao_e / float(NUM_LOOPS)
                d['n_lr'] += 1

        # End-to-end teacher-forcing forward for each config
        for cname, k_cache in (('centroid_k_full_v', K_cen), ('exact_k_m1_full_v', K_m1)):
            hc = h_emb.clone()
            for r in range(NUM_LOOPS):
                for l in range(L):
                    q, k, v = packed.prefill_qkv(l, hc)
                    q, k = _apply_rope(q, k, cos, sin)
                    o = _causal_past_attn(q, k, v, k_cache[l][r:r+1], V_full[l][r:r+1], scaling, tril_strict, diag_mask)
                    hc = packed.prefill_post_attn(l, hc, o)
                fused_rmsnorm(hc, packed.final_norm_w, packed.eps, out=hc)
            zc = torch.matmul(hc[0], packed.lm_head_w.t()).float()
            lp = F.log_softmax(zc, dim=-1)
            d = st[cname]
            d['kl_sum'] += F.kl_div(lp, p_full, reduction='sum').item()
            d['top1_sum'] += (zc.argmax(-1) == top1_full).float().sum().item()
            d['n_tok'] += N
            if prompt_len < N:
                d['kl_gen_sum'] += F.kl_div(lp[prompt_len:], p_full[prompt_len:], reduction='sum').item()
                d['top1_gen_sum'] += (zc[prompt_len:].argmax(-1) == top1_full[prompt_len:]).float().sum().item()
                d['n_gen_tok'] += (N - prompt_len)

        del Q_full, K_full, V_full, W_full, K_cen, K_m1, z_full, p_full
        if (si + 1) % 16 == 0 or (si + 1) == len(seqs):
            print(f'  [{model_key}] {si+1}/{len(seqs)} ({time.perf_counter()-t0:.1f}s)', flush=True)

    # Print & merge into existing 64-sample JSON files!
    out = {}
    for c in CONFIGS:
        d = st[c]
        nl = max(1, d['n_lr'])
        nt = max(1, d['n_tok'])
        ng = max(1, d['n_gen_tok'])
        entry = {
            'k_state_drift': round(d['k_drift'] / nl, 6),
            'v_state_drift': 0.0,
            'primary_state_drift': round(d['k_drift'] / nl, 6),
            'k_frob_err': round(d['raw_err'] / nl, 6),
            'v_frob_err': 0.0,
            'attn_weight_err': round(d['attn_w_err'] / nl, 6),
            'attn_out_err': round(d['attn_o_err'] / nl, 6),
            'norm_ratio': round(d['norm_ratio'] / nl, 6),
            'logit_kl_nat': round(d['kl_sum'] / nt, 6),
            'top1_match_pct': round(100.0 * d['top1_sum'] / nt, 3),
            'gen_logit_kl_nat': round(d['kl_gen_sum'] / ng, 6),
            'gen_top1_match_pct': round(100.0 * d['top1_gen_sum'] / ng, 3),
            'total_tokens': d['n_tok'],
            'gen_tokens': d['n_gen_tok'],
        }
        out[c] = entry
        print(f'[{model_key} {c:18s}] Drift={entry["primary_state_drift"]:.4f} | Raw={100*entry["k_frob_err"]:.2f}% | AttnW={100*entry["attn_weight_err"]:.2f}% | AttnO={100*entry["attn_out_err"]:.2f}% | NormR={entry["norm_ratio"]:.4f} | KL={entry["logit_kl_nat"]:.4f} nat | Top1={entry["top1_match_pct"]:.2f}% | GenKL={entry["gen_logit_kl_nat"]:.4f}', flush=True)

    # Merge into logit_kl_<model>_gsm8k_64.json
    kl_p = OUT_DIR / f'logit_kl_{model_key}_gsm8k_{num_samples}.json'
    if kl_p.exists():
        jd = json.loads(kl_p.read_text())
        jd['results'].update(out)
        kl_p.write_text(json.dumps(jd, indent=2))
        print(f'Merged into {kl_p}', flush=True)

    # Also merge centroid_k into <model>_base64.json table2_key
    pr_p = OUT_DIR / f'{model_key}_base64.json'
    if pr_p.exists():
        pd = json.loads(pr_p.read_text())
        ck = out['centroid_k_full_v']
        pd['table2_key']['centroid_k'] = {
            'raw_err': ck['k_frob_err'],
            'attn_weight_err': ck['attn_weight_err'],
            'attn_out_err': ck['attn_out_err'],
            'norm_ratio': ck['norm_ratio'],
        }
        pr_p.write_text(json.dumps(pd, indent=2))
        print(f'Merged centroid_k into {pr_p}', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', type=str, default='ouro_1.4b,ouro_2.6b')
    args = ap.parse_args()
    for m in [x.strip() for x in args.models.split(',') if x.strip()]:
        run_one(m)
        torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
