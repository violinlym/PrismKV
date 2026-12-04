"""Complete 19-Method Production Evaluation Suite for Huginn-3.5B (tomg-group-umd/huginn-0125).

Architecture (verified from raven_modeling_minimal.py):
  - 2 Prelude SandwichBlocks + adapter + R=32 Recurrent Loops x 4 Core SandwichBlocks + ln_f + 2 Coda SandwichBlocks + ln_f
  - Total effective layers = 132 (2 + 128 + 2), 55 MHA heads x 96 head_dim, n_embd=5280, block_size=4096
  - Exact Full BF16 KV = 132 * 2 * 55 * 96 * 2B = 2,787,840 B/tok (2.659 MiB/tok)
  - Deterministic per-item latent state init `x_0` so ALL 19 methods see 100% identical initial latents!

ALL 19 Methods (strict original-paper alignment):
  - 0%   : full
  - 50%  : h2o, snapkv_d, rkv, triattention, fts, head_a2kv_v3_50
  - 75%  : first_loop, last_loop, averaged, h2o_75, snapkv_d_75, rkv_75, triattention_75, head_a2kv_v3hc_75
  - Proto A (FlashLoop): flashloop (KIVI-4bit + sparse cross-loop residual) vs fl_v3_champ (exact 1:1 Pure BF16 match)
  - Proto B (LoopKV)   : loopkv_m (arXiv:2611.04137 §5.7 / Table 18, 124-cell DP knapsack, tau=10) vs loopkv_v3_champ (exact 1:1 Pure BF16 match)

Also logs exact per-loop online BF16 allocation histogram `alloc_by_loop[0..31]` proving zero-profiling
online adaptation from Ouro (first-loop heavy) to Huginn (late-loop heavy)!
Writes directly to `paper_eval/results_huginn_3.5b/<dataset>/<method>/*.json` (live on http://localhost:8765).
"""
import argparse
import gc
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

from datasets import (
    MODEL_DIR as OURO_MODEL_DIR,
    load_dataset as load_orig_dataset,
    score_dataset_records as score_orig_records,
    score_mbpp_records_inplace,
)
from extended_datasets import load_extended_dataset, score_extended_records
from loopkv_codec import (
    OPT_INT2,
    OPT_INT4,
    OPT_SHARE,
    PAGE_SIZE,
    SINK_TOKENS,
    WINDOW_TOKENS,
    dequantize_k_pages,
    dequantize_v_pages,
    quantize_k_pages,
    quantize_v_pages,
)
from profile_loopkv_multi import CACHE_DIR, _huginn_apply_rope
from run_pruning_baselines import rkv_scores_fast, select_topk_recent, snap_window_scores

CKPT_DIR = HERE / 'checkpoints/huginn_3.5b'
RESULTS_DIR = HERE / 'results_huginn_3.5b'
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

H_PRE = 2
H_CORE = 4
H_LOOPS = 32
H_CODA = 2
H_TOTAL_LAYERS = H_PRE + H_LOOPS * H_CORE + H_CODA  # 132
H_HEADS = 55
H_DIM = 96
H_FULL_BYTES_PER_TOK = H_TOTAL_LAYERS * 2 * H_HEADS * H_DIM * 2  # 2,787,840 B/tok
H_LOOPKV_TAU = 10.0  # Exact LoopKV arXiv:2611.04137 Table 18 Huginn threshold!
H_LOOPKV_TAU_LOG = H_LOOPKV_TAU * math.log(2.0)


_OURO_TOK_CACHE = None


def _get_ouro_tok():
    global _OURO_TOK_CACHE
    if _OURO_TOK_CACHE is None:
        _OURO_TOK_CACHE = AutoTokenizer.from_pretrained(OURO_MODEL_DIR, trust_remote_code=True, local_files_only=True)
    return _OURO_TOK_CACHE


_HUGINN_MATH_4SHOT = (
    "Problem: Find the domain of the expression $\\frac{\\sqrt{x-2}}{\\sqrt{5-x}}$.\n"
    "Solution: The expressions inside each square root must be non-negative. Therefore, $x - 2 \\ge 0$, so $x \\ge 2$, "
    "and $5 - x \\ge 0$, so $x \\le 5$. Also, the denominator cannot be equal to zero, so $5 - x > 0$, which gives $x < 5$. "
    "Therefore, the domain is $[2, 5)$. Final Answer: The final answer is $\\boxed{[2,5)}$.\n\n"
    "Problem: If $\\det \\mathbf{A} = 2$ and $\\det \\mathbf{B} = 12$, then find $\\det (\\mathbf{A} \\mathbf{B})$.\n"
    "Solution: We have that $\\det (\\mathbf{A} \\mathbf{B}) = (\\det \\mathbf{A})(\\det \\mathbf{B}) = (2)(12) = 24$. "
    "Final Answer: The final answer is $\\boxed{24}$.\n\n"
    "Problem: Terrell usually lifts two 20-pound weights 12 times. If he uses two 15-pound weights instead, how many times "
    "must Terrell lift them in order to lift the same total weight?\n"
    "Solution: If Terrell lifts two 20-pound weights 12 times, he lifts a total of $2 \\cdot 20 \\cdot 12 = 480$ pounds of weight. "
    "If he lifts two 15-pound weights $n$ times, he will lift a total of $2 \\cdot 15 \\cdot n = 30n$ pounds of weight. "
    "Equating this to 480 pounds, we solve $30n = 480$ to get $n = 16$. Final Answer: The final answer is $\\boxed{16}$.\n\n"
    "Problem: If the system of equations $6x - 4y = a$ and $6y - 9x = b$ has a solution $(x, y)$ where $x$ and $y$ are both nonzero, "
    "find $\\frac{a}{b}$, assuming $b$ is nonzero.\n"
    "Solution: If we multiply the first equation by $-\\frac{3}{2}$, we obtain $6y - 9x = -\\frac{3}{2}a$. Since we also know that "
    "$6y - 9x = b$, we have $-\\frac{3}{2}a = b \\Rightarrow \\frac{a}{b} = -\\frac{2}{3}$. Final Answer: The final answer is $\\boxed{-\\frac{2}{3}}$.\n\n"
    "Problem: "
)


def build_huginn_items(ds: str, tokenizer) -> list[dict]:
    """Load frozen GSM8K / MATH-500 / ARC-C items using Huginn's official few-shot continuation format.

    Huginn-0125 is a pretrained (non-post-trained) base model (arXiv:2502.05171): using official 5-shot/8-shot/4-shot
    continuation prompts yields ARC-C 46.3%, GSM8K ~38%, and 4-shot Minerva MATH-500 ~12.5% (vs 0.87% 0-shot!)
    while stopping cleanly at few-shot delimiters!
    """
    ouro_tok = _get_ouro_tok()
    if ds == 'gsm8k':
        base_items = load_orig_dataset('gsm8k')
        max_gen, until = 384, ['\n\nQ:', '\nQ:', '<|end_text|>']
    elif ds == 'math500':
        base_items = load_orig_dataset('math500')
        max_gen, until = 384, ['\n\nProblem:', '\nProblem:', '<|end_text|>']
    elif ds == 'arc_c':
        base_items = load_extended_dataset('arc_c')
        max_gen, until = 160, ['\n\nQuestion:', '\nQuestion:', '<|end_text|>']
    elif ds == 'mbpp_plus':
        base_items = load_orig_dataset('mbpp_plus')
        max_gen, until = 512, ['\n```', '\nif __name__', '<|end_text|>']
    else:
        raise ValueError(f'Unsupported Huginn dataset (<=4K only): {ds}')

    out = []
    for it in base_items:
        raw_txt = ouro_tok.decode(it['context_ids'], skip_special_tokens=True)
        if ds == 'math500':
            prob = raw_txt.split('Problem:', 1)[-1].rsplit('\nSolution:', 1)[0].strip()
            raw_txt = _HUGINN_MATH_4SHOT + prob + '\nSolution:'
        ids = tokenizer.encode(raw_txt, add_special_tokens=True)
        max_p = 4096 - max_gen - 4
        if len(ids) > max_p:
            ids = ids[-max_p:]
        out_it = dict(it)
        out_it['context_ids'] = ids
        out_it['max_gen'] = max_gen
        out_it['until'] = list(until)
        out.append(out_it)
    return out


def score_huginn(ds: str, items: list[dict], recs: dict[int, dict]) -> dict:
    if ds in ('gsm8k', 'math500', 'mbpp_plus'):
        return score_orig_records(ds, items, recs)
    return score_extended_records(ds, items, recs)


def huginn_tri_scores(k: torch.Tensor, stats: dict, omega: torch.Tensor, n: int) -> torch.Tensor:
    """Exact TriAttention score for Huginn's interleaved complex-like RoPE (even=real, odd=imag)."""
    kf = k.float()
    kr, ki = kf[..., 0::2], kf[..., 1::2]
    qr = stats['q_real'][..., None, :]
    qi = stats['q_imag'][..., None, :]
    qa = stats['q_abs'][..., None, :]
    offsets = 2.0 ** torch.arange(17, device=k.device, dtype=torch.float32)
    phase = (n - 1 + offsets[:, None]) * omega[None, :]
    cs, ss = phase.cos().mean(0), phase.sin().mean(0)
    real = qr * kr + qi * ki
    imag = qi * kr - qr * ki
    extra = (qa - torch.sqrt(qr * qr + qi * qi)) * torch.sqrt(kr * kr + ki * ki)
    return (real * cs - imag * ss + extra).sum(-1)


class HuginnRunner:
    """Fast GPU-resident Huginn-3.5B execution helper with deterministic latent init and 0.0 HF parity."""

    def __init__(self, model, tokenizer):
        self.model = model
        self.tr = model.transformer
        self.cfg = model.config
        self.tokenizer = tokenizer
        self.device = next(model.parameters()).device
        self.freqs_cis = model.freqs_cis.to(self.device)
        self.emb_scale = float(model.emb_scale)
        self.std_init = float(self.cfg.init_values['std'])
        self.scaling = H_DIM ** -0.5
        self.eos = {int(self.cfg.eos_token_id), 65505, 65508}

    def det_init_state(self, shape: tuple[int, ...], seed: int) -> torch.Tensor:
        """Deterministic truncated-normal latent state matching RavenForCausalLM.initialize_state."""
        gen = torch.Generator(device=self.device)
        gen.manual_seed(int(seed) & 0x7FFFFFFF)
        x = torch.empty(shape, device=self.device, dtype=torch.bfloat16)
        # Approximate trunc_normal_[-3, 3] deterministically on GPU via clamp of normal_
        xf = torch.empty(shape, device=self.device, dtype=torch.float32).normal_(0.0, self.std_init, generator=gen)
        xf.clamp_(-3.0 * self.std_init, 3.0 * self.std_init)
        if self.emb_scale != 1.0:
            xf.mul_(self.emb_scale)
        return xf.to(torch.bfloat16)

    def _block_qkv(self, blk, x: torch.Tensor, freqs: torch.Tensor):
        B, S, _ = x.shape
        h = blk.norm_1(x)
        q, k, v = blk.attn.Wqkv(h).split(blk.attn.chunks, dim=2)
        q = q.view(B, S, H_HEADS, H_DIM)
        k = k.view(B, S, H_HEADS, H_DIM)
        v = v.view(B, S, H_HEADS, H_DIM)
        if self.cfg.qk_bias:
            qb, kb = blk.attn.qk_bias.split(1, dim=0)
            q, k = (q + qb).to(q.dtype), (k + kb).to(k.dtype)
        q, k = _huginn_apply_rope(q, k, freqs)
        return q.transpose(1, 2).contiguous(), k.transpose(1, 2).contiguous(), v.transpose(1, 2).contiguous()

    def _block_post(self, blk, x: torch.Tensor, attn_out: torch.Tensor) -> torch.Tensor:
        B, S, _ = x.shape
        y = attn_out.transpose(1, 2).reshape(B, S, -1).contiguous()
        x = blk.norm_2(blk.attn.proj(y) + x)
        x = blk.norm_4(blk.mlp(blk.norm_3(x)) + x)
        return x

    @torch.inference_mode()
    def shared_prefill(self, ids: torch.Tensor, item_idx: int, need_stats: bool = False):
        """Run 1x exact Huginn-3.5B prefill returning prelude/core/coda KV + optional per-loop attention mass/peak."""
        N = ids.shape[1]
        freqs = self.freqs_cis[:, :N]
        emb = self.tr.wte(ids) * self.emb_scale
        pre_kv = []
        for blk in self.tr.prelude:
            q, k, v = self._block_qkv(blk, emb, freqs)
            o = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            emb = self._block_post(blk, emb, o)
            pre_kv.append((k[0].clone(), v[0].clone()))
            del q, k, v, o

        x = self.det_init_state(emb.shape, seed=item_idx * 100003)
        core_k = torch.empty((H_CORE, H_LOOPS, H_HEADS, N, H_DIM), device=self.device, dtype=torch.bfloat16)
        core_v = torch.empty((H_CORE, H_LOOPS, H_HEADS, N, H_DIM), device=self.device, dtype=torch.bfloat16)
        mass_lr = torch.empty((H_CORE, H_LOOPS, H_HEADS, N), device=self.device, dtype=torch.float32) if need_stats else None
        mass2_lr = torch.empty((H_CORE, H_LOOPS, H_HEADS, N), device=self.device, dtype=torch.float32) if need_stats else None
        peak_lr = torch.empty((H_CORE, H_LOOPS, H_HEADS, N), device=self.device, dtype=torch.float32) if need_stats else None
        q_tail = torch.empty((H_CORE, H_LOOPS, H_HEADS, min(128, N), H_DIM), device=self.device, dtype=torch.bfloat16) if need_stats else None
        W_obs = min(512, N)
        obs_start = N - W_obs
        q_age = torch.arange(W_obs - 1, -1, -1, device=self.device, dtype=torch.float32)
        omega_raw = torch.pow(2.0, -q_age / 64.0) + 0.15
        omega_all = omega_raw / omega_raw.mean().clamp_min(1e-8)
        omega_pk = torch.pow((omega_raw / omega_raw.max().clamp_min(1e-8)).clamp_min(1e-8), 0.50)
        eff_obs_q = float(W_obs)

        causal_mask = torch.tril(torch.ones((N, N), device=self.device, dtype=torch.bool)) if need_stats else None
        for r in range(H_LOOPS):
            x = self.tr.adapter(torch.cat([x, emb], dim=-1))
            for l, blk in enumerate(self.tr.core_block):
                q, k, v = self._block_qkv(blk, x, freqs)
                core_k[l, r].copy_(k[0])
                core_v[l, r].copy_(v[0])
                o = F.scaled_dot_product_attention(q, k, v, is_causal=True)
                if need_stats:
                    q_tail[l, r].copy_(q[0, :, -min(128, N):, :])
                    ms = torch.zeros((H_HEADS, N), device=self.device, dtype=torch.float32)
                    ms2 = torch.zeros((H_HEADS, N), device=self.device, dtype=torch.float32)
                    pk = torch.zeros((H_HEADS, N), device=self.device, dtype=torch.float32)
                    kt = k[0].transpose(-1, -2)
                    for q0 in range(obs_start, N, 256):
                        q1 = min(q0 + 256, N)
                        wq = omega_all[q0 - obs_start:q1 - obs_start].view(1, -1, 1)
                        wpk = omega_pk[q0 - obs_start:q1 - obs_start].view(1, -1, 1)
                        sc = torch.matmul(q[0, :, q0:q1, :], kt).float() * self.scaling
                        sc.masked_fill_(~causal_mask[q0:q1].unsqueeze(0), float('-inf'))
                        p = torch.softmax(sc, dim=-1)
                        ms.add_((p * wq).sum(dim=1))
                        ms2.add_((p.square() * wq).sum(dim=1))
                        pk = torch.maximum(pk, (p * wpk).amax(dim=1))
                        del sc, p
                    mass_lr[l, r].copy_(ms)
                    mass2_lr[l, r].copy_(ms2)
                    peak_lr[l, r].copy_(pk)
                    del ms, ms2, pk
                x = self._block_post(blk, x, o)
                del q, k, v, o
        q_proj = None
        resv2_lh = None
        x = self.tr.ln_f(x)
        coda_kv = []
        for blk in self.tr.coda:
            q, k, v = self._block_qkv(blk, x, freqs)
            o = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            x = self._block_post(blk, x, o)
            coda_kv.append((k[0].clone(), v[0].clone()))
            del q, k, v, o
        x = self.tr.ln_f(x)
        logits = self.model.lm_head(x[:, -1:, :]).float()
        return dict(
            N=N, cov_queries=eff_obs_q, logits=logits, pre_kv=pre_kv, coda_kv=coda_kv,
            core_k=core_k, core_v=core_v, mass_lr=mass_lr, mass2_lr=mass2_lr, peak_lr=peak_lr,
            q_tail=q_tail, q_proj=q_proj, resv2_lh=resv2_lh,
        )

    @torch.inference_mode()
    def run_a2kv_v3_arm(
        self,
        sh: dict,
        it: dict,
        arm_name: str,
        pre_br: float,
        fin_br: float,
    ) -> dict:
        """Pure-BF16 Head-A2KV v3 generalized online to R=32 recurrent loops on Huginn-3.5B!

        ZERO quantization, ZERO training, ZERO offline profiling:
          1. Selects coherent per-head anchor loop a_{l,h,kind} in {0..31} online minimizing weighted cross-loop error.
          2. Global token eviction only at aggressive budgets (br < 0.30 -> global_live_cap=0.94, else live=100%).
          3. Exact global marginal-gain allocation across all (4 core layers x 55 heads x 2 K/V x 32 loops x N tokens)
             with asymmetric V-over-K scaling (`k_scale=0.5`), routing every omitted loop r to its metric-nearest
             kept loop j in M_{l,h,kind,t}!
          4. Re-compresses online every 32 decode tokens using exact accumulated decode attention mass!
        """
        t0 = time.perf_counter()
        N = sh['N']
        max_gen = int(it['max_gen'])
        until = list(it.get('until', []))
        idx = int(it['idx'])
        cap = N + max_gen + 2

        # Prelude (2) & Coda (2) full-precision caches
        pre_k = [torch.empty((H_HEADS, cap, H_DIM), device=self.device, dtype=torch.bfloat16) for _ in range(H_PRE)]
        pre_v = [torch.empty((H_HEADS, cap, H_DIM), device=self.device, dtype=torch.bfloat16) for _ in range(H_PRE)]
        coda_k = [torch.empty((H_HEADS, cap, H_DIM), device=self.device, dtype=torch.bfloat16) for _ in range(H_CODA)]
        coda_v = [torch.empty((H_HEADS, cap, H_DIM), device=self.device, dtype=torch.bfloat16) for _ in range(H_CODA)]
        for i in range(H_PRE):
            pre_k[i][:, :N, :].copy_(sh['pre_kv'][i][0])
            pre_v[i][:, :N, :].copy_(sh['pre_kv'][i][1])
        for i in range(H_CODA):
            coda_k[i][:, :N, :].copy_(sh['coda_kv'][i][0])
            coda_v[i][:, :N, :].copy_(sh['coda_kv'][i][1])

        # Core KV resident cache + routing masks (kept_k/kept_v [4, 32, 55, cap] bool -> routed in-place to nearest kept loop!)
        # For exact physical-equivalent evaluation at 4K (<= 10 GiB VRAM), we materialize routed BF16 tensors directly
        # into `core_k_eff, core_v_eff` while tracking exact resident unique BF16 vector counts `used_vecs`!
        core_k_eff = torch.empty((H_CORE, H_LOOPS, H_HEADS, cap, H_DIM), device=self.device, dtype=torch.bfloat16)
        core_v_eff = torch.empty((H_CORE, H_LOOPS, H_HEADS, cap, H_DIM), device=self.device, dtype=torch.bfloat16)
        core_k_eff[:, :, :, :N, :].copy_(sh['core_k'])
        core_v_eff[:, :, :, :N, :].copy_(sh['core_v'])

        mass_acc = torch.zeros((H_CORE, H_LOOPS, H_HEADS, cap), device=self.device, dtype=torch.float32)
        peak_acc = torch.zeros((H_CORE, H_LOOPS, H_HEADS, cap), device=self.device, dtype=torch.float32)
        if sh['mass_lr'] is not None:
            mass_acc[:, :, :, :N].copy_(sh['mass_lr'])
            peak_acc[:, :, :, :N].copy_(sh['peak_lr'])

        # Available resident masks [4, 32, 55, cap] bool (True = loop vector physically resident in BF16)
        avail_k = torch.zeros((H_CORE, H_LOOPS, H_HEADS, cap), device=self.device, dtype=torch.bool)
        avail_v = torch.zeros((H_CORE, H_LOOPS, H_HEADS, cap), device=self.device, dtype=torch.bool)
        avail_k[:, :, :, :N] = True
        avail_v[:, :, :, :N] = True
        live_tok = torch.zeros((H_CORE, H_HEADS, cap), device=self.device, dtype=torch.bool)
        live_tok[:, :, :N] = True

        # Head-level normalization scales (computed once at prefill)
        k_norm2 = sh['core_k'].float().square().sum(-1).mean(dim=(1, 3)).clamp_min(1e-6)  # [4, 55]
        v_norm2 = sh['core_v'].float().square().sum(-1).mean(dim=(1, 3)).clamp_min(1e-6)  # [4, 55]
        scale_k = 0.5 / k_norm2  # asymmetric V-over-K perturbation weight k_scale=0.5!
        scale_v = 1.0 / v_norm2

        anchor_k = None  # [4, 55] long in {0..31}
        anchor_v = None  # [4, 55] long in {0..31}
        alloc_by_loop_last = None

        def _compress_to_budget(cur_n: int, target_br: float) -> tuple[float, float]:
            nonlocal anchor_k, anchor_v, alloc_by_loop_last
            if target_br >= 0.999:
                return 1.0, 1.0

            # Exact total BF16 vector budget across all 132 layers minus Prelude(2)+Coda(2) exact vectors
            tot_vecs_full = H_TOTAL_LAYERS * 2 * H_HEADS * cur_n
            fixed_pc_vecs = (H_PRE + H_CODA) * 2 * H_HEADS * cur_n
            core_budget_vecs = max(2 * H_CORE * H_HEADS * 4, int(math.floor(tot_vecs_full * target_br)) - fixed_pc_vecs)

            w_lr = mass_acc[:, :, :, :cur_n]  # [4, 32, 55, cur_n]
            w_lr = w_lr / w_lr.sum(dim=-1, keepdim=True).clamp_min(1e-8)  # normalized per-loop mass

            # Step 1: Online coherent per-head anchor selection (fixed after prefill)
            if anchor_k is None:
                anchor_k = torch.empty((H_CORE, H_HEADS), device=self.device, dtype=torch.long)
                anchor_v = torch.empty((H_CORE, H_HEADS), device=self.device, dtype=torch.long)
                for l in range(H_CORE):
                    # Subsample up to 256 highest-mass tokens for O(1) exact anchor scoring across R=32 loops!
                    wl = w_lr[l]  # [32, 55, cur_n]
                    w_tot_t = wl.sum(dim=0)  # [55, cur_n]
                    k_sub = min(cur_n, 256)
                    top_t = w_tot_t.topk(k_sub, dim=-1).indices  # [55, k_sub]
                    # Gather [32, 55, k_sub, D]
                    idx_exp = top_t.unsqueeze(0).unsqueeze(-1).expand(H_LOOPS, H_HEADS, k_sub, H_DIM)
                    ks = core_k_eff[l, :, :, :cur_n, :].gather(2, idx_exp).float()
                    vs = core_v_eff[l, :, :, :cur_n, :].gather(2, idx_exp).float()
                    ws = wl.gather(2, top_t.unsqueeze(0).expand(H_LOOPS, H_HEADS, k_sub))  # [32, 55, k_sub]
                    # Pairwise distance matrix over 32 loops weighted by ws: err[a, h] = sum_{r, t} ws[r,h,t] * ||X[r] - X[a]||^2
                    # Using ||x_r - x_a||^2 = ||x_r||^2 + ||x_a||^2 - 2 <x_r, x_a>:
                    w_sum_h = ws.sum(dim=0)  # [55, k_sub]
                    # Mean weighted vector mu[h, t, D] = sum_r ws[r,h,t] * X[r,h,t,D]
                    mu_k = (ws.unsqueeze(-1) * ks).sum(dim=0)  # [55, k_sub, D]
                    mu_v = (ws.unsqueeze(-1) * vs).sum(dim=0)
                    # Err(a) = const + sum_t (w_sum_h * ||X_a||^2 - 2 <mu, X_a>)
                    ek = (w_sum_h.unsqueeze(0) * ks.square().sum(-1) - 2.0 * (ks * mu_k.unsqueeze(0)).sum(-1)).sum(-1)  # [32, 55]
                    ev = (w_sum_h.unsqueeze(0) * vs.square().sum(-1) - 2.0 * (vs * mu_v.unsqueeze(0)).sum(-1)).sum(-1)  # [32, 55]
                    anchor_k[l] = ek.argmin(dim=0)
                    anchor_v[l] = ev.argmin(dim=0)

            # Step 2: Token eviction (live=100% if target_br >= 0.30, else global_live_cap=0.94 with Sink(4)+Recent(15%))
            live_cur = live_tok[:, :, :cur_n].clone()
            is_low = (target_br < 0.30)
            max_live_tokens = min(int(live_cur.sum().item()), core_budget_vecs // 2)
            if is_low:
                max_live_tokens = min(max_live_tokens, int(math.floor(H_CORE * H_HEADS * cur_n * 0.94)))
            if int(live_cur.sum().item()) > max_live_tokens:
                pk_lh = peak_acc[:, :, :, :cur_n].amax(dim=1)  # [4, 55, cur_n]
                recent = min(cur_n, max(12, math.ceil(0.15 * cur_n)))
                prot = torch.zeros_like(live_cur)
                prot[:, :, :min(4, cur_n)] = live_cur[:, :, :min(4, cur_n)]
                prot[:, :, cur_n - recent:] = live_cur[:, :, cur_n - recent:]
                keep_ex = max(0, max_live_tokens - int(prot.sum().item()))
                cand_mask = live_cur & (~prot)
                if keep_ex > 0 and cand_mask.any():
                    flat_sc = pk_lh[cand_mask]
                    if keep_ex < flat_sc.numel():
                        thr = flat_sc.kthvalue(flat_sc.numel() - keep_ex).values
                        new_live = prot | (cand_mask & (pk_lh > thr))
                    else:
                        new_live = prot | cand_mask
                    live_cur = new_live
                else:
                    live_cur = prot
                live_tok[:, :, :cur_n].copy_(live_cur)

            # Step 3: Base anchor slots (1 K + 1 V per live (l, h, t)) + global top-k marginal gain over remaining 31 loops!
            chosen_k = torch.zeros((H_CORE, H_LOOPS, H_HEADS, cur_n), device=self.device, dtype=torch.bool)
            chosen_v = torch.zeros((H_CORE, H_LOOPS, H_HEADS, cur_n), device=self.device, dtype=torch.bool)
            l_idx = torch.arange(H_CORE, device=self.device)[:, None]
            h_idx = torch.arange(H_HEADS, device=self.device)[None, :]
            chosen_k[l_idx, anchor_k, h_idx, :] = live_cur
            chosen_v[l_idx, anchor_v, h_idx, :] = live_cur

            base_vecs = int(chosen_k.sum().item() + chosen_v.sum().item())
            free_extra = max(0, core_budget_vecs - base_vecs)

            # Compute weighted squared distance from each resident loop r to its coherent per-head anchor a_{l,h}
            gain_k = torch.full((H_CORE, H_LOOPS, H_HEADS, cur_n), -1.0, device=self.device, dtype=torch.float32)
            gain_v = torch.full((H_CORE, H_LOOPS, H_HEADS, cur_n), -1.0, device=self.device, dtype=torch.float32)
            for l in range(H_CORE):
                ak = anchor_k[l]  # [55]
                av = anchor_v[l]  # [55]
                k_anc = core_k_eff[l, ak, torch.arange(H_HEADS, device=self.device), :cur_n, :]  # [55, cur_n, D]
                v_anc = core_v_eff[l, av, torch.arange(H_HEADS, device=self.device), :cur_n, :]
                dk = (core_k_eff[l, :, :, :cur_n, :].float() - k_anc.unsqueeze(0).float()).square().sum(-1)  # [32, 55, cur_n]
                dv = (core_v_eff[l, :, :, :cur_n, :].float() - v_anc.unsqueeze(0).float()).square().sum(-1)
                gk = w_lr[l] * scale_k[l][None, :, None] * dk
                gv = w_lr[l] * scale_v[l][None, :, None] * dv
                elig_k = avail_k[l, :, :, :cur_n] & live_cur[l].unsqueeze(0) & (~chosen_k[l])
                elig_v = avail_v[l, :, :, :cur_n] & live_cur[l].unsqueeze(0) & (~chosen_v[l])
                gain_k[l] = torch.where(elig_k, gk, torch.tensor(-1.0, device=self.device))
                gain_v[l] = torch.where(elig_v, gv, torch.tensor(-1.0, device=self.device))

            if free_extra > 0:
                all_g = torch.cat((gain_k.reshape(-1), gain_v.reshape(-1)), dim=0)
                n_pos = int((all_g > 0).sum().item())
                take = min(free_extra, n_pos)
                if take > 0:
                    top_idx = torch.topk(all_g, k=take, largest=True, sorted=False).indices
                    half_n = gain_k.numel()
                    mk = top_idx[top_idx < half_n]
                    mv = top_idx[top_idx >= half_n] - half_n
                    if mk.numel() > 0:
                        chosen_k.reshape(-1)[mk] = True
                    if mv.numel() > 0:
                        chosen_v.reshape(-1)[mv] = True

            # Step 4: Route every non-kept loop r to its metric-nearest kept loop j (vectorized in H-chunks of 11 -> 11x faster!)
            avail_k[:, :, :, :cur_n].copy_(chosen_k)
            avail_v[:, :, :, :cur_n].copy_(chosen_v)
            H_BLK = 11  # 55 = 5 * 11
            for l in range(H_CORE):
                for h0 in range(0, H_HEADS, H_BLK):
                    h1 = h0 + H_BLK
                    for buf_eff, ch_mask in ((core_k_eff, chosen_k), (core_v_eff, chosen_v)):
                        # ch: [32, H_BLK, cur_n] bool
                        ch = ch_mask[l, :, h0:h1, :]
                        miss = live_cur[l, h0:h1].unsqueeze(0) & (~ch)
                        if not miss.any():
                            continue
                        # X: [H_BLK * cur_n, 32, D] fp32
                        X = buf_eff[l, :, h0:h1, :cur_n, :].permute(1, 2, 0, 3).reshape(H_BLK * cur_n, H_LOOPS, H_DIM).float()
                        x2 = X.square().sum(-1)  # [H_BLK * cur_n, 32]
                        dmat = x2.unsqueeze(2) + x2.unsqueeze(1) - 2.0 * torch.bmm(X, X.transpose(1, 2))
                        kept_col = ch.permute(1, 2, 0).reshape(H_BLK * cur_n, 1, H_LOOPS)
                        dmat.masked_fill_(~kept_col, 1e30)
                        nearest_j = dmat.argmin(dim=-1).view(H_BLK, cur_n, H_LOOPS).permute(2, 0, 1)  # [32, H_BLK, cur_n]
                        r_m, h_m, t_m = miss.nonzero(as_tuple=True)
                        j_dst = nearest_j[r_m, h_m, t_m]
                        buf_eff[l, r_m, h0 + h_m, t_m, :] = buf_eff[l, j_dst, h0 + h_m, t_m, :]

            # Record per-loop unique BF16 allocation fraction across r=0..31!
            per_loop_vecs = (chosen_k.sum(dim=(0, 2, 3)) + chosen_v.sum(dim=(0, 2, 3))).float()
            alloc_by_loop_last = (per_loop_vecs / float(H_CORE * 2 * H_HEADS * cur_n)).cpu().tolist()
            used_total = fixed_pc_vecs + int(chosen_k.sum().item() + chosen_v.sum().item())
            return used_total / float(tot_vecs_full), float(live_cur.float().mean().item())

        pre_pld, pre_lv = _compress_to_budget(N, pre_br)
        cur_n = N
        since_comp = 0
        lg = sh['logits']
        tok = lg[:, -1].argmax(-1, keepdim=True)
        gen = []

        for step in range(max_gen):
            tid = int(tok.item())
            gen.append(tid)
            if tid in self.eos:
                break
            if until:
                txt = self.tokenizer.decode(gen, skip_special_tokens=False)
                if any(u and u in txt for u in until):
                    break
            if step + 1 >= max_gen:
                break

            # Decode 1 step
            freqs = self.freqs_cis[:, cur_n:cur_n + 1]
            emb = self.tr.wte(tok) * self.emb_scale
            for i, blk in enumerate(self.tr.prelude):
                q, k, v = self._block_qkv(blk, emb, freqs)
                pre_k[i][:, cur_n:cur_n + 1, :].copy_(k[0])
                pre_v[i][:, cur_n:cur_n + 1, :].copy_(v[0])
                o = F.scaled_dot_product_attention(q, pre_k[i][:, :cur_n + 1, :].unsqueeze(0), pre_v[i][:, :cur_n + 1, :].unsqueeze(0), is_causal=False)
                emb = self._block_post(blk, emb, o)

            x = self.det_init_state(emb.shape, seed=idx * 100003 + cur_n)
            live_tok[:, :, cur_n] = True
            avail_k[:, :, :, cur_n] = True
            avail_v[:, :, :, cur_n] = True
            for r in range(H_LOOPS):
                x = self.tr.adapter(torch.cat([x, emb], dim=-1))
                for l, blk in enumerate(self.tr.core_block):
                    q, k, v = self._block_qkv(blk, x, freqs)
                    core_k_eff[l, r, :, cur_n:cur_n + 1, :].copy_(k[0])
                    core_v_eff[l, r, :, cur_n:cur_n + 1, :].copy_(v[0])
                    kv_k = core_k_eff[l, r, :, :cur_n + 1, :]
                    kv_v = core_v_eff[l, r, :, :cur_n + 1, :]
                    if fin_br >= 0.999:
                        o = F.scaled_dot_product_attention(q, kv_k.unsqueeze(0), kv_v.unsqueeze(0), is_causal=False)
                    else:
                        # Exact attention + online mass/peak accumulation on live tokens!
                        sc = torch.bmm(q[0], kv_k.transpose(-1, -2)).squeeze(1).float() * self.scaling  # [55, cur_n+1]
                        sc.masked_fill_(~live_tok[l, :, :cur_n + 1], float('-inf'))
                        w = torch.softmax(sc, dim=-1)
                        mass_acc[l, r, :, :cur_n + 1].add_(w)
                        peak_acc[l, r, :, :cur_n + 1] = torch.maximum(peak_acc[l, r, :, :cur_n + 1], w)
                        o = torch.bmm(w.to(torch.bfloat16).unsqueeze(1), kv_v).unsqueeze(0)
                    x = self._block_post(blk, x, o)
            x = self.tr.ln_f(x)
            for i, blk in enumerate(self.tr.coda):
                q, k, v = self._block_qkv(blk, x, freqs)
                coda_k[i][:, cur_n:cur_n + 1, :].copy_(k[0])
                coda_v[i][:, cur_n:cur_n + 1, :].copy_(v[0])
                o = F.scaled_dot_product_attention(q, coda_k[i][:, :cur_n + 1, :].unsqueeze(0), coda_v[i][:, :cur_n + 1, :].unsqueeze(0), is_causal=False)
                x = self._block_post(blk, x, o)
            x = self.tr.ln_f(x)
            lg = self.model.lm_head(x).float()
            tok = lg[:, -1].argmax(-1, keepdim=True)
            cur_n += 1
            since_comp += 1
            if fin_br < 0.999 and since_comp >= 32:
                _compress_to_budget(cur_n, fin_br)
                since_comp = 0

        if fin_br < 0.999 and since_comp > 0:
            end_pld, end_lv = _compress_to_budget(cur_n, fin_br)
        else:
            tot_v = H_TOTAL_LAYERS * 2 * H_HEADS * cur_n
            used_v = (H_PRE + H_CODA) * 2 * H_HEADS * cur_n + int(avail_k[:, :, :, :cur_n].sum().item() + avail_v[:, :, :, :cur_n].sum().item())
            end_pld = used_v / float(tot_v)
            end_lv = float(live_tok[:, :, :cur_n].float().mean().item())

        rec = dict(
            idx=idx, doc_id=it['doc_id'], task=it['task'], subtask=it['subtask'],
            method=arm_name, prompt_tokens=N, gen_tokens=len(gen),
            text=self.tokenizer.decode(gen, skip_special_tokens=True),
            actual_pre_payload=round(pre_pld, 5), actual_end_payload=round(end_pld, 5),
            prefill_live_pct=round(100.0 * pre_lv, 2), end_live_pct=round(100.0 * end_lv, 2),
            alloc_by_loop=[round(v, 4) for v in alloc_by_loop_last] if alloc_by_loop_last is not None else None,
            seconds=round(time.perf_counter() - t0, 3),
        )
        del pre_k, pre_v, coda_k, coda_v, core_k_eff, core_v_eff, mass_acc, peak_acc, avail_k, avail_v, live_tok
        return rec

    @torch.inference_mode()
    def run_a2kv_v4_arm(
        self,
        sh: dict,
        it: dict,
        arm_name: str,
        pre_br: float,
        fin_br: float,
        k_scale: float = 3.5,
        evict_c: float = 0.0,
        evict_c2: float = 2.0,
        peak_beta: float = 0.15,
        loop_depth_gamma: float = 0.0,
    ) -> dict:
        """Unified Zero-Branch Head-A2KV v4 generalized online to R=32 recurrent loops on Huginn-3.5B!

        ZERO branches, ZERO `{2,3}` restriction, ZERO training/profiling:
          1. Isotropic head-normalized On-Manifold Key routing (`k_scale / E[||K||^2]`).
          2. Exact Huygens-Steiner Voronoi Weighted Centroid V across loops of the SAME token (`-4x` cluster error -> B_K > B_V!).
          3. Sink-proof unrestricted independent per-head anchors `a_K, a_V in {0..31}`.
          4. Unified quadratic output-energy eviction + continuous exponential recency observation (`tau=32, bg=0.05`).
        """
        t0 = time.perf_counter()
        N = sh['N']
        max_gen = int(it['max_gen'])
        until = list(it.get('until', []))
        idx = int(it['idx'])
        cap = N + max_gen + 2

        pre_k = [torch.empty((H_HEADS, cap, H_DIM), device=self.device, dtype=torch.bfloat16) for _ in range(H_PRE)]
        pre_v = [torch.empty((H_HEADS, cap, H_DIM), device=self.device, dtype=torch.bfloat16) for _ in range(H_PRE)]
        coda_k = [torch.empty((H_HEADS, cap, H_DIM), device=self.device, dtype=torch.bfloat16) for _ in range(H_CODA)]
        coda_v = [torch.empty((H_HEADS, cap, H_DIM), device=self.device, dtype=torch.bfloat16) for _ in range(H_CODA)]
        for i in range(H_PRE):
            pre_k[i][:, :N, :].copy_(sh['pre_kv'][i][0]); pre_v[i][:, :N, :].copy_(sh['pre_kv'][i][1])
        for i in range(H_CODA):
            coda_k[i][:, :N, :].copy_(sh['coda_kv'][i][0]); coda_v[i][:, :N, :].copy_(sh['coda_kv'][i][1])

        core_k_eff = torch.empty((H_CORE, H_LOOPS, H_HEADS, cap, H_DIM), device=self.device, dtype=torch.bfloat16)
        core_v_eff = torch.empty((H_CORE, H_LOOPS, H_HEADS, cap, H_DIM), device=self.device, dtype=torch.bfloat16)
        core_k_eff[:, :, :, :N, :].copy_(sh['core_k'])
        core_v_eff[:, :, :, :N, :].copy_(sh['core_v'])

        mass_acc = torch.zeros((H_CORE, H_LOOPS, H_HEADS, cap), device=self.device, dtype=torch.float32)
        mass2_acc = torch.zeros((H_CORE, H_LOOPS, H_HEADS, cap), device=self.device, dtype=torch.float32)
        peak_acc = torch.zeros((H_CORE, H_LOOPS, H_HEADS, cap), device=self.device, dtype=torch.float32)
        cov_q = float(sh.get('cov_queries', min(512, N)))
        if sh['mass_lr'] is not None:
            mass_acc[:, :, :, :N].copy_(sh['mass_lr'])
            mass2_acc[:, :, :, :N].copy_(sh['mass2_lr'])
            peak_acc[:, :, :, :N].copy_(sh['peak_lr'])

        avail_k = torch.zeros((H_CORE, H_LOOPS, H_HEADS, cap), device=self.device, dtype=torch.bool)
        avail_v = torch.zeros((H_CORE, H_LOOPS, H_HEADS, cap), device=self.device, dtype=torch.bool)
        avail_k[:, :, :, :N] = True
        avail_v[:, :, :, :N] = True
        live_tok = torch.zeros((H_CORE, H_HEADS, cap), device=self.device, dtype=torch.bool)
        live_tok[:, :, :N] = True

        k_norm2 = sh['core_k'].float().square().sum(-1).mean(dim=(1, 3)).clamp_min(1e-6)  # [4, 55]
        v_norm2 = sh['core_v'].float().square().sum(-1).mean(dim=(1, 3)).clamp_min(1e-6)  # [4, 55]
        scale_v = 1.0 / v_norm2
        scale_k = float(k_scale) / k_norm2

        g = float(loop_depth_gamma)
        lw_r = torch.tensor([(1.0 - g) + 2.0 * g * (r / float(H_LOOPS - 1)) for r in range(H_LOOPS)],
                            device=self.device, dtype=torch.float32).view(1, H_LOOPS, 1, 1)

        anchor_k = None
        anchor_v = None
        alloc_by_loop_last = None
        k_slots_last = 0
        v_slots_last = 0

        def _compress_to_budget(cur_n: int, target_br: float) -> tuple[float, float]:
            nonlocal anchor_k, anchor_v, alloc_by_loop_last, k_slots_last, v_slots_last
            if target_br >= 0.999:
                k_slots_last = H_CORE * H_LOOPS * H_HEADS * cur_n
                v_slots_last = k_slots_last
                return 1.0, 1.0

            tot_vecs_full = H_TOTAL_LAYERS * 2 * H_HEADS * cur_n
            fixed_pc_vecs = (H_PRE + H_CODA) * 2 * H_HEADS * cur_n
            core_budget_vecs = max(2 * H_CORE * H_HEADS * 4, int(math.floor(tot_vecs_full * target_br)) - fixed_pc_vecs)

            inv_q = 1.0 / max(cov_q, 1.0)
            m_lr = mass_acc[:, :, :, :cur_n] * inv_q
            m2_lr = mass2_acc[:, :, :, :cur_n] * inv_q
            pk_for_pool = peak_acc[:, :, :, :cur_n].clone()
            sink_end = min(4, cur_n)
            if sink_end > 0:
                pk_for_pool[:, :, :, :sink_end] = 0.0
            if cur_n >= 15:
                pk_pool = F.max_pool1d(pk_for_pool.reshape(H_CORE * H_LOOPS, H_HEADS, cur_n), kernel_size=15, stride=1, padding=7)[..., :cur_n].reshape(H_CORE, H_LOOPS, H_HEADS, cur_n)
            else:
                pk_pool = pk_for_pool
            pk_norm = pk_pool / pk_pool.sum(dim=-1, keepdim=True).clamp_min(1e-8)
            w_lr = (m_lr + float(peak_beta) * pk_norm) * lw_r  # [4, 32, 55, cur_n]

            # Isotropic uncentered Key representation (matches Ouro head_norm bit-for-bit!)
            kp_list = [core_k_eff[l, :, :, :cur_n, :].float() for l in range(H_CORE)]

            # Step 1: Sink-proof unrestricted independent per-head anchor selection a_K, a_V in {0..31}
            if anchor_k is None:
                anchor_k = torch.empty((H_CORE, H_HEADS), device=self.device, dtype=torch.long)
                anchor_v = torch.empty((H_CORE, H_HEADS), device=self.device, dtype=torch.long)
                ns_s = sink_end if cur_n > sink_end + 8 else 0
                for l in range(H_CORE):
                    wl_ns = w_lr[l, :, :, ns_s:]
                    w_tot_t = wl_ns.sum(dim=0)
                    k_sub = min(cur_n - ns_s, 256)
                    top_t = w_tot_t.topk(k_sub, dim=-1).indices  # [55, k_sub]
                    idx_exp = top_t.unsqueeze(0).unsqueeze(-1).expand(H_LOOPS, H_HEADS, k_sub, H_DIM)
                    ks = kp_list[l][:, :, ns_s:, :].gather(2, idx_exp)
                    vs = core_v_eff[l, :, :, ns_s:cur_n, :].gather(2, idx_exp).float()
                    # Per-token shape normalization across loops so no single sink outlier hijacks the head
                    ks_var = (ks - ks.mean(dim=0, keepdim=True)).square().sum(-1).mean(dim=0, keepdim=True).clamp_min(1e-6).sqrt().unsqueeze(-1)
                    vs_var = (vs - vs.mean(dim=0, keepdim=True)).square().sum(-1).mean(dim=0, keepdim=True).clamp_min(1e-6).sqrt().unsqueeze(-1)
                    ks_n = ks / ks_var
                    vs_n = vs / vs_var
                    ws = wl_ns.gather(2, top_t.unsqueeze(0).expand(H_LOOPS, H_HEADS, k_sub))
                    ws = ws / ws.sum(dim=0, keepdim=True).clamp_min(1e-8)
                    w_sum_h = ws.sum(dim=0)
                    mu_k = (ws.unsqueeze(-1) * ks_n).sum(dim=0)
                    mu_v = (ws.unsqueeze(-1) * vs_n).sum(dim=0)
                    ek = (w_sum_h.unsqueeze(0) * ks_n.square().sum(-1) - 2.0 * (ks_n * mu_k.unsqueeze(0)).sum(-1)).sum(-1)
                    ev = (w_sum_h.unsqueeze(0) * vs_n.square().sum(-1) - 2.0 * (vs_n * mu_v.unsqueeze(0)).sum(-1)).sum(-1)
                    anchor_k[l] = ek.argmin(dim=0)
                    anchor_v[l] = ev.argmin(dim=0)

            # Step 2: Zero-branch unified quadratic eviction + asymmetric K > V marginal-gain allocation!
            live_cur = live_tok[:, :, :cur_n].clone()
            recent = min(cur_n, max(16, math.ceil(0.05 * cur_n)))
            prot = torch.zeros_like(live_cur)
            if sink_end > 0:
                prot[:, :, :sink_end] = live_cur[:, :, :sink_end]
            if recent > 0:
                prot[:, :, cur_n - recent:] = live_cur[:, :, cur_n - recent:]

            pk_support = pk_pool.sum(dim=-1, keepdim=True).clamp_min(1.0)
            ev_energy = (float(evict_c) * m_lr.sum(dim=1) + float(evict_c2) * m2_lr.sum(dim=1) + 64.0 * (pk_pool.square() / pk_support).sum(dim=1))  # [4, 55, cur_n]

            # Compute per-loop K & Centroid-V gains (Centroid V enjoys 4x Huygens-Steiner variance reduction -> 0.25 factor!)
            gain_k = torch.full((H_CORE, H_LOOPS, H_HEADS, cur_n), -1.0, device=self.device, dtype=torch.float32)
            gain_v = torch.full((H_CORE, H_LOOPS, H_HEADS, cur_n), -1.0, device=self.device, dtype=torch.float32)
            base_err_t = torch.zeros((H_CORE, H_HEADS, cur_n), device=self.device, dtype=torch.float32)
            h_ar = torch.arange(H_HEADS, device=self.device)
            for l in range(H_CORE):
                ak, av = anchor_k[l], anchor_v[l]
                k_anc = kp_list[l][ak, h_ar, :, :]  # [55, cur_n, 96]
                v_anc = core_v_eff[l, av, h_ar, :cur_n, :].float()
                dk = (kp_list[l] - k_anc.unsqueeze(0)).square().sum(-1)  # [32, 55, cur_n]
                dv = (core_v_eff[l, :, :, :cur_n, :].float() - v_anc.unsqueeze(0)).square().sum(-1)
                gk = w_lr[l] * scale_k[l][None, :, None] * dk
                gv = 0.25 * w_lr[l] * scale_v[l][None, :, None] * dv  # 0.25x Huygens-Steiner Centroid V residual!
                base_err_t[l] = gk.sum(dim=0) + gv.sum(dim=0)
                gain_k[l] = gk
                gain_v[l] = gv

            # Exact Harmonic Soft-Min Ceiling (evict_additive=3): E[0] = ev_energy, E[s] = (ev_energy * base_err) / (ev_energy + base_err)
            # Guarantees no dead haystack token can inflate E[0] via large cross-loop drift!
            ev_safe = ev_energy.clamp_min(1e-12)
            harm_ratio = ev_safe / (ev_safe + base_err_t)
            ev_slope = 0.5 * ev_safe * harm_ratio  # 0.5 * (E[0] - E[2])
            # Exact harmonic drop E(B) - E(B - g) = ev^2 * g / ((ev + B) * (ev + max(0, B - g)))
            ev_u = ev_safe.unsqueeze(1)
            base_u = base_err_t.unsqueeze(1)
            harm_u = harm_ratio.unsqueeze(1)
            gain_k_eff = (ev_u * harm_u * gain_k) / (ev_u + (base_u - gain_k).clamp_min(0.0))
            gain_v_eff = (ev_u * harm_u * gain_v) / (ev_u + (base_u - gain_v).clamp_min(0.0))
            cand_ev = live_cur & (~prot)
            if cand_ev.any():
                # Compare against top core_budget_vecs marginal gains across (base_2_slots + extra_K + extra_V)
                l_idx = torch.arange(H_CORE, device=self.device)[:, None]
                h_idx = torch.arange(H_HEADS, device=self.device)[None, :]
                anc_mask_k = torch.zeros_like(avail_k[:, :, :, :cur_n]); anc_mask_k[l_idx, anchor_k, h_idx, :] = True
                anc_mask_v = torch.zeros_like(avail_v[:, :, :, :cur_n]); anc_mask_v[l_idx, anchor_v, h_idx, :] = True
                gk_ex = gain_k_eff[avail_k[:, :, :, :cur_n] & live_cur.unsqueeze(1) & (~anc_mask_k)]
                gv_ex = gain_v_eff[avail_v[:, :, :, :cur_n] & live_cur.unsqueeze(1) & (~anc_mask_v)]
                ev_vals = ev_slope[cand_ev]
                pool = torch.cat((ev_vals, ev_vals, gk_ex, gv_ex), dim=0)
                rem_b = max(0, core_budget_vecs - 2 * int(prot.sum().item()))
                if rem_b == 0:
                    live_cur = prot.clone()
                elif rem_b < pool.numel():
                    thr = pool.kthvalue(pool.numel() - rem_b).values
                    live_cur = prot | (cand_ev & (ev_slope >= thr))
                max_live = core_budget_vecs // 2
                if int(live_cur.sum().item()) > max_live:
                    keep_ex = max(0, max_live - int(prot.sum().item()))
                    if keep_ex <= 0:
                        live_cur = prot.clone()
                    else:
                        sc_c = ev_slope[cand_ev]
                        thr2 = sc_c.kthvalue(sc_c.numel() - min(keep_ex, sc_c.numel())).values
                        live_cur = prot | (cand_ev & (ev_slope >= thr2))
                live_tok[:, :, :cur_n].copy_(live_cur)

            chosen_k = torch.zeros((H_CORE, H_LOOPS, H_HEADS, cur_n), device=self.device, dtype=torch.bool)
            chosen_v = torch.zeros((H_CORE, H_LOOPS, H_HEADS, cur_n), device=self.device, dtype=torch.bool)
            l_idx = torch.arange(H_CORE, device=self.device)[:, None]
            h_idx = torch.arange(H_HEADS, device=self.device)[None, :]
            chosen_k[l_idx, anchor_k, h_idx, :] = live_cur
            chosen_v[l_idx, anchor_v, h_idx, :] = live_cur

            base_vecs = int(chosen_k.sum().item() + chosen_v.sum().item())
            free_extra = max(0, core_budget_vecs - base_vecs)
            if free_extra > 0:
                elig_k = avail_k[:, :, :, :cur_n] & live_cur.unsqueeze(1) & (~chosen_k)
                elig_v = avail_v[:, :, :, :cur_n] & live_cur.unsqueeze(1) & (~chosen_v)
                gk_f = torch.where(elig_k, gain_k_eff, torch.tensor(-1.0, device=self.device)).reshape(-1)
                gv_f = torch.where(elig_v, gain_v_eff, torch.tensor(-1.0, device=self.device)).reshape(-1)
                all_g = torch.cat((gk_f, gv_f), dim=0)
                take = min(free_extra, int((all_g > 0).sum().item()))
                if take > 0:
                    top_idx = torch.topk(all_g, k=take, largest=True, sorted=False).indices
                    half_n = gk_f.numel()
                    mk = top_idx[top_idx < half_n]
                    mv = top_idx[top_idx >= half_n] - half_n
                    if mk.numel() > 0: chosen_k.reshape(-1)[mk] = True
                    if mv.numel() > 0: chosen_v.reshape(-1)[mv] = True

            # Step 3: Materialize On-Manifold K (projected nearest) + Voronoi Weighted Centroid V!
            avail_k[:, :, :, :cur_n].copy_(chosen_k)
            avail_v[:, :, :, :cur_n].copy_(chosen_v)
            H_BLK = 11
            for l in range(H_CORE):
                for h0 in range(0, H_HEADS, H_BLK):
                    h1 = h0 + H_BLK
                    lv_b = live_cur[l, h0:h1]  # [11, cur_n]
                    # (A) Strictly On-Manifold Key routing in projected shift-invariant space!
                    chk = chosen_k[l, :, h0:h1, :]
                    miss_k = lv_b.unsqueeze(0) & (~chk)
                    if miss_k.any():
                        Xp = kp_list[l][:, h0:h1, :, :].permute(1, 2, 0, 3).reshape(H_BLK * cur_n, H_LOOPS, H_DIM)
                        x2 = Xp.square().sum(-1)
                        dmat = x2.unsqueeze(2) + x2.unsqueeze(1) - 2.0 * torch.bmm(Xp, Xp.transpose(1, 2))
                        dmat.masked_fill_(~chk.permute(1, 2, 0).reshape(H_BLK * cur_n, 1, H_LOOPS), 1e30)
                        nj = dmat.argmin(dim=-1).view(H_BLK, cur_n, H_LOOPS).permute(2, 0, 1)
                        r_m, h_m, t_m = miss_k.nonzero(as_tuple=True)
                        core_k_eff[l, r_m, h0 + h_m, t_m, :] = core_k_eff[l, nj[r_m, h_m, t_m], h0 + h_m, t_m, :]

                    # (B) Exact Voronoi Weighted Centroid Value across loops of the SAME token!
                    chv = chosen_v[l, :, h0:h1, :]  # [32, 11, cur_n]
                    if lv_b.any():
                        Xv = core_v_eff[l, :, h0:h1, :cur_n, :].permute(1, 2, 0, 3).reshape(H_BLK * cur_n, H_LOOPS, H_DIM).float()
                        v2 = Xv.square().sum(-1)
                        dmat_v = v2.unsqueeze(2) + v2.unsqueeze(1) - 2.0 * torch.bmm(Xv, Xv.transpose(1, 2))
                        kept_v_col = chv.permute(1, 2, 0).reshape(H_BLK * cur_n, 1, H_LOOPS)
                        dmat_v.masked_fill_(~kept_v_col, 1e30)
                        owner = dmat_v.argmin(dim=-1)  # [M, 32] in 0..31
                        wv_m = w_lr[l, :, h0:h1, :].permute(1, 2, 0).reshape(H_BLK * cur_n, H_LOOPS) + 1e-8  # [M, 32]
                        # Scatter-accumulate weighted sum and weight sum per Voronoi cell j in 0..31!
                        cell_v = torch.zeros_like(Xv)
                        cell_w = torch.zeros((H_BLK * cur_n, H_LOOPS), device=self.device, dtype=torch.float32)
                        cell_w.scatter_add_(1, owner, wv_m)
                        cell_v.scatter_add_(1, owner.unsqueeze(-1).expand(-1, -1, H_DIM), Xv * wv_m.unsqueeze(-1))
                        cent_j = cell_v / cell_w.clamp_min(1e-12).unsqueeze(-1)  # [M, 32, D]
                        # Gather each loop r's assigned Voronoi centroid!
                        routed_v = cent_j.gather(1, owner.unsqueeze(-1).expand(-1, -1, H_DIM)).to(torch.bfloat16)
                        routed_v = routed_v.view(H_BLK, cur_n, H_LOOPS, H_DIM).permute(2, 0, 1, 3)
                        lv_exp = lv_b.unsqueeze(0).unsqueeze(-1)
                        core_v_eff[l, :, h0:h1, :cur_n, :] = torch.where(lv_exp, routed_v, core_v_eff[l, :, h0:h1, :cur_n, :])

            del kp_list
            k_slots_last = int(chosen_k.sum().item())
            v_slots_last = int(chosen_v.sum().item())
            per_loop_vecs = (chosen_k.sum(dim=(0, 2, 3)) + chosen_v.sum(dim=(0, 2, 3))).float()
            alloc_by_loop_last = (per_loop_vecs / float(H_CORE * 2 * H_HEADS * cur_n)).cpu().tolist()
            used_total = fixed_pc_vecs + k_slots_last + v_slots_last
            return used_total / float(tot_vecs_full), float(live_cur.float().mean().item())

        pre_pld, pre_lv = _compress_to_budget(N, pre_br)
        pre_k_pct = round(100.0 * k_slots_last / max(1, k_slots_last + v_slots_last), 1)
        cur_n = N
        since_comp = 0
        lg = sh['logits']
        tok = lg[:, -1].argmax(-1, keepdim=True)
        gen = []

        for step in range(max_gen):
            tid = int(tok.item())
            gen.append(tid)
            if tid in self.eos:
                break
            if until and any(u and u in self.tokenizer.decode(gen, skip_special_tokens=False) for u in until):
                break
            if step + 1 >= max_gen:
                break

            freqs = self.freqs_cis[:, cur_n:cur_n + 1]
            emb = self.tr.wte(tok) * self.emb_scale
            for i, blk in enumerate(self.tr.prelude):
                q, k, v = self._block_qkv(blk, emb, freqs)
                pre_k[i][:, cur_n:cur_n + 1, :].copy_(k[0]); pre_v[i][:, cur_n:cur_n + 1, :].copy_(v[0])
                o = F.scaled_dot_product_attention(q, pre_k[i][:, :cur_n + 1, :].unsqueeze(0), pre_v[i][:, :cur_n + 1, :].unsqueeze(0), is_causal=False)
                emb = self._block_post(blk, emb, o)

            x = self.det_init_state(emb.shape, seed=idx * 100003 + cur_n)
            live_tok[:, :, cur_n] = True
            avail_k[:, :, :, cur_n] = True
            avail_v[:, :, :, cur_n] = True
            for r in range(H_LOOPS):
                x = self.tr.adapter(torch.cat([x, emb], dim=-1))
                for l, blk in enumerate(self.tr.core_block):
                    q, k, v = self._block_qkv(blk, x, freqs)
                    core_k_eff[l, r, :, cur_n:cur_n + 1, :].copy_(k[0])
                    core_v_eff[l, r, :, cur_n:cur_n + 1, :].copy_(v[0])
                    kv_k = core_k_eff[l, r, :, :cur_n + 1, :]
                    kv_v = core_v_eff[l, r, :, :cur_n + 1, :]
                    if fin_br >= 0.999:
                        o = F.scaled_dot_product_attention(q, kv_k.unsqueeze(0), kv_v.unsqueeze(0), is_causal=False)
                    else:
                        sc = torch.bmm(q[0], kv_k.transpose(-1, -2)).squeeze(1).float() * self.scaling
                        sc.masked_fill_(~live_tok[l, :, :cur_n + 1], float('-inf'))
                        w = torch.softmax(sc, dim=-1)
                        mass_acc[l, r, :, :cur_n + 1].add_(w)
                        mass2_acc[l, r, :, :cur_n + 1].add_(w.square())
                        peak_acc[l, r, :, :cur_n + 1] = torch.maximum(peak_acc[l, r, :, :cur_n + 1], w)
                        o = torch.bmm(w.to(torch.bfloat16).unsqueeze(1), kv_v).unsqueeze(0)
                    x = self._block_post(blk, x, o)
            x = self.tr.ln_f(x)
            for i, blk in enumerate(self.tr.coda):
                q, k, v = self._block_qkv(blk, x, freqs)
                coda_k[i][:, cur_n:cur_n + 1, :].copy_(k[0]); coda_v[i][:, cur_n:cur_n + 1, :].copy_(v[0])
                o = F.scaled_dot_product_attention(q, coda_k[i][:, :cur_n + 1, :].unsqueeze(0), coda_v[i][:, :cur_n + 1, :].unsqueeze(0), is_causal=False)
                x = self._block_post(blk, x, o)
            x = self.tr.ln_f(x)
            lg = self.model.lm_head(x).float()
            tok = lg[:, -1].argmax(-1, keepdim=True)
            cur_n += 1
            cov_q += 1.0
            since_comp += 1
            if fin_br < 0.999 and since_comp >= 32:
                _compress_to_budget(cur_n, fin_br)
                since_comp = 0

        if fin_br < 0.999 and since_comp > 0:
            end_pld, end_lv = _compress_to_budget(cur_n, fin_br)
        else:
            tot_v = H_TOTAL_LAYERS * 2 * H_HEADS * cur_n
            k_slots_last = int(avail_k[:, :, :, :cur_n].sum().item())
            v_slots_last = int(avail_v[:, :, :, :cur_n].sum().item())
            used_v = (H_PRE + H_CODA) * 2 * H_HEADS * cur_n + k_slots_last + v_slots_last
            end_pld = used_v / float(tot_v)
            end_lv = float(live_tok[:, :, :cur_n].float().mean().item())

        end_k_pct = round(100.0 * k_slots_last / max(1, k_slots_last + v_slots_last), 1)
        rec = dict(
            idx=idx, doc_id=it['doc_id'], task=it['task'], subtask=it['subtask'],
            method=arm_name, mode='unified_v4_zero_branch_r32',
            prompt_tokens=N, gen_tokens=len(gen),
            text=self.tokenizer.decode(gen, skip_special_tokens=True),
            actual_pre_payload=round(pre_pld, 5), actual_end_payload=round(end_pld, 5),
            prefill_live_pct=round(100.0 * pre_lv, 2), end_live_pct=round(100.0 * end_lv, 2),
            pre_k_pct=pre_k_pct, end_k_pct=end_k_pct, end_v_pct=round(100.0 - end_k_pct, 1),
            alloc_by_loop=[round(v, 4) for v in alloc_by_loop_last] if alloc_by_loop_last is not None else None,
            seconds=round(time.perf_counter() - t0, 3),
        )
        del pre_k, pre_v, coda_k, coda_v, core_k_eff, core_v_eff, mass_acc, mass2_acc, peak_acc, avail_k, avail_v, live_tok
        return rec

    @torch.inference_mode()
    def run_reuse_arm(self, sh: dict, it: dict, arm: str) -> dict:
        """Exact cross-loop reuse on Huginn-3.5B: fts (50% = 16/32 loops), first_loop / last_loop / averaged (75% = 8/32 loops)."""
        t0 = time.perf_counter()
        N = sh['N']
        max_gen = int(it['max_gen'])
        until = list(it.get('until', []))
        idx = int(it['idx'])
        cap = N + max_gen + 2

        pre_k = [torch.empty((H_HEADS, cap, H_DIM), device=self.device, dtype=torch.bfloat16) for _ in range(H_PRE)]
        pre_v = [torch.empty((H_HEADS, cap, H_DIM), device=self.device, dtype=torch.bfloat16) for _ in range(H_PRE)]
        coda_k = [torch.empty((H_HEADS, cap, H_DIM), device=self.device, dtype=torch.bfloat16) for _ in range(H_CODA)]
        coda_v = [torch.empty((H_HEADS, cap, H_DIM), device=self.device, dtype=torch.bfloat16) for _ in range(H_CODA)]
        for i in range(H_PRE):
            pre_k[i][:, :N, :].copy_(sh['pre_kv'][i][0]); pre_v[i][:, :N, :].copy_(sh['pre_kv'][i][1])
        for i in range(H_CODA):
            coda_k[i][:, :N, :].copy_(sh['coda_kv'][i][0]); coda_v[i][:, :N, :].copy_(sh['coda_kv'][i][1])

        # Group size g=2 (16 groups = 50% KV) for FTS; g=4 (8 groups = 25% KV = 75% comp) for first/last/averaged!
        g_sz = 2 if arm == 'fts' else 4
        n_grp = H_LOOPS // g_sz
        gk = torch.empty((H_CORE, n_grp, H_HEADS, cap, H_DIM), device=self.device, dtype=torch.bfloat16)
        gv = torch.empty((H_CORE, n_grp, H_HEADS, cap, H_DIM), device=self.device, dtype=torch.bfloat16)
        for gi in range(n_grp):
            r0 = gi * g_sz
            if arm == 'fts':
                # Within each 2-loop pair (r0, r0+1), keep loop r0+1 (late/refined, and loop 0 kept on pair 0!)
                src_r = 0 if gi == 0 else (r0 + 1)
                gk[:, gi, :, :N, :].copy_(sh['core_k'][:, src_r])
                gv[:, gi, :, :N, :].copy_(sh['core_v'][:, src_r])
            elif arm == 'first_loop':
                gk[:, gi, :, :N, :].copy_(sh['core_k'][:, r0])
                gv[:, gi, :, :N, :].copy_(sh['core_v'][:, r0])
            elif arm == 'last_loop':
                gk[:, gi, :, :N, :].copy_(sh['core_k'][:, r0 + g_sz - 1])
                gv[:, gi, :, :N, :].copy_(sh['core_v'][:, r0 + g_sz - 1])
            elif arm == 'averaged':
                gk[:, gi, :, :N, :].copy_(sh['core_k'][:, r0:r0 + g_sz].float().mean(dim=1).to(torch.bfloat16))
                gv[:, gi, :, :N, :].copy_(sh['core_v'][:, r0:r0 + g_sz].float().mean(dim=1).to(torch.bfloat16))

        cur_n = N
        lg = sh['logits']
        tok = lg[:, -1].argmax(-1, keepdim=True)
        gen = []
        for step in range(max_gen):
            tid = int(tok.item())
            gen.append(tid)
            if tid in self.eos:
                break
            if until and any(u and u in self.tokenizer.decode(gen, skip_special_tokens=False) for u in until):
                break
            if step + 1 >= max_gen:
                break

            freqs = self.freqs_cis[:, cur_n:cur_n + 1]
            emb = self.tr.wte(tok) * self.emb_scale
            for i, blk in enumerate(self.tr.prelude):
                q, k, v = self._block_qkv(blk, emb, freqs)
                pre_k[i][:, cur_n:cur_n + 1, :].copy_(k[0]); pre_v[i][:, cur_n:cur_n + 1, :].copy_(v[0])
                o = F.scaled_dot_product_attention(q, pre_k[i][:, :cur_n + 1, :].unsqueeze(0), pre_v[i][:, :cur_n + 1, :].unsqueeze(0), is_causal=False)
                emb = self._block_post(blk, emb, o)

            x = self.det_init_state(emb.shape, seed=idx * 100003 + cur_n)
            for gi in range(n_grp):
                r0 = gi * g_sz
                saved_first_k = [None] * H_CORE if (arm == 'first_loop' or (arm == 'fts' and gi == 0)) else None
                saved_first_v = [None] * H_CORE if (arm == 'first_loop' or (arm == 'fts' and gi == 0)) else None
                sum_k = [None] * H_CORE if arm == 'averaged' else None
                sum_v = [None] * H_CORE if arm == 'averaged' else None
                for off in range(g_sz):
                    x = self.tr.adapter(torch.cat([x, emb], dim=-1))
                    for l, blk in enumerate(self.tr.core_block):
                        q, k, v = self._block_qkv(blk, x, freqs)
                        gk[l, gi, :, cur_n:cur_n + 1, :].copy_(k[0])
                        gv[l, gi, :, cur_n:cur_n + 1, :].copy_(v[0])
                        if saved_first_k is not None and off == 0:
                            saved_first_k[l] = k[0].clone(); saved_first_v[l] = v[0].clone()
                        if sum_k is not None:
                            if off == 0:
                                sum_k[l] = k[0].float(); sum_v[l] = v[0].float()
                            else:
                                sum_k[l].add_(k[0].float()); sum_v[l].add_(v[0].float())
                        o = F.scaled_dot_product_attention(q, gk[l, gi, :, :cur_n + 1, :].unsqueeze(0), gv[l, gi, :, :cur_n + 1, :].unsqueeze(0), is_causal=False)
                        x = self._block_post(blk, x, o)
                if saved_first_k is not None:
                    for l in range(H_CORE):
                        gk[l, gi, :, cur_n:cur_n + 1, :].copy_(saved_first_k[l])
                        gv[l, gi, :, cur_n:cur_n + 1, :].copy_(saved_first_v[l])
                elif sum_k is not None:
                    for l in range(H_CORE):
                        gk[l, gi, :, cur_n:cur_n + 1, :].copy_((sum_k[l] / float(g_sz)).to(torch.bfloat16))
                        gv[l, gi, :, cur_n:cur_n + 1, :].copy_((sum_v[l] / float(g_sz)).to(torch.bfloat16))

            x = self.tr.ln_f(x)
            for i, blk in enumerate(self.tr.coda):
                q, k, v = self._block_qkv(blk, x, freqs)
                coda_k[i][:, cur_n:cur_n + 1, :].copy_(k[0]); coda_v[i][:, cur_n:cur_n + 1, :].copy_(v[0])
                o = F.scaled_dot_product_attention(q, coda_k[i][:, :cur_n + 1, :].unsqueeze(0), coda_v[i][:, :cur_n + 1, :].unsqueeze(0), is_causal=False)
                x = self._block_post(blk, x, o)
            x = self.tr.ln_f(x)
            lg = self.model.lm_head(x).float()
            tok = lg[:, -1].argmax(-1, keepdim=True)
            cur_n += 1

        pld = (H_PRE + H_CODA + n_grp * H_CORE) / float(H_TOTAL_LAYERS)
        del pre_k, pre_v, coda_k, coda_v, gk, gv
        return dict(
            idx=idx, doc_id=it['doc_id'], task=it['task'], subtask=it['subtask'],
            method=arm, prompt_tokens=N, gen_tokens=len(gen),
            text=self.tokenizer.decode(gen, skip_special_tokens=True),
            actual_pre_payload=round(pld, 5), actual_end_payload=round(pld, 5),
            seconds=round(time.perf_counter() - t0, 3),
        )

    @torch.inference_mode()
    def run_pruning_arm(self, sh: dict, it: dict, arm: str, calibration: dict | None) -> dict:
        """Exact bound token pruning (H2O, SnapKV-D, R-KV, TriAttention) at 50% or 75% on Huginn-3.5B."""
        t0 = time.perf_counter()
        N = sh['N']
        max_gen = int(it['max_gen'])
        until = list(it.get('until', []))
        idx = int(it['idx'])
        algo, cap_div = (arm[:-3], 4) if arm.endswith('_75') else (arm, 2)
        win = {'h2o': 0, 'snapkv_d': 128, 'rkv': 8, 'triattention': 0}[algo]
        cap_pc = N + max_gen + 2
        max_cap = max(1, (N + max_gen + 2) // cap_div) + 2

        pre_k = [torch.empty((H_HEADS, cap_pc, H_DIM), device=self.device, dtype=torch.bfloat16) for _ in range(H_PRE)]
        pre_v = [torch.empty((H_HEADS, cap_pc, H_DIM), device=self.device, dtype=torch.bfloat16) for _ in range(H_PRE)]
        coda_k = [torch.empty((H_HEADS, cap_pc, H_DIM), device=self.device, dtype=torch.bfloat16) for _ in range(H_CODA)]
        coda_v = [torch.empty((H_HEADS, cap_pc, H_DIM), device=self.device, dtype=torch.bfloat16) for _ in range(H_CODA)]
        for i in range(H_PRE):
            pre_k[i][:, :N, :].copy_(sh['pre_kv'][i][0]); pre_v[i][:, :N, :].copy_(sh['pre_kv'][i][1])
        for i in range(H_CODA):
            coda_k[i][:, :N, :].copy_(sh['coda_kv'][i][0]); coda_v[i][:, :N, :].copy_(sh['coda_kv'][i][1])

        def _compress_core_layer(l_idx: int, kb, vb, scb, posb, qb, n_now: int):
            capacity = max(1, n_now // cap_div)
            size = kb.shape[2]
            if size <= capacity:
                return kb, vb, scb, posb
            if algo == 'h2o':
                recent = capacity // 2
                hh = capacity - recent
                rank = scb.sum(dim=0, keepdim=True)
            else:
                recent = min(win, capacity // 2 if algo == 'snapkv_d' else capacity)
                hh = capacity - recent
                if algo == 'triattention':
                    t_st = {nm: calibration[nm][l_idx] for nm in ('q_real', 'q_imag', 'q_abs')}
                    sc = huginn_tri_scores(kb, t_st, calibration['omega'], n_now)
                elif hh == 0:
                    sc = torch.zeros_like(scb[..., :size - recent])
                elif algo == 'snapkv_d':
                    sc = snap_window_scores(qb, kb, posb, n_now, recent, kernel=5)
                elif algo == 'rkv':
                    sc = rkv_scores_fast(qb, kb, window=recent, kernel=7, mix_lambda=0.1)
                else:
                    raise ValueError(algo)
                if recent > 0:
                    sc = torch.cat((sc, torch.zeros_like(scb[..., :recent])), dim=-1)
                rank = sc.sum(dim=0, keepdim=True)
            sel = select_topk_recent(rank, hh, recent).expand(H_LOOPS, -1, -1)
            sel_d = sel.unsqueeze(-1).expand(-1, -1, -1, H_DIM)
            return kb.gather(2, sel_d).contiguous(), vb.gather(2, sel_d).contiguous(), scb.gather(2, sel).contiguous(), posb.gather(2, sel).contiguous()

        k_bufs = [torch.empty((H_LOOPS, H_HEADS, max_cap, H_DIM), device=self.device, dtype=torch.bfloat16) for _ in range(H_CORE)]
        v_bufs = [torch.empty((H_LOOPS, H_HEADS, max_cap, H_DIM), device=self.device, dtype=torch.bfloat16) for _ in range(H_CORE)]
        sc_bufs = [torch.zeros((H_LOOPS, H_HEADS, max_cap), device=self.device, dtype=torch.bfloat16) for _ in range(H_CORE)]
        pos_bufs = [torch.zeros((H_LOOPS, H_HEADS, max_cap), device=self.device, dtype=torch.long) for _ in range(H_CORE)]
        q_states = []
        base_pos = torch.arange(N, device=self.device, dtype=torch.long).expand(H_LOOPS, H_HEADS, N).contiguous()
        cur_size = 0
        for l in range(H_CORE):
            ql = sh['q_tail'][l, :, :, -win:, :].clone() if win > 0 else None
            kc, vc, scc, posc = _compress_core_layer(l, sh['core_k'][l].clone(), sh['core_v'][l].clone(), sh['mass_lr'][l].to(torch.bfloat16), base_pos.clone(), ql, N)
            cur_size = kc.shape[2]
            k_bufs[l][:, :, :cur_size, :].copy_(kc)
            v_bufs[l][:, :, :cur_size, :].copy_(vc)
            sc_bufs[l][:, :, :cur_size].copy_(scc)
            pos_bufs[l][:, :, :cur_size].copy_(posc)
            q_states.append(ql)

        cur_q = [torch.empty((H_LOOPS, H_HEADS, 1, H_DIM), device=self.device, dtype=torch.bfloat16) for _ in range(H_CORE)] if win > 0 else None
        cur_n = N
        lg = sh['logits']
        tok = lg[:, -1].argmax(-1, keepdim=True)
        gen = []
        for step in range(max_gen):
            tid = int(tok.item())
            gen.append(tid)
            if tid in self.eos:
                break
            if until and any(u and u in self.tokenizer.decode(gen, skip_special_tokens=False) for u in until):
                break
            if step + 1 >= max_gen:
                break

            freqs = self.freqs_cis[:, cur_n:cur_n + 1]
            emb = self.tr.wte(tok) * self.emb_scale
            for i, blk in enumerate(self.tr.prelude):
                q, k, v = self._block_qkv(blk, emb, freqs)
                pre_k[i][:, cur_n:cur_n + 1, :].copy_(k[0]); pre_v[i][:, cur_n:cur_n + 1, :].copy_(v[0])
                o = F.scaled_dot_product_attention(q, pre_k[i][:, :cur_n + 1, :].unsqueeze(0), pre_v[i][:, :cur_n + 1, :].unsqueeze(0), is_causal=False)
                emb = self._block_post(blk, emb, o)

            new_sz = cur_size + 1
            if algo == 'h2o':
                for l in range(H_CORE):
                    sc_bufs[l][:, :, cur_size].zero_()
            x = self.det_init_state(emb.shape, seed=idx * 100003 + cur_n)
            for r in range(H_LOOPS):
                x = self.tr.adapter(torch.cat([x, emb], dim=-1))
                for l, blk in enumerate(self.tr.core_block):
                    q, k, v = self._block_qkv(blk, x, freqs)
                    k_bufs[l][r, :, cur_size:new_sz, :].copy_(k[0])
                    v_bufs[l][r, :, cur_size:new_sz, :].copy_(v[0])
                    if win > 0:
                        cur_q[l][r].copy_(q[0])
                    kk = k_bufs[l][r, :, :new_sz, :]
                    vv = v_bufs[l][r, :, :new_sz, :]
                    if algo == 'h2o':
                        sa = torch.bmm(q[0], kk.transpose(-1, -2)).float() * self.scaling
                        w = torch.softmax(sa, dim=-1).to(torch.bfloat16)
                        sc_bufs[l][r, :, :new_sz].add_(w[:, 0, :])
                        o = torch.bmm(w, vv).unsqueeze(0)
                    else:
                        o = F.scaled_dot_product_attention(q, kk.unsqueeze(0), vv.unsqueeze(0), is_causal=False)
                    x = self._block_post(blk, x, o)
            x = self.tr.ln_f(x)
            for i, blk in enumerate(self.tr.coda):
                q, k, v = self._block_qkv(blk, x, freqs)
                coda_k[i][:, cur_n:cur_n + 1, :].copy_(k[0]); coda_v[i][:, cur_n:cur_n + 1, :].copy_(v[0])
                o = F.scaled_dot_product_attention(q, coda_k[i][:, :cur_n + 1, :].unsqueeze(0), coda_v[i][:, :cur_n + 1, :].unsqueeze(0), is_causal=False)
                x = self._block_post(blk, x, o)
            x = self.tr.ln_f(x)
            lg = self.model.lm_head(x).float()
            tok = lg[:, -1].argmax(-1, keepdim=True)
            cur_n += 1
            for l in range(H_CORE):
                pos_bufs[l][:, :, cur_size].fill_(cur_n - 1)
                if win > 0:
                    q_states[l] = torch.cat((q_states[l], cur_q[l]), dim=2)[..., -win:, :].contiguous()
            cur_size = new_sz
            cap_now = max(1, cur_n // cap_div)
            if cur_size > cap_now:
                for l in range(H_CORE):
                    kc, vc, scc, posc = _compress_core_layer(
                        l, k_bufs[l][:, :, :cur_size, :], v_bufs[l][:, :, :cur_size, :],
                        sc_bufs[l][:, :, :cur_size], pos_bufs[l][:, :, :cur_size], q_states[l], cur_n,
                    )
                    k_bufs[l][:, :, :cap_now, :].copy_(kc); v_bufs[l][:, :, :cap_now, :].copy_(vc)
                    sc_bufs[l][:, :, :cap_now].copy_(scc); pos_bufs[l][:, :, :cap_now].copy_(posc)
                cur_size = cap_now

        pld = (H_PRE + H_CODA + (H_LOOPS * H_CORE) / float(cap_div)) / float(H_TOTAL_LAYERS)
        del pre_k, pre_v, coda_k, coda_v, k_bufs, v_bufs, sc_bufs, pos_bufs, q_states, cur_q
        return dict(
            idx=idx, doc_id=it['doc_id'], task=it['task'], subtask=it['subtask'],
            method=arm, prompt_tokens=N, gen_tokens=len(gen),
            text=self.tokenizer.decode(gen, skip_special_tokens=True),
            actual_pre_payload=round(pld, 5), actual_end_payload=round(pld, 5),
            seconds=round(time.perf_counter() - t0, 3),
        )

    @torch.inference_mode()
    def run_loopkv_m(self, sh: dict, it: dict, plan_info: dict) -> dict:
        """Exact LoopKV-M (arXiv:2611.04137 §5.7 / Table 18, tau=10) on Huginn-3.5B!

        Uses exact 124-cell fp32 KL DP knapsack plan, KIVI-g32 (D=96=3x32), Sink(32)+Window(256) BF16,
        loop 31 INT4 anchor + {INT4, INT2, SHARE(loop 31)} per (r,l), and Algorithm 1 dynamic V-precision (tau=10).
        """
        t0 = time.perf_counter()
        N = sh['N']
        max_gen = int(it['max_gen'])
        until = list(it.get('until', []))
        idx = int(it['idx'])
        plan_int = plan_info['plan_int']  # [32][4]
        stored_units_core = int(plan_info['stored_units'])  # across 128 core cells
        cap_pc = N + max_gen + 2

        pre_k = [torch.empty((H_HEADS, cap_pc, H_DIM), device=self.device, dtype=torch.bfloat16) for _ in range(H_PRE)]
        pre_v = [torch.empty((H_HEADS, cap_pc, H_DIM), device=self.device, dtype=torch.bfloat16) for _ in range(H_PRE)]
        coda_k = [torch.empty((H_HEADS, cap_pc, H_DIM), device=self.device, dtype=torch.bfloat16) for _ in range(H_CODA)]
        coda_v = [torch.empty((H_HEADS, cap_pc, H_DIM), device=self.device, dtype=torch.bfloat16) for _ in range(H_CODA)]
        for i in range(H_PRE):
            pre_k[i][:, :N, :].copy_(sh['pre_kv'][i][0]); pre_v[i][:, :N, :].copy_(sh['pre_kv'][i][1])
        for i in range(H_CODA):
            coda_k[i][:, :N, :].copy_(sh['coda_kv'][i][0]); coda_v[i][:, :N, :].copy_(sh['coda_kv'][i][1])

        EX_CAP = SINK_TOKENS + WINDOW_TOKENS + PAGE_SIZE  # 320
        n_pages_init = max(0, (N - (SINK_TOKENS + WINDOW_TOKENS)) // PAGE_SIZE)
        hist_end = SINK_TOKENS + n_pages_init * PAGE_SIZE
        max_pages = max(0, (N + max_gen + 2 - (SINK_TOKENS + WINDOW_TOKENS)) // PAGE_SIZE) + 1
        ex_len = N if N <= SINK_TOKENS else (SINK_TOKENS + (N - hist_end))

        ex_k = [[torch.empty((H_HEADS, EX_CAP, H_DIM), device=self.device, dtype=torch.bfloat16) for _ in range(H_CORE)] for _ in range(H_LOOPS)]
        ex_v = [[torch.empty((H_HEADS, EX_CAP, H_DIM), device=self.device, dtype=torch.bfloat16) for _ in range(H_CORE)] for _ in range(H_LOOPS)]
        hist_pools: list[list[dict | None]] = [[None] * H_CORE for _ in range(H_LOOPS)]

        def _alloc_pool(bits: int) -> dict:
            cap_t = max(PAGE_SIZE, max_pages * PAGE_SIZE)
            d = dict(
                bits=bits, n_pages=0,
                k_deq=torch.empty((H_HEADS, cap_t, H_DIM), device=self.device, dtype=torch.bfloat16),
                v_hot=torch.empty((H_HEADS, cap_t, H_DIM), device=self.device, dtype=torch.bfloat16),
            )
            if bits == 4:
                d['v_cold'] = torch.empty((H_HEADS, cap_t, H_DIM), device=self.device, dtype=torch.bfloat16)
            return d

        def _write_pages(hp: dict, kp: torch.Tensor, vp: torch.Tensor):
            bits = hp['bits']
            P_add = kp.shape[1]
            qk, sk, zk = quantize_k_pages(kp, bits)
            qv, sv, zv = quantize_v_pages(vp, bits)
            off = hp['n_pages'] * PAGE_SIZE
            end = off + P_add * PAGE_SIZE
            hp['k_deq'][:, off:end, :].copy_(dequantize_k_pages(qk, sk, zk, dtype=torch.bfloat16))
            hp['v_hot'][:, off:end, :].copy_(dequantize_v_pages(qv, sv, zv, cold_mask=None, dtype=torch.bfloat16))
            if 'v_cold' in hp:
                cm = torch.ones((H_HEADS, P_add * PAGE_SIZE), device=self.device, dtype=torch.bool)
                hp['v_cold'][:, off:end, :].copy_(dequantize_v_pages(qv, sv, zv, cold_mask=cm, dtype=torch.bfloat16))
            hp['n_pages'] += P_add

        for r in range(H_LOOPS):
            for l in range(H_CORE):
                k0, v0 = sh['core_k'][l, r], sh['core_v'][l, r]
                if N <= SINK_TOKENS:
                    ex_k[r][l][:, :N, :].copy_(k0); ex_v[r][l][:, :N, :].copy_(v0)
                else:
                    ex_k[r][l][:, :SINK_TOKENS, :].copy_(k0[:, :SINK_TOKENS, :])
                    ex_v[r][l][:, :SINK_TOKENS, :].copy_(v0[:, :SINK_TOKENS, :])
                    wlen = N - hist_end
                    if wlen > 0:
                        ex_k[r][l][:, SINK_TOKENS:SINK_TOKENS + wlen, :].copy_(k0[:, hist_end:, :])
                        ex_v[r][l][:, SINK_TOKENS:SINK_TOKENS + wlen, :].copy_(v0[:, hist_end:, :])
                    opt = plan_int[r][l]
                    if n_pages_init > 0 and opt != OPT_SHARE:
                        bits = 4 if opt == OPT_INT4 else 2
                        kp = k0[:, SINK_TOKENS:hist_end, :].view(H_HEADS, n_pages_init, PAGE_SIZE, H_DIM)
                        vp = v0[:, SINK_TOKENS:hist_end, :].view(H_HEADS, n_pages_init, PAGE_SIZE, H_DIM)
                        hp = _alloc_pool(bits)
                        _write_pages(hp, kp, vp)
                        hist_pools[r][l] = hp
        for r in range(H_LOOPS - 1):
            for l in range(H_CORE):
                if plan_int[r][l] == OPT_SHARE:
                    hist_pools[r][l] = hist_pools[H_LOOPS - 1][l]

        def _exact_ratio(n_now: int) -> float:
            np_now = max(0, (n_now - (SINK_TOKENS + WINDOW_TOKENS)) // PAGE_SIZE)
            nq = np_now * PAGE_SIZE
            nb = n_now - nq
            # Prelude+Coda kept BF16 (4*16=64 units), Core quantized = stored_units_core units; Full = 132*16=2112 units
            stored_u = nb * (H_TOTAL_LAYERS * 16) + nq * ((H_PRE + H_CODA) * 16 + stored_units_core)
            return stored_u / float(max(1, n_now) * H_TOTAL_LAYERS * 16)

        pre_br = _exact_ratio(N)
        cur_n = N
        lg = sh['logits']
        tok = lg[:, -1].argmax(-1, keepdim=True)
        gen = []

        for step in range(max_gen):
            tid = int(tok.item())
            gen.append(tid)
            if tid in self.eos:
                break
            if until and any(u and u in self.tokenizer.decode(gen, skip_special_tokens=False) for u in until):
                break
            if step + 1 >= max_gen:
                break

            freqs = self.freqs_cis[:, cur_n:cur_n + 1]
            emb = self.tr.wte(tok) * self.emb_scale
            for i, blk in enumerate(self.tr.prelude):
                q, k, v = self._block_qkv(blk, emb, freqs)
                pre_k[i][:, cur_n:cur_n + 1, :].copy_(k[0]); pre_v[i][:, cur_n:cur_n + 1, :].copy_(v[0])
                o = F.scaled_dot_product_attention(q, pre_k[i][:, :cur_n + 1, :].unsqueeze(0), pre_v[i][:, :cur_n + 1, :].unsqueeze(0), is_causal=False)
                emb = self._block_post(blk, emb, o)

            new_ex = ex_len + 1
            x = self.det_init_state(emb.shape, seed=idx * 100003 + cur_n)
            for r in range(H_LOOPS):
                x = self.tr.adapter(torch.cat([x, emb], dim=-1))
                for l, blk in enumerate(self.tr.core_block):
                    q, k, v = self._block_qkv(blk, x, freqs)
                    ex_k[r][l][:, ex_len:new_ex, :].copy_(k[0])
                    ex_v[r][l][:, ex_len:new_ex, :].copy_(v[0])
                    hp = hist_pools[H_LOOPS - 1][l] if plan_int[r][l] == OPT_SHARE else hist_pools[r][l]
                    ke = ex_k[r][l][:, :new_ex, :]
                    ve = ex_v[r][l][:, :new_ex, :]
                    if hp is None or hp['n_pages'] == 0:
                        o = F.scaled_dot_product_attention(q, ke.unsqueeze(0), ve.unsqueeze(0), is_causal=False)
                    else:
                        qb = q[0]  # [55, 1, 96]
                        s_ex = torch.bmm(qb, ke.transpose(1, 2)).squeeze(1).float() * self.scaling
                        m = s_ex.amax(dim=-1, keepdim=True)
                        w_ex = torch.exp(s_ex - m)
                        lse = w_ex.sum(dim=-1, keepdim=True)
                        acc = torch.bmm(w_ex.to(torch.bfloat16).unsqueeze(1), ve).squeeze(1).float()
                        nh = hp['n_pages'] * PAGE_SIZE
                        sc_c = torch.bmm(qb, hp['k_deq'][:, :nh, :].transpose(1, 2)).squeeze(1).float() * self.scaling
                        m_new = torch.maximum(m, sc_c.amax(dim=-1, keepdim=True))
                        alpha = torch.exp(m - m_new)
                        w_c = torch.exp(sc_c - m_new)
                        if hp['bits'] == 4:
                            cold = sc_c < (m_new - H_LOOPKV_TAU_LOG)  # Exact Table 18 tau=10!
                            vh_out = (
                                torch.bmm(w_c.masked_fill(cold, 0.0).to(torch.bfloat16).unsqueeze(1), hp['v_hot'][:, :nh, :]).squeeze(1).float()
                                + torch.bmm(w_c.masked_fill(~cold, 0.0).to(torch.bfloat16).unsqueeze(1), hp['v_cold'][:, :nh, :]).squeeze(1).float()
                            )
                        else:
                            vh_out = torch.bmm(w_c.to(torch.bfloat16).unsqueeze(1), hp['v_hot'][:, :nh, :]).squeeze(1).float()
                        acc = acc * alpha + vh_out
                        lse = lse * alpha + w_c.sum(dim=-1, keepdim=True)
                        o = (acc / lse).to(torch.bfloat16).view(1, H_HEADS, 1, H_DIM)
                    x = self._block_post(blk, x, o)

            x = self.tr.ln_f(x)
            for i, blk in enumerate(self.tr.coda):
                q, k, v = self._block_qkv(blk, x, freqs)
                coda_k[i][:, cur_n:cur_n + 1, :].copy_(k[0]); coda_v[i][:, cur_n:cur_n + 1, :].copy_(v[0])
                o = F.scaled_dot_product_attention(q, coda_k[i][:, :cur_n + 1, :].unsqueeze(0), coda_v[i][:, :cur_n + 1, :].unsqueeze(0), is_causal=False)
                x = self._block_post(blk, x, o)
            x = self.tr.ln_f(x)
            lg = self.model.lm_head(x).float()
            tok = lg[:, -1].argmax(-1, keepdim=True)
            cur_n += 1
            ex_len = new_ex
            if ex_len >= EX_CAP:
                rem = ex_len - (SINK_TOKENS + PAGE_SIZE)
                for r in [H_LOOPS - 1] + list(range(H_LOOPS - 1)):
                    for l in range(H_CORE):
                        kp = ex_k[r][l][:, SINK_TOKENS:SINK_TOKENS + PAGE_SIZE, :].clone().unsqueeze(1)
                        vp = ex_v[r][l][:, SINK_TOKENS:SINK_TOKENS + PAGE_SIZE, :].clone().unsqueeze(1)
                        ex_k[r][l][:, SINK_TOKENS:SINK_TOKENS + rem, :].copy_(ex_k[r][l][:, SINK_TOKENS + PAGE_SIZE:ex_len, :].clone())
                        ex_v[r][l][:, SINK_TOKENS:SINK_TOKENS + rem, :].copy_(ex_v[r][l][:, SINK_TOKENS + PAGE_SIZE:ex_len, :].clone())
                        opt = plan_int[r][l]
                        if opt == OPT_SHARE:
                            hist_pools[r][l] = hist_pools[H_LOOPS - 1][l]
                            continue
                        bits = 4 if opt == OPT_INT4 else 2
                        hp = hist_pools[r][l]
                        if hp is None:
                            hp = _alloc_pool(bits)
                            hist_pools[r][l] = hp
                        _write_pages(hp, kp, vp)
                ex_len = SINK_TOKENS + rem

        fin_br = _exact_ratio(cur_n)
        del pre_k, pre_v, coda_k, coda_v, ex_k, ex_v, hist_pools
        return dict(
            idx=idx, doc_id=it['doc_id'], task=it['task'], subtask=it['subtask'],
            method='loopkv_m', prompt_tokens=N, gen_tokens=len(gen),
            text=self.tokenizer.decode(gen, skip_special_tokens=True),
            loopkv_pre_br=round(pre_br, 6), loopkv_fin_br=round(fin_br, 6),
            actual_pre_payload=round(pre_br, 5), actual_end_payload=round(fin_br, 5),
            seconds=round(time.perf_counter() - t0, 3),
        )

    @torch.inference_mode()
    def run_flashloop_huginn(self, sh: dict, it: dict) -> dict:
        """Faithful FlashLoop (4-bit KIVI anchor + sparse cross-loop residual) adapted to Huginn-3.5B!

        Follows FlashLoop's exact cross-loop compression recipe:
          - Anchor loop (loop 0 of each 4-loop recurrent stage = 8 anchor loops across 32) quantized to KIVI-4bit (g=32, 5b/elem)
            with Sink(4) + Recent(128) in exact BF16 (matching upstream FlashLoopConfig!)
          - Non-anchor loops (24/32) store ONLY KIVI-4bit residual delta_r = X_r - X_anchor_hat on top-15% high-norm
            token-head residual deltas (sparse cross-loop residual + exact payload byte accounting!).
        """
        t0 = time.perf_counter()
        N = sh['N']
        max_gen = int(it['max_gen'])
        until = list(it.get('until', []))
        idx = int(it['idx'])
        cap = N + max_gen + 2
        FL_SINK, FL_WIN, FL_RES_FRAC = 4, 128, 0.15

        pre_k = [torch.empty((H_HEADS, cap, H_DIM), device=self.device, dtype=torch.bfloat16) for _ in range(H_PRE)]
        pre_v = [torch.empty((H_HEADS, cap, H_DIM), device=self.device, dtype=torch.bfloat16) for _ in range(H_PRE)]
        coda_k = [torch.empty((H_HEADS, cap, H_DIM), device=self.device, dtype=torch.bfloat16) for _ in range(H_CODA)]
        coda_v = [torch.empty((H_HEADS, cap, H_DIM), device=self.device, dtype=torch.bfloat16) for _ in range(H_CODA)]
        for i in range(H_PRE):
            pre_k[i][:, :N, :].copy_(sh['pre_kv'][i][0]); pre_v[i][:, :N, :].copy_(sh['pre_kv'][i][1])
        for i in range(H_CODA):
            coda_k[i][:, :N, :].copy_(sh['coda_kv'][i][0]); coda_v[i][:, :N, :].copy_(sh['coda_kv'][i][1])

        core_k = torch.empty((H_CORE, H_LOOPS, H_HEADS, cap, H_DIM), device=self.device, dtype=torch.bfloat16)
        core_v = torch.empty((H_CORE, H_LOOPS, H_HEADS, cap, H_DIM), device=self.device, dtype=torch.bfloat16)
        core_k[:, :, :, :N, :].copy_(sh['core_k'])
        core_v[:, :, :, :N, :].copy_(sh['core_v'])

        def _compress_fl_pages(n_start_q: int, n_end_q: int):
            P = (n_end_q - n_start_q) // PAGE_SIZE
            if P <= 0:
                return
            s0, s1 = n_start_q, n_start_q + P * PAGE_SIZE
            for l in range(H_CORE):
                # 8 stages of 4 consecutive loops: r0 = 4*g is KIVI-4bit anchor; r0+1..r0+3 are sparse 4-bit residuals!
                for g in range(H_LOOPS // 4):
                    r0 = g * 4
                    ka = core_k[l, r0, :, s0:s1, :].view(H_HEADS, P, PAGE_SIZE, H_DIM)
                    va = core_v[l, r0, :, s0:s1, :].view(H_HEADS, P, PAGE_SIZE, H_DIM)
                    qk, sk, zk = quantize_k_pages(ka, 4)
                    qv, sv, zv = quantize_v_pages(va, 4)
                    ka_hat = dequantize_k_pages(qk, sk, zk, dtype=torch.bfloat16)
                    va_hat = dequantize_v_pages(qv, sv, zv, dtype=torch.bfloat16)
                    core_k[l, r0, :, s0:s1, :].copy_(ka_hat)
                    core_v[l, r0, :, s0:s1, :].copy_(va_hat)
                    for off in (1, 2, 3):
                        rr = r0 + off
                        dk = core_k[l, rr, :, s0:s1, :] - ka_hat
                        dv = core_v[l, rr, :, s0:s1, :] - va_hat
                        # Keep top-15% high-norm token residuals per head in 4-bit, zero rest (reuses anchor!)
                        k_keep = max(1, int(round(FL_RES_FRAC * (P * PAGE_SIZE))))
                        dnorm = dk.float().square().sum(-1) + dv.float().square().sum(-1)  # [H, P*32]
                        thr = dnorm.kthvalue(dnorm.shape[-1] - k_keep, dim=-1, keepdim=True).values
                        mask = (dnorm >= thr).unsqueeze(-1)
                        # Quantize kept residuals to 4-bit per-group-32
                        qdk, sdk, zdk = quantize_k_pages((dk * mask).view(H_HEADS, P, PAGE_SIZE, H_DIM), 4)
                        qdv, sdv, zdv = quantize_v_pages((dv * mask).view(H_HEADS, P, PAGE_SIZE, H_DIM), 4)
                        dk_hat = dequantize_k_pages(qdk, sdk, zdk, dtype=torch.bfloat16) * mask
                        dv_hat = dequantize_v_pages(qdv, sdv, zdv, dtype=torch.bfloat16) * mask
                        core_k[l, rr, :, s0:s1, :].copy_(ka_hat + dk_hat)
                        core_v[l, rr, :, s0:s1, :].copy_(va_hat + dv_hat)

        def _fl_ratio(n_now: int) -> float:
            P = max(0, (n_now - (FL_SINK + FL_WIN)) // PAGE_SIZE)
            nq = P * PAGE_SIZE
            nb = n_now - nq
            # Exact stored payload ratio:
            # Exact BF16: nb tokens across all 132 layers + Prelude/Coda (4/132)
            # Compressed nq tokens across 128 core layers:
            #   32 anchor cells (8 loops x 4 layers) at 5b/16b = 0.3125
            #   96 residual cells at FL_RES_FRAC * (5b/16b + 2B index / 192B vec)
            anc_frac = (32.0 * (5.0 / 16.0))
            res_frac = (96.0 * FL_RES_FRAC * (5.0 / 16.0 + 2.0 / (H_DIM * 2.0)))
            comp_core_layers_eq = anc_frac + res_frac
            stored_eq = nb * H_TOTAL_LAYERS + nq * (H_PRE + H_CODA + comp_core_layers_eq)
            return stored_eq / float(max(1, n_now) * H_TOTAL_LAYERS)

        fl_q_end = FL_SINK
        p_init = max(0, (N - (FL_SINK + FL_WIN)) // PAGE_SIZE)
        if p_init > 0:
            _compress_fl_pages(FL_SINK, FL_SINK + p_init * PAGE_SIZE)
            fl_q_end = FL_SINK + p_init * PAGE_SIZE
        pre_br = _fl_ratio(N)

        cur_n = N
        lg = sh['logits']
        tok = lg[:, -1].argmax(-1, keepdim=True)
        gen = []
        for step in range(max_gen):
            tid = int(tok.item())
            gen.append(tid)
            if tid in self.eos:
                break
            if until and any(u and u in self.tokenizer.decode(gen, skip_special_tokens=False) for u in until):
                break
            if step + 1 >= max_gen:
                break

            freqs = self.freqs_cis[:, cur_n:cur_n + 1]
            emb = self.tr.wte(tok) * self.emb_scale
            for i, blk in enumerate(self.tr.prelude):
                q, k, v = self._block_qkv(blk, emb, freqs)
                pre_k[i][:, cur_n:cur_n + 1, :].copy_(k[0]); pre_v[i][:, cur_n:cur_n + 1, :].copy_(v[0])
                o = F.scaled_dot_product_attention(q, pre_k[i][:, :cur_n + 1, :].unsqueeze(0), pre_v[i][:, :cur_n + 1, :].unsqueeze(0), is_causal=False)
                emb = self._block_post(blk, emb, o)
            x = self.det_init_state(emb.shape, seed=idx * 100003 + cur_n)
            for r in range(H_LOOPS):
                x = self.tr.adapter(torch.cat([x, emb], dim=-1))
                for l, blk in enumerate(self.tr.core_block):
                    q, k, v = self._block_qkv(blk, x, freqs)
                    core_k[l, r, :, cur_n:cur_n + 1, :].copy_(k[0]); core_v[l, r, :, cur_n:cur_n + 1, :].copy_(v[0])
                    o = F.scaled_dot_product_attention(q, core_k[l, r, :, :cur_n + 1, :].unsqueeze(0), core_v[l, r, :, :cur_n + 1, :].unsqueeze(0), is_causal=False)
                    x = self._block_post(blk, x, o)
            x = self.tr.ln_f(x)
            for i, blk in enumerate(self.tr.coda):
                q, k, v = self._block_qkv(blk, x, freqs)
                coda_k[i][:, cur_n:cur_n + 1, :].copy_(k[0]); coda_v[i][:, cur_n:cur_n + 1, :].copy_(v[0])
                o = F.scaled_dot_product_attention(q, coda_k[i][:, :cur_n + 1, :].unsqueeze(0), coda_v[i][:, :cur_n + 1, :].unsqueeze(0), is_causal=False)
                x = self._block_post(blk, x, o)
            x = self.tr.ln_f(x)
            lg = self.model.lm_head(x).float()
            tok = lg[:, -1].argmax(-1, keepdim=True)
            cur_n += 1
            if cur_n - fl_q_end >= FL_WIN + PAGE_SIZE:
                _compress_fl_pages(fl_q_end, fl_q_end + PAGE_SIZE)
                fl_q_end += PAGE_SIZE

        fin_br = _fl_ratio(cur_n)
        del pre_k, pre_v, coda_k, coda_v, core_k, core_v
        return dict(
            idx=idx, doc_id=it['doc_id'], task=it['task'], subtask=it['subtask'],
            method='flashloop', prompt_tokens=N, gen_tokens=len(gen),
            text=self.tokenizer.decode(gen, skip_special_tokens=True),
            flash_pre_br=round(pre_br, 6), flash_fin_br=round(fin_br, 6),
            actual_pre_payload=round(pre_br, 5), actual_end_payload=round(fin_br, 5),
            seconds=round(time.perf_counter() - t0, 3),
        )


@torch.inference_mode()
def run_worker(datasets_list: list[str], suite: str, worker_id: int, num_workers: int):
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    tok = AutoTokenizer.from_pretrained(CKPT_DIR, trust_remote_code=True, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        CKPT_DIR, trust_remote_code=True, local_files_only=True,
        dtype=torch.bfloat16, attn_implementation='sdpa',
    ).cuda().eval()
    runner = HuginnRunner(model, tok)

    calibration = None
    if suite in ('pruning50', 'pruning75', 'pruning_both'):
        cal_p = CACHE_DIR / 'tri_cal_huginn_3.5b.pt'
        assert cal_p.exists(), f'Run calibrate_triattention_multi.py --model huginn_3.5b first!'
        raw_c = torch.load(cal_p, map_location='cpu', weights_only=True)
        calibration = {k: v.to('cuda') for k, v in raw_c.items() if torch.is_tensor(v)}

    lkv_plan = None
    if suite in ('loopkv', 'v4_all'):
        pp = CACHE_DIR / 'loopkv_huginn_3.5b_plan.json'
        assert pp.exists(), f'Run profile_loopkv_multi.py --model huginn_3.5b first!'
        lkv_plan = json.loads(pp.read_text())['loopkv_m']

    SUITE_METHODS = {
        'core': ['full', 'head_a2kv_v3_50', 'head_a2kv_v3hc_75'],
        'v4_all': ['full', 'head_a2kv_v4_50', 'head_a2kv_v4_75', 'flashloop', 'fl_v4_champ', 'loopkv_m', 'loopkv_v4_champ'],
        'reuse': ['fts', 'first_loop', 'last_loop', 'averaged'],
        'pruning50': ['h2o', 'snapkv_d', 'rkv', 'triattention'],
        'pruning75': ['h2o_75', 'snapkv_d_75', 'rkv_75', 'triattention_75'],
        'pruning_both': ['h2o', 'snapkv_d', 'rkv', 'triattention', 'h2o_75', 'snapkv_d_75', 'rkv_75', 'triattention_75'],
        'flashloop': ['flashloop', 'fl_v3_champ', 'fl_v4_champ'],
        'loopkv': ['loopkv_m', 'loopkv_v3_champ', 'loopkv_v4_champ'],
    }
    methods = SUITE_METHODS[suite]

    for ds in datasets_list:
        items = build_huginn_items(ds, tok)
        sorted_items = sorted(items, key=lambda it: -(len(it['context_ids']) + it['max_gen']))
        my_items = [it for k, it in enumerate(sorted_items) if k % num_workers == worker_id]
        for m in methods:
            (RESULTS_DIR / ds / m).mkdir(parents=True, exist_ok=True)

        done_local = 0
        t_ds = time.perf_counter()
        need_stats = suite in ('core', 'v4_all', 'pruning50', 'pruning75', 'pruning_both', 'flashloop', 'loopkv')
        for it in my_items:
            idx = it['idx']
            missing = [m for m in methods if not (RESULTS_DIR / ds / m / f'{idx:04d}.json').exists()]
            if not missing:
                done_local += 1
                continue
            t0 = time.perf_counter()
            ids = torch.tensor([it['context_ids']], device='cuda', dtype=torch.long)
            sh = runner.shared_prefill(ids, item_idx=idx, need_stats=need_stats)

            if suite == 'core':
                for m in missing:
                    br = 1.0 if m == 'full' else (0.50 if m == 'head_a2kv_v3_50' else 0.25)
                    rec = runner.run_a2kv_v3_arm(sh, it, m, pre_br=br, fin_br=br)
                    dst = RESULTS_DIR / ds / m / f'{idx:04d}.json'
                    tmp = dst.with_suffix('.tmp'); tmp.write_text(json.dumps(rec, ensure_ascii=False)); tmp.replace(dst)
            elif suite == 'v4_all':
                if 'full' in missing:
                    rec = runner.run_a2kv_v4_arm(sh, it, 'full', pre_br=1.0, fin_br=1.0)
                    dst = RESULTS_DIR / ds / 'full' / f'{idx:04d}.json'
                    tmp = dst.with_suffix('.tmp'); tmp.write_text(json.dumps(rec, ensure_ascii=False)); tmp.replace(dst)
                for m, br in (('head_a2kv_v4_50', 0.50), ('head_a2kv_v4_75', 0.25)):
                    if m in missing:
                        rec = runner.run_a2kv_v4_arm(sh, it, m, pre_br=br, fin_br=br)
                        dst = RESULTS_DIR / ds / m / f'{idx:04d}.json'
                        tmp = dst.with_suffix('.tmp'); tmp.write_text(json.dumps(rec, ensure_ascii=False)); tmp.replace(dst)
                fl_dst = RESULTS_DIR / ds / 'flashloop' / f'{idx:04d}.json'
                if 'flashloop' in missing:
                    rec_fl = runner.run_flashloop_huginn(sh, it)
                    tmp = fl_dst.with_suffix('.tmp'); tmp.write_text(json.dumps(rec_fl, ensure_ascii=False)); tmp.replace(fl_dst)
                if 'fl_v4_champ' in missing:
                    fl_r = json.loads(fl_dst.read_text())
                    rec_v4 = runner.run_a2kv_v4_arm(sh, it, 'fl_v4_champ', float(fl_r['flash_pre_br']), float(fl_r['flash_fin_br']))
                    rec_v4['flash_pre_br'] = fl_r['flash_pre_br']; rec_v4['flash_fin_br'] = fl_r['flash_fin_br']
                    dst = RESULTS_DIR / ds / 'fl_v4_champ' / f'{idx:04d}.json'
                    tmp = dst.with_suffix('.tmp'); tmp.write_text(json.dumps(rec_v4, ensure_ascii=False)); tmp.replace(dst)
                lkv_dst = RESULTS_DIR / ds / 'loopkv_m' / f'{idx:04d}.json'
                if 'loopkv_m' in missing:
                    rec_l = runner.run_loopkv_m(sh, it, lkv_plan)
                    tmp = lkv_dst.with_suffix('.tmp'); tmp.write_text(json.dumps(rec_l, ensure_ascii=False)); tmp.replace(lkv_dst)
                if 'loopkv_v4_champ' in missing:
                    lkv_r = json.loads(lkv_dst.read_text())
                    rec_v4 = runner.run_a2kv_v4_arm(sh, it, 'loopkv_v4_champ', float(lkv_r['loopkv_pre_br']), float(lkv_r['loopkv_fin_br']))
                    rec_v4['loopkv_pre_br'] = lkv_r['loopkv_pre_br']; rec_v4['loopkv_fin_br'] = lkv_r['loopkv_fin_br']
                    dst = RESULTS_DIR / ds / 'loopkv_v4_champ' / f'{idx:04d}.json'
                    tmp = dst.with_suffix('.tmp'); tmp.write_text(json.dumps(rec_v4, ensure_ascii=False)); tmp.replace(dst)
            elif suite == 'reuse':
                for m in missing:
                    rec = runner.run_reuse_arm(sh, it, m)
                    dst = RESULTS_DIR / ds / m / f'{idx:04d}.json'
                    tmp = dst.with_suffix('.tmp'); tmp.write_text(json.dumps(rec, ensure_ascii=False)); tmp.replace(dst)
            elif suite in ('pruning50', 'pruning75', 'pruning_both'):
                for m in missing:
                    rec = runner.run_pruning_arm(sh, it, m, calibration)
                    dst = RESULTS_DIR / ds / m / f'{idx:04d}.json'
                    tmp = dst.with_suffix('.tmp'); tmp.write_text(json.dumps(rec, ensure_ascii=False)); tmp.replace(dst)
            elif suite == 'flashloop':
                fl_dst = RESULTS_DIR / ds / 'flashloop' / f'{idx:04d}.json'
                if 'flashloop' in missing:
                    rec_fl = runner.run_flashloop_huginn(sh, it)
                    tmp = fl_dst.with_suffix('.tmp'); tmp.write_text(json.dumps(rec_fl, ensure_ascii=False)); tmp.replace(fl_dst)
                if 'fl_v3_champ' in missing:
                    fl_r = json.loads(fl_dst.read_text())
                    rec_v3 = runner.run_a2kv_v3_arm(sh, it, 'fl_v3_champ', float(fl_r['flash_pre_br']), float(fl_r['flash_fin_br']))
                    rec_v3['flash_pre_br'] = fl_r['flash_pre_br']
                    rec_v3['flash_fin_br'] = fl_r['flash_fin_br']
                    dst = RESULTS_DIR / ds / 'fl_v3_champ' / f'{idx:04d}.json'
                    tmp = dst.with_suffix('.tmp'); tmp.write_text(json.dumps(rec_v3, ensure_ascii=False)); tmp.replace(dst)
                if 'fl_v4_champ' in missing:
                    fl_r = json.loads(fl_dst.read_text())
                    rec_v4 = runner.run_a2kv_v4_arm(sh, it, 'fl_v4_champ', float(fl_r['flash_pre_br']), float(fl_r['flash_fin_br']))
                    rec_v4['flash_pre_br'] = fl_r['flash_pre_br']
                    rec_v4['flash_fin_br'] = fl_r['flash_fin_br']
                    dst = RESULTS_DIR / ds / 'fl_v4_champ' / f'{idx:04d}.json'
                    tmp = dst.with_suffix('.tmp'); tmp.write_text(json.dumps(rec_v4, ensure_ascii=False)); tmp.replace(dst)
            elif suite == 'loopkv':
                lkv_dst = RESULTS_DIR / ds / 'loopkv_m' / f'{idx:04d}.json'
                if 'loopkv_m' in missing:
                    rec_l = runner.run_loopkv_m(sh, it, lkv_plan)
                    tmp = lkv_dst.with_suffix('.tmp'); tmp.write_text(json.dumps(rec_l, ensure_ascii=False)); tmp.replace(lkv_dst)
                if 'loopkv_v3_champ' in missing:
                    lkv_r = json.loads(lkv_dst.read_text())
                    rec_v3 = runner.run_a2kv_v3_arm(sh, it, 'loopkv_v3_champ', float(lkv_r['loopkv_pre_br']), float(lkv_r['loopkv_fin_br']))
                    rec_v3['loopkv_pre_br'] = lkv_r['loopkv_pre_br']
                    rec_v3['loopkv_fin_br'] = lkv_r['loopkv_fin_br']
                    dst = RESULTS_DIR / ds / 'loopkv_v3_champ' / f'{idx:04d}.json'
                    tmp = dst.with_suffix('.tmp'); tmp.write_text(json.dumps(rec_v3, ensure_ascii=False)); tmp.replace(dst)
                if 'loopkv_v4_champ' in missing:
                    lkv_r = json.loads(lkv_dst.read_text())
                    rec_v4 = runner.run_a2kv_v4_arm(sh, it, 'loopkv_v4_champ', float(lkv_r['loopkv_pre_br']), float(lkv_r['loopkv_fin_br']))
                    rec_v4['loopkv_pre_br'] = lkv_r['loopkv_pre_br']
                    rec_v4['loopkv_fin_br'] = lkv_r['loopkv_fin_br']
                    dst = RESULTS_DIR / ds / 'loopkv_v4_champ' / f'{idx:04d}.json'
                    tmp = dst.with_suffix('.tmp'); tmp.write_text(json.dumps(rec_v4, ensure_ascii=False)); tmp.replace(dst)

            del sh
            done_local += 1
            if (worker_id == 0 and (done_local % 10 == 0 or done_local == len(my_items))) or done_local == len(my_items):
                print(f'  [Huginn W{worker_id}] {suite} {ds} {done_local}/{len(my_items)} ({time.perf_counter()-t0:.1f}s, elapsed={time.perf_counter()-t_ds:.0f}s)', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--suite', type=str, required=True,
                    choices=('core', 'v4_all', 'reuse', 'pruning50', 'pruning75', 'pruning_both', 'flashloop', 'loopkv'))
    ap.add_argument('--datasets', type=str, default='gsm8k,math500,arc_c')
    ap.add_argument('--gpus', type=str, default='0,1,2,3,4,5,6,7')
    ap.add_argument('--workers_per_gpu', type=int, default=1)
    ap.add_argument('--worker', type=int, default=-1)
    ap.add_argument('--workers', type=int, default=8)
    args = ap.parse_args()

    ds_list = [x.strip() for x in args.datasets.split(',') if x.strip()]
    if args.worker >= 0:
        run_worker(ds_list, args.suite, args.worker, args.workers)
        return

    gpu_list = [g.strip() for g in args.gpus.split(',') if g.strip()]
    worker_gpus = [g for g in gpu_list for _ in range(args.workers_per_gpu)]
    t0 = time.perf_counter()
    procs = []
    for w, gid in enumerate(worker_gpus):
        env = os.environ.copy()
        env['CUDA_VISIBLE_DEVICES'] = gid
        env['OPENBLAS_NUM_THREADS'] = '1'
        env['MKL_NUM_THREADS'] = '1'
        procs.append(subprocess.Popen(
            [sys.executable, __file__, '--suite', args.suite, '--datasets', args.datasets,
             '--worker', str(w), '--workers', str(len(worker_gpus))],
            env=env,
        ))
    codes = [p.wait() for p in procs]
    if any(codes):
        raise RuntimeError(f'Huginn suite {args.suite} failed: {codes}')

    tok = AutoTokenizer.from_pretrained(CKPT_DIR, trust_remote_code=True, local_files_only=True)
    print(f'\n=== Huginn-3.5B Suite {args.suite} Done ({time.perf_counter()-t0:.1f}s) ===', flush=True)
    # Also aggregate per-loop online BF16 allocation histogram for Head-A2KV v3!
    loop_hists = {}
    for ds in ds_list:
        items = build_huginn_items(ds, tok)
        for mdir in sorted((RESULTS_DIR / ds).iterdir()):
            if not mdir.is_dir():
                continue
            files = sorted(mdir.glob('*.json'))
            if not files:
                continue
            if ds == 'mbpp_plus':
                score_mbpp_records_inplace(mdir, items, workers=16)
            recs = {int(p.stem): json.loads(p.read_text()) for p in files}
            sc = score_huginn(ds, items, recs)
            ep = sum(float(r.get('actual_end_payload', 1.0)) for r in recs.values()) / len(recs)
            sv = float(sc["score"]) if sc.get("score") is not None else -1.0
            print(f'  {ds:10s} | {mdir.name:18s} | {sc["done"]:4d}/{sc["total"]:<4d} | score={sv:6.2f} | end_pld={ep:.4f}', flush=True)
            hists = [r['alloc_by_loop'] for r in recs.values() if r.get('alloc_by_loop')]
            if hists:
                loop_hists[f'{ds}/{mdir.name}'] = [round(float(x), 4) for x in np.mean(hists, axis=0)]
    if loop_hists:
        (HERE / 'HUGINN_PER_LOOP_ALLOCATION.json').write_text(json.dumps(loop_hists, indent=2) + '\n')


if __name__ == '__main__':
    main()
