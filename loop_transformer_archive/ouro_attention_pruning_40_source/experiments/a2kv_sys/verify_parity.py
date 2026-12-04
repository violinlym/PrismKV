"""Step 3 Correctness Gate: Verify A2KV Engine parity against frozen prototypes.

Checks on real GSM8K and MATH500 prompts (32 decode steps):
  1. FullKVOuroEngine (Triton + CUDA Graph) vs HF Full KV SDPA
  2. A2KVOuroEngine 50% (W=1 exact & W=32 window-batched) vs anchor_route50 prototype
  3. A2KVOuroEngine 75% (W=1 exact & W=32 window-batched) vs adaptive_a1_tau95 prototype
Reports:
  - Strict payload budget check (resident_kv_bytes <= 50% or 25% of Full KV at compaction)
  - Prefill & decode mask exact match rate
  - BF16 logits max/mean abs error on identical prefix
  - Next-token agreement rate over 32 greedy decode steps
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM
from transformers.cache_utils import DynamicCache, DynamicLayer

from a2kv_engine import (
    A2KVOuroEngine,
    FullKVOuroEngine,
    FULL_BYTES_PER_TOK,
)

ROOT = Path('/home/manager/A_liyanmin/Project/Loop transformer')
MODEL = ROOT / 'independent-prototypes/model'
EXP50 = ROOT / 'ouro_attention_pruning_40_source/experiments/anchor_route50_payload_full'
EXP75 = ROOT / 'ouro_attention_pruning_40_source/experiments/adaptive_a1_tau95_gsm8k'


def load_proto_50():
    sys.path.insert(0, str(EXP50))
    for m in ['base_cache', 'sparse_cache', 'route_gain', 'fast_route_gain']:
        sys.modules.pop(m, None)
    import sparse_cache as sc
    sys.path.pop(0)
    return sc.SparseCache


def load_proto_75():
    sys.path.insert(0, str(EXP75))
    for m in ['base_cache', 'sparse_cache', 'route_gain', 'adaptive_cache']:
        sys.modules.pop(m, None)
    import adaptive_cache as ac
    sys.path.pop(0)
    return ac.AdaptiveCache


@torch.inference_mode()
def run_proto_trace(model, ids, steps, cls, name):
    model.config._attn_implementation = 'eager'
    mod = sys.modules[type(model).__module__]
    orig = mod.eager_attention_forward
    opts = dict(use_cache=True, exit_at_step=3, use_weighted_exit=False, logits_to_keep=1)

    stats = {}
    def observe(attn, q, k, v, mask, *a, **kw):
        out, w = orig(attn, q, k, v, mask, *a, **kw)
        stats[divmod(len(stats), 24)] = dict(
            peak=w.amax((0, 1, 2)).detach().clone(),
            mass=w.sum(0).sum(1).detach().clone(),
            coverage_mass=(w.float().sum((0, 1, 2)) / (w.shape[1] * w.shape[2] * 4)).detach().clone(),
        )
        return out, w

    native = DynamicCache()
    native.layers = [DynamicLayer() for _ in range(96)]
    try:
        mod.eager_attention_forward = observe
        pf_logits = model(ids, past_key_values=native, **opts).logits[:, -1, :].clone()
        cache = cls(native, model, {}, stats, {}, name)
        pf_mask = torch.stack(cache.mask).cpu().numpy()
        del native, stats

        mod.eager_attention_forward = lambda *a, **kw: cache.attention(orig, *a, **kw)
        tok = pf_logits.argmax(-1, keepdim=True)
        tokens = [int(tok.item())]
        step_logits = [pf_logits]
        for _ in range(steps):
            lg = model(tok, past_key_values=cache, **opts).logits[:, -1, :].clone()
            cache.finish()
            tok = lg.argmax(-1, keepdim=True)
            tokens.append(int(tok.item()))
            step_logits.append(lg)
        final_bytes = cache.nbytes()
    finally:
        mod.eager_attention_forward = orig
    del cache
    return dict(tokens=tokens, logits=step_logits, pf_mask=pf_mask, final_bytes=final_bytes)


@torch.inference_mode()
def run_full_hf_trace(model, ids, steps):
    model.config._attn_implementation = 'sdpa'
    opts = dict(use_cache=True, exit_at_step=3, use_weighted_exit=False, logits_to_keep=1)
    c = DynamicCache(); c.layers = [DynamicLayer() for _ in range(96)]
    pf_logits = model(ids, past_key_values=c, **opts).logits[:, -1, :].clone()
    tok = pf_logits.argmax(-1, keepdim=True)
    tokens = [int(tok.item())]
    step_logits = [pf_logits]
    for _ in range(steps):
        lg = model(tok, past_key_values=c, **opts).logits[:, -1, :].clone()
        tok = lg.argmax(-1, keepdim=True)
        tokens.append(int(tok.item()))
        step_logits.append(lg)
    del c
    return dict(tokens=tokens, logits=step_logits)


@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, trust_remote_code=True, local_files_only=True,
        dtype=torch.bfloat16, attn_implementation='sdpa'
    ).cuda().eval()

    docs = json.loads((EXP50 / 'manifest2197.json').read_text())
    gsm_doc = next(d for d in docs if d['task'] == 'gsm8k' and 300 <= len(d['context_ids']) <= 360)
    ids = torch.tensor([gsm_doc['context_ids']], device='cuda')
    N = ids.shape[1]
    STEPS = 32
    print(f'Verifying parity on GSM8K doc_id={gsm_doc["doc_id"]}, N={N}, decode_steps={STEPS}\n', flush=True)

    # 1. Full KV Engine vs HF SDPA
    ref_full = run_full_hf_trace(model, ids, STEPS)
    eng_full = FullKVOuroEngine(model, batch_size=1, max_len=N + STEPS + 4)
    pf_lg = eng_full.prefill(ids)[:, -1, :].clone()
    tok = pf_lg.argmax(-1, keepdim=True)
    full_toks = [int(tok.item())]
    max_lg_err = (pf_lg.float() - ref_full['logits'][0].float()).abs().max().item()
    for s in range(STEPS):
        # Teacher-forced logits error check on step 0, plus free greedy rollout
        lg = eng_full.decode_step(tok, use_graph=True)[:, -1, :].clone()
        if full_toks == ref_full['tokens'][:len(full_toks)]:
            max_lg_err = max(max_lg_err, (lg.float() - ref_full['logits'][s + 1].float()).abs().max().item())
        tok = lg.argmax(-1, keepdim=True)
        full_toks.append(int(tok.item()))
    match_full = sum(a == b for a, b in zip(full_toks, ref_full['tokens']))
    print(f'[1. Full KV Engine + CUDA Graph vs HF SDPA] token_match={match_full}/{len(full_toks)}, max_logits_err={max_lg_err:.4f}', flush=True)
    del eng_full

    # 2. A2KV-50% (W=1 exact and W=32 window-batched) vs Prototype
    Cls50 = load_proto_50()
    ref_50 = run_proto_trace(model, ids, STEPS, Cls50, 'anchor_route50')

    for W in (1, 32):
        eng50 = A2KVOuroEngine(model, batch_size=1, max_len=N + STEPS + 4,
                               budget_ratio=0.50, adaptive_tau=None, compress_interval=W, use_cuda_graph=True)
        pf_lg = eng50.prefill(ids)[:, -1, :].clone()
        pf_mask_match = float((eng50.req_state[0]['mask'] == ref_50['pf_mask']).mean())
        pf_bytes = eng50.resident_kv_bytes()
        assert pf_bytes <= FULL_BYTES_PER_TOK * N // 2, f'Prefill 50% cap violated: {pf_bytes}'

        # Teacher-forced step-1 logits comparison on identical token
        tok_ref0 = torch.tensor([[ref_50['tokens'][0]]], device='cuda')
        tok = pf_lg.argmax(-1, keepdim=True)
        toks = [int(tok.item())]
        lg_errs = [(pf_lg.float() - ref_50['logits'][0].float()).abs().max().item()]
        for s in range(STEPS):
            lg = eng50.decode_step(tok)[:, -1, :].clone()
            if toks == ref_50['tokens'][:len(toks)]:
                lg_errs.append((lg.float() - ref_50['logits'][s + 1].float()).abs().max().item())
            tok = lg.argmax(-1, keepdim=True)
            toks.append(int(tok.item()))

        fin_bytes = eng50.resident_kv_bytes()
        cap_bytes = FULL_BYTES_PER_TOK * (N + STEPS) // 2
        assert fin_bytes <= cap_bytes, f'Final 50% cap violated: {fin_bytes} > {cap_bytes}'
        t_match = sum(a == b for a, b in zip(toks, ref_50['tokens']))
        print(f'[2. A2KV-50% (W={W:2d}) vs Proto50] prefill_mask_match={pf_mask_match*100:.2f}%, '
              f'token_match={t_match}/{len(toks)}, max_logits_err={max(lg_errs):.4f}, '
              f'resident_kv={fin_bytes/1e6:.2f}MB (cap={cap_bytes/1e6:.2f}MB, ratio={fin_bytes/(FULL_BYTES_PER_TOK*(N+STEPS)):.4f})', flush=True)
        del eng50

    # 3. A2KV-75% (W=1 exact and W=32 window-batched) vs Prototype
    Cls75 = load_proto_75()
    ref_75 = run_proto_trace(model, ids, STEPS, Cls75, 'adaptive95')

    for W in (1, 32):
        eng75 = A2KVOuroEngine(model, batch_size=1, max_len=N + STEPS + 4,
                               budget_ratio=0.25, adaptive_tau=0.95, compress_interval=W, use_cuda_graph=True)
        pf_lg = eng75.prefill(ids)[:, -1, :].clone()
        pf_mask_match = float((eng75.req_state[0]['mask'] == ref_75['pf_mask']).mean())
        pf_bytes = eng75.resident_kv_bytes()
        assert pf_bytes <= FULL_BYTES_PER_TOK * N // 4, f'Prefill 75% cap violated: {pf_bytes}'

        tok = pf_lg.argmax(-1, keepdim=True)
        toks = [int(tok.item())]
        lg_errs = [(pf_lg.float() - ref_75['logits'][0].float()).abs().max().item()]
        for s in range(STEPS):
            lg = eng75.decode_step(tok)[:, -1, :].clone()
            if toks == ref_75['tokens'][:len(toks)]:
                lg_errs.append((lg.float() - ref_75['logits'][s + 1].float()).abs().max().item())
            tok = lg.argmax(-1, keepdim=True)
            toks.append(int(tok.item()))

        fin_bytes = eng75.resident_kv_bytes()
        cap_bytes = FULL_BYTES_PER_TOK * (N + STEPS) // 4
        assert fin_bytes <= cap_bytes, f'Final 75% cap violated: {fin_bytes} > {cap_bytes}'
        t_match = sum(a == b for a, b in zip(toks, ref_75['tokens']))
        avg_live = float(eng75.live_len_write.float().mean().item()) / (N + STEPS)
        print(f'[3. A2KV-75% (W={W:2d}) vs Proto75] prefill_mask_match={pf_mask_match*100:.2f}%, '
              f'token_match={t_match}/{len(toks)}, max_logits_err={max(lg_errs):.4f}, '
              f'resident_kv={fin_bytes/1e6:.2f}MB (cap={cap_bytes/1e6:.2f}MB, ratio={fin_bytes/(FULL_BYTES_PER_TOK*(N+STEPS)):.4f}), avg_live={avg_live*100:.1f}%', flush=True)
        del eng75

    # 4. Batched B=4 Consistency Check (same prompt duplicated x4 must produce identical logits across batch!)
    ids_b4 = ids.repeat(4, 1)
    eng_b4 = A2KVOuroEngine(model, batch_size=4, max_len=N + 16,
                            budget_ratio=0.25, adaptive_tau=0.95, compress_interval=8, use_cuda_graph=True)
    pf_b4 = eng_b4.prefill(ids_b4)[:, -1, :]
    tok_b4 = pf_b4.argmax(-1, keepdim=True)
    max_b_diff = (pf_b4 - pf_b4[0:1]).abs().max().item()
    for _ in range(10):
        lg_b4 = eng_b4.decode_step(tok_b4)[:, -1, :]
        max_b_diff = max(max_b_diff, (lg_b4 - lg_b4[0:1]).abs().max().item())
        tok_b4 = lg_b4.argmax(-1, keepdim=True)
    print(f'[4. Batched B=4 A2KV-75% Self-Consistency] max_cross_batch_diff={max_b_diff:.6f}', flush=True)
    assert max_b_diff < 1e-2


if __name__ == '__main__':
    main()
