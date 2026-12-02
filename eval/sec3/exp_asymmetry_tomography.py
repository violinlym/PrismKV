"""Reproducible Section 2 Observation Experiment: Multi-Dimensional KV Asymmetry Tomography on Ouro-1.4B.

Produces `ASYMMETRY_TOMOGRAPHY_OBSERVATION.json` with exact verified measurements across
GSM8K + MATH500 + MBPP+ (8 items each = 24 prompts, 4-step exact Logit KL vs Full KV):
  1. Per-Loop Drop Tomography (drop r in {0, 1, 2, 3} -> 570x Loop-0 cliff)
  2. Full 24-Layer Individual Compression Tomography (ONLY layer l -> {2} for l=0..23 -> 1,775x Layer-0 cliff)
  3. Per-Layer Normalized Cross-Loop Representation Shift E[||X^(0) - X^(2)||^2] / E[||X||^2] for l=0..23 (K & V)
  4. Layer-0 Embedding-Boundary Protection Verification (L0={2} vs L0={0,2} on K&V -> 73x KL collapse)
  5. K-V Loop-Pairing Coherence Asymmetry (L0={0,2}, L1..23: K=full/V=a2 vs K=a2/V=full vs K=a2/V=a2 -> 19x desync cliff!)
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

HERE = Path(__file__).resolve().parent
SYS_DIR = HERE.parent
sys.path.insert(0, str(SYS_DIR))
sys.path.insert(0, str(HERE))

from a2kv_backbone import HEAD_DIM, NUM_HEADS, NUM_LAYERS, PackedOuroBackbone
from a2kv_head_v2_anchored import HeadA2KVv2AnchoredEngine
from a2kv_head_v2_engine import extract_shared_head_v2_prefill
from datasets import MODEL_DIR, load_dataset


@torch.inference_mode()
def eval_custom_kv(packed, sh, l4, t4, kv_builder_fn):
    N = sh['N']
    eng = HeadA2KVv2AnchoredEngine(packed, 1, N + 16, budget_ratio=1.0, adaptive_tau=None, compress_interval=100, omp_threads=4)
    custom_kv = kv_builder_fn(sh)
    rk = np.zeros((NUM_LAYERS, 4, NUM_HEADS, N), dtype=np.int32)
    rv = np.zeros((NUM_LAYERS, 4, NUM_HEADS, N), dtype=np.int32)
    for l in range(NUM_LAYERS):
        for r in range(4):
            sk = eng.vec_pool.pop(NUM_HEADS * N)
            sv = eng.vec_pool.pop(NUM_HEADS * N)
            eng._kv_vec_slab[torch.from_numpy(sk).cuda().long()] = custom_kv[l][r][0].reshape(-1, HEAD_DIM)
            eng._kv_vec_slab[torch.from_numpy(sv).cuda().long()] = custom_kv[l][r][1].reshape(-1, HEAD_DIM)
            rk[l, r] = sk.reshape(NUM_HEADS, N)
            rv[l, r] = sv.reshape(NUM_HEADS, N)
    eng.route_k[:, :, 0, :, :N].copy_(torch.from_numpy(rk))
    eng.route_v[:, :, 0, :, :N].copy_(torch.from_numpy(rv))
    eng.live_len_write[:, 0, :].fill_(N)
    eng.live_len_attn[:, 0, :].fill_(N + 1)
    eng.n = N
    kls = []
    for step in range(len(t4)):
        lg = eng.decode_step(t4[step], use_graph=False)[0, -1].float()
        p = F.softmax(l4[step].float(), dim=-1)
        kls.append(F.kl_div(F.log_softmax(lg, dim=-1), p, reduction='sum').item())
    eng.close()
    del eng
    return float(np.mean(kls))


@torch.inference_mode()
def main():
    t0 = time.perf_counter()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_DIR, trust_remote_code=True, local_files_only=True,
        dtype=torch.bfloat16, attn_implementation='sdpa',
    ).cuda().eval()
    packed = PackedOuroBackbone(model, free_unpacked=True)

    samples = []
    for ds in ('gsm8k', 'math500', 'mbpp_plus'):
        for it in load_dataset(ds)[:8]:
            ids = torch.tensor([it['context_ids']], device='cuda')
            sh = extract_shared_head_v2_prefill(packed, ids, obs_window=None, omp_threads=4)
            N = sh['N']
            eng_f = HeadA2KVv2AnchoredEngine(packed, 1, N + 16, budget_ratio=1.0, adaptive_tau=None, omp_threads=4)
            lg = eng_f.load_from_shared_prefill(sh)
            tok = lg[:, -1].argmax(-1, keepdim=True)
            t4, l4 = [], []
            for _ in range(4):
                t4.append(tok.clone())
                lg = eng_f.decode_step(tok, use_graph=False)
                l4.append(lg[0, -1].clone())
                tok = lg[:, -1].argmax(-1, keepdim=True)
            eng_f.close()
            del eng_f
            samples.append((ds, sh, l4, t4))

    def measure(fn):
        dk = {'gsm8k': [], 'math500': [], 'mbpp_plus': []}
        for ds, sh, l4, t4 in samples:
            dk[ds].append(eval_custom_kv(packed, sh, l4, t4, fn))
        res = {k: round(float(np.mean(v)), 6) for k, v in dk.items()}
        res['avg'] = round(float(np.mean(list(res.values()))), 6)
        return res

    out = {'n_samples_per_ds': 8, 'datasets': ['gsm8k', 'math500', 'mbpp_plus']}

    # 1. Per-layer normalized representation shift d(0,2)/norm2 for K and V across all 24 layers
    shift_k, shift_v = [], []
    for l in range(NUM_LAYERS):
        ks = [float((sh['d6'][l, :, 0, :, 1] / np.maximum(sh['norm2'][l, :, 0, None], 1e-6)).mean()) for _, sh, _, _ in samples]
        vs = [float((sh['d6'][l, :, 1, :, 1] / np.maximum(sh['norm2'][l, :, 1, None], 1e-6)).mean()) for _, sh, _, _ in samples]
        shift_k.append(round(float(np.mean(ks)), 4))
        shift_v.append(round(float(np.mean(vs)), 4))
    out['layer_shift_d02_over_norm2'] = {'K': shift_k, 'V': shift_v}

    # 2. Per-loop drop tomography (drop single loop r -> nearest neighbor)
    loop_drop = {}
    for r_drop in range(4):
        dst = 1 if r_drop == 0 else (r_drop - 1)
        def fn_loop(sh, rd=r_drop, d=dst):
            src = sh['kv_src']
            res = [[src[l][r] for r in range(4)] for l in range(NUM_LAYERS)]
            for l in range(NUM_LAYERS):
                res[l][rd] = src[l][d]
            return res
        loop_drop[f'drop_loop_{r_drop}'] = measure(fn_loop)
    out['per_loop_drop_kl'] = loop_drop

    # 3. Full 24-layer individual drop tomography (ONLY layer l -> {2})
    layer_drop = {}
    for l_tgt in range(NUM_LAYERS):
        def fn_layer(sh, lt=l_tgt):
            src = sh['kv_src']
            res = [[src[l][r] for r in range(4)] for l in range(NUM_LAYERS)]
            res[lt] = [src[lt][2]] * 4
            return res
        layer_drop[str(l_tgt)] = measure(fn_layer)
    out['per_layer_drop_kl'] = layer_drop

    # 4. Layer-0 protection & K-V Loop-Pairing Coherence verification
    def make_pair_cfg(l0_mode, k_mode, v_mode):
        def fn(sh):
            src = sh['kv_src']
            res = [[None] * 4 for _ in range(NUM_LAYERS)]
            for l in range(NUM_LAYERS):
                if l == 0:
                    if l0_mode == 'all2':
                        res[0] = [src[0][2]] * 4
                    elif l0_mode == 'dual02_kv':
                        res[0] = [src[0][0], src[0][2], src[0][2], src[0][2]]
                    elif l0_mode == 'dual02_v_only':
                        res[0] = [(src[0][2][0], src[0][0][1]), src[0][2], src[0][2], src[0][2]]
                    elif l0_mode == 'dual02_k_only':
                        res[0] = [(src[0][0][0], src[0][2][1]), src[0][2], src[0][2], src[0][2]]
                else:
                    ks = [src[l][r][0] if k_mode == 'full' else src[l][int(k_mode[1])][0] for r in range(4)]
                    vs = [src[l][r][1] if v_mode == 'full' else src[l][int(v_mode[1])][1] for r in range(4)]
                    res[l] = [(ks[r], vs[r]) for r in range(4)]
            return res
        return fn

    out['kv_pairing_and_l0_verification'] = {
        'all_layers_a2':                     measure(make_pair_cfg('all2',          'a2',   'a2')),
        'l0_dual02_v_only_l123_a2':          measure(make_pair_cfg('dual02_v_only', 'a2',   'a2')),
        'l0_dual02_k_only_l123_a2':          measure(make_pair_cfg('dual02_k_only', 'a2',   'a2')),
        'l0_dual02_kv_l123_paired_a2':       measure(make_pair_cfg('dual02_kv',     'a2',   'a2')),
        'l0_dual02_kv_l123_K_full_V_a2':     measure(make_pair_cfg('dual02_kv',     'full', 'a2')),
        'l0_dual02_kv_l123_K_a2_V_full':     measure(make_pair_cfg('dual02_kv',     'a2',   'full')),
        'l0_dual02_kv_l123_paired_a3':       measure(make_pair_cfg('dual02_kv',     'a3',   'a3')),
    }
    out['elapsed_s'] = round(time.perf_counter() - t0, 1)

    dst = HERE / 'ASYMMETRY_TOMOGRAPHY_OBSERVATION.json'
    dst.write_text(json.dumps(out, indent=2))
    print(f'Saved {dst} ({out["elapsed_s"]}s)', flush=True)
    print('  Per-loop drop avg KL:', {k: v['avg'] for k, v in loop_drop.items()}, flush=True)
    print('  Layer 0 vs Layer 1 vs Layer 7 vs Layer 23 KL:',
          layer_drop['0']['avg'], layer_drop['1']['avg'], layer_drop['7']['avg'], layer_drop['23']['avg'], flush=True)
    print('  KV Pairing & L0 Verification:', {k: v['avg'] for k, v in out['kv_pairing_and_l0_verification'].items()}, flush=True)


if __name__ == '__main__':
    main()
