"""Surgical Breakdown Profiler for A2KV Prefill (TTFT) at 4K, 8K, 16K."""
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from a2kv_backbone import NUM_LAYERS, NUM_LOOPS, PackedOuroBackbone, fused_rmsnorm
from a2kv_engine import _apply_rope, _build_rightward_routes_cpu, _compute_6pair_relative
from a2kv_extreme_engine import A2KVExtremeEngine, FullKVOuroFastEngine
from a2kv_kernels import a2kv_prefill_attn_with_stats

ROOT = Path('/home/manager/A_liyanmin/Project/Loop transformer')
MODEL = ROOT / 'independent-prototypes/model'
EXP50 = ROOT / 'ouro_attention_pruning_40_source/experiments/anchor_route50_payload_full'


def sync_t():
    torch.cuda.synchronize()
    return time.perf_counter()


@torch.inference_mode()
def main():
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, trust_remote_code=True, local_files_only=True,
        dtype=torch.bfloat16, attn_implementation='sdpa',
    ).cuda().eval()
    packed = PackedOuroBackbone(model, free_unpacked=True)
    docs = json.loads((EXP50 / 'manifest2197.json').read_text())
    gsm = next(d for d in docs if d['task'] == 'gsm8k' and 300 <= len(d['context_ids']) <= 360)
    base = torch.tensor([gsm['context_ids']], device='cuda')

    # Warmup
    _ = FullKVOuroFastEngine(packed, 1, 512).prefill(base)
    e0 = A2KVExtremeEngine(packed, 1, 512, 0.50, None, 'bf16', 32, True, 8)
    _ = e0.prefill(base); e0.close(); del e0

    for N in [4096, 8192, 16384]:
        ids = base.repeat(1, (N // base.shape[1]) + 1)[:, :N].contiguous()
        gc.collect(); torch.cuda.empty_cache()

        # Full KV pure prefill (excluding engine alloc + graph capture!)
        ef = FullKVOuroFastEngine(packed, 1, N + 97)
        t0 = sync_t(); _ = ef.prefill(ids); t_full = (sync_t() - t0) * 1e3
        ef.close(); del ef; gc.collect(); torch.cuda.empty_cache()

        # A2KV-50% detailed breakdown
        eng = A2KVExtremeEngine(packed, 1, N + 97, 0.50, None, 'bf16', 32, True, 8)
        t_start = sync_t()

        pos_ids = torch.arange(N, device='cuda').unsqueeze(0)
        hidden = packed.embed_tokens(ids)
        cos, sin = packed.rotary_emb(hidden, pos_ids)

        loop_kv = [[None] * NUM_LOOPS for _ in range(NUM_LAYERS)]
        peak_all = [None] * NUM_LAYERS
        mass_all = [None] * NUM_LAYERS
        cov_all = [None] * NUM_LAYERS

        t_fwd_attn = 0.0
        t_d2h = 0.0
        for r in range(NUM_LOOPS):
            for l in range(NUM_LAYERS):
                ta = sync_t()
                q, k, v = packed.prefill_qkv(l, hidden)
                q, k = _apply_rope(q, k, cos, sin)
                o, pk, mh, cm = a2kv_prefill_attn_with_stats(q, k, v, packed.scaling)
                del q
                hidden = packed.prefill_post_attn(l, hidden, o)
                del o
                pk_1d = pk[0]; ms_1d = mh[0].mean(0) / (4.0 * N); cm_1d = cm[0].double()
                if r == 0:
                    peak_all[l], mass_all[l], cov_all[l] = pk_1d, ms_1d, cm_1d
                else:
                    peak_all[l] = torch.maximum(peak_all[l], pk_1d)
                    mass_all[l] = mass_all[l] + ms_1d
                    cov_all[l] = cov_all[l] + cm_1d
                tb = sync_t()
                t_fwd_attn += (tb - ta) * 1e3
                loop_kv[l][r] = (k[0].to('cpu'), v[0].to('cpu'))
                del k, v, pk, mh, cm
                t_d2h += (sync_t() - tb) * 1e3
            fused_rmsnorm(hidden, packed.final_norm_w, packed.eps, out=hidden)
        _ = torch.matmul(hidden[:, -1:, :], packed.lm_head_w.t())
        del hidden, cos, sin

        tr0 = sync_t()
        residual_np = np.empty((NUM_LAYERS, 2, N, 6), dtype=np.float32)
        CHUNK = 2048
        for l in range(NUM_LAYERS):
            for s0 in range(0, N, CHUNK):
                s1 = min(s0 + CHUNK, N)
                ks = [loop_kv[l][r][0][:, s0:s1, :].to('cuda') for r in range(NUM_LOOPS)]
                vs = [loop_kv[l][r][1][:, s0:s1, :].to('cuda') for r in range(NUM_LOOPS)]
                x_l = torch.stack([torch.stack(ks, dim=0), torch.stack(vs, dim=0)], dim=0)
                residual_np[l, :, s0:s1, :] = _compute_6pair_relative(x_l).cpu().numpy()
                del ks, vs, x_l
        t_resid = (sync_t() - tr0) * 1e3

        ta0 = sync_t()
        peak_np = torch.stack(peak_all, dim=0).cpu().numpy()
        mass_np = torch.stack(mass_all, dim=0).cpu().numpy()
        cov_cum_np = (torch.stack(cov_all, dim=0) * N).cpu().numpy()
        avail_np = np.full((NUM_LAYERS, 2, N), 15, dtype=np.uint8)
        chosen = eng._run_a1_a2_arrays(N, avail_np, peak_np, mass_np, cov_cum_np, residual_np)
        t_a2 = (sync_t() - ta0) * 1e3

        ts0 = sync_t()
        own_slots = np.full((NUM_LAYERS, 2, N, 4), -1, dtype=np.int32)
        for l in range(NUM_LAYERS):
            for kind in range(2):
                for r in range(NUM_LOOPS):
                    sel_toks = np.flatnonzero((chosen[l, kind] & (1 << r)) != 0)
                    if len(sel_toks) == 0:
                        continue
                    sids = eng.k_pool.pop(len(sel_toks))
                    own_slots[l, kind, sel_toks, r] = sids
                    src = loop_kv[l][r][kind]
                    sids_t = torch.from_numpy(sids).to('cuda', dtype=torch.long)
                    sub = src[:, sel_toks, :].to('cuda')
                    eng._kv_slab_hm[:, sids_t, :] = sub
            loop_kv[l] = None
            live_toks = np.flatnonzero((chosen[l, 0] & 8) != 0).astype(np.int32)
            own_live = np.transpose(own_slots[l, :, live_toks, :], (1, 0, 2))[None, ...]
            mask_live = np.transpose(chosen[l, :, live_toks], (1, 0))[None, ...]
            rt = _build_rightward_routes_cpu(own_live, mask_live)[0]
            eng.route_k[l, :, 0, :len(live_toks)] = torch.from_numpy(rt[0]).to('cuda')
            eng.route_v[l, :, 0, :len(live_toks)] = torch.from_numpy(rt[1]).to('cuda')
        t_scatter = (sync_t() - ts0) * 1e3
        t_tot = (sync_t() - t_start) * 1e3

        print(f'\n=== N={N} Prefill Breakdown (B=1) ===', flush=True)
        print(f'  Full_KV pure prefill : {t_full:7.1f} ms', flush=True)
        print(f'  A2KV-50% total       : {t_tot:7.1f} ms ({t_tot/t_full:.2f}x Full)', flush=True)
        print(f'    1. Fwd+Flash+Stats : {t_fwd_attn:7.1f} ms ({100*t_fwd_attn/t_tot:4.1f}%)', flush=True)
        print(f'    2. CPU offload D2H : {t_d2h:7.1f} ms ({100*t_d2h/t_tot:4.1f}%)', flush=True)
        print(f'    3. 6-pair residual : {t_resid:7.1f} ms ({100*t_resid/t_tot:4.1f}%)', flush=True)
        print(f'    4. A1/A2 C++ alloc : {t_a2:7.1f} ms ({100*t_a2/t_tot:4.1f}%)', flush=True)
        print(f'    5. Scatter+Routes  : {t_scatter:7.1f} ms ({100*t_scatter/t_tot:4.1f}%)', flush=True)
        eng.close(); del eng; gc.collect(); torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
