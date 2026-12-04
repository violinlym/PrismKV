"""Complete Algorithm Ablation Suite (A1: 2x2 Policy Decoupling, A2: Dynamic vs Static Ratios, A4: Delta & W_obs).

Evaluates on Ouro-1.4B under the EXACT SAME frozen SP_G10_C64 backbone, anchors, CUDA Graph engine
(`stats_stride=1`, batched B=12 for GSM8K/MBPP+, single-seq B=1 with GPU-accelerated static/parallel
head-uniform solvers for RULER-16K), and official dataset scorers (`GSM8K`, `MBPP+` EvalPlus, `RULER-16K`).

  A1 (2x2 Operator Decoupling @ 4x / br=0.25):
    - `a1_exactK_centV`  : Exact-K + Centroid-V (PrismKV)
    - `a1_exactK_exactV` : Exact-K + Exact-V
    - `a1_centK_centV`   : Centroid-K + Centroid-V
    - `a1_centK_exactV`  : Centroid-K + Exact-V

  A2 (Dynamic vs. Static Allocation @ equal 4x / br=0.25 AND zero-eviction 2x / br=0.50):
    At 4x (br=0.25, exact 2.0 slots/tok, Exact-K + Centroid-V):
    - `a1_exactK_centV`  : PrismKV full dynamic across layers, heads, tokens
    - `a2_head_uniform`  : Dynamic across tokens/(M_K,M_V) within each head, FIXED equal 25% budget per (l,h)
    - `a2_static_1_1`    : Static uniform (M_K=1, M_V=1) on 100% tokens (exact 25%, 0% eviction)
    - `a2_static_2_1`    : Static fixed K:V=2:1 -> (M_K=2, M_V=1) on top-66.7% tokens per head (exact 25%)
    - `a2_static_3_1`    : Static fixed K:V=3:1 -> (M_K=3, M_V=1) on top-50.0% tokens per head (exact 25%)
    At 2x (br=0.50, exact 4.0 slots/tok, 0% token eviction!):
    - (ref: PrismKV full dynamic 2x `head_a2kv_v4_50`)
    - `a2_2x_static_2_2` : Static uniform (M_K=2, M_V=2) [1:1] on 100% tokens (exact 50%, 0% eviction)
    - `a2_2x_static_3_1` : Static uniform (M_K=3, M_V=1) [3:1] on 100% tokens (exact 50%, 0% eviction)

  A4 (Hyperparameter Sensitivity @ 4x / br=0.25):
    - Decode recompression interval Delta in {16, 32 (ref), 64, 128}
    - Prefill local observation window W_obs in {64, 128, 256, 512 (ref), 1024} (+ exact prefill obs latency ms)
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import gc
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
SYS_DIR = HERE.parent
sys.path.insert(0, str(SYS_DIR))
sys.path.insert(0, str(HERE))

from a2kv_backbone import NUM_HEADS, NUM_LAYERS, PackedOuroBackbone
from a2kv_v4_k0_ops import (
    HeadA2KVv4BatchedEngine,
    HeadA2KVv4JointEngine,
    _PAIRS,
    _POPCOUNT_LUT,
    extract_shared_v4j_prefill,
    select_anchors_v4j_cpu_omp,
    solve_v4_joint_k0_cpu_omp,
)
from datasets import (
    MODEL_DIR,
    load_dataset as load_orig_dataset,
)


@torch.inference_mode()
def _select_static_loops_gpu(
    d6_k: np.ndarray, avail_k: np.ndarray, anchor_k: np.ndarray, m_target: int, device: torch.device,
) -> np.ndarray:
    """GPU-accelerated farthest-point loop selection (2ms vs 4,000ms CPU at N=16K!).

    d6_k: [L, H, N, 6] fp32, avail_k: [L, H, N] uint8, anchor_k: [L, H] uint8 -> mask [L, H, N] uint8.
    """
    L, H, N, _ = d6_k.shape
    d6_t = torch.from_numpy(np.ascontiguousarray(d6_k)).to(device, dtype=torch.float32, non_blocking=True)
    av_t = torch.from_numpy(np.ascontiguousarray(avail_k)).to(device, dtype=torch.uint8, non_blocking=True)
    anc_t = torch.from_numpy(np.ascontiguousarray(anchor_k)).to(device, dtype=torch.long, non_blocking=True)

    dmat = torch.zeros((L, H, N, 4, 4), device=device, dtype=torch.float32)
    for pi, (i, j) in enumerate(_PAIRS):
        v = d6_t[:, :, :, pi]
        dmat[:, :, :, i, j] = v
        dmat[:, :, :, j, i] = v

    bits = torch.tensor([1, 2, 4, 8], device=device, dtype=torch.uint8)
    ar4 = torch.arange(4, device=device, dtype=torch.long)
    av_b = (av_t.unsqueeze(-1) & bits) != 0  # [L, H, N, 4]
    anc_b = (ar4.view(1, 1, 1, 4) == anc_t.unsqueeze(-1).unsqueeze(-1)) & av_b
    has_anc = anc_b.any(dim=-1, keepdim=True)
    if not bool(has_anc.all().item()):
        first_av = av_b.to(torch.uint8).argmax(dim=-1, keepdim=True)
        fb = (ar4.view(1, 1, 1, 4) == first_av) & av_b
        sel_b = torch.where(has_anc, anc_b, fb)
    else:
        sel_b = anc_b

    inf_val = torch.tensor(1e38, device=device, dtype=torch.float32)
    neg_one = torch.tensor(-1.0, device=device, dtype=torch.float32)
    for _ in range(max(0, m_target - 1)):
        # d_to_sel[l, h, t, r] = min_{j in sel} dmat[l, h, t, r, j]
        d_to_sel = torch.where(sel_b.unsqueeze(-2), dmat, inf_val).min(dim=-1).values
        cand_score = torch.where(av_b & (~sel_b), d_to_sel, neg_one)
        best_val, best_r = cand_score.max(dim=-1, keepdim=True)
        add_b = (ar4.view(1, 1, 1, 4) == best_r) & (best_val >= 0.0)
        sel_b = sel_b | add_b

    mask_t = (sel_b.to(torch.uint8) * bits).sum(dim=-1).to(torch.uint8)
    return mask_t.cpu().numpy()


class _AblationSolveMixin:
    """Shared pluggable `_solve` for A2 (Dynamic vs Head-Uniform vs Static Ratios)."""

    def _solve(self, d6, scale_lhk, cov_lr, cov2_lr, peak_lr, cov_q, eligible, avail, anchor_lhk, budget_ratio_override=None):
        alloc_mode = getattr(self, 'alloc_mode', 'dynamic_full')
        if alloc_mode == 'dynamic_full':
            return super()._solve(d6, scale_lhk, cov_lr, cov2_lr, peak_lr, cov_q, eligible, avail, anchor_lhk, budget_ratio_override)

        L, H, _, N, _ = d6.shape
        wK, wV, evict_cost, peak_lh, mass_V = self._build_weights_and_evict(cov_lr, cov2_lr, peak_lr, cov_q)
        recent = min(N, max(self.recent_min, math.ceil(self.recent_frac * N)))
        sink_end = min(N, max(0, self.sink_tokens))
        prot = np.zeros((L, H, N), dtype=np.uint8)
        if sink_end > 0:
            prot[:, :, :sink_end] = 1
        if recent > 0:
            prot[:, :, N - recent:] = 1

        if anchor_lhk is None:
            d6_shape = d6 / np.maximum(d6.sum(axis=-1, keepdims=True), 1e-8)
            if N > sink_end + 4:
                d6_anc = np.ascontiguousarray(d6_shape[:, :, :, sink_end:, :], dtype=np.float32)
                wK_ns = wK[:, :, sink_end:, :]
                wV_ns = wV[:, :, sink_end:, :]
                wK_anc = np.ascontiguousarray(wK_ns / np.maximum(wK_ns.sum(axis=2, keepdims=True), 1e-8), dtype=np.float32)
                wV_anc = np.ascontiguousarray(wV_ns / np.maximum(wV_ns.sum(axis=2, keepdims=True), 1e-8), dtype=np.float32)
            else:
                d6_anc, wK_anc, wV_anc = d6_shape, wK, wV
            anchor_lhk = select_anchors_v4j_cpu_omp(
                d6_anc, wK_anc, wV_anc, restrict_23=self.restrict_23, num_threads=self.omp_threads,
            )

        br_eff = min(1.0, max(0.0, float(self.budget_ratio if budget_ratio_override is None else budget_ratio_override)))

        if alloc_mode == 'head_uniform':
            # Same exact PrismKV convex-hull objective, STRICTLY EQUAL budget per (l, h) -> zero cross-layer/head transfer!
            bud_lh = int(math.floor(4 * 2 * N * br_eff))
            chosen = np.zeros((L, H, 2, N), dtype=np.uint8)

            def _solve_layer(l: int):
                for h in range(H):
                    c1 = solve_v4_joint_k0_cpu_omp(
                        d6[l:l + 1, h:h + 1], scale_lhk[l:l + 1, h:h + 1],
                        wK[l:l + 1, h:h + 1], wV[l:l + 1, h:h + 1],
                        evict_cost[l:l + 1, h:h + 1], avail[l:l + 1, h:h + 1],
                        eligible[l:l + 1, h:h + 1], prot[l:l + 1, h:h + 1],
                        anchor_lhk[l:l + 1, h:h + 1],
                        total_budget_vecs=bud_lh,
                        k_centroid=self.k_centroid, v_centroid=self.v_centroid,
                        allow_evict=self.allow_evict, evict_additive=self.evict_additive,
                        num_threads=1,
                    )
                    chosen[l, h] = c1[0, 0]

            nw = max(1, min(L, int(self.omp_threads)))
            if nw > 1:
                with ThreadPoolExecutor(max_workers=nw) as ex:
                    list(ex.map(_solve_layer, range(L)))
            else:
                for l in range(L):
                    _solve_layer(l)
            return chosen, anchor_lhk, peak_lh, wK, wV

        # Static fixed (M_K, M_V) modes (GPU-accelerated!):
        static_specs = {
            'static_1_1': (1, 1),  # 2 slots/tok -> 100% live at br=0.25 (4x)
            'static_2_1': (2, 1),  # 3 slots/tok -> 66.7% live at br=0.25 (4x)
            'static_3_1': (3, 1),  # 4 slots/tok -> 50.0% live at br=0.25 (4x), 100% live at br=0.50 (2x)
            'static_2_2': (2, 2),  # 4 slots/tok -> 100% live at br=0.50 (2x)
        }
        m_k, m_v = static_specs[alloc_mode]
        slots_per_tok = m_k + m_v
        keep_frac = min(1.0, (8.0 * br_eff) / float(slots_per_tok))
        n_keep = max(sink_end + recent, min(N, int(round(N * keep_frac))))

        if n_keep < N:
            sc_t = torch.from_numpy(np.ascontiguousarray(evict_cost)).to(self.device, dtype=torch.float32)
            pr_t = torch.from_numpy(np.ascontiguousarray(prot)).to(self.device, dtype=torch.uint8)
            el_t = torch.from_numpy(np.ascontiguousarray(eligible)).to(self.device, dtype=torch.uint8)
            sc_t = torch.where(pr_t != 0, torch.tensor(1e30, device=self.device), sc_t)
            sc_t = torch.where(el_t == 0, torch.tensor(-1e30, device=self.device), sc_t)
            topk_idx = torch.topk(sc_t, k=n_keep, dim=-1, largest=True, sorted=False).indices
            keep_t = torch.zeros((L, H, N), device=self.device, dtype=torch.bool)
            keep_t.scatter_(-1, topk_idx, True)
            keep_t &= (el_t != 0)
            keep_tok = keep_t.cpu().numpy()
        else:
            keep_tok = (eligible != 0)

        mk_mask = _select_static_loops_gpu(d6[:, :, 0, :, :], avail[:, :, 0, :], anchor_lhk[:, :, 0], m_k, self.device)
        mv_mask = _select_static_loops_gpu(d6[:, :, 1, :, :], avail[:, :, 1, :], anchor_lhk[:, :, 1], m_v, self.device)
        chosen = np.zeros((L, H, 2, N), dtype=np.uint8)
        chosen[:, :, 0, :] = np.where(keep_tok, mk_mask, 0)
        chosen[:, :, 1, :] = np.where(keep_tok, mv_mask, 0)
        return chosen, anchor_lhk, peak_lh, wK, wV


class AblationSingleEngine(_AblationSolveMixin, HeadA2KVv4JointEngine):
    def __init__(self, *args, alloc_mode: str = 'dynamic_full', **kwargs):
        super().__init__(*args, **kwargs)
        self.alloc_mode = str(alloc_mode)


class AblationBatchedEngine(_AblationSolveMixin, HeadA2KVv4BatchedEngine):
    def __init__(self, *args, alloc_mode: str = 'dynamic_full', **kwargs):
        super().__init__(*args, **kwargs)
        self.alloc_mode = str(alloc_mode)


def arm_config(arm: str) -> dict:
    base = dict(
        br=0.250, k_centroid=False, v_centroid=True, alloc_mode='dynamic_full',
        compress_interval=32, obs_window=512,
    )
    if arm == 'a1_exactK_centV':
        pass
    elif arm == 'a1_exactK_exactV':
        base.update(k_centroid=False, v_centroid=False)
    elif arm == 'a1_centK_centV':
        base.update(k_centroid=True, v_centroid=True)
    elif arm == 'a1_centK_exactV':
        base.update(k_centroid=True, v_centroid=False)
    elif arm == 'a2_head_uniform':
        base.update(alloc_mode='head_uniform')
    elif arm == 'a2_static_1_1':
        base.update(alloc_mode='static_1_1')
    elif arm == 'a2_static_2_1':
        base.update(alloc_mode='static_2_1')
    elif arm == 'a2_static_3_1':
        base.update(alloc_mode='static_3_1')
    elif arm == 'a2_2x_static_2_2':
        base.update(br=0.500, alloc_mode='static_2_2')
    elif arm == 'a2_2x_static_3_1':
        base.update(br=0.500, alloc_mode='static_3_1')
    elif arm == 'a4_delta_16':
        base.update(compress_interval=16)
    elif arm == 'a4_delta_64':
        base.update(compress_interval=64)
    elif arm == 'a4_delta_128':
        base.update(compress_interval=128)
    elif arm == 'a4_wobs_64':
        base.update(obs_window=64)
    elif arm == 'a4_wobs_128':
        base.update(obs_window=128)
    elif arm == 'a4_wobs_256':
        base.update(obs_window=256)
    elif arm == 'a4_wobs_1024':
        base.update(obs_window=1024)
    else:
        raise ValueError(f'Unknown arm: {arm}')
    return base


V4_FROZEN_KW = dict(
    k_weight_mode='mass', k_scale_mode='head_norm', k_scale=3.5,
    k_centroid=False, v_centroid=True, restrict_23=False,
    allow_evict=True, evict_additive=3, evict_c=0.0, evict_c2=2.0,
    evict_pk_support_gamma=1.0, evict_pk_c=64.0,
    evict_peak_beta=0.0, evict_raw_pk=0.0,
    peak_beta=0.15, loop_depth_gamma=0.0, peak_pool_k=15,
    sink_tokens=4, recent_frac=0.05, recent_min=16,
)


@torch.inference_mode()
def run_one_item_arm_single(eng: AblationSingleEngine, tokenizer, eos: set[int], sh: dict, it: dict, cfg: dict) -> dict:
    N = int(sh['N'])
    max_gen = int(it['max_gen'])
    until = list(it.get('until', []))

    t0 = time.perf_counter()
    eng.reset_for_arm(
        budget_ratio=cfg['br'],
        k_centroid=cfg['k_centroid'],
        v_centroid=cfg['v_centroid'],
        compress_interval=cfg['compress_interval'],
        alloc_mode=cfg['alloc_mode'],
    )
    logits = eng.load_from_shared_prefill(sh)
    pre_vecs = int(eng.last_stats['k_slots'] + eng.last_stats['v_slots'])
    pre_payload = pre_vecs / float(NUM_LAYERS * 4 * NUM_HEADS * 2 * N)
    pre_k_pct = float(eng.last_stats['k_pct'])
    pre_live_pct = float(eng.last_stats['live_pct'])

    tok_id = int(logits[:, -1].argmax(-1).item())
    gen_ids = []
    tok_t = torch.empty((1, 1), device='cuda', dtype=torch.long)

    for _ in range(max_gen):
        gen_ids.append(tok_id)
        if tok_id in eos:
            break
        if until:
            txt_now = tokenizer.decode(gen_ids[-24:], skip_special_tokens=False)
            if any(u and u in txt_now for u in until):
                break
        tok_t[0, 0] = tok_id
        lg = eng.decode_step(tok_t, use_graph=True)
        tok_id = int(lg[:, -1].argmax(-1).item())

    txt = tokenizer.decode(gen_ids, skip_special_tokens=True)
    end_n = eng.n
    end_vecs = int(eng.vec_pool.used)
    end_payload = end_vecs / float(NUM_LAYERS * 4 * NUM_HEADS * 2 * max(1, end_n))
    end_live_pct = 100.0 * float(eng.live_len_write.float().mean().item()) / float(max(1, end_n))
    sec = time.perf_counter() - t0
    return dict(
        idx=it['idx'], doc_id=it['doc_id'], task=it.get('task', ''), subtask=it['subtask'],
        prompt_tokens=N, gen_tokens=len(gen_ids), text=txt,
        actual_pre_payload=round(pre_payload, 5), actual_end_payload=round(end_payload, 5),
        pre_k_pct=round(pre_k_pct, 1), pre_live_pct=round(pre_live_pct, 2),
        end_live_pct=round(end_live_pct, 2), seconds=round(sec, 3),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--datasets', type=str, required=True, help='Comma-separated: gsm8k,mbpp_plus,ruler16k')
    ap.add_argument('--arms', type=str, required=True, help='Comma-separated arm names')
    ap.add_argument('--max_gsm8k', type=int, default=256)
    ap.add_argument('--batch_short', type=int, default=12)
    ap.add_argument('--worker_id', type=int, default=0)
    ap.add_argument('--num_workers', type=int, default=1)
    ap.add_argument('--omp_threads', type=int, default=12)
    ap.add_argument('--out_dir', type=str, default='/tmp/ablation_algo_v2')
    args = ap.parse_args()

    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_DIR, trust_remote_code=True, local_files_only=True,
        dtype=torch.bfloat16, attn_implementation='sdpa',
    ).cuda().eval()
    e = model.generation_config.eos_token_id
    eos = set(e if isinstance(e, list) else [e]) | {int(model.config.eos_token_id)}
    packed = PackedOuroBackbone(model, free_unpacked=True)

    out_root = Path(args.out_dir)
    ds_list = [x.strip() for x in args.datasets.split(',') if x.strip()]
    arm_list = [x.strip() for x in args.arms.split(',') if x.strip()]

    obs_groups: dict[int, list[tuple[str, dict]]] = {}
    max_br = 0.25
    max_delta = 32
    for a in arm_list:
        c = arm_config(a)
        obs_groups.setdefault(c['obs_window'], []).append((a, c))
        max_br = max(max_br, float(c['br']))
        max_delta = max(max_delta, int(c['compress_interval']))

    for ds in ds_list:
        items_all = load_orig_dataset(ds)
        if ds == 'gsm8k' and args.max_gsm8k > 0:
            items_all = items_all[:args.max_gsm8k]
        my_items = [it for k, it in enumerate(items_all) if k % args.num_workers == args.worker_id]
        for a in arm_list:
            (out_root / ds / a).mkdir(parents=True, exist_ok=True)

        max_need = max(len(it['context_ids']) + int(it['max_gen']) for it in my_items) + 64
        use_batched = (args.batch_short > 1 and max_need <= 3072)
        t_ds0 = time.perf_counter()

        if use_batched:
            B = int(args.batch_short)
            max_len_eng = max(2048, ((max_need + 255) // 256) * 256)
            eb = AblationBatchedEngine(
                packed, batch_size=B, max_len=max_len_eng,
                slab_ratio_cap=min(1.0, max(max_br + 0.05, 0.55)),
                compress_interval=max_delta, stats_stride=1,
                omp_threads=args.omp_threads, alloc_mode='dynamic_full',
                **V4_FROZEN_KW,
            )
            done_i = 0
            for b0 in range(0, len(my_items), B):
                chunk = my_items[b0:b0 + B]
                for wobs, grp in obs_groups.items():
                    # Check which (item, arm) pairs are missing in this chunk for this obs_window
                    any_missing = False
                    for it in chunk:
                        idx = it['idx']
                        if any(not (out_root / ds / a / f'{idx:04d}.json').exists() for a, _ in grp):
                            any_missing = True
                            break
                    if not any_missing:
                        continue
                    shs = []
                    pre_ms_list = []
                    for it in chunk:
                        ids = torch.tensor([it['context_ids']], device='cuda', dtype=torch.long)
                        tp0 = time.perf_counter()
                        sh = extract_shared_v4j_prefill(
                            packed, ids, obs_window=wobs, omp_threads=args.omp_threads,
                            compute_qproj=False, obs_decay_tau=64.0, obs_decay_bg=0.15,
                            obs_unit_mean=True, obs_pk_pow=0.50,
                        )
                        pre_ms_list.append((time.perf_counter() - tp0) * 1e3)
                        shs.append(sh)

                    for a, c in grp:
                        sub_bi = [bi for bi, it in enumerate(chunk) if not (out_root / ds / a / f"{it['idx']:04d}.json").exists()]
                        if not sub_bi:
                            continue
                        sub_shs = [shs[bi] for bi in sub_bi]
                        sub_its = [chunk[bi] for bi in sub_bi]
                        sub_pms = [pre_ms_list[bi] for bi in sub_bi]
                        eb.k_centroid = c['k_centroid']
                        eb.v_centroid = c['v_centroid']
                        eb.compress_interval = c['compress_interval']
                        eb.alloc_mode = c['alloc_mode']
                        br_l = [float(c['br'])] * len(sub_its)
                        mg_l = [int(it['max_gen']) for it in sub_its]
                        un_l = [list(it.get('until', [])) for it in sub_its]
                        ta0 = time.perf_counter()
                        outs = eb.generate_batch_from_shared(sub_shs, br_l, br_l, mg_l, un_l, tokenizer, eos)
                        per_sec = round((time.perf_counter() - ta0) / max(1, len(sub_its)), 3)
                        for it, o, pms in zip(sub_its, outs, sub_pms):
                            idx = it['idx']
                            rec = dict(
                                idx=idx, doc_id=it['doc_id'], task=it.get('task', ds), subtask=it['subtask'],
                                method=a, obs_window=wobs, prefill_obs_ms=round(pms, 2),
                                prompt_tokens=len(it['context_ids']), gen_tokens=len(o['gen']),
                                text=tokenizer.decode(o['gen'], skip_special_tokens=True),
                                actual_pre_payload=round(o['pre_pld'], 5),
                                actual_end_payload=round(o['end_pld'], 5),
                                pre_k_pct=o['pre_stats']['k_pct'],
                                pre_live_pct=round(o['pre_live'], 2),
                                end_live_pct=round(o['end_live'], 2),
                                seconds=per_sec,
                            )
                            dst = out_root / ds / a / f'{idx:04d}.json'
                            tmp = dst.with_suffix(f'.w{args.worker_id}.tmp')
                            tmp.write_text(json.dumps(rec, ensure_ascii=False))
                            tmp.replace(dst)
                    del shs
                done_i += len(chunk)
                el = time.perf_counter() - t_ds0
                eta = el / max(1, done_i) * (len(my_items) - done_i)
                print(f'[W{args.worker_id}/{args.num_workers}] {ds} (B={B}) {done_i}/{len(my_items)} (elapsed={el:.0f}s, eta={eta:.0f}s)', flush=True)
            eb.close()
            del eb
        else:
            max_len_eng = max(2048, ((max_need + 255) // 256) * 256)
            eng = AblationSingleEngine(
                packed, max_len=max_len_eng, budget_ratio=max_br, slab_ratio_cap=max(max_br + 0.02, 0.30),
                compress_interval=max_delta, stats_stride=1,
                omp_threads=args.omp_threads, alloc_mode='dynamic_full',
                **V4_FROZEN_KW,
            )
            done_i = 0
            for it in my_items:
                idx = it['idx']
                for wobs, grp in obs_groups.items():
                    missing = [(a, c) for a, c in grp if not (out_root / ds / a / f'{idx:04d}.json').exists()]
                    if not missing:
                        continue
                    ids = torch.tensor([it['context_ids']], device='cuda', dtype=torch.long)
                    t_pre0 = time.perf_counter()
                    sh = extract_shared_v4j_prefill(
                        packed, ids, obs_window=wobs, omp_threads=args.omp_threads,
                        compute_qproj=False, obs_decay_tau=64.0, obs_decay_bg=0.15,
                        obs_unit_mean=True, obs_pk_pow=0.50,
                    )
                    pre_ms = (time.perf_counter() - t_pre0) * 1e3
                    for a, c in missing:
                        rec = run_one_item_arm_single(eng, tokenizer, eos, sh, it, c)
                        rec['method'] = a
                        rec['obs_window'] = wobs
                        rec['prefill_obs_ms'] = round(pre_ms, 2)
                        dst = out_root / ds / a / f'{idx:04d}.json'
                        tmp = dst.with_suffix(f'.w{args.worker_id}.tmp')
                        tmp.write_text(json.dumps(rec, ensure_ascii=False))
                        tmp.replace(dst)
                    del sh
                done_i += 1
                if done_i % 4 == 0 or done_i == len(my_items):
                    el = time.perf_counter() - t_ds0
                    eta = el / max(1, done_i) * (len(my_items) - done_i)
                    print(f'[W{args.worker_id}/{args.num_workers}] {ds} (B=1) {done_i}/{len(my_items)} (elapsed={el:.0f}s, eta={eta:.0f}s)', flush=True)
            eng.close()
            del eng
        gc.collect()
        torch.cuda.empty_cache()

    print(f'[W{args.worker_id}] ALL DONE!', flush=True)


if __name__ == '__main__':
    main()
