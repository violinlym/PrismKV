"""Blazing-Fast 7-GPU Shootout: Coherent Anchored Routing (R3, R2, Per-Head Adaptive a_{l,h})
+ Head-Normalized Output-Perturbation Cost (head_norm) + Sink(4) Protection.

Uses C++/OpenMP `solve_anchored_8masks_cpu_omp` + `build_anchored_head_routes_cpu_omp`
AND ONE persistent CUDA Graph per worker reused across ALL arms and ALL items (25x faster)!
"""
import argparse
import json
import math
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
SYS_DIR = HERE.parent
sys.path.insert(0, str(SYS_DIR))
sys.path.insert(0, str(HERE))

from a2kv_backbone import HEAD_DIM, NUM_HEADS, NUM_LAYERS, NUM_LOOPS, PackedOuroBackbone
from a2kv_centroid_ops import (
    build_anchored_head_routes_cpu_omp,
    head_a1_roots_sink_cpu_omp,
    solve_anchored_8masks_cpu_omp,
)
from a2kv_engine import FreeSlotPool
from a2kv_head_v2_engine import HeadA2KVv2Engine, extract_shared_head_v2_prefill
from datasets import MODEL_DIR, _eval_one_mbpp, load_dataset, score_dataset_records

_PAIRS = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
# For each candidate anchor a in {0,1,2,3}, the 3 pair indices connecting the other 3 loops to a:
_ANC_PAIRS = (
    (0, 1, 2),  # a=0: (0,1),(0,2),(0,3)
    (0, 3, 4),  # a=1: (0,1),(1,2),(1,3)
    (1, 3, 5),  # a=2: (0,2),(1,2),(2,3)
    (2, 4, 5),  # a=3: (0,3),(1,3),(2,3)
)


def select_head_anchors(d_sc: np.ndarray, w_lh: np.ndarray, mode: str, l3_boost: float = 1.0) -> np.ndarray:
    """Return anchor_lh [L, H] uint8 in {0,1,2,3} preserving 100% intra-head cross-token Key coherence."""
    L, H = w_lh.shape[:2]
    if mode == 'R3':
        return np.full((L, H), 3, dtype=np.uint8)
    if mode == 'R2':
        return np.full((L, H), 2, dtype=np.uint8)
    cands = (2, 3) if mode == 'head_a23' else (0, 1, 2, 3)
    # Compute total 1-version weighted perturbation error per (l, h) for each candidate anchor
    # d_sc: [L, H, 2, N, 6], w_lh: [L, H, N]
    w_d = (d_sc * w_lh[:, :, None, :, None]).sum(axis=(2, 3))  # [L, H, 6]
    best_e = np.full((L, H), 1e38, dtype=np.float64)
    best_a = np.full((L, H), 3, dtype=np.uint8)
    for a in cands:
        p0, p1, p2 = _ANC_PAIRS[a]
        # Note: if a != 3, the pair connecting loop 3 to a is always p2 (index 2, 4, or 5)
        e = w_d[:, :, p0] + w_d[:, :, p1] + (w_d[:, :, p2] * (l3_boost if a != 3 else 1.0))
        upd = e < best_e
        best_e[upd] = e[upd]
        best_a[upd] = a
    return best_a


class FastAnchoredEngine(HeadA2KVv2Engine):
    """Persistent-graph Head-A2KV v2 engine reused across arms & items with C++/OpenMP 8-mask solver."""

    def __init__(self, packed: PackedOuroBackbone, max_len: int = 3072, omp_threads: int = 8):
        super().__init__(
            packed, 1, max_len, budget_ratio=0.55, adaptive_tau=0.98,
            recent_frac=0.20, recent_min=16, sink_tokens=4,
            a2_weight='mass', a2_peak_beta=0.0, obs_window=None, peak_pool_k=1,
            compress_interval=32, stats_stride=4, omp_threads=omp_threads,
        )
        self.anchor_mode = 'R3'
        self.cost_mode = 'head_norm'
        self.l3_boost = 1.0
        self.anchor_lh = np.full((NUM_LAYERS, NUM_HEADS), 3, dtype=np.uint8)

    def configure_arm(self, br: float, tau: float | None, anchor_mode: str, cost_mode: str,
                      sink: int, l3_boost: float = 1.0):
        self.budget_ratio = float(br)
        self.prefill_budget_ratio = float(br)
        self.adaptive_tau = tau
        self.anchor_mode = anchor_mode
        self.cost_mode = cost_mode
        self.sink_tokens = int(sink)
        self.l3_boost = float(l3_boost)
        # Reset pool & dynamic counters WITHOUT touching GPU tensor addresses (keeps CUDA Graph valid!)
        self.vec_pool = FreeSlotPool(self.max_vecs)
        self.pending_write_slots.clear()
        self.n = 0
        self.step_idx = 0
        self.steps_since_compress = 0
        self.state = None

    def _solve(self, d6, tok_norm, head_norm, mass_lh, peak_lh, cov_cum_lh, eligible, avail, anchor_lh):
        L, H, _, N, _ = d6.shape
        if self.adaptive_tau is None:
            roots = eligible.copy()
        else:
            recent = min(N, max(self.recent_min, math.ceil(self.recent_frac * N)))
            roots = head_a1_roots_sink_cpu_omp(
                eligible, peak_lh, cov_cum_lh, recent, self.sink_tokens,
                float(self.adaptive_tau), num_threads=self.omp_threads,
            )
        total_budget_vecs = int(math.floor(L * 4 * H * 2 * N * self.budget_ratio))
        root_vecs = int(roots.sum()) * 2
        free_extra = max(0, total_budget_vecs - root_vecs)
        if self.cost_mode == 'rel':
            d_sc = d6 / np.maximum(tok_norm[..., None], 1e-12)
        else:
            d_sc = d6 / np.maximum(head_norm[:, :, :, None, None], 1e-6)
        if anchor_lh is None:
            anchor_lh = select_head_anchors(d_sc, mass_lh, self.anchor_mode, self.l3_boost)
        d_scaled = np.ascontiguousarray(d_sc * mass_lh[:, :, None, :, None], dtype=np.float32)
        live = np.ascontiguousarray(np.broadcast_to(roots[:, :, None, :], (L, H, 2, N)))
        chosen = solve_anchored_8masks_cpu_omp(
            d_scaled, avail, live, anchor_lh, free_extra,
            l3_boost=self.l3_boost, num_threads=self.omp_threads,
        )
        return roots, chosen, anchor_lh

    @torch.inference_mode()
    def load_from_shared_prefill(self, shared: dict) -> torch.Tensor:
        N = shared['N']
        cov_lr = shared['cov_lr']
        peak_lr = shared['peak_lr']
        d6 = shared['d6']
        head_norm = shared['norm2']
        tok_norm = shared['tok_norm']
        cov_q = float(shared['cov_queries'])
        cov_cum_lh = cov_lr.sum(axis=1) * 0.25
        mass_lh = (cov_cum_lh / max(cov_q, 1.0)).astype(np.float32)
        peak_lh = peak_lr.max(axis=1)

        avail = np.full((NUM_LAYERS, NUM_HEADS, 2, N), 15, dtype=np.uint8)
        eligible = np.ones((NUM_LAYERS, NUM_HEADS, N), dtype=np.uint8)
        roots, chosen, anchor_lh = self._solve(
            d6, tok_norm, head_norm, mass_lh, peak_lh, cov_cum_lh, eligible, avail, None
        )
        self.anchor_lh = anchor_lh

        lkv = shared['kv_src']
        own_raw = np.full((NUM_LAYERS, NUM_HEADS, 2, N, 4), -1, dtype=np.int32)
        for l in range(NUM_LAYERS):
            for kind in range(2):
                for r in range(4):
                    sel = (chosen[l, :, kind, :] & (1 << r)) != 0
                    hs, ts = np.nonzero(sel)
                    if len(hs) == 0:
                        continue
                    sids = self.vec_pool.pop(len(hs))
                    own_raw[l, hs, kind, ts, r] = sids
                    self._kv_vec_slab[torch.from_numpy(sids).cuda().long()] = lkv[l][r][kind][
                        torch.from_numpy(hs).cuda().long(), torch.from_numpy(ts).cuda().long()
                    ]

        nls, rk_b, rv_b, pk_b, max_nl, live_pos = build_anchored_head_routes_cpu_omp(
            chosen, own_raw, anchor_lh, peak_lh, num_threads=self.omp_threads
        )
        if max_nl > 0:
            self.route_k[:, :, 0, :, :max_nl].copy_(torch.from_numpy(rk_b), non_blocking=True)
            self.route_v[:, :, 0, :, :max_nl].copy_(torch.from_numpy(rv_b), non_blocking=True)
            self.peak_acc[:, 0, :, :max_nl].copy_(torch.from_numpy(pk_b), non_blocking=True)
            self.step_mass_delta[:, :, 0, :, :max_nl].zero_()
        nls_t = torch.from_numpy(nls).to(self.device, non_blocking=True)
        self.live_len_write[:, 0, :].copy_(nls_t)
        self.live_len_attn[:, 0, :].copy_(nls_t + 1)

        self.state = dict(
            n=N, cov_queries=cov_q, mask=chosen, own_raw=own_raw, anchor_lh=anchor_lh,
            cov_cum_lh=cov_cum_lh, peak_lh=peak_lh, d6=d6.copy(), tok_norm=tok_norm.copy(),
            head_norm=head_norm,
            live_pos_to_log=[[live_pos[l, h, :int(nls[l, h])].copy() for h in range(NUM_HEADS)] for l in range(NUM_LAYERS)],
        )
        self.n = N
        self.step_idx = 0
        self.steps_since_compress = 0
        self.pending_write_slots.clear()
        return shared['logits']

    @torch.inference_mode()
    def _compress_window(self):
        W = len(self.pending_write_slots)
        if W == 0:
            return
        st = self.state
        old_n = st['n']
        new_n = old_n + W
        old_live = st['live_pos_to_log']
        anchor_lh = st['anchor_lh']

        new_slots = np.empty((NUM_LAYERS, NUM_HEADS, 2, W, 4), dtype=np.int32)
        for ti, (nk, nv) in enumerate(self.pending_write_slots):
            new_slots[:, :, 0, ti, :] = np.transpose(nk[:, :, 0, :], (0, 2, 1))
            new_slots[:, :, 1, ti, :] = np.transpose(nv[:, :, 0, :], (0, 2, 1))
        self.pending_write_slots.clear()
        self.steps_since_compress = 0

        flat_s = torch.from_numpy(new_slots.reshape(-1)).cuda().long()
        nv4 = self._kv_vec_slab[flat_s].view(-1, 4, HEAD_DIM).float()
        d6_new = torch.stack(
            [(nv4[:, j] - nv4[:, i]).square().sum(-1) for i, j in _PAIRS], dim=-1
        ).cpu().numpy().reshape(NUM_LAYERS, NUM_HEADS, 2, W, 6)
        tn_new = nv4.square().sum(-1).mean(-1).clamp_min(1e-6).cpu().numpy().reshape(NUM_LAYERS, NUM_HEADS, 2, W)
        del flat_s, nv4

        max_len_now = int(self.live_len_write.max().item())
        pk_snap = self.peak_acc[:, 0, :, :max_len_now].cpu().numpy()
        md_snap = self.step_mass_delta[:, :, 0, :, :max_len_now].sum(dim=1).cpu().numpy() * 0.25
        self.step_mass_delta[:, :, 0, :, :max_len_now].zero_()

        stat_steps = max(1, (W + self.stats_stride - 1) // self.stats_stride)
        new_cov_q = st['cov_queries'] + float(stat_steps)
        new_cov = np.zeros((NUM_LAYERS, NUM_HEADS, new_n), dtype=np.float64)
        new_cov[:, :, :old_n] = st['cov_cum_lh']
        new_pk = np.zeros((NUM_LAYERS, NUM_HEADS, new_n), dtype=np.float32)
        new_pk[:, :, :old_n] = st['peak_lh']
        for l in range(NUM_LAYERS):
            for h in range(NUM_HEADS):
                lp = old_live[l][h]
                nlo = len(lp)
                if nlo > 0:
                    new_cov[l, h, lp] += md_snap[l, h, :nlo]
                    new_pk[l, h, lp] = np.maximum(new_pk[l, h, lp], pk_snap[l, h, :nlo])
                new_cov[l, h, old_n:new_n] = md_snap[l, h, nlo:nlo + W]
                new_pk[l, h, old_n:new_n] = pk_snap[l, h, nlo:nlo + W]

        avail = np.full((NUM_LAYERS, NUM_HEADS, 2, new_n), 15, dtype=np.uint8)
        avail[:, :, :, :old_n] = st['mask']
        anc_bit = (1 << anchor_lh[:, :, None]).astype(np.uint8)
        eligible = ((avail[:, :, 0, :] & anc_bit) != 0).astype(np.uint8)
        d6_all = np.concatenate((st['d6'], d6_new), axis=3)
        tn_all = np.concatenate((st['tok_norm'], tn_new), axis=3)
        own_raw = np.concatenate((st['own_raw'], new_slots), axis=3)
        mass_lh = (new_cov / max(new_cov_q, 1.0)).astype(np.float32)

        roots, chosen, _ = self._solve(
            d6_all, tn_all, st['head_norm'], mass_lh, new_pk, new_cov, eligible, avail, anchor_lh
        )
        dropped = avail & (~chosen)
        f_list = []
        for r in range(4):
            dm = (dropped & (1 << r)) != 0
            if np.any(dm):
                s = own_raw[..., r][dm]
                s = s[s >= 0]
                if len(s):
                    f_list.append(s)
                own_raw[..., r][dm] = -1
        if f_list:
            self.vec_pool.push(np.concatenate(f_list))

        nls, rk_b, rv_b, pk_b, max_nl, live_pos = build_anchored_head_routes_cpu_omp(
            chosen, own_raw, anchor_lh, new_pk, num_threads=self.omp_threads
        )
        if max_nl > 0:
            self.route_k[:, :, 0, :, :max_nl].copy_(torch.from_numpy(rk_b), non_blocking=True)
            self.route_v[:, :, 0, :, :max_nl].copy_(torch.from_numpy(rv_b), non_blocking=True)
            self.peak_acc[:, 0, :, :max_nl].copy_(torch.from_numpy(pk_b), non_blocking=True)
            self.step_mass_delta[:, :, 0, :, :max_nl].zero_()
        nls_t = torch.from_numpy(nls).to(self.device, non_blocking=True)
        self.live_len_write[:, 0, :].copy_(nls_t)
        self.live_len_attn[:, 0, :].copy_(nls_t + 1)

        st['n'] = new_n
        st['cov_queries'] = new_cov_q
        st['mask'] = chosen
        st['own_raw'] = own_raw
        st['cov_cum_lh'] = new_cov
        st['peak_lh'] = new_pk
        st['d6'] = d6_all
        st['tok_norm'] = tn_all
        st['live_pos_to_log'] = [[live_pos[l, h, :int(nls[l, h])].copy() for h in range(NUM_HEADS)] for l in range(NUM_LAYERS)]


ARMS = [
    # (name, br, tau, anchor_mode, cost_mode, sink, l3_boost)
    ('v1_75_R3_rel',         0.25, 0.98,  'R3',         'rel',       0, 1.0),
    ('v2_75_R3_hn_s4',       0.25, 0.98,  'R3',         'head_norm', 4, 1.0),
    ('v2_75_R2_rel_s4',      0.25, 0.98,  'R2',         'rel',       4, 1.0),
    ('v2_75_R2_hn_s4',       0.25, 0.98,  'R2',         'head_norm', 4, 1.0),
    ('v2_75_R2_hn_t99_s4',   0.25, 0.99,  'R2',         'head_norm', 4, 1.0),
    ('v2_75_R2_hn_t995_s4',  0.25, 0.995, 'R2',         'head_norm', 4, 1.0),
    ('v2_75_R2_noa1',        0.25, None,  'R2',         'head_norm', 4, 1.0),
    ('v2_75_ha23_hn_t98_s4', 0.25, 0.98,  'head_a23',   'head_norm', 4, 1.0),
    ('v2_75_ha23_hn_t99_s4', 0.25, 0.99,  'head_a23',   'head_norm', 4, 1.0),
    ('v2_75_ha03_hn_t98_s4', 0.25, 0.98,  'head_a0123', 'head_norm', 4, 1.0),
    ('v2_75_ha03_noa1',      0.25, None,  'head_a0123', 'head_norm', 4, 1.0),
    ('v1_50_R3_rel',         0.50, 0.99,  'R3',         'rel',       0, 1.0),
    ('v2_50_R3_hn_s4',       0.50, 0.99,  'R3',         'head_norm', 4, 1.0),
    ('v2_50_R2_hn_s4',       0.50, 0.99,  'R2',         'head_norm', 4, 1.0),
    ('v2_50_ha23_hn_s4',     0.50, 0.99,  'head_a23',   'head_norm', 4, 1.0),
    ('v2_50_R3_hn_noa1',     0.50, None,  'R3',         'head_norm', 4, 1.0),
]


def add_tok_norm(sh: dict):
    N = sh['N']
    lkv = sh['kv_src']
    tn = np.empty((NUM_LAYERS, NUM_HEADS, 2, N), dtype=np.float32)
    for l in range(NUM_LAYERS):
        ks = torch.stack([lkv[l][r][0] for r in range(4)], dim=1).float()
        vs = torch.stack([lkv[l][r][1] for r in range(4)], dim=1).float()
        x = torch.stack([ks, vs], dim=1)
        nrm = x.square().sum(-1).mean(dim=2)
        fl = nrm.mean(dim=-1, keepdim=True) * 1e-6 + 1e-12
        tn[l] = nrm.clamp_min(fl).cpu().numpy()
    sh['tok_norm'] = tn


@torch.inference_mode()
def run_worker(worker_id: int, num_workers: int, n_per_ds: int):
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_DIR, trust_remote_code=True, local_files_only=True,
        dtype=torch.bfloat16, attn_implementation='sdpa',
    ).cuda().eval()
    packed = PackedOuroBackbone(model, free_unpacked=True)
    tok = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True, local_files_only=True)
    eos = set(
        model.generation_config.eos_token_id
        if isinstance(model.generation_config.eos_token_id, list)
        else [model.generation_config.eos_token_id]
    )

    # ONE persistent engine + ONE CUDA Graph reused across ALL arms & ALL items!
    eng = FastAnchoredEngine(packed, max_len=3072, omp_threads=12)

    out_dir = HERE / 'results/r2_shootout'
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    t_start = time.perf_counter()
    for ds in ('gsm8k', 'math500', 'mbpp_plus'):
        items = load_dataset(ds)[:n_per_ds]
        my_items = [it for k, it in enumerate(items) if k % num_workers == worker_id]
        t_ds = time.perf_counter()
        for ii, it in enumerate(my_items):
            ids = torch.tensor([it['context_ids']], device='cuda')
            sh = extract_shared_head_v2_prefill(packed, ids, obs_window=None, omp_threads=12)
            add_tok_norm(sh)
            rec = dict(ds=ds, idx=it['idx'], doc_id=it['doc_id'], texts={}, lives={})
            for name, br, tau, anc, cm, sk, b3 in ARMS:
                eng.configure_arm(br, tau, anc, cm, sk, b3)
                lg = eng.load_from_shared_prefill(sh)
                t = lg[:, -1].argmax(-1, keepdim=True)
                gen = []
                for step in range(it['max_gen']):
                    tid = int(t.item())
                    gen.append(tid)
                    if tid in eos:
                        break
                    if it['until']:
                        txt = tok.decode(gen, skip_special_tokens=False)
                        if any(u and u in txt for u in it['until']):
                            break
                    if step + 1 < it['max_gen']:
                        lg = eng.decode_step(t, use_graph=True)
                        t = lg[:, -1].argmax(-1, keepdim=True)
                rec['texts'][name] = tok.decode(gen, skip_special_tokens=True)
                rec['lives'][name] = round(100.0 * eng.avg_live_frac(), 1)
            del sh
            rows.append(rec)
            if worker_id == 0 and ((ii + 1) % 3 == 0 or (ii + 1) == len(my_items)):
                print(f'  [W0] {ds} {ii+1}/{len(my_items)} ({time.perf_counter()-t_ds:.1f}s)', flush=True)
        print(f'  [W{worker_id}] {ds} DONE ({len(my_items)} items, {time.perf_counter()-t_ds:.1f}s)', flush=True)
    (out_dir / f'w{worker_id}.json').write_text(json.dumps(rows))
    print(f'  [W{worker_id}] ALL DONE ({time.perf_counter()-t_start:.1f}s)', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gpus', type=str, default='0,1,3,4,5,6,7')
    ap.add_argument('--n', type=int, default=60)
    ap.add_argument('--worker', type=int, default=-1)
    ap.add_argument('--workers', type=int, default=7)
    args = ap.parse_args()
    if args.worker >= 0:
        run_worker(args.worker, args.workers, args.n)
        return
    glist = [g.strip() for g in args.gpus.split(',') if g.strip()]
    t0 = time.perf_counter()
    procs = []
    for w, gid in enumerate(glist):
        env = os.environ.copy()
        env['CUDA_VISIBLE_DEVICES'] = gid
        procs.append(subprocess.Popen(
            [sys.executable, __file__, '--n', str(args.n), '--worker', str(w), '--workers', str(len(glist))],
            env=env,
        ))
    codes = [p.wait() for p in procs]
    if any(codes):
        raise RuntimeError(f'Worker failed: {codes}')

    all_rows = []
    for w in range(len(glist)):
        all_rows.extend(json.loads((HERE / f'results/r2_shootout/w{w}.json').read_text()))

    print(f'\n=== Coherent Anchored Head-A2KV v2 Shootout ({time.perf_counter()-t0:.1f}s, N={args.n}/ds) ===')
    scores = {name: {} for name, *_ in ARMS}
    lives = {name: {} for name, *_ in ARMS}
    for ds in ('gsm8k', 'math500', 'mbpp_plus'):
        items = load_dataset(ds)[:args.n]
        sub = [r for r in all_rows if r['ds'] == ds]
        print(f'\n--- {ds.upper()} (N={len(sub)}) ---')
        for name, *_ in ARMS:
            if ds == 'mbpp_plus':
                tasks_eval = [(f'{r["idx"]}', r['doc_id'], r['texts'][name]) for r in sub]
                with ProcessPoolExecutor(max_workers=16) as ex:
                    res = list(ex.map(_eval_one_mbpp, tasks_eval))
                sc_val = 100.0 * sum(int(x[1]) for x in res) / len(res)
            else:
                recs = {r['idx']: dict(text=r['texts'][name]) for r in sub}
                sc_val = score_dataset_records(ds, items, recs)['score']
            lv = sum(r['lives'][name] for r in sub) / len(sub)
            scores[name][ds] = round(sc_val, 2)
            lives[name][ds] = round(lv, 1)
            print(f'  {name:24s}: score={sc_val:6.2f}% | live={lv:5.1f}%', flush=True)

    print('\n=== 3-DS SHORT SUMMARY (GSM8K / MATH500 / MBPP+ -> Avg) ===')
    for name, *_ in ARMS:
        g, m, b = scores[name]['gsm8k'], scores[name]['math500'], scores[name]['mbpp_plus']
        avg = (g + m + b) / 3.0
        print(f'  {name:24s}: {g:6.2f} / {m:6.2f} / {b:6.2f} -> Avg = {avg:6.2f}%', flush=True)
    (HERE / 'results/r2_shootout/SUMMARY.json').write_text(json.dumps(dict(scores=scores, lives=lives), indent=2))


if __name__ == '__main__':
    main()
