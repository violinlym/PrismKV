"""8-GPU Multi-Worker Fast Validation of Core Paper Novelty:
  1. Probe M1 on Huginn-3.5B (32 Loops): exact K-only vs V-only cross-loop KL sensitivity (completing Ouro-1.4B + Ouro-2.6B + Huginn-3.5B!)
  2. Probe M2 (Exact Iso-Memory K:V Budget Split Curve at STRICTLY FIXED Total KV Bytes):
     Sweeps forced K:V budget splits (K70:V30, K60:V40, K50:V50 [SYM], K40:V60, K30:V70) vs Adaptive Joint (B_K != B_V)
     across GSM8K (128), MATH-500 (80), RULER-16K (65 = 5/subtask), LongBench (all 64) at BOTH 50% (2x) and 75% (4x)!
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

from a2kv_backbone import NUM_LOOPS, PackedOuroBackbone
from a2kv_centroid_ops import head_a1_roots_sink_cpu_omp
from a2kv_engine import FULL_BYTES_PER_TOK
from a2kv_v4_ops import (
    HeadA2KVv4UnifiedEngine,
    extract_shared_v4_prefill,
    select_anchors_v4_cpu_omp,
    solve_v4_cpu_omp,
)
from datasets import MODEL_DIR, RESULTS_ROOT, load_dataset, score_dataset_records
from huginn_eval_suite import CKPT_DIR as HUGINN_CKPT, H_CORE, H_LOOPS, HuginnRunner, build_huginn_items

SPLITS = [
    ('K70:V30',        0.70),
    ('K60:V40',        0.60),
    ('K50:V50_SYM',    0.50),
    ('K40:V60',        0.40),
    ('K30:V70',        0.30),
    ('Adaptive_Joint', None),
]


class ForcedSplitEngine(HeadA2KVv4UnifiedEngine):
    def __init__(self, *args, k_budget_frac: float | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.k_budget_frac = k_budget_frac

    def _solve(self, d6, scale_lhk, cov_lr, cov2_lr, peak_lr, cov_q, eligible, avail, anchor_lhk):
        if self.k_budget_frac is None:
            return super()._solve(d6, scale_lhk, cov_lr, cov2_lr, peak_lr, cov_q, eligible, avail, anchor_lhk)
        L, H, _, N, _ = d6.shape
        wK, wV, pk_eff, peak_lh = self._build_kv_weights(cov_lr, cov2_lr, peak_lr, cov_q)
        cov_cum_lh = cov_lr.sum(axis=1) * 0.25
        recent = min(N, max(self.recent_min, math.ceil(self.recent_frac * N)))
        sink_end = min(N, max(0, self.sink_tokens))
        if self.adaptive_tau is None or self.budget_ratio >= 0.95:
            roots = eligible.copy()
        else:
            roots = head_a1_roots_sink_cpu_omp(
                eligible, pk_eff, cov_cum_lh, recent, self.sink_tokens,
                float(self.adaptive_tau), num_threads=self.omp_threads,
            )
        total_budget_vecs = int(math.floor(L * 4 * H * 2 * N * self.budget_ratio))
        if int(roots.sum()) * 2 > total_budget_vecs:
            need_drop = (int(roots.sum()) * 2 - total_budget_vecs + 1) // 2
            prot = np.zeros((L, H, N), dtype=bool)
            if sink_end > 0: prot[:, :, :sink_end] = True
            if recent > 0: prot[:, :, N - recent:] = True
            cand = np.flatnonzero(((roots != 0) & (~prot)).ravel())
            if len(cand) >= need_drop:
                sc_c = pk_eff.ravel()[cand]
                roots.ravel()[cand[np.argpartition(sc_c, min(need_drop, len(cand) - 1))[:need_drop]]] = 0
            else:
                roots.ravel()[cand] = 0
                if int(roots.sum()) * 2 > total_budget_vecs:
                    rem = (int(roots.sum()) * 2 - total_budget_vecs + 1) // 2
                    cand2 = np.flatnonzero((roots != 0).ravel())
                    k_d = min(rem, len(cand2))
                    if k_d > 0:
                        sc2 = pk_eff.ravel()[cand2]
                        roots.ravel()[cand2[np.argpartition(sc2, min(k_d, len(cand2) - 1))[:k_d]]] = 0

        if anchor_lhk is None:
            anchor_lhk = select_anchors_v4_cpu_omp(d6, wK, wV, restrict_23=False, l0_dual=False, num_threads=self.omp_threads)

        n_live = int(roots.sum())
        bK = max(n_live, min(total_budget_vecs - n_live, int(round(total_budget_vecs * self.k_budget_frac))))
        bV = max(n_live, total_budget_vecs - bK)

        sc_only_K = scale_lhk.copy(); sc_only_K[:, :, 1] = 0.0
        ch_K = solve_v4_cpu_omp(
            d6, sc_only_K, wK, wV, avail, roots, anchor_lhk,
            total_budget_vecs=bK + n_live, l0_dual=False, v_centroid=False, vnest=False, num_threads=self.omp_threads,
        )
        sc_only_V = scale_lhk.copy(); sc_only_V[:, :, 0] = 0.0
        ch_V = solve_v4_cpu_omp(
            d6, sc_only_V, wK, wV, avail, roots, anchor_lhk,
            total_budget_vecs=bV + n_live, l0_dual=False, v_centroid=self.v_centroid, vnest=False, num_threads=self.omp_threads,
        )
        chosen = np.empty_like(ch_K)
        chosen[:, :, 0, :] = ch_K[:, :, 0, :]
        chosen[:, :, 1, :] = ch_V[:, :, 1, :]
        return roots, chosen, anchor_lhk, peak_lh, wV


def pick_items(ds: str):
    items = load_dataset(ds)
    if ds == 'gsm8k':
        return items[:128]
    if ds == 'math500':
        return items[:80]
    if ds == 'ruler16k':
        by_st = {}
        for it in items:
            by_st.setdefault(it['subtask'], []).append(it)
        return [it for st in sorted(by_st) for it in by_st[st][:5]]  # 65 items (5/subtask)
    if ds == 'longbench':
        return items  # all 64
    raise ValueError(ds)


@torch.inference_mode()
def run_huginn_m1():
    """Exact K-Only vs V-Only Cross-Loop KL sensitivity on Huginn-3.5B (32 Loops)!"""
    print("\n================ PROBE M1: K-Only vs V-Only Sensitivity (Huginn-3.5B, 32 Loops) ================", flush=True)
    tok = AutoTokenizer.from_pretrained(HUGINN_CKPT, trust_remote_code=True, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        HUGINN_CKPT, trust_remote_code=True, local_files_only=True,
        dtype=torch.bfloat16, attn_implementation='sdpa',
    ).cuda().eval()
    runner = HuginnRunner(model, tok)
    items = build_huginn_items('arc_c', tok)[:6]

    def eval_huginn(k_mode: str, v_mode: str):
        kls = []
        for it in items:
            ids = torch.tensor([it['context_ids']], device='cuda', dtype=torch.long)
            N = ids.shape[1]
            eval_w = min(64, N - 16)
            freqs = runner.freqs_cis[:, :N]
            emb = runner.tr.wte(ids) * runner.emb_scale
            for blk in runner.tr.prelude:
                q, k, v = runner._block_qkv(blk, emb, freqs)
                o = F.scaled_dot_product_attention(q, k, v, is_causal=True)
                emb = runner._block_post(blk, emb, o)
                del q, k, v, o
            x0 = runner.det_init_state(emb.shape, seed=it['idx'] * 100003)

            # Reference pass
            x = x0.clone()
            core_k = [[None] * H_LOOPS for _ in range(H_CORE)]
            core_v = [[None] * H_LOOPS for _ in range(H_CORE)]
            for r in range(H_LOOPS):
                x = runner.tr.adapter(torch.cat([x, emb], dim=-1))
                for l, blk in enumerate(runner.tr.core_block):
                    q, k, v = runner._block_qkv(blk, x, freqs)
                    core_k[l][r] = k; core_v[l][r] = v
                    o = F.scaled_dot_product_attention(q, k, v, is_causal=True)
                    x = runner._block_post(blk, x, o)
                    del q, o
            x = runner.tr.ln_f(x)
            for blk in runner.tr.coda:
                q, k, v = runner._block_qkv(blk, x, freqs)
                o = F.scaled_dot_product_attention(q, k, v, is_causal=True)
                x = runner._block_post(blk, x, o)
                del q, k, v, o
            x = runner.tr.ln_f(x)
            lg_ref = model.lm_head(x[:, -eval_w:, :]).float()
            p_ref = F.softmax(lg_ref, dim=-1)
            log_p_ref = F.log_softmax(lg_ref, dim=-1)

            def _get_rep(lst32, mode: str, r: int):
                if mode == 'full': return None
                if mode == 'stride4': return lst32[(r // 4) * 4 + 3]  # 8 loops kept (25%)
                if mode == 'stride2': return lst32[(r // 2) * 2 + 1]  # 16 loops kept (50%)
                if mode == 'avg4':
                    b0 = (r // 4) * 4
                    return ((lst32[b0].float() + lst32[b0+1].float() + lst32[b0+2].float() + lst32[b0+3].float()) * 0.25).to(torch.bfloat16)
                if mode == 'r31': return lst32[31]  # 1 loop kept (3.1%)
                raise ValueError(mode)

            # Perturbed pass
            x = x0.clone()
            for r in range(H_LOOPS):
                x = runner.tr.adapter(torch.cat([x, emb], dim=-1))
                for l, blk in enumerate(runner.tr.core_block):
                    q, k, v = runner._block_qkv(blk, x, freqs)
                    ku = _get_rep(core_k[l], k_mode, r)
                    vu = _get_rep(core_v[l], v_mode, r)
                    o = F.scaled_dot_product_attention(q, ku if ku is not None else k, vu if vu is not None else v, is_causal=True)
                    x = runner._block_post(blk, x, o)
                    del q, k, v, o
            x = runner.tr.ln_f(x)
            for blk in runner.tr.coda:
                q, k, v = runner._block_qkv(blk, x, freqs)
                o = F.scaled_dot_product_attention(q, k, v, is_causal=True)
                x = runner._block_post(blk, x, o)
                del q, k, v, o
            x = runner.tr.ln_f(x)
            lg_p = model.lm_head(x[:, -eval_w:, :]).float()
            log_p_p = F.log_softmax(lg_p, dim=-1)
            kl = (p_ref * (log_p_ref - log_p_p)).sum(dim=-1).mean().item()
            kls.append(kl)
            del core_k, core_v, lg_ref, lg_p
        return float(np.mean(kls))

    res = {}
    for name, km, vm in [
        ('K_only_50% (stride2)',    'stride2', 'full'),
        ('V_only_50% (stride2)',    'full',    'stride2'),
        ('K_only_25% (stride4)',    'stride4', 'full'),
        ('V_only_25% (stride4)',    'full',    'stride4'),
        ('K_only_25% (avg4)',       'avg4',    'full'),
        ('V_only_25% (cent4)',      'full',    'avg4'),
        ('K_only_3%  (r31 all)',    'r31',     'full'),
        ('V_only_3%  (r31 all)',    'full',    'r31'),
    ]:
        kl = eval_huginn(km, vm)
        res[name] = round(kl, 6)
        print(f"  [Huginn-3.5B] {name:24s} | KL = {kl:.6f}", flush=True)
    (HERE / '_m1_huginn.json').write_text(json.dumps(res, indent=2) + '\n')


@torch.inference_mode()
def run_m2_worker(ds: str, worker_id: int, num_workers: int, shard_dir: Path):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    tok = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_DIR, trust_remote_code=True, local_files_only=True,
        dtype=torch.bfloat16, attn_implementation='sdpa',
    ).cuda().eval()
    packed = PackedOuroBackbone(model, free_unpacked=True)
    e = model.generation_config.eos_token_id
    eos = set(e if isinstance(e, list) else [e])

    items = pick_items(ds)
    my_items = [it for k, it in enumerate(items) if k % num_workers == worker_id]
    is_short = ds in ('gsm8k', 'math500')
    max_cap_s = max(len(it['context_ids']) + int(it['max_gen']) + 8 for it in items) if is_short else 0
    eng_s = ForcedSplitEngine(packed, max_len=max_cap_s, budget_ratio=0.50, compress_interval=32, stats_stride=1, omp_threads=4) if is_short else None

    out = []
    for it in my_items:
        ids = torch.tensor([it['context_ids']], device='cuda', dtype=torch.long)
        N, mg, until = ids.shape[1], int(it['max_gen']), list(it.get('until', []))
        sh = extract_shared_v4_prefill(packed, ids, obs_window=128, omp_threads=4)
        eng = eng_s if is_short else ForcedSplitEngine(packed, max_len=N + mg + 4, budget_ratio=0.50, compress_interval=32, stats_stride=4, omp_threads=6)
        use_g = is_short or (mg > 64)
        row = dict(idx=it['idx'], arms={})
        for nm, kf in SPLITS:
            for br in (0.50, 0.25):
                eng.k_budget_frac = kf
                eng.reset_for_arm(
                    budget_ratio=br, k_weight_mode='jacobian', k_scale_mode='head_norm', k_scale=0.35,
                    center_key_diff=True, v_centroid=True, vnest=False, restrict_23=False, l0_dual=False,
                    adaptive_tau=0.99, peak_beta=0.35, peak_pool_k=5,
                )
                lg = eng.load_from_shared_prefill(sh)
                st = dict(eng.last_stats)
                tk = lg[:, -1].argmax(-1, keepdim=True)
                gen = []
                for step in range(mg):
                    tid = int(tk.item()); gen.append(tid)
                    if tid in eos: break
                    if until and any(u and u in tok.decode(gen, skip_special_tokens=False) for u in until): break
                    if step + 1 < mg:
                        lg = eng.decode_step(tk, use_graph=use_g); tk = lg[:, -1].argmax(-1, keepdim=True)
                end_pld = eng.resident_kv_bytes() / float(FULL_BYTES_PER_TOK * max(1, eng.n))
                row['arms'][f'{nm}|{br}'] = dict(
                    text=tok.decode(gen, skip_special_tokens=True),
                    k_slots=st['k_slots'], v_slots=st['v_slots'], end_pld=round(end_pld, 4),
                )
        out.append(row)
        if not is_short:
            eng.close(); del eng; torch.cuda.empty_cache()
        del sh
    if eng_s is not None:
        eng_s.close(); del eng_s
    (shard_dir / f'{ds}_w{worker_id}.json').write_text(json.dumps(out, ensure_ascii=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', type=str, required=True, choices=('huginn_m1', 'm2_worker', 'm2_launch'))
    ap.add_argument('--datasets', type=str, default='gsm8k,math500,ruler16k,longbench')
    ap.add_argument('--gpus', type=str, default='0,1,2,3,4,5,6,7')
    ap.add_argument('--wpg_short', type=int, default=2)
    ap.add_argument('--wpg_long', type=int, default=1)
    ap.add_argument('--ds', type=str, default='')
    ap.add_argument('--worker', type=int, default=0)
    ap.add_argument('--workers', type=int, default=1)
    ap.add_argument('--shard_dir', type=str, default=str(HERE / '_m2_shards'))
    args = ap.parse_args()

    if args.mode == 'huginn_m1':
        run_huginn_m1()
        return
    if args.mode == 'm2_worker':
        run_m2_worker(args.ds, args.worker, args.workers, Path(args.shard_dir))
        return

    t0 = time.perf_counter()
    sdir = Path(args.shard_dir)
    sdir.mkdir(parents=True, exist_ok=True)
    gpu_list = [g.strip() for g in args.gpus.split(',') if g.strip()]
    ds_list = [d.strip() for d in args.datasets.split(',') if d.strip()]
    summary = {}
    for ds in ds_list:
        t_ds = time.perf_counter()
        wpg = args.wpg_short if ds in ('gsm8k', 'math500') else args.wpg_long
        wgpus = [g for g in gpu_list for _ in range(wpg)]
        procs = []
        for w, gid in enumerate(wgpus):
            env = os.environ.copy()
            env['CUDA_VISIBLE_DEVICES'] = gid
            env['OMP_NUM_THREADS'] = '4'
            env['OPENBLAS_NUM_THREADS'] = '1'; env['MKL_NUM_THREADS'] = '1'
            procs.append(subprocess.Popen(
                [sys.executable, __file__, '--mode', 'm2_worker', '--ds', ds,
                 '--worker', str(w), '--workers', str(len(wgpus)), '--shard_dir', str(sdir)],
                env=env,
            ))
        codes = [p.wait() for p in procs]
        if any(codes):
            raise RuntimeError(f'M2 {ds} failed: {codes}')

        items = pick_items(ds)
        recs = {(nm, br): {} for nm, _ in SPLITS for br in (0.50, 0.25)}
        ks = {(nm, br): 0 for nm, _ in SPLITS for br in (0.50, 0.25)}
        vs = {(nm, br): 0 for nm, _ in SPLITS for br in (0.50, 0.25)}
        plds = {(nm, br): [] for nm, _ in SPLITS for br in (0.50, 0.25)}
        for w in range(len(wgpus)):
            for row in json.loads((sdir / f'{ds}_w{w}.json').read_text()):
                idx = row['idx']
                for nm, _ in SPLITS:
                    for br in (0.50, 0.25):
                        a = row['arms'][f'{nm}|{br}']
                        recs[(nm, br)][idx] = dict(idx=idx, text=a['text'])
                        ks[(nm, br)] += a['k_slots']
                        vs[(nm, br)] += a['v_slots']
                        plds[(nm, br)].append(a['end_pld'])

        print(f"\n================ M2 ISO-MEMORY K:V SPLIT CURVE: {ds.upper()} (n={len(items)}, {time.perf_counter()-t_ds:.1f}s) ================", flush=True)
        summary[ds] = {}
        for nm, _ in SPLITS:
            s50 = score_dataset_records(ds, items, recs[(nm, 0.50)])['score']
            s75 = score_dataset_records(ds, items, recs[(nm, 0.25)])['score']
            kp50 = 100.0 * ks[(nm, 0.50)] / max(1, ks[(nm, 0.50)] + vs[(nm, 0.50)])
            kp75 = 100.0 * ks[(nm, 0.25)] / max(1, ks[(nm, 0.25)] + vs[(nm, 0.25)])
            p50 = float(np.mean(plds[(nm, 0.50)]))
            p75 = float(np.mean(plds[(nm, 0.25)]))
            summary[ds][nm] = dict(
                s50=round(s50, 2), k50=round(kp50, 1), v50=round(100 - kp50, 1), pld50=round(p50, 4),
                s75=round(s75, 2), k75=round(kp75, 1), v75=round(100 - kp75, 1), pld75=round(p75, 4),
            )
            print(f"  {nm:15s} | 50%: {s50:6.2f} (K={kp50:4.1f}%:V={100-kp50:4.1f}%, pld={p50:.3f}) | "
                  f"75%: {s75:6.2f} (K={kp75:4.1f}%:V={100-kp75:4.1f}%, pld={p75:.3f})", flush=True)

    print(f"\n================ M2 4-DATASET MACRO ISO-MEMORY SUMMARY ({time.perf_counter()-t0:.1f}s) ================", flush=True)
    for nm, _ in SPLITS:
        m50 = float(np.mean([summary[d][nm]['s50'] for d in ds_list]))
        m75 = float(np.mean([summary[d][nm]['s75'] for d in ds_list]))
        v50 = float(np.mean([summary[d][nm]['v50'] for d in ds_list]))
        v75 = float(np.mean([summary[d][nm]['v75'] for d in ds_list]))
        print(f"  {nm:15s} | Macro 50% = {m50:6.2f} (avg V={v50:4.1f}%) | Macro 75% = {m75:6.2f} (avg V={v75:4.1f}%)", flush=True)
    (HERE / 'M2_ISO_MEMORY_PROOF_8GPU.json').write_text(json.dumps(summary, indent=2) + '\n')


if __name__ == '__main__':
    main()
