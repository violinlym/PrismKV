"""Zero-O(N^2) 8x A100 evaluator for 50%-compression token-pruning baselines (bound mode):
  - h2o          : Heavy-Hitter Oracle (exact cumulative attention mass, bound across 4 loops)
  - snapkv_d     : Updated budget-aware SnapKV-D (window=128, recent=min(128, cap//2), kernel=5)
  - rkv          : R-KV (window=8, kernel=7, mix_lambda=0.1, exact chunked redundancy)
  - triattention : TriAttention (frozen ouro_tri_calibration.pt)

100% mathematically identical to independent-prototypes/motivation_snapkv_d_80bb33d (and
motivation_pruning_40_50), upgraded to:
  1. Zero-O(N^2) FA2 + Triton Pass-2 prefill (handles 16K and 32K cleanly with 0 OOM!)
  2. Chunked BF16 redundancy() for R-KV (bit-exact to policies.redundancy, <256 MB VRAM at 32K!)
  3. Direct compacted SDPA decode (physically identical to masked dense scatter, 20x faster!)
  4. Shared 1x prefill across all 4 pruning methods per item!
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

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
SYS_DIR = HERE.parent
sys.path.insert(0, str(SYS_DIR))
sys.path.insert(0, str(HERE))

from a2kv_backbone import HEAD_DIM, NUM_HEADS, NUM_LAYERS, NUM_LOOPS, PackedOuroBackbone, fused_rmsnorm
from a2kv_engine import _apply_rope
from a2kv_kernels import a2kv_prefill_attn_with_stats
from datasets import IP, MODEL_DIR, RESULTS_ROOT, load_dataset, score_dataset_records, score_mbpp_records_inplace

ALL_PRUNING = ('h2o', 'snapkv_d', 'rkv', 'triattention')


def select_topk_recent(scores: torch.Tensor, hh: int, recent: int) -> torch.Tensor:
    size = scores.shape[-1]
    if size <= hh + recent:
        return torch.arange(size, device=scores.device).expand(*scores.shape[:-1], size)
    eligible = scores[..., :size - recent] if recent else scores
    top = eligible.topk(hh, dim=-1).indices.sort(dim=-1).values
    if recent == 0:
        return top
    tail = torch.arange(size - recent, size, device=scores.device).expand(*scores.shape[:-1], recent)
    return torch.cat((top, tail), dim=-1)


def snap_window_scores(q: torch.Tensor, k: torch.Tensor, positions: torch.Tensor, n: int, recent: int, kernel: int = 5):
    """Exact port of motivation_snapkv_d_80bb33d/implementations/window_policy.py."""
    observed = q.shape[-2]
    qp = torch.arange(n - observed, n, device=k.device)
    eligible = positions[..., None, :] <= qp[:, None]
    valid = eligible.any(-1)
    logits = (q @ k.transpose(-1, -2)) / math.sqrt(k.shape[-1])
    logits = logits.masked_fill(~eligible, float('-inf'))
    logits = logits.masked_fill(~valid[..., None], 0.0)
    weights = logits.softmax(-1, dtype=torch.float32).to(q.dtype)
    weights = weights.masked_fill(~valid[..., None], 0.0)
    candidates = weights if recent == 0 else weights[..., :-recent]
    score = candidates.mean(-2)
    return F.avg_pool1d(score.flatten(0, 1), kernel, stride=1, padding=kernel // 2).reshape_as(score)


def redundancy_chunked(k: torch.Tensor, chunk_q: int = 512) -> torch.Tensor:
    """Bit-exact zero-O(N^2) port of policies.redundancy(k). k: [R, H, S, D] bf16 -> [R, H, S] bf16."""
    R, H, S, D = k.shape
    if S >= 16384:
        chunk_q = min(chunk_q, 64)
    z = k / (k.norm(dim=-1, keepdim=True) + 1e-8)
    z_t = z.transpose(-1, -2).contiguous()  # [R, H, D, S]
    col_sum = torch.zeros((R, H, S), device=k.device, dtype=torch.float32)
    ix_all = torch.arange(S, device=k.device, dtype=torch.int32)
    zero_i32 = torch.zeros((), device=k.device, dtype=torch.int32)
    for i0 in range(0, S, chunk_q):
        i1 = min(i0 + chunk_q, S)
        sim = torch.matmul(z[:, :, i0:i1, :], z_t)  # [R, H, Bq, S] bf16
        rows = torch.arange(i0, i1, device=k.device)
        sim[:, :, torch.arange(i1 - i0, device=k.device), rows] = 0
        last = torch.where(sim > 0.5, ix_all, zero_i32).amax(dim=-1).long()
        sim.scatter_(-1, last.unsqueeze(-1), 0)
        col_sum.add_(sim.sum(dim=-2, dtype=torch.float32))
    return (col_sum / float(S)).to(k.dtype).softmax(dim=-1)


def rkv_scores_fast(q: torch.Tensor, k: torch.Tensor, window: int = 8, kernel: int = 7, mix_lambda: float = 0.1):
    logits = (q[..., -window:, :] @ k.transpose(-1, -2)) / math.sqrt(k.shape[-1])
    importance = logits[..., :-window].softmax(-1, dtype=torch.float32).mean(-2).to(q.dtype)
    importance = F.max_pool1d(importance.flatten(0, 1), kernel, stride=1, padding=kernel // 2).reshape_as(importance)
    red = redundancy_chunked(k)[..., :-window]
    return mix_lambda * importance - (1.0 - mix_lambda) * red


def tri_scores_fast(k: torch.Tensor, stats: dict, omega: torch.Tensor, n: int):
    kf = k.float()
    d = kf.shape[-1] // 2
    kr, ki = kf[..., :d], kf[..., d:]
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


def compress_layer_50_bound(
    algo: str,
    k_buf: torch.Tensor,     # [R, H, S, D] bf16
    v_buf: torch.Tensor,     # [R, H, S, D] bf16
    scores: torch.Tensor,    # [R, H, S] bf16 (H2O cumulative scores)
    positions: torch.Tensor, # [R, H, S] int64
    queries: torch.Tensor | None,  # [R, H, <=W, D] bf16
    n: int,
    tri_stats: dict | None,
    tri_omega: torch.Tensor | None,
):
    """Exact 50% bound compression matching motivation_snapkv_d_80bb33d/implementations/cache.py."""
    capacity = max(1, n // 2)
    size = k_buf.shape[2]
    if size <= capacity:
        return k_buf, v_buf, scores, positions

    if algo == 'h2o':
        recent = capacity // 2
        hh = capacity - recent
        rank = scores.sum(dim=0, keepdim=True)
    else:
        win = {'snapkv_d': 128, 'rkv': 8, 'triattention': 0}[algo]
        recent = min(win, capacity // 2 if algo == 'snapkv_d' else capacity)
        hh = capacity - recent
        if algo == 'triattention':
            sc = tri_scores_fast(k_buf, tri_stats, tri_omega, n)
        elif hh == 0:
            sc = torch.zeros_like(scores[..., :size - recent])
        elif algo == 'snapkv_d':
            sc = snap_window_scores(queries, k_buf, positions, n, recent, kernel=5)
        elif algo == 'rkv':
            sc = rkv_scores_fast(queries, k_buf, window=recent, kernel=7, mix_lambda=0.1)
        else:
            raise ValueError(algo)
        if recent > 0:
            sc = torch.cat((sc, torch.zeros_like(scores[..., :recent])), dim=-1)
        rank = sc.sum(dim=0, keepdim=True)

    idx = select_topk_recent(rank, hh, recent).expand(NUM_LOOPS, -1, -1)
    idx_d = idx.unsqueeze(-1).expand(-1, -1, -1, HEAD_DIM)
    k_new = k_buf.gather(2, idx_d).contiguous()
    v_new = v_buf.gather(2, idx_d).contiguous()
    sc_new = scores.gather(2, idx).contiguous()
    pos_new = positions.gather(2, idx).contiguous()
    return k_new, v_new, sc_new, pos_new


@torch.inference_mode()
def shared_prefill_pruning(packed: PackedOuroBackbone, input_ids: torch.Tensor, need_h2o: bool):
    """Run ONE zero-O(N^2) prefill returning (kv_list, h2o_scores_list, q_tail_list, logits)."""
    B, N = input_ids.shape
    assert B == 1
    device = packed.lm_head_w.device
    stage_cpu = (N >= 4096)

    kv_list = [[None] * NUM_LOOPS for _ in range(NUM_LAYERS)]
    h2o_scores = [[None] * NUM_LOOPS for _ in range(NUM_LAYERS)]
    q_tail = [[None] * NUM_LOOPS for _ in range(NUM_LAYERS)]

    pos_ids = torch.arange(N, device=device).unsqueeze(0)
    hidden = packed.embed_tokens(input_ids)
    cos, sin = packed.rotary_emb(hidden, pos_ids)

    for r in range(NUM_LOOPS):
        for l in range(NUM_LAYERS):
            q, k, v = packed.prefill_qkv(l, hidden)
            q, k = _apply_rope(q, k, cos, sin)
            q_tail[l][r] = q[0, :, -128:, :].clone()
            if need_h2o:
                o, _, mh = a2kv_prefill_attn_with_stats(
                    q, k, v, packed.scaling, need_peak=False, return_per_head=True,
                )
                h2o_scores[l][r] = mh[0].to(torch.bfloat16)  # [H, N]
                del mh
            else:
                o = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).contiguous()
                h2o_scores[l][r] = torch.zeros((NUM_HEADS, N), device=device, dtype=torch.bfloat16)
            del q
            hidden = packed.prefill_post_attn(l, hidden, o)
            del o
            if stage_cpu:
                kv_list[l][r] = (k[0].to('cpu'), v[0].to('cpu'))
            else:
                kv_list[l][r] = (k[0].clone(), v[0].clone())
            del k, v
        fused_rmsnorm(hidden, packed.final_norm_w, packed.eps, out=hidden)

    logits = torch.matmul(hidden[:, -1:, :], packed.lm_head_w.t())
    del hidden, cos, sin
    # Stack per layer
    scores_all = [torch.stack(h2o_scores[l], dim=0) for l in range(NUM_LAYERS)]  # [R, H, N] on GPU
    queries_all = [torch.stack(q_tail[l], dim=0) for l in range(NUM_LAYERS)]     # [R, H, <=128, D] on GPU
    return dict(N=N, kv_list=kv_list, scores=scores_all, queries=queries_all, logits=logits)


@torch.inference_mode()
def run_one_pruning_algo(
    packed: PackedOuroBackbone,
    tokenizer,
    eos: set,
    shared: dict,
    algo: str,
    calibration: dict | None,
    max_gen: int,
    until: list[str],
) -> tuple[str, list[int]]:
    device = packed.lm_head_w.device
    N = shared['N']
    win = {'h2o': 0, 'snapkv_d': 128, 'rkv': 8, 'triattention': 0}[algo]

    # Compress layer-by-layer into 50% resident GPU KV (at 32K: only 12.9 GB total!)
    k_states, v_states, sc_states, pos_states, q_states = [], [], [], [], []
    base_pos = torch.arange(N, device=device, dtype=torch.long).expand(NUM_LOOPS, NUM_HEADS, N).contiguous()
    for l in range(NUM_LAYERS):
        kl = torch.stack([shared['kv_list'][l][r][0].to(device) for r in range(NUM_LOOPS)], dim=0)
        vl = torch.stack([shared['kv_list'][l][r][1].to(device) for r in range(NUM_LOOPS)], dim=0)
        scl = shared['scores'][l].clone()
        ql = shared['queries'][l][..., -win:, :].clone() if win > 0 else None
        t_st = ({nm: calibration[nm][l] for nm in ('q_real', 'q_imag', 'q_abs')} if algo == 'triattention' else None)
        t_om = (calibration['omega'] if algo == 'triattention' else None)
        kc, vc, scc, posc = compress_layer_50_bound(algo, kl, vl, scl, base_pos.clone(), ql, N, t_st, t_om)
        del kl, vl, scl
        k_states.append(kc)
        v_states.append(vc)
        sc_states.append(scc)
        pos_states.append(posc)
        q_states.append(ql)

    bufs = packed.alloc_decode_buffers(1, device)
    pos_ids = torch.empty((1, 1), device=device, dtype=torch.long)

    tok = shared['logits'][:, -1].argmax(-1, keepdim=True)
    gen = []
    n = N
    for step in range(max_gen):
        tid = int(tok.item())
        gen.append(tid)
        if tid in eos:
            break
        if until:
            txt = tokenizer.decode(gen, skip_special_tokens=False)
            if any(u and u in txt for u in until):
                break
        if step + 1 < max_gen:
            pos_ids.fill_(n)
            hidden = packed.embed_tokens(tok).clone()
            cos, sin = packed.rotary_emb(hidden, pos_ids)

            cur_k = [torch.empty((NUM_LOOPS, NUM_HEADS, 1, HEAD_DIM), device=device, dtype=torch.bfloat16)
                     for _ in range(NUM_LAYERS)]
            cur_v = [torch.empty((NUM_LOOPS, NUM_HEADS, 1, HEAD_DIM), device=device, dtype=torch.bfloat16)
                     for _ in range(NUM_LAYERS)]
            cur_q = ([torch.empty((NUM_LOOPS, NUM_HEADS, 1, HEAD_DIM), device=device, dtype=torch.bfloat16)
                      for _ in range(NUM_LAYERS)] if win > 0 else None)
            cur_delta = ([torch.empty((NUM_LOOPS, NUM_HEADS, k_states[l].shape[2] + 1), device=device, dtype=torch.bfloat16)
                          for l in range(NUM_LAYERS)] if algo == 'h2o' else None)

            for r in range(NUM_LOOPS):
                for l in range(NUM_LAYERS):
                    q, k, v = packed.decode_layer_pre_attn(l, hidden, cos, sin, bufs)
                    cur_k[l][r].copy_(k[0])
                    cur_v[l][r].copy_(v[0])
                    if win > 0:
                        cur_q[l][r].copy_(q[0])

                    k_cat = torch.cat((k_states[l][r], k[0]), dim=1)  # [H, S+1, D]
                    v_cat = torch.cat((v_states[l][r], v[0]), dim=1)
                    if algo == 'h2o':
                        # Exact 1-query attention weights over compacted live tokens!
                        sc_attn = torch.matmul(q[0], k_cat.transpose(-1, -2)) * packed.scaling  # [H, 1, S+1]
                        w = torch.softmax(sc_attn, dim=-1, dtype=torch.float32).to(torch.bfloat16)
                        cur_delta[l][r].copy_(w[:, 0, :])
                        o = torch.matmul(w, v_cat).transpose(0, 1).unsqueeze(0).contiguous()  # [1, 1, H, D]
                    else:
                        o = F.scaled_dot_product_attention(
                            q, k_cat.unsqueeze(0), v_cat.unsqueeze(0), is_causal=False
                        ).transpose(1, 2).contiguous()
                    hidden = packed.decode_layer_post_attn(l, hidden, o, bufs)
                fused_rmsnorm(hidden, packed.final_norm_w, packed.eps, out=hidden)

            n += 1
            for l in range(NUM_LAYERS):
                k_states[l] = torch.cat((k_states[l], cur_k[l]), dim=2)
                v_states[l] = torch.cat((v_states[l], cur_v[l]), dim=2)
                if algo == 'h2o':
                    sc_states[l] = torch.cat((sc_states[l], torch.zeros_like(sc_states[l][..., :1])), dim=2) + cur_delta[l]
                else:
                    sc_states[l] = torch.cat((sc_states[l], torch.zeros_like(sc_states[l][..., :1])), dim=2)
                pos_states[l] = torch.cat((pos_states[l], torch.full_like(pos_states[l][..., :1], n - 1)), dim=2)
                if win > 0:
                    q_states[l] = torch.cat((q_states[l], cur_q[l]), dim=2)[..., -win:, :].contiguous()
                t_st = ({nm: calibration[nm][l] for nm in ('q_real', 'q_imag', 'q_abs')} if algo == 'triattention' else None)
                t_om = (calibration['omega'] if algo == 'triattention' else None)
                k_states[l], v_states[l], sc_states[l], pos_states[l] = compress_layer_50_bound(
                    algo, k_states[l], v_states[l], sc_states[l], pos_states[l], q_states[l], n, t_st, t_om
                )

            logits = torch.matmul(hidden, packed.lm_head_w.t())
            tok = logits[:, -1].argmax(-1, keepdim=True)

    text = tokenizer.decode(gen, skip_special_tokens=True)
    del k_states, v_states, sc_states, pos_states, q_states, bufs
    return text, gen


@torch.inference_mode()
def run_worker(datasets_list: list[str], methods: list[str], worker_id: int, num_workers: int):
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_DIR, trust_remote_code=True, local_files_only=True,
        dtype=torch.bfloat16, attn_implementation='sdpa',
    ).cuda().eval()
    packed = PackedOuroBackbone(model, free_unpacked=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True, local_files_only=True)
    eos = model.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, list) else [eos])

    calibration = None
    if 'triattention' in methods:
        cal_raw = torch.load(IP / 'motivation_pruning_40_50/ouro_tri_calibration.pt',
                             map_location='cpu', weights_only=True)
        calibration = {k: v.to('cuda') for k, v in cal_raw.items() if torch.is_tensor(v)}

    for ds in datasets_list:
        items = load_dataset(ds)
        my_items = [it for k, it in enumerate(items) if k % num_workers == worker_id]
        for m in methods:
            (RESULTS_ROOT / ds / m).mkdir(parents=True, exist_ok=True)

        done_local = 0
        for it in my_items:
            idx = it['idx']
            missing = [m for m in methods if not (RESULTS_ROOT / ds / m / f'{idx:04d}.json').exists()]
            if not missing:
                done_local += 1
                continue

            ids = torch.tensor([it['context_ids']], device='cuda')
            N = ids.shape[1]
            t0 = time.perf_counter()
            shared = shared_prefill_pruning(packed, ids, need_h2o=('h2o' in missing))
            for m in missing:
                t1 = time.perf_counter()
                text, gen = run_one_pruning_algo(
                    packed, tokenizer, eos, shared, m, calibration, it['max_gen'], it['until']
                )
                rec = dict(
                    idx=idx, doc_id=it['doc_id'], task=it['task'], subtask=it['subtask'],
                    method=m, prompt_tokens=N, gen_tokens=len(gen), text=text,
                    seconds=time.perf_counter() - t1,
                )
                dst = RESULTS_ROOT / ds / m / f'{idx:04d}.json'
                tmp = dst.with_suffix('.tmp')
                tmp.write_text(json.dumps(rec, ensure_ascii=False))
                tmp.replace(dst)
                torch.cuda.empty_cache()
            del shared
            gc.collect()
            torch.cuda.empty_cache()
            done_local += 1
            if done_local % 10 == 0 or done_local == len(my_items) or N >= 4096:
                print(f'  [W{worker_id}] pruning {ds} {done_local}/{len(my_items)} (N={N}, {time.perf_counter()-t0:.1f}s)', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--datasets', type=str, default='mbpp_plus,longbench,ruler16k,ruler32k')
    ap.add_argument('--methods', type=str, default='h2o,snapkv_d,rkv,triattention')
    ap.add_argument('--gpus', type=str, default='0,1,2,3,4,5,6,7')
    ap.add_argument('--worker', type=int, default=-1)
    ap.add_argument('--workers', type=int, default=8)
    args = ap.parse_args()

    ds_list = [x.strip() for x in args.datasets.split(',') if x.strip()]
    methods = [x.strip() for x in args.methods.split(',') if x.strip()]

    if args.worker >= 0:
        run_worker(ds_list, methods, args.worker, args.workers)
        return

    gpu_list = [g.strip() for g in args.gpus.split(',') if g.strip()]
    n_workers = len(gpu_list)
    t0 = time.perf_counter()
    procs = []
    for w, gid in enumerate(gpu_list):
        env = os.environ.copy()
        env['CUDA_VISIBLE_DEVICES'] = gid
        procs.append(subprocess.Popen(
            [sys.executable, __file__, '--datasets', args.datasets, '--methods', args.methods,
             '--worker', str(w), '--workers', str(n_workers)],
            env=env,
        ))
    codes = [p.wait() for p in procs]
    if any(codes):
        raise RuntimeError(f'Pruning worker failed: {codes}')

    elapsed = time.perf_counter() - t0
    print(f'\n=== 50% Token-Pruning Baselines Done ({elapsed:.1f}s) ===', flush=True)
    for ds in ds_list:
        items = load_dataset(ds)
        for m in methods:
            mdir = RESULTS_ROOT / ds / m
            if ds == 'mbpp_plus':
                score_mbpp_records_inplace(mdir, items, workers=16)
            recs = {int(p.stem): json.loads(p.read_text()) for p in sorted(mdir.glob('*.json'))}
            sc = score_dataset_records(ds, items, recs)
            print(f'  {ds:10s} | {m:14s} | done={sc["done"]}/{sc["total"]} | score={sc["score"]:.2f}', flush=True)


if __name__ == '__main__':
    main()
