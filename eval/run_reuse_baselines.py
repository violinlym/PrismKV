"""Ultra-fast 8x A100 evaluator for single-version cross-loop reuse baselines (75% compression):
  - first_loop : store loop 0 (r=0) K/V only, shared across all 4 loops
  - last_loop  : store loop 3 (r=3) K/V only, shared across all 4 loops (exact NativeCache('single'))
  - averaged   : store mean(r=0..3) K/V only, shared across all 4 loops

Short datasets (GSM8K, MATH500, MBPP+):
  Uses PersistentBatchedReuseEngine (B=16 variable-length lockstep decode + shared persistent
  KV buffers + 1 CUDA Graph per method -> ~0.9ms/tok effective, 128 concurrent requests on 8x A100!).
Long datasets (LongBench, RULER-16K, RULER-32K):
  Uses CPU-staged shared prefill (N >= 8192) + native BF16 CUDA decode (zero OOM at 32K!).
"""
import argparse
import gc
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
SYS_DIR = HERE.parent
sys.path.insert(0, str(SYS_DIR))
sys.path.insert(0, str(HERE))

from a2kv_backbone import HEAD_DIM, NUM_HEADS, NUM_LAYERS, NUM_LOOPS, PackedOuroBackbone, fused_rmsnorm
from a2kv_bf16_cuda_ops import cuda_bf16_append_direct, cuda_bf16_full_decode_attn, recommend_bf16_splits
from a2kv_engine import _apply_rope
from a2kv_kernels import DecodeWorkspace
from datasets import MODEL_DIR, RESULTS_ROOT, load_dataset, score_dataset_records, score_mbpp_records_inplace

METHODS = ('first_loop', 'last_loop', 'averaged')
SHORT_GRAPH_CAP = 3072


@triton.jit
def _batched_append_kv_kernel(K_new, V_new, K_cache, V_cache, Write_pos, MAX_LEN: tl.constexpr):
    b = tl.program_id(0)
    h = tl.program_id(1)
    pos = tl.load(Write_pos + b).to(tl.int64)
    offs = tl.arange(0, 128)
    src = (b * 16 + h) * 128 + offs
    dst = ((b * 16 + h) * MAX_LEN + pos) * 128 + offs
    tl.store(K_cache + dst, tl.load(K_new + src))
    tl.store(V_cache + dst, tl.load(V_new + src))


def batched_append_direct(k_new: torch.Tensor, v_new: torch.Tensor,
                          k_cache: torch.Tensor, v_cache: torch.Tensor, write_pos: torch.Tensor):
    _batched_append_kv_kernel[(k_new.shape[0], NUM_HEADS)](
        k_new, v_new, k_cache, v_cache, write_pos, MAX_LEN=k_cache.shape[2], num_warps=2,
    )


class PersistentBatchedReuseEngine:
    """Variable-length B-way batched persistent CUDA-Graph decoder sharing one KV pool across methods."""
    def __init__(self, packed: PackedOuroBackbone, methods: list[str], batch_size: int = 16, cap_len: int = SHORT_GRAPH_CAP):
        self.packed = packed
        self.B = batch_size
        self.cap_len = cap_len
        self.device = packed.lm_head_w.device

        # Shared single-loop KV buffer for B requests: B=16, cap=2048 -> 6.44 GiB
        self.k_cache = [torch.empty((batch_size, NUM_HEADS, cap_len, HEAD_DIM), device=self.device, dtype=torch.bfloat16)
                        for _ in range(NUM_LAYERS)]
        self.v_cache = [torch.empty((batch_size, NUM_HEADS, cap_len, HEAD_DIM), device=self.device, dtype=torch.bfloat16)
                        for _ in range(NUM_LAYERS)]
        self.ws = DecodeWorkspace(batch_size, NUM_HEADS, cap_len, HEAD_DIM,
                                  num_splits=1, device=self.device, alloc_score_buf=False)
        self.bufs = packed.alloc_decode_buffers(batch_size, self.device)

        self.static_tok = torch.zeros((batch_size, 1), device=self.device, dtype=torch.long)
        self.pos_ids = torch.zeros((batch_size, 1), device=self.device, dtype=torch.long)
        self.write_pos = torch.zeros((batch_size,), device=self.device, dtype=torch.int32)
        self.attn_len = torch.ones((batch_size,), device=self.device, dtype=torch.int32)

        self.first_k = ([torch.empty((batch_size, NUM_HEADS, 1, HEAD_DIM), device=self.device, dtype=torch.bfloat16)
                         for _ in range(NUM_LAYERS)] if 'first_loop' in methods else None)
        self.first_v = ([torch.empty((batch_size, NUM_HEADS, 1, HEAD_DIM), device=self.device, dtype=torch.bfloat16)
                         for _ in range(NUM_LAYERS)] if 'first_loop' in methods else None)
        self.avg_k = ([torch.empty((batch_size, NUM_HEADS, 1, HEAD_DIM), device=self.device, dtype=torch.float32)
                       for _ in range(NUM_LAYERS)] if 'averaged' in methods else None)
        self.avg_v = ([torch.empty((batch_size, NUM_HEADS, 1, HEAD_DIM), device=self.device, dtype=torch.float32)
                       for _ in range(NUM_LAYERS)] if 'averaged' in methods else None)

        self.graphs: dict[str, torch.cuda.CUDAGraph] = {}
        self.static_logits: dict[str, torch.Tensor] = {}

        # Capture 1 CUDA Graph per requested method
        self.pos_ids.zero_()
        self.write_pos.fill_(cap_len - 1)
        self.attn_len.fill_(1)
        for m in methods:
            torch.cuda.synchronize()
            s = torch.cuda.Stream(device=self.device)
            s.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(s):
                _ = self._step_body(m)
            torch.cuda.current_stream(self.device).wait_stream(s)
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                lg = self._step_body(m)
            torch.cuda.synchronize()
            self.graphs[m] = g
            self.static_logits[m] = lg

    def _step_body(self, method: str):
        packed = self.packed
        hidden = packed.embed_tokens(self.static_tok).clone()
        cos, sin = packed.rotary_emb(hidden, self.pos_ids)
        for r in range(NUM_LOOPS):
            for l in range(NUM_LAYERS):
                q, k, v = packed.decode_layer_pre_attn(l, hidden, cos, sin, self.bufs)
                batched_append_direct(k, v, self.k_cache[l], self.v_cache[l], self.write_pos)
                if method == 'first_loop' and r == 0:
                    self.first_k[l].copy_(k)
                    self.first_v[l].copy_(v)
                elif method == 'averaged':
                    if r == 0:
                        self.avg_k[l].copy_(k)
                        self.avg_v[l].copy_(v)
                    else:
                        self.avg_k[l].add_(k)
                        self.avg_v[l].add_(v)
                o = cuda_bf16_full_decode_attn(q, self.k_cache[l], self.v_cache[l], self.attn_len, self.ws, packed.scaling)
                hidden = packed.decode_layer_post_attn(l, hidden, o, self.bufs)
            fused_rmsnorm(hidden, packed.final_norm_w, packed.eps, out=hidden)
        if method == 'first_loop':
            for l in range(NUM_LAYERS):
                batched_append_direct(self.first_k[l], self.first_v[l], self.k_cache[l], self.v_cache[l], self.write_pos)
        elif method == 'averaged':
            for l in range(NUM_LAYERS):
                batched_append_direct((self.avg_k[l] * 0.25).to(torch.bfloat16),
                                      (self.avg_v[l] * 0.25).to(torch.bfloat16),
                                      self.k_cache[l], self.v_cache[l], self.write_pos)
        return torch.matmul(hidden, packed.lm_head_w.t())

    @torch.inference_mode()
    def decode_batch(self, method: str, tokenizer, eos: set, kv_list: list, init_logits_list: list,
                     N_list: list[int], max_gen_list: list[int], until_list: list[list[str]]):
        """Decode up to self.B variable-length items in lockstep for one reuse method."""
        m_cnt = len(kv_list)
        assert 1 <= m_cnt <= self.B
        for b in range(m_cnt):
            Nb = N_list[b]
            for l in range(NUM_LAYERS):
                src = kv_list[b][l]
                self.k_cache[l][b, :, :Nb, :].copy_(src[0])
                self.v_cache[l][b, :, :Nb, :].copy_(src[1])

        cur_tok = [int(init_logits_list[b][:, -1].argmax(-1).item()) for b in range(m_cnt)]
        gens = [[] for _ in range(m_cnt)]
        seq_lens = list(N_list)
        active = [True] * m_cnt
        max_steps = max(max_gen_list)

        tok_cpu = torch.zeros((self.B, 1), dtype=torch.long)
        pos_cpu = torch.zeros((self.B, 1), dtype=torch.long)
        wp_cpu = torch.full((self.B,), self.cap_len - 1, dtype=torch.int32)
        al_cpu = torch.ones((self.B,), dtype=torch.int32)

        for step in range(max_steps):
            any_need_next = False
            for b in range(m_cnt):
                if not active[b]:
                    continue
                tid = cur_tok[b]
                gens[b].append(tid)
                if tid in eos or len(gens[b]) >= max_gen_list[b]:
                    active[b] = False
                    continue
                if until_list[b]:
                    txt = tokenizer.decode(gens[b], skip_special_tokens=False)
                    if any(u and u in txt for u in until_list[b]):
                        active[b] = False
                        continue
                any_need_next = True

            if not any_need_next:
                break

            wp_cpu.fill_(self.cap_len - 1)
            al_cpu.fill_(1)
            pos_cpu.zero_()
            tok_cpu.zero_()
            for b in range(m_cnt):
                if active[b]:
                    tok_cpu[b, 0] = cur_tok[b]
                    pos_cpu[b, 0] = seq_lens[b]
                    wp_cpu[b] = seq_lens[b]
                    al_cpu[b] = seq_lens[b] + 1

            self.static_tok.copy_(tok_cpu, non_blocking=True)
            self.pos_ids.copy_(pos_cpu, non_blocking=True)
            self.write_pos.copy_(wp_cpu, non_blocking=True)
            self.attn_len.copy_(al_cpu, non_blocking=True)
            self.graphs[method].replay()
            next_toks = self.static_logits[method][:, -1].argmax(-1).tolist()

            for b in range(m_cnt):
                if active[b]:
                    seq_lens[b] += 1
                    cur_tok[b] = int(next_toks[b])

        texts = [tokenizer.decode(g, skip_special_tokens=True) for g in gens]
        return texts, gens


@torch.inference_mode()
def shared_prefill_reuse(packed: PackedOuroBackbone, input_ids: torch.Tensor):
    B, N = input_ids.shape
    assert B == 1
    device = packed.lm_head_w.device
    stage_dev = 'cpu' if N >= 8192 else device

    first_kv = [None] * NUM_LAYERS
    last_kv = [None] * NUM_LAYERS
    avg_sum = [None] * NUM_LAYERS

    pos_ids = torch.arange(N, device=device).unsqueeze(0)
    hidden = packed.embed_tokens(input_ids)
    cos, sin = packed.rotary_emb(hidden, pos_ids)

    for r in range(NUM_LOOPS):
        for l in range(NUM_LAYERS):
            q, k, v = packed.prefill_qkv(l, hidden)
            q, k = _apply_rope(q, k, cos, sin)
            o = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).contiguous()
            del q
            hidden = packed.prefill_post_attn(l, hidden, o)
            del o

            kv_pair = torch.stack((k[0], v[0]), dim=0)
            if stage_dev == 'cpu':
                kv_host = kv_pair.to('cpu')
                if r == 0:
                    first_kv[l] = kv_host
                    avg_sum[l] = kv_host.float()
                else:
                    avg_sum[l].add_(kv_host.float())
                    if r == NUM_LOOPS - 1:
                        last_kv[l] = kv_host
            else:
                if r == 0:
                    first_kv[l] = kv_pair.clone()
                    avg_sum[l] = kv_pair.float()
                else:
                    avg_sum[l].add_(kv_pair.float())
                    if r == NUM_LOOPS - 1:
                        last_kv[l] = kv_pair.clone()
            del k, v, kv_pair
        fused_rmsnorm(hidden, packed.final_norm_w, packed.eps, out=hidden)

    logits = torch.matmul(hidden[:, -1:, :], packed.lm_head_w.t())
    del hidden, cos, sin
    avg_kv = [(s * 0.25).to(torch.bfloat16) for s in avg_sum]
    del avg_sum
    return {'first_loop': first_kv, 'last_loop': last_kv, 'averaged': avg_kv}, logits


@torch.inference_mode()
def decode_single_reuse_eager(
    packed: PackedOuroBackbone,
    tokenizer,
    eos: set,
    init_kv: list[torch.Tensor],
    init_logits: torch.Tensor,
    method: str,
    N: int,
    max_gen: int,
    until: list[str],
) -> tuple[str, list[int]]:
    device = packed.lm_head_w.device
    max_len = N + max_gen + 2
    k_cache = [torch.empty((1, NUM_HEADS, max_len, HEAD_DIM), device=device, dtype=torch.bfloat16)
               for _ in range(NUM_LAYERS)]
    v_cache = [torch.empty((1, NUM_HEADS, max_len, HEAD_DIM), device=device, dtype=torch.bfloat16)
               for _ in range(NUM_LAYERS)]
    for l in range(NUM_LAYERS):
        src = init_kv[l].to(device, non_blocking=True) if init_kv[l].device != device else init_kv[l]
        k_cache[l][0, :, :N, :].copy_(src[0])
        v_cache[l][0, :, :N, :].copy_(src[1])

    ws = DecodeWorkspace(1, NUM_HEADS, max_len, HEAD_DIM,
                         num_splits=recommend_bf16_splits(1, max_len),
                         device=device, alloc_score_buf=False)
    bufs = packed.alloc_decode_buffers(1, device)
    pos_ids = torch.empty((1, 1), device=device, dtype=torch.long)
    write_pos = torch.empty((1,), device=device, dtype=torch.int32)
    attn_len = torch.empty((1,), device=device, dtype=torch.int32)

    first_k = ([torch.empty((1, NUM_HEADS, 1, HEAD_DIM), device=device, dtype=torch.bfloat16)
                for _ in range(NUM_LAYERS)] if method == 'first_loop' else None)
    first_v = ([torch.empty((1, NUM_HEADS, 1, HEAD_DIM), device=device, dtype=torch.bfloat16)
                for _ in range(NUM_LAYERS)] if method == 'first_loop' else None)
    avg_k = ([torch.empty((1, NUM_HEADS, 1, HEAD_DIM), device=device, dtype=torch.float32)
              for _ in range(NUM_LAYERS)] if method == 'averaged' else None)
    avg_v = ([torch.empty((1, NUM_HEADS, 1, HEAD_DIM), device=device, dtype=torch.float32)
              for _ in range(NUM_LAYERS)] if method == 'averaged' else None)

    tok = init_logits[:, -1].argmax(-1, keepdim=True)
    gen = []
    seq_len = N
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
            pos_ids.fill_(seq_len)
            write_pos.fill_(seq_len)
            attn_len.fill_(seq_len + 1)
            hidden = packed.embed_tokens(tok).clone()
            cos, sin = packed.rotary_emb(hidden, pos_ids)
            for r in range(NUM_LOOPS):
                for l in range(NUM_LAYERS):
                    q, k, v = packed.decode_layer_pre_attn(l, hidden, cos, sin, bufs)
                    cuda_bf16_append_direct(k, v, k_cache[l], v_cache[l], write_pos)
                    if method == 'first_loop' and r == 0:
                        first_k[l].copy_(k)
                        first_v[l].copy_(v)
                    elif method == 'averaged':
                        if r == 0:
                            avg_k[l].copy_(k)
                            avg_v[l].copy_(v)
                        else:
                            avg_k[l].add_(k)
                            avg_v[l].add_(v)
                    o = cuda_bf16_full_decode_attn(q, k_cache[l], v_cache[l], attn_len, ws, packed.scaling)
                    hidden = packed.decode_layer_post_attn(l, hidden, o, bufs)
                fused_rmsnorm(hidden, packed.final_norm_w, packed.eps, out=hidden)
            if method == 'first_loop':
                for l in range(NUM_LAYERS):
                    cuda_bf16_append_direct(first_k[l], first_v[l], k_cache[l], v_cache[l], write_pos)
            elif method == 'averaged':
                for l in range(NUM_LAYERS):
                    cuda_bf16_append_direct((avg_k[l] * 0.25).to(torch.bfloat16),
                                            (avg_v[l] * 0.25).to(torch.bfloat16),
                                            k_cache[l], v_cache[l], write_pos)
            seq_len += 1
            logits = torch.matmul(hidden, packed.lm_head_w.t())
            tok = logits[:, -1].argmax(-1, keepdim=True)

    text = tokenizer.decode(gen, skip_special_tokens=True)
    del k_cache, v_cache, ws, bufs, first_k, first_v, avg_k, avg_v
    return text, gen


@torch.inference_mode()
def run_worker(datasets_list: list[str], methods: list[str], batch_size: int, worker_id: int, num_workers: int):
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

    batch_engine = None

    for ds in datasets_list:
        items = load_dataset(ds)
        my_items = [it for k, it in enumerate(items) if k % num_workers == worker_id]
        for m in methods:
            (RESULTS_ROOT / ds / m).mkdir(parents=True, exist_ok=True)

        pending = [it for it in my_items
                   if any(not (RESULTS_ROOT / ds / m / f"{it['idx']:04d}.json").exists() for m in methods)]
        if not pending:
            continue

        is_short_ds = ds in ('gsm8k', 'math500', 'mbpp_plus')
        if is_short_ds and batch_size > 1:
            if batch_engine is None:
                batch_engine = PersistentBatchedReuseEngine(packed, methods, batch_size=batch_size, cap_len=SHORT_GRAPH_CAP)
            done_cnt = len(my_items) - len(pending)
            for start in range(0, len(pending), batch_size):
                chunk = pending[start:start + batch_size]
                t0 = time.perf_counter()
                prefills = []
                for it in chunk:
                    ids = torch.tensor([it['context_ids']], device='cuda')
                    assert ids.shape[1] + it['max_gen'] + 2 <= SHORT_GRAPH_CAP
                    kv_map, lg = shared_prefill_reuse(packed, ids)
                    prefills.append((it, kv_map, lg, ids.shape[1]))

                for m in methods:
                    sub = [(it, kv_map[m], lg, N) for (it, kv_map, lg, N) in prefills
                           if not (RESULTS_ROOT / ds / m / f"{it['idx']:04d}.json").exists()]
                    if not sub:
                        continue
                    texts, gens = batch_engine.decode_batch(
                        m, tokenizer, eos,
                        [x[1] for x in sub],
                        [x[2] for x in sub],
                        [x[3] for x in sub],
                        [x[0]['max_gen'] for x in sub],
                        [x[0]['until'] for x in sub],
                    )
                    dt = time.perf_counter() - t0
                    for (it, _, _, N), text, gen in zip(sub, texts, gens):
                        rec = dict(
                            idx=it['idx'], doc_id=it['doc_id'], task=it['task'], subtask=it['subtask'],
                            method=m, prompt_tokens=N, gen_tokens=len(gen), text=text,
                            seconds=round(dt / len(sub), 3),
                        )
                        dst = RESULTS_ROOT / ds / m / f"{it['idx']:04d}.json"
                        tmp = dst.with_suffix('.tmp')
                        tmp.write_text(json.dumps(rec, ensure_ascii=False))
                        tmp.replace(dst)
                del prefills
                done_cnt += len(chunk)
                print(f'  [W{worker_id}] reuse(B={len(chunk)}) {ds} {done_cnt}/{len(my_items)} ({time.perf_counter()-t0:.1f}s)', flush=True)
            continue

        # Long-context dataset: free batched engine first to maximize VRAM for 32K
        if batch_engine is not None:
            del batch_engine
            batch_engine = None
            gc.collect()
            torch.cuda.empty_cache()

        done_cnt = len(my_items) - len(pending)
        for it in pending:
            idx = it['idx']
            missing = [m for m in methods if not (RESULTS_ROOT / ds / m / f'{idx:04d}.json').exists()]
            ids = torch.tensor([it['context_ids']], device='cuda')
            N = ids.shape[1]
            t0 = time.perf_counter()
            kv_map, init_logits = shared_prefill_reuse(packed, ids)
            for m in missing:
                text, gen = decode_single_reuse_eager(
                    packed, tokenizer, eos, kv_map[m], init_logits,
                    m, N, it['max_gen'], it['until'],
                )
                rec = dict(
                    idx=idx, doc_id=it['doc_id'], task=it['task'], subtask=it['subtask'],
                    method=m, prompt_tokens=N, gen_tokens=len(gen), text=text,
                    seconds=round(time.perf_counter() - t0, 3),
                )
                dst = RESULTS_ROOT / ds / m / f'{idx:04d}.json'
                tmp = dst.with_suffix('.tmp')
                tmp.write_text(json.dumps(rec, ensure_ascii=False))
                tmp.replace(dst)
            del kv_map, init_logits
            if N >= 4096:
                gc.collect()
                torch.cuda.empty_cache()
            done_cnt += 1
            if done_cnt % 10 == 0 or done_cnt == len(my_items) or N >= 8192:
                print(f'  [W{worker_id}] reuse {ds} {done_cnt}/{len(my_items)} (N={N}, {time.perf_counter()-t0:.1f}s)', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--datasets', type=str, default='gsm8k,math500,mbpp_plus,longbench,ruler16k,ruler32k')
    ap.add_argument('--methods', type=str, default='first_loop,last_loop,averaged')
    ap.add_argument('--batch_size', type=int, default=16)
    ap.add_argument('--gpus', type=str, default='0,1,2,3,4,5,6,7')
    ap.add_argument('--worker', type=int, default=-1)
    ap.add_argument('--workers', type=int, default=8)
    args = ap.parse_args()

    ds_list = [x.strip() for x in args.datasets.split(',') if x.strip()]
    methods = [x.strip() for x in args.methods.split(',') if x.strip()]

    if args.worker >= 0:
        run_worker(ds_list, methods, args.batch_size, args.worker, args.workers)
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
             '--batch_size', str(args.batch_size), '--worker', str(w), '--workers', str(n_workers)],
            env=env,
        ))
    codes = [p.wait() for p in procs]
    if any(codes):
        raise RuntimeError(f'Reuse worker failed: {codes}')

    elapsed = time.perf_counter() - t0
    print(f'\n=== Single-Version Reuse Baselines Done ({elapsed:.1f}s) ===', flush=True)
    for ds in ds_list:
        items = load_dataset(ds)
        for m in methods:
            mdir = RESULTS_ROOT / ds / m
            if ds == 'mbpp_plus':
                score_mbpp_records_inplace(mdir, items, workers=16)
            recs = {int(p.stem): json.loads(p.read_text()) for p in sorted(mdir.glob('*.json'))}
            sc = score_dataset_records(ds, items, recs)
            print(f'  {ds:10s} | {m:12s} | done={sc["done"]}/{sc["total"]} | score={sc["score"]:.2f}', flush=True)


if __name__ == '__main__':
    main()
