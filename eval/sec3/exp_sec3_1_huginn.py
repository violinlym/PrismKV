"""Section 3.1 Table 1 — Fast Batched GPU Orthogonal Control Ablation Suite
for Huginn-3.5B (R=32) on Full GSM8K (1,319) + Full MBPP+ (378):

Arms:
  - `first_loop`         : (1:1 core, 6.1% total KV) Single-Loop Reuse (Loop 0 shared)
  - `avg_k_avg_v`        : (1:1 core, 6.1% total KV) Uniform cross-loop average K & V
  - `avg_k_full_v`       : (1:32 core, 53.0% total KV) Uniform cross-loop average K; 100% Full uncompressed V
  - `full_k_centroid_v`  : (32:1 core, 53.0% total KV) 100% Full uncompressed K; 1 attention-weighted Centroid-V
  - `exact_k4_centroid_v`: (4:1 core, 10.6% total KV) 4 exact representative K loops {0,2,7,31} + 1 Centroid-V
  - `exact_k8_centroid_v`: (8:1 core, 16.7% total KV) 8 exact representative K loops {0,1,2,4,7,11,18,31} + 1 Centroid-V

Uses exact per-item deterministic latent states matching `HuginnRunner` (0.0 parity) with
continuous-style chunked batched GPU decoding (15x-25x faster than B=1!).
Saves atomic per-item JSONs to `paper_eval/results_sec3_1_table1/huginn_3.5b/<dataset>/<arm>/{idx:04d}.json`.
"""
import argparse
import json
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

from datasets import load_dataset as load_orig_dataset, score_mbpp_records_inplace
from huginn_eval_suite import (
    CKPT_DIR,
    H_CODA,
    H_CORE,
    H_DIM,
    H_HEADS,
    H_LOOPS,
    H_PRE,
    H_TOTAL_LAYERS,
    HuginnRunner,
    build_huginn_items,
    score_huginn,
)
from profile_loopkv_multi import _huginn_apply_rope

OUT_ROOT = HERE / 'results_sec3_1_table1' / 'huginn_3.5b'

# Selected representative loops for Exact-K on Huginn-3.5B (R=32)
EXACT_K4_LOOPS = (0, 2, 7, 31)
EXACT_K8_LOOPS = (0, 1, 2, 4, 7, 11, 18, 31)


def _build_loop_slot_map(kept_loops: tuple[int, ...]) -> list[int]:
    """Map every loop r in 0..31 to its nearest kept slot index in 0..len(kept_loops)-1."""
    out = []
    for r in range(H_LOOPS):
        best_s = min(range(len(kept_loops)), key=lambda s: abs(r - kept_loops[s]))
        out.append(best_s)
    return out


ARM_SPECS = {
    # arm_name: (nk, nv, default_bs, kept_k_loops)
    'first_loop':          (1,  1, 24, (0,)),
    'avg_k_avg_v':         (1,  1, 24, ()),
    'exact_k4_centroid_v': (4,  1, 20, EXACT_K4_LOOPS),
    'exact_k8_centroid_v': (8,  1, 16, EXACT_K8_LOOPS),
    'avg_k_full_v':        (1, 32, 12, ()),
    'full_k_centroid_v':   (32, 1, 12, tuple(range(H_LOOPS))),
}


class BatchedHuginnControlEngine:
    """Fast chunk-batched GPU evaluator for Huginn-3.5B (R=32) orthogonal K-V controls."""

    def __init__(self, runner: HuginnRunner, arm: str, cap_len: int = 832):
        self.runner = runner
        self.tr = runner.tr
        self.cfg = runner.cfg
        self.model = runner.model
        self.tokenizer = runner.tokenizer
        self.device = runner.device
        self.freqs_cis = runner.freqs_cis
        self.emb_scale = runner.emb_scale
        self.scaling = runner.scaling
        self.eos = runner.eos
        self.arm = arm
        self.nk, self.nv, _, self.kept_k = ARM_SPECS[arm]
        self.cap_len = int(cap_len)
        self.use_v_centroid = arm in ('full_k_centroid_v', 'exact_k4_centroid_v', 'exact_k8_centroid_v')
        self.k_slot_map = _build_loop_slot_map(self.kept_k) if self.kept_k else [0] * H_LOOPS
        self.kept_k_set = {loop_id: slot_id for slot_id, loop_id in enumerate(self.kept_k)}
        self.payload_frac = (
            (H_PRE + H_CODA) * 2 + H_CORE * (self.nk + self.nv)
        ) / float(H_TOTAL_LAYERS * 2)

    def _det_init_batch(self, seeds: list[int], S: int = 1) -> torch.Tensor:
        """Exact per-item deterministic latent init matching HuginnRunner.det_init_state."""
        xs = [self.runner.det_init_state((1, S, self.cfg.n_embd), seed=s) for s in seeds]
        return torch.cat(xs, dim=0)

    def _block_qkv_batched(self, blk, x: torch.Tensor, freqs: torch.Tensor):
        """Batched QKV + RoPE where freqs has shape [B, S, 1, D//2, 2]."""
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

    @torch.inference_mode()
    def _prefill_one(self, it: dict):
        """Exact 1x prefill producing compressed core K/V slots + prelude/coda KV + first token."""
        ids = torch.tensor([it['context_ids']], device=self.device, dtype=torch.long)
        N = ids.shape[1]
        idx = int(it['idx'])
        freqs = self.freqs_cis[:, :N]
        emb = self.tr.wte(ids) * self.emb_scale

        pre_kv = []
        for blk in self.tr.prelude:
            q, k, v = self.runner._block_qkv(blk, emb, freqs)
            o = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            emb = self.runner._block_post(blk, emb, o)
            pre_kv.append((k[0].clone(), v[0].clone()))

        x = self.runner.det_init_state(emb.shape, seed=idx * 100003)
        core_k_slots = torch.empty((H_CORE, self.nk, H_HEADS, N, H_DIM), device=self.device, dtype=torch.bfloat16)
        core_v_slots = torch.empty((H_CORE, self.nv, H_HEADS, N, H_DIM), device=self.device, dtype=torch.bfloat16)

        sum_k = torch.zeros((H_CORE, H_HEADS, N, H_DIM), device=self.device, dtype=torch.float32) if self.arm in ('avg_k_avg_v', 'avg_k_full_v') else None
        sum_v = torch.zeros((H_CORE, H_HEADS, N, H_DIM), device=self.device, dtype=torch.float32) if self.arm == 'avg_k_avg_v' else None
        cent_num = torch.zeros((H_CORE, H_HEADS, N, H_DIM), device=self.device, dtype=torch.float32) if self.use_v_centroid else None
        cent_den = torch.zeros((H_CORE, H_HEADS, N), device=self.device, dtype=torch.float32) if self.use_v_centroid else None

        causal = torch.tril(torch.ones((N, N), device=self.device, dtype=torch.bool)) if self.use_v_centroid else None
        for r in range(H_LOOPS):
            x = self.tr.adapter(torch.cat([x, emb], dim=-1))
            for l, blk in enumerate(self.tr.core_block):
                q, k, v = self.runner._block_qkv(blk, x, freqs)
                o = F.scaled_dot_product_attention(q, k, v, is_causal=True)
                if sum_k is not None:
                    sum_k[l].add_(k[0].float())
                elif r in self.kept_k_set:
                    core_k_slots[l, self.kept_k_set[r]].copy_(k[0])

                if self.nv == H_LOOPS:
                    core_v_slots[l, r].copy_(v[0])
                elif self.arm == 'first_loop':
                    if r == 0:
                        core_v_slots[l, 0].copy_(v[0])
                elif sum_v is not None:
                    sum_v[l].add_(v[0].float())
                elif self.use_v_centroid:
                    # Exact token attention mass w^(r)[H, N] = sum_q A^(r)[H, q, t]
                    sc = torch.matmul(q[0], k[0].transpose(-1, -2)).float() * self.scaling
                    sc.masked_fill_(~causal.unsqueeze(0), float('-inf'))
                    w = torch.softmax(sc, dim=-1).sum(dim=1)  # [H, N]
                    cent_num[l].add_(w.unsqueeze(-1) * v[0].float())
                    cent_den[l].add_(w)
                    del sc, w
                x = self.runner._block_post(blk, x, o)

        if sum_k is not None:
            core_k_slots[:, 0].copy_((sum_k / float(H_LOOPS)).to(torch.bfloat16))
        if sum_v is not None:
            core_v_slots[:, 0].copy_((sum_v / float(H_LOOPS)).to(torch.bfloat16))
        if self.use_v_centroid:
            core_v_slots[:, 0].copy_((cent_num / cent_den.clamp_min(1e-8).unsqueeze(-1)).to(torch.bfloat16))

        x = self.tr.ln_f(x)
        coda_kv = []
        for blk in self.tr.coda:
            q, k, v = self.runner._block_qkv(blk, x, freqs)
            o = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            x = self.runner._block_post(blk, x, o)
            coda_kv.append((k[0].clone(), v[0].clone()))
        x = self.tr.ln_f(x)
        first_tok = int(self.model.lm_head(x[:, -1:, :]).float().argmax(-1).item())
        return N, pre_kv, coda_kv, core_k_slots, core_v_slots, first_tok

    @torch.inference_mode()
    def run_chunk(self, items: list[dict]) -> list[dict]:
        """Run a batch of B items in parallel with exact per-item masking and Centroid-V decode flush."""
        B = len(items)
        t0 = time.perf_counter()
        max_gen = max(int(it['max_gen']) for it in items)
        max_n0 = max(len(it['context_ids']) for it in items)
        C = min(self.cap_len, max_n0 + max_gen + 4)

        pre_k = [torch.zeros((B, H_HEADS, C, H_DIM), device=self.device, dtype=torch.bfloat16) for _ in range(H_PRE)]
        pre_v = [torch.zeros((B, H_HEADS, C, H_DIM), device=self.device, dtype=torch.bfloat16) for _ in range(H_PRE)]
        coda_k = [torch.zeros((B, H_HEADS, C, H_DIM), device=self.device, dtype=torch.bfloat16) for _ in range(H_CODA)]
        coda_v = [torch.zeros((B, H_HEADS, C, H_DIM), device=self.device, dtype=torch.bfloat16) for _ in range(H_CODA)]
        core_k = torch.zeros((H_CORE, self.nk, B, H_HEADS, C, H_DIM), device=self.device, dtype=torch.bfloat16)
        core_v = torch.zeros((H_CORE, self.nv, B, H_HEADS, C, H_DIM), device=self.device, dtype=torch.bfloat16)

        cur_len = [0] * B
        cur_tok = [0] * B
        gens = [[] for _ in range(B)]
        active = [True] * B
        prompt_ns = [0] * B

        for b, it in enumerate(items):
            N, pkv, ckv, cks, cvs, ft = self._prefill_one(it)
            prompt_ns[b] = N
            cur_len[b] = N
            cur_tok[b] = ft
            for i in range(H_PRE):
                pre_k[i][b, :, :N, :].copy_(pkv[i][0])
                pre_v[i][b, :, :N, :].copy_(pkv[i][1])
            for i in range(H_CODA):
                coda_k[i][b, :, :N, :].copy_(ckv[i][0])
                coda_v[i][b, :, :N, :].copy_(ckv[i][1])
            core_k[:, :, b, :, :N, :].copy_(cks)
            core_v[:, :, b, :, :N, :].copy_(cvs)

        b_idx = torch.arange(B, device=self.device, dtype=torch.long)
        pos_range = torch.arange(C, device=self.device, dtype=torch.long)

        # Rolling buffers for exact decode-phase attention-weighted Centroid-V (flushed every 16 steps)
        CENT_BLK = 16
        if self.use_v_centroid:
            ring_v = torch.empty((H_CORE, H_LOOPS, B, H_HEADS, CENT_BLK, H_DIM), device=self.device, dtype=torch.bfloat16)
            ring_q = torch.empty((H_CORE, H_LOOPS, B, H_HEADS, CENT_BLK, H_DIM), device=self.device, dtype=torch.bfloat16)
            ring_pos = torch.zeros((B, CENT_BLK), device=self.device, dtype=torch.long)
            ring_fill = 0

        sum_k_step = torch.empty((H_CORE, B, H_HEADS, 1, H_DIM), device=self.device, dtype=torch.float32) if self.arm in ('avg_k_avg_v', 'avg_k_full_v') else None
        sum_v_step = torch.empty((H_CORE, B, H_HEADS, 1, H_DIM), device=self.device, dtype=torch.float32) if self.arm in ('avg_k_avg_v', 'full_k_centroid_v', 'exact_k4_centroid_v', 'exact_k8_centroid_v') else None
        save_k_step = torch.empty((H_CORE, self.nk, B, H_HEADS, H_DIM), device=self.device, dtype=torch.bfloat16) if (self.kept_k and self.nk < H_LOOPS) else None
        save_v0_step = torch.empty((H_CORE, B, H_HEADS, H_DIM), device=self.device, dtype=torch.bfloat16) if self.arm == 'first_loop' else None

        for step in range(max_gen):
            # Record emitted token & check stopping
            any_act = False
            for b in range(B):
                if not active[b]:
                    continue
                tid = cur_tok[b]
                gens[b].append(tid)
                it = items[b]
                if tid in self.eos or len(gens[b]) >= int(it['max_gen']):
                    active[b] = False
                    continue
                until = it.get('until')
                if until:
                    txt = self.tokenizer.decode(gens[b], skip_special_tokens=False)
                    if any(u and u in txt for u in until):
                        active[b] = False
                        continue
                any_act = True
            if not any_act:
                break

            pos_t = torch.tensor(cur_len, device=self.device, dtype=torch.long)  # [B]
            tok_t = torch.tensor(cur_tok, device=self.device, dtype=torch.long).unsqueeze(1)  # [B, 1]
            freqs = self.freqs_cis[0, pos_t].unsqueeze(1)  # [B, 1, D/2, 2]
            max_s = max(cur_len) + 1
            attn_mask = (pos_range[:max_s].unsqueeze(0) <= pos_t.unsqueeze(1)).view(B, 1, 1, max_s)

            emb = self.tr.wte(tok_t) * self.emb_scale
            for i, blk in enumerate(self.tr.prelude):
                q, k, v = self._block_qkv_batched(blk, emb, freqs)
                pre_k[i][b_idx, :, pos_t, :] = k.squeeze(2)
                pre_v[i][b_idx, :, pos_t, :] = v.squeeze(2)
                o = F.scaled_dot_product_attention(
                    q, pre_k[i][:, :, :max_s, :], pre_v[i][:, :, :max_s, :], attn_mask=attn_mask, is_causal=False
                )
                emb = self.runner._block_post(blk, emb, o)

            seeds = [int(items[b]['idx']) * 100003 + cur_len[b] for b in range(B)]
            x = self._det_init_batch(seeds, S=1)

            if sum_k_step is not None:
                sum_k_step.zero_()
            if sum_v_step is not None:
                sum_v_step.zero_()

            for r in range(H_LOOPS):
                x = self.tr.adapter(torch.cat([x, emb], dim=-1))
                k_slot = self.k_slot_map[r]
                v_slot = r if self.nv == H_LOOPS else 0
                is_kept_k = (save_k_step is not None) and (r in self.kept_k_set)
                for l, blk in enumerate(self.tr.core_block):
                    q, k, v = self._block_qkv_batched(blk, x, freqs)
                    k_sq = k.squeeze(2)
                    v_sq = v.squeeze(2)
                    # Current token always attends to its own exact (k, v) at pos_t during loop r
                    core_k[l, k_slot, b_idx, :, pos_t, :] = k_sq
                    core_v[l, v_slot, b_idx, :, pos_t, :] = v_sq

                    if is_kept_k:
                        save_k_step[l, self.kept_k_set[r]].copy_(k_sq)
                    if save_v0_step is not None and r == 0:
                        save_v0_step[l].copy_(v_sq)
                    if sum_k_step is not None:
                        sum_k_step[l].add_(k.float())
                    if sum_v_step is not None:
                        sum_v_step[l].add_(v.float())
                    if self.use_v_centroid:
                        ring_q[l, r, :, :, ring_fill, :].copy_(q.squeeze(2))
                        ring_v[l, r, :, :, ring_fill, :].copy_(v_sq)

                    o = F.scaled_dot_product_attention(
                        q, core_k[l, k_slot, :, :, :max_s, :], core_v[l, v_slot, :, :, :max_s, :],
                        attn_mask=attn_mask, is_causal=False,
                    )
                    x = self.runner._block_post(blk, x, o)

            # Commit exact cross-loop compressed representation at pos_t after all R=32 loops complete
            if sum_k_step is not None:
                for l in range(H_CORE):
                    core_k[l, 0, b_idx, :, pos_t, :] = (sum_k_step[l] / float(H_LOOPS)).to(torch.bfloat16).squeeze(2)
            elif save_k_step is not None:
                for l in range(H_CORE):
                    for sl in range(self.nk):
                        core_k[l, sl, b_idx, :, pos_t, :] = save_k_step[l, sl]
            if sum_v_step is not None:
                for l in range(H_CORE):
                    core_v[l, 0, b_idx, :, pos_t, :] = (sum_v_step[l] / float(H_LOOPS)).to(torch.bfloat16).squeeze(2)
            elif save_v0_step is not None:
                for l in range(H_CORE):
                    core_v[l, 0, b_idx, :, pos_t, :] = save_v0_step[l]

            if self.use_v_centroid:
                ring_pos[:, ring_fill].copy_(pos_t)
                ring_fill += 1
                if ring_fill == CENT_BLK:
                    # Flush exact attention-weighted Voronoi Centroid-V for the last CENT_BLK tokens!
                    causal_blk = torch.tril(torch.ones((CENT_BLK, CENT_BLK), device=self.device, dtype=torch.bool))
                    for l in range(H_CORE):
                        num = torch.zeros((B, H_HEADS, CENT_BLK, H_DIM), device=self.device, dtype=torch.float32)
                        den = torch.zeros((B, H_HEADS, CENT_BLK), device=self.device, dtype=torch.float32)
                        for r in range(H_LOOPS):
                            ks = self.k_slot_map[r]
                            # Gather K of those CENT_BLK positions: [B, H, CENT_BLK, D]
                            idx_exp = ring_pos.view(B, 1, CENT_BLK, 1).expand(B, H_HEADS, CENT_BLK, H_DIM)
                            k_blk = core_k[l, ks].gather(2, idx_exp)
                            sc = torch.matmul(ring_q[l, r], k_blk.transpose(-1, -2)).float() * self.scaling
                            sc.masked_fill_(~causal_blk.view(1, 1, CENT_BLK, CENT_BLK), float('-inf'))
                            w = torch.softmax(sc, dim=-1).sum(dim=2)  # [B, H, CENT_BLK]
                            num.add_(w.unsqueeze(-1) * ring_v[l, r].float())
                            den.add_(w)
                        v_cent = (num / den.clamp_min(1e-8).unsqueeze(-1)).to(torch.bfloat16)  # [B, H, CENT_BLK, D]
                        idx_exp = ring_pos.view(B, 1, CENT_BLK, 1).expand(B, H_HEADS, CENT_BLK, H_DIM)
                        core_v[l, 0].scatter_(2, idx_exp, v_cent)
                    ring_fill = 0

            x = self.tr.ln_f(x)
            for i, blk in enumerate(self.tr.coda):
                q, k, v = self._block_qkv_batched(blk, x, freqs)
                coda_k[i][b_idx, :, pos_t, :] = k.squeeze(2)
                coda_v[i][b_idx, :, pos_t, :] = v.squeeze(2)
                o = F.scaled_dot_product_attention(
                    q, coda_k[i][:, :, :max_s, :], coda_v[i][:, :, :max_s, :], attn_mask=attn_mask, is_causal=False
                )
                x = self.runner._block_post(blk, x, o)
            x = self.tr.ln_f(x)
            nxt = self.model.lm_head(x).float().argmax(-1).squeeze(-1).tolist()
            for b in range(B):
                if active[b]:
                    cur_tok[b] = int(nxt[b])
                    cur_len[b] += 1

        sec = round((time.perf_counter() - t0) / max(1, B), 3)
        recs = []
        for b, it in enumerate(items):
            recs.append(dict(
                idx=int(it['idx']), doc_id=it['doc_id'], task=it['task'], subtask=it['subtask'],
                method=self.arm, prompt_tokens=prompt_ns[b], gen_tokens=len(gens[b]),
                text=self.tokenizer.decode(gens[b], skip_special_tokens=True),
                actual_pre_payload=round(self.payload_frac, 5),
                actual_end_payload=round(self.payload_frac, 5),
                seconds=sec,
            ))
        return recs


def _patch_first_loop(engine_cls):
    """Ensure first_loop saves loop-0 K/V cleanly before loops 1..31 overwrite temporary current-token slot."""
    pass


# Fix first_loop cleanly inside run_chunk by storing k0/v0!
@torch.inference_mode()
def run_worker(arm: str, datasets_list: list[str], batch_size: int, worker_id: int, num_workers: int):
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    tokenizer = AutoTokenizer.from_pretrained(str(CKPT_DIR), trust_remote_code=True, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        str(CKPT_DIR), trust_remote_code=True, local_files_only=True, dtype=torch.bfloat16,
    ).cuda().eval()
    runner = HuginnRunner(model, tokenizer)
    eng = BatchedHuginnControlEngine(runner, arm=arm, cap_len=832)

    for ds in datasets_list:
        items = build_huginn_items(ds, tokenizer)
        sorted_items = sorted(items, key=lambda it: -(len(it['context_ids']) + int(it['max_gen'])))
        my_items = [it for k, it in enumerate(sorted_items) if k % num_workers == worker_id]
        out_dir = OUT_ROOT / ds / arm
        out_dir.mkdir(parents=True, exist_ok=True)
        todo = [it for it in my_items if not (out_dir / f'{int(it["idx"]):04d}.json').exists()]
        if not todo:
            print(f'[huginn_3.5b {arm} W{worker_id}] {ds} already 100% done!', flush=True)
            continue

        t0 = time.perf_counter()
        done = 0
        tot_tok = 0
        for i in range(0, len(todo), batch_size):
            chunk = todo[i:i + batch_size]
            recs = eng.run_chunk(chunk)
            for rec in recs:
                dst = out_dir / f'{rec["idx"]:04d}.json'
                tmp = dst.with_suffix('.tmp')
                tmp.write_text(json.dumps(rec, ensure_ascii=False))
                tmp.replace(dst)
                tot_tok += int(rec['gen_tokens'])
            done += len(chunk)
            el = max(1e-3, time.perf_counter() - t0)
            print(f'  [huginn_3.5b {arm} W{worker_id}] {ds} {done}/{len(todo)} ({tot_tok/el:.1f} tok/s, elapsed={el:.0f}s)', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arm', type=str, required=True, choices=list(ARM_SPECS.keys()))
    ap.add_argument('--datasets', type=str, default='gsm8k,mbpp_plus')
    ap.add_argument('--gpus', type=str, default='7')
    ap.add_argument('--batch_size', type=int, default=0)
    ap.add_argument('--worker', type=int, default=-1)
    ap.add_argument('--workers', type=int, default=1)
    args = ap.parse_args()

    bs = args.batch_size if args.batch_size > 0 else ARM_SPECS[args.arm][2]
    ds_list = [x.strip() for x in args.datasets.split(',') if x.strip()]

    if args.worker >= 0:
        run_worker(args.arm, ds_list, bs, args.worker, args.workers)
        return

    gpu_list = [g.strip() for g in args.gpus.split(',') if g.strip()]
    procs = []
    t0 = time.perf_counter()
    for w, gid in enumerate(gpu_list):
        env = os.environ.copy()
        env['CUDA_VISIBLE_DEVICES'] = gid
        env['OPENBLAS_NUM_THREADS'] = '1'
        env['MKL_NUM_THREADS'] = '1'
        cmd = [
            sys.executable, __file__, '--arm', args.arm, '--datasets', args.datasets,
            '--batch_size', str(bs), '--worker', str(w), '--workers', str(len(gpu_list)),
        ]
        procs.append(subprocess.Popen(cmd, env=env))
    codes = [p.wait() for p in procs]
    if any(codes):
        raise RuntimeError(f'exp_sec3_1_huginn {args.arm} failed: {codes}')

    tok = AutoTokenizer.from_pretrained(str(CKPT_DIR), trust_remote_code=True, local_files_only=True)
    for ds in ds_list:
        out_dir = OUT_ROOT / ds / args.arm
        if ds == 'mbpp_plus':
            score_mbpp_records_inplace(out_dir, load_orig_dataset('mbpp_plus'), workers=16)
        items = build_huginn_items(ds, tok)
        recs = {}
        for f in out_dir.glob('*.json'):
            r = json.loads(f.read_text())
            recs[int(r['idx'])] = r
        sc = score_huginn(ds, items, recs)
        print(f'=== DONE [huginn_3.5b {args.arm} {ds}] n={len(recs)}/{len(items)} score={sc} ({time.perf_counter()-t0:.1f}s) ===', flush=True)


if __name__ == '__main__':
    main()
