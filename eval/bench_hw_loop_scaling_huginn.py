"""Loop-Count Scaling Benchmark (Module 4a, cf. FlashLoop) on REAL Huginn-3.5B (R in {2, 4, 8, 16, 32}).

Apples-to-apples native sm_80 BF16 CUDA (`liba2kv_huginn_cuda.so`, H=55, D=96) + `torch.cuda.CUDAGraph`
benchmark on Single NVIDIA A100-40GB across recurrent depths R in {2, 4, 8, 16, 32} at N=4096 (native max ctx):
  - `full_kv`     : Full BF16 KV on all (2 prelude + 4*R core + 2 coda) layers
  - `fts_50`      : Static 2-loop cross-loop reuse on core layers (R/2 stored loops, 0 meta)
  - `prismkv_75`  : Frozen SP_G10_C64 4x core KV compression (Pure BF16 unified 192B slab + head routes)
  - `prismkv_875` : Frozen SP_G10_C64 8x core KV compression (Pure BF16 unified 192B slab + head routes)

Measures for EVERY (R, method):
  - Exact B=1 KV Memory (GB), Metadata (GB), Peak VRAM (GB), TPOT (ms), Throughput (tok/s)
  - Exact B=4 TPOT (ms), Throughput (tok/s) (Full KV OOMs at R=32!)
  - Exact binary-searched Max Batch Size B_max & Peak Decode Throughput (tok/s) & Speedup vs Full KV!
"""
import argparse
import ctypes
import gc
import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

HERE = Path(__file__).resolve().parent
SYS_DIR = HERE.parent
sys.path.insert(0, str(SYS_DIR))
sys.path.insert(0, str(HERE))

from profile_loopkv_multi import MODEL_REGISTRY, _huginn_apply_rope

H_PRE = 2
H_CORE = 4
H_CODA = 2
H_HEADS = 55
H_DIM = 96
H_VEC_BYTES = H_DIM * 2  # 192B

_LIB = ctypes.CDLL(str(SYS_DIR / 'liba2kv_huginn_cuda.so'))
_LIB.launch_huginn_append_direct.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_void_p, ctypes.c_int, ctypes.c_int64, ctypes.c_void_p,
]
_LIB.launch_huginn_append_head_route.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_void_p, ctypes.c_int, ctypes.c_int64, ctypes.c_void_p,
]
_LIB.launch_huginn_full_decode_attn.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_float, ctypes.c_int, ctypes.c_int, ctypes.c_int64, ctypes.c_void_p,
]
_LIB.launch_huginn_head_decode_attn.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_float, ctypes.c_int, ctypes.c_int, ctypes.c_int64, ctypes.c_void_p,
]


def stamp() -> float:
    torch.cuda.synchronize()
    return time.perf_counter()


def cleanup():
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()


def _is_oom(e: Exception) -> bool:
    s = str(e).lower()
    return isinstance(e, torch.cuda.OutOfMemoryError) or ('out of memory' in s) or ('cuda error' in s)


def _rec_splits(B: int, seq_len: int) -> int:
    # Huginn has 55 heads -> B=1 has 55 blocks, B=2 has 110 blocks (> 108 SMs on A100!)
    if B == 1 and seq_len >= 1024:
        return 4
    if B == 2 and seq_len >= 2048:
        return 2
    return 1


class HuginnDecodeBase:
    """Shared Huginn-3.5B block ops + CUDA Graph capture harness."""

    def __init__(self, model, B: int, N: int, R: int, decode_steps: int):
        self.model = model
        self.tr = model.transformer
        self.cfg = model.config
        self.B = int(B)
        self.N = int(N)
        self.R = int(R)
        self.decode_steps = int(decode_steps)
        self.device = next(model.parameters()).device
        self.freqs_cis = model.freqs_cis.to(self.device)
        self.emb_scale = float(model.emb_scale)
        self.scaling = float(H_DIM ** -0.5)
        self.pos_n = N
        self.graph = None

        self.static_tok = torch.ones((self.B, 1), device=self.device, dtype=torch.long)
        self.static_init_x = torch.zeros((self.B, 1, self.cfg.n_embd), device=self.device, dtype=torch.bfloat16)
        self.static_init_x.normal_(0.0, float(self.cfg.init_values['std']) * self.emb_scale)
        pos_f = min(N, self.freqs_cis.shape[1] - 1)
        self.static_freqs = self.freqs_cis[:, pos_f:pos_f + 1].contiguous()
        self.static_write_pos = torch.tensor([N], device=self.device, dtype=torch.int32)
        self.static_attn_len = torch.full((self.B,), N + 1, device=self.device, dtype=torch.int32)

        # Prelude (2) + Coda (2) always kept exact BF16 for ALL methods
        self.pc_cap = N + decode_steps + 2
        self.pre_k = [torch.empty((self.B, H_HEADS, self.pc_cap, H_DIM), device=self.device, dtype=torch.bfloat16) for _ in range(H_PRE)]
        self.pre_v = [torch.empty((self.B, H_HEADS, self.pc_cap, H_DIM), device=self.device, dtype=torch.bfloat16) for _ in range(H_PRE)]
        self.coda_k = [torch.empty((self.B, H_HEADS, self.pc_cap, H_DIM), device=self.device, dtype=torch.bfloat16) for _ in range(H_CODA)]
        self.coda_v = [torch.empty((self.B, H_HEADS, self.pc_cap, H_DIM), device=self.device, dtype=torch.bfloat16) for _ in range(H_CODA)]
        for lst in (self.pre_k, self.pre_v, self.coda_k, self.coda_v):
            for t in lst:
                t[:, :, :N, :].normal_(0.0, 0.05)

        self.pc_splits = _rec_splits(self.B, self.pc_cap)
        self.pc_mid_o = torch.empty((self.B, H_HEADS, max(self.pc_splits, 4), H_DIM), device=self.device, dtype=torch.float32)
        self.pc_mid_lse = torch.empty((self.B, H_HEADS, max(self.pc_splits, 4)), device=self.device, dtype=torch.float32)
        self.attn_out = torch.empty((self.B, H_HEADS, 1, H_DIM), device=self.device, dtype=torch.bfloat16)

    def _pc_bytes(self) -> int:
        return (H_PRE + H_CODA) * self.B * 2 * H_HEADS * H_DIM * 2 * self.pos_n

    def _block_qkv(self, blk, x: torch.Tensor):
        B = self.B
        h = blk.norm_1(x)
        q, k, v = blk.attn.Wqkv(h).split(blk.attn.chunks, dim=2)
        q = q.view(B, 1, H_HEADS, H_DIM)
        k = k.view(B, 1, H_HEADS, H_DIM)
        v = v.view(B, 1, H_HEADS, H_DIM)
        if self.cfg.qk_bias:
            qb, kb = blk.attn.qk_bias.split(1, dim=0)
            q, k = (q + qb).to(q.dtype), (k + kb).to(k.dtype)
        q, k = _huginn_apply_rope(q, k, self.static_freqs)
        return q.transpose(1, 2).contiguous(), k.transpose(1, 2).contiguous(), v.transpose(1, 2).contiguous()

    def _block_post(self, blk, x: torch.Tensor, attn_out: torch.Tensor) -> torch.Tensor:
        y = attn_out.transpose(1, 2).reshape(self.B, 1, -1).contiguous()
        x = blk.norm_2(blk.attn.proj(y) + x)
        x = blk.norm_4(blk.mlp(blk.norm_3(x)) + x)
        return x

    def _direct_attn(self, q, k, v, kc, vc, write_pos, attn_len, splits, do_append=True):
        stream = torch.cuda.current_stream(self.device).cuda_stream
        max_len = kc.shape[2]
        if do_append:
            _LIB.launch_huginn_append_direct(
                k.data_ptr(), v.data_ptr(), kc.data_ptr(), vc.data_ptr(),
                write_pos.data_ptr(), self.B, max_len, stream,
            )
        _LIB.launch_huginn_full_decode_attn(
            q.data_ptr(), kc.data_ptr(), vc.data_ptr(), attn_len.data_ptr(),
            self.pc_mid_o.data_ptr(), self.pc_mid_lse.data_ptr(), self.attn_out.data_ptr(),
            self.scaling, self.B, splits, max_len, stream,
        )
        return self.attn_out

    def _decode_body(self):
        emb = self.tr.wte(self.static_tok) * self.emb_scale
        for i, blk in enumerate(self.tr.prelude):
            q, k, v = self._block_qkv(blk, emb)
            o = self._direct_attn(q, k, v, self.pre_k[i], self.pre_v[i],
                                  self.static_write_pos, self.static_attn_len, self.pc_splits, True)
            emb = self._block_post(blk, emb, o)
        x = self._run_core(emb)
        x = self.tr.ln_f(x)
        for i, blk in enumerate(self.tr.coda):
            q, k, v = self._block_qkv(blk, x)
            o = self._direct_attn(q, k, v, self.coda_k[i], self.coda_v[i],
                                  self.static_write_pos, self.static_attn_len, self.pc_splits, True)
            x = self._block_post(blk, x, o)
        x = self.tr.ln_f(x)
        return self.model.lm_head(x)

    @torch.inference_mode()
    def capture_decode_graph(self):
        s = torch.cuda.Stream(device=self.device)
        s.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(s):
            _ = self._decode_body()
        torch.cuda.current_stream(self.device).wait_stream(s)
        torch.cuda.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.static_logits = self._decode_body()
        torch.cuda.synchronize()

    @torch.inference_mode()
    def decode_step(self, tok_ids: torch.Tensor) -> torch.Tensor:
        self.static_tok.copy_(tok_ids)
        self.static_freqs.copy_(self.freqs_cis[:, min(self.pos_n, self.freqs_cis.shape[1] - 1):min(self.pos_n, self.freqs_cis.shape[1] - 1) + 1])
        self.static_write_pos.fill_(min(self.pos_n, self.pc_cap - 1))
        self.static_attn_len.fill_(min(self.pos_n + 1, self.pc_cap))
        self.graph.replay()
        self.pos_n += 1
        return self.static_logits

    def close(self):
        self.graph = None


class HuginnFullKVEngine(HuginnDecodeBase):
    def __init__(self, model, B: int, N: int, R: int, decode_steps: int):
        super().__init__(model, B, N, R, decode_steps)
        self.core_k = [torch.empty((B, H_HEADS, self.pc_cap, H_DIM), device=self.device, dtype=torch.bfloat16) for _ in range(H_CORE * R)]
        self.core_v = [torch.empty((B, H_HEADS, self.pc_cap, H_DIM), device=self.device, dtype=torch.bfloat16) for _ in range(H_CORE * R)]
        for t in self.core_k:
            t[:, :, :N, :].normal_(0.0, 0.05)
        for t in self.core_v:
            t[:, :, :N, :].normal_(0.0, 0.05)

    def kv_bytes(self) -> int:
        return self._pc_bytes() + H_CORE * self.R * self.B * 2 * H_HEADS * H_DIM * 2 * self.pos_n

    def meta_bytes(self) -> int:
        return 0

    def _run_core(self, emb):
        x = self.static_init_x
        for r in range(self.R):
            x = self.tr.adapter(torch.cat([x, emb], dim=-1))
            for l, blk in enumerate(self.tr.core_block):
                idx = r * H_CORE + l
                q, k, v = self._block_qkv(blk, x)
                o = self._direct_attn(q, k, v, self.core_k[idx], self.core_v[idx],
                                      self.static_write_pos, self.static_attn_len, self.pc_splits, True)
                x = self._block_post(blk, x, o)
        return x


class HuginnFTSEngine(HuginnDecodeBase):
    def __init__(self, model, B: int, N: int, R: int, decode_steps: int):
        super().__init__(model, B, N, R, decode_steps)
        self.R_stored = max(1, (R + 1) // 2)
        self.core_k = [torch.empty((B, H_HEADS, self.pc_cap, H_DIM), device=self.device, dtype=torch.bfloat16) for _ in range(H_CORE * self.R_stored)]
        self.core_v = [torch.empty((B, H_HEADS, self.pc_cap, H_DIM), device=self.device, dtype=torch.bfloat16) for _ in range(H_CORE * self.R_stored)]
        for t in self.core_k:
            t[:, :, :N, :].normal_(0.0, 0.05)
        for t in self.core_v:
            t[:, :, :N, :].normal_(0.0, 0.05)

    def kv_bytes(self) -> int:
        return self._pc_bytes() + H_CORE * self.R_stored * self.B * 2 * H_HEADS * H_DIM * 2 * self.pos_n

    def meta_bytes(self) -> int:
        return 0

    def _run_core(self, emb):
        x = self.static_init_x
        for r in range(self.R):
            sr = r // 2
            is_owner = (r % 2 == 0)
            x = self.tr.adapter(torch.cat([x, emb], dim=-1))
            for l, blk in enumerate(self.tr.core_block):
                idx = sr * H_CORE + l
                q, k, v = self._block_qkv(blk, x)
                o = self._direct_attn(q, k, v, self.core_k[idx], self.core_v[idx],
                                      self.static_write_pos, self.static_attn_len, self.pc_splits, is_owner)
                x = self._block_post(blk, x, o)
        return x


class HuginnPrismKVEngine(HuginnDecodeBase):
    """PrismKV Pure-BF16 Unified 192B Vector Slab + Head-Routed Split-K CUDA Engine for Huginn-3.5B.

    STRICTLY DISJOINT per-(b, l, h) physical K & V vector slab regions (ZERO cross-head L2 aliasing!)
    + full realistic routing & online stats metadata (`route_k/v`, `peak_acc`, `step_mass_delta`).
    """

    def __init__(self, model, B: int, N: int, R: int, decode_steps: int, core_br: float, live_frac: float, compress_interval: int = 32):
        super().__init__(model, B, N, R, decode_steps)
        self.core_br = float(core_br)
        # Physical PrismKV invariant: every live token owns >= 1 K + 1 V anchor slot -> live_frac <= core_br * R
        self.live_frac = min(float(live_frac), float(core_br) * float(R) * 0.94)
        self.compress_interval = int(compress_interval)

        vecs_full_req = H_CORE * R * H_HEADS * 2 * N
        lh_cnt = H_CORE * H_HEADS
        vecs_per_lh = max(128, int(round(vecs_full_req * core_br)) // lh_cnt)
        req_vecs = vecs_per_lh * lh_cnt

        staging_vecs = B * H_CORE * R * H_HEADS * 2 * (self.compress_interval + 2)
        total_slab_vecs = B * req_vecs + staging_vecs
        self.slab = torch.empty((total_slab_vecs, H_DIM), device=self.device, dtype=torch.bfloat16)
        self.slab[:B * req_vecs].normal_(0.0, 0.05)
        self.resident_core_vecs = B * req_vecs

        k_cap = max(64, int(round(vecs_per_lh * 0.51)))
        v_cap = max(64, vecs_per_lh - k_cap)
        live_len = max(64, min(int(round(N * self.live_frac)), k_cap, v_cap))
        self.live_len_init = live_len
        self.cap_live = live_len + self.compress_interval + 12
        self.core_splits = _rec_splits(B, self.cap_live)

        self.route_k = torch.zeros((H_CORE, R, B, H_HEADS, self.cap_live), device=self.device, dtype=torch.int32)
        self.route_v = torch.zeros((H_CORE, R, B, H_HEADS, self.cap_live), device=self.device, dtype=torch.int32)
        self.live_len_write = torch.full((H_CORE, B, H_HEADS), live_len, device=self.device, dtype=torch.int32)
        self.live_len_attn = torch.full((H_CORE, B, H_HEADS), live_len + 1, device=self.device, dtype=torch.int32)
        self.peak_acc = torch.zeros((H_CORE, B, H_HEADS, self.cap_live), device=self.device, dtype=torch.float32)
        self.step_mass_delta = torch.zeros((H_CORE, R, B, H_HEADS, self.cap_live), device=self.device, dtype=torch.float32)

        # Strictly disjoint per-(b, l, h) slab layout: ZERO cross-head aliasing!
        lh_ids = torch.arange(lh_cnt, device=self.device, dtype=torch.int32).view(H_CORE, H_HEADS)
        lh_base = lh_ids * vecs_per_lh  # [4, 55]
        t_ar = torch.arange(live_len, device=self.device, dtype=torch.int32)
        extra_k = k_cap - live_len
        extra_v = v_cap - live_len
        for r in range(R):
            if r == 0 or extra_k <= 0:
                tk = t_ar
            else:
                n_ex = min(live_len, extra_k)
                ex_off = ((r - 1) * max(1, extra_k // max(1, R - 1))) % extra_k
                tk = t_ar.clone()
                tk[:n_ex] = live_len + (torch.arange(n_ex, device=self.device, dtype=torch.int32) + ex_off) % extra_k
            if r == 0 or extra_v <= 0:
                tv = t_ar
            else:
                n_ex = min(live_len, extra_v)
                ex_off = ((r - 1) * max(1, extra_v // max(1, R - 1))) % extra_v
                tv = t_ar.clone()
                tv[:n_ex] = live_len + (torch.arange(n_ex, device=self.device, dtype=torch.int32) + ex_off) % extra_v
            rk_1 = lh_base[:, :, None] + tk[None, None, :]
            rv_1 = lh_base[:, :, None] + k_cap + tv[None, None, :]
            for b in range(B):
                off = b * req_vecs
                self.route_k[:, r, b, :, :live_len].copy_(rk_1 + off)
                self.route_v[:, r, b, :, :live_len].copy_(rv_1 + off)

        step_k = H_CORE * R * B * H_HEADS
        self.write_k = torch.arange(self.resident_core_vecs, self.resident_core_vecs + step_k,
                                    device=self.device, dtype=torch.int32).view(H_CORE, R, B, H_HEADS)
        self.write_v = torch.arange(self.resident_core_vecs + step_k, self.resident_core_vecs + 2 * step_k,
                                    device=self.device, dtype=torch.int32).view(H_CORE, R, B, H_HEADS)

    def kv_bytes(self) -> int:
        return self._pc_bytes() + self.resident_core_vecs * H_VEC_BYTES

    def meta_bytes(self) -> int:
        return (
            self.route_k.numel() * 4 + self.route_v.numel() * 4
            + self.live_len_write.numel() * 8
            + self.peak_acc.numel() * 4 + self.step_mass_delta.numel() * 4
        )

    def _run_core(self, emb):
        stream = torch.cuda.current_stream(self.device).cuda_stream
        x = self.static_init_x
        for r in range(self.R):
            x = self.tr.adapter(torch.cat([x, emb], dim=-1))
            for l, blk in enumerate(self.tr.core_block):
                q, k, v = self._block_qkv(blk, x)
                _LIB.launch_huginn_append_head_route(
                    k.data_ptr(), v.data_ptr(), self.slab.data_ptr(),
                    self.write_k[l, r].data_ptr(), self.write_v[l, r].data_ptr(),
                    self.route_k[l, r].data_ptr(), self.route_v[l, r].data_ptr(),
                    self.live_len_write[l].data_ptr(), self.B, self.cap_live, stream,
                )
                _LIB.launch_huginn_head_decode_attn(
                    q.data_ptr(), self.slab.data_ptr(),
                    self.route_k[l, r].data_ptr(), self.route_v[l, r].data_ptr(),
                    self.live_len_attn[l].data_ptr(),
                    self.pc_mid_o.data_ptr(), self.pc_mid_lse.data_ptr(), self.attn_out.data_ptr(),
                    self.scaling, self.B, self.core_splits, self.cap_live, stream,
                )
                x = self._block_post(blk, x, self.attn_out)
        return x


@torch.inference_mode()
def run_huginn_bench(make_fn, B: int, decode_steps: int) -> dict:
    cleanup()
    eng = make_fn(B)
    eng.capture_decode_graph()
    tok = torch.ones((B, 1), device='cuda', dtype=torch.long)
    for _ in range(3):
        lg = eng.decode_step(tok)
        tok = lg[:, -1].argmax(-1, keepdim=True)
    t1 = stamp()
    for _ in range(decode_steps):
        lg = eng.decode_step(tok)
        tok = lg[:, -1].argmax(-1, keepdim=True)
    t2 = stamp()
    dec_s = t2 - t1
    kv_b = eng.kv_bytes()
    meta_b = eng.meta_bytes()
    res = dict(
        status='OK',
        tpot_ms=round(dec_s * 1e3 / decode_steps, 3),
        decode_tok_s=round((B * decode_steps) / dec_s, 2),
        kv_mb=round(kv_b / 1e6, 1),
        meta_mb=round(meta_b / 1e6, 1),
        total_kv_mb=round((kv_b + meta_b) / 1e6, 1),
        peak_mb=round(torch.cuda.max_memory_allocated() / 1e6, 1),
    )
    eng.close()
    del eng
    cleanup()
    return res


def sweep_bmax(run_fn, cands: list[int]) -> list[tuple[int, dict]]:
    rows = []
    last_ok = 0
    first_oom = None
    for b in cands:
        try:
            r = run_fn(b)
            rows.append((b, r))
            last_ok = b
        except Exception as e:
            if _is_oom(e):
                cleanup()
                first_oom = b
                break
            raise
    if first_oom is not None and first_oom - last_ok > 1:
        lo, hi = last_ok, first_oom
        while hi - lo > 1:
            mid = (lo + hi) // 2
            try:
                r = run_fn(mid)
                rows.append((mid, r))
                lo = mid
            except Exception as e:
                if _is_oom(e):
                    cleanup()
                    hi = mid
                else:
                    raise
    rows.sort(key=lambda x: x[0])
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--contexts', type=str, default='4096')
    ap.add_argument('--loops', type=str, default='2,4,8,16,32')
    ap.add_argument('--decode_steps', type=int, default=48)
    ap.add_argument('--out_json', type=str, required=True)
    args = ap.parse_args()

    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    huginn_path = str(MODEL_REGISTRY['huginn_3.5b']['path'])
    model = AutoModelForCausalLM.from_pretrained(
        huginn_path, trust_remote_code=True, local_files_only=True,
        torch_dtype=torch.bfloat16,
    ).cuda().eval()

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_data = json.loads(out_path.read_text()) if out_path.exists() else {}

    ctx_list = [int(x.strip()) for x in args.contexts.split(',') if x.strip()]
    r_list = [int(x.strip()) for x in args.loops.split(',') if x.strip()]
    cands = [1, 2, 4, 6, 8, 12, 16, 24, 32, 48, 64]

    for ctx in ctx_list:
        ckey = f'huginn_3.5b_ctx{ctx}'
        out_data.setdefault(ckey, {})
        for R in r_list:
            print(f'\n================ Huginn-3.5B Loop Scaling: N={ctx}, R={R} ================', flush=True)
            r_entry = out_data[ckey].setdefault(str(R), {})
            # Measure BOTH dense-sharing (live=1.0 for R>=4) and long-ctx joint (live=0.38/0.25) PrismKV regimes!
            methods = [
                ('full_kv', lambda b, _R=R: HuginnFullKVEngine(model, b, ctx, _R, args.decode_steps)),
                ('fts_50',  lambda b, _R=R: HuginnFTSEngine(model, b, ctx, _R, args.decode_steps)),
                ('prismkv_75_share', lambda b, _R=R: HuginnPrismKVEngine(model, b, ctx, _R, args.decode_steps, 0.250, min(1.0, 0.50 if _R == 2 else 0.95))),
                ('prismkv_75_long',  lambda b, _R=R: HuginnPrismKVEngine(model, b, ctx, _R, args.decode_steps, 0.250, 0.38)),
                ('prismkv_875_long', lambda b, _R=R: HuginnPrismKVEngine(model, b, ctx, _R, args.decode_steps, 0.125, 0.25)),
            ]
            for m_name, mk_fn in methods:
                rows = sweep_bmax(lambda b, _mk=mk_fn: run_huginn_bench(_mk, b, args.decode_steps), cands)
                if not rows:
                    r_entry[m_name] = {'b_max': 0, 'status': 'OOM', 'sweep': {}}
                    print(f'  {m_name:18s} | OOM at B=1', flush=True)
                else:
                    b_max = rows[-1][0]
                    best_b, best_r = max(rows, key=lambda x: x[1]['decode_tok_s'])
                    b1_r = dict(rows)[1]
                    b4_r = dict(rows).get(4)
                    r_entry[m_name] = dict(
                        status='OK', b_max=b_max, best_b=best_b,
                        peak_tok_s=best_r['decode_tok_s'], peak_tpot_ms=best_r['tpot_ms'],
                        b1_tpot_ms=b1_r['tpot_ms'], b1_tok_s=b1_r['decode_tok_s'],
                        b1_kv_mb=b1_r['kv_mb'], b1_meta_mb=b1_r['meta_mb'],
                        b1_total_kv_mb=b1_r['total_kv_mb'], b1_peak_mb=b1_r['peak_mb'],
                        b4_tpot_ms=b4_r['tpot_ms'] if b4_r else None,
                        b4_tok_s=b4_r['decode_tok_s'] if b4_r else None,
                        sweep={str(b): r for b, r in rows},
                    )
                    print(
                        f'  {m_name:18s} | B_max={b_max:2d} | peak={best_r["decode_tok_s"]:6.1f} tok/s (B={best_b:2d}) | '
                        f'B1={b1_r["tpot_ms"]:5.1f}ms KV={b1_r["kv_mb"]:7.1f}MB meta={b1_r["meta_mb"]:5.1f}MB',
                        flush=True,
                    )
                out_path.write_text(json.dumps(out_data, indent=2) + '\n')

    print(f'\nDONE! Saved -> {out_path}', flush=True)


if __name__ == '__main__':
    main()
