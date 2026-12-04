"""Step 1 Baseline Benchmark for A2KV (Adaptive Asymmetric KV) on Ouro-1.4B.

Clean, un-instrumented end-to-end timing and memory measurements on A100-SXM4-40GB:
  - Full KV (Eager + DynamicCache)             [naive HF baseline]
  - Full KV (SDPA + Prealloc StaticCache)      [optimized PyTorch eager baseline]
  - Full KV (SDPA + Prealloc + CUDA Graph)     [strong deployment ceiling baseline]
  - A2KV-50% Prototype (strict payload, C++ A2)
  - A2KV-75% Prototype (tau=0.95, orig PyHeap & C++ A2)

Outputs:
  results/step1_baseline.csv
  results/step1_env.json
"""
import csv
import gc
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM
from transformers.cache_utils import DynamicCache, DynamicLayer

HERE = Path(__file__).resolve().parent
ROOT = Path('/home/manager/A_liyanmin/Project/Loop transformer')
MODEL = ROOT / 'independent-prototypes/model'
EXP50 = ROOT / 'ouro_attention_pruning_40_source/experiments/anchor_route50_payload_full'
EXP75 = ROOT / 'ouro_attention_pruning_40_source/experiments/adaptive_a1_tau95_gsm8k'
RESULTS = HERE / 'results'
RESULTS.mkdir(parents=True, exist_ok=True)


def stamp():
    torch.cuda.synchronize()
    return time.perf_counter()


def cleanup():
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()


class PreallocFullCache:
    """Pre-allocated BF16 Full KV cache (zero torch.cat during decode)."""

    def __init__(self, batch_size, max_len, device, dtype=torch.bfloat16, static_view=False):
        self.k = [torch.zeros((batch_size, 16, max_len, 128), device=device, dtype=dtype) for _ in range(96)]
        self.v = [torch.zeros((batch_size, 16, max_len, 128), device=device, dtype=dtype) for _ in range(96)]
        self.max_len = max_len
        self.static_view = static_view
        self.seq_len = 0

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        if self.static_view:
            # CUDA-graph-compatible fixed-shape scatter using cache_position tensor
            pos = cache_kwargs['cache_position']  # shape [q_len]
            self.k[layer_idx].index_copy_(2, pos, key_states)
            self.v[layer_idx].index_copy_(2, pos, value_states)
            return self.k[layer_idx], self.v[layer_idx]
        n_new = key_states.shape[2]
        start = self.seq_len
        end = start + n_new
        self.k[layer_idx][:, :, start:end, :] = key_states
        self.v[layer_idx][:, :, start:end, :] = value_states
        if layer_idx == 95:
            self.seq_len = end
        return self.k[layer_idx][:, :, :end, :], self.v[layer_idx][:, :, :end, :]

    def nbytes(self):
        return sum(t.numel() * t.element_size() for t in self.k + self.v)

    def get_seq_length(self, layer_idx=0):
        return self.seq_len

    def get_mask_sizes(self, cache_position, layer_idx=0):
        if self.static_view:
            return self.max_len, 0
        return self.seq_len + cache_position.shape[0], 0

    def get_max_cache_shape(self, layer_idx=0):
        return self.max_len


def load_proto_50():
    sys.path.insert(0, str(EXP50))
    for m in ['base_cache', 'sparse_cache', 'route_gain', 'fast_route_gain']:
        sys.modules.pop(m, None)
    import sparse_cache as sc
    sys.path.pop(0)
    return sc.SparseCache


def load_proto_75(use_cpp=False):
    # Ensure EXP50 C++ allocator is accessible if requested
    sys.path.insert(0, str(EXP50))
    sys.modules.pop('fast_route_gain', None)
    import fast_route_gain as frg
    sys.path.pop(0)

    sys.path.insert(0, str(EXP75))
    for m in ['base_cache', 'sparse_cache', 'route_gain', 'adaptive_cache']:
        sys.modules.pop(m, None)
    import adaptive_cache as ac
    sys.path.pop(0)

    if not use_cpp:
        return ac.AdaptiveCache

    class Adaptive75Cpp(ac.AdaptiveCache):
        def select(self, available):
            import math
            device = available.device
            length = available.shape[-1]
            roots = torch.zeros((24, length), dtype=torch.bool, device=device)
            recent = max(1, math.ceil(.2 * length))
            coverages = []
            for layer in range(24):
                eligible = (available[layer, 0] & 8) != 0
                roots[layer, -recent:] = eligible[-recent:]
                mass = self._coverage_cumulative[layer]
                total = mass.sum()
                score = self.peak[layer].float().masked_fill(~eligible | roots[layer], -torch.inf)
                order = torch.argsort(score, descending=True, stable=True)
                order = order[torch.isfinite(score[order])]
                current = mass[roots[layer]].sum()
                if bool(current < self.tau * total) and order.numel():
                    cumulative = mass[order].cumsum(0)
                    needed = int(torch.searchsorted(cumulative, (self.tau * total - current).clamp_min(0), right=False).item()) + 1
                    roots[layer, order[:min(needed, order.numel())]] = True
                coverage = float((mass[roots[layer]].sum() / total).item())
                coverages.append(coverage)
            self.coverage_steps += 1
            if self.coverage_initial is None:
                self.coverage_initial = coverages
            free = (ac.F * length // 4 - int(roots.sum()) * 2 * ac.SLOT) // ac.SLOT
            assert free >= 0
            costs = torch.stack(self.residual) * torch.stack(self.mass)[:, None, :, None]
            return frg.allocate(costs, available, roots[:, None, :].expand(-1, 2, -1), free)

    return Adaptive75Cpp


@torch.inference_mode()
def run_full_eager(model, ids, decode_steps, opts):
    model.config._attn_implementation = 'eager'
    cleanup()
    t0 = stamp()
    cache = DynamicCache()
    cache.layers = [DynamicLayer() for _ in range(96)]
    tok = model(ids, past_key_values=cache, **opts).logits[:, -1].argmax(-1, keepdim=True)
    t1 = stamp()
    gen = [int(tok.item())]
    for _ in range(decode_steps):
        tok = model(tok, past_key_values=cache, **opts).logits[:, -1].argmax(-1, keepdim=True)
        gen.append(int(tok.item()))
    t2 = stamp()
    kv_bytes = sum(l.keys.numel() * l.keys.element_size() + l.values.numel() * l.values.element_size() for l in cache.layers)
    peak_bytes = torch.cuda.max_memory_allocated()
    del cache
    return dict(prefill_ms=(t1 - t0) * 1e3, build_ms=0.0,
                decode_ms_per_tok=(t2 - t1) * 1e3 / decode_steps,
                tok_per_s=decode_steps / (t2 - t1),
                kv_mb=kv_bytes / 1e6, meta_mb=0.0, peak_mb=peak_bytes / 1e6,
                gen_head=gen[:5])


@torch.inference_mode()
def run_full_sdpa(model, ids, decode_steps, opts):
    model.config._attn_implementation = 'sdpa'
    N = ids.shape[1]
    cleanup()
    t0 = stamp()
    cache = PreallocFullCache(1, N + decode_steps + 2, ids.device, static_view=False)
    tok = model(ids, past_key_values=cache, **opts).logits[:, -1].argmax(-1, keepdim=True)
    t1 = stamp()
    gen = [int(tok.item())]
    for _ in range(decode_steps):
        tok = model(tok, past_key_values=cache, **opts).logits[:, -1].argmax(-1, keepdim=True)
        gen.append(int(tok.item()))
    t2 = stamp()
    kv_bytes = 24 * 4 * 2 * 16 * 128 * 2 * (N + decode_steps)
    peak_bytes = torch.cuda.max_memory_allocated()
    del cache
    return dict(prefill_ms=(t1 - t0) * 1e3, build_ms=0.0,
                decode_ms_per_tok=(t2 - t1) * 1e3 / decode_steps,
                tok_per_s=decode_steps / (t2 - t1),
                kv_mb=kv_bytes / 1e6, meta_mb=0.0, peak_mb=peak_bytes / 1e6,
                gen_head=gen[:5])


@torch.inference_mode()
def run_full_sdpa_cudagraph(model, ids, decode_steps, opts):
    """Strong deployment ceiling: SDPA + Prealloc + Whole-Step CUDA Graph."""
    model.config._attn_implementation = 'sdpa'
    N = ids.shape[1]
    max_len = N + decode_steps + 2
    cleanup()

    # Prefill into preallocated buffer
    t0 = stamp()
    cache = PreallocFullCache(1, max_len, ids.device, static_view=False)
    tok = model(ids, past_key_values=cache, **opts).logits[:, -1].argmax(-1, keepdim=True)
    t1 = stamp()

    # Switch cache to static_view for CUDA Graph decode
    cache.static_view = True
    static_tok = tok.clone()
    static_pos = torch.tensor([N], device=ids.device, dtype=torch.long)
    static_pos_ids = static_pos.unsqueeze(0).clone()
    # Boolean mask for SDPA: True = attend, False = masked
    static_mask = torch.zeros((1, 1, 1, max_len), device=ids.device, dtype=torch.bool)
    static_mask[:, :, :, :N + 1] = True
    mask_dict = {'full_attention': static_mask}

    # Warmup 2 steps on side stream before graph capture
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2):
            _ = model(static_tok, attention_mask=mask_dict, position_ids=static_pos_ids,
                      past_key_values=cache, cache_position=static_pos, **opts)
    torch.cuda.current_stream().wait_stream(s)

    # Capture whole decode step into CUDA Graph
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        static_logits = model(static_tok, attention_mask=mask_dict, position_ids=static_pos_ids,
                              past_key_values=cache, cache_position=static_pos, **opts).logits
        static_next_tok = static_logits[:, -1].argmax(-1, keepdim=True)

    # Reset slot N+... clean state & timed decode replay
    gen = [int(tok.item())]
    static_tok.copy_(tok)
    static_mask.zero_()
    static_mask[:, :, :, :N] = True

    t_dec0 = stamp()
    for step in range(decode_steps):
        cur = N + step
        static_pos.fill_(cur)
        static_pos_ids.fill_(cur)
        static_mask[:, :, :, cur] = True
        g.replay()
        static_tok.copy_(static_next_tok)
        gen.append(int(static_next_tok.item()))
    t_dec1 = stamp()

    kv_bytes = 24 * 4 * 2 * 16 * 128 * 2 * (N + decode_steps)
    peak_bytes = torch.cuda.max_memory_allocated()
    del g, cache, static_mask
    return dict(prefill_ms=(t1 - t0) * 1e3, build_ms=0.0,
                decode_ms_per_tok=(t_dec1 - t_dec0) * 1e3 / decode_steps,
                tok_per_s=decode_steps / (t_dec1 - t_dec0),
                kv_mb=kv_bytes / 1e6, meta_mb=0.0, peak_mb=peak_bytes / 1e6,
                gen_head=gen[:5])


@torch.inference_mode()
def run_a2kv_proto(model, ids, decode_steps, opts, cache_cls, method_name):
    model.config._attn_implementation = 'eager'
    mod = sys.modules[type(model).__module__]
    orig = mod.eager_attention_forward
    cleanup()

    stats = {}
    def observe(attn, q, k, v, mask, *a, **kw):
        out, w = orig(attn, q, k, v, mask, *a, **kw)
        stats[divmod(len(stats), 24)] = dict(
            peak=w.amax((0, 1, 2)).detach().clone(),
            mass=w.sum(0).sum(1).detach().clone(),
            coverage_mass=(w.float().sum((0, 1, 2)) / (w.shape[1] * w.shape[2] * 4)).detach().clone(),
        )
        return out, w

    t0 = stamp()
    native = DynamicCache()
    native.layers = [DynamicLayer() for _ in range(96)]
    try:
        mod.eager_attention_forward = observe
        tok = model(ids, past_key_values=native, **opts).logits[:, -1].argmax(-1, keepdim=True)
        t_pf = stamp()
        cache = cache_cls(native, model, {}, stats, {}, method_name)
        del native, stats
        t_build = stamp()

        gen = [int(tok.item())]
        mod.eager_attention_forward = lambda *a, **kw: cache.attention(orig, *a, **kw)
        for _ in range(decode_steps):
            tok = model(tok, past_key_values=cache, **opts).logits[:, -1].argmax(-1, keepdim=True)
            cache.finish()
            gen.append(int(tok.item()))
        t_dec = stamp()
    finally:
        mod.eager_attention_forward = orig

    kv_bytes = cache.nbytes()
    meta_bytes = cache.metadata_bytes()
    peak_bytes = torch.cuda.max_memory_allocated()
    del cache
    return dict(prefill_ms=(t_pf - t0) * 1e3, build_ms=(t_build - t_pf) * 1e3,
                decode_ms_per_tok=(t_dec - t_build) * 1e3 / decode_steps,
                tok_per_s=decode_steps / (t_dec - t_build),
                kv_mb=kv_bytes / 1e6, meta_mb=meta_bytes / 1e6, peak_mb=peak_bytes / 1e6,
                gen_head=gen[:5])


def main():
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, trust_remote_code=True, local_files_only=True,
        dtype=torch.bfloat16, attn_implementation='sdpa'
    ).cuda().eval()

    docs = json.loads((EXP50 / 'manifest2197.json').read_text())
    gsm_doc = next(d for d in docs if d['task'] == 'gsm8k' and 300 <= len(d['context_ids']) <= 360)
    ids_short = torch.tensor([gsm_doc['context_ids']], device='cuda')

    opts = dict(use_cache=True, exit_at_step=3, use_weighted_exit=False, logits_to_keep=1)

    # Save environment provenance
    git_rev = subprocess.check_output(
        ['git', '-C', str(ROOT / 'ouro_attention_pruning_40_source'), 'rev-parse', 'HEAD'],
        text=True
    ).strip()
    env_info = dict(
        gpu=torch.cuda.get_device_name(0),
        vram_gb=round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2),
        torch=torch.__version__,
        cuda=torch.version.cuda,
        python=platform.python_version(),
        git_rev=git_rev,
        prompt_source=dict(task=gsm_doc['task'], doc_id=gsm_doc['doc_id'], base_len=len(gsm_doc['context_ids'])),
    )
    (RESULTS / 'step1_env.json').write_text(json.dumps(env_info, indent=2))

    # Warmup
    _ = run_full_sdpa(model, ids_short, 4, opts)
    _ = run_full_eager(model, ids_short, 4, opts)

    Cls50 = load_proto_50()
    Cls75_py = load_proto_75(use_cpp=False)
    Cls75_cpp = load_proto_75(use_cpp=True)

    rows = []
    decode_steps = 16
    for N in [311, 4096, 8192, 16384]:
        if N == ids_short.shape[1]:
            ids = ids_short
        else:
            reps = (N // ids_short.shape[1]) + 1
            ids = ids_short.repeat(1, reps)[:, :N].contiguous()
        print(f'\n=== Context Length N={N} (Batch=1, decode={decode_steps} steps) ===', flush=True)

        configs = [
            ('Full_KV_Eager', lambda: run_full_eager(model, ids, decode_steps, opts)),
            ('Full_KV_SDPA', lambda: run_full_sdpa(model, ids, decode_steps, opts)),
            ('Full_KV_SDPA_CUDAGraph', lambda: run_full_sdpa_cudagraph(model, ids, decode_steps, opts)),
            ('A2KV50_Proto_CppA2', lambda: run_a2kv_proto(model, ids, decode_steps, opts, Cls50, 'anchor_route50')),
            ('A2KV75_Proto_CppA2', lambda: run_a2kv_proto(model, ids, decode_steps, opts, Cls75_cpp, 'adaptive95')),
        ]
        if N == 311:
            configs.append(('A2KV75_Proto_OrigPyHeap', lambda: run_a2kv_proto(model, ids, decode_steps, opts, Cls75_py, 'adaptive95')))

        ref_gen = None
        for name, fn in configs:
            try:
                res = fn()
                if name == 'Full_KV_SDPA':
                    ref_gen = res['gen_head']
                match_str = ''
                if name == 'Full_KV_SDPA_CUDAGraph' and ref_gen is not None:
                    match_str = f" | graph_match={res['gen_head'] == ref_gen}"
                print(
                    f"  {name:24s} | prefill={res['prefill_ms']:7.1f}ms (+{res['build_ms']:5.1f}ms) | "
                    f"decode={res['decode_ms_per_tok']:6.2f}ms/tok ({res['tok_per_s']:6.2f} tok/s) | "
                    f"kv={res['kv_mb']:7.1f}MB meta={res['meta_mb']:5.1f}MB peak={res['peak_mb']:7.1f}MB{match_str}",
                    flush=True
                )
                rows.append(dict(context_len=N, batch=1, decode_steps=decode_steps, method=name, status='OK',
                                 **{k: v for k, v in res.items() if k != 'gen_head'}))
            except torch.cuda.OutOfMemoryError:
                cleanup()
                print(f"  {name:24s} | OOM on 40GB A100!", flush=True)
                rows.append(dict(context_len=N, batch=1, decode_steps=decode_steps, method=name, status='OOM',
                                 prefill_ms='', build_ms='', decode_ms_per_tok='', tok_per_s='',
                                 kv_mb='', meta_mb='', peak_mb=''))

    csv_path = RESULTS / 'step1_baseline.csv'
    fields = ['context_len', 'batch', 'decode_steps', 'method', 'status',
              'prefill_ms', 'build_ms', 'decode_ms_per_tok', 'tok_per_s', 'kv_mb', 'meta_mb', 'peak_mb']
    with csv_path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f'\nSaved clean baseline CSV to {csv_path}', flush=True)


if __name__ == '__main__':
    main()
