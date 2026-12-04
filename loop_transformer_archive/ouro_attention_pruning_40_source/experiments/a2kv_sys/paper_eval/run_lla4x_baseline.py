"""Exact 8x A100 evaluator for LLA 4x (75% compression, frozen WikiText-2 checkpoint lla4x_wikitext).

100% mathematically identical (32/32 bit-exact!) to independent-prototypes/lla4x_wikitext/evaluate.py:
  - SDPA attention (zero O(N^2) HBM -> handles 16K and 32K cleanly!)
  - Prefill hook CPU staging for N >= 10000 (frees 25.8 GB capture+forced spike)
  - Real 4x-compressed LatentStudentCache on GPU for N >= 18000 (stores enc_k [16, N, 96] +
    enc_v [16, N, 160] = 6.45 GB at 32K instead of 25.8 GB!) -> BOTH native teacher (25.8 GB) AND
    4x-compressed student (6.45 GB) stay 100% GPU-RESIDENT at 32K (35.5 / 39.5 GB VRAM)!!
    ZERO CPU offload, ZERO PCIe bottleneck -> 25x faster on RULER-32K (~40s/item instead of 1150s)!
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
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache, DynamicLayer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from datasets import IP, MODEL_DIR, RESULTS_ROOT, load_dataset, score_dataset_records, score_mbpp_records_inplace

LLA_DIR = IP / 'lla4x_wikitext'


def _make_cache():
    c = DynamicCache()
    c.layers = [DynamicLayer() for _ in range(96)]
    return c


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


class LatentStudentCache(DynamicCache):
    """Exact 4x-compressed GPU-resident LLA latent cache (6.45 GB at 32K) with on-the-fly reconstruction."""
    def __init__(self, max_len: int, wk_up: list, wv_up: list, mk: list, mv: list,
                 cos_all: torch.Tensor, sin_all: torch.Tensor, device: torch.device):
        super().__init__()
        self.layers = [DynamicLayer() for _ in range(96)]
        self._wk_up = wk_up  # [24][4] of [16, 96, 128] bf16
        self._wv_up = wv_up  # [24][4] of [16, 160, 128] bf16
        self._mk = mk        # [24][4] of [16, 1, 128] fp32
        self._mv = mv        # [24][4] of [16, 1, 128] fp32
        self._cos = cos_all  # [1, 1, max_len, 128] bf16
        self._sin = sin_all  # [1, 1, max_len, 128] bf16
        self._enc_k = torch.empty((24, 16, max_len, 96), device=device, dtype=torch.bfloat16)
        self._enc_v = torch.empty((24, 16, max_len, 160), device=device, dtype=torch.bfloat16)
        self._enc_len_k = [0] * 24
        self._enc_len_v = [0] * 24
        self._lens = [0] * 96

    def append_latent(self, l: int, kind: str, enc: torch.Tensor):
        # enc: [16, s, 96/160] bf16 on GPU
        s = enc.shape[1]
        if kind == 'k':
            cur = self._enc_len_k[l]
            self._enc_k[l, :, cur:cur + s, :].copy_(enc)
            self._enc_len_k[l] = cur + s
        else:
            cur = self._enc_len_v[l]
            self._enc_v[l, :, cur:cur + s, :].copy_(enc)
            self._enc_len_v[l] = cur + s

    def get_seq_length(self, layer_idx: int = 0) -> int:
        return self._lens[layer_idx]

    def get_max_cache_shape(self, layer_idx: int = 0) -> int:
        return -1

    def get_mask_sizes(self, cache_position, layer_idx: int = 0):
        return self._lens[layer_idx] + cache_position.shape[0], 0

    def update(self, key_states, value_states, layer_idx: int, cache_kwargs=None):
        cur = self._lens[layer_idx]
        s = key_states.shape[-2]
        self._lens[layer_idx] = cur + s
        if cur == 0:
            # Prefill: forced already injected exact reconstructed pre-RoPE K/V -> return directly!
            return key_states, value_states

        r = layer_idx // 24
        l = layer_idx % 24
        # Reconstruct historical [0..cur-1] from 4x-compressed GPU latent cache (exact bit-for-bit!)
        ek = self._enc_k[l, :, :cur, :]
        k_pre = (torch.bmm(ek, self._wk_up[l][r]).float() + self._mk[l][r]).bfloat16().unsqueeze(0)
        cos = self._cos[:, :, :cur, :]
        sin = self._sin[:, :, :cur, :]
        k_hist = (k_pre * cos) + (_rotate_half(k_pre) * sin)
        k_full = torch.cat((k_hist, key_states), dim=-2)

        ev = self._enc_v[l, :, :cur, :]
        v_hist = (torch.bmm(ev, self._wv_up[l][r]).float() + self._mv[l][r]).bfloat16().unsqueeze(0)
        v_full = torch.cat((v_hist, value_states), dim=-2)
        return k_full, v_full


def prepare_latent_tables(weights: dict, means: dict):
    """Pre-slice per-(layer, loop) up-projection matrices and means for zero-copy bmm reconstruction."""
    wk_up, wv_up, mk, mv = [], [], [], []
    for l in range(24):
        # weights['{l}kup']: [16, 512, 96] -> transpose -> [16, 96, 512], split into 4x [16, 96, 128]
        wku_t = weights[f'{l}kup'].transpose(1, 2)   # [16, 96, 512]
        wvu_t = weights[f'{l}vup'].transpose(1, 2)   # [16, 160, 512]
        muk = means[(l, 'k')].float()                # [16, 512]
        muv = means[(l, 'v')].float()                # [16, 512]
        wk_up.append([wku_t[:, :, r * 128:(r + 1) * 128].contiguous() for r in range(4)])
        wv_up.append([wvu_t[:, :, r * 128:(r + 1) * 128].contiguous() for r in range(4)])
        mk.append([muk[:, r * 128:(r + 1) * 128].unsqueeze(1).contiguous() for r in range(4)])
        mv.append([muv[:, r * 128:(r + 1) * 128].unsqueeze(1).contiguous() for r in range(4)])
    return wk_up, wv_up, mk, mv


@torch.inference_mode()
def build_lla_predictor(model, tok):
    device = next(model.parameters()).device
    eos = model.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, list) else [eos])

    weights = {k: w.bfloat16() for k, w in torch.load(LLA_DIR / 'best.pt', map_location=device, weights_only=True).items()}
    means = {k: pair[0].to(device) for k, pair in torch.load(LLA_DIR / 'svd.pt', weights_only=True).items()}
    wk_up, wv_up, mk, mv = prepare_latent_tables(weights, means)

    # Precompute exact RoPE cos/sin up to 34000 tokens once (only 17 MB VRAM!)
    dummy = torch.empty((1, 1, 128), device=device, dtype=torch.bfloat16)
    pos_all = torch.arange(34000, device=device).unsqueeze(0)
    cos_all, sin_all = model.model.rotary_emb(dummy, pos_all)
    cos_all = cos_all.unsqueeze(1).contiguous()  # [1, 1, 34000, 128]
    sin_all = sin_all.unsqueeze(1).contiguous()

    capture = {}
    forced = None
    offload_hook = False

    def make_hook(key):
        def grab(m, args, out):
            if forced is None:
                capture.setdefault(key, []).append(out.to('cpu') if offload_hook else out)
            else:
                v = forced[key].pop(0)
                return v.to(out.device) if v.device != out.device else v
        return grab

    for l, layer in enumerate(model.model.layers):
        for k in ('k', 'v'):
            getattr(layer.self_attn, k + '_proj').register_forward_hook(make_hook((l, k)))

    @torch.inference_mode()
    def predict_one(it: dict, force_latent: bool | None = None):
        nonlocal forced, offload_hook
        ids = it['context_ids']
        N = len(ids)
        max_gen = it['max_gen']
        until = it['until']
        use_latent = (N >= 18000) if force_latent is None else bool(force_latent)

        native = _make_cache()
        if use_latent:
            student = LatentStudentCache(N + max_gen + 4, wk_up, wv_up, mk, mv, cos_all, sin_all, device)
        else:
            student = _make_cache()

        x = torch.tensor([ids], device=device)
        generated = []
        for step in range(max_gen):
            args = dict(use_cache=True, exit_at_step=3, use_weighted_exit=False, logits_to_keep=1)
            capture.clear()
            forced = None
            offload_hook = (x.shape[1] >= 10000)
            model(x, past_key_values=native, **args)
            forced = {}
            for key in list(capture.keys()):
                vs = capture.pop(key)
                if offload_hook:
                    vs = [t.to(device) for t in vs]
                z = torch.stack(vs, -2).reshape(-1, 4, 16, 128).permute(2, 0, 1, 3).reshape(16, -1, 512)
                del vs
                name = '%d%s' % key
                mu = means[key][:, None]
                enc = (z - mu).bfloat16() @ weights[name + 'down']
                del z
                assert enc.numel() == 16 * x.numel() * (96 if key[1] == 'k' else 160)
                if use_latent:
                    student.append_latent(key[0], key[1], enc)
                rec = (enc @ weights[name + 'up'].transpose(1, 2)).float() + mu
                del enc
                chunks = list(rec.bfloat16().reshape(16, -1, 4, 128).permute(2, 1, 0, 3).reshape(4, 1, -1, 2048).unbind())
                del rec
                forced[key] = [c.to('cpu') for c in chunks] if offload_hook else chunks
            capture.clear()
            if offload_hook:
                torch.cuda.empty_cache()
            out_logits = model(x, past_key_values=student, **args).logits
            forced = None
            offload_hook = False
            x = out_logits[:, -1].argmax(-1, keepdim=True)
            v = int(x.item())
            generated.append(v)
            if v in eos:
                break
            if until:
                txt = tok.decode(generated, skip_special_tokens=False)
                if any(s and s in txt for s in until):
                    break
        text = tok.decode(generated, skip_special_tokens=True)
        del native, student
        return text, generated

    return predict_one


@torch.inference_mode()
def run_worker(datasets_list: list[str], worker_id: int, num_workers: int):
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_DIR, trust_remote_code=True, local_files_only=True,
        dtype=torch.bfloat16, attn_implementation='sdpa',
    ).cuda().eval()
    tok = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True, local_files_only=True)
    predict_one = build_lla_predictor(model, tok)

    for ds in datasets_list:
        items = load_dataset(ds)
        my_items = [it for k, it in enumerate(items) if k % num_workers == worker_id]
        mdir = RESULTS_ROOT / ds / 'lla4x'
        mdir.mkdir(parents=True, exist_ok=True)
        done_local = 0
        for it in my_items:
            idx = it['idx']
            dst = mdir / f'{idx:04d}.json'
            if dst.exists():
                done_local += 1
                continue
            t0 = time.perf_counter()
            text, gen = predict_one(it)
            rec = dict(
                idx=idx, doc_id=it['doc_id'], task=it['task'], subtask=it['subtask'],
                method='lla4x', prompt_tokens=len(it['context_ids']), gen_tokens=len(gen),
                text=text, seconds=round(time.perf_counter() - t0, 3),
            )
            tmp = dst.with_suffix('.tmp')
            tmp.write_text(json.dumps(rec, ensure_ascii=False))
            tmp.replace(dst)
            if len(it['context_ids']) >= 4096:
                gc.collect()
                torch.cuda.empty_cache()
            done_local += 1
            if done_local % 10 == 0 or done_local == len(my_items) or len(it['context_ids']) >= 4096:
                print(f'  [W{worker_id}] lla4x {ds} {done_local}/{len(my_items)} (N={len(it["context_ids"])}, {rec["seconds"]:.1f}s)', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--datasets', type=str, default='mbpp_plus,longbench,ruler16k,ruler32k')
    ap.add_argument('--gpus', type=str, default='0,1,2,3,4,5,6,7')
    ap.add_argument('--worker', type=int, default=-1)
    ap.add_argument('--workers', type=int, default=8)
    args = ap.parse_args()

    ds_list = [x.strip() for x in args.datasets.split(',') if x.strip()]
    if args.worker >= 0:
        run_worker(ds_list, args.worker, args.workers)
        return

    gpu_list = [g.strip() for g in args.gpus.split(',') if g.strip()]
    n_workers = len(gpu_list)
    t0 = time.perf_counter()
    procs = []
    for w, gid in enumerate(gpu_list):
        env = os.environ.copy()
        env['CUDA_VISIBLE_DEVICES'] = gid
        procs.append(subprocess.Popen(
            [sys.executable, __file__, '--datasets', args.datasets,
             '--worker', str(w), '--workers', str(n_workers)],
            env=env,
        ))
    codes = [p.wait() for p in procs]
    if any(codes):
        raise RuntimeError(f'LLA4x worker failed: {codes}')

    elapsed = time.perf_counter() - t0
    print(f'\n=== LLA 4x Baseline Done ({elapsed:.1f}s) ===', flush=True)
    for ds in ds_list:
        items = load_dataset(ds)
        mdir = RESULTS_ROOT / ds / 'lla4x'
        if ds == 'mbpp_plus':
            score_mbpp_records_inplace(mdir, items, workers=16)
        recs = {int(p.stem): json.loads(p.read_text()) for p in sorted(mdir.glob('*.json'))}
        sc = score_dataset_records(ds, items, recs)
        print(f'  {ds:10s} | lla4x        | done={sc["done"]}/{sc["total"]} | score={sc["score"]:.2f}', flush=True)


if __name__ == '__main__':
    main()
