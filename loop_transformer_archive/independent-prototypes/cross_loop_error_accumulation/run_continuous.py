"""Teacher-forced continuous decode with permanently evicted KV."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import sys

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache, DynamicLayer

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent
MANIFEST = BASE.parent / 'ouro_attention_pruning_40_source/experiments/adaptive_a1_flashloop_budget_sweep/manifest2197.json'
sys.path.insert(0, str(BASE / 'full_baselines_v2'))
from native_cache import NativeCache

PAGE = 16
SINK = 4
SEED = 20261124
LAYERS = 24
LOOPS = 4

class EvictionCache(NativeCache):
    def __init__(self, native, keep):
        self.keep = keep
        super().__init__(native, 'full')

    def pack(self, x):
        return x.index_select(3, self.keep)

class PersistentEviction(EvictionCache):
    def retain(self, keep):
        indices = torch.searchsorted(self.keep, keep)
        assert bool((indices < len(self.keep)).all())
        assert torch.equal(self.keep[indices], keep)
        self.data = [layer.index_select(3, indices) for layer in self.data]
        self.keep = keep

    def finish(self):
        for layer in range(LAYERS):
            new = torch.stack([self.pending[r, layer] for r in range(LOOPS)], 1)
            self.data[layer] = torch.cat((self.data[layer], new), -2)
        self.pending.clear()
        self.keep = torch.cat((self.keep, self.keep.new_tensor([self.n])))
        self.n += 1

def pagescores(query, key):
    """Quest sign-aware bound over per-channel key extrema, FP32."""
    n, d = key.shape[-2:]
    keys = key[0].float()
    pad = (-n) % PAGE
    lo = torch.nn.functional.pad(keys, (0, 0, 0, pad), value=torch.inf)
    hi = torch.nn.functional.pad(keys, (0, 0, 0, pad), value=-torch.inf)
    lo = lo.reshape(keys.shape[0], -1, PAGE, d).amin(2)
    hi = hi.reshape(keys.shape[0], -1, PAGE, d).amax(2)
    q = query[0, :, 0].float().unsqueeze(1)
    score = torch.maximum(q * lo, q * hi).sum(-1)
    low = score.amin(-1, keepdim=True)
    high = score.amax(-1, keepdim=True)
    return ((score - low) / (high - low).clamp_min(1e-8)).mean(0)

def choose(scores, n, available=None):
    """Protect sink and recent slots, then take highest scoring pages."""
    budget = n // 2
    recent = math.ceil(0.20 * n)
    protected = set(range(min(SINK, n))) | set(range(n - recent, n))
    available = set(range(n)) if available is None else available
    assert len(protected) <= budget and protected <= available
    keep = set(protected)
    for p in torch.argsort(scores, descending=True, stable=True).tolist():
        candidates = [i for i in range(p * PAGE, min((p + 1) * PAGE, n)) if i not in keep and i in available]
        keep.update(candidates[:budget-len(keep)])
        if len(keep) == budget:
            break
    assert len(keep) == budget and protected <= keep
    return torch.tensor(sorted(keep), device=scores.device), recent

def new_cache():
    cache = DynamicCache()
    cache.layers = [DynamicLayer() for _ in range(LAYERS * LOOPS)]
    return cache

def snapshot(cache):
    """Borrow immutable tensor references; native update replaces tensors."""
    result = new_cache()
    for src, dst in zip(cache.layers, result.layers, strict=True):
        dst.keys, dst.values = src.keys, src.values
        dst.is_initialized = True
    return result

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--worker', type=int, default=0)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    assert 0 <= args.worker < args.workers
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    model = AutoModelForCausalLM.from_pretrained(BASE/'model', trust_remote_code=True,
        local_files_only=True, torch_dtype=torch.bfloat16, attn_implementation='eager').cuda().eval()
    tokenizer = AutoTokenizer.from_pretrained(BASE/'model', trust_remote_code=True, local_files_only=True)
    module = sys.modules[type(model).__module__]
    eager = module.eager_attention_forward
    hidden = []
    def capture(_module, _inputs, output):
        hidden.append(output[0, -1].float().clone())
    hook = model.model.layers[-1].register_forward_hook(capture)
    docs = json.loads(MANIFEST.read_text())
    selected = random.Random(SEED).sample([i for i,d in enumerate(docs) if d['task']=='gsm8k'], 32)
    out = ROOT/'results'/('continuous_all_steps_smoke' if args.smoke else 'continuous_all_steps')
    out.mkdir(parents=True, exist_ok=True)
    eos = model.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, list) else [eos])

    def forward(ids, cache, pos=None):
        hidden.clear()
        kwargs = {} if pos is None else dict(cache_position=pos, position_ids=pos[None],
                                             attention_mask={'full_attention':None})
        logits = model(ids, past_key_values=cache, use_cache=True, exit_at_step=3,
                       use_weighted_exit=False, logits_to_keep=1, **kwargs).logits
        assert len(hidden) == LOOPS
        return logits, torch.stack(hidden)

    try:
        with torch.inference_mode():
            for order, index in enumerate(selected[:1] if args.smoke else selected):
                if order % args.workers != args.worker:
                    continue
                dest = out/f'{index:04d}.json'
                if dest.exists():
                    continue
                doc = docs[index]
                ids = doc['context_ids']
                assert ids == tokenizer.encode(doc['context'], add_special_tokens=False)
                native = new_cache()
                logits, _ = forward(torch.tensor([ids], device='cuda'), native)
                records, generated = [], []
                eviction = fts = None
                for step in range(6 if args.smoke else 32):
                    token = int(logits[0, -1].argmax())
                    if token in eos:
                        break
                    generated.append(token)
                    if any(stop in tokenizer.decode(generated, skip_special_tokens=False)
                           for stop in doc['generation_kwargs']['until']):
                        break
                    n = native.get_seq_length()
                    current = torch.tensor([[token]], device='cuda')
                    pos = torch.tensor([n], device='cuda')
                    history = snapshot(native) if eviction is None else None
                    scores = []
                    def observe(m, q, k, v, mask, *a, **kw):
                        assert k.shape[-2] == n + 1
                        scores.append(pagescores(q, k[..., :n, :]))
                        return eager(m, q, k, v, mask, *a, **kw)
                    module.eager_attention_forward = observe
                    try:
                        logits, full = forward(current, native, pos)
                    finally:
                        module.eager_attention_forward = eager
                    assert len(scores) == LOOPS * LAYERS
                    available = None if eviction is None else set(eviction.keep.tolist())
                    keep, recent = choose(torch.stack(scores).mean(0), n, available)
                    if eviction is None:
                        eviction = PersistentEviction(history, keep)
                        fts = NativeCache(history, 'fts')
                        bytes_per_token = sum(t.numel()*t.element_size() for layer in history.layers
                                              for t in (layer.keys, layer.values)) // n
                        del history
                    else:
                        eviction.retain(keep)
                    assert eviction.n == fts.n == n
                    full_bytes = bytes_per_token * n
                    row = dict(step=step, token=token, position=n, full_bytes=full_bytes,
                               kept_indices=keep.tolist(), recent_tokens=recent)
                    full_logits = logits[0, -1].float()
                    full_logp = F.log_softmax(full_logits, dim=-1)
                    for method, cache in (('quest_eviction', eviction), ('fts', fts)):
                        payload = cache.nbytes()
                        expected = full_bytes // 2 if method == 'fts' else bytes_per_token * (n // 2)
                        assert payload == expected
                        branch_logits, compressed = forward(current, cache, pos)
                        error = (compressed-full).norm(dim=-1) / (full.norm(dim=-1)+1e-8)
                        if method == 'fts':
                            assert error[0].item() <= 1e-6, error.tolist()
                        assert bool(torch.isfinite(error).all())
                        branch = branch_logits[0, -1].float()
                        branch_logp = F.log_softmax(branch, dim=-1)
                        kl = F.kl_div(branch_logp, full_logp, reduction='sum', log_target=True)
                        assert bool(torch.isfinite(kl)) and float(kl) >= -1e-6
                        row[method] = dict(payload_bytes=payload, error=error.tolist(),
                                           kl=float(kl.clamp_min(0)),
                                           top1_matches_full=bool(branch.argmax() == full_logits.argmax()))
                        cache.finish()
                    records.append(row)
                assert records
                if not args.smoke:
                    prior = json.loads((ROOT/'results/formal'/dest.name).read_text())
                    assert generated == prior['generated_ids']
                    assert [r['position'] for r in records if r['position'] % 2 == 0] == [r['position'] for r in prior['records']]
                tmp = dest.with_suffix('.tmp')
                tmp.write_text(json.dumps(dict(index=index, doc_id=doc['doc_id'],
                    prompt_tokens=len(ids), generated_ids=generated, records=records,
                    manifest_sha256=hashlib.sha256(MANIFEST.read_bytes()).hexdigest())))
                tmp.replace(dest)
                print(index, len(records), flush=True)
    finally:
        hook.remove()
        module.eager_attention_forward = eager

if __name__ == '__main__':
    main()
