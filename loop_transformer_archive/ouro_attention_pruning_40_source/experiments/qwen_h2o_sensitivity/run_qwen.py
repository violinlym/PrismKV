"""Qwen2.5-1.5B Full/H2O evaluation on the frozen GSM8K and MATH500 prompts."""
import argparse
import hashlib
import json
import os
import random
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache, DynamicLayer
from transformers.models.qwen2 import modeling_qwen2

from h2o_cache import H2OCache

HERE = Path(__file__).resolve().parent
MANIFEST = HERE.parent / 'adaptive_a1_tau90_full' / 'manifest1819.json'
MODEL = Path('/home/manager/.cache/huggingface/hub/models--Qwen--Qwen2.5-1.5B/snapshots/8faed761d45a263340a0528343f099c05c9a4323')
METHODS = ('full', 'h2o40', 'h2o50')
SEED = 20261116


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument('--worker', type=int, default=0)
    p.add_argument('--workers', type=int, default=1)
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--model', type=Path, default=MODEL)
    args = p.parse_args()
    assert 0 <= args.worker < args.workers
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    random.seed(SEED)
    torch.backends.cuda.matmul.allow_tf32 = False
    model = AutoModelForCausalLM.from_pretrained(args.model, local_files_only=True,
             torch_dtype=torch.bfloat16, attn_implementation='eager').cuda().eval()
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    cfg = model.config
    L, H, Q = cfg.num_hidden_layers, cfg.num_key_value_heads, cfg.num_attention_heads
    assert (L, H, Q) == (28, 2, 12)
    docs = json.loads(MANIFEST.read_text())
    assert len(docs) == 1819
    output = HERE / 'results' / ('smoke' if args.smoke else 'formal')
    output.mkdir(parents=True, exist_ok=True)
    original = modeling_qwen2.eager_attention_forward
    source_hashes = {'manifest': sha(MANIFEST), 'runner': sha(Path(__file__)),
                     'h2o_cache': sha(HERE / 'h2o_cache.py'), 'model_config': sha(args.model / 'config.json')}
    order = list(range(len(docs)))
    random.Random(SEED).shuffle(order)
    if args.smoke: order = [0]
    for unit, index in enumerate(order):
        if unit % args.workers != args.worker: continue
        needed = [m for m in METHODS if not (output / f'{index:04d}_{m}.json').exists()]
        if not needed: continue
        doc = docs[index]
        ids = tok.encode(doc['context'], add_special_tokens=False)
        if not ids or len(ids) >= cfg.max_position_embeddings:
            raise ValueError(f'Qwen prompt exceeds context at item {index}')
        native = DynamicCache()
        native.layers = [DynamicLayer() for _ in range(L)]
        stats, calls = {}, [0]
        def observe(attn, query, key, value, mask, *a, **kw):
            out, weights = original(attn, query, key, value, mask, *a, **kw)
            layer = calls[0]
            assert layer == attn.layer_idx
            calls[0] += 1
            # Aggregate six query heads per native KV head, preserving the
            # same token ranking granularity used by Ouro's H2O cache.
            stats[layer] = weights.sum(0).sum(1).reshape(H, Q // H, len(ids)).mean(1).detach().clone()
            return out, weights
        try:
            modeling_qwen2.eager_attention_forward = observe
            logits = model(torch.tensor([ids], device='cuda'), past_key_values=native,
                           use_cache=True, logits_to_keep=1).logits
        finally:
            modeling_qwen2.eager_attention_forward = original
        assert calls[0] == L and all(x.get_seq_length() == len(ids) for x in native.layers)
        source = {'prompt_tokens': len(ids), 'kv': [], 'scores': []}
        for layer in range(L):
            kv = torch.stack([getattr(native.layers[layer], kind)[0] for kind in ('keys', 'values')])
            source['kv'].append(kv[:, None])
            source['scores'].append(stats[layer][None])
        for method in needed:
            keep = {'full': 1.0, 'h2o40': .6, 'h2o50': .5}[method]
            cache = H2OCache(source, {'layers': L, 'loops': 1, 'kv_heads': H, 'query_heads': Q},
                             'full' if method == 'full' else 'bound', None if method == 'full' else keep / 2)
            initial = cache.memory()
            if initial['payload_ratio'] > keep + 1e-12: raise AssertionError('Initial budget violated')
            generated, reason, current = [], 'length', logits
            eos = model.generation_config.eos_token_id
            eos = set(eos if isinstance(eos, list) else [eos])
            limit = 6 if args.smoke else doc['generation_kwargs']['max_gen_toks']
            try:
                modeling_qwen2.eager_attention_forward = lambda *a, **kw: cache.attention(original, *a, **kw)
                for step in range(limit):
                    token = int(current[0, -1].argmax())
                    generated.append(token)
                    if token in eos: reason = 'eos'; break
                    if any(stop in tok.decode(generated, skip_special_tokens=False)
                           for stop in doc['generation_kwargs']['until']):
                        reason = 'stop'; break
                    if step + 1 < limit:
                        current = model(torch.tensor([[token]], device='cuda'), past_key_values=cache,
                                        use_cache=True, logits_to_keep=1).logits
                        cache.finish()
            finally:
                modeling_qwen2.eager_attention_forward = original
            final = cache.memory()
            if final['payload_ratio'] > keep + 1e-12: raise AssertionError('Final budget violated')
            record = {'method': method, 'task': doc['task'], 'doc_id': doc['doc_id'],
                      'manifest_index': index, 'generated_ids': generated,
                      'text': tok.decode(generated, skip_special_tokens=True),
                      'stop_reason': reason, 'prompt_tokens': len(ids),
                      'initial': initial, 'final': final, 'source_hashes': source_hashes}
            path = output / f'{index:04d}_{method}.json'
            temp = path.with_suffix(f'.{os.getpid()}.tmp')
            temp.write_text(json.dumps(record, ensure_ascii=False))
            temp.replace(path)
            print(index, method, len(generated), flush=True)
            del cache
        del native, source, stats, logits
        torch.cuda.empty_cache()


if __name__ == '__main__': main()
