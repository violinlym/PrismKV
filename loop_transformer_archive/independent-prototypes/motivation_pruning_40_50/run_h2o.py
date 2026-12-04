"""Ouro H2O bound-token pruning at exact growing KV-payload budgets."""
import argparse
import fcntl
import hashlib
import json
import random
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache, DynamicLayer

from h2o_cache import H2OCache

P = Path(__file__).resolve().parent
F = 24 * 4 * 2 * 16 * 128 * 2


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--compression', type=int, choices=(40, 50), required=True)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--worker', type=int, default=0)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--queue', action='store_true')
    args = parser.parse_args()
    keep = (100 - args.compression) / 100
    torch.set_num_threads(2)
    torch.manual_seed(20261114)
    torch.backends.cuda.matmul.allow_tf32 = False
    tokenizer = AutoTokenizer.from_pretrained(P / 'model', trust_remote_code=True, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        P / 'model', trust_remote_code=True, local_files_only=True,
        torch_dtype=torch.bfloat16, attn_implementation='eager',
    ).cuda().eval()
    module = sys.modules[type(model).__module__]
    original = module.eager_attention_forward
    docs = json.loads((P / 'manifest.json').read_text())
    order = [0] if args.smoke else list(range(len(docs)))
    random.Random(20261116).shuffle(order)

    def forward(ids, cache):
        return model(torch.tensor([ids], device='cuda'), past_key_values=cache,
                     use_cache=True, exit_at_step=3, use_weighted_exit=False,
                     logits_to_keep=1).logits

    for unit, index in enumerate(order):
        if not args.queue and unit % args.workers != args.worker:
            continue
        label = f'h2o_bound_c{args.compression}'
        folder = 'smoke' if args.smoke else 'full'
        dest = P / 'results' / folder / f'{index:04d}_{label}.json'
        if dest.exists():
            continue
        lock = dest.with_suffix('.lock').open('a')
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            lock.close()
            continue
        if dest.exists():
            lock.close()
            continue
        doc = docs[index]
        ids = doc['context_ids']
        assert ids == tokenizer.encode(doc['context'], add_special_tokens=False)
        start = time.time()
        torch.cuda.reset_peak_memory_stats()
        stats = {}
        calls = [0]

        def observe(attn, q, k, v, mask, *extra, **kwargs):
            out, weights = original(attn, q, k, v, mask, *extra, **kwargs)
            loop, layer = divmod(calls[0], 24)
            stats[loop, layer] = weights.sum(0).sum(1).detach().clone()
            calls[0] += 1
            return out, weights

        module.eager_attention_forward = observe
        native = DynamicCache()
        native.layers = [DynamicLayer() for _ in range(96)]
        logits = forward(ids, native)
        module.eager_attention_forward = original
        assert calls[0] == 96
        source = {'prompt_tokens': len(ids), 'kv': [], 'scores': []}
        for layer in range(24):
            source['kv'].append(torch.stack([
                torch.stack([getattr(native.layers[loop * 24 + layer], kind)[0]
                             for loop in range(4)])
                for kind in ('keys', 'values')
            ]))
            source['scores'].append(torch.stack([stats[loop, layer] for loop in range(4)]))
        cache = H2OCache(source, {'layers': 24, 'loops': 4,
                                  'kv_heads': 16, 'query_heads': 16},
                         'bound', keep / 2)
        del native, source
        stats.clear()
        initial = cache.memory()
        assert initial['payload_ratio'] <= keep + 1e-12
        module.eager_attention_forward = lambda *a, **kw: cache.attention(original, *a, **kw)
        generated = []
        limit = 6 if args.smoke else doc['generation_kwargs']['max_gen_toks']
        reason = 'length'
        eos = model.generation_config.eos_token_id
        eos = eos if isinstance(eos, list) else [eos]
        max_payload_ratio = initial['payload_ratio']
        for step in range(limit):
            token = int(logits[0, -1].argmax())
            generated.append(token)
            if token in eos:
                reason = 'eos'
                break
            text = tokenizer.decode(generated, skip_special_tokens=False)
            if any(stop in text for stop in doc['generation_kwargs']['until']):
                reason = 'stop'
                break
            if step + 1 < limit:
                logits = forward([token], cache)
                cache.finish()
                budget_ratio = sum(__import__('h2o_cache').budget_at(cache.n, keep / 2)) / cache.n
                assert budget_ratio <= keep + 1e-12
                max_payload_ratio = max(max_payload_ratio, budget_ratio)
        final = cache.memory()
        assert final['payload_ratio'] <= keep + 1e-12
        assert final['full_payload_bytes'] == F * cache.n
        result = {
            'method': label, 'task': doc['task'], 'doc_id': doc['doc_id'],
            'manifest_index': index, 'gold': doc.get('gold'),
            'generated_ids': generated,
            'text': tokenizer.decode(generated, skip_special_tokens=True),
            'stop_reason': reason, 'seconds': time.time() - start,
            'prompt_tokens': len(ids),
            'initial_cache_bytes': initial['payload_bytes'],
            'initial_full_bytes': initial['full_payload_bytes'],
            'final_cache_bytes': final['payload_bytes'],
            'final_full_bytes': final['full_payload_bytes'],
            'initial_metadata': initial['auxiliary_bytes'],
            'final_metadata': final['auxiliary_bytes'],
            'max_decode_payload_ratio': max_payload_ratio,
            'initial_coverage': cache.coverage() if cache.steps == 0 else None,
            'final_coverage': cache.coverage(),
            'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
            'compression_fraction': args.compression / 100,
            'source_hashes': {name: sha(P / name) for name in
                              ('run_h2o.py', 'h2o_cache.py', 'manifest.json')},
        }
        tmp = dest.with_suffix('.tmp')
        tmp.write_text(json.dumps(result, ensure_ascii=False))
        tmp.replace(dest)
        print(index, label, len(generated), round(result['seconds'], 2), flush=True)
        module.eager_attention_forward = original
        del cache
        torch.cuda.empty_cache()
        lock.close()


if __name__ == '__main__':
    main()
