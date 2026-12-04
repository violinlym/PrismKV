"""Frozen 13×10 RULER pilot for adaptive A1 at 50% and 75% compression."""
import argparse
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from adaptive_cache import AdaptiveCache, AdaptiveCache50, F

HERE = Path(__file__).resolve().parent
BASE = Path('/home/manager/A_liyanmin/Project/Loop transformer/independent-prototypes')
RULER = BASE / 'ruler'
REFERENCE = RULER / 'anchor_route_eval'
sys.path.insert(0, str(BASE / 'long_context_append'))
from execution import HostCache, ChunkedPrefill, move_sparse_to_gpu

METHODS = {'adaptive95_50': (AdaptiveCache50, 2),
           'adaptive95_75': (AdaptiveCache, 4)}
MANIFESTS = {'16k': RULER / 'full16k/manifest_full16k.json',
             '32k': RULER / 'full32k/manifest_full32k.json'}


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--band', choices=('16k', '32k', 'both'), default='both')
    parser.add_argument('--method', choices=('both', *METHODS), default='both')
    parser.add_argument('--worker', type=int, default=0)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    if not 0 <= args.worker < args.workers:
        parser.error('Invalid worker partition')
    torch.set_num_threads(2)
    torch.manual_seed(20261115)
    torch.backends.cuda.matmul.allow_tf32 = False
    model = AutoModelForCausalLM.from_pretrained(
        BASE / 'model', trust_remote_code=True, local_files_only=True,
        torch_dtype=torch.bfloat16, attn_implementation='eager').cuda().eval()
    tokenizer = AutoTokenizer.from_pretrained(
        BASE / 'model', trust_remote_code=True, local_files_only=True)
    module = sys.modules[type(model).__module__]
    original = module.eager_attention_forward
    selection = json.loads((REFERENCE / 'SELECTION_130.json').read_text())['bands']
    methods = list(METHODS) if args.method == 'both' else [args.method]
    bands = list(MANIFESTS) if args.band == 'both' else [args.band]
    common_hashes = {name: sha(HERE / name) for name in (
        'run_ruler.py', 'adaptive_cache.py', 'base_cache.py', 'sparse_cache.py',
        'route_gain.py', 'fast_route_gain.py', 'route_gain.cpp', 'libroute_gain.so')}
    common_hashes['execution.py'] = sha(BASE / 'long_context_append/execution.py')
    common_hashes['selection'] = sha(REFERENCE / 'SELECTION_130.json')

    def forward(token_ids, cache):
        return model(torch.tensor([token_ids], device='cuda'), past_key_values=cache,
                     use_cache=True, exit_at_step=3, use_weighted_exit=False,
                     logits_to_keep=1).logits

    for band in bands:
        manifest = MANIFESTS[band]
        manifest_hash = sha(manifest)
        if selection[band]['manifest_sha256'] != manifest_hash:
            raise ValueError(f'Frozen RULER manifest changed: {band}')
        docs = json.loads(manifest.read_text())
        if len(docs) != 1300:
            raise ValueError(f'Expected 1300 upstream items at {band}')
        indices = selection[band]['indices']
        if len(indices) != 130 or len(set(indices)) != 130:
            raise ValueError('Invalid RULER pilot selection')
        indices = list(indices)
        random.Random(20261115).shuffle(indices)
        if args.smoke:
            indices = [min(indices, key=lambda i: len(docs[i]['context_ids']))]
        output = HERE / 'results' / ('smoke_' + band if args.smoke else band)
        output.mkdir(parents=True, exist_ok=True)
        for i in indices:
            if i % args.workers != args.worker:
                continue
            pending = [m for m in methods if not (output / f'{i:04d}_{m}.json').exists()]
            if not pending:
                continue
            doc = docs[i]
            ids = doc['context_ids']
            if ids != tokenizer.encode(doc['context'], add_special_tokens=False):
                raise ValueError(f'Tokenizer mismatch: {band} {i}')
            if len(ids) + doc['generation_kwargs']['max_gen_toks'] > doc['length_band']:
                raise ValueError(f'Prompt exceeds RULER length: {band} {i}')
            started = time.time()
            native = HostCache()
            prefill = ChunkedPrefill(original, 128, observe=True)
            try:
                module.eager_attention_forward = prefill
                logits = forward(ids, native)
            finally:
                module.eager_attention_forward = original
            prefill_seconds = time.time() - started
            if prefill.calls != 96 or native.get_seq_length() != len(ids):
                raise AssertionError('Incomplete Full KV prefill')
            for r in range(4):
                for layer in range(24):
                    stats = prefill.stats[r, layer]
                    stats['coverage_mass'] = stats['mass'].float().sum(0) / (16 * len(ids) * 4)
            for method in pending:
                klass, denominator = METHODS[method]
                method_started = time.time()
                torch.cuda.reset_peak_memory_stats()
                cache = klass(native, model, {}, dict(prefill.stats), {}, method)
                cache = move_sparse_to_gpu(cache)
                cache._coverage_cumulative = [x.cuda() for x in cache._coverage_cumulative]
                initial_payload = cache.nbytes()
                initial_meta = cache.metadata_bytes()
                initial_roots = cache.distribution()['roots_by_layer']
                if initial_payload > F * len(ids) // denominator:
                    raise AssertionError('Prefill KV payload exceeds budget')
                if min(cache.coverage_initial) < .95 - 1e-6:
                    raise AssertionError('Prefill historical attention coverage below 95%')
                generated = []
                reason = 'length'
                eos = model.generation_config.eos_token_id
                eos = set(eos if isinstance(eos, list) else [eos])
                limit = min(3, doc['generation_kwargs']['max_gen_toks']) if args.smoke else doc['generation_kwargs']['max_gen_toks']
                current = logits
                try:
                    module.eager_attention_forward = lambda *a, **kw: cache.attention(original, *a, **kw)
                    for step in range(limit):
                        token = int(current[0, -1].argmax())
                        generated.append(token)
                        if token in eos:
                            reason = 'eos'
                            break
                        text = tokenizer.decode(generated, skip_special_tokens=False)
                        if any(stop in text for stop in doc['generation_kwargs']['until']):
                            reason = 'stop'
                            break
                        if step + 1 < limit:
                            current = forward([token], cache)
                            cache.finish()
                finally:
                    module.eager_attention_forward = original
                final_payload = cache.nbytes()
                final_meta = cache.metadata_bytes()
                n = cache.get_seq_length()
                if final_payload > F * n // denominator:
                    raise AssertionError('Final KV payload exceeds budget')
                record = dict(
                    method=method, manifest_index=i, task=doc['task'],
                    subtask=doc['subtask'], doc_id=doc['doc_id'],
                    length_band=doc['length_band'], answers=doc['answers'],
                    text=tokenizer.decode(generated, skip_special_tokens=True),
                    generated_ids=generated, prompt_tokens=len(ids), cache_tokens=n,
                    stop_reason=reason, prefill_seconds=prefill_seconds,
                    seconds=time.time()-method_started,
                    initial_cache_bytes=initial_payload, initial_metadata=initial_meta,
                    initial_full_bytes=F*len(ids), final_cache_bytes=final_payload,
                    final_metadata=final_meta, final_full_bytes=F*n,
                    initial_roots_by_layer=initial_roots,
                    final_roots_by_layer=cache.distribution()['roots_by_layer'],
                    initial_attention_mass_coverage_by_layer=cache.coverage_initial,
                    coverage_violation_layer_steps=cache.coverage_violations,
                    root_resurrections=cache.root_resurrections,
                    context_coverage=cache.coverage(),
                    peak_gpu_allocated=torch.cuda.max_memory_allocated(),
                    execution='BF16 eager, 128-query chunked prefill, C++ exact route-gain allocator',
                    manifest_sha256=manifest_hash,
                    source_hashes=common_hashes)
                dest = output / f'{i:04d}_{method}.json'
                temp = dest.with_suffix(f'.{os.getpid()}.tmp')
                temp.write_text(json.dumps(record, ensure_ascii=False))
                temp.replace(dest)
                print(band, i, method, len(generated), round(record['seconds'], 2), flush=True)
                del cache, current
                torch.cuda.empty_cache()
            del native, prefill, logits
            torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
