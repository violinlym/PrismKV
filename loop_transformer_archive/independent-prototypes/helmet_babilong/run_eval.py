"""Accuracy-only, resumable full RULER evaluation for Ouro Anchor Route."""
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

P = Path(__file__).resolve().parent
BASE = P.parent
sys.path.insert(0, str(BASE / 'long_context_append'))
sys.path.insert(0, str(BASE / 'full_baselines_v2'))
from execution import HostCache, ChunkedPrefill, make_resident, move_sparse_to_gpu
from native_cache import ExactFTSCache

F = 24 * 4 * 2 * 16 * 128 * 2


class HostFTS(ExactFTSCache):
    def update(self, k, v, layer_idx, cache_kwargs=None):
        device = k.device
        a, b = super().update(k.to(getattr(self, 'storage_device', 'cpu')),
                              v.to(getattr(self, 'storage_device', 'cpu')),
                              layer_idx, cache_kwargs)
        return a.to(device), b.to(device)


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as inp:
        for block in iter(lambda: inp.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--method', choices=('full', 'fts_exact', 'anchor50', 'anchor75'), required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--selection-file', type=Path)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.manual_seed(20261115)
    torch.backends.cuda.matmul.allow_tf32 = False

    source = BASE / ('anchor_route50_fast' if args.method == 'anchor50'
                     else 'anchor_route75_fast')
    if args.method.startswith('anchor'):
        sys.path.insert(0, str(source))
        from sparse_cache import SparseCache
    else:
        SparseCache = None
    hashes = {str(path): digest(path) for path in [
        Path(__file__).resolve(), BASE / 'long_context_append/execution.py',
        args.manifest, BASE / 'full_baselines_v2/native_cache.py',
    ]}
    if args.selection_file:
        hashes[str(args.selection_file)] = digest(args.selection_file)
    if args.method.startswith('anchor'):
        for name in ('base_cache.py', 'sparse_cache.py', 'route_gain.py', 'fast_route_gain.py', 'libroute_gain.so'):
            hashes[str(source / name)] = digest(source / name)

    model = AutoModelForCausalLM.from_pretrained(
        BASE / 'model', trust_remote_code=True, local_files_only=True,
        torch_dtype=torch.bfloat16, attn_implementation='eager').cuda().eval()
    tok = AutoTokenizer.from_pretrained(BASE / 'model', trust_remote_code=True,
                                        local_files_only=True)
    module = sys.modules[type(model).__module__]
    original = module.eager_attention_forward
    docs = json.loads(args.manifest.read_text())
    indices = list(range(len(docs)))
    random.Random(20261115).shuffle(indices)
    if args.selection_file:
        selection = json.loads(args.selection_file.read_text())
        band = '16k' if docs[0]['length_band'] == 16384 else '32k'
        selected = selection['bands'][band]
        assert selected['manifest_sha256'] == hashes[str(args.manifest)]
        allowed = set(selected['indices'])
        assert len(allowed) == 130
        indices = [i for i in indices if i in allowed]
    if args.smoke:
        indices = [min(indices, key=lambda i: len(docs[i]['context_ids']))]

    def forward(ids, cache):
        return model(torch.tensor([ids], device='cuda'), past_key_values=cache,
                     use_cache=True, exit_at_step=3, use_weighted_exit=False,
                     logits_to_keep=1).logits

    for i in indices:
        dest = args.output / f'{i:04d}_{args.method}.json'
        if dest.exists():
            continue
        lease = dest.with_suffix('.lock').open('a')
        try:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            lease.close()
            continue
        if dest.exists():
            lease.close()
            continue
        try:
            doc = docs[i]
            ids = doc['context_ids']
            assert ids == tok.encode(doc['context'], add_special_tokens=False)
            assert len(ids) + doc['generation_kwargs']['max_gen_toks'] <= model.config.max_position_embeddings
            started = time.time()
            torch.cuda.reset_peak_memory_stats()
            native = HostCache()
            prefill = ChunkedPrefill(original, 128, observe=args.method.startswith('anchor'))
            module.eager_attention_forward = prefill
            logits = forward(ids, native)
            prefill_seconds = time.time() - started
            module.eager_attention_forward = original
            if args.method == 'full':
                cache = native
            elif args.method == 'fts_exact':
                cache = HostFTS(native)
            else:
                cache = move_sparse_to_gpu(SparseCache(native, model, {}, prefill.stats,
                                                      {}, args.method))
            del native, prefill
            torch.cuda.empty_cache()
            if args.method in ('full', 'fts_exact'):
                cache = make_resident(cache)
            initial_payload = cache.nbytes()
            initial_meta = cache.metadata_bytes() if hasattr(cache, 'metadata_bytes') else 0
            if args.method.startswith('anchor'):
                module.eager_attention_forward = lambda *a, **kw: cache.attention(original, *a, **kw)

            generated = []
            reason = 'length'
            eos = model.generation_config.eos_token_id
            eos = eos if isinstance(eos, list) else [eos]
            limit = min(3, doc['generation_kwargs']['max_gen_toks']) if args.smoke else doc['generation_kwargs']['max_gen_toks']
            for step in range(limit):
                token = int(logits[0, -1].argmax())
                generated.append(token)
                if token in eos:
                    reason = 'eos'
                    break
                text = tok.decode(generated, skip_special_tokens=False)
                if any(stop in text for stop in doc['generation_kwargs']['until']):
                    reason = 'stop'
                    break
                if step + 1 < limit:
                    logits = forward([token], cache)
                    if args.method != 'full':
                        cache.finish()

            n = cache.get_seq_length()
            payload = cache.nbytes()
            meta = cache.metadata_bytes() if hasattr(cache, 'metadata_bytes') else 0
            ratio = {'anchor50': 2, 'anchor75': 4}.get(args.method)
            if ratio:
                assert initial_payload + initial_meta <= F * len(ids) // ratio
                assert payload + meta <= F * n // ratio
            if args.method == 'anchor50':
                assert all(bool(((mask & 8) != 0).all()) for mask in cache.mask)
            result = dict(method=args.method, manifest_index=i, task=doc['task'],
                          subtask=doc['subtask'], doc_id=doc['doc_id'],
                          length_band=doc['length_band'], answers=doc['answers'],
                          text=tok.decode(generated, skip_special_tokens=True),
                          generated_ids=generated, prompt_tokens=len(ids),
                          cache_tokens=n, stop_reason=reason,
                          prefill_seconds=prefill_seconds, seconds=time.time()-started,
                          initial_cache_bytes=initial_payload, initial_metadata=initial_meta,
                          initial_full_bytes=F*len(ids), final_cache_bytes=payload,
                          final_metadata=meta, final_full_bytes=F*n,
                          context_coverage=1.0,
                          allocation_audit=getattr(cache, 'audit', None),
                          peak_gpu_allocated=torch.cuda.max_memory_allocated(),
                          execution='BF16, eager, identical 128-query chunked prefill; accuracy only',
                          manifest_sha256=hashes[str(args.manifest)], source_hashes=hashes)
            tmp = dest.with_suffix('.tmp')
            tmp.write_text(json.dumps(result, ensure_ascii=False))
            tmp.replace(dest)
            print(i, args.method, doc['length_band'], len(ids), len(generated),
                  round(result['seconds'], 2), flush=True)
            module.eager_attention_forward = original
            del cache
            torch.cuda.empty_cache()
        finally:
            module.eager_attention_forward = original
            lease.close()


if __name__ == '__main__':
    main()
