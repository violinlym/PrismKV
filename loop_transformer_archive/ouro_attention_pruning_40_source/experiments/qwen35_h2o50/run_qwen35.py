"""Pinned Qwen3.5-2B Full KV versus H2O 50% attention-KV payload."""
import argparse
import hashlib
import json
import os
import random
from pathlib import Path

import torch
from transformers import AutoTokenizer
from transformers.cache_utils import DynamicCache
from transformers.models.qwen3_5 import modeling_qwen3_5
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForConditionalGeneration

from hybrid_h2o import apply_h2o, attention_indices, payload, linear_state_bytes

HERE = Path(__file__).resolve().parent
MANIFEST = HERE.parent / 'adaptive_a1_tau90_full' / 'manifest1819.json'
MODEL = Path('/home/manager/.cache/huggingface/hub/models--Qwen--Qwen3.5-2B/snapshots/15852e8c16360a2fea060d615a32b45270f8a8fc')
SEED = 20261117
METHODS = ('full', 'h2o50')


def digest(path): return hashlib.sha256(path.read_bytes()).hexdigest()


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument('--worker', type=int, default=0)
    p.add_argument('--workers', type=int, default=1)
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--model', type=Path, default=MODEL)
    a = p.parse_args()
    assert 0 <= a.worker < a.workers
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    random.seed(SEED)
    torch.backends.cuda.matmul.allow_tf32 = False
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        a.model, local_files_only=True, torch_dtype=torch.bfloat16,
        attn_implementation='eager').cuda().eval()
    tok = AutoTokenizer.from_pretrained(a.model, local_files_only=True)
    indices = attention_indices(model.config)
    assert indices == [3, 7, 11, 15, 19, 23]
    text_cfg = model.config.get_text_config(decoder=True)
    H, G = text_cfg.num_key_value_heads, text_cfg.num_attention_heads // text_cfg.num_key_value_heads
    docs = json.loads(MANIFEST.read_text())
    assert len(docs) == 1819
    out = HERE / 'results' / ('smoke' if a.smoke else 'formal')
    out.mkdir(parents=True, exist_ok=True)
    hashes = {n: digest(HERE / n) for n in ('run_qwen35.py', 'hybrid_h2o.py')}
    hashes['manifest1819.json'] = digest(MANIFEST)
    hashes['model_config'] = digest(a.model / 'config.json')
    original = modeling_qwen3_5.eager_attention_forward
    order = list(range(len(docs)))
    random.Random(SEED).shuffle(order)
    if a.smoke: order = [0]
    for unit, index in enumerate(order):
        if unit % a.workers != a.worker: continue
        doc = docs[index]
        ids = tok.encode(doc['context'], add_special_tokens=False)
        if not ids or len(ids) >= text_cfg.max_position_embeddings:
            raise ValueError(f'Prompt length invalid: {index}')
        for method in METHODS:
            dest = out / f'{index:04d}_{method}.json'
            if dest.exists(): continue
            cache = DynamicCache(config=model.config)
            stats = {}
            if method == 'h2o50':
                def prefill_observe(module, query, key, value, mask, *args, **kwargs):
                    output, weights = original(module, query, key, value, mask, *args, **kwargs)
                    layer = module.layer_idx
                    assert layer in indices
                    stats[layer] = weights.sum(0).sum(1).reshape(H, G, len(ids)).mean(1).detach().clone()
                    return output, weights
                modeling_qwen3_5.eager_attention_forward = prefill_observe
            try:
                logits = model(torch.tensor([ids], device='cuda'), past_key_values=cache,
                               use_cache=True, logits_to_keep=1).logits
            finally:
                modeling_qwen3_5.eager_attention_forward = original
            assert cache.get_seq_length() == len(ids)
            if method == 'h2o50':
                assert set(stats) == set(indices)
                apply_h2o(cache, stats, model.config)
            first_payload = payload(cache, indices, len(ids))
            first_linear = linear_state_bytes(cache, indices)
            assert first_payload[2] <= (1 if method == 'full' else .5) + 1e-12
            if method == 'h2o50':
                def decode_attention(module, query, key, value, mask, *args, **kwargs):
                    return cache.layers[module.layer_idx].observe(
                        original, module, query, key, value, mask, *args, **kwargs)
                modeling_qwen3_5.eager_attention_forward = decode_attention
            generated, reason, current = [], 'length', logits
            eos = model.generation_config.eos_token_id
            eos = set(eos if isinstance(eos, list) else [eos])
            limit = 6 if a.smoke else doc['generation_kwargs']['max_gen_toks']
            try:
                for step in range(limit):
                    token = int(current[0, -1].argmax())
                    generated.append(token)
                    if token in eos: reason = 'eos'; break
                    if any(stop in tok.decode(generated, skip_special_tokens=False)
                           for stop in doc['generation_kwargs']['until']):
                        reason = 'stop'; break
                    if step + 1 < limit:
                        current = model(torch.tensor([[token]], device='cuda'),
                                        past_key_values=cache, use_cache=True,
                                        logits_to_keep=1).logits
                        if method == 'h2o50':
                            for layer in indices: cache.layers[layer].finish()
                            assert cache.get_seq_length() == len(ids) + step + 1
            finally:
                modeling_qwen3_5.eager_attention_forward = original
            final_payload = payload(cache, indices, cache.get_seq_length())
            final_linear = linear_state_bytes(cache, indices)
            assert final_payload[2] <= (1 if method == 'full' else .5) + 1e-12
            record = dict(method=method, task=doc['task'], doc_id=doc['doc_id'],
                          manifest_index=index, generated_ids=generated,
                          text=tok.decode(generated, skip_special_tokens=True),
                          stop_reason=reason, prompt_tokens=len(ids),
                          initial_attention_kv_bytes=first_payload[0],
                          initial_full_attention_kv_bytes=first_payload[1],
                          final_attention_kv_bytes=final_payload[0],
                          final_full_attention_kv_bytes=final_payload[1],
                          final_attention_kv_fraction=final_payload[2],
                          initial_linear_state_bytes=first_linear,
                          final_linear_state_bytes=final_linear,
                          initial_total_cache_fraction=(first_payload[0] + first_linear) / (first_payload[1] + first_linear),
                          final_total_cache_fraction=(final_payload[0] + final_linear) / (final_payload[1] + final_linear),
                          source_hashes=hashes)
            temp = dest.with_suffix(f'.{os.getpid()}.tmp')
            temp.write_text(json.dumps(record, ensure_ascii=False))
            temp.replace(dest)
            print(index, method, len(generated), flush=True)
            del cache, stats, logits
            torch.cuda.empty_cache()


if __name__ == '__main__': main()
