"""Evaluate the upstream packed FlashLoop engine on the frozen math manifests."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import subprocess
import time

import torch
from transformers import AutoTokenizer
from flashloop import FlashLoopConfig, FlashLoopEngine

ROOT = Path(__file__).resolve().parent
EXPERIMENTS = ROOT.parents[1] / 'ouro_attention_pruning_40_source/experiments'
MANIFEST = EXPERIMENTS / 'anchor_route50_payload_full/manifest2197.json'
TASKS = ('gsm8k', 'math500')

def tensor_bytes(t):
    return t.numel() * t.element_size()

def measure(state, dense_per_token):
    payload = 0
    reserved = 0
    for layer in state.cache.layers:
        payload += sum(tensor_bytes(stream.payload) for stream in
                       (*layer._packed_keys, *layer._packed_values) if stream is not None)
        payload += sum(tensor_bytes(tensor) for tensor in
                       (*layer._tail_keys, *layer._tail_values,
                        *layer._absolute_keys, *layer._absolute_values) if tensor is not None)
        reserved += sum(tensor_bytes(tensor[:, :, layer.tail_tokens:, :])
                        for tensor in (*layer._tail_keys, *layer._tail_values))
    total = state.cache.storage_bytes
    assert 0 < payload <= total
    return dict(payload_bytes=payload-reserved, reserved_payload_bytes=reserved,
                metadata_bytes=total-payload, total_bytes=total,
                full_bytes=dense_per_token * state.next_position)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--worker', type=int, default=0)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    model = ROOT.parent / 'model'
    engine = FlashLoopEngine.from_pretrained(str(model), config=FlashLoopConfig(kv_reader_backend='triton_row'))
    tokenizer = AutoTokenizer.from_pretrained(model, trust_remote_code=True, local_files_only=True)
    cfg = engine.model.config
    dense_per_token = cfg.total_ut_steps * cfg.num_hidden_layers * 2 * cfg.num_key_value_heads * cfg.head_dim * 2
    eos = engine.model.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, list) else [eos])
    docs = json.loads(MANIFEST.read_text())
    indices = [i for i, doc in enumerate(docs) if doc['task'] in TASKS]
    if args.smoke:
        indices = [next(i for i in indices if docs[i]['task'] == task) for task in TASKS]
    else:
        random.Random(20261119).shuffle(indices)
    out = ROOT / 'results' / ('smoke' if args.smoke else 'formal')
    out.mkdir(parents=True, exist_ok=True)
    commit = subprocess.check_output(['git','rev-parse','HEAD'], cwd=ROOT/'upstream',text=True).strip()
    manifest_hash = hashlib.sha256(MANIFEST.read_bytes()).hexdigest()
    with torch.inference_mode():
        for i in indices:
            if i % args.workers != args.worker:
                continue
            dest = out / f'{i:04d}.json'
            if dest.exists():
                continue
            doc = docs[i]
            ids = doc['context_ids']
            assert ids == tokenizer.encode(doc['context'], add_special_tokens=False)
            start = time.monotonic()
            engine.reset()
            logits = engine.prefill(torch.tensor([ids], device='cuda')).logits
            trace = [measure(engine.state, dense_per_token)]
            generated = []
            limit = min(8, doc['generation_kwargs']['max_gen_toks']) if args.smoke else doc['generation_kwargs']['max_gen_toks']
            for step in range(limit):
                next_token = logits.argmax(dim=-1, keepdim=True)
                token = int(next_token.item())
                generated.append(token)
                if token in eos:
                    break
                text = tokenizer.decode(generated, skip_special_tokens=False)
                if any(stop in text for stop in doc['generation_kwargs']['until']):
                    break
                if step + 1 < limit:
                    logits = engine.decode(next_token).logits
                    trace.append(measure(engine.state, dense_per_token))
            row = dict(manifest_index=i, task=doc['task'], doc_id=doc['doc_id'], prompt_tokens=len(ids),
                       generated_ids=generated, text=tokenizer.decode(generated, skip_special_tokens=True),
                       upstream_commit=commit, manifest_sha256=manifest_hash, reader='triton_row',
                       kv_trace=trace, seconds=time.monotonic()-start)
            temp = dest.with_suffix('.tmp')
            temp.write_text(json.dumps(row, ensure_ascii=False))
            temp.replace(dest)
            print(i, doc['task'], len(generated), round(row['seconds'],2), flush=True)

if __name__ == '__main__':
    main()
