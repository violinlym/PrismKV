"""Record the exact prefill tail positions skipped by lazy update."""
import argparse
import hashlib
import json
from pathlib import Path
import torch
from run import ROOT, MANIFEST, TASKS, FlashLoopConfig, FlashLoopEngine, measure

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--worker', type=int, default=0)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    engine = FlashLoopEngine.from_pretrained(str(ROOT.parent/'model'),
                  config=FlashLoopConfig(kv_reader_backend='triton_row'))
    cfg = engine.model.config
    dense = cfg.total_ut_steps * cfg.num_hidden_layers * 2 * cfg.num_key_value_heads * cfg.head_dim * 2
    docs = json.loads(MANIFEST.read_text())
    digest = hashlib.sha256(MANIFEST.read_bytes()).hexdigest()
    out = ROOT / 'results' / 'tail_audit'
    out.mkdir(parents=True, exist_ok=True)
    for i, doc in enumerate(docs):
        if doc['task'] not in TASKS or i % args.workers != args.worker:
            continue
        if args.smoke and i not in (0, 4):
            continue
        dest = out / f'{i:04d}.json'
        if dest.exists():
            continue
        n = len(doc['context_ids'])
        engine.reset()
        state = engine.prefill(torch.tensor([doc['context_ids']], device='cuda')).state
        tail_start = n - state.cache.layers[0].tail_tokens
        skipped = []
        for mask in (state.mask_loop3, state.mask_loop4):
            flags = mask[0].to(torch.bool)
            skipped.extend((torch.nonzero(~flags[tail_start:], as_tuple=False).flatten() + tail_start).tolist())
        physical = measure(state, dense)
        logical = physical['payload_bytes'] - len(skipped) * dense // 4
        result = dict(doc_id=doc['doc_id'], manifest_sha256=digest, skipped_positions=sorted(skipped),
                      prefill_written_bytes=physical['payload_bytes'], prefill_unique_bytes=logical)
        temp = dest.with_suffix('.tmp')
        temp.write_text(json.dumps(result))
        temp.replace(dest)
        print(i, doc['task'], n, len(skipped), logical/physical['full_bytes'], flush=True)

if __name__ == '__main__':
    main()
