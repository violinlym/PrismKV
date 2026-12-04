"""Resumable full GSM8K/MATH500 Ouro pruning benchmark on CUDA."""
import argparse
import fcntl
import hashlib
import json
import random
import sys
import time
import traceback
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent / 'implementations'))
from engine import Engine

P = Path(__file__).resolve().parent
F = 24 * 4 * 2 * 16 * 128 * 2
METHODS = ('h2o', 'snapkv_d', 'triattention', 'rkv')
POLICIES = ('bound', 'loop')
COMPRESSIONS = (40, 50)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_memory(memory, compression):
    keep = (100 - compression) / 100
    n = memory['logical_tokens']
    capacity = n * (100 - compression) // 100
    assert memory['full_payload_bytes'] == F * n
    assert memory['payload_bytes'] == F * capacity
    assert memory['slots_per_loop_head'] == capacity
    assert memory['payload_ratio'] <= keep + 1e-12


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--methods', nargs='+', choices=METHODS, default=METHODS)
    parser.add_argument('--policies', nargs='+', choices=POLICIES, default=POLICIES)
    parser.add_argument('--compressions', nargs='+', type=int, choices=COMPRESSIONS,
                        default=COMPRESSIONS)
    parser.add_argument('--snapkv-window-policy', choices=('budget-aware', 'original'), default='budget-aware')
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    config = json.loads((P / 'config.json').read_text())
    docs = json.loads((P / 'manifest.json').read_text())
    assert len(docs) == 1819
    engine = Engine(config, 'ouro')
    if 'triattention' in args.methods:
        calibration = torch.load(P / 'ouro_tri_calibration.pt',
                                 map_location='cpu', weights_only=True)
        engine.calibration = {name: value.to('cuda') for name, value in calibration.items()
                              if torch.is_tensor(value)}
    hashes = {name: digest(P / name) for name in ('manifest.json', 'config.json',
              'implementations/engine.py', 'implementations/cache.py',
              'implementations/h2o_reference.py', 'implementations/policies.py',
              'implementations/window_policy.py', 'run_full.py')}
    if 'triattention' in args.methods:
        hashes['ouro_tri_calibration.pt'] = digest(P / 'ouro_tri_calibration.pt')
    indices = list(range(len(docs)))
    random.Random(20261116).shuffle(indices)
    if args.smoke:
        indices = [next(i for i, d in enumerate(docs) if d['task'] == task)
                   for task in ('gsm8k', 'math500')]
    failures = 0
    for policy in args.policies:
        for method in args.methods:
            for compression in args.compressions:
                label = f'{method}_{policy}_c{compression}'
                folder = P / 'results' / ('smoke_runner' if args.smoke else 'full') / label
                folder.mkdir(parents=True, exist_ok=True)
                for index in indices:
                    dest = folder / f'{index:04d}.json'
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
                    doc = docs[index]
                    if args.smoke:
                        doc = dict(doc)
                        doc['generation_kwargs'] = dict(doc['generation_kwargs'], max_gen_toks=6)
                    started = time.time()
                    try:
                        config['budget']['compression_ratio'] = compression / 100
                        config['budget']['retention_ratio'] = (100 - compression) / 100
                        config['budget']['ratio'] = (100 - compression) / 200
                        source = engine.prepare(doc)
                        condition = {
                            'algorithm': method, 'method': policy,
                            'ratio': config['budget']['ratio'],
                        }
                        if method == 'snapkv_d' and args.snapkv_window_policy == 'budget-aware':
                            condition['snapkv_recent_cap_fraction'] = .5
                        result, _, _ = engine.generate(doc, source, condition)
                        check_memory(result['prefill_cache'], compression)
                        check_memory(result['final_cache'], compression)
                        for n, payload, full in result['byte_history']:
                            assert full == F * n
                            assert payload == F * (n * (100 - compression) // 100)
                        generated = result['generated_ids']
                        record = {
                            'method': method, 'loop_policy': policy,
                            'snapkv_window_policy': args.snapkv_window_policy if method == 'snapkv_d' else None,
                            'compression_fraction': compression / 100,
                            'task': doc['task'], 'doc_id': doc['doc_id'],
                            'manifest_index': index, 'gold': doc.get('gold'),
                            'prompt_tokens': len(doc['context_ids']),
                            'generated_ids': generated,
                            # Match the frozen Full/FTS answer-extraction input.
                            'text': engine.tok.decode(generated, skip_special_tokens=True),
                            'stop_reason': result['stop_reason'],
                            'seconds': time.time() - started,
                            'prefill_cache': result['prefill_cache'],
                            'final_cache': result['final_cache'],
                            'prefill_coverage': result['prefill_coverage'],
                            'final_coverage': result['final_coverage'],
                            'byte_history': result['byte_history'],
                            'prefill_seconds': result['prefill_seconds'],
                            'generation_seconds': result['generation_seconds'],
                            'peak_allocated_bytes': result['peak_allocated_bytes'],
                            'peak_reserved_bytes': result['peak_reserved_bytes'],
                            'source_hashes': hashes,
                        }
                        tmp = dest.with_suffix('.tmp')
                        tmp.write_text(json.dumps(record, ensure_ascii=False))
                        tmp.replace(dest)
                        print(label, index, doc['task'], len(generated),
                              round(record['seconds'], 2), flush=True)
                        del source, result
                        torch.cuda.empty_cache()
                    except Exception:
                        error = {'label': label, 'index': index,
                                 'task': doc['task'], 'traceback': traceback.format_exc()}
                        error_path = P / 'results/errors' / label
                        error_path.mkdir(parents=True, exist_ok=True)
                        (error_path / f'{index:04d}.json').write_text(json.dumps(error, indent=2))
                        print('ERROR', label, index, error['traceback'][-1500:], flush=True)
                        failures += 1
                        torch.cuda.empty_cache()
                        if failures >= 1:
                            raise
                    finally:
                        lease.close()


if __name__ == '__main__':
    main()
