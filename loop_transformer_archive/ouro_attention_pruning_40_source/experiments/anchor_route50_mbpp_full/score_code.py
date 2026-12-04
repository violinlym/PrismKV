"""EvalPlus 0.3.1 scoring of the 378 MBPP+ Anchor Route 50%, full context outputs."""
import argparse
import hashlib
import json
import pickle
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = Path('/home/manager/A_liyanmin/Project/Loop transformer/independent-prototypes/full_baselines_v2')
DOCS = [(i, x) for i, x in enumerate(json.loads((HERE / 'manifest2197.json').read_text()))
        if x['task'] == 'mbpp_plus']
assert len(DOCS) == 378
OUT = HERE / 'results' / 'code_scores'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    from evalplus.data.mbpp import mbpp_deserialize_inputs
    from evalplus.sanitize import sanitize
    from evalplus.evaluate import check_correctness

    parser = argparse.ArgumentParser()
    parser.add_argument('--worker', type=int, default=0)
    parser.add_argument('--workers', type=int, default=1)
    args = parser.parse_args()
    if not 0 <= args.worker < args.workers:
        parser.error('Invalid worker partition')
    targets = json.loads((BASE / 'code_targets.json').read_text())
    OUT.mkdir(parents=True, exist_ok=True)
    for unit, (i, doc) in enumerate(DOCS):
        if unit % args.workers != args.worker:
            continue
        task = doc['doc_id']
        target = targets[task].copy()
        for part in ('base', 'plus'):
            target[part + '_input'] = mbpp_deserialize_inputs(task, target[part + '_input'])
        oracle_path = BASE / 'results' / 'oracle' / (task.replace('/', '_') + '.pkl')
        oracle = pickle.loads(oracle_path.read_bytes())
        source = HERE / 'results' / 'formal' / f'{i:04d}_anchor_route50.json'
        dest = OUT / source.name
        if dest.is_file():
            existing = json.loads(dest.read_text())
            if existing['source_sha256'] == sha(source):
                continue
        raw = json.loads(source.read_text())
        if (raw['manifest_index'], raw['doc_id'], raw['task'], raw['method']) != (
                i, task, 'mbpp_plus', 'anchor_route50'):
            raise ValueError(f'Output identity mismatch: {source}')
        if raw['initial']['payload_fraction'] > .5 + 1e-12 or raw['final']['payload_fraction'] > .5 + 1e-12:
            raise ValueError(f'KV budget violation: {source}')
        if min(raw['initial']['historical_attention_mass_coverage_by_layer']) < 1.0 - 1e-6:
            raise ValueError(f'Attention coverage violation: {source}')
        solution = sanitize(target['prompt'] + raw['text'], entrypoint=target['entry_point'])
        result = check_correctness('mbpp', 0, target, solution, oracle,
                                   base_only=False, fast_check=False,
                                   min_time_limit=1., gt_time_limit_factor=4.)
        scored = dict(task=task, method='anchor_route50', source=str(source),
                      source_sha256=sha(source),
                      scorer='evalplus 0.3.1; official MBPP deserialization; MBPP plus',
                      base=result['base'][0], plus=result['plus'][0],
                      correct=result['base'][0] == 'pass' and result['plus'][0] == 'pass',
                      oracle_sha256=sha(oracle_path))
        temp = dest.with_suffix(f'.{args.worker}.tmp')
        temp.write_text(json.dumps(scored))
        temp.replace(dest)
        print(i, task, scored['correct'], flush=True)


if __name__ == '__main__':
    main()
