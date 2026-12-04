"""Master Unified Aggregator for Original 6 + Extended 9 Benchmarks across ALL 18 Methods.

Reads frozen Original-6 baselines (from PAPER_MATRIX_SUMMARY.json + FLASHLOOP_PROTOCOL_A_SUMMARY.json + new paper_eval/results)
AND all Extended-9 results in paper_eval/results/<dataset>/<arm>/*.json.
Prints strict publication-ready tables grouped by compression tier (0%, 50%, 75%, FlashLoop-aligned, LoopKV-aligned)
and saves `paper_eval/MASTER_ALL_BENCHMARKS_SUMMARY.json`.
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from datasets import RESULTS_ROOT, load_dataset as load_orig_dataset, score_dataset_records as score_orig_records
from extended_datasets import load_extended_dataset, score_extended_records

ORIG_6 = ['gsm8k', 'math500', 'mbpp_plus', 'ruler16k', 'ruler32k', 'longbench']
EXT_9 = [
    'aime24', 'aime25', 'arc_c', 'math_level5', 'bbh',
    'longbench_v2', 'ruler16k_full', 'ruler32k_full', 'longbench_v1_full',
]

ALL_ARMS = [
    ('full', 'Full KV (0%)'),
    # 50% (2x)
    ('h2o', 'H2O (50%)'),
    ('snapkv_d', 'SnapKV-D (50%)'),
    ('rkv', 'R-KV (50%)'),
    ('triattention', 'TriAttention (50%)'),
    ('fts', 'FTS (50%)'),
    ('head_a2kv_v3_50', 'Ours: Head-A2KV v3 (50%)'),
    # 75% (4x)
    ('first_loop', 'First Loop (75%)'),
    ('last_loop', 'Last Loop (75%)'),
    ('averaged', 'Averaged (75%)'),
    ('h2o_75', 'H2O (75%)'),
    ('snapkv_d_75', 'SnapKV-D (75%)'),
    ('rkv_75', 'R-KV (75%)'),
    ('triattention_75', 'TriAttention (75%)'),
    ('head_a2kv_v3hc_75', 'Ours: Head-A2KV v3 (75%)'),
    # Aligned Protocol A (FlashLoop)
    ('flashloop', 'FlashLoop (4-bit)'),
    ('fl_v3_champ', 'Ours: Head-A2KV v3 [FL-match]'),
    # Aligned Protocol B (LoopKV-M)
    ('loopkv_m', 'LoopKV-M (arXiv:2611.04137)'),
    ('loopkv_v3_champ', 'Ours: Head-A2KV v3 [LKV-match]'),
]

ORIG_KEY_MAP = {
    'full': 'Full KV',
    'h2o': 'H2O (50%)',
    'snapkv_d': 'SnapKV-D (50%)',
    'rkv': 'R-KV (50%)',
    'triattention': 'TriAttention (50%)',
    'fts': 'FTS (50%)',
    'head_a2kv_v3_50': 'Head-A2KV v3 (50%)',
    'first_loop': 'First Loop (75%)',
    'last_loop': 'Last Loop (75%)',
    'averaged': 'Averaged (75%)',
    'head_a2kv_v3hc_75': 'Head-A2KV v3 (75% HC)',
    'flashloop': 'FlashLoop (4-bit)',
    'fl_v3_champ': 'Head-A2KV v3 [FL-matched]',
}


def load_orig_legacy_scores() -> dict:
    """Load already-verified frozen Original-6 scores from PAPER_MATRIX_SUMMARY.json & FLASHLOOP_PROTOCOL_A_SUMMARY.json."""
    out = {}
    pm = HERE / 'PAPER_MATRIX_SUMMARY.json'
    if pm.exists():
        d = json.loads(pm.read_text())
        rows = d.get('rows', {})
        if isinstance(rows, dict):
            for k, v in rows.items():
                out[k] = v
    fl = HERE / 'FLASHLOOP_PROTOCOL_A_SUMMARY.json'
    if fl.exists():
        d = json.loads(fl.read_text())
        for k, v in d.get('methods', {}).items():
            out[k] = v
    return out


def eval_dir(ds: str, arm: str, items: list[dict], is_orig: bool) -> dict | None:
    mdir = RESULTS_ROOT / ds / arm
    if not mdir.exists():
        return None
    files = sorted(mdir.glob('*.json'))
    if not files:
        return None
    recs = {int(p.stem): json.loads(p.read_text()) for p in files}
    sc = score_orig_records(ds, items, recs) if is_orig else score_extended_records(ds, items, recs)
    pre_vals = [float(r['actual_pre_payload']) for r in recs.values() if 'actual_pre_payload' in r]
    end_vals = [float(r['actual_end_payload']) for r in recs.values() if 'actual_end_payload' in r]
    if not pre_vals:
        pre_vals = [float(r['flash_pre_br']) for r in recs.values() if 'flash_pre_br' in r]
    if not end_vals:
        end_vals = [float(r['flash_fin_br']) for r in recs.values() if 'flash_fin_br' in r]
    out = dict(
        done=sc['done'], total=sc['total'], complete=(sc['done'] == sc['total']),
        score=round(float(sc['score']), 2) if sc.get('score') is not None else None,
        avg_pre_pld=round(sum(pre_vals) / len(pre_vals), 4) if pre_vals else None,
        avg_end_pld=round(sum(end_vals) / len(end_vals), 4) if end_vals else None,
    )
    if 'micro_score' in sc:
        out['micro_score'] = round(float(sc['micro_score']), 2)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--datasets', type=str, default='all')
    ap.add_argument('--lb2_mode', type=str, default='direct_tail')
    args = ap.parse_args()

    if args.datasets == 'all':
        ds_list = ORIG_6 + EXT_9
    elif args.datasets == 'orig6':
        ds_list = ORIG_6
    elif args.datasets == 'ext9':
        ds_list = EXT_9
    else:
        ds_list = [x.strip() for x in args.datasets.split(',') if x.strip()]

    summary = {}
    for ds in ds_list:
        is_orig = ds in ORIG_6
        try:
            items = load_orig_dataset(ds) if is_orig else load_extended_dataset(ds, lb2_mode=args.lb2_mode)
        except Exception as e:
            print(f'[SKIP {ds}: {e}]')
            continue
        summary[ds] = {'total': len(items), 'arms': {}}
        for arm, label in ALL_ARMS:
            res = eval_dir(ds, arm, items, is_orig)
            if res is not None:
                summary[ds]['arms'][arm] = res

    # Print compact per-dataset progress & score matrix
    for ds in ds_list:
        if ds not in summary or not summary[ds]['arms']:
            continue
        tot = summary[ds]['total']
        print(f'\n=== {ds} (N_items={tot}) ===')
        print(f'{"Method":34s} | {"Done":11s} | {"Score":7s} | {"PrePld":7s} | {"EndPld":7s}')
        print('-' * 78)
        for arm, label in ALL_ARMS:
            r = summary[ds]['arms'].get(arm)
            if r is None:
                continue
            pre_s = f'{r["avg_pre_pld"]:.4f}' if r['avg_pre_pld'] is not None else '   -   '
            end_s = f'{r["avg_end_pld"]:.4f}' if r['avg_end_pld'] is not None else '   -   '
            st = '' if r['complete'] else '*'
            sc_s = f'{r["score"]:7.2f}' if r['score'] is not None else '   N/A '
            print(f'{label:34s} | {r["done"]:4d}/{r["total"]:<5d}{st:1s} | {sc_s} | {pre_s:>7s} | {end_s:>7s}')

    out_path = HERE / 'MASTER_ALL_BENCHMARKS_SUMMARY.json'
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f'\nSaved -> {out_path}')


if __name__ == '__main__':
    main()
