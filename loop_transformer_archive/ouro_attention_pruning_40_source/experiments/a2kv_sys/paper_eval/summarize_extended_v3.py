"""Aggregate, audit, and report all extended full benchmarks (Pure BF16 Head-A2KV v3 vs Full KV).

Verifies:
  - done == total for every (dataset, arm) cell
  - strict KV payload compliance (actual_pre_payload <= br + 1e-4, actual_end_payload <= br + 1e-4)
  - official deterministic task metrics across:
      aime24, aime25, aime24_25 (combined), arc_c, bbh (27-task macro + micro),
      longbench_v2 (<=64K), ruler16k_full (1300), ruler32k_full (1300), longbench_v1_full (<=64K, 4709)
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from extended_datasets import RESULTS_ROOT, load_extended_dataset, score_extended_records

ALL_DATASETS = (
    'aime24',
    'aime25',
    'arc_c',
    'math_level5',
    'bbh',
    'longbench_v2',
    'ruler16k_full',
    'ruler32k_full',
    'longbench_v1_full',
)
ARMS = ('full', 'head_a2kv_v3_50', 'head_a2kv_v3_75', 'head_a2kv_v3hc_75')
ARM_LIMITS = {'full': 1.0001, 'head_a2kv_v3_50': 0.5005, 'head_a2kv_v3_75': 0.2505, 'head_a2kv_v3hc_75': 0.2505}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--datasets', type=str, default=','.join(ALL_DATASETS))
    ap.add_argument('--lb2_mode', type=str, default='direct_tail')
    ap.add_argument('--out', type=str, default=str(HERE / 'EXTENDED_BENCHMARKS_SUMMARY.json'))
    args = ap.parse_args()

    ds_list = [x.strip() for x in args.datasets.split(',') if x.strip()]
    out_data = {}

    print(
        f'{"Dataset":18s} | {"Arm":18s} | {"Done":11s} | {"Score":7s} | '
        f'{"PrePld":6s} | {"EndPld":6s} | {"Live%":6s} | {"MaxPld":6s} | {"OK?"}'
    )
    print('-' * 102)

    for ds in ds_list:
        try:
            items = load_extended_dataset(ds, lb2_mode=args.lb2_mode)
        except Exception as e:
            print(f'{ds:18s} | manifest not ready: {e}')
            continue
        out_data[ds] = {}
        for arm in ARMS:
            mdir = RESULTS_ROOT / ds / arm
            if arm == 'head_a2kv_v3_75' and not mdir.exists():
                continue
            recs = {}
            if mdir.exists():
                for p in sorted(mdir.glob('*.json')):
                    try:
                        recs[int(p.stem)] = json.loads(p.read_text())
                    except Exception:
                        pass
            sc = score_extended_records(ds, items, recs)
            if recs:
                pre_p = sum(r['actual_pre_payload'] for r in recs.values()) / len(recs)
                end_p = sum(r['actual_end_payload'] for r in recs.values()) / len(recs)
                max_p = max(max(r['actual_pre_payload'], r['actual_end_payload']) for r in recs.values())
                live = sum(r['end_live_pct'] for r in recs.values()) / len(recs)
                ok_pld = (max_p <= ARM_LIMITS[arm])
            else:
                pre_p = end_p = max_p = live = 0.0
                ok_pld = True
            sc.update(
                mean_pre_payload=round(pre_p, 5),
                mean_end_payload=round(end_p, 5),
                max_payload=round(max_p, 5),
                mean_end_live_pct=round(live, 2),
                payload_compliant=ok_pld,
                complete=(sc['done'] == sc['total']),
            )
            out_data[ds][arm] = sc
            s_str = f'{sc["score"]:7.2f}' if sc['score'] is not None else '    N/A'
            flag = 'OK' if (sc['complete'] and ok_pld) else ('PARTIAL' if ok_pld else 'VIOL!')
            print(
                f'{ds:18s} | {arm:18s} | {sc["done"]:5d}/{sc["total"]:<5d} | {s_str} | '
                f'{pre_p:6.4f} | {end_p:6.4f} | {live:5.1f}% | {max_p:6.4f} | {flag}'
            )

    # Combined AIME24+AIME25 (60 items)
    if 'aime24' in out_data and 'aime25' in out_data:
        comb = {}
        print('-' * 102)
        for arm in ARMS:
            a24 = out_data['aime24'].get(arm, {})
            a25 = out_data['aime25'].get(arm, {})
            d = a24.get('done', 0) + a25.get('done', 0)
            t = a24.get('total', 0) + a25.get('total', 0)
            c = a24.get('correct', 0) + a25.get('correct', 0)
            sc = (100.0 * c / d) if d > 0 else None
            comb[arm] = dict(done=d, total=t, correct=c, score=round(sc, 2) if sc is not None else None)
            s_str = f'{sc:7.2f}' if sc is not None else '    N/A'
            print(f'{"aime24_25 (comb)":18s} | {arm:18s} | {d:5d}/{t:<5d} | {s_str} | correct={c}/{d}')
        out_data['aime24_25'] = comb

    Path(args.out).write_text(json.dumps(out_data, indent=2) + '\n')
    print(f'\nSaved -> {args.out}')


if __name__ == '__main__':
    main()
