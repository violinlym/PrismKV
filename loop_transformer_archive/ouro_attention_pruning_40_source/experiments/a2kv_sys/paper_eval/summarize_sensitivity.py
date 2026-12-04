"""Summarize Head-A2KV tau sensitivity analysis and select optimal tau* for 50% and 75% compression.

Evaluates:
  - 50% Compression: tau in {None (No-A1), 0.99, 0.98, 0.97, 0.95}
  - 75% Compression: tau in {0.99, 0.98, 0.97, 0.95, 0.90}
Across 4 representative multi-domain benchmarks:
  - Short-context reasoning : GSM8K (first 200), MATH500 (first 200)
  - Long-context retrieval  : RULER-16K (all 130), LongBench (all 64)
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from datasets import RESULTS_ROOT, load_dataset, score_dataset_records

SENS_DATASETS = [
    ('gsm8k', 200),
    ('math500', 200),
    ('ruler16k', 130),
    ('longbench', 64),
]

ARMS_50 = [
    ('head_a2kv_50_noa1', 'No-A1 (tau=None)'),
    ('head_a2kv_50_t99',  'tau=0.99'),
    ('head_a2kv_50_t98',  'tau=0.98'),
    ('head_a2kv_50_t97',  'tau=0.97'),
    ('head_a2kv_50_t95',  'tau=0.95'),
]

ARMS_75 = [
    ('head_a2kv_75_t99',  'tau=0.99'),
    ('head_a2kv_75_t98',  'tau=0.98'),
    ('head_a2kv_75_t97',  'tau=0.97'),
    ('head_a2kv_75_t95',  'tau=0.95'),
    ('head_a2kv_75_t90',  'tau=0.90'),
]


def eval_arm_group(arms, items_by_ds):
    rows = []
    for arm_key, label in arms:
        entry = {'arm': arm_key, 'label': label, 'datasets': {}}
        scores = []
        short_scores = []
        long_scores = []
        long_lives = []
        complete = True
        for ds, lim in SENS_DATASETS:
            items = items_by_ds[ds]
            mdir = RESULTS_ROOT / ds / arm_key
            recs = {}
            if mdir.exists():
                for it in items:
                    p = mdir / f"{it['idx']:04d}.json"
                    if p.exists():
                        recs[it['idx']] = json.loads(p.read_text())
            sc = score_dataset_records(ds, items, recs)
            pl = [r['prefill_live_pct'] for r in recs.values() if 'prefill_live_pct' in r]
            el = [r['end_live_pct'] for r in recs.values() if 'end_live_pct' in r]
            sc['prefill_live_pct'] = round(sum(pl) / len(pl), 2) if pl else None
            sc['end_live_pct'] = round(sum(el) / len(el), 2) if el else None
            entry['datasets'][ds] = sc
            if sc['done'] == sc['total'] and sc['score'] is not None:
                scores.append(sc['score'])
                if ds in ('gsm8k', 'math500'):
                    short_scores.append(sc['score'])
                else:
                    long_scores.append(sc['score'])
                    if sc['prefill_live_pct'] is not None:
                        long_lives.append(sc['prefill_live_pct'])
            else:
                complete = False
        entry['complete'] = complete
        entry['short_mean'] = round(sum(short_scores) / len(short_scores), 2) if len(short_scores) == 2 else None
        entry['long_mean'] = round(sum(long_scores) / len(long_scores), 2) if len(long_scores) == 2 else None
        entry['macro_4ds'] = round(sum(scores) / len(scores), 2) if len(scores) == 4 else None
        entry['long_live_pct'] = round(sum(long_lives) / len(long_lives), 1) if long_lives else None
        rows.append(entry)
    return rows


def print_table(title, rows):
    print(f'\n### {title}')
    print(f"| {'Threshold':18s} | {'GSM8K(200)':>10s} | {'MATH500(200)':>12s} | {'RULER-16K':>9s} | {'LongBench':>9s} | {'ShortAvg':>8s} | {'LongAvg':>8s} | {'4-DS Avg':>8s} | {'LongLive%':>9s} |")
    print('|' + '-' * 20 + '|' + '-' * 12 + '|' + '-' * 14 + '|' + ('-' * 11 + '|') * 2 + ('-' * 10 + '|') * 3 + '-' * 11 + '|')
    for r in rows:
        def fmt(ds):
            d = r['datasets'][ds]
            if d['score'] is None:
                return '—'
            if d['done'] < d['total']:
                return f"{d['score']:.2f}*({d['done']})"
            return f"{d['score']:.2f}"
        sm = f"{r['short_mean']:.2f}" if r['short_mean'] is not None else '—'
        lm = f"{r['long_mean']:.2f}" if r['long_mean'] is not None else '—'
        m4 = f"{r['macro_4ds']:.2f}" if r['macro_4ds'] is not None else '—'
        lv = f"{r['long_live_pct']:.1f}%" if r['long_live_pct'] is not None else '—'
        print(f"| {r['label']:18s} | {fmt('gsm8k'):>10s} | {fmt('math500'):>12s} | {fmt('ruler16k'):>9s} | {fmt('longbench'):>9s} | {sm:>8s} | {lm:>8s} | {m4:>8s} | {lv:>9s} |")


def main():
    items_by_ds = {ds: load_dataset(ds)[:lim] for ds, lim in SENS_DATASETS}
    rows_50 = eval_arm_group(ARMS_50, items_by_ds)
    rows_75 = eval_arm_group(ARMS_75, items_by_ds)

    print_table('Head-A2KV 50% Compression (2x) — Tau Sensitivity Analysis', rows_50)
    print_table('Head-A2KV 75% Compression (4x) — Tau Sensitivity Analysis', rows_75)

    def pick_best(rows):
        cands = [r for r in rows if r['complete'] and r['macro_4ds'] is not None]
        if not cands:
            return None
        return max(cands, key=lambda r: (r['macro_4ds'], r['long_mean']))['arm']

    best_50 = pick_best(rows_50)
    best_75 = pick_best(rows_75)
    print(f'\n>>> Selected Optimal Thresholds: best_50 = {best_50}, best_75 = {best_75}', flush=True)

    out = dict(rows_50=rows_50, rows_75=rows_75, best_50=best_50, best_75=best_75)
    (HERE / 'TAU_SENSITIVITY_SUMMARY.json').write_text(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
