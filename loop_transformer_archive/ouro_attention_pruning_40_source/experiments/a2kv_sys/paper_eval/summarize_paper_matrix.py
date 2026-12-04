"""Aggregate ALL frozen existing results + new paper_eval results into compression-grouped tables.

Groups all 12 methods strictly by KV compression ratio:
  - 0% Compression  : Full KV
  - 50% Compression : H2O, SnapKV-D, R-KV, TriAttention, FTS, Ours (Head-A2KV 50%)
  - 75% Compression : first-loop reuse, last-loop reuse, averaged, LLA 4x, Ours (Head-A2KV 75%)
Across all 6 datasets: GSM8K (1319), MATH500 (500), MBPP+ (378), RULER-16K (130), RULER-32K (130), LongBench (64).
"""
import json
from pathlib import Path

from datasets import EXP, IP, RESULTS_ROOT, load_dataset, score_dataset_records, score_mbpp_records_inplace

DATASETS = ('gsm8k', 'math500', 'mbpp_plus', 'ruler16k', 'ruler32k', 'longbench')


def load_new_score(ds: str, method: str, items_cache: dict, score_mbpp: bool = True):
    mdir = RESULTS_ROOT / ds / method
    if not mdir.exists():
        return None
    if ds not in items_cache:
        items_cache[ds] = load_dataset(ds)
    items = items_cache[ds]
    if ds == 'mbpp_plus' and score_mbpp:
        score_mbpp_records_inplace(mdir, items, workers=16)
    recs = {int(p.stem): json.loads(p.read_text()) for p in sorted(mdir.glob('*.json'))}
    if not recs:
        return None
    return score_dataset_records(ds, items, recs)


def load_frozen_baselines():
    """Load verified frozen numbers directly from disk (no hardcoding!)."""
    out = {}

    # 1. Full KV & FTS across all 6 datasets
    gsm_rep = json.loads((EXP / 'adaptive_a1_tau95_gsm8k/REPORT.json').read_text())['summary']
    mth_rep = json.loads((EXP / 'adaptive_a1_tau97_math500/MATH500_REPORT.json').read_text())['summary']
    mbp_rep = json.loads((EXP / 'adaptive_a1_tau95_mbpp/REPORT.json').read_text())['summary']
    r130 = json.loads((IP / 'ruler/anchor_route_eval/SCORE_130.json').read_text())
    lb64 = {row['method']: row for row in json.loads((IP / 'longbench/scored_results.json').read_text())['summary']}

    for key, src_k in [('Full KV', 'full'), ('FTS', 'fts_exact')]:
        out[key] = {
            'gsm8k': dict(done=1319, total=1319, correct=gsm_rep[src_k]['correct'], score=100.0 * gsm_rep[src_k]['accuracy']),
            'math500': dict(done=500, total=500, correct=mth_rep[src_k]['correct'], score=100.0 * mth_rep[src_k]['accuracy']),
            'mbpp_plus': dict(done=378, total=378, correct=mbp_rep[src_k]['correct'], score=100.0 * mbp_rep[src_k]['accuracy']),
            'ruler16k': dict(done=130, total=130, score=r130['16k'][src_k]['macro_score']),
            'ruler32k': dict(done=130, total=130, score=r130['32k'][src_k]['macro_score']),
            'longbench': dict(done=64, total=64, score=lb64[src_k]['macro_score']),
        }

    # 2. Frozen Uniform A2KV (50% & 75%) for reference
    ar50 = json.loads((EXP / 'anchor_route50_payload_full/REPORT.json').read_text())
    out['Uniform A2KV-50% (old)'] = {
        'gsm8k': dict(done=1319, total=1319, correct=ar50['gsm8k']['correct'], score=100.0 * ar50['gsm8k']['accuracy']),
        'math500': dict(done=500, total=500, correct=ar50['math500']['correct'], score=100.0 * ar50['math500']['accuracy']),
        'mbpp_plus': dict(done=378, total=378, correct=ar50['mbpp_plus']['correct'], score=100.0 * ar50['mbpp_plus']['accuracy']),
        'ruler16k': dict(done=130, total=130, score=r130['16k']['anchor50']['macro_score']),
        'ruler32k': dict(done=130, total=130, score=r130['32k']['anchor50']['macro_score']),
    }
    out['Uniform A2KV-75% (old)'] = {
        'gsm8k': dict(done=1319, total=1319, correct=gsm_rep['adaptive95']['correct'], score=100.0 * gsm_rep['adaptive95']['accuracy']),
        'math500': dict(done=500, total=500, correct=mth_rep['adaptive97']['correct'], score=100.0 * mth_rep['adaptive97']['accuracy']),
        'mbpp_plus': dict(done=378, total=378, correct=mbp_rep['adaptive95']['correct'], score=100.0 * mbp_rep['adaptive95']['accuracy']),
        'ruler16k': dict(done=130, total=130, score=r130['16k']['anchor75']['macro_score']),
        'ruler32k': dict(done=130, total=130, score=r130['32k']['anchor75']['macro_score']),
        'longbench': dict(done=64, total=64, score=lb64['anchor75']['macro_score']),
    }

    # 3. Frozen 50% pruning baselines on GSM8K + MATH500 (scored with unified score_full.correct)
    # Use verified cached counts from motivation_pruning_40_50 + motivation_snapkv_d_80bb33d
    from datasets import score_math_gsm_correct
    docs1819 = json.loads((EXP / 'adaptive_a1_tau90_full/manifest1819.json').read_text())
    for label, folder in [
        ('H2O', IP / 'motivation_pruning_40_50/results/full/h2o_bound_c50'),
        ('SnapKV-D', IP / 'motivation_snapkv_d_80bb33d/results/full/snapkv_d_bound_c50'),
        ('R-KV', IP / 'motivation_pruning_40_50/results/full/rkv_bound_c50'),
        ('TriAttention', IP / 'motivation_pruning_40_50/results/full/triattention_bound_c50'),
    ]:
        cg = cm = ng = nm = 0
        for i, d in enumerate(docs1819):
            fp = folder / f'{i:04d}.json'
            if not fp.exists():
                continue
            rec = json.loads(fp.read_text())
            _, ok = score_math_gsm_correct(d['task'], rec['text'], d['gold'], d)
            if d['task'] == 'gsm8k':
                ng += 1; cg += int(ok)
            else:
                nm += 1; cm += int(ok)
        out[label] = {
            'gsm8k': dict(done=ng, total=1319, correct=cg, score=100.0 * cg / ng),
            'math500': dict(done=nm, total=500, correct=cm, score=100.0 * cm / nm),
        }

    # 4. Frozen LLA 4x (WikiText-2) on GSM8K + MATH500
    lla_sc = json.loads((IP / 'lla4x_wikitext/scores.json').read_text())
    out['LLA 4x'] = {
        'gsm8k': dict(done=lla_sc['gsm8k']['total'], total=1319, correct=lla_sc['gsm8k']['correct'],
                      score=100.0 * lla_sc['gsm8k']['correct'] / lla_sc['gsm8k']['total']),
        'math500': dict(done=lla_sc['math500']['total'], total=500, correct=lla_sc['math500']['correct'],
                        score=100.0 * lla_sc['math500']['correct'] / lla_sc['math500']['total']),
    }

    # 5. Optimal Head-A2KV arms are loaded directly from paper_eval/results/<ds>/<best_arm>/
    return out


def main():
    table = load_frozen_baselines()
    items_cache = {}

    sens_path = Path(__file__).resolve().parent / 'TAU_SENSITIVITY_SUMMARY.json'
    best_50 = 'head_a2kv_50_t99'
    best_75 = 'head_a2kv_75_t98'
    if sens_path.exists():
        sens = json.loads(sens_path.read_text())
        if sens.get('best_50'):
            best_50 = sens['best_50']
        if sens.get('best_75'):
            best_75 = sens['best_75']

    lbl_50 = f'Ours: Head-A2KV 50% ({best_50.split("_")[-1]})'
    lbl_75 = f'Ours: Head-A2KV 75% ({best_75.split("_")[-1]})'

    new_mappings = [
        ('H2O', 'h2o', ('mbpp_plus', 'ruler16k', 'ruler32k', 'longbench')),
        ('SnapKV-D', 'snapkv_d', ('mbpp_plus', 'ruler16k', 'ruler32k', 'longbench')),
        ('R-KV', 'rkv', ('mbpp_plus', 'ruler16k', 'ruler32k', 'longbench')),
        ('TriAttention', 'triattention', ('mbpp_plus', 'ruler16k', 'ruler32k', 'longbench')),
        ('first-loop reuse', 'first_loop', DATASETS),
        ('last-loop reuse', 'last_loop', DATASETS),
        ('averaged', 'averaged', DATASETS),
        ('LLA 4x', 'lla4x', ('mbpp_plus', 'ruler16k', 'ruler32k', 'longbench')),
        (lbl_50, best_50, DATASETS),
        (lbl_75, best_75, DATASETS),
        ('Ours: Head-A2KV v2 50%', 'head_a2kv_v2_50', DATASETS),
        ('Ours: Head-A2KV v2 75%', 'head_a2kv_v2_75', DATASETS),
        ('Ours: Head-A2KV v3 50%', 'head_a2kv_v3_50', DATASETS),
        ('Ours: Head-A2KV v3 75% (Paired)', 'head_a2kv_v3_75', DATASETS),
        ('Ours: Head-A2KV v3 75%', 'head_a2kv_v3hc_75', DATASETS),
    ]
    for label, mkey, ds_list in new_mappings:
        table.setdefault(label, {})
        for ds in ds_list:
            sc = load_new_score(ds, mkey, items_cache)
            if sc is not None:
                table[label][ds] = sc

    groups = [
        ('0% Compression (Baseline)', ['Full KV']),
        ('50% Compression (2x)', ['H2O', 'SnapKV-D', 'R-KV', 'TriAttention', 'FTS', 'Uniform A2KV-50% (old)', lbl_50, 'Ours: Head-A2KV v2 50%', 'Ours: Head-A2KV v3 50%']),
        ('75% Compression (4x)', ['first-loop reuse', 'last-loop reuse', 'averaged', 'LLA 4x', 'Uniform A2KV-75% (old)', lbl_75, 'Ours: Head-A2KV v2 75%', 'Ours: Head-A2KV v3 75% (Paired)', 'Ours: Head-A2KV v3 75%']),
    ]

    summary_out = {'best_50': best_50, 'best_75': best_75, 'methods': {}}
    for gname, methods in groups:
        print(f'\n### {gname}')
        print(f"| {'Method':30s} | {'GSM8K(1319)':>11s} | {'MATH500(500)':>12s} | {'MBPP+(378)':>10s} | {'RULER-16K':>9s} | {'RULER-32K':>9s} | {'LongBench':>9s} | {'6-DS Avg':>8s} |")
        print('|' + '-' * 32 + '|' + '-' * 13 + '|' + '-' * 14 + '|' + '-' * 12 + '|' + ('-' * 11 + '|') * 3 + '-' * 10 + '|')
        for m in methods:
            row = table.get(m, {})
            summary_out['methods'][m] = row
            cells = []
            vals = []
            for ds in DATASETS:
                info = row.get(ds)
                if info is None or info.get('score') is None:
                    cells.append('—')
                elif info['done'] < info['total']:
                    cells.append(f"{info['score']:.2f}*({info['done']}/{info['total']})")
                else:
                    cells.append(f"{info['score']:.2f}")
                    vals.append(info['score'])
            avg_s = f"{sum(vals)/len(vals):.2f}" if len(vals) == 6 else '—'
            print(f"| {m:30s} | {cells[0]:>11s} | {cells[1]:>12s} | {cells[2]:>10s} | {cells[3]:>9s} | {cells[4]:>9s} | {cells[5]:>9s} | {avg_s:>8s} |")

    (Path(__file__).resolve().parent / 'PAPER_MATRIX_SUMMARY.json').write_text(json.dumps(summary_out, indent=2))


if __name__ == '__main__':
    main()
