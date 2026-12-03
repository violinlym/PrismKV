"""Official Multi-Model Scorer & Aggregator for Algorithm Ablations A1, A2, A4.

Scores BOTH `Ouro-1.4B` and `Ouro-2.6B` Base Models across ALL 4 FULL short/reasoning benchmarks:
  - `gsm8k`     (Full N = 1,319)
  - `math500`   (Full N = 500)
  - `mbpp_plus` (Full N = 378, real EvalPlus execution pass@1)
  - `arc_c`     (Full N = 1,172, 5-shot CoT)
plus `ruler16k` (Full N = 130) on `Ouro-1.4B` for long-context W_obs & dynamic-vs-static analysis!

Automatically combines each arm's ablation checkpoints with verified production `Full KV`,
`PrismKV 2x (head_a2kv_v4_50)`, and `PrismKV 4x (head_a2kv_v4_75)`.
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from datasets import (
    RESULTS_ROOT,
    load_dataset as load_orig_dataset,
    score_dataset_records as score_orig_records,
    score_mbpp_records_inplace,
)
from extended_datasets import load_extended_dataset, score_extended_records

REPO_RESULTS = Path('/home/manager/A_liyanmin/Project/PrismKV/results')
ORIG_DS = {'gsm8k', 'math500', 'mbpp_plus', 'ruler16k', 'ruler32k', 'longbench'}

MODEL_SPECS = {
    'ouro_1.4b': dict(
        label='Ouro-1.4B',
        ablation_dir=Path('/tmp/ablation_algo_v2'),
        prod_dir=RESULTS_ROOT,
        summary_json=REPO_RESULTS / 'OURO_1.4B_7BENCH_19METHOD_SUMMARY.json',
        datasets=['gsm8k', 'math500', 'mbpp_plus', 'arc_c', 'ruler16k'],
    ),
    'ouro_2.6b': dict(
        label='Ouro-2.6B',
        ablation_dir=Path('/tmp/ablation_algo_26b'),
        prod_dir=HERE / 'results_ouro_2.6b',
        summary_json=REPO_RESULTS / 'OURO_2.6B_7BENCH_SUMMARY.json',
        datasets=['gsm8k', 'math500', 'mbpp_plus', 'arc_c'],
    ),
}

ALL_ARMS = [
    'a1_exactK_centV', 'a1_exactK_exactV', 'a1_centK_centV', 'a1_centK_exactV',
    'a2_head_uniform', 'a2_static_1_1', 'a2_static_2_1', 'a2_static_3_1',
    'a2_2x_static_2_2', 'a2_2x_static_3_1',
    'a4_delta_16', 'a4_delta_64', 'a4_delta_128',
    'a4_wobs_64', 'a4_wobs_128', 'a4_wobs_256', 'a4_wobs_1024',
]


def load_any_dataset(ds: str) -> list[dict]:
    if ds in ORIG_DS:
        return load_orig_dataset(ds)
    return load_extended_dataset(ds, lb2_mode='direct_tail')


def score_any(ds: str, items: list[dict], recs: dict[int, dict], folder: Path | None = None) -> dict:
    if ds == 'mbpp_plus' and folder is not None:
        score_mbpp_records_inplace(folder, items, workers=16)
        # Reload updated mbpp_correct flags
        for idx in list(recs.keys()):
            p = folder / f'{idx:04d}.json'
            if p.exists():
                recs[idx] = json.loads(p.read_text())
    if ds in ORIG_DS:
        return score_orig_records(ds, items, recs)
    sc = score_extended_records(ds, items, recs)
    if 'score' not in sc and 'overall' in sc:
        sc['score'] = sc['overall']
    return sc


def load_arm_records(folder: Path, valid_idxs: set[int]) -> dict[int, dict]:
    recs = {}
    if not folder.exists():
        return recs
    for f in sorted(folder.glob('*.json')):
        d = json.loads(f.read_text())
        idx = int(d['idx'])
        if idx in valid_idxs:
            recs[idx] = d
    return recs


def summarize_arm(ds: str, items: list[dict], recs: dict[int, dict], folder: Path | None = None) -> dict:
    if not recs:
        return {'n': 0, 'expected': len(items), 'score': None}
    sub_items = [it for it in items if it['idx'] in recs]
    sc = score_any(ds, sub_items, recs, folder=folder)
    vals = list(recs.values())

    def _mean(key):
        xs = [v[key] for v in vals if key in v and v[key] is not None]
        return round(sum(xs) / len(xs), 4) if xs else None

    out = dict(
        n=len(vals),
        expected=len(items),
        score=round(float(sc['score']), 2),
        pre_payload=_mean('actual_pre_payload'),
        end_payload=_mean('actual_end_payload'),
        pre_k_pct=_mean('pre_k_pct'),
        pre_live_pct=_mean('pre_live_pct'),
        end_live_pct=_mean('end_live_pct'),
        avg_gen_tokens=_mean('gen_tokens'),
        avg_prefill_obs_ms=_mean('prefill_obs_ms'),
    )
    return out


def score_model(mkey: str) -> dict:
    spec = MODEL_SPECS[mkey]
    abl_dir = spec['ablation_dir']
    prod_dir = spec['prod_dir']
    s_json = json.loads(spec['summary_json'].read_text())

    ds_items = {ds: load_any_dataset(ds) for ds in spec['datasets']}
    refs = {'full_kv': {}, 'prismkv_2x_prod': {}, 'prismkv_4x_prod': {}}
    for ds, items in ds_items.items():
        v_ids = {it['idx'] for it in items}
        # Full KV from verified summary JSON (or scored directly from prod_dir/ds/full)
        f_full = prod_dir / ds / 'full'
        if f_full.exists() and len(list(f_full.glob('*.json'))) == len(items):
            refs['full_kv'][ds] = summarize_arm(ds, items, load_arm_records(f_full, v_ids), folder=f_full)
        elif 'results' in s_json and 'full' in s_json['results'] and ds in s_json['results']['full']:
            sv = s_json['results']['full'][ds]
            refs['full_kv'][ds] = {'n': len(items), 'expected': len(items), 'score': sv['score'] if isinstance(sv, dict) else sv}
        for rk, parm in [('prismkv_2x_prod', 'head_a2kv_v4_50'), ('prismkv_4x_prod', 'head_a2kv_v4_75')]:
            pdir = prod_dir / ds / parm
            recs = load_arm_records(pdir, v_ids)
            if recs:
                refs[rk][ds] = summarize_arm(ds, items, recs, folder=pdir)
            elif 'results' in s_json and parm in s_json['results'] and ds in s_json['results'][parm]:
                sv = s_json['results'][parm][ds]
                refs[rk][ds] = {'n': len(items), 'expected': len(items), 'score': sv['score'] if isinstance(sv, dict) else sv}

    per_arm = {a: {} for a in ALL_ARMS}
    for ds, items in ds_items.items():
        v_ids = {it['idx'] for it in items}
        print(f'\n=== [{spec["label"]}] {ds} (N={len(items)}) ===', flush=True)
        for rk in ('full_kv', 'prismkv_2x_prod', 'prismkv_4x_prod'):
            if ds in refs[rk]:
                print(f'  [REF {rk:15s}] score={refs[rk][ds]["score"]}', flush=True)
        for a in ALL_ARMS:
            adir = abl_dir / ds / a
            recs = load_arm_records(adir, v_ids)
            if not recs:
                continue
            res = summarize_arm(ds, items, recs, folder=adir)
            per_arm[a][ds] = res
            print(
                f'  {a:20s} | n={res["n"]:4d}/{res["expected"]:4d} | score={res["score"]:6.2f}% | '
                f'pre={res["pre_payload"]} end={res["end_payload"]} | K%={res["pre_k_pct"]} | Live%={res["pre_live_pct"]}',
                flush=True,
            )
        # Ensure `a1_exactK_centV` falls back cleanly to exact production `prismkv_4x_prod` when not duplicated
        if ds not in per_arm['a1_exactK_centV'] or per_arm['a1_exactK_centV'][ds]['n'] < len(items):
            if ds in refs['prismkv_4x_prod']:
                per_arm['a1_exactK_centV'][ds] = dict(refs['prismkv_4x_prod'][ds], source='prod_head_a2kv_v4_75')

    core4 = ('gsm8k', 'math500', 'mbpp_plus', 'arc_c')

    def _avg4(d: dict) -> float | None:
        vs = [d[ds]['score'] for ds in core4 if ds in d and d[ds].get('score') is not None]
        return round(sum(vs) / len(vs), 2) if len(vs) == 4 else None

    for a in ALL_ARMS:
        per_arm[a]['macro_avg_4'] = _avg4(per_arm[a])
    for rk in refs:
        refs[rk]['macro_avg_4'] = _avg4(refs[rk])

    return dict(
        model=spec['label'],
        datasets={ds: len(items) for ds, items in ds_items.items()},
        references=refs,
        A1_2x2_decoupling={k: per_arm[k] for k in ('a1_exactK_centV', 'a1_exactK_exactV', 'a1_centK_centV', 'a1_centK_exactV')},
        A2_dynamic_vs_static_4x={k: per_arm[k] for k in ('a1_exactK_centV', 'a2_head_uniform', 'a2_static_1_1', 'a2_static_2_1', 'a2_static_3_1')},
        A2_dynamic_vs_static_2x={
            'prismkv_2x_dynamic': refs['prismkv_2x_prod'],
            'a2_2x_static_2_2': per_arm['a2_2x_static_2_2'],
            'a2_2x_static_3_1': per_arm['a2_2x_static_3_1'],
        },
        A4_delta_sensitivity={
            'delta_16': per_arm['a4_delta_16'],
            'delta_32_default': per_arm['a1_exactK_centV'],
            'delta_64': per_arm['a4_delta_64'],
            'delta_128': per_arm['a4_delta_128'],
        },
        A4_wobs_sensitivity={
            'wobs_64': per_arm['a4_wobs_64'],
            'wobs_128': per_arm['a4_wobs_128'],
            'wobs_256': per_arm['a4_wobs_256'],
            'wobs_512_default': per_arm['a1_exactK_centV'],
            'wobs_1024': per_arm['a4_wobs_1024'],
        },
        per_arm_raw=per_arm,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', type=str, default='ouro_1.4b,ouro_2.6b')
    ap.add_argument('--out_json', type=str, default=str(REPO_RESULTS / 'ablations' / 'ABLATION_A1_A2_A4_ALGORITHM.json'))
    args = ap.parse_args()

    out = {}
    for mk in [x.strip() for x in args.models.split(',') if x.strip()]:
        out[mk] = score_model(mk)
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, indent=2) + '\n')
    print(f'\nSAVED MULTI-MODEL ABLATION SUMMARY -> {out_p}', flush=True)


if __name__ == '__main__':
    main()
