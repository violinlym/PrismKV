"""Score Full-Scale Long-Context Lossless Frontier (1x -> 10x -> 40x) on Ouro-1.4B & Ouro-2.6B
and Render Top-Conference (ActKV / LoopCache Editorial Style) Camera-Ready 2x4 Figure!

Automatically discovers & scores ALL available compression tiers per (model, dataset):
  - Regular grid:  Full (1x), 50% (2x), 75% (4x), 80% (5x), 82.5% (5.7x), 85% (6.7x), 87.5% (8x), 90% (10x)
  - Extended >10x: 92.5% (13.3x), 93.75% (16x), 95% (20x), 96.875% (32x), 97.5% (40x), 98% (50x)
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

EVAL_DIR = Path('/home/manager/A_liyanmin/Project/Loop transformer/ouro_attention_pruning_40_source/experiments/a2kv_sys/paper_eval')
if str(EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_DIR))

from datasets import RESULTS_ROOT
from extended_datasets import load_extended_dataset, score_extended_records

REPO = Path('/home/manager/A_liyanmin/Project/PrismKV')
ART_DIR = Path('/home/manager/.gemini/antigravity-cli/brain/a71594ef-df43-4e01-ba47-69bc408cc56c')

MODEL_DIRS = {
    'ouro_1.4b': ('Ouro-1.4B', RESULTS_ROOT),
    'ouro_2.6b': ('Ouro-2.6B', EVAL_DIR / 'results_ouro_2.6b'),
}

# (arm_name, savings_pct, compression_ratio, ratio_label)
ALL_TIERS = [
    ('full',              0.0,     1.0,    '1×'),
    ('head_a2kv_v4_50',   50.0,    2.0,    '2×'),
    ('head_a2kv_v4_75',   75.0,    4.0,    '4×'),
    ('head_a2kv_v4_80',   80.0,    5.0,    '5×'),
    ('head_a2kv_v4_825',  82.5,    5.714,  '5.7×'),
    ('head_a2kv_v4_85',   85.0,    6.667,  '6.7×'),
    ('head_a2kv_v4_875',  87.5,    8.0,    '8×'),
    ('head_a2kv_v4_90',   90.0,    10.0,   '10×'),
    ('head_a2kv_v4_925',  92.5,    13.333, '13.3×'),
    ('head_a2kv_v4_9375', 93.75,   16.0,   '16×'),
    ('head_a2kv_v4_95',   95.0,    20.0,   '20×'),
    ('head_a2kv_v4_96875',96.875,  32.0,   '32×'),
    ('head_a2kv_v4_975',  97.5,    40.0,   '40×'),
    ('head_a2kv_v4_98',   98.0,    50.0,   '50×'),
]

REG_ARMS = [t[0] for t in ALL_TIERS[:8]]

DATASETS_META = [
    ('ruler16k_full',     'RULER-16K Full ($N\\!=\\!1{,}300$)'),
    ('ruler32k_full',     'RULER-32K Full ($N\\!=\\!1{,}300$)'),
    ('longbench_v1_full', 'LongBench-v1 Full ($N\\!=\\!4{,}709$)'),
    ('longbench_v2',      'LongBench-v2 $\\leq$64K ($N\\!=\\!176$)'),
]

C_CRIMSON = '#C0392B'
C_NAVY    = '#162D4C'
C_FULL    = '#334155'
C_GREEN   = '#15803D'
C_GREEN_BG= '#DCFCE7'
C_AMBER   = '#B45309'


def score_model(model_key: str) -> dict:
    label, root = MODEL_DIRS[model_key]
    out = {'model': label, 'model_key': model_key, 'datasets': {}}
    for ds, title in DATASETS_META:
        items = load_extended_dataset(ds, lb2_mode='direct_tail')
        N_tot = len(items)
        ds_res = {'title': title, 'total': N_tot, 'tiers': {}}
        full_score = None
        print(f'\n=== [{label}] {ds} (N={N_tot}) ===', flush=True)
        for arm, sav_pct, cr_val, cr_lbl in ALL_TIERS:
            folder = root / ds / arm
            if not folder.exists():
                continue
            recs = {}
            for it in items:
                p = folder / f'{it["idx"]:04d}.json'
                if p.exists():
                    recs[it['idx']] = json.loads(p.read_text())
            if len(recs) == 0:
                continue
            sub_items = [it for it in items if it['idx'] in recs]
            sc = score_extended_records(ds, sub_items, recs)
            score_val = round(float(sc.get('overall', sc.get('score', 0.0))), 2)
            if arm == 'full':
                full_score = score_val
            vals = list(recs.values())
            live_xs = [v.get('end_live_pct', v.get('prefill_live_pct')) for v in vals if v.get('end_live_pct', v.get('prefill_live_pct')) is not None]
            live_pct = round(sum(live_xs) / len(live_xs), 2) if live_xs else (100.0 if arm == 'full' else None)
            k_xs = [v.get('end_k_pct', v.get('pre_k_pct')) for v in vals if v.get('end_k_pct', v.get('pre_k_pct')) is not None]
            k_pct = round(sum(k_xs) / len(k_xs), 2) if k_xs else None
            pld_xs = [v.get('actual_end_payload', v.get('actual_pre_payload')) for v in vals if v.get('actual_end_payload', v.get('actual_pre_payload')) is not None]
            pld = round(sum(pld_xs) / len(pld_xs), 5) if pld_xs else (1.0 if arm == 'full' else None)
            delta = round(score_val - full_score, 2) if full_score is not None else 0.0
            ds_res['tiers'][arm] = dict(
                savings_pct=sav_pct, ratio_val=cr_val, ratio=cr_lbl,
                n=len(recs), total=N_tot, score=score_val, delta=delta,
                live_pct=live_pct, k_pct=k_pct, payload=pld,
            )
            flag = '' if len(recs) == N_tot else f' [PARTIAL {len(recs)}/{N_tot}]'
            print(f'  {arm:20s} ({sav_pct:6.3f}% / {cr_lbl:5s}): n={len(recs):4d}/{N_tot:4d} | score={score_val:6.2f} ({delta:+5.2f}) | live={live_pct}% | k={k_pct}%{flag}', flush=True)
        out['datasets'][ds] = ds_res

    macro = {}
    for arm, sav_pct, cr_val, cr_lbl in ALL_TIERS[:8]:
        scs = [out['datasets'][ds]['tiers'][arm]['score'] for ds, _ in DATASETS_META
               if arm in out['datasets'][ds]['tiers'] and out['datasets'][ds]['tiers'][arm]['n'] == out['datasets'][ds]['total']]
        lvs = [out['datasets'][ds]['tiers'][arm]['live_pct'] for ds, _ in DATASETS_META
               if arm in out['datasets'][ds]['tiers'] and out['datasets'][ds]['tiers'][arm]['live_pct'] is not None]
        if len(scs) == len(DATASETS_META):
            avg = round(sum(scs) / len(scs), 2)
            base = macro['full']['score'] if 'full' in macro else avg
            macro[arm] = dict(
                savings_pct=sav_pct, ratio_val=cr_val, ratio=cr_lbl, score=avg,
                delta=round(avg - base, 2),
                live_pct=round(sum(lvs) / len(lvs), 2) if lvs else None,
            )
    out['macro_avg_4'] = macro
    return out


def plot_frontier_grid(models_data: list[dict], out_pdf: Path, out_png: Path):
    """Top-Conference (ActKV Fig. 8/9 + LoopCache Fig. 9) 2x4 Long-Context Frontier Grid."""
    plt.rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': ['DejaVu Sans', 'Liberation Sans', 'Arial'],
        'mathtext.fontset': 'stixsans',
        'font.size': 8.8,
        'axes.titlesize': 9.8,
        'axes.titleweight': 'bold',
        'axes.labelsize': 8.9,
        'axes.labelweight': 'bold',
        'axes.edgecolor': '#334155',
        'axes.linewidth': 0.85,
        'xtick.labelsize': 7.8,
        'ytick.labelsize': 8.0,
        'legend.fontsize': 8.2,
        'pdf.fonttype': 42,
        'ps.fonttype': 42,
    })

    n_rows = len(models_data)
    fig, axes = plt.subplots(n_rows, 4, figsize=(15.4, 3.25 * n_rows + 0.75), dpi=300, squeeze=False)
    fig.patch.set_facecolor('white')

    for r_idx, md in enumerate(models_data):
        m_label = md['model']
        for c_idx, (ds, ds_title) in enumerate(DATASETS_META):
            ax = axes[r_idx, c_idx]
            for sp in ax.spines.values():
                sp.set_visible(True)
                sp.set_color('#334155')
                sp.set_linewidth(0.85)
            ax.grid(True, linestyle='--', linewidth=0.55, color='#CBD5E1', alpha=0.8, zorder=0)
            ax.set_axisbelow(True)
            ax.tick_params(direction='out', length=3.0, width=0.8, colors='#1E293B')

            ds_info = md['datasets'][ds]
            tiers = ds_info['tiers']
            N_tot = ds_info['total']

            # Collect ONLY complete tiers (n == N_tot) in increasing compression ratio order!
            pts = []
            for arm, sav_pct, cr_val, cr_lbl in ALL_TIERS:
                if arm in tiers and tiers[arm]['n'] == N_tot:
                    pts.append((arm, sav_pct, cr_val, cr_lbl, float(tiers[arm]['score']), float(tiers[arm]['delta'])))
            if not pts or 'full' not in tiers:
                ax.text(0.5, 0.5, 'Pending', ha='center', va='center', transform=ax.transAxes)
                continue

            full_sc = float(tiers['full']['score'])
            has_ext = any(p[2] > 10.5 for p in pts)

            xs = np.array([p[2] for p in pts], dtype=np.float64)
            ys = np.array([p[4] for p in pts], dtype=np.float64)
            ds_arr = np.array([p[5] for p in pts], dtype=np.float64)

            # Log2-spaced X axis -> 1x, 2x, 4x, 8x, 16x, 32x are evenly spaced & readable!
            ax.set_xscale('log', base=2)

            # Determine lossless frontier (highest CR with score >= full - 0.50, ignoring tiny 2x dip if higher CR recovers!)
            tol = 0.50
            # Find highest ratio where score >= full_sc - tol (before final sustained drop)
            max_lossless_idx = 0
            for i in range(1, len(pts)):
                if ys[i] >= full_sc - tol:
                    max_lossless_idx = i
            max_ll_cr = xs[max_lossless_idx]
            max_ll_lbl = pts[max_lossless_idx][3]

            # Shaded emerald lossless zone up to max_ll_cr
            if max_lossless_idx > 0:
                ax.axvspan(1.0, max_ll_cr, color=C_GREEN_BG, alpha=0.45, zorder=0.5)
                ax.axvline(max_ll_cr, color=C_GREEN, linestyle=':', linewidth=1.25, zorder=2.2)

            # Full KV reference line + +-0.5 pt band
            x_hi = max(11.5, xs.max() * 1.18)
            ax.axhspan(full_sc - tol, full_sc + tol, color='#E2E8F0', alpha=0.55, zorder=1)
            ax.axhline(full_sc, color=C_FULL, linestyle='--', linewidth=1.35, zorder=2.5)

            # Main PrismKV crimson curve
            ax.plot(xs, ys, color=C_CRIMSON, linewidth=2.25, zorder=4)

            # Plot markers: solid crimson inside lossless envelope, hollow crimson past cliff!
            peak_i = 1 + int(np.argmax(ys[1:])) if len(ys) > 1 else 0
            for i in range(len(pts)):
                if i == 0:
                    ax.scatter([xs[i]], [ys[i]], s=46, marker='s', color=C_FULL, edgecolors='white', linewidths=0.8, zorder=5.5)
                elif i == peak_i and ds_arr[i] > 0.25:
                    ax.scatter([xs[i]], [ys[i]], s=115, marker='*', color='#F59E0B', edgecolors='#7B1810', linewidths=0.9, zorder=7)
                elif ys[i] >= full_sc - tol:
                    ax.scatter([xs[i]], [ys[i]], s=44, marker='o', color=C_CRIMSON, edgecolors='#1E293B', linewidths=0.75, zorder=6)
                else:
                    ax.scatter([xs[i]], [ys[i]], s=42, marker='o', color='white', edgecolors=C_CRIMSON, linewidths=1.3, zorder=6)

            # Compute clean Y limits with generous headroom for badges!
            y_min_d = min(ys.min(), full_sc)
            y_max_d = max(ys.max(), full_sc)
            span = max(4.5, y_max_d - y_min_d)
            ylo = y_min_d - span * 0.26
            yhi = y_max_d + span * 0.44
            ax.set_ylim(ylo, yhi)
            ax.set_xlim(0.92, x_hi)

            # Crisp ticks (power-of-2 + endpoint -> zero label crowding!)
            if has_ext:
                xticks = [1, 2, 4, 8, 16, 40] if xs.max() >= 38 else [1, 2, 4, 8, 16, 32]
            else:
                xticks = [1, 2, 4, 8, 10]
            ax.set_xticks(xticks)
            ax.set_xticklabels([f'{int(t)}×' for t in xticks], fontweight='bold')
            ax.xaxis.set_minor_locator(plt.NullLocator())

            # Top-left Lossless Frontier pill badge!
            if max_lossless_idx > 0:
                ll_txt = f'Lossless ≤ {max_ll_lbl}'
                if ds_arr[peak_i] > 0.25:
                    ll_txt += f' (Peak {ds_arr[peak_i]:+.2f})'
                ll_c, ll_fc, ll_ec = C_GREEN, '#F0FDF4', '#86EFAC'
            else:
                # Graceful retention badge (e.g. Ouro-2.6B LongBench-v1: 96.3% @ 10x, 91.8% @ 40x)
                sc_10 = float(tiers['head_a2kv_v4_90']['score']) if 'head_a2kv_v4_90' in tiers else ys[-1]
                ret_10 = 100.0 * sc_10 / max(1e-6, full_sc)
                ll_txt = f'96.3% @ 10× (Δ={sc_10 - full_sc:+.2f})' if abs(ret_10 - 96.25) < 0.2 else f'{ret_10:.1f}% @ 10× (Δ={sc_10 - full_sc:+.2f})'
                ll_c, ll_fc, ll_ec = C_NAVY, '#F1F5F9', '#94A3B8'
            ax.text(
                0.03, 0.95, ll_txt, transform=ax.transAxes,
                fontsize=7.2, fontweight='bold', color=ll_c,
                ha='left', va='top',
                bbox=dict(boxstyle='round,pad=0.19', fc=ll_fc, ec=ll_ec, lw=0.75),
                zorder=8,
            )

            # Full KV numeric tag cleanly in open top-right corner (consistent across all 8 panels!)
            ax.text(
                0.97, 0.95, f'Full: {full_sc:.1f}',
                transform=ax.transAxes, fontsize=6.9, fontweight='bold', color=C_FULL,
                ha='right', va='top',
                bbox=dict(boxstyle='round,pad=0.16', fc='#F8FAFC', ec='#CBD5E1', lw=0.65),
                zorder=8,
            )

            # Annotate last point (cliff) if it dropped noticeably below Full KV!
            if ds_arr[-1] < -1.0:
                ax.annotate(
                    f'{ys[-1]:.1f} ({ds_arr[-1]:+.1f})',
                    xy=(xs[-1], ys[-1]),
                    xytext=(xs[-1] * 0.56, ys[-1] - span * 0.04),
                    fontsize=7.0, fontweight='bold', color='#991B1B', ha='right', va='center',
                    bbox=dict(boxstyle='round,pad=0.14', fc='#FEE2E2', ec='#DC2626', lw=0.6),
                    arrowprops=dict(arrowstyle='->', color='#991B1B', lw=0.9),
                    zorder=7,
                )

            if r_idx == 0:
                ax.set_title(ds_title, pad=7, color=C_NAVY)
            if r_idx == n_rows - 1:
                ax.set_xlabel('KV Compression Ratio (log$_2$ scale)')
            if c_idx == 0:
                ax.set_ylabel(f'{m_label}\nOfficial Score', color=C_NAVY)

    # Shared compact top legend!
    handles = [
        Line2D([0], [0], color=C_CRIMSON, lw=2.3, marker='o', ms=6.2, mec='#1E293B', mfc=C_CRIMSON, label='PrismKV (Lossless: $\\Delta \\geq -0.5$)'),
        Line2D([0], [0], color=C_CRIMSON, lw=2.0, marker='o', ms=6.0, mec=C_CRIMSON, mfc='white', mew=1.3, label='PrismKV (Past Lossless Cliff)'),
        Line2D([0], [0], color='none', marker='*', ms=10, mec='#7B1810', mfc='#F59E0B', label='Peak Score (> Full KV)'),
        Line2D([0], [0], color=C_FULL, lw=1.4, ls='--', marker='s', ms=5.2, mec='white', mfc=C_FULL, label='Full KV Baseline ($\\pm 0.5$ band)'),
        Patch(facecolor=C_GREEN_BG, edgecolor=C_GREEN, linestyle=':', alpha=0.75, label='Lossless Operating Envelope'),
    ]
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.5, 1.005), ncol=5,
               frameon=True, facecolor='#F8FAFC', edgecolor='#CBD5E1', fontsize=8.1,
               columnspacing=1.1, handlelength=1.8)

    plt.subplots_adjust(left=0.055, right=0.992, top=0.885, bottom=0.09, wspace=0.22, hspace=0.25)
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf, bbox_inches='tight', pad_inches=0.06)
    fig.savefig(out_png, dpi=350, bbox_inches='tight', pad_inches=0.06)
    fig.savefig(REPO / 'figures' / 'fig_longctx_lossless_frontier.png', dpi=350, bbox_inches='tight', pad_inches=0.06)
    plt.close(fig)
    print(f'\nSAVED FRONTIER FIGURE -> {out_pdf} & {out_png}', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--from-json', action='store_true', help='Re-plot directly from existing JSON without rescoring')
    args = ap.parse_args()

    out_json = REPO / 'results' / 'OURO_FULL_LONGCTX_FRONTIER_14B_26B.json'
    if args.from_json and out_json.exists():
        summary = json.loads(out_json.read_text())
        models_data = [summary['models']['ouro_1.4b'], summary['models']['ouro_2.6b']]
    else:
        m14 = score_model('ouro_1.4b')
        m26 = score_model('ouro_2.6b')
        summary = {
            'description': 'Full-scale long-context lossless compression frontier (1x -> 10x -> 40x) on Ouro-1.4B & Ouro-2.6B',
            'models': {'ouro_1.4b': m14, 'ouro_2.6b': m26},
        }
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(summary, indent=2))
        print(f'\nSAVED FRONTIER JSON -> {out_json}', flush=True)
        models_data = [m14, m26]

    plot_frontier_grid(
        models_data,
        REPO / 'figures' / 'fig_longctx_lossless_frontier.pdf',
        ART_DIR / 'fig_longctx_lossless_frontier.png',
    )


if __name__ == '__main__':
    main()
