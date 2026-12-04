"""Merge & Plot Multi-Model (Ouro-1.4B & Ouro-2.6B) x 3 Long-Context Benchmarks
(RULER, LongBench-v1, LongBench-v2) Hardware Serving Results on Single A100-40GB.

Exact LoopCache Fig. 8-style multi-panel architecture upgraded to:
  - Microsoft Aptos typography (real TTF embedded, zero fallback warnings)
  - User's 8-color Emerald-Forest & Ocean-Cerulean palette
  - Quality-Matched Near-Lossless Frontier operating points from Section 4.2:
      Ouro-1.4B: RULER (5.7x), LongBench-v1 (20x), LongBench-v2 (40x)
      Ouro-2.6B: RULER (6.7x), LongBench-v1 (8x),  LongBench-v2 (40x)
  - Baselines: Full KV (1x), LoopKV-M, FlashLoop (FTS 2x omitted from plots per user request)

Produces TWO publication-grade vector figures + canonical merged JSON:
  1. `fig_hw_2model_3bench_norm.{pdf,png}`    — Normalized to Full KV (1x) + shaded Full KV OOM unlocked callouts
  2. `fig_hw_2model_3bench_full64k.{pdf,png}` — Full 4K–64K raw Decoding Throughput (tok/s) & Max Concurrency (B_max)
                                                with exact `x Full KV` badges and crimson OOM markers
"""
import json
import math
import shutil
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from matplotlib.patches import FancyBboxPatch, Patch
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MaxNLocator

# Register Microsoft Aptos TrueType fonts explicitly
APTOS_DIR = Path.home() / '.local' / 'share' / 'fonts' / 'aptos'
if APTOS_DIR.exists():
    for ttf in sorted(APTOS_DIR.glob('*.ttf')):
        fm.fontManager.addfont(str(ttf))

ROOT = Path('/home/manager/A_liyanmin/Project/PrismKV')
RAW_DIR = ROOT / 'results' / 'hw_2model_3bench'
MERGED_JSON = ROOT / 'results' / 'HW_2MODEL_3BENCH_THROUGHPUT_CONCURRENCY.json'
FIG_DIR = ROOT / 'figures'
ART_DIR = Path('/home/manager/.gemini/antigravity-cli/brain/a71594ef-df43-4e01-ba47-69bc408cc56c')
FIG_DIR.mkdir(parents=True, exist_ok=True)
ART_DIR.mkdir(parents=True, exist_ok=True)

# ==============================================================================
# USER'S EXACT 8-COLOR EMERALD-FOREST & OCEAN-CERULEAN PALETTE
# ==============================================================================
C_OBS    = '#091413'   # Obsidian Pine
C_FOREST = '#285A48'   # Deep Forest Emerald
C_JADE   = '#408A71'   # Botanical Jade
C_MINT   = '#B0E4CC'   # Soft Mint Mist

C_OCEAN  = '#093C5D'   # Deep Midnight Ocean
C_STEEL  = '#3B7597'   # Steel Cerulean
C_AQUA   = '#6FD1D7'   # Bright Aqua Cyan
C_NEON   = '#5DF8D8'   # Luminous Mint-Cyan

# Subtle harmonized neutral tints + restrained alert for OOM only
BG_PANEL = '#FBFEFD'
BG_OOM   = '#FDF2F2'
C_OOM    = '#B93838'
C_GRID   = '#D9E8E5'
C_MUTED  = '#3A5357'

plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Aptos', 'Aptos Display', 'DejaVu Sans'],
    'mathtext.fontset': 'custom',
    'mathtext.rm': 'Aptos',
    'mathtext.it': 'Aptos:italic',
    'mathtext.bf': 'Aptos:bold',
    'mathtext.cal': 'Aptos Serif:italic',
    'mathtext.default': 'it',
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
    'axes.edgecolor': '#89A8A4',
    'axes.linewidth': 0.85,
})

# Exact quality-matched near-lossless frontier operating points (verified in Section 4.2)
FRONTIER_SPEC = {
    'ouro_1.4b': {
        'label': 'Ouro-1.4B (24L, R=4)',
        'hdr_color': C_OCEAN,
        'datasets': {
            'ruler': dict(
                title='RULER',
                tier='prismkv_825',
                ratio_label='5.7×',
                quality_note='+0.29 / +0.42',
                source_file='ouro_1.4b_ruler.json',
            ),
            'longbench_v1': dict(
                title='LongBench-v1',
                tier='prismkv_95',
                ratio_label='20×',
                quality_note='-0.05 (lossless)',
                source_file='frontier_14b_lbv1_20x.json',
            ),
            'longbench_v2': dict(
                title='LongBench-v2',
                tier='prismkv_975',
                ratio_label='40×',
                quality_note='+2.28 vs Full',
                source_file='frontier_14b_lbv2_40x.json',
            ),
        },
    },
    'ouro_2.6b': {
        'label': 'Ouro-2.6B (48L, R=4)',
        'hdr_color': C_FOREST,
        'datasets': {
            'ruler': dict(
                title='RULER',
                tier='prismkv_85',
                ratio_label='6.7×',
                quality_note='+0.34 / +1.22',
                source_file='frontier_26b_ruler_67x.json',
            ),
            'longbench_v1': dict(
                title='LongBench-v1',
                tier='prismkv_875',
                ratio_label='8×',
                quality_note='96.9% ret.',
                source_file='ouro_2.6b_longbench_v1.json',
            ),
            'longbench_v2': dict(
                title='LongBench-v2',
                tier='prismkv_975',
                ratio_label='40×',
                quality_note='+1.70 vs Full',
                source_file='frontier_26b_lbv2_40x.json',
            ),
        },
    },
}

CTX_KEYS = ['4096', '8192', '16384', '32768', '65536']
CTX_LABELS = ['4K', '8K', '16K', '32K', '64K']


def merge_all_results() -> dict:
    """Merge all 10 per-worker JSON files into one canonical verified JSON."""
    merged = {
        'description': (
            'Single A100-SXM4-40GB real CUDA-Graph serving benchmark across Ouro-1.4B (24L) and '
            'Ouro-2.6B (48L), 3 long-context benchmarks (RULER, LongBench-v1, LongBench-v2), '
            'and 5 native context lengths (4K-64K). PrismKV is evaluated at each (model, benchmark) '
            'verified near-lossless frontier compression ratio from Section 4.2 (plus fixed 4x/5.7x/8x).'
        ),
        'hardware': 'Single NVIDIA A100-SXM4-40GB',
        'contexts': CTX_KEYS,
        'models': {},
    }

    for mkey, mspec in FRONTIER_SPEC.items():
        base_file = RAW_DIR / f'{mkey}_ruler.json'
        base_data = json.loads(base_file.read_text())
        m_out = {
            'label': mspec['label'],
            'num_layers': base_data['meta']['num_layers'],
            'num_loops': base_data['meta']['num_loops'],
            'baselines': {},
            'datasets': {},
        }

        # Content-invariant baselines (Full KV from native CUDA BF16; LoopKV-M & FlashLoop from native sm_80 CUDA C++!)
        cuda_base_file = RAW_DIR / f'cuda_baselines_{mkey}.json'
        cuda_base_data = json.loads(cuda_base_file.read_text()) if cuda_base_file.exists() else None
        for ck in CTX_KEYS:
            m_out['baselines'][ck] = {}
            for bk in ('full_kv', 'fts_50', 'loopkv_m', 'flashloop'):
                if cuda_base_data is not None and bk in ('loopkv_m', 'flashloop') and ck in cuda_base_data['results']:
                    entry = dict(cuda_base_data['results'][ck][bk])
                    entry['kernel'] = 'native_sm80_cuda_cpp'
                else:
                    entry = dict(base_data['results'][ck][bk])
                entry.pop('batch_curve', None)
                m_out['baselines'][ck][bk] = entry

        # Per-dataset PrismKV measurements (fixed 4x/5.7x/8x + exact lossless frontier tier!)
        for dkey, dspec in mspec['datasets'].items():
            main_d = json.loads((RAW_DIR / f'{mkey}_{dkey}.json').read_text())
            front_d = json.loads((RAW_DIR / dspec['source_file']).read_text())
            ftier = dspec['tier']

            ds_out = {
                'title': dspec['title'],
                'frontier_tier': ftier,
                'frontier_ratio': dspec['ratio_label'],
                'quality_note': dspec['quality_note'],
                'contexts': {},
            }

            for ck in CTX_KEYS:
                fk = m_out['baselines'][ck]['full_kv']
                fk_tok = fk['peak_tok_s'] if fk['status'] == 'OK' else 0.0
                fk_bmax = fk['b_max'] if fk['status'] == 'OK' else 0

                ctx_entry = {}
                # Copy baselines into each dataset context for self-contained access
                for bk in ('full_kv', 'loopkv_m', 'flashloop'):
                    e = dict(m_out['baselines'][ck][bk])
                    e['speedup_vs_full'] = round(e['peak_tok_s'] / fk_tok, 2) if (fk_tok > 0 and e['status'] == 'OK') else None
                    e['conc_mult_vs_full'] = round(e['b_max'] / fk_bmax, 2) if (fk_bmax > 0 and e['status'] == 'OK') else None
                    ctx_entry[bk] = e

                # Copy PrismKV fixed tiers from main dataset file
                for tk in ('prismkv_75', 'prismkv_825', 'prismkv_875'):
                    if tk in main_d['results'][ck]:
                        e = dict(main_d['results'][ck][tk])
                        e.pop('batch_curve', None)
                        e['speedup_vs_full'] = round(e['peak_tok_s'] / fk_tok, 2) if (fk_tok > 0 and e['status'] == 'OK') else None
                        e['conc_mult_vs_full'] = round(e['b_max'] / fk_bmax, 2) if (fk_bmax > 0 and e['status'] == 'OK') else None
                        ctx_entry[tk] = e

                # Copy exact lossless frontier tier
                fe = dict(front_d['results'][ck][ftier])
                fe.pop('batch_curve', None)
                fe['tier_name'] = ftier
                fe['ratio_label'] = dspec['ratio_label']
                fe['speedup_vs_full'] = round(fe['peak_tok_s'] / fk_tok, 2) if (fk_tok > 0 and fe['status'] == 'OK') else None
                fe['conc_mult_vs_full'] = round(fe['b_max'] / fk_bmax, 2) if (fk_bmax > 0 and fe['status'] == 'OK') else None
                ctx_entry['prismkv_frontier'] = fe

                ds_out['contexts'][ck] = ctx_entry
            m_out['datasets'][dkey] = ds_out
        merged['models'][mkey] = m_out

    MERGED_JSON.write_text(json.dumps(merged, indent=2))
    print(f'[MERGED] Wrote canonical JSON -> {MERGED_JSON}')
    return merged


def fmt_short(v: float) -> str:
    if v >= 1000:
        return f'{v/1000:.1f}k'
    if v >= 100:
        return f'{v:.0f}'
    if v >= 10:
        return f'{v:.1f}'
    return f'{v:.2f}' if v < 3 else f'{v:.1f}'


def fmt_mult(v: float) -> str:
    if v >= 10:
        return f'{v:.1f}×'
    return f'{v:.1f}×'


def draw_model_headers(fig, axes_row0):
    """Draw LoopCache-style overarching model banners cleanly spanning each model's 3 benchmark columns."""
    for m_idx, (mkey, col_slice) in enumerate([('ouro_1.4b', (0, 2)), ('ouro_2.6b', (3, 5))]):
        mspec = FRONTIER_SPEC[mkey]
        pos_l = axes_row0[col_slice[0]].get_position()
        pos_r = axes_row0[col_slice[1]].get_position()
        x0, x1 = pos_l.x0, pos_r.x1
        y_top = pos_l.y1 + 0.056
        h = 0.036

        # Rounded banner pill
        rect = FancyBboxPatch(
            (x0, y_top), x1 - x0, h,
            boxstyle='round,pad=0.002,rounding_size=0.007',
            transform=fig.transFigure,
            facecolor=mspec['hdr_color'], edgecolor='none', zorder=10,
        )
        fig.patches.append(rect)
        # Crisp luminous neon hairline along bottom edge of banner
        hair = FancyBboxPatch(
            (x0 + 0.004, y_top + 0.0012), (x1 - x0) - 0.008, 0.0028,
            boxstyle='square,pad=0',
            transform=fig.transFigure,
            facecolor=C_NEON, edgecolor='none', zorder=11,
        )
        fig.patches.append(hair)
        fig.text(
            0.5 * (x0 + x1), y_top + h * 0.54,
            mspec['label'],
            ha='center', va='center', color='white',
            fontsize=11.5, fontweight='bold', zorder=12,
        )


def plot_normalized_loopcache_style(data: dict):
    """Figure 1: Normalized to Full KV (1x) — Exact LoopCache Fig. 8 Architecture!
    Row 1: Decoding Throughput Speedup over Full KV (x)
    Row 2: Max Concurrency Multiplier over Full KV (x)
    Includes crisp shaded `Full KV OOM` unlocked-metric zones at 64K (1.4B) and 32K/64K (2.6B).
    """
    fig = plt.figure(figsize=(16.4, 7.0), facecolor='white')

    # 2 rows x 6 cols with wider middle gap separating Ouro-1.4B (cols 0-2) and Ouro-2.6B (cols 3-5)
    gs = fig.add_gridspec(
        2, 7,
        width_ratios=[1.0, 1.0, 1.0, 0.16, 1.0, 1.0, 1.0],
        height_ratios=[1.0, 1.0],
        left=0.056, right=0.990, top=0.815, bottom=0.095,
        wspace=0.25, hspace=0.28,
    )
    col_map = [0, 1, 2, 4, 5, 6]
    axes = np.empty((2, 6), dtype=object)
    for r in range(2):
        for c in range(6):
            axes[r, c] = fig.add_subplot(gs[r, col_map[c]])

    # 3 crisp bars per context: LoopKV-M, FlashLoop, PrismKV (Lossless Frontier) vs Full KV = 1x dashed line
    BAR_METHODS = [
        ('loopkv_m',         'LoopKV-M',  C_MINT,   C_FOREST, 0.9),
        ('flashloop',        'FlashLoop', C_AQUA,   C_OCEAN,  0.9),
        ('prismkv_frontier', 'PrismKV',   C_OCEAN,  C_OBS,    1.0),
    ]

    panels = [
        ('ouro_1.4b', 'ruler'),
        ('ouro_1.4b', 'longbench_v1'),
        ('ouro_1.4b', 'longbench_v2'),
        ('ouro_2.6b', 'ruler'),
        ('ouro_2.6b', 'longbench_v1'),
        ('ouro_2.6b', 'longbench_v2'),
    ]

    bar_w = 0.245
    offsets = [-bar_w, 0.0, bar_w]

    for c_idx, (mkey, dkey) in enumerate(panels):
        ds = data['models'][mkey]['datasets'][dkey]
        is_26b = (mkey == 'ouro_2.6b')
        hero_fc = C_OCEAN if not is_26b else C_FOREST
        hero_ec = C_OBS

        for r_idx, (metric_key, raw_key, row_unit) in enumerate([
            ('speedup_vs_full',   'peak_tok_s', 'tok/s'),
            ('conc_mult_vs_full', 'b_max',      'B'),
        ]):
            ax = axes[r_idx, c_idx]
            ax.set_facecolor(BG_PANEL)

            xs = np.arange(len(CTX_KEYS))
            feasible_vals = []
            oom_cols = []

            for xi, ck in enumerate(CTX_KEYS):
                c_obj = ds['contexts'][ck]
                if c_obj['full_kv']['status'] != 'OK':
                    oom_cols.append(xi)
                else:
                    for mk, _, _, _, _ in BAR_METHODS:
                        v = c_obj[mk].get(metric_key)
                        if v is not None:
                            feasible_vals.append(v)

            ymax = max(feasible_vals) if feasible_vals else 5.0
            # Clean headroom for value labels + OOM ribbon
            y_top = ymax * 1.28 if ymax < 25 else ymax * 1.24
            if y_top < 3.5:
                y_top = 3.5

            ax.set_xlim(-0.55, len(CTX_KEYS) - 0.45)
            ax.set_ylim(0, y_top)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))

            # Subtle horizontal grid
            ax.yaxis.grid(True, linestyle='-', color=C_GRID, linewidth=0.65, zorder=0)
            ax.set_axisbelow(True)

            # Dashed Full KV (1x) reference line
            ax.axhline(1.0, color=C_OBS, linestyle='--', linewidth=1.15, alpha=0.82, zorder=2)

            # Draw shaded Full KV OOM region + unlocked raw metric badges
            if oom_cols:
                x_oom0 = min(oom_cols) - 0.46
                x_oom1 = max(oom_cols) + 0.46
                ax.axvspan(x_oom0, x_oom1, facecolor=BG_OOM, edgecolor='none', alpha=0.88, zorder=1)
                ax.axvline(x_oom0, color=C_OOM, linestyle=':', linewidth=1.0, alpha=0.78, zorder=2)
                # Top OOM ribbon label (2-line for narrow 1-col band so it NEVER overflows right spine!)
                oom_lbl = 'Full KV\nOOM' if len(oom_cols) == 1 else 'Full KV OOM'
                ax.text(
                    0.5 * (x_oom0 + x_oom1), y_top * 0.96,
                    oom_lbl,
                    ha='center', va='top', fontsize=7.2 if len(oom_cols) == 1 else 7.6,
                    fontweight='bold', color=C_OOM, linespacing=1.02, zorder=6,
                )

                for xi in oom_cols:
                    ck = CTX_KEYS[xi]
                    c_obj = ds['contexts'][ck]
                    pv = c_obj['prismkv_frontier'][raw_key]
                    fv = c_obj['flashloop'][raw_key]
                    lv = c_obj['loopkv_m'][raw_key]

                    if r_idx == 0:
                        p_txt = f'{pv:.0f}' if pv >= 100 else f'{pv:.1f}'
                        f_txt = f'{fv:.0f}' if fv >= 100 else f'{fv:.1f}'
                        l_txt = f'{lv:.0f}' if lv >= 100 else f'{lv:.1f}'
                        unit_s = 'tok/s'
                    else:
                        p_txt = f'B={int(pv)}'
                        f_txt = f'B={int(fv)}'
                        l_txt = f'B={int(lv)}'
                        unit_s = ''

                    # Hero PrismKV pill
                    ax.text(
                        xi, y_top * 0.61,
                        f'Prism\n{p_txt}' + (f'\n{unit_s}' if unit_s else ''),
                        ha='center', va='center', fontsize=7.2, fontweight='bold', color='white',
                        linespacing=1.1,
                        bbox=dict(boxstyle='round,pad=0.26,rounding_size=0.22',
                                  facecolor=hero_fc, edgecolor=hero_ec, linewidth=0.85),
                        zorder=7,
                    )
                    # Baselines compact comparison below
                    ax.text(
                        xi, y_top * 0.22,
                        f'FL: {f_txt}\nLK: {l_txt}',
                        ha='center', va='center', fontsize=6.5, color=C_MUTED,
                        linespacing=1.15,
                        bbox=dict(boxstyle='round,pad=0.20,rounding_size=0.18',
                                  facecolor='white', edgecolor='#C7D8D6', linewidth=0.7),
                        zorder=6,
                    )

            # Plot exact normalized bars on all Full KV-feasible contexts
            for m_i, (mk, mlabel, fc, ec, lw) in enumerate(BAR_METHODS):
                bar_fc = hero_fc if mk == 'prismkv_frontier' else fc
                bar_ec = hero_ec if mk == 'prismkv_frontier' else ec
                for xi, ck in enumerate(CTX_KEYS):
                    if xi in oom_cols:
                        continue
                    val = ds['contexts'][ck][mk].get(metric_key)
                    if val is None:
                        continue
                    bx = xi + offsets[m_i]
                    ax.bar(
                        bx, val, width=bar_w * 0.92,
                        facecolor=bar_fc, edgecolor=bar_ec, linewidth=lw,
                        zorder=4 if mk == 'prismkv_frontier' else 3,
                    )
                    # Crisp luminous top highlight cap on PrismKV hero bars
                    if mk == 'prismkv_frontier':
                        cap_h = y_top * 0.018
                        ax.bar(
                            bx, cap_h, bottom=max(0, val - cap_h), width=bar_w * 0.84,
                            facecolor=C_NEON, edgecolor='none', zorder=5,
                        )
                        # Check if FlashLoop neighbor bar is taller; if so place crisp white halo cleanly
                        fl_v = ds['contexts'][ck]['flashloop'].get(metric_key) or 0.0
                        y_lbl = val + y_top * 0.025
                        x_lbl = bx + (0.04 if fl_v > val else -0.02 if xi == (min(oom_cols) - 1 if oom_cols else -99) else 0.0)
                        ax.text(
                            x_lbl, y_lbl, fmt_mult(val),
                            ha='center', va='bottom', fontsize=7.3, fontweight='bold',
                            color=hero_fc,
                            bbox=dict(boxstyle='round,pad=0.07', facecolor='white', edgecolor='none', alpha=0.86),
                            zorder=8,
                        )

            # Clean ticks & spines
            ax.set_xticks(xs)
            ax.set_xticklabels(CTX_LABELS, fontsize=8.8, fontweight='bold', color=C_OBS)
            ax.tick_params(axis='y', labelsize=8.4, colors=C_OBS)
            ax.tick_params(axis='x', length=2.5, pad=2.5)
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}×'))
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)

            # Column title on Row 0 only (Benchmark Name + Frontier Compression Ratio pill!)
            if r_idx == 0:
                ax.set_title(
                    f"{ds['title']}  (PrismKV {ds['frontier_ratio']})",
                    fontsize=9.8, fontweight='bold', color=C_OBS, pad=7.5,
                )

            # Y-axis label on leftmost column of each row
            if c_idx == 0:
                ylabel = 'Throughput Speedup\n(vs. Full KV = 1×)' if r_idx == 0 else 'Concurrency Gain\n($B_{\\max}$ vs. Full KV = 1×)'
                ax.set_ylabel(ylabel, fontsize=9.8, fontweight='bold', color=C_OBS, labelpad=6)

    # Model super-headers across cols 0-2 and cols 3-5
    draw_model_headers(fig, axes[0])

    # Shared top legend (clean single horizontal row right above model banners)
    legend_handles = [
        Line2D([0], [0], color=C_OBS, linestyle='--', linewidth=1.35, label='Full KV (1× baseline)'),
        Patch(facecolor=C_MINT, edgecolor=C_FOREST, linewidth=0.9, label='LoopKV-M'),
        Patch(facecolor=C_AQUA, edgecolor=C_OCEAN, linewidth=0.9, label='FlashLoop'),
        Patch(facecolor=C_OCEAN, edgecolor=C_OBS, linewidth=1.0, label='PrismKV (Ouro-1.4B Frontier: 5.7× / 20× / 40×)'),
        Patch(facecolor=C_FOREST, edgecolor=C_OBS, linewidth=1.0, label='PrismKV (Ouro-2.6B Frontier: 6.7× / 8× / 40×)'),
    ]
    fig.legend(
        handles=legend_handles, loc='upper center', bbox_to_anchor=(0.52, 0.992),
        ncol=5, frameon=True, facecolor='#F6FBFA', edgecolor='#BFD7D3',
        fontsize=8.6, handlelength=1.7, columnspacing=1.25, borderpad=0.42,
    )

    # Shared X-axis label
    fig.text(
        0.52, 0.022,
        'Context Length (tokens)  —  Single NVIDIA A100-SXM4-40GB  |  Shaded region indicates Full KV OOM (raw single-GPU unlocked tok/s & $B_{\\max}$ shown)',
        ha='center', va='center', fontsize=9.2, fontweight='bold', color=C_MUTED,
    )

    for ext in ('pdf', 'png'):
        p = FIG_DIR / f'fig_hw_2model_3bench_norm.{ext}'
        fig.savefig(p, dpi=350 if ext == 'png' else None)
    shutil.copy2(FIG_DIR / 'fig_hw_2model_3bench_norm.png', ART_DIR / 'fig_hw_2model_3bench_norm.png')
    plt.close(fig)
    print(f'[SAVED] {FIG_DIR / "fig_hw_2model_3bench_norm.pdf"} & .png')


def plot_full64k_raw_with_speedup_badges(data: dict):
    """Figure 2: All 5 Contexts (4K -> 64K) Direct Raw Decoding Throughput (tok/s) & Max Concurrency (B_max)
    on clean log Y-axis so EVERY length including 64K has direct height bars, crimson `OOM` tags on Full KV,
    and bold `x` normalized speedup / concurrency badges directly over PrismKV!
    """
    fig = plt.figure(figsize=(16.4, 7.0), facecolor='white')
    gs = fig.add_gridspec(
        2, 7,
        width_ratios=[1.0, 1.0, 1.0, 0.16, 1.0, 1.0, 1.0],
        height_ratios=[1.0, 1.0],
        left=0.056, right=0.990, top=0.815, bottom=0.095,
        wspace=0.25, hspace=0.28,
    )
    col_map = [0, 1, 2, 4, 5, 6]
    axes = np.empty((2, 6), dtype=object)
    for r in range(2):
        for c in range(6):
            axes[r, c] = fig.add_subplot(gs[r, col_map[c]])

    BAR_METHODS = [
        ('full_kv',          'Full KV',   '#6B7F82', C_OBS,    0.85),
        ('loopkv_m',         'LoopKV-M',  C_MINT,    C_FOREST, 0.85),
        ('flashloop',        'FlashLoop', C_AQUA,    C_OCEAN,  0.85),
        ('prismkv_frontier', 'PrismKV',   C_OCEAN,   C_OBS,    1.0),
    ]

    panels = [
        ('ouro_1.4b', 'ruler'),
        ('ouro_1.4b', 'longbench_v1'),
        ('ouro_1.4b', 'longbench_v2'),
        ('ouro_2.6b', 'ruler'),
        ('ouro_2.6b', 'longbench_v1'),
        ('ouro_2.6b', 'longbench_v2'),
    ]

    bar_w = 0.195
    offsets = [-1.5 * bar_w, -0.5 * bar_w, 0.5 * bar_w, 1.5 * bar_w]

    for c_idx, (mkey, dkey) in enumerate(panels):
        ds = data['models'][mkey]['datasets'][dkey]
        is_26b = (mkey == 'ouro_2.6b')
        hero_fc = C_OCEAN if not is_26b else C_FOREST

        for r_idx, (raw_key, norm_key) in enumerate([
            ('peak_tok_s', 'speedup_vs_full'),
            ('b_max',      'conc_mult_vs_full'),
        ]):
            ax = axes[r_idx, c_idx]
            ax.set_facecolor(BG_PANEL)
            xs = np.arange(len(CTX_KEYS))

            vals_pos = []
            for ck in CTX_KEYS:
                for mk, _, _, _, _ in BAR_METHODS:
                    v = ds['contexts'][ck][mk][raw_key]
                    if v and v > 0:
                        vals_pos.append(v)

            ax.set_yscale('log')
            if r_idx == 0:
                ymin = 2.8 if is_26b else 7.5
                ymax = max(vals_pos) * 3.4
            else:
                ymin = 0.62
                ymax = max(vals_pos) * 3.4

            ax.set_xlim(-0.55, len(CTX_KEYS) - 0.45)
            ax.set_ylim(ymin, ymax)
            ax.yaxis.grid(True, which='major', linestyle='-', color=C_GRID, linewidth=0.65, zorder=0)
            ax.set_axisbelow(True)

            # Soft background band for Full KV OOM columns
            for xi, ck in enumerate(CTX_KEYS):
                if ds['contexts'][ck]['full_kv']['status'] != 'OK':
                    ax.axvspan(xi - 0.44, xi + 0.44, facecolor=BG_OOM, alpha=0.72, zorder=1)

            for m_i, (mk, _, fc, ec, lw) in enumerate(BAR_METHODS):
                bar_fc = hero_fc if mk == 'prismkv_frontier' else fc
                for xi, ck in enumerate(CTX_KEYS):
                    entry = ds['contexts'][ck][mk]
                    bx = xi + offsets[m_i]
                    if entry['status'] != 'OK' or entry[raw_key] <= 0:
                        if mk == 'full_kv':
                            ax.text(
                                bx, ymin * 1.15, 'OOM',
                                ha='center', va='bottom', rotation=90,
                                fontsize=7.0, fontweight='bold', color=C_OOM, zorder=6,
                            )
                        continue
                    v = entry[raw_key]
                    ax.bar(
                        bx, v, width=bar_w * 0.92,
                        facecolor=bar_fc, edgecolor=ec, linewidth=lw,
                        zorder=4 if mk == 'prismkv_frontier' else 3,
                    )
                    if mk == 'prismkv_frontier':
                        norm_v = entry.get(norm_key)
                        if norm_v is not None:
                            lbl = fmt_mult(norm_v)
                            lcol = hero_fc
                        else:
                            lbl = (f'{v:.0f}' if v >= 100 else f'{v:.0f}') if r_idx == 0 else f'B={int(v)}'
                            lcol = C_OOM
                        fl_v = ds['contexts'][ck]['flashloop'][raw_key] or 0.0
                        mult_y = 1.24 if (fl_v > v) else 1.15
                        ax.text(
                            bx + (0.04 if fl_v > v else 0.0), v * mult_y, lbl,
                            ha='center', va='bottom', fontsize=6.9, fontweight='bold',
                            color=lcol,
                            bbox=dict(boxstyle='round,pad=0.06', facecolor='white', edgecolor='none', alpha=0.86),
                            zorder=8,
                        )

            ax.set_xticks(xs)
            ax.set_xticklabels(CTX_LABELS, fontsize=8.8, fontweight='bold', color=C_OBS)
            ax.tick_params(axis='y', labelsize=8.2, colors=C_OBS)
            ax.tick_params(axis='x', length=2.5, pad=2.5)
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{int(v)}' if v >= 1 else ''))
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)

            if r_idx == 0:
                ax.set_title(
                    f"{ds['title']}  (PrismKV {ds['frontier_ratio']})",
                    fontsize=9.8, fontweight='bold', color=C_OBS, pad=7.5,
                )
            if c_idx == 0:
                ylabel = 'Decoding Throughput\n(tok/s, log scale)' if r_idx == 0 else 'Max Concurrency\n($B_{\\max}$, log scale)'
                ax.set_ylabel(ylabel, fontsize=9.8, fontweight='bold', color=C_OBS, labelpad=6)

    draw_model_headers(fig, axes[0])

    legend_handles = [
        Patch(facecolor='#6B7F82', edgecolor=C_OBS, linewidth=0.85, label='Full KV (1×)'),
        Patch(facecolor=C_MINT, edgecolor=C_FOREST, linewidth=0.85, label='LoopKV-M'),
        Patch(facecolor=C_AQUA, edgecolor=C_OCEAN, linewidth=0.85, label='FlashLoop'),
        Patch(facecolor=C_OCEAN, edgecolor=C_OBS, linewidth=1.0, label='PrismKV (Ouro-1.4B Frontier: 5.7× / 20× / 40×)'),
        Patch(facecolor=C_FOREST, edgecolor=C_OBS, linewidth=1.0, label='PrismKV (Ouro-2.6B Frontier: 6.7× / 8× / 40×)'),
    ]
    fig.legend(
        handles=legend_handles, loc='upper center', bbox_to_anchor=(0.52, 0.992),
        ncol=5, frameon=True, facecolor='#F6FBFA', edgecolor='#BFD7D3',
        fontsize=8.6, handlelength=1.6, columnspacing=1.2, borderpad=0.42,
    )
    fig.text(
        0.52, 0.022,
        'Context Length (tokens)  —  Single A100-40GB  |  Labels above PrismKV show exact speedup / $B_{\\max}$ gain over Full KV (crimson = unlocked beyond Full KV OOM)',
        ha='center', va='center', fontsize=9.0, fontweight='bold', color=C_MUTED,
    )

    for ext in ('pdf', 'png'):
        p = FIG_DIR / f'fig_hw_2model_3bench_full64k.{ext}'
        fig.savefig(p, dpi=350 if ext == 'png' else None)
    shutil.copy2(FIG_DIR / 'fig_hw_2model_3bench_full64k.png', ART_DIR / 'fig_hw_2model_3bench_full64k.png')
    plt.close(fig)
    print(f'[SAVED] {FIG_DIR / "fig_hw_2model_3bench_full64k.pdf"} & .png')


def print_markdown_summary(data: dict):
    """Print complete Section 4.3 Markdown summary tables for direct paper writing."""
    for mkey in ('ouro_1.4b', 'ouro_2.6b'):
        m = data['models'][mkey]
        print(f'\n==================== {m["label"]} ====================')
        for dkey in ('ruler', 'longbench_v1', 'longbench_v2'):
            ds = m['datasets'][dkey]
            print(f'\n--- {ds["title"]} (PrismKV Frontier = {ds["frontier_ratio"]}, {ds["quality_note"]}) ---')
            print('| Ctx | Full KV (tok/s / B) | LoopKV-M (tok/s / B) | FlashLoop (tok/s / B) | PrismKV Frontier (tok/s / B) | Speedup vs Full | B_max vs Full |')
            print('|---:|---:|---:|---:|---:|---:|---:|')
            for ck, clbl in zip(CTX_KEYS, CTX_LABELS):
                c = ds['contexts'][ck]
                def _fmt(e):
                    if e['status'] != 'OK':
                        return 'OOM'
                    return f'{e["peak_tok_s"]:.1f} / {e["b_max"]}'
                pf = c['prismkv_frontier']
                sp = f'{pf["speedup_vs_full"]:.2f}×' if pf['speedup_vs_full'] is not None else 'OOM→Unlocked'
                cm = f'{pf["conc_mult_vs_full"]:.1f}×' if pf['conc_mult_vs_full'] is not None else f'OOM→B={pf["b_max"]}'
                print(f'| {clbl} | {_fmt(c["full_kv"])} | {_fmt(c["loopkv_m"])} | {_fmt(c["flashloop"])} | {_fmt(pf)} | {sp} | {cm} |')


def main():
    data = merge_all_results()
    plot_normalized_loopcache_style(data)
    plot_full64k_raw_with_speedup_badges(data)
    print_markdown_summary(data)


if __name__ == '__main__':
    main()
