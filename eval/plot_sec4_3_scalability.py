"""Publication-Grade Single-Column Scalability Figures for Section 4.3 (Aptos + Emerald-Ocean Palette).

Generates two crisp vector PDFs (+ 350-DPI PNGs) matching `fig_hw_2model_3bench_norm.pdf` visual DNA:
  1. `fig_sec4_3_batch_scaling.{pdf,png}`:
       Ouro-1.4B Batch-Size Scaling (B = 1 -> B_max) at 16K & 32K using the latest FULL-BANDWIDTH
       native sm_80 CUDA C++ curves for Full KV, LoopKV-M, FlashLoop, PrismKV 8x, and PrismKV 20x.
  2. `fig_sec4_3_loop_scaling.{pdf,png}`:
       Recurrent Loop-Depth Scaling (R = 2 -> 32) on Ouro-1.4B (8K) and Huginn-3.5B (4K):
       Decoding Throughput (tok/s) and Maximum Concurrency (B_max) showing widening advantage as R grows.
"""
import json
import shutil
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from matplotlib.ticker import FuncFormatter
from matplotlib.lines import Line2D

# Register Microsoft Aptos TrueType fonts explicitly
APTOS_DIR = Path.home() / '.local' / 'share' / 'fonts' / 'aptos'
if APTOS_DIR.exists():
    for ttf in sorted(APTOS_DIR.glob('*.ttf')):
        fm.fontManager.addfont(str(ttf))

ROOT = Path('/home/manager/A_liyanmin/Project/PrismKV')
RAW_DIR = ROOT / 'results' / 'hw_2model_3bench'
H4_JSON = ROOT / 'results' / 'HW_SYSTEMS_4MODULES_COMPLETE.json'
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

BG_PANEL = '#FBFEFD'
C_GRID   = '#D9E8E5'
C_MUTED  = '#3A5357'
C_OOM    = '#B93838'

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
    'axes.linewidth': 0.9,
})


def _extract_curve(bc: dict):
    pts = sorted(((int(b), v['tok_s'], v['tpot_ms']) for b, v in bc.items()), key=lambda x: x[0])
    xs = [p[0] for p in pts]
    ts = [p[1] for p in pts]
    ps = [p[2] for p in pts]
    return xs, ts, ps


def plot_batch_scaling():
    """Figure: Batch-Size Scaling (16K & 32K, Ouro-1.4B) from full-bandwidth native CUDA C++ curves."""
    r14 = json.loads((RAW_DIR / 'ouro_1.4b_ruler.json').read_text())['results']
    cb14 = json.loads((RAW_DIR / 'cuda_baselines_ouro_1.4b.json').read_text())['results']
    f20 = json.loads((RAW_DIR / 'frontier_14b_lbv1_20x.json').read_text())['results']

    fig, axes = plt.subplots(
        2, 2, figsize=(7.6, 5.15), facecolor='white',
        gridspec_kw=dict(left=0.105, right=0.978, top=0.825, bottom=0.105, wspace=0.22, hspace=0.28),
    )

    series_cfg = [
        ('Full KV',       lambda ck: r14[ck]['full_kv']['batch_curve'],    C_OBS,    '--', 's', 5.2, 1.8, 'white'),
        ('LoopKV-M',      lambda ck: cb14[ck]['loopkv_m']['batch_curve'],  C_STEEL,  '-.', '^', 5.4, 1.9, C_MINT),
        ('FlashLoop',     lambda ck: cb14[ck]['flashloop']['batch_curve'], C_JADE,   '-',  'D', 5.0, 2.0, C_AQUA),
        ('PrismKV (8×)',  lambda ck: r14[ck]['prismkv_875']['batch_curve'],C_FOREST, '-',  'o', 5.4, 2.2, C_MINT),
        ('PrismKV (20×)', lambda ck: f20[ck]['prismkv_95']['batch_curve'], C_OCEAN,  '-',  'o', 5.8, 2.6, C_NEON),
    ]

    ctxs = [('16384', '16K Context (Ouro-1.4B)'), ('32768', '32K Context (Ouro-1.4B)')]

    for col, (ck, title) in enumerate(ctxs):
        ax_t = axes[0, col]
        ax_p = axes[1, col]

        for ax in (ax_t, ax_p):
            ax.set_facecolor(BG_PANEL)
            ax.grid(True, linestyle='-', color=C_GRID, linewidth=0.65, zorder=0)
            ax.set_axisbelow(True)
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)

        max_b_col = 0
        max_t_col = 0
        max_p_col = 0
        endpoints_t = {}
        endpoints_p = {}

        for name, getter, col_c, ls, mk, ms, lw, mfc in series_cfg:
            xs, ts, ps = _extract_curve(getter(ck))
            max_b_col = max(max_b_col, xs[-1])
            max_t_col = max(max_t_col, max(ts))
            max_p_col = max(max_p_col, max(ps))
            z = 6 if '20×' in name else (5 if '8×' in name else 4)

            ax_t.plot(xs, ts, color=col_c, linestyle=ls, linewidth=lw, marker=mk,
                      markersize=ms, markerfacecolor=mfc, markeredgecolor=col_c,
                      markeredgewidth=1.25, zorder=z, label=name)
            ax_p.plot(xs, ps, color=col_c, linestyle=ls, linewidth=lw, marker=mk,
                      markersize=ms, markerfacecolor=mfc, markeredgecolor=col_c,
                      markeredgewidth=1.25, zorder=z)

            endpoints_t[name] = (xs[-1], ts[-1])
            endpoints_p[name] = (xs[-1], ps[-1])

            # Mark OOM stop cleanly for Full KV
            if name == 'Full KV':
                ax_t.scatter([xs[-1]], [ts[-1]], marker='x', s=52, color=C_OOM, linewidths=2.0, zorder=8)
                ax_t.annotate(
                    f'OOM (B={xs[-1]})', xy=(xs[-1], ts[-1]),
                    xytext=(xs[-1] + (3.2 if col == 0 else 2.2), ts[-1] * (0.72 if col == 0 else 0.78)),
                    fontsize=7.5, fontweight='bold', color=C_OOM, ha='left', va='center',
                    arrowprops=dict(arrowstyle='->', color=C_OOM, lw=0.9, shrinkA=1, shrinkB=3),
                    zorder=9,
                )

        # Highlight peak PrismKV 20x endpoint cleanly
        bx20, tx20 = endpoints_t['PrismKV (20×)']
        fk_t = endpoints_t['Full KV'][1]
        ax_t.annotate(
            f'{tx20:.0f} tok/s\n({tx20/fk_t:.1f}× Full)',
            xy=(bx20, tx20),
            xytext=(bx20 - (11.5 if col == 0 else 6.8), tx20 * 0.87),
            fontsize=8.0, fontweight='bold', color=C_OCEAN, ha='center', va='top',
            bbox=dict(boxstyle='round,pad=0.22,rounding_size=0.18', facecolor='#EDF6F9', edgecolor=C_OCEAN, lw=0.85),
            arrowprops=dict(arrowstyle='->', color=C_OCEAN, lw=1.0, shrinkA=2, shrinkB=4),
            zorder=9,
        )

        # Highlight PrismKV 8x endpoint cleanly
        bx8, tx8 = endpoints_t['PrismKV (8×)']
        ax_t.annotate(
            f'{tx8:.0f}',
            xy=(bx8, tx8), xytext=(bx8 + (1.2 if col == 0 else 0.9), tx8 + (28 if col == 0 else 18)),
            fontsize=7.8, fontweight='bold', color=C_FOREST, ha='left', va='bottom', zorder=8,
        )

        # Highlight FlashLoop endpoint cleanly
        bxf, txf = endpoints_t['FlashLoop']
        ax_t.annotate(
            f'{txf:.0f}',
            xy=(bxf, txf), xytext=(bxf + (1.0 if col == 0 else 0.7), txf - (10 if col == 0 else 6)),
            fontsize=7.5, fontweight='bold', color=C_JADE, ha='left', va='center', zorder=8,
        )

        # TPOT 50 ms interactive reading SLO reference line (label placed in clean open mid-right space!)
        ax_p.axhline(50.0, color=C_OOM, linestyle=':', linewidth=1.15, alpha=0.82, zorder=2)
        slo_x = 24.5 if col == 0 else 13.5
        ax_p.text(
            slo_x, 52.0, '50 ms SLO',
            ha='center', va='bottom', fontsize=7.6, fontweight='bold', color=C_OOM,
            bbox=dict(boxstyle='round,pad=0.10', facecolor='white', edgecolor='none', alpha=0.85),
            zorder=7,
        )

        # Annotate matched-batch latency advantage in TPOT panel
        if col == 0:
            # At B=16: FlashLoop 66.0ms vs PrismKV 20x 30.6ms
            ax_p.annotate(
                '2.2× lower\n@ B=16', xy=(16, 30.6), xytext=(24, 18.5),
                fontsize=7.6, fontweight='bold', color=C_OCEAN, ha='center', va='center',
                bbox=dict(boxstyle='round,pad=0.2,rounding_size=0.16', facecolor='#EDF6F9', edgecolor=C_OCEAN, lw=0.8),
                arrowprops=dict(arrowstyle='->', color=C_OCEAN, lw=0.95, shrinkA=2, shrinkB=4),
                zorder=9,
            )
        else:
            # At B=8: FlashLoop 68.7ms vs PrismKV 20x 28.1ms
            ax_p.annotate(
                '2.4× lower\n@ B=8', xy=(8, 28.1), xytext=(15.2, 19.5),
                fontsize=7.6, fontweight='bold', color=C_OCEAN, ha='center', va='center',
                bbox=dict(boxstyle='round,pad=0.2,rounding_size=0.16', facecolor='#EDF6F9', edgecolor=C_OCEAN, lw=0.8),
                arrowprops=dict(arrowstyle='->', color=C_OCEAN, lw=0.95, shrinkA=2, shrinkB=4),
                zorder=9,
            )

        ax_t.set_title(title, fontsize=10.2, fontweight='bold', color=C_OBS, pad=8)
        ax_t.set_xlim(0, max_b_col * 1.08)
        ax_p.set_xlim(0, max_b_col * 1.08)
        ax_t.set_ylim(0, max_t_col * 1.16)
        ax_p.set_ylim(0, max_p_col * 1.14)

        ax_t.tick_params(labelsize=8.6, colors=C_OBS)
        ax_p.tick_params(labelsize=8.6, colors=C_OBS)
        ax_p.set_xlabel('Concurrent Batch Size ($B$)', fontsize=9.2, fontweight='bold', color=C_OBS, labelpad=4)

        if col == 0:
            ax_t.set_ylabel('Throughput (tok/s)', fontsize=9.4, fontweight='bold', color=C_OBS, labelpad=5)
            ax_p.set_ylabel('TPOT Latency (ms/tok)', fontsize=9.4, fontweight='bold', color=C_OBS, labelpad=5)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc='upper center', bbox_to_anchor=(0.54, 0.985),
        ncol=5, frameon=True, facecolor='#F6FBFA', edgecolor='#BFD7D3',
        fontsize=8.3, handlelength=2.0, columnspacing=0.95, borderpad=0.42,
    )

    for ext in ('pdf', 'png'):
        p = FIG_DIR / f'fig_sec4_3_batch_scaling.{ext}'
        fig.savefig(p, dpi=350 if ext == 'png' else None)
    shutil.copy2(FIG_DIR / 'fig_sec4_3_batch_scaling.png', ART_DIR / 'fig_sec4_3_batch_scaling.png')
    plt.close(fig)
    print(f'[SAVED] {FIG_DIR / "fig_sec4_3_batch_scaling.pdf"} & .png')


def plot_loop_scaling():
    """Figure: Recurrent Loop-Depth Scaling (R=2..32) on Ouro-1.4B (8K) & Huginn-3.5B (4K)."""
    h4 = json.loads(H4_JSON.read_text())['exp4_loop_scaling']
    Rs = [2, 4, 8, 16, 32]
    x_pos = np.arange(len(Rs))
    x_lbls = [str(r) for r in Rs]

    fig, axes = plt.subplots(
        2, 2, figsize=(7.6, 5.15), facecolor='white',
        gridspec_kw=dict(left=0.105, right=0.978, top=0.825, bottom=0.105, wspace=0.22, hspace=0.28),
    )

    models_cfg = [
        ('ouro_1.4b_ctx8192',   'Ouro-1.4B (8K Context)',   'prismkv_75',      'prismkv_875'),
        ('huginn_3.5b_ctx4096', 'Huginn-3.5B (4K Context)', 'prismkv_75_long', 'prismkv_875_long'),
    ]

    for col, (mkey, title, k4, k8) in enumerate(models_cfg):
        d = h4[mkey]
        ax_t = axes[0, col]
        ax_b = axes[1, col]

        for ax in (ax_t, ax_b):
            ax.set_facecolor(BG_PANEL)
            ax.set_yscale('log')
            ax.grid(True, which='major', linestyle='-', color=C_GRID, linewidth=0.65, zorder=0)
            ax.set_axisbelow(True)
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)

        # Extract valid curves
        def _get_vals(mk, field):
            xs, ys = [], []
            oom_xs = []
            for xi, r in enumerate(Rs):
                v = d[str(r)][mk]
                if v.get('status') == 'OK' and v[field] > 0:
                    xs.append(xi)
                    ys.append(v[field])
                else:
                    oom_xs.append(xi)
            return xs, ys, oom_xs

        x_fk_t, y_fk_t, oom_fk = _get_vals('full_kv', 'peak_tok_s')
        x_p4_t, y_p4_t, _      = _get_vals(k4, 'peak_tok_s')
        x_p8_t, y_p8_t, _      = _get_vals(k8, 'peak_tok_s')

        x_fk_b, y_fk_b, _      = _get_vals('full_kv', 'b_max')
        x_p4_b, y_p4_b, _      = _get_vals(k4, 'b_max')
        x_p8_b, y_p8_b, _      = _get_vals(k8, 'b_max')

        # Subtle emerald shading between Full KV and PrismKV 8x (on overlapping R)
        ov_n = len(x_fk_t)
        ax_t.fill_between(x_fk_t, y_fk_t, y_p8_t[:ov_n], facecolor=C_MINT, alpha=0.22, zorder=1)
        ax_b.fill_between(x_fk_b, y_fk_b, y_p8_b[:ov_n], facecolor=C_MINT, alpha=0.22, zorder=1)

        # Plot throughput lines
        ax_t.plot(x_fk_t, y_fk_t, color=C_OBS, ls='--', lw=2.0, marker='s', ms=5.5,
                  mfc='white', mec=C_OBS, mew=1.4, label='Full KV (1×)', zorder=4)
        ax_t.plot(x_p4_t, y_p4_t, color=C_STEEL, ls='-', lw=2.2, marker='D', ms=5.4,
                  mfc=C_AQUA, mec=C_STEEL, mew=1.3, label='PrismKV (4×)', zorder=5)
        ax_t.plot(x_p8_t, y_p8_t, color=C_OCEAN if col == 0 else C_FOREST, ls='-', lw=2.6, marker='o', ms=6.0,
                  mfc=C_NEON, mec=C_OCEAN if col == 0 else C_FOREST, mew=1.4, label='PrismKV (8×)', zorder=6)

        # Plot concurrency lines
        ax_b.plot(x_fk_b, y_fk_b, color=C_OBS, ls='--', lw=2.0, marker='s', ms=5.5,
                  mfc='white', mec=C_OBS, mew=1.4, zorder=4)
        ax_b.plot(x_p4_b, y_p4_b, color=C_STEEL, ls='-', lw=2.2, marker='D', ms=5.4,
                  mfc=C_AQUA, mec=C_STEEL, mew=1.3, zorder=5)
        ax_b.plot(x_p8_b, y_p8_b, color=C_OCEAN if col == 0 else C_FOREST, ls='-', lw=2.6, marker='o', ms=6.0,
                  mfc=C_NEON, mec=C_OCEAN if col == 0 else C_FOREST, mew=1.4, zorder=6)

        hero_c = C_OCEAN if col == 0 else C_FOREST

        # Annotate widening speedup ratios cleanly above PrismKV 8x curve!
        for xi, r in enumerate(Rs):
            v8_t = y_p8_t[xi]
            v8_b = y_p8_b[xi]
            if xi < ov_n:
                sp_t = v8_t / y_fk_t[xi]
                sp_b = v8_b / y_fk_b[xi]
                ax_t.text(xi, v8_t * 1.24, f'{sp_t:.1f}×', ha='center', va='bottom',
                          fontsize=7.9, fontweight='bold', color=hero_c, zorder=8)
                ax_b.text(xi, v8_b * 1.22, f'{sp_b:.1f}×', ha='center', va='bottom',
                          fontsize=7.9, fontweight='bold', color=hero_c, zorder=8)
            else:
                # Full KV OOM at R=32 on Ouro-1.4B — place OOM tag cleanly BELOW PrismKV (4x) diamond!
                ax_t.axvspan(xi - 0.36, xi + 0.36, facecolor='#FDF2F2', alpha=0.85, zorder=1)
                ax_b.axvspan(xi - 0.36, xi + 0.36, facecolor='#FDF2F2', alpha=0.85, zorder=1)
                ax_t.text(xi, v8_t * 1.32, f'{v8_t:.1f}\ntok/s', ha='center', va='bottom',
                          fontsize=7.4, fontweight='bold', color=hero_c, linespacing=1.05, zorder=8)
                ax_t.text(xi, 4.6, 'Full KV\nOOM', ha='center', va='bottom',
                          fontsize=7.2, fontweight='bold', color=C_OOM, linespacing=1.05, zorder=8)
                ax_b.text(xi, v8_b * 1.28, f'B={int(v8_b)}', ha='center', va='bottom',
                          fontsize=7.6, fontweight='bold', color=hero_c, zorder=8)
                ax_b.text(xi, 0.50, 'Full KV\nOOM', ha='center', va='bottom',
                          fontsize=7.2, fontweight='bold', color=C_OOM, linespacing=1.05, zorder=8)

        ax_t.set_title(title, fontsize=10.2, fontweight='bold', color=C_OBS, pad=8)
        for ax in (ax_t, ax_b):
            ax.set_xticks(x_pos)
            ax.set_xticklabels(x_lbls, fontsize=8.8, fontweight='bold', color=C_OBS)
            ax.set_xlim(-0.42, len(Rs) - 0.58)
            ax.tick_params(axis='y', labelsize=8.4, colors=C_OBS)
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{int(v)}' if v >= 1 else ''))

        ax_t.set_ylim(3.8, max(y_p8_t) * 3.2)
        ax_b.set_ylim(0.42, max(y_p8_b) * 3.0)
        ax_b.set_xlabel('Recurrent Loop Depth ($R$)', fontsize=9.2, fontweight='bold', color=C_OBS, labelpad=4)

        if col == 0:
            ax_t.set_ylabel('Throughput (tok/s, log)', fontsize=9.4, fontweight='bold', color=C_OBS, labelpad=5)
            ax_b.set_ylabel('Max Concurrency ($B_{\\max}$, log)', fontsize=9.4, fontweight='bold', color=C_OBS, labelpad=5)

    legend_handles = [
        Line2D([0], [0], color=C_OBS, ls='--', lw=2.0, marker='s', ms=5.5, mfc='white', mec=C_OBS, mew=1.4, label='Full KV (1×)'),
        Line2D([0], [0], color=C_STEEL, ls='-', lw=2.2, marker='D', ms=5.4, mfc=C_AQUA, mec=C_STEEL, mew=1.3, label='PrismKV (4×)'),
        Line2D([0], [0], color=C_OCEAN, ls='-', lw=2.6, marker='o', ms=6.0, mfc=C_NEON, mec=C_OCEAN, mew=1.4, label='PrismKV (8×, Ouro-1.4B)'),
        Line2D([0], [0], color=C_FOREST, ls='-', lw=2.6, marker='o', ms=6.0, mfc=C_NEON, mec=C_FOREST, mew=1.4, label='PrismKV (8×, Huginn-3.5B)'),
    ]
    fig.legend(
        handles=legend_handles, loc='upper center', bbox_to_anchor=(0.54, 0.985),
        ncol=4, frameon=True, facecolor='#F6FBFA', edgecolor='#BFD7D3',
        fontsize=8.2, handlelength=2.0, columnspacing=0.95, borderpad=0.42,
    )

    for ext in ('pdf', 'png'):
        p = FIG_DIR / f'fig_sec4_3_loop_scaling.{ext}'
        fig.savefig(p, dpi=350 if ext == 'png' else None)
    shutil.copy2(FIG_DIR / 'fig_sec4_3_loop_scaling.png', ART_DIR / 'fig_sec4_3_loop_scaling.png')
    plt.close(fig)
    print(f'[SAVED] {FIG_DIR / "fig_sec4_3_loop_scaling.pdf"} & .png')


def main():
    plot_batch_scaling()
    plot_loop_scaling()


if __name__ == '__main__':
    main()
