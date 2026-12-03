"""Top-Conference Publication-Grade Dual-Model Algorithm Ablation Figure (A1 & A2) for PrismKV.

Modeled after ActKV Fig. 3/8 & LoopCache Fig. 12 visual grammar:
  - Top row: A1 2x2 K-V Strategy Decoupling @ 4x Budget (Ouro-1.4B & Ouro-2.6B)
  - Bottom row: A2 Dynamic Joint Budget Decoupling vs. Static Allocation @ 4x Budget (Ouro-1.4B & Ouro-2.6B)
  - Hero Crimson (#C0392B) exclusively for PrismKV (Ours), muted cool tones + subtle hatching for ablations,
    crisp Full-KV reference markers, dramatic collapse & gain callouts, pure vector PDF + 350-DPI PNG.
"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

REPO = Path('/home/manager/A_liyanmin/Project/PrismKV')
ART_DIR = Path('/home/manager/.gemini/antigravity-cli/brain/a71594ef-df43-4e01-ba47-69bc408cc56c')
AB_JSON = REPO / 'results' / 'ablations' / 'ABLATION_A1_A2_A4_ALGORITHM.json'

C_HERO   = '#C0392B'   # PrismKV (Ours): Exact-K + Centroid-V / Dynamic Joint
C_TEAL   = '#0E7C7B'   # Exact-K + Exact-V / Head-Uniform
C_BLUE   = '#5B7FA6'   # Centroid-K + Centroid-V / Static (1,1)
C_LAV    = '#8E88B8'   # Static (2,1)
C_GRAY   = '#94A3B8'   # Centroid-K + Exact-V / Static (3,1)
C_FULL   = '#1E293B'   # Full KV reference tick
C_NAVY   = '#162D4C'

plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['DejaVu Sans', 'Liberation Sans', 'Arial'],
    'mathtext.fontset': 'stixsans',
    'font.size': 8.8,
    'axes.titlesize': 10.0,
    'axes.titleweight': 'bold',
    'axes.labelsize': 9.0,
    'axes.labelweight': 'bold',
    'axes.edgecolor': '#334155',
    'axes.linewidth': 0.85,
    'xtick.labelsize': 8.3,
    'ytick.labelsize': 8.3,
    'legend.fontsize': 7.8,
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
})


def style_ax(ax):
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_color('#334155')
        sp.set_linewidth(0.85)
    ax.grid(axis='y', linestyle='--', linewidth=0.55, color='#CBD5E1', alpha=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(direction='out', length=3.0, width=0.8, colors='#1E293B')


def draw_grouped(ax, tasks, arm_specs, section_dict, full_dict, title, ylabel=True, annotate_drop=None, annotate_gain=None):
    x = np.arange(len(tasks))
    n_a = len(arm_specs)
    w = 0.74 / n_a

    # Plot bars
    for ai, (akey, albl, ac, ahatch, is_hero) in enumerate(arm_specs):
        vals = []
        for tk, _ in tasks:
            if tk == 'macro_avg_4':
                vals.append(float(section_dict[akey]['macro_avg_4']))
            else:
                vals.append(float(section_dict[akey][tk]['score']))
        offs = x + (ai - (n_a - 1) / 2.0) * w
        ax.bar(
            offs, vals, width=w * 0.92, color=ac,
            edgecolor='#1E293B' if is_hero else '#334155',
            linewidth=0.95 if is_hero else 0.58,
            hatch=ahatch if ahatch else None,
            alpha=0.97 if is_hero else 0.84,
            label=albl, zorder=3,
        )
        # Put crisp numeric label above Hero bar & Macro-4 bars
        for ti, (bx, bv) in enumerate(zip(offs, vals)):
            if is_hero:
                ax.text(bx, bv + 1.4, f'{bv:.1f}', color=C_HERO, fontsize=6.7, fontweight='bold',
                        ha='center', va='bottom', zorder=6)
            elif tasks[ti][0] == 'macro_avg_4' and ai == n_a - 1:
                ax.text(bx, bv + 1.4, f'{bv:.1f}', color='#475569', fontsize=6.6, fontweight='bold',
                        ha='center', va='bottom', zorder=6)

    # Plot Full KV reference horizontal dashes per task group!
    for ti, (tk, _) in enumerate(tasks):
        fv = float(full_dict['macro_avg_4'] if tk == 'macro_avg_4' else full_dict[tk]['score'])
        ax.plot([x[ti] - 0.40, x[ti] + 0.40], [fv, fv], color=C_FULL, linestyle='--', linewidth=1.45,
                label='Full KV (Ref)' if ti == 0 else None, zorder=5)

    # Subtle shaded highlight on Macro-Avg column
    ax.axvspan(len(tasks) - 1.5, len(tasks) - 0.5, color='#F1F5F9', alpha=0.7, zorder=0.5)
    ax.axvline(len(tasks) - 1.5, color='#94A3B8', linestyle=':', linewidth=0.9, zorder=1)

    if annotate_drop:
        for (ti_idx, bar_idx, txt, tx, ty) in annotate_drop:
            bx = x[ti_idx] + (bar_idx - (n_a - 1) / 2.0) * w
            akey = arm_specs[bar_idx][0]
            tk = tasks[ti_idx][0]
            bv = float(section_dict[akey]['macro_avg_4'] if tk == 'macro_avg_4' else section_dict[akey][tk]['score'])
            y_tip = bv + 7.2 if tk == 'macro_avg_4' else max(bv + 2.5, 4.0)
            ax.annotate(
                txt, xy=(bx, y_tip), xytext=(tx, ty),
                fontsize=7.2, fontweight='bold', color='#991B1B', ha='center',
                bbox=dict(boxstyle='round,pad=0.18', fc='#FEE2E2', ec='#DC2626', lw=0.7),
                arrowprops=dict(arrowstyle='->', color='#991B1B', lw=1.0), zorder=8,
            )

    if annotate_gain:
        (ti_idx, txt, tx, ty) = annotate_gain
        bx_hero = x[ti_idx] + (0 - (n_a - 1) / 2.0) * w
        tk = tasks[ti_idx][0]
        hv = float(section_dict[arm_specs[0][0]]['macro_avg_4'] if tk == 'macro_avg_4' else section_dict[arm_specs[0][0]][tk]['score'])
        ax.annotate(
            txt, xy=(bx_hero, hv + 6.5), xytext=(tx, ty),
            fontsize=7.4, fontweight='bold', color=C_HERO, ha='center',
            bbox=dict(boxstyle='round,pad=0.18', fc='#FDF2F2', ec=C_HERO, lw=0.8),
            arrowprops=dict(arrowstyle='->', color=C_HERO, lw=1.05), zorder=8,
        )

    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in tasks], fontweight='bold')
    ax.set_ylim(0, 111)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    if ylabel:
        ax.set_ylabel('Accuracy / Pass@1 (%)')
    ax.set_title(title, pad=6, color=C_NAVY)
    style_ax(ax)


def main():
    ab = json.loads(AB_JSON.read_text())
    d14 = ab['ouro_1.4b']
    d26 = ab['ouro_2.6b']

    tasks_14 = [
        ('gsm8k', 'GSM8K\n(1,319)'),
        ('math500', 'MATH-500\n(500)'),
        ('mbpp_plus', 'MBPP+\n(378)'),
        ('arc_c', 'ARC-C\n(1,172)'),
        ('ruler16k', 'RULER-16K\n(130)'),
        ('macro_avg_4', 'Macro-4\nAvg'),
    ]
    tasks_26 = [
        ('gsm8k', 'GSM8K\n(1,319)'),
        ('math500', 'MATH-500\n(500)'),
        ('mbpp_plus', 'MBPP+\n(378)'),
        ('arc_c', 'ARC-C\n(1,172)'),
        ('macro_avg_4', 'Macro-4\nAvg'),
    ]

    a1_arms = [
        ('a1_exactK_centV', 'Exact-K + Centroid-V (PrismKV)', C_HERO, '',    True),
        ('a1_exactK_exactV', 'Exact-K + Exact-V',             C_TEAL, '//',  False),
        ('a1_centK_centV',  'Centroid-K + Centroid-V',        C_BLUE, '..',  False),
        ('a1_centK_exactV', 'Centroid-K + Exact-V',           C_GRAY, 'xx',  False),
    ]
    a2_arms = [
        ('a1_exactK_centV', 'PrismKV Dynamic (Ours)', C_HERO, '',    True),
        ('a2_head_uniform', 'Head-Uniform Budget',    C_TEAL, '//',  False),
        ('a2_static_1_1',   'Static (1, 1)',          C_BLUE, '..',  False),
        ('a2_static_2_1',   'Static (2, 1)',          C_LAV,  '\\\\', False),
        ('a2_static_3_1',   'Static (3, 1)',          C_GRAY, 'xx',  False),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(14.0, 7.8), dpi=300, gridspec_kw={'width_ratios': [1.18, 1.0]})
    fig.patch.set_facecolor('white')

    # Top-left: Ouro-1.4B A1
    draw_grouped(
        axes[0, 0], tasks_14, a1_arms, d14['A1_2x2_decoupling'], d14['references']['full_kv'],
        '(a) Strategy Decoupling (A1) — Ouro-1.4B @ 4× Budget', ylabel=True,
        annotate_drop=[
            (1, 3, 'Cent-K Collapse!\n(71.4 → 1.0%)', 1.45, 25.0),
            (5, 3, '−30.5 pt\nvs. PrismKV', 5.08, 96.0),
        ],
    )
    # Top-right: Ouro-2.6B A1
    draw_grouped(
        axes[0, 1], tasks_26, a1_arms, d26['A1_2x2_decoupling'], d26['references']['full_kv'],
        '(b) Strategy Decoupling (A1) — Ouro-2.6B @ 4× Budget', ylabel=False,
        annotate_drop=[
            (1, 3, 'MATH: 29.4%', 1.38, 48.0),
            (3, 3, 'ARC-C: 2.7%!', 3.25, 24.0),
            (4, 3, '−36.8 pt!', 4.18, 97.0),
        ],
    )

    # Bottom-left: Ouro-1.4B A2
    draw_grouped(
        axes[1, 0], tasks_14, a2_arms, d14['A2_dynamic_vs_static_4x'], d14['references']['full_kv'],
        '(c) Budget Decoupling (A2) — Ouro-1.4B @ 4× Budget', ylabel=True,
        annotate_gain=(5, '+9.9 to +29.6 pt\nvs. Static Ratios!', 4.78, 96.5),
        annotate_drop=[(4, 1, 'Head-Unif:\n−8.7 pt!', 4.15, 76.0)],
    )
    # Bottom-right: Ouro-2.6B A2
    draw_grouped(
        axes[1, 1], tasks_26, a2_arms, d26['A2_dynamic_vs_static_4x'], d26['references']['full_kv'],
        '(d) Budget Decoupling (A2) — Ouro-2.6B @ 4× Budget', ylabel=False,
        annotate_gain=(4, '+20.9 to +26.3 pt\nvs. Static Ratios!', 3.72, 98.5),
    )

    # Shared compact top legends per row!
    h1, l1 = axes[0, 0].get_legend_handles_labels()
    h2, l2 = axes[1, 0].get_legend_handles_labels()
    fig.legend(h1, l1, loc='upper center', bbox_to_anchor=(0.5, 0.995), ncol=5,
               frameon=True, facecolor='#F8FAFC', edgecolor='#CBD5E1', fontsize=8.0,
               columnspacing=1.1, handlelength=1.6)
    fig.legend(h2, l2, loc='upper center', bbox_to_anchor=(0.5, 0.492), ncol=6,
               frameon=True, facecolor='#F8FAFC', edgecolor='#CBD5E1', fontsize=7.8,
               columnspacing=0.95, handlelength=1.5)

    plt.subplots_adjust(left=0.055, right=0.99, top=0.905, bottom=0.075, wspace=0.14, hspace=0.40)
    out_pdf = REPO / 'figures' / 'fig_ablation_a1_a2.pdf'
    out_png = REPO / 'figures' / 'fig_ablation_a1_a2.png'
    art_png = ART_DIR / 'fig_ablation_a1_a2.png'
    fig.savefig(out_pdf, bbox_inches='tight', pad_inches=0.06)
    fig.savefig(out_png, dpi=350, bbox_inches='tight', pad_inches=0.06)
    fig.savefig(art_png, dpi=350, bbox_inches='tight', pad_inches=0.06)
    print(f'SAVED -> {out_pdf}\n         {out_png}\n         {art_png}')
    plt.close(fig)


if __name__ == '__main__':
    main()
