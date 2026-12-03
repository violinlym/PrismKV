"""Unified Top-Conference Editorial Replotting for PrismKV Analysis Figures:
  1. `fig_ablation_two_regime_specialization.{pdf,png}` (A3: Emergent Two-Regime Specialization)
  2. `fig_kv_asymmetric_allocation.{pdf,png}`           (K-V Asymmetric Allocation & Iso-Memory Proof)

Harmonized 100% with `fig_prismkv_overview`, `fig_hw_systems_4modules`, and `fig_ablation_a1_a2`
(ActKV / LoopCache editorial grammar: Hero Crimson #C0392B, Deep Teal #0E7C7B, Dark Navy #162D4C,
crisp 4-sided box frames, subtle dashed gridlines, zero suptitle clutter, pure vector PDF + 350-DPI PNG).
"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import ListedColormap, BoundaryNorm, LinearSegmentedColormap

REPO = Path('/home/manager/A_liyanmin/Project/PrismKV')
ART_DIR = Path('/home/manager/.gemini/antigravity-cli/brain/a71594ef-df43-4e01-ba47-69bc408cc56c')
AB_DIR = REPO / 'results' / 'ablations'

C_CRIMSON = '#C0392B'   # Exact-K / Hero highlight
C_TEAL    = '#0E7C7B'   # Centroid-V / Multi-slot V
C_NAVY    = '#162D4C'   # Titles / Dark accents
C_STEEL   = '#3B6998'   # (1,1) Anchor K + Centroid V
C_INDIGO  = '#4338CA'   # Secondary curve (MATH-500)
C_EVICT   = '#E2E8F0'   # Evicted (0,0) light cool slate

plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['DejaVu Sans', 'Liberation Sans', 'Arial'],
    'mathtext.fontset': 'stixsans',
    'font.size': 8.9,
    'axes.titlesize': 10.0,
    'axes.titleweight': 'bold',
    'axes.labelsize': 9.1,
    'axes.labelweight': 'bold',
    'axes.edgecolor': '#334155',
    'axes.linewidth': 0.88,
    'xtick.labelsize': 8.3,
    'ytick.labelsize': 8.3,
    'legend.fontsize': 7.8,
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
})


def style_box(ax, grid_axis='y'):
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_color('#334155')
        sp.set_linewidth(0.85)
    if grid_axis:
        ax.grid(axis=grid_axis, linestyle='--', linewidth=0.55, color='#CBD5E1', alpha=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(direction='out', length=3.0, width=0.8, colors='#1E293B')


def render_two_regime():
    data = json.loads((AB_DIR / 'ABLATION_A3_TWO_REGIME_SPECIALIZATION.json').read_text())
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.15), dpi=300, gridspec_kw={'width_ratios': [1.45, 1.0, 1.0]})
    fig.patch.set_facecolor('white')

    # --- Panel (a): Stacked Regime Fractions ---
    ax0 = axes[0]
    configs = [
        ('GSM8K\n(4×)',     data['gsm8k']['0.25']),
        ('RULER-16K\n(4×)', data['ruler16k']['0.25']),
        ('RULER-16K\n(8×)', data['ruler16k']['0.125']),
        ('RULER-16K\n(10×)', data['ruler16k']['0.1']),
    ]
    labels = [c[0] for c in configs]
    ev  = np.array([c[1]['evicted_00_pct'] for c in configs])
    s11 = np.array([c[1]['all_11_pct'] for c in configs])
    sk2 = np.array([c[1]['all_kgt1_v1_pct'] for c in configs])
    sv2 = np.array([c[1]['all_vgt1_pct'] for c in configs])

    x = np.arange(len(configs))
    w = 0.56
    ax0.bar(x, ev,  w, label='$(0,0)$ Evicted', color=C_EVICT, edgecolor='#64748B', lw=0.75, hatch='///', zorder=3)
    ax0.bar(x, s11, w, bottom=ev, label='$(1,1)$ Anchor-K + Centroid-V', color=C_STEEL, edgecolor='#1E293B', lw=0.65, zorder=3)
    ax0.bar(x, sk2, w, bottom=ev + s11, label='$(M_K\\!\\geq\\!2, M_V\\!=\\!1)$ K-Prioritized', color=C_CRIMSON, edgecolor='#1E293B', lw=0.65, zorder=3)
    ax0.bar(x, sv2, w, bottom=ev + s11 + sk2, label='$(M_V\\!\\geq\\!2)$ Multi-Slot High-Fidelity', color=C_TEAL, edgecolor='#1E293B', lw=0.65, zorder=3)

    for i in range(len(configs)):
        if ev[i] >= 12.0:
            ax0.text(x[i], ev[i] / 2, f'{ev[i]:.1f}%', ha='center', va='center', fontsize=8.0, color='#334155', fontweight='bold',
                     bbox=dict(boxstyle='round,pad=0.12', fc='white', ec='none', alpha=0.82), zorder=5)
        elif ev[i] >= 3.0:
            ax0.text(x[i], ev[i] / 2, f'{ev[i]:.1f}%', ha='center', va='center', fontsize=6.9, color='#334155', fontweight='bold',
                     bbox=dict(boxstyle='round,pad=0.10', fc='white', ec='none', alpha=0.88), zorder=5)
        if s11[i] >= 8.0:
            ax0.text(x[i], ev[i] + s11[i] / 2, f'{s11[i]:.1f}%', ha='center', va='center', fontsize=8.2, color='white', fontweight='bold', zorder=5)
        if sk2[i] >= 5.0:
            ax0.text(x[i], ev[i] + s11[i] + sk2[i] / 2, f'{sk2[i]:.1f}%', ha='center', va='center', fontsize=7.2, color='white', fontweight='bold', zorder=5)
        if sv2[i] >= 9.0:
            ax0.text(x[i], ev[i] + s11[i] + sk2[i] + sv2[i] / 2, f'{sv2[i]:.1f}%', ha='center', va='center', fontsize=7.8, color='white', fontweight='bold', zorder=5)

        mk_l = configs[i][1]['mean_mk_live']
        mv_l = configs[i][1]['mean_mv_live']
        ax0.text(x[i], 102.8, f'({mk_l:.2f}, {mv_l:.2f})', ha='center', va='bottom', fontsize=7.4, color=C_NAVY, fontweight='bold',
                 bbox=dict(boxstyle='round,pad=0.14', fc='#F1F5F9', ec='#CBD5E1', lw=0.6), zorder=6)

    ax0.axvline(0.5, color='#64748B', linestyle=':', linewidth=1.0, zorder=2)
    ax0.set_ylim(0, 117)
    ax0.set_yticks([0, 20, 40, 60, 80, 100])
    ax0.set_xticks(x)
    ax0.set_xticklabels(labels, fontweight='bold')
    ax0.set_ylabel('Fraction of All (Head, Token) Pairs (%)')
    ax0.set_title('(a) Automatic Two-Regime Specialization', pad=7, color=C_NAVY)
    style_box(ax0, 'y')

    # --- Panel (b) & (c): Harmonized Crimson-Editorial Joint (M_K, M_V) Heatmaps ---
    cmap_hm = LinearSegmentedColormap.from_list(
        'prism_crimson',
        ['#FFFFFF', '#FEF2F2', '#FBC9C4', '#E57368', '#C0392B', '#7B1810'],
    )
    for ax, title, stats in [
        (axes[1], '(b) Dense Reasoning: GSM8K (4×)', data['gsm8k']['0.25']),
        (axes[2], '(c) Long Context: RULER-16K (10×)', data['ruler16k']['0.1']),
    ]:
        mat = np.array(stats['joint_5x5_pct'], dtype=np.float64)
        ax.imshow(np.log1p(mat), cmap=cmap_hm, origin='lower', aspect='equal', vmin=0, vmax=np.log1p(90.0))
        # Crisp white gridlines separating cells
        ax.set_xticks(np.arange(-0.5, 5, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, 5, 1), minor=True)
        ax.grid(which='minor', color='white', linewidth=1.4, zorder=4)
        ax.tick_params(which='minor', bottom=False, left=False)
        # Subtle dashed diagonal M_K = M_V line to highlight K > V upper triangle!
        ax.plot([-0.48, 4.48], [-0.48, 4.48], color='#475569', linestyle=':', linewidth=1.0, alpha=0.65, zorder=5)

        for r in range(5):
            for c in range(5):
                val = mat[r, c]
                if (r == 0 and c > 0) or (c == 0 and r > 0):
                    txt, col, fw = '—', '#CBD5E1', 'normal'
                elif val < 0.05:
                    txt, col, fw = '0.0', '#94A3B8', 'normal'
                else:
                    txt = f'{val:.1f}%'
                    col = 'white' if np.log1p(val) > 2.35 else '#1E293B'
                    fw = 'bold' if val >= 2.0 else 'normal'
                ax.text(c, r, txt, ha='center', va='center', fontsize=7.8, color=col, fontweight=fw, zorder=6)

        ax.set_xticks(range(5))
        ax.set_yticks(range(5))
        ax.set_xlabel('Value Slots $M_V$')
        ax.set_ylabel('Key Slots $M_K$')
        ax.set_title(title, pad=7, color=C_NAVY)
        style_box(ax, grid_axis=None)

    h0, l0 = ax0.get_legend_handles_labels()
    fig.legend(h0, l0, loc='upper center', bbox_to_anchor=(0.5, 1.02), ncol=4,
               frameon=True, facecolor='#F8FAFC', edgecolor='#CBD5E1', fontsize=8.0,
               columnspacing=1.2, handlelength=1.5)

    plt.subplots_adjust(left=0.055, right=0.99, top=0.84, bottom=0.14, wspace=0.26)
    for p in (REPO / 'figures' / 'fig_ablation_two_regime_specialization.pdf',
              REPO / 'figures' / 'fig_ablation_two_regime_specialization.png',
              ART_DIR / 'fig_ablation_two_regime_specialization.png'):
        fig.savefig(p, dpi=350, bbox_inches='tight', pad_inches=0.06)
    print('SAVED upgraded fig_ablation_two_regime_specialization')
    plt.close(fig)


def render_kv_asymmetry():
    data = json.loads((AB_DIR / 'KV_ASYMMETRIC_ALLOCATION_PROBE.json').read_text())
    m2 = json.loads((AB_DIR / 'M2_ISO_MEMORY_PROOF_8GPU.json').read_text())

    fig = plt.figure(figsize=(14.6, 4.15), dpi=300)
    fig.patch.set_facecolor('white')
    gs = fig.add_gridspec(1, 3, width_ratios=[1.30, 1.32, 1.05], wspace=0.25, left=0.048, right=0.988, top=0.89, bottom=0.19)

    # --- Panel (a): High-Contrast Distinct-Layer Heads (Exact-K Crimson vs Centroid-V Teal) ---
    ax0 = fig.add_subplot(gs[0, 0])
    d14_50 = data['ouro_1.4b']['by_br']['0.5']
    d26_50 = data['ouro_2.6b']['by_br']['0.5']
    d14_25 = data['ouro_1.4b']['by_br']['0.25']
    d26_25 = data['ouro_2.6b']['by_br']['0.25']

    top5_14 = d14_50['distinct_layer_top'][:5]
    top5_26 = d26_50['distinct_layer_top'][:5]
    bars = (
        [(f"1.4B\n{h['label']}", h['mean_mk'], h['mean_mv']) for h in top5_14]
        + [(f"2.6B\n{h['label']}", h['mean_mk'], h['mean_mv']) for h in top5_26]
    )
    x = np.arange(len(bars))
    w = 0.37
    mk_vals = [b[1] for b in bars]
    mv_vals = [b[2] for b in bars]

    ax0.bar(x - w / 2, mk_vals, width=w * 0.92, color=C_CRIMSON, edgecolor='#1E293B', lw=0.75, label='Exact-K Slots ($M_K$)', zorder=3)
    ax0.bar(x + w / 2, mv_vals, width=w * 0.92, color=C_TEAL, edgecolor='#1E293B', lw=0.65, hatch='//', alpha=0.92, label='Centroid-V Slots ($M_V$)', zorder=3)

    ax0.axvline(4.5, color='#64748B', linestyle='--', linewidth=1.0, zorder=2)
    ax0.axhline(1.0, color='#64748B', linestyle=':', linewidth=1.0, alpha=0.85, zorder=2)

    for xi, (kv, vv) in enumerate(zip(mk_vals, mv_vals)):
        ax0.text(xi - w / 2, kv + 0.06, f'{kv:.1f}', ha='center', va='bottom', fontsize=6.9, color=C_CRIMSON, fontweight='bold')
        ax0.text(xi + w / 2, vv + 0.06, f'{vv:.1f}', ha='center', va='bottom', fontsize=6.8, color=C_TEAL, fontweight='bold')

    ax0.set_xticks(x)
    ax0.set_xticklabels([b[0] for b in bars], fontsize=7.0, fontweight='bold')
    ax0.set_ylim(0, 4.75)
    ax0.set_yticks([0, 1, 2, 3, 4])
    ax0.set_ylabel('Mean Retained Slots per Token')
    ax0.set_title('(a) High-Contrast Heads Across Layers (2× Budget)', pad=7, color=C_NAVY)
    ax0.legend(loc='upper right', frameon=True, facecolor='white', edgecolor='#CBD5E1', fontsize=7.5)
    style_box(ax0, 'y')
    ax0.text(
        0.025, 0.96,
        f"Tight-Budget (4×) Extra Slots → K:\n1.4B: {d14_25['overall_extra_k_pct']:.1f}%  |  2.6B: {d26_25['overall_extra_k_pct']:.1f}%",
        transform=ax0.transAxes, fontsize=7.1, fontweight='bold', va='top', ha='left', color=C_CRIMSON,
        bbox=dict(boxstyle='round,pad=0.25', facecolor='#FDF2F2', edgecolor=C_CRIMSON, lw=0.75), zorder=6,
    )

    # --- Panel (b): Per-Token Adaptive Allocation (Harmonized Warm-Crimson Scale!) ---
    ax1 = fig.add_subplot(gs[0, 1])
    ex = data['ouro_1.4b']['token_example']
    W_show = min(30, len(ex['tokens']))
    mk_arr = np.array(ex['mk'][:W_show], dtype=np.float32)
    mv_arr = np.array(ex['mv'][:W_show], dtype=np.float32)
    mat = np.vstack([mk_arr, mv_arr])

    cmap = ListedColormap(['#E2E8F0', '#F8FAFC', '#F8C4BC', '#D9483B', '#8E1C16'])
    norm = BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5, 4.5], cmap.N)

    ax1.imshow(mat, aspect='auto', cmap=cmap, norm=norm)
    ax1.set_xticks(np.arange(-0.5, W_show, 1), minor=True)
    ax1.set_yticks([0.5], minor=True)
    ax1.grid(which='minor', color='white', linewidth=1.35)
    ax1.tick_params(which='minor', bottom=False, left=False)

    for r_idx in range(2):
        for c_idx in range(W_show):
            val = int(mat[r_idx, c_idx])
            txt_c = 'white' if val >= 3 else '#1E293B'
            ax1.text(c_idx, r_idx, str(val), ha='center', va='center', fontsize=7.0, color=txt_c, fontweight='bold')

    tok_labels = [t[:9] for t in ex['tokens'][:W_show]]
    ax1.set_xticks(np.arange(W_show))
    ax1.set_xticklabels(tok_labels, rotation=56, ha='right', fontsize=6.7)
    ax1.set_yticks([0, 1])
    ax1.set_yticklabels([f"Exact-K\n(avg {mk_arr.mean():.2f})", f"Centroid-V\n(avg {mv_arr.mean():.2f})"],
                        fontsize=8.3, fontweight='bold')
    ax1.get_yticklabels()[0].set_color(C_CRIMSON)
    ax1.get_yticklabels()[1].set_color(C_TEAL)
    ax1.set_title(f"(b) Per-Token Allocation (1.4B L{ex['layer']}H{ex['head']}, GSM8K 2×)", pad=7, color=C_NAVY)

    patches = [
        mpatches.Patch(facecolor='#F8FAFC', edgecolor='#94A3B8', label='1 slot'),
        mpatches.Patch(facecolor='#F8C4BC', edgecolor='#94A3B8', label='2 slots'),
        mpatches.Patch(facecolor='#D9483B', edgecolor='#1E293B', label='3 slots'),
        mpatches.Patch(facecolor='#8E1C16', edgecolor='#1E293B', label='4 slots'),
    ]
    ax1.legend(handles=patches, loc='upper center', bbox_to_anchor=(0.5, 1.00), ncol=4, fontsize=7.1,
               handlelength=1.0, columnspacing=0.85, handletextpad=0.35, frameon=True,
               facecolor='white', edgecolor='#CBD5E1')
    ax1.set_ylim(1.55, -0.82)
    style_box(ax1, grid_axis=None)

    # --- Panel (c): Iso-Memory K:V Split Proof @ Fixed 4x Budget ---
    ax2 = fig.add_subplot(gs[0, 2])
    splits = ['K70:V30', 'K60:V40', 'K50:V50_SYM', 'K40:V60', 'K30:V70']
    x_lbls = ['70:30\n(K-heavy)', '60:40', '50:50\n(Sym)', '40:60', '30:70\n(V-heavy)']
    gsm_y  = [m2['gsm8k'][s]['s75'] for s in splits]
    math_y = [m2['math500'][s]['s75'] for s in splits]
    xs = np.arange(len(splits))

    ax2.axvspan(-0.35, 1.45, color='#ECFDF5', alpha=0.85, zorder=0)
    ax2.axvspan(2.55, 4.35, color='#FEF2F2', alpha=0.85, zorder=0)

    ax2.plot(xs, gsm_y,  '-o', color=C_CRIMSON, lw=2.3, ms=6.8, mec='#1E293B', mew=0.8, label='GSM8K (4×)', zorder=4)
    ax2.plot(xs, math_y, '--s', color=C_INDIGO, lw=2.1, ms=6.2, mec='#1E293B', mew=0.8, label='MATH-500 (4×)', zorder=4)

    for xi, (gy, my) in enumerate(zip(gsm_y, math_y)):
        dy_g = 4.2 if xi != 2 else 4.8
        ax2.text(xi, gy + dy_g, f'{gy:.1f}', ha='center', va='bottom', fontsize=7.6, color=C_CRIMSON, fontweight='bold')
        if xi in (0, 1):
            ax2.text(xi, my - 4.4, f'{my:.1f}', ha='center', va='top', fontsize=7.6, color=C_INDIGO, fontweight='bold')
        elif xi == 2:
            ax2.text(xi + 0.16, my - 5.2, f'{my:.1f}', ha='left', va='top', fontsize=7.6, color=C_INDIGO, fontweight='bold')
        else:
            ax2.text(xi, my - 4.6, f'{my:.1f}', ha='center', va='top', fontsize=7.6, color=C_INDIGO, fontweight='bold')

    ax2.annotate(
        'Starving Keys:\n−67 to −70 pt!',
        xy=(2.95, 1.2), xytext=(1.05, 25.0),
        fontsize=7.6, fontweight='bold', color='#991B1B', ha='center',
        bbox=dict(boxstyle='round,pad=0.22', fc='#FEE2E2', ec='#DC2626', lw=0.8),
        arrowprops=dict(arrowstyle='->', color='#991B1B', lw=1.25, connectionstyle='arc3,rad=0.18'),
        zorder=7,
    )
    ax2.set_xticks(xs)
    ax2.set_xticklabels(x_lbls, fontsize=7.4, fontweight='bold')
    ax2.set_xlim(-0.4, 4.4)
    ax2.set_ylim(-13, 92)
    ax2.set_yticks([0, 20, 40, 60, 80])
    ax2.set_ylabel('Accuracy (%) at Fixed 4× Memory')
    ax2.set_title('(c) Iso-Memory K:V Split Proof (4×)', pad=7, color=C_NAVY)
    ax2.legend(loc='lower left', frameon=True, facecolor='white', edgecolor='#CBD5E1', fontsize=7.5)
    style_box(ax2, 'y')

    for p in (REPO / 'figures' / 'fig_kv_asymmetric_allocation.pdf',
              REPO / 'figures' / 'fig_kv_asymmetric_allocation.png',
              ART_DIR / 'fig_kv_asymmetric_allocation.png'):
        fig.savefig(p, dpi=350, bbox_inches='tight', pad_inches=0.06)
    print('SAVED upgraded fig_kv_asymmetric_allocation')
    plt.close(fig)


if __name__ == '__main__':
    render_two_regime()
    render_kv_asymmetry()
