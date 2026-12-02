"""Generate publication-quality Section 3.2 Figure:
Cross-Loop Key vs. Value Cosine Similarity Evolution Curve
Left panel: Ouro-2.6B-Thinking (R=4, CoT GSM8K, 64 samples, 48 layers x 16 heads)
Right panel: Huginn-3.5B (R=32, GSM8K, 64 samples, 4 core layers x 55 heads)
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

PE = Path('/home/manager/A_liyanmin/Project/Loop transformer/ouro_attention_pruning_40_source/experiments/a2kv_sys/paper_eval')
PROBES = PE / 'sec3_probes'
REPO_FIG = Path('/home/manager/A_liyanmin/Project/PrismKV/figures')
ART_DIR = Path('/home/manager/.gemini/antigravity-cli/brain/a71594ef-df43-4e01-ba47-69bc408cc56c')
REPO_FIG.mkdir(parents=True, exist_ok=True)


def main():
    ouro = json.loads((PROBES / 'ouro_2.6b_thinking_cot64.json').read_text())
    huginn = json.loads((PROBES / 'huginn_3.5b_64.json').read_text())

    # Publication styling (ICML / NeurIPS / MLSys clean serif/sans aesthetic)
    plt.rcParams.update({
        'font.family': 'DejaVu Sans',
        'font.size': 10.5,
        'axes.titlesize': 11.5,
        'axes.titleweight': 'bold',
        'axes.labelsize': 10.5,
        'xtick.labelsize': 9.5,
        'ytick.labelsize': 9.5,
        'legend.fontsize': 9.5,
        'axes.linewidth': 0.9,
        'grid.linewidth': 0.6,
        'pdf.fonttype': 42,
        'ps.fonttype': 42,
    })

    c_key = '#1F6FEB'     # crisp royal blue for Key
    c_val = '#D9483B'     # crisp vermilion red for Value
    c_gap = '#F4E3E1'     # subtle gap shading

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.65), dpi=300, sharey=True)
    fig.subplots_adjust(left=0.075, right=0.985, top=0.84, bottom=0.16, wspace=0.08)

    # ---- Left Panel: Ouro-2.6B-Thinking (R=4) ----
    r_o = np.array(ouro['evolution']['loops'])
    k_o = np.array(ouro['evolution']['cos_k_to_last'])
    v_o = np.array(ouro['evolution']['cos_v_to_last'])

    ax1.fill_between(r_o, v_o, k_o, color=c_gap, alpha=0.55, zorder=1)
    ax1.plot(r_o, k_o, color=c_key, marker='o', markersize=6.5, linewidth=2.3,
             markeredgecolor='white', markeredgewidth=0.9, label=r'Key Cache $\cos(\mathbf{k}^{(r)}, \mathbf{k}^{(R)})$', zorder=3)
    ax1.plot(r_o, v_o, color=c_val, marker='s', markersize=6.2, linewidth=2.3,
             markeredgecolor='white', markeredgewidth=0.9, label=r'Value Cache $\cos(\mathbf{v}^{(r)}, \mathbf{v}^{(R)})$', zorder=3)

    ax1.axhline(0.95, color='#6E7781', linestyle='--', linewidth=0.9, alpha=0.75, zorder=2)
    ax1.text(3.92, 0.942, '0.95', color='#57606A', fontsize=8.3, ha='right', va='top')

    # Clean non-overlapping point annotations
    for xi, yi in zip(r_o[:3], k_o[:3]):
        dy = 0.022 if xi == 1 else (0.018 if xi == 2 else 0.016)
        ax1.annotate(f'{yi:.3f}', (xi, yi), xytext=(0, 8), textcoords='offset points',
                     ha='center', va='bottom', fontsize=8.5, fontweight='bold', color=c_key)
    for xi, yi in zip(r_o[:3], v_o[:3]):
        ax1.annotate(f'{yi:.3f}', (xi, yi), xytext=(0, -14), textcoords='offset points',
                     ha='center', va='top', fontsize=8.5, fontweight='bold', color=c_val)

    # Gap callout at r=1 (placed cleanly below red curve, arrow to midpoint)
    ax1.annotate('', xy=(1.08, k_o[0] - 0.010), xytext=(1.08, v_o[0] + 0.010),
                 arrowprops=dict(arrowstyle='<->', color='#444444', lw=1.05), zorder=4)
    ax1.annotate(r'$\Delta = +0.203$' + '\n(K converges faster)',
                 xy=(1.10, 0.745), xytext=(1.78, 0.675),
                 fontsize=8.2, color='#24292F', va='center', ha='left',
                 bbox=dict(boxstyle='round,pad=0.24', fc='white', ec='#D0D7DE', alpha=0.96),
                 arrowprops=dict(arrowstyle='->', color='#555555', lw=0.95, connectionstyle='arc3,rad=-0.12'),
                 zorder=5)

    ax1.set_title('(a) Ouro-2.6B-Thinking ($R=4$)', pad=8)
    ax1.set_xlabel('Recurrent Loop Step $r$')
    ax1.set_ylabel(r'Mean Cosine Similarity to Final Step $R$')
    ax1.set_xticks([1, 2, 3, 4])
    ax1.set_xlim(0.72, 4.25)
    ax1.set_ylim(0.42, 1.065)
    ax1.grid(True, linestyle=':', alpha=0.55)
    ax1.spines['top'].set_visible(False)
    ax1.spines['right'].set_visible(False)
    ax1.legend(loc='lower right', frameon=True, facecolor='white', edgecolor='#D0D7DE', framealpha=0.96)

    # ---- Right Panel: Huginn-3.5B (R=32) ----
    r_h = np.array(huginn['evolution']['loops'])
    k_h = np.array(huginn['evolution']['cos_k_to_last'])
    v_h = np.array(huginn['evolution']['cos_v_to_last'])

    ax2.fill_between(r_h, v_h, k_h, color=c_gap, alpha=0.55, zorder=1)
    ax2.plot(r_h, k_h, color=c_key, marker='o', markevery=[0, 3, 5, 10, 15, 23, 31],
             markersize=5.5, linewidth=2.2, markeredgecolor='white', markeredgewidth=0.8,
             label=r'Key Cache $\cos(\mathbf{k}^{(r)}, \mathbf{k}^{(R)})$', zorder=3)
    ax2.plot(r_h, v_h, color=c_val, marker='s', markevery=[0, 3, 5, 10, 15, 23, 31],
             markersize=5.2, linewidth=2.2, markeredgecolor='white', markeredgewidth=0.8,
             label=r'Value Cache $\cos(\mathbf{v}^{(r)}, \mathbf{v}^{(R)})$', zorder=3)

    ax2.axhline(0.95, color='#6E7781', linestyle='--', linewidth=0.9, alpha=0.75, zorder=2)

    # Clean non-overlapping callouts
    ax2.annotate('0.808', xy=(1, k_h[0]), xytext=(-6, 26), textcoords='offset points',
                 ha='left', va='bottom', fontsize=8.4, fontweight='bold', color=c_key,
                 bbox=dict(boxstyle='round,pad=0.12', fc='white', ec='none', alpha=0.9),
                 arrowprops=dict(arrowstyle='-', color=c_key, lw=0.85, shrinkA=0, shrinkB=3), zorder=6)
    ax2.annotate('0.475', (1, v_h[0]), xytext=(10, -3), textcoords='offset points',
                 ha='left', va='center', fontsize=8.4, fontweight='bold', color=c_val)

    ax2.annotate(r'$r=6$: K $= 0.960$' + '\nwhile V $= 0.869$',
                 xy=(6, k_h[5]), xytext=(12.0, 0.77),
                 fontsize=8.3, color='#24292F',
                 bbox=dict(boxstyle='round,pad=0.25', fc='white', ec='#D0D7DE', alpha=0.96),
                 arrowprops=dict(arrowstyle='->', color=c_key, lw=1.05, connectionstyle='arc3,rad=-0.16'),
                 zorder=5)

    ax2.annotate('', xy=(1.0, k_h[0] - 0.015), xytext=(1.0, v_h[0] + 0.015),
                 arrowprops=dict(arrowstyle='<->', color='#444444', lw=1.05), zorder=4)
    ax2.annotate(r'$\Delta = +0.333$',
                 xy=(1.1, 0.64), xytext=(6.2, 0.59),
                 fontsize=8.3, fontweight='bold', color='#24292F', va='center', ha='left',
                 bbox=dict(boxstyle='round,pad=0.22', fc='white', ec='#D0D7DE', alpha=0.96),
                 arrowprops=dict(arrowstyle='->', color='#555555', lw=0.95), zorder=5)

    ax2.set_title('(b) Huginn-3.5B ($R=32$)', pad=8)
    ax2.set_xlabel('Recurrent Loop Step $r$')
    ax2.set_xticks([1, 4, 8, 12, 16, 20, 24, 28, 32])
    ax2.set_xlim(-0.2, 33.2)
    ax2.grid(True, linestyle=':', alpha=0.55)
    ax2.spines['top'].set_visible(False)
    ax2.spines['right'].set_visible(False)
    ax2.legend(loc='lower right', frameon=True, facecolor='white', edgecolor='#D0D7DE', framealpha=0.96)

    for ext in ('pdf', 'png'):
        out_p = REPO_FIG / f'fig_sec3_2_kv_evolution.{ext}'
        fig.savefig(out_p, dpi=300)
        print(f'Saved {out_p}')
    art_png = ART_DIR / 'fig_sec3_2_kv_evolution.png'
    fig.savefig(art_png, dpi=300)
    print(f'Saved {art_png}')


if __name__ == '__main__':
    main()
