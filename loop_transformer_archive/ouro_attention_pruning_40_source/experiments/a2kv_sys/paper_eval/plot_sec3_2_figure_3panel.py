"""Generate publication-quality 3-panel Section 3.2 Figure matching Base models + Huginn:
  (a) Ouro-1.4B (R=4, GSM8K, 64 samples)
  (b) Ouro-2.6B (R=4, GSM8K, 64 samples)
  (c) Huginn-3.5B (R=32, GSM8K, 64 samples)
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
    o14 = json.loads((PROBES / 'ouro_1.4b_base64.json').read_text())
    o26 = json.loads((PROBES / 'ouro_2.6b_base64.json').read_text())
    hug = json.loads((PROBES / 'huginn_3.5b_64.json').read_text())

    plt.rcParams.update({
        'font.family': 'DejaVu Sans',
        'font.size': 10.0,
        'axes.titlesize': 11.0,
        'axes.titleweight': 'bold',
        'axes.labelsize': 10.0,
        'xtick.labelsize': 9.2,
        'ytick.labelsize': 9.2,
        'legend.fontsize': 8.8,
        'axes.linewidth': 0.9,
        'grid.linewidth': 0.6,
        'pdf.fonttype': 42,
        'ps.fonttype': 42,
    })

    c_key = '#1F6FEB'
    c_val = '#D9483B'
    c_gap = '#F4E3E1'

    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.45), dpi=300, sharey=True)
    fig.subplots_adjust(left=0.06, right=0.988, top=0.84, bottom=0.165, wspace=0.075)

    for ax, data, title in [
        (axes[0], o14, '(a) Ouro-1.4B ($R=4$)'),
        (axes[1], o26, '(b) Ouro-2.6B ($R=4$)'),
    ]:
        r = np.array(data['evolution']['loops'])
        k = np.array(data['evolution']['cos_k_to_last'])
        v = np.array(data['evolution']['cos_v_to_last'])

        ax.fill_between(r, v, k, color=c_gap, alpha=0.55, zorder=1)
        ax.plot(r, k, color=c_key, marker='o', markersize=6.2, linewidth=2.2,
                markeredgecolor='white', markeredgewidth=0.85,
                label=r'Key $\cos(\mathbf{k}^{(r)}, \mathbf{k}^{(R)})$', zorder=3)
        ax.plot(r, v, color=c_val, marker='s', markersize=5.9, linewidth=2.2,
                markeredgecolor='white', markeredgewidth=0.85,
                label=r'Value $\cos(\mathbf{v}^{(r)}, \mathbf{v}^{(R)})$', zorder=3)
        ax.axhline(0.95, color='#6E7781', linestyle='--', linewidth=0.85, alpha=0.75, zorder=2)

        for xi, yi in zip(r[:3], k[:3]):
            ax.annotate(f'{yi:.3f}', (xi, yi), xytext=(0, 7), textcoords='offset points',
                        ha='center', va='bottom', fontsize=8.2, fontweight='bold', color=c_key)
        for xi, yi in zip(r[:3], v[:3]):
            ax.annotate(f'{yi:.3f}', (xi, yi), xytext=(0, -13), textcoords='offset points',
                        ha='center', va='top', fontsize=8.2, fontweight='bold', color=c_val)

        gap = k[0] - v[0]
        ax.annotate('', xy=(1.08, k[0] - 0.012), xytext=(1.08, v[0] + 0.012),
                    arrowprops=dict(arrowstyle='<->', color='#444444', lw=1.0), zorder=4)
        ax.annotate(f'$\\Delta = +{gap:.3f}$',
                    xy=(1.10, 0.5 * (k[0] + v[0])), xytext=(1.88, 0.65),
                    fontsize=8.2, fontweight='bold', color='#24292F', va='center', ha='left',
                    bbox=dict(boxstyle='round,pad=0.22', fc='white', ec='#D0D7DE', alpha=0.96),
                    arrowprops=dict(arrowstyle='->', color='#555555', lw=0.9, connectionstyle='arc3,rad=-0.12'),
                    zorder=5)

        ax.set_title(title, pad=8)
        ax.set_xlabel('Recurrent Loop Step $r$')
        ax.set_xticks([1, 2, 3, 4])
        ax.set_xlim(0.70, 4.25)
        ax.set_ylim(0.42, 1.07)
        ax.grid(True, linestyle=':', alpha=0.55)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.legend(loc='lower right', frameon=True, facecolor='white', edgecolor='#D0D7DE', framealpha=0.96)

    axes[0].set_ylabel(r'Mean Cosine Similarity to Step $R$')

    # Panel (c): Huginn-3.5B (R=32)
    ax2 = axes[2]
    r_h = np.array(hug['evolution']['loops'])
    k_h = np.array(hug['evolution']['cos_k_to_last'])
    v_h = np.array(hug['evolution']['cos_v_to_last'])

    ax2.fill_between(r_h, v_h, k_h, color=c_gap, alpha=0.55, zorder=1)
    ax2.plot(r_h, k_h, color=c_key, marker='o', markevery=[0, 3, 5, 10, 15, 23, 31],
             markersize=5.2, linewidth=2.1, markeredgecolor='white', markeredgewidth=0.75,
             label=r'Key $\cos(\mathbf{k}^{(r)}, \mathbf{k}^{(R)})$', zorder=3)
    ax2.plot(r_h, v_h, color=c_val, marker='s', markevery=[0, 3, 5, 10, 15, 23, 31],
             markersize=4.9, linewidth=2.1, markeredgecolor='white', markeredgewidth=0.75,
             label=r'Value $\cos(\mathbf{v}^{(r)}, \mathbf{v}^{(R)})$', zorder=3)
    ax2.axhline(0.95, color='#6E7781', linestyle='--', linewidth=0.85, alpha=0.75, zorder=2)

    ax2.annotate('0.808', xy=(1, k_h[0]), xytext=(-4, 38), textcoords='offset points',
                 ha='left', va='bottom', fontsize=8.2, fontweight='bold', color=c_key,
                 bbox=dict(boxstyle='round,pad=0.10', fc='white', ec='none', alpha=0.92),
                 arrowprops=dict(arrowstyle='->', color=c_key, lw=0.85, shrinkA=0, shrinkB=3), zorder=6)
    ax2.annotate('0.475', (1, v_h[0]), xytext=(9, -3), textcoords='offset points',
                 ha='left', va='center', fontsize=8.2, fontweight='bold', color=c_val)
    ax2.annotate(r'$r=6$: K $=0.960$' + '\nV $=0.869$',
                 xy=(6, k_h[5]), xytext=(13.0, 0.77),
                 fontsize=8.0, color='#24292F',
                 bbox=dict(boxstyle='round,pad=0.22', fc='white', ec='#D0D7DE', alpha=0.96),
                 arrowprops=dict(arrowstyle='->', color=c_key, lw=0.95, connectionstyle='arc3,rad=-0.16'),
                 zorder=5)
    ax2.annotate('', xy=(1.0, k_h[0] - 0.015), xytext=(1.0, v_h[0] + 0.015),
                 arrowprops=dict(arrowstyle='<->', color='#444444', lw=1.0), zorder=4)
    ax2.annotate(r'$\Delta = +0.333$',
                 xy=(1.1, 0.64), xytext=(7.2, 0.61),
                 fontsize=8.1, fontweight='bold', color='#24292F', va='center', ha='left',
                 bbox=dict(boxstyle='round,pad=0.20', fc='white', ec='#D0D7DE', alpha=0.96),
                 arrowprops=dict(arrowstyle='->', color='#555555', lw=0.9), zorder=5)

    ax2.set_title('(c) Huginn-3.5B ($R=32$)', pad=8)
    ax2.set_xlabel('Recurrent Loop Step $r$')
    ax2.set_xticks([1, 4, 8, 12, 16, 20, 24, 28, 32])
    ax2.set_xlim(-0.3, 33.2)
    ax2.grid(True, linestyle=':', alpha=0.55)
    ax2.spines['top'].set_visible(False)
    ax2.spines['right'].set_visible(False)
    ax2.legend(loc='lower right', frameon=True, facecolor='white', edgecolor='#D0D7DE', framealpha=0.96)

    for ext in ('pdf', 'png'):
        p = REPO_FIG / f'fig_sec3_2_kv_evolution_3panel.{ext}'
        fig.savefig(p, dpi=300)
        print(f'Saved {p}')
    art_p = ART_DIR / 'fig_sec3_2_kv_evolution_3panel.png'
    fig.savefig(art_p, dpi=300)
    print(f'Saved {art_p}')


if __name__ == '__main__':
    main()
