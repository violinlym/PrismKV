"""Top-Conference Publication-Grade Hardware Systems 4-Panel Figure for PrismKV.

Modeled after ActKV Fig. 10 & LoopCache Fig. 8 visual grammar:
  - Hero Crimson (#C0392B / #E05A47) for PrismKV vs muted cool/desaturated baselines
  - Crisp 4-sided box frames, subtle dashed gridlines, clean hatching on baseline bars
  - Direct speedup callout pills, zero text overlaps, pure vector PDF + 350-DPI PNG.
"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

REPO = Path('/home/manager/A_liyanmin/Project/PrismKV')
ART_DIR = Path('/home/manager/.gemini/antigravity-cli/brain/a71594ef-df43-4e01-ba47-69bc408cc56c')
HW_JSON = REPO / 'results' / 'HW_SYSTEMS_4MODULES_COMPLETE.json'
B1_JSON = REPO / 'results' / 'ablations' / 'ABLATION_B1_B2_SYSTEM.json'

# Shared PrismKV Editorial Palette (matches fig_prismkv_overview)
C_PRISM8   = '#C0392B'   # Hero Deep Crimson (PrismKV 8x / full system)
C_PRISM4   = '#E06655'   # Coral Red (PrismKV 4x / eager CUDA)
C_H2O      = '#4D908E'   # Muted Sage-Teal
C_FTS      = '#5B7FA6'   # Muted Steel-Blue
C_LOOPKV   = '#7E78A6'   # Dusty Lavender
C_FLASHLP  = '#C98A4B'   # Warm Muted Ochre
C_FULL     = '#475569'   # Slate Charcoal
C_PYTORCH  = '#94A3B8'   # Light Cool Gray (slow PyTorch gather)
C_NAVY     = '#162D4C'   # Dark Navy text/accents

plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['DejaVu Sans', 'Liberation Sans', 'Arial'],
    'mathtext.fontset': 'stixsans',
    'font.size': 9.0,
    'axes.titlesize': 10.2,
    'axes.titleweight': 'bold',
    'axes.labelsize': 9.2,
    'axes.labelweight': 'bold',
    'axes.edgecolor': '#334155',
    'axes.linewidth': 0.9,
    'xtick.labelsize': 8.5,
    'ytick.labelsize': 8.5,
    'legend.fontsize': 8.2,
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
})


def style_ax(ax, grid_axis='y'):
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_color('#334155')
        sp.set_linewidth(0.85)
    ax.grid(axis=grid_axis, linestyle='--', linewidth=0.55, color='#CBD5E1', alpha=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(direction='out', length=3.2, width=0.8, colors='#1E293B')


def main():
    hw = json.loads(HW_JSON.read_text())
    b1 = json.loads(B1_JSON.read_text())['B1_component_breakdown']
    exp13 = hw['exp1_exp2_exp3_ouro_1.4b']
    exp4 = hw['exp4_loop_scaling']

    fig, axes = plt.subplots(2, 2, figsize=(13.8, 7.7), dpi=300)
    fig.patch.set_facecolor('white')
    ax_a, ax_b = axes[0]
    ax_c, ax_d = axes[1]

    # =========================================================================
    # PANEL (a): Serving Throughput Across Context Lengths (8K -> 64K, Ouro-1.4B)
    # =========================================================================
    ctxs = ['8192', '16384', '32768', '65536']
    ctx_lbls = ['8K', '16K', '32K', '64K']
    methods_a = [
        ('full_kv',     'Full KV',      C_FULL,    '///'),
        ('fts_50',      'FTS-50%',      C_FTS,     ''),
        ('loopkv_m',    'LoopKV',       C_LOOPKV,  '..'),
        ('flashloop',   'FlashLoop',    C_FLASHLP, '\\\\'),
        ('prismkv_75',  'PrismKV 4×',   C_PRISM4,  ''),
        ('prismkv_875', 'PrismKV 8×',   C_PRISM8,  ''),
    ]
    x = np.arange(len(ctxs))
    n_m = len(methods_a)
    w = 0.128

    for mi, (mk, mlbl, mc, mhatch) in enumerate(methods_a):
        vals = []
        oom_flags = []
        for c in ctxs:
            d = exp13[c]['methods'][mk]
            if d.get('status') == 'OK':
                vals.append(float(d['peak_tok_s']))
                oom_flags.append(False)
            else:
                vals.append(0.0)
                oom_flags.append(True)
        offs = x + (mi - (n_m - 1) / 2.0) * w
        is_hero = mk.startswith('prismkv')
        bars = ax_a.bar(
            offs, vals, width=w * 0.92, color=mc,
            edgecolor='#1E293B' if is_hero else '#334155',
            linewidth=0.95 if is_hero else 0.6,
            hatch=mhatch if mhatch else None,
            alpha=0.96 if is_hero else 0.85,
            label=mlbl, zorder=3,
        )
        for bi, (bx, bv, is_oom) in enumerate(zip(offs, vals, oom_flags)):
            if is_oom:
                ax_a.text(bx, 15.0, 'OOM', color='#991B1B', fontsize=6.7, fontweight='bold',
                          ha='center', va='bottom', rotation=90,
                          bbox=dict(boxstyle='round,pad=0.14', fc='#FEE2E2', ec='#DC2626', lw=0.6), zorder=6)

    # Speedup badges above PrismKV-8x bars!
    p8_offs = x + (n_m - 1 - (n_m - 1) / 2.0) * w
    for ci, c in enumerate(ctxs):
        p8_v = float(exp13[c]['methods']['prismkv_875']['peak_tok_s'])
        fk_d = exp13[c]['methods']['full_kv']
        if fk_d.get('status') == 'OK':
            sp = p8_v / float(fk_d['peak_tok_s'])
            lbl = f'{sp:.1f}×'
        else:
            fl_v = float(exp13[c]['methods']['flashloop']['peak_tok_s'])
            lbl = f'{p8_v/fl_v:.1f}× FL'
        ax_a.annotate(
            lbl, xy=(p8_offs[ci], p8_v), xytext=(p8_offs[ci] - 0.03, p8_v * 1.24),
            fontsize=7.6, fontweight='bold', color=C_PRISM8, ha='center', va='bottom',
            bbox=dict(boxstyle='round,pad=0.18', fc='#FDF2F2', ec=C_PRISM8, lw=0.75),
            zorder=7,
        )

    ax_a.set_yscale('log')
    ax_a.set_ylim(10, 2200)
    ax_a.set_xticks(x)
    ax_a.set_xticklabels(ctx_lbls, fontweight='bold')
    ax_a.set_xlabel('Prompt Context Length (Ouro-1.4B, Single A100-40GB)')
    ax_a.set_ylabel('Peak Decode Throughput (tok/s, log)')
    ax_a.set_title('(a) End-to-End Serving Throughput Scaling', pad=7, color=C_NAVY)
    style_ax(ax_a, 'y')
    ax_a.legend(loc='upper right', ncol=2, frameon=True, facecolor='white', edgecolor='#CBD5E1',
                framealpha=0.95, fontsize=7.6, handlelength=1.4, columnspacing=0.9)

    # =========================================================================
    # PANEL (b): Max Serving Batch Size vs. Context Length (4K -> 64K)
    # =========================================================================
    ctxs_b = ['4096', '8192', '16384', '32768', '65536']
    xb = np.arange(len(ctxs_b))
    xb_lbls = ['4K', '8K', '16K', '32K', '64K']

    lines_b = [
        ('prismkv_875', 'PrismKV 8× (Ours)', C_PRISM8,  '-',  'o', 2.4, 7.0),
        ('prismkv_75',  'PrismKV 4× (Ours)', C_PRISM4,  '-',  's', 2.0, 6.0),
        ('flashloop',   'FlashLoop',         C_FLASHLP, '--', '^', 1.6, 5.8),
        ('loopkv_m',    'LoopKV',            C_LOOPKV,  '-.', 'D', 1.5, 5.2),
        ('fts_50',      'FTS-50%',           C_FTS,     ':',  'v', 1.6, 5.5),
        ('full_kv',     'Full KV',           C_FULL,    '--', 'X', 1.8, 6.2),
    ]
    for mk, mlbl, mc, mls, mmk, mlw, mms in lines_b:
        xs_ok, ys_ok = [], []
        for xi, c in enumerate(ctxs_b):
            d = exp13[c]['methods'][mk]
            if d.get('status') == 'OK':
                xs_ok.append(xi)
                ys_ok.append(int(d['b_max']))
        is_hero = mk.startswith('prismkv')
        ax_b.plot(
            xs_ok, ys_ok, color=mc, linestyle=mls, marker=mmk,
            linewidth=mlw, markersize=mms,
            markeredgecolor='#1E293B' if is_hero else 'white',
            markeredgewidth=0.75, label=mlbl, zorder=5 if is_hero else 3.5,
        )

    # Mark Full KV OOM at 64K explicitly
    ax_b.scatter([4], [0.75], s=95, marker='X', color='#991B1B', zorder=6)
    ax_b.annotate('Full KV OOM\n(51 GB > 40 GB)', xy=(4, 0.78), xytext=(2.82, 0.88),
                  fontsize=7.3, fontweight='bold', color='#991B1B', ha='center',
                  bbox=dict(boxstyle='round,pad=0.18', fc='#FEE2E2', ec='#DC2626', lw=0.7),
                  arrowprops=dict(arrowstyle='->', color='#991B1B', lw=1.0), zorder=7)

    # Highlight 10x Batch Size gain at 32K & B=5 at 64K
    ax_b.annotate('', xy=(3, 10), xytext=(3, 1.05),
                  arrowprops=dict(arrowstyle='<->', color=C_PRISM8, lw=1.4), zorder=6)
    ax_b.text(2.74, 3.6, '10× Batch\n(10 vs 1)', color=C_PRISM8, fontsize=7.5, fontweight='bold',
              ha='right', va='center',
              bbox=dict(boxstyle='round,pad=0.18', fc='#FDF2F2', ec=C_PRISM8, lw=0.75), zorder=7)

    # Note on FlashLoop/LoopKV: high B_max yet slow decode
    ax_b.annotate('PrismKV 8×: B=5\n(122 tok/s!)', xy=(4, 5), xytext=(3.95, 16.5),
                  fontsize=7.4, fontweight='bold', color=C_PRISM8, ha='right',
                  bbox=dict(boxstyle='round,pad=0.18', fc='#FDF2F2', ec=C_PRISM8, lw=0.75),
                  arrowprops=dict(arrowstyle='->', color=C_PRISM8, lw=1.0), zorder=7)

    ax_b.set_yscale('log')
    ax_b.set_ylim(0.55, 130)
    ax_b.set_yticks([1, 2, 5, 10, 20, 50, 100])
    ax_b.set_yticklabels(['1', '2', '5', '10', '20', '50', '100'])
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels(xb_lbls, fontweight='bold')
    ax_b.set_xlabel('Prompt Context Length (Ouro-1.4B, Single A100-40GB)')
    ax_b.set_ylabel('Max Serving Batch Size $B_{\\max}$ (log)')
    ax_b.set_title('(b) Maximum Concurrent Batch Capacity', pad=7, color=C_NAVY)
    style_ax(ax_b, 'both')
    ax_b.legend(loc='lower left', ncol=2, frameon=True, facecolor='white', edgecolor='#CBD5E1',
                framealpha=0.95, fontsize=7.5, handlelength=1.8, columnspacing=0.8)

    # =========================================================================
    # PANEL (c): Loop Depth Scaling (R = 2 -> 32, Ouro-1.4B & Huginn-3.5B @ 4K)
    # =========================================================================
    Rs = [2, 4, 8, 16, 32]
    xr = np.arange(len(Rs))
    ouro4k = exp4['ouro_1.4b_ctx4096']
    hug4k = exp4['huginn_3.5b_ctx4096']

    def _sp(src, m):
        return [float(src[str(r)][m]['peak_tok_s']) / float(src[str(r)]['full_kv']['peak_tok_s']) for r in Rs]

    o_p8  = _sp(ouro4k, 'prismkv_875')
    o_p4  = _sp(ouro4k, 'prismkv_75')
    o_fts = _sp(ouro4k, 'fts_50')
    h_p8  = _sp(hug4k,  'prismkv_875_long')
    h_p4  = _sp(hug4k,  'prismkv_75_long')
    h_fts = _sp(hug4k,  'fts_50')

    ax_c.axhline(1.0, color=C_FULL, linestyle='--', linewidth=1.35, label='Full KV (1.0×)', zorder=2)
    ax_c.plot(xr, o_p8,  color=C_PRISM8, lw=2.5, marker='o', ms=7.2, mec='#1E293B', mew=0.8, label='Ouro-1.4B · PrismKV 8×', zorder=6)
    ax_c.plot(xr, h_p8,  color=C_PRISM8, lw=2.0, ls='--', marker='^', ms=6.8, mec='#1E293B', mew=0.75, label='Huginn-3.5B · PrismKV 8×', zorder=5.5)
    ax_c.plot(xr, o_p4,  color=C_PRISM4, lw=2.0, marker='s', ms=6.0, mec='#1E293B', mew=0.7, label='Ouro-1.4B · PrismKV 4×', zorder=5)
    ax_c.plot(xr, h_p4,  color='#0E7C7B', lw=1.9, ls='--', marker='D', ms=5.6, mec='#1E293B', mew=0.65, label='Huginn-3.5B · PrismKV 4×', zorder=4.5)
    ax_c.plot(xr, o_fts, color=C_FTS,    lw=1.5, ls=':', marker='v', ms=5.5, mec='white', mew=0.6, label='Ouro-1.4B · FTS-50%', zorder=3.5)
    ax_c.plot(xr, h_fts, color='#64748B', lw=1.5, ls=':', marker='x', ms=5.8, label='Huginn-3.5B · FTS-50%', zorder=3.5)

    # Shaded advantage zone under Ouro-1.4B PrismKV 8x
    ax_c.fill_between(xr, 1.0, o_p8, color=C_PRISM8, alpha=0.07, zorder=1)

    # Direct endpoint callouts at R=32 (zero overlap with lines!)
    ax_c.annotate(f'{o_p8[-1]:.2f}× (B=10 vs 1)', xy=(4, o_p8[-1]), xytext=(2.85, 8.65),
                  fontsize=7.6, fontweight='bold', color=C_PRISM8, ha='center',
                  bbox=dict(boxstyle='round,pad=0.18', fc='#FDF2F2', ec=C_PRISM8, lw=0.75),
                  arrowprops=dict(arrowstyle='->', color=C_PRISM8, lw=1.0), zorder=7)
    ax_c.annotate(f'{h_p8[-1]:.2f}×\n(109 vs 17 tok/s)', xy=(4, h_p8[-1]), xytext=(3.68, 4.95),
                  fontsize=7.3, fontweight='bold', color='#8E1C16', ha='center',
                  bbox=dict(boxstyle='round,pad=0.18', fc='#FFF7F7', ec='#8E1C16', lw=0.7),
                  arrowprops=dict(arrowstyle='->', color='#8E1C16', lw=0.95), zorder=7)

    # Callout box noting 8K R=32 Full KV OOM cleanly in open bottom-right space!
    ax_c.text(0.97, 0.23, 'At 8K, $R\\!=\\!32$: Full KV OOMs (51.5 GB);\nPrismKV 8× serves $B\\!=\\!5$ at 37.5 tok/s!',
              transform=ax_c.transAxes, fontsize=7.2, fontweight='bold', color=C_NAVY,
              ha='right', va='bottom',
              bbox=dict(boxstyle='round,pad=0.22', fc='#F1F5F9', ec='#94A3B8', lw=0.7), zorder=7)

    ax_c.set_xticks(xr)
    ax_c.set_xticklabels([f'$R={r}$' for r in Rs], fontweight='bold')
    ax_c.set_ylim(0.4, 9.6)
    ax_c.set_xlabel('Recurrent Loop Depth $R$ (Prompt $N=4096$, Single A100-40GB)')
    ax_c.set_ylabel('Decode Throughput Speedup vs. Full KV')
    ax_c.set_title('(c) Monotonic Speedup Scaling with Loop Depth ($R=2\\!\\to\\!32$)', pad=7, color=C_NAVY)
    style_ax(ax_c, 'both')
    ax_c.legend(loc='upper left', ncol=1, frameon=True,
                facecolor='white', edgecolor='#CBD5E1', framealpha=0.95, fontsize=7.15,
                handlelength=1.7, borderpad=0.35, labelspacing=0.26)

    # =========================================================================
    # PANEL (d): System Co-Design Ablation (B1: Gather -> Custom CUDA -> Graph)
    # =========================================================================
    b1_ctxs = ['8192', '16384', '32768']
    b1_lbls = ['8K', '16K', '32K']
    xd = np.arange(len(b1_ctxs))
    wd = 0.20

    s_full  = [1.0, 1.0, 1.0]
    s_pt    = [float(b1[c]['br_0.175']['step1_decoupled_pytorch_gather']['speedup_peak_vs_full']) for c in b1_ctxs]
    s_eager = [float(b1[c]['br_0.175']['step2_custom_cuda_eager']['speedup_peak_vs_full']) for c in b1_ctxs]
    s_graph = [float(b1[c]['br_0.175']['step3_custom_cuda_graph']['speedup_peak_vs_full']) for c in b1_ctxs]

    ax_d.axhline(1.0, color=C_FULL, linestyle='--', linewidth=1.2, zorder=2)
    b_0 = ax_d.bar(xd - 1.5 * wd, s_full,  wd * 0.92, color=C_FULL,    edgecolor='#1E293B', lw=0.65, hatch='///', alpha=0.82, label='Full KV (Baseline 1.0×)', zorder=3)
    b_1 = ax_d.bar(xd - 0.5 * wd, s_pt,    wd * 0.92, color=C_PYTORCH, edgecolor='#334155', lw=0.65, hatch='xx',  alpha=0.9,  label='PrismKV + PyTorch Gather', zorder=3)
    b_2 = ax_d.bar(xd + 0.5 * wd, s_eager, wd * 0.92, color=C_PRISM4,  edgecolor='#1E293B', lw=0.85, alpha=0.95, label='+ Custom BF16 CUDA (Eager)', zorder=3)
    b_3 = ax_d.bar(xd + 1.5 * wd, s_graph, wd * 0.92, color=C_PRISM8,  edgecolor='#1E293B', lw=0.95, alpha=0.98, label='+ Whole-Step CUDA Graph (Full)', zorder=3)

    # Value labels on bars
    for i in range(len(b1_ctxs)):
        ax_d.text(xd[i] - 0.5 * wd, s_pt[i] + 0.12, f'{s_pt[i]:.2f}×', color='#475569', fontsize=7.2, fontweight='bold', ha='center', va='bottom', zorder=5)
        ax_d.text(xd[i] + 0.5 * wd, s_eager[i] + 0.10, f'{s_eager[i]:.2f}×', color='#9A3412', fontsize=7.3, fontweight='bold', ha='center', va='bottom', zorder=5)
        ax_d.text(xd[i] + 1.5 * wd, s_graph[i] + 0.12, f'{s_graph[i]:.2f}×', color=C_PRISM8, fontsize=7.9, fontweight='bold', ha='center', va='bottom',
                  bbox=dict(boxstyle='round,pad=0.14', fc='#FDF2F2', ec=C_PRISM8, lw=0.65), zorder=6)

    # Dramatic curved co-design arrow at 32K from 0.31x -> 5.04x (16.3x kernel+graph boost!)
    ax_d.annotate(
        'Co-Design Gain: 16.3×\n(0.31× → 5.04× @ 32K)',
        xy=(2 + 1.5 * wd, 5.55), xytext=(1.72, 6.45),
        fontsize=7.5, fontweight='bold', color=C_PRISM8, ha='center',
        bbox=dict(boxstyle='round,pad=0.20', fc='#FDF2F2', ec=C_PRISM8, lw=0.8),
        arrowprops=dict(arrowstyle='->', color=C_PRISM8, lw=1.15, connectionstyle='arc3,rad=-0.12'),
        zorder=7,
    )

    # Secondary B=1 TPOT callout neatly below 2-col top legend, well above 8K bars (y<=4.55)!
    ax_d.text(0.025, 0.77, 'Low-Batch ($B\\!=\\!1$, 32K) TPOT:\nEager 34.0 → Graph 16.6 ms (2.05×)',
              transform=ax_d.transAxes, fontsize=7.15, fontweight='bold', color='#0E7C7B',
              ha='left', va='top',
              bbox=dict(boxstyle='round,pad=0.22', fc='#F0FDFA', ec='#0E7C7B', lw=0.75), zorder=7)

    ax_d.set_xticks(xd)
    ax_d.set_xticklabels(b1_lbls, fontweight='bold')
    ax_d.set_ylim(0, 7.7)
    ax_d.set_xlabel('Prompt Context Length (5.7× Budget, Ouro-1.4B)')
    ax_d.set_ylabel('Peak Throughput Speedup vs. Full KV')
    ax_d.set_title('(d) System Co-Design Breakdown (Module B1)', pad=7, color=C_NAVY)
    style_ax(ax_d, 'y')
    ax_d.legend(loc='upper left', ncol=2, frameon=True,
                facecolor='white', edgecolor='#CBD5E1', framealpha=0.96, fontsize=7.0,
                borderpad=0.32, labelspacing=0.25, columnspacing=0.8, handlelength=1.4)

    fig.tight_layout(w_pad=2.1, h_pad=2.2)
    out_pdf = REPO / 'figures' / 'fig_hw_systems_4modules.pdf'
    out_png = REPO / 'figures' / 'fig_hw_systems_4modules.png'
    art_png = ART_DIR / 'fig_hw_systems_4modules.png'
    fig.savefig(out_pdf, bbox_inches='tight', pad_inches=0.06)
    fig.savefig(out_png, dpi=350, bbox_inches='tight', pad_inches=0.06)
    fig.savefig(art_png, dpi=350, bbox_inches='tight', pad_inches=0.06)
    print(f'SAVED -> {out_pdf}\n         {out_png}\n         {art_png}')
    plt.close(fig)


if __name__ == '__main__':
    main()
