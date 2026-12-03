"""Publication-Grade Vector Algorithm & System Overview Figure for PrismKV.

Outputs pure vector PDF + SVG + 350-DPI inspection PNG into `/home/manager/A_liyanmin/Project/PrismKV/figures/`.
Inspired by top systems/ML conference overview diagrams (ActKV Fig. 5 & LoopCache Fig. 1/6), upgraded
with real miniature geometric manifold/Voronoi diagrams, convex-hull Lagrange dual visualization,
emergent two-regime K–V budget decoupling cards, and unified dual-indirection HBM slab architecture.
"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Polygon, Rectangle

OUT_DIR = Path('/home/manager/A_liyanmin/Project/PrismKV/figures')
ART_DIR = Path('/home/manager/.gemini/antigravity-cli/brain/a71594ef-df43-4e01-ba47-69bc408cc56c')
OUT_DIR.mkdir(parents=True, exist_ok=True)
ART_DIR.mkdir(parents=True, exist_ok=True)

# Harmonized Top-Conference Vector Palette (ActKV/LoopCache inspired + refined editorial contrast)
NAVY_DARK   = '#162D4C'   # Header bars & primary typography
NAVY_MID    = '#2C4C7E'   # Loop workflow accent
SLATE_TEXT  = '#1E293B'   # Main body text
MUTED_TEXT  = '#475569'   # Subtitles & annotations
BORDER_GRAY = '#CBD5E1'   # Subtle inner card borders
CARD_BG     = '#F8FAFC'   # Light canvas tint

CRIMSON     = '#C0392B'   # Hero Key-Path / PrismKV highlight
CRIMSON_BG  = '#FDF3F2'   # Soft blush panel bg
CRIMSON_LT  = '#F5B7B1'   # Light crimson fill

TEAL        = '#0E7C7B'   # Value-Path / Centroid accent
TEAL_BG     = '#F1FAF9'   # Soft mint panel bg
TEAL_LT     = '#A3E4D7'   # Light teal fill

INDIGO      = '#4338CA'   # Joint Dual Solver accent
INDIGO_BG   = '#F4F3FF'   # Soft indigo panel bg
INDIGO_LT   = '#C7D2FE'   # Light indigo fill

AMBER       = '#C26D0A'   # Recurrent loop / Feedback accent
AMBER_BG    = '#FFFBEB'   # Soft warm cream bg

GREEN_OK    = '#15803D'   # Positive takeaway checkmark

plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['DejaVu Sans', 'Liberation Sans', 'Arial'],
    'mathtext.fontset': 'stixsans',
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
    'svg.fonttype': 'none',
})


def rbox(ax, x, y, w, h, fc='#FFFFFF', ec=BORDER_GRAY, lw=1.0, r=0.6, ls='-', zorder=2, shadow=False, alpha=1.0):
    if shadow:
        sh = FancyBboxPatch(
            (x + 0.24, y - 0.24), w, h,
            boxstyle=f'round,pad=0,rounding_size={r}',
            facecolor='#0F172A', edgecolor='none', alpha=0.065, zorder=zorder - 0.5,
        )
        ax.add_patch(sh)
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f'round,pad=0,rounding_size={r}',
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, alpha=alpha, zorder=zorder,
    )
    ax.add_patch(p)
    return p


def header_bar(ax, x, y, w, h, badge, title, question, badge_color, zorder=5):
    rbox(ax, x, y, w, h, fc=NAVY_DARK, ec=NAVY_DARK, lw=0.8, r=0.55, zorder=zorder)
    ax.add_patch(Rectangle((x, y), w, h * 0.42, facecolor=NAVY_DARK, edgecolor='none', zorder=zorder))
    bw = 3.2 if len(badge) <= 3 else 4.2
    rbox(ax, x + 0.8, y + 0.55, bw, h - 1.1, fc=badge_color, ec='none', r=0.4, zorder=zorder + 1)
    ax.text(x + 0.8 + bw / 2, y + h / 2, badge, color='white', fontsize=8.8, fontweight='bold',
            ha='center', va='center', zorder=zorder + 2)
    ax.text(x + 1.45 + bw, y + h / 2, title, color='white', fontsize=9.6, fontweight='bold',
            ha='left', va='center', zorder=zorder + 2)
    if question:
        qw = max(10.8, len(question) * 0.49 + 1.8)
        rbox(ax, x + w - qw - 0.7, y + 0.55, qw, h - 1.1, fc='#2A476E', ec='#5A7BA6', lw=0.65, r=0.45, zorder=zorder + 1)
        ax.text(x + w - qw / 2 - 0.7, y + h / 2, question, color='#E2E8F0', fontsize=7.5, style='italic',
                fontweight='bold', ha='center', va='center', zorder=zorder + 2)


def arrow(ax, x0, y0, x1, y1, color=NAVY_MID, lw=1.5, rad=0.0, ls='-', ms=11, zorder=8):
    a = FancyArrowPatch(
        (x0, y0), (x1, y1),
        connectionstyle=f'arc3,rad={rad}',
        arrowstyle=f'-|>,head_length={ms*0.55},head_width={ms*0.33}',
        color=color, linewidth=lw, linestyle=ls, zorder=zorder,
        shrinkA=0, shrinkB=0,
    )
    ax.add_patch(a)
    return a


def takeaway_strip(ax, x, y, w, h, text, accent=GREEN_OK, bg='#F0FDF4', ec='#BBF7D0', zorder=4):
    rbox(ax, x, y, w, h, fc=bg, ec=ec, lw=0.85, r=0.4, zorder=zorder)
    ax.text(x + 0.85, y + h / 2, '✓', color=accent, fontsize=9.8, fontweight='bold',
            ha='left', va='center', zorder=zorder + 1)
    ax.text(x + 2.35, y + h / 2, text, color=SLATE_TEXT, fontsize=7.6, fontweight='bold',
            ha='left', va='center', zorder=zorder + 1)


def draw_overview():
    fig, ax = plt.subplots(figsize=(16.2, 9.2), dpi=300)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 58)
    ax.axis('off')
    fig.patch.set_facecolor('white')

    # ==========================================================================
    # LEFT PANEL: LOOPED TRANSFORMER RECURRENT WORKFLOW (x=0.8..22.6, y=1.2..56.8)
    # ==========================================================================
    lx, ly, lw, lh = 0.8, 1.2, 21.8, 55.6
    rbox(ax, lx, ly, lw, lh, fc=CARD_BG, ec=NAVY_MID, lw=1.25, r=0.7, zorder=1, shadow=True)
    header_bar(ax, lx, ly + lh - 3.6, lw, 3.6, 'LT', 'Looped Transformer', '', AMBER, zorder=4)
    ax.text(lx + lw / 2, ly + lh - 5.1, 'Shared Weights $W_\\theta$ · $R$ Recurrent Loops',
            color=MUTED_TEXT, fontsize=7.6, style='italic', ha='center', va='center', zorder=5)

    # Input tokens -> Embed box
    rbox(ax, lx + 2.0, 46.8, lw - 4.0, 3.4, fc='white', ec='#94A3B8', lw=0.95, r=0.45, zorder=3)
    ax.text(lx + lw / 2, 48.5, 'Prompt / Decode Token  $x_t$', color=SLATE_TEXT, fontsize=8.2,
            fontweight='bold', ha='center', va='center', zorder=4)
    arrow(ax, lx + lw / 2, 46.8, lx + lw / 2, 44.65, color=NAVY_MID, lw=1.45, ms=10)

    # Recurrent Block container (dashed warm amber box)
    rbx, rby, rbw, rbh = lx + 1.1, 19.6, lw - 2.2, 25.0
    rbox(ax, rbx, rby, rbw, rbh, fc=AMBER_BG, ec=AMBER, lw=1.15, ls='--', r=0.65, zorder=2)
    ax.text(rbx + 0.9, rby + rbh - 1.35, 'Recurrent Block $f_\\theta$ (Loops $r=0\\ldots R\\!-\\!1$)',
            color='#92400E', fontsize=7.4, fontweight='bold', ha='left', va='center', zorder=4)

    # Shared-Weight Transformer Stack shifted right so loop arrow stays cleanly INSIDE rbx!
    sx, sy, sw, sh = rbx + 2.4, rby + 4.3, 7.6, 17.5
    rbox(ax, sx, sy, sw, sh, fc='white', ec=NAVY_MID, lw=1.1, r=0.5, zorder=3, shadow=True)
    ax.text(sx + sw / 2, sy + sh - 1.45, 'Shared Stack', color=NAVY_DARK, fontsize=7.5, fontweight='bold', ha='center', va='center', zorder=4)
    for idx, (lbl, fc_b) in enumerate([('Layer 0', '#DBEAFE'), ('Layer 1', '#E2E8F0'), ('⋮', 'none'), ('Layer $L\\!-\\!1$', '#E2E8F0')]):
        by_i = sy + sh - 4.55 - idx * 3.1
        if fc_b != 'none':
            rbox(ax, sx + 0.65, by_i, sw - 1.3, 2.35, fc=fc_b, ec='#64748B', lw=0.65, r=0.3, zorder=4)
        ax.text(sx + sw / 2, by_i + 1.18, lbl, color=SLATE_TEXT, fontsize=7.1, fontweight='bold', ha='center', va='center', zorder=5)

    # Crisp orthogonal-rounded recurrence loop arrow strictly INSIDE dashed amber container
    # Exits Layer L-1 (bottom), routes up left edge, enters Layer 0 (top)!
    ax.plot([sx + 1.5, sx + 1.5, rbx + 0.95, rbx + 0.95, sx + 1.5],
            [sy, sy - 1.15, sy - 1.15, sy + sh + 0.85, sy + sh + 0.85],
            color=AMBER, lw=1.65, solid_joinstyle='round', zorder=6)
    arrow(ax, sx + 1.5, sy + sh + 0.85, sx + 1.5, sy + sh + 0.05, color=AMBER, lw=1.65, ms=8.5, zorder=7)
    rbox(ax, rbx + 0.35, sy + sh / 2 - 1.3, 1.3, 2.6, fc=AMBER, ec='none', r=0.25, zorder=7)
    ax.text(rbx + 1.0, sy + sh / 2, '$r\\!+\\!1$', color='white', fontsize=6.4, fontweight='bold',
            rotation=90, ha='center', va='center', zorder=8)
    ax.text(sx + sw / 2 - 0.3, rby + 2.05, 'Loop $h^{(r)}\\!\\to\\!h^{(r+1)}$',
            color='#92400E', fontsize=6.8, fontweight='bold', ha='center', va='center', zorder=6)

    # 4 Loop-Specific KV Cache Ribbons on right inside recurrent box (visualizing R× explosion!)
    kx, kw = sx + sw + 1.25, 7.45
    ax.text(kx + kw / 2, sy + sh - 0.45, 'Loop-Specific KV', color=NAVY_DARK, fontsize=7.2, fontweight='bold', ha='center', va='center', zorder=4)
    for r_i in range(4):
        ry_i = sy + sh - 4.3 - r_i * 3.65
        rbox(ax, kx, ry_i, kw * 0.48, 2.75, fc='#FADBD8' if r_i < 2 else '#F5B7B1', ec=CRIMSON, lw=0.75, r=0.25, zorder=4)
        rbox(ax, kx + kw * 0.52, ry_i, kw * 0.48, 2.75, fc='#D4EFDF' if r_i < 2 else '#A3E4D7', ec=TEAL, lw=0.75, r=0.25, zorder=4)
        ax.text(kx + kw * 0.24, ry_i + 1.38, f'$K^{{({r_i})}}$', color='#7B241C', fontsize=7.2, fontweight='bold', ha='center', va='center', zorder=5)
        ax.text(kx + kw * 0.76, ry_i + 1.38, f'$V^{{({r_i})}}$', color='#0B5345', fontsize=7.2, fontweight='bold', ha='center', va='center', zorder=5)
        arrow(ax, sx + sw + 0.05, ry_i + 1.38, kx - 0.08, ry_i + 1.38, color='#64748B', lw=0.9, ms=7, zorder=5)

    # Red callout badge highlighting R× memory bottleneck
    rbox(ax, kx - 0.2, rby + 0.95, kw + 0.4, 2.5, fc='#FEE2E2', ec=CRIMSON, lw=0.9, r=0.35, zorder=5)
    ax.text(kx + kw / 2, rby + 2.2, '$R\\times$ KV Blow-Up!', color=CRIMSON, fontsize=7.2, fontweight='bold', ha='center', va='center', zorder=6)

    # Down arrow from Recurrent Block -> LM Head -> Next Token
    arrow(ax, lx + lw / 2, rby, lx + lw / 2, 16.5, color=NAVY_MID, lw=1.45, ms=10)
    rbox(ax, lx + 2.3, 12.6, lw - 4.6, 3.8, fc='white', ec=NAVY_MID, lw=1.0, r=0.45, zorder=3)
    ax.text(lx + lw / 2, 15.1, 'Final Norm + LM Head', color=NAVY_DARK, fontsize=8.0, fontweight='bold', ha='center', va='center', zorder=4)
    ax.text(lx + lw / 2, 13.5, 'Next Token  $y_t$', color=MUTED_TEXT, fontsize=7.4, ha='center', va='center', zorder=4)

    # Online Attention Telemetry Box at bottom of Left Column
    rbox(ax, lx + 1.1, 2.3, lw - 2.2, 8.4, fc='#EEF2FF', ec=INDIGO, lw=1.0, r=0.5, zorder=3)
    ax.text(lx + lw / 2, 9.3, 'Online Attention Telemetry', color=INDIGO, fontsize=7.9, fontweight='bold', ha='center', va='center', zorder=4)
    ax.text(lx + lw / 2, 7.35, '• Recency-weighted mass $\\alpha_{l,r,h,t}$', color=SLATE_TEXT, fontsize=6.9, ha='center', va='center', zorder=4)
    ax.text(lx + lw / 2, 5.7, '• Pooled peak $\\hat{p}_{l,h,t}$ & 6-pair $d_{rs}$', color=SLATE_TEXT, fontsize=6.9, ha='center', va='center', zorder=4)
    rbox(ax, lx + 2.0, 2.95, lw - 4.0, 1.85, fc='white', ec=INDIGO, lw=0.75, r=0.3, zorder=4)
    ax.text(lx + lw / 2, 3.88, 'Feeds (A)&(B) at Prefill + $\\Delta\\!=\\!32$', color=INDIGO, fontsize=6.6, fontweight='bold', ha='center', va='center', zorder=5)

    # ==========================================================================
    # MAIN BRIDGE ARROWS: Left Workflow <-> PrismKV Engine (x=22.6 <-> 25.0)
    # ==========================================================================
    # Arrow 1: Loop KV States -> Panel (A) Strategy Decoupling (Prefill & periodic recompress)
    arrow(ax, lx + lw, 38.0, 24.95, 38.0, color=CRIMSON, lw=2.0, ms=12, zorder=9)
    ax.text(23.8, 40.7, 'Raw\n$K,V$', color=CRIMSON, fontsize=7.0, fontweight='bold', ha='center', va='center', zorder=9)
    # Arrow 2: Panel (C) Zero-Copy Kernel -> Looped Transformer (decode attention read)
    arrow(ax, 25.0, 15.0, lx + lw + 0.05, 15.0, color=TEAL, lw=2.0, ms=12, zorder=11)
    ax.text(23.8, 17.8, 'Zero-\nCopy\nAttn', color=TEAL, fontsize=6.5, fontweight='bold', ha='center', va='center',
            bbox=dict(boxstyle='round,pad=0.14', fc='white', ec='none', alpha=0.96), zorder=12)
    # Arrow 3: Fused Stats from Panel (C) CUDA Kernel -> Online Attention Telemetry (leftward!)
    arrow(ax, 25.0, 6.2, lx + lw + 0.05, 6.2, color=INDIGO, lw=1.65, ls='--', ms=10, zorder=11)
    ax.text(23.8, 4.1, 'Fused\nStats', color=INDIGO, fontsize=6.5, fontweight='bold', ha='center', va='center', zorder=11)
    # Continuous closed-loop dotted feedback from Telemetry -> Panel (A)/(B) every Delta=32
    ax.plot([lx + lw, 23.8, 23.8], [9.2, 9.2, 31.2], color=INDIGO, lw=1.15, ls=':', zorder=7)
    arrow(ax, 23.8, 31.2, 24.95, 31.2, color=INDIGO, lw=1.25, ls=':', ms=8, zorder=8)
    ax.text(23.8, 26.8, '$\\Delta\\!=\\!32$', color=INDIGO, fontsize=6.1, fontweight='bold',
            ha='center', va='center', bbox=dict(boxstyle='round,pad=0.15', fc='white', ec=INDIGO_LT, lw=0.6), zorder=10)

    # ==========================================================================
    # TOP-LEFT MODULE (A): K–V STRATEGY DECOUPLING (x=25.0..61.2, y=23.4..56.8)
    # ==========================================================================
    ax_x, ax_y, ax_w, ax_h = 25.0, 23.4, 36.2, 33.4
    rbox(ax, ax_x, ax_y, ax_w, ax_h, fc='white', ec='#94A3B8', lw=1.2, r=0.7, zorder=1, shadow=True)
    header_bar(ax, ax_x, ax_y + ax_h - 3.6, ax_w, 3.6, '(A)', 'K–V Strategy Decoupling',
               'How to compress K vs. V?', CRIMSON, zorder=4)

    # --- Sub-card A1: Key Path (On-Manifold Exact Subset) ---
    k1x, k1y, k1w, k1h = ax_x + 1.0, ax_y + 4.4, 16.7, 24.4
    rbox(ax, k1x, k1y, k1w, k1h, fc=CRIMSON_BG, ec=CRIMSON, lw=1.05, r=0.55, zorder=2)
    rbox(ax, k1x + 0.7, k1y + k1h - 3.0, k1w - 1.4, 2.35, fc=CRIMSON, ec='none', r=0.35, zorder=3)
    ax.text(k1x + k1w / 2, k1y + k1h - 1.82, 'Keys ($K$): On-Manifold Exact',
            color='white', fontsize=8.0, fontweight='bold', ha='center', va='center', zorder=4)
    ax.text(k1x + k1w / 2, k1y + k1h - 4.2, 'Non-linear RoPE / Softmax Logits',
            color='#7B241C', fontsize=7.0, style='italic', ha='center', va='center', zorder=4)

    # Miniature Geometric Diagram A1: Curved RoPE Manifold + 4 Loop Keys + Off-Manifold Centroid X!
    gx0, gy0, gw0, gh0 = k1x + 0.9, k1y + 6.4, k1w - 1.8, 12.6
    rbox(ax, gx0, gy0, gw0, gh0, fc='white', ec='#F5B7B1', lw=0.8, r=0.4, zorder=3)
    # Smooth curved manifold arc with clean headroom at top & bottom for labels!
    t_arc = np.linspace(0.08, 0.92, 80)
    mx = gx0 + 1.35 + t_arc * (gw0 - 2.7)
    my = gy0 + 3.25 + 6.15 * np.sin(np.pi * t_arc) ** 0.85
    ax.plot(mx, my, color='#64748B', lw=1.35, ls='--', zorder=4)
    ax.text(gx0 + gw0 / 2, gy0 + gh0 - 0.95, 'Curved RoPE Key Manifold $\\mathcal{M}_K$',
            color='#475569', fontsize=6.6, style='italic', fontweight='bold', ha='center', va='center', zorder=5)

    # 4 Loop Key points ON the manifold: r=0 (kept), r=1 (dropped->0), r=2 (kept), r=3 (dropped->2)
    ts_k = [0.14, 0.34, 0.66, 0.86]
    pts_k = [(gx0 + 1.35 + t * (gw0 - 2.7), gy0 + 3.25 + 6.15 * np.sin(np.pi * t) ** 0.85) for t in ts_k]
    kept_k = {0, 2}
    # Routing arrows along manifold (k1->k0, k3->k2)
    arrow(ax, pts_k[1][0] - 0.35, pts_k[1][1] - 0.25, pts_k[0][0] + 0.42, pts_k[0][1] + 0.32, color=CRIMSON, lw=1.3, rad=0.18, ms=8, zorder=6)
    arrow(ax, pts_k[3][0] - 0.35, pts_k[3][1] + 0.32, pts_k[2][0] + 0.42, pts_k[2][1] - 0.20, color=CRIMSON, lw=1.3, rad=-0.18, ms=8, zorder=6)
    label_offsets_k = [(-1.15, 0.45), (-0.35, 1.35), (0.35, 1.35), (1.15, 0.45)]
    for i, (px, py) in enumerate(pts_k):
        if i in kept_k:
            ax.scatter([px], [py], s=76, color=CRIMSON, edgecolors='#1A1A1A', linewidths=0.9, zorder=7)
            ax.scatter([px], [py], s=180, facecolors='none', edgecolors=CRIMSON, linewidths=1.05, ls=':', zorder=6)
        else:
            ax.scatter([px], [py], s=54, color='white', edgecolors=CRIMSON, linewidths=1.15, zorder=7)
        dx_l, dy_l = label_offsets_k[i]
        ax.text(px + dx_l, py + dy_l, f'$k^{{({i})}}$', color=CRIMSON if i in kept_k else '#64748B',
                fontsize=7.4, fontweight='bold', ha='center', va='center', zorder=8)

    # Off-manifold Centroid-K warning point: chord from k0 to k3 clearly shows off-manifold midpoint!
    cx_k = 0.5 * (pts_k[0][0] + pts_k[3][0])
    cy_k = 0.5 * (pts_k[0][1] + pts_k[3][1]) - 0.65
    ax.plot([pts_k[0][0], cx_k, pts_k[3][0]], [pts_k[0][1], cy_k, pts_k[3][1]], color='#94A3B8', lw=0.85, ls=':', zorder=4.5)
    ax.scatter([cx_k], [cy_k], s=68, marker='X', color='#991B1B', zorder=7)
    ax.text(cx_k, gy0 + 1.35, 'Centroid-$K$ ✗ (Off-Manifold!)', color='#991B1B',
            fontsize=6.5, fontweight='bold', ha='center', va='center', zorder=8)

    # Bottom rule & empirical proof pill for Keys
    rbox(ax, k1x + 0.9, k1y + 0.9, k1w - 1.8, 4.7, fc='white', ec='#F5B7B1', lw=0.8, r=0.35, zorder=3)
    ax.text(k1x + k1w / 2, k1y + 4.35, 'Route dropped $r$ to nearest kept $j^*\\!\\in\\!S_K$',
            color=SLATE_TEXT, fontsize=6.7, fontweight='bold', ha='center', va='center', zorder=4)
    ax.text(k1x + k1w / 2, k1y + 2.85, '$j^*(r) = \\arg\\min_{j\\in S_K} \\|k^{(r)} - k^{(j)}\\|_2^2$',
            color=CRIMSON, fontsize=7.3, fontweight='bold', ha='center', va='center', zorder=4)
    ax.text(k1x + k1w / 2, k1y + 1.48, 'Avoids logit collapse (Cent-$K$: $-30.5$ pt!)',
            color='#991B1B', fontsize=6.3, style='italic', ha='center', va='center', zorder=4)

    # --- Sub-card A2: Value Path (Attention-Weighted Voronoi Centroids) ---
    v1x, v1y, v1w, v1h = k1x + k1w + 0.8, ax_y + 4.4, 16.7, 24.4
    rbox(ax, v1x, v1y, v1w, v1h, fc=TEAL_BG, ec=TEAL, lw=1.05, r=0.55, zorder=2)
    rbox(ax, v1x + 0.7, v1y + v1h - 3.0, v1w - 1.4, 2.35, fc=TEAL, ec='none', r=0.35, zorder=3)
    ax.text(v1x + v1w / 2, v1y + v1h - 1.82, 'Values ($V$): Voronoi Centroids',
            color='white', fontsize=8.0, fontweight='bold', ha='center', va='center', zorder=4)
    ax.text(v1x + v1w / 2, v1y + v1h - 4.2, 'Linear Attention Output Combination',
            color='#0B5345', fontsize=7.0, style='italic', ha='center', va='center', zorder=4)

    # Miniature Geometric Diagram A2: Two Voronoi Cells + Weighted Centroid Merging!
    gx1, gy1, gw1, gh1 = v1x + 0.9, v1y + 6.4, v1w - 1.8, 12.6
    rbox(ax, gx1, gy1, gw1, gh1, fc='white', ec='#A3E4D7', lw=0.8, r=0.4, zorder=3)
    poly_c1 = Polygon([
        (gx1 + 0.25, gy1 + 0.25), (gx1 + gw1 * 0.57, gy1 + 0.25),
        (gx1 + gw1 * 0.45, gy1 + gh1 - 0.25), (gx1 + 0.25, gy1 + gh1 - 0.25),
    ], closed=True, facecolor='#ECFDF5', edgecolor='none', zorder=3.2)
    poly_c2 = Polygon([
        (gx1 + gw1 * 0.57, gy1 + 0.25), (gx1 + gw1 - 0.25, gy1 + 0.25),
        (gx1 + gw1 - 0.25, gy1 + gh1 - 0.25), (gx1 + gw1 * 0.45, gy1 + gh1 - 0.25),
    ], closed=True, facecolor='#CCFBF1', edgecolor='none', alpha=0.65, zorder=3.2)
    ax.add_patch(poly_c1); ax.add_patch(poly_c2)
    ax.plot([gx1 + gw1 * 0.57, gx1 + gw1 * 0.45], [gy1 + 0.25, gy1 + gh1 - 0.25],
            color=TEAL, lw=1.1, ls='--', zorder=4)
    ax.text(gx1 + 0.95, gy1 + gh1 - 1.15, 'Cell $\\mathcal{C}_1$', color=TEAL, fontsize=6.8, fontweight='bold', ha='left', va='center', zorder=5)
    ax.text(gx1 + gw1 - 0.95, gy1 + gh1 - 1.15, 'Cell $\\mathcal{C}_2$', color=TEAL, fontsize=6.8, fontweight='bold', ha='right', va='center', zorder=5)

    v_pts = [
        (gx1 + 2.2, gy1 + 8.5),   # v0
        (gx1 + 5.7, gy1 + 7.2),   # v1
        (gx1 + 3.0, gy1 + 2.7),   # v2
        (gx1 + 11.4, gy1 + 6.3),  # v3
    ]
    c1 = (gx1 + 3.85, gy1 + 6.0)
    for i in range(3):
        arrow(ax, v_pts[i][0], v_pts[i][1], c1[0] + 0.14 * (v_pts[i][0] - c1[0]), c1[1] + 0.14 * (v_pts[i][1] - c1[1]),
              color=TEAL, lw=1.15, ms=7.5, zorder=5)
        ax.scatter([v_pts[i][0]], [v_pts[i][1]], s=48, color='white', edgecolors=TEAL, linewidths=1.05, zorder=6)
    ax.scatter([c1[0]], [c1[1]], s=140, marker='*', color=TEAL, edgecolors='#0B3D3B', linewidths=0.75, zorder=8)
    ax.scatter([v_pts[3][0]], [v_pts[3][1]], s=120, marker='*', color=TEAL, edgecolors='#0B3D3B', linewidths=0.75, zorder=8)
    ax.text(v_pts[0][0] - 0.05, v_pts[0][1] + 1.25, '$v^{(0)}$', color='#475569', fontsize=7.0, fontweight='bold', ha='center', zorder=7)
    ax.text(v_pts[1][0] + 0.45, v_pts[1][1] + 1.2, '$v^{(1)}$', color='#475569', fontsize=7.0, fontweight='bold', ha='center', zorder=7)
    ax.text(v_pts[2][0] - 0.15, v_pts[2][1] - 1.25, '$v^{(2)}$', color='#475569', fontsize=7.0, fontweight='bold', ha='center', zorder=7)
    ax.text(c1[0] + 1.55, c1[1] - 1.35, '$\\bar{v}_1^*$', color='#0B5345', fontsize=8.3, fontweight='bold', ha='center', zorder=9)
    ax.text(v_pts[3][0], v_pts[3][1] - 1.65, '$v^{(3)}\\!=\\!\\bar{v}_2^*$', color='#0B5345', fontsize=7.5, fontweight='bold', ha='center', zorder=9)

    # Bottom equation pill for Values (larger readable fraction!)
    rbox(ax, v1x + 0.9, v1y + 0.9, v1w - 1.8, 4.7, fc='white', ec='#A3E4D7', lw=0.8, r=0.35, zorder=3)
    ax.text(v1x + v1w / 2, v1y + 4.4, 'Attention-Weighted Voronoi Centroid',
            color=SLATE_TEXT, fontsize=6.7, fontweight='bold', ha='center', va='center', zorder=4)
    ax.text(v1x + v1w / 2, v1y + 2.8, '$\\bar{v}_j^* = \\sum_{r\\in\\mathcal{C}_j} \\tilde{w}_r^{(V)} v^{(r)}$',
            color=TEAL, fontsize=8.1, fontweight='bold', ha='center', va='center', zorder=4)
    ax.text(v1x + v1w / 2, v1y + 1.4, 'MMSE optimal for linear $\\sum \\alpha_t v_t$!',
            color='#0B5345', fontsize=6.3, style='italic', ha='center', va='center', zorder=4)

    takeaway_strip(ax, ax_x + 1.0, ax_y + 0.9, ax_w - 2.0, 2.75,
                   'Decoupled Geometry: Exact On-Manifold $K$ + Voronoi Centroid $V$')

    # ==========================================================================
    # TOP-RIGHT MODULE (B): JOINT K–V BUDGET DECOUPLING (x=62.6..99.2, y=23.4..56.8)
    # ==========================================================================
    bx_x, bx_y, bx_w, bx_h = 62.6, 23.4, 36.6, 33.4
    rbox(ax, bx_x, bx_y, bx_w, bx_h, fc='white', ec='#94A3B8', lw=1.2, r=0.7, zorder=1, shadow=True)
    header_bar(ax, bx_x, bx_y + bx_h - 3.6, bx_w, 3.6, '(B)', 'Joint Budget Decoupling',
               'How much & where?', INDIGO, zorder=4)

    # Arrow from Panel (A) -> Panel (B) passing decoupled K/V distortion tables
    arrow(ax, ax_x + ax_w, 40.5, bx_x - 0.05, 40.5, color=INDIGO, lw=1.9, ms=11, zorder=9)

    # --- Sub-card B1: Global Rate-Distortion Lower Convex Hull + 4-Pass Radix Dual ---
    b1x, b1y, b1w, b1h = bx_x + 1.0, bx_y + 4.4, 18.4, 24.4
    rbox(ax, b1x, b1y, b1w, b1h, fc=INDIGO_BG, ec=INDIGO, lw=1.05, r=0.55, zorder=2)
    rbox(ax, b1x + 0.7, b1y + b1h - 3.0, b1w - 1.4, 2.35, fc=INDIGO, ec='none', r=0.35, zorder=3)
    ax.text(b1x + b1w / 2, b1y + b1h - 1.82, 'Global Dual Convex-Hull Solver',
            color='white', fontsize=7.8, fontweight='bold', ha='center', va='center', zorder=4)
    ax.text(b1x + b1w / 2, b1y + b1h - 4.2, 'Joint over $(l, h, t)$ & $(m_K, m_V)\\in\\{0\\}\\cup[1..R]^2$',
            color='#312E81', fontsize=6.5, style='italic', ha='center', va='center', zorder=4)

    # Miniature Rate-Distortion Lower Convex Hull Chart (ZERO OVERLAPS!)
    px0, py0, pw0, ph0 = b1x + 0.85, b1y + 6.4, b1w - 1.7, 12.6
    rbox(ax, px0, py0, pw0, ph0, fc='white', ec=INDIGO_LT, lw=0.8, r=0.4, zorder=3)
    ox, oy = px0 + 2.3, py0 + 2.25
    ax_len_x, ax_len_y = pw0 - 3.2, ph0 - 3.6
    arrow(ax, ox, oy, ox + ax_len_x, oy, color='#334155', lw=0.95, ms=7, zorder=4)
    arrow(ax, ox, oy, ox, oy + ax_len_y, color='#334155', lw=0.95, ms=7, zorder=4)
    ax.text(ox + ax_len_x / 2, py0 + 0.85, 'Slots $s = m_K\\!+\\!m_V$  ($0$: Evict, $2..8$: Share)',
            color=SLATE_TEXT, fontsize=6.1, fontweight='bold', ha='center', va='center', zorder=5)
    ax.text(px0 + 0.95, oy + ax_len_y / 2, 'Cost $E$', color=SLATE_TEXT, fontsize=6.5, fontweight='bold',
            rotation=90, ha='center', va='center', zorder=5)

    hull_s = np.array([0.0, 2.0, 3.2, 4.5, 5.8, 7.0, 8.2]) / 8.8
    hull_e = np.array([0.86, 0.48, 0.30, 0.18, 0.10, 0.04, 0.00])
    hx = ox + 0.45 + hull_s * (ax_len_x - 1.3)
    hy = oy + 0.50 + hull_e * (ax_len_y - 1.3)
    # Dominated interior (m_K, m_V) pairs
    dom_s = np.array([2.1, 3.3, 4.4, 5.5, 6.6]) / 8.8
    dom_e = np.array([0.67, 0.52, 0.39, 0.27, 0.17])
    ax.scatter(ox + 0.45 + dom_s * (ax_len_x - 1.3), oy + 0.50 + dom_e * (ax_len_y - 1.3),
               s=18, color='#E2E8F0', edgecolors='#94A3B8', lw=0.55, zorder=4.5)
    ax.plot(hx, hy, color=INDIGO, lw=1.75, zorder=5)
    ax.scatter(hx, hy, s=30, color='white', edgecolors=INDIGO, lw=1.15, zorder=6)

    # Optimal operating point (s=3, e.g. m_K=2, m_V=1) with crimson star + tangent -lambda*
    opt_i = 2
    ax.scatter([hx[opt_i]], [hy[opt_i]], s=110, marker='*', color=CRIMSON, edgecolors='#1A1A1A', lw=0.7, zorder=8)
    slope_dy = (hy[opt_i + 1] - hy[opt_i - 1]) / (hx[opt_i + 1] - hx[opt_i - 1])
    tx0, tx1 = hx[opt_i] - 3.3, hx[opt_i] + 4.3
    ty0 = hy[opt_i] + slope_dy * (tx0 - hx[opt_i])
    ty1 = hy[opt_i] + slope_dy * (tx1 - hx[opt_i])
    ax.plot([tx0, tx1], [ty0, ty1], color=CRIMSON, lw=1.25, ls='--', zorder=5.5)

    # Clean, collision-free labels in open white quadrants!
    ax.text(hx[0] + 0.55, hy[0] + 0.35, '$s\\!=\\!0$ (Evict)', color='#64748B', fontsize=6.0, fontweight='bold', ha='left', va='center', zorder=7)
    ax.text(px0 + pw0 - 0.55, py0 + ph0 - 1.15, '● Hull   ○ Pruned', color='#64748B', fontsize=5.7, ha='right', va='center', zorder=7)
    ax.text(hx[opt_i] + 1.5, hy[opt_i] + 2.35, 'Global Dual $-\\lambda^*$', color=CRIMSON,
            fontsize=6.5, fontweight='bold', ha='left', va='center', zorder=8)
    # Place optimal label cleanly BELOW-LEFT of crimson star in empty space with short pointer
    ax.annotate('$(m_K^*, m_V^*)$',
                xy=(hx[opt_i] - 0.15, hy[opt_i] - 0.3),
                xytext=(hx[opt_i] - 2.3, hy[opt_i] - 2.15),
                color=INDIGO, fontsize=6.6, fontweight='bold', ha='center', va='center',
                arrowprops=dict(arrowstyle='->', color=INDIGO, lw=0.85, shrinkA=1, shrinkB=2),
                zorder=9)

    # Bottom dual equation & 4-pass Radix GPU pill
    rbox(ax, b1x + 0.85, b1y + 0.9, b1w - 1.7, 4.7, fc='white', ec=INDIGO_LT, lw=0.8, r=0.35, zorder=3)
    ax.text(b1x + b1w / 2, b1y + 4.4, '4-Pass IEEE-754 Radix Dual on GPU',
            color=INDIGO, fontsize=6.8, fontweight='bold', ha='center', va='center', zorder=4)
    ax.text(b1x + b1w / 2, b1y + 2.8, '$\\min \\sum_{l,h,t} [E_{\\mathrm{evict}} \\mathbf{1}_{s=0} + \\gamma_K E_K(m_K) + E_V(m_V)]$',
            color=SLATE_TEXT, fontsize=6.7, ha='center', va='center', zorder=4)
    ax.text(b1x + b1w / 2, b1y + 1.4, 's.t. $\\sum (m_K+m_V) \\leq B_{\\mathrm{total}}$  ($\\sim$1.3 ms @ 4K!)',
            color=MUTED_TEXT, fontsize=6.3, style='italic', ha='center', va='center', zorder=4)

    # --- Sub-card B2: Emergent Two-Regime & K–V Budget Decoupling ---
    b2x, b2y, b2w, b2h = b1x + b1w + 0.8, bx_y + 4.4, 15.4, 24.4
    rbox(ax, b2x, b2y, b2w, b2h, fc='#F8FAFC', ec='#64748B', lw=1.0, r=0.55, zorder=2)
    rbox(ax, b2x + 0.65, b2y + b2h - 3.0, b2w - 1.3, 2.35, fc='#334155', ec='none', r=0.35, zorder=3)
    ax.text(b2x + b2w / 2, b2y + b2h - 1.82, 'Emergent Two Regimes',
            color='white', fontsize=7.8, fontweight='bold', ha='center', va='center', zorder=4)
    ax.text(b2x + b2w / 2, b2y + b2h - 4.2, 'Zero Manual Thresholds · $m_K \\neq m_V$',
            color=MUTED_TEXT, fontsize=6.5, style='italic', ha='center', va='center', zorder=4)

    # Mini-card 1: Reasoning Regime (Math/Code)
    r1x, r1y, r1w, r1h = b2x + 0.7, b2y + 11.7, b2w - 1.4, 7.5
    rbox(ax, r1x, r1y, r1w, r1h, fc='white', ec='#94A3B8', lw=0.85, r=0.4, zorder=3)
    ax.text(r1x + 0.55, r1y + r1h - 1.15, '1. Reasoning (Math / Code)', color=NAVY_DARK, fontsize=6.8, fontweight='bold', ha='left', va='center', zorder=4)
    bar_x, bar_y, bar_w, bar_h = r1x + 0.55, r1y + 3.45, r1w - 1.1, 1.95
    # Split K/V bar showing ~52% K vs 48% V within 95% live!
    rbox(ax, bar_x, bar_y, bar_w * 0.50, bar_h, fc='#FADBD8', ec=CRIMSON, lw=0.65, r=0.18, zorder=4)
    rbox(ax, bar_x + bar_w * 0.50, bar_y, bar_w * 0.45, bar_h, fc='#D1F2EB', ec=TEAL, lw=0.65, r=0.18, zorder=4)
    rbox(ax, bar_x + bar_w * 0.95, bar_y, bar_w * 0.05, bar_h, fc='#E2E8F0', ec='#94A3B8', lw=0.5, r=0.1, zorder=4)
    ax.text(bar_x + bar_w * 0.25, bar_y + bar_h / 2, 'K: 52%', color='#7B241C', fontsize=5.9, fontweight='bold', ha='center', va='center', zorder=5)
    ax.text(bar_x + bar_w * 0.725, bar_y + bar_h / 2, 'V: 48%', color='#0B5345', fontsize=5.9, fontweight='bold', ha='center', va='center', zorder=5)
    ax.text(r1x + 0.55, r1y + 1.55, '95% Live · Cross-Loop Shared\n($\\bar{m}_K\\!=\\!1.12 > \\bar{m}_V\\!=\\!1.01$)',
            color=MUTED_TEXT, fontsize=6.1, ha='left', va='center', zorder=4)

    # Mini-card 2: Long-Context Regime (RULER/LongBench)
    r2x, r2y, r2w, r2h = b2x + 0.7, b2y + 3.45, b2w - 1.4, 7.5
    rbox(ax, r2x, r2y, r2w, r2h, fc='white', ec=CRIMSON, lw=0.85, r=0.4, zorder=3)
    ax.text(r2x + 0.55, r2y + r2h - 1.15, '2. Long Context (16K–64K)', color=CRIMSON, fontsize=6.8, fontweight='bold', ha='left', va='center', zorder=4)
    bar_y2 = r2y + 3.45
    rbox(ax, bar_x, bar_y2, bar_w * 0.73, bar_h, fc='#F1F5F9', ec='#94A3B8', lw=0.65, ls=':', r=0.18, zorder=4)
    rbox(ax, bar_x + bar_w * 0.73, bar_y2, bar_w * 0.145, bar_h, fc='#F5B7B1', ec=CRIMSON, lw=0.75, r=0.15, zorder=4)
    rbox(ax, bar_x + bar_w * 0.875, bar_y2, bar_w * 0.125, bar_h, fc='#A3E4D7', ec=TEAL, lw=0.75, r=0.15, zorder=4)
    ax.text(bar_x + bar_w * 0.365, bar_y2 + bar_h / 2, '75–85% Evicted ($s\\!=\\!0$)', color='#64748B', fontsize=5.95, fontweight='bold', ha='center', va='center', zorder=5)
    ax.text(bar_x + bar_w * 0.802, bar_y2 + bar_h / 2, 'K', color='#7B241C', fontsize=6.0, fontweight='bold', ha='center', va='center', zorder=5)
    ax.text(bar_x + bar_w * 0.937, bar_y2 + bar_h / 2, 'V', color='#0B5345', fontsize=6.0, fontweight='bold', ha='center', va='center', zorder=5)
    ax.text(r2x + 0.55, r2y + 1.55, 'Sparse Needles → High Fidelity\n($\\bar{m}_K\\!=\\!3.31 > \\bar{m}_V\\!=\\!3.16$)',
            color=MUTED_TEXT, fontsize=6.1, ha='left', va='center', zorder=4)

    # Polished pill badge at bottom of B2
    rbox(ax, b2x + 0.7, b2y + 0.85, b2w - 1.4, 1.9, fc='#EEF2FF', ec=INDIGO_LT, lw=0.8, r=0.32, zorder=3)
    ax.text(b2x + b2w / 2, b2y + 1.8, 'Beats Static by $+10$ to $+30$ pt!', color=INDIGO,
            fontsize=6.5, fontweight='bold', ha='center', va='center', zorder=4)

    takeaway_strip(ax, bx_x + 1.0, bx_y + 0.9, bx_w - 2.0, 2.75,
                   'Dynamic Per-Head Budget Allocation: Adapts $m_K$, $m_V$ & Eviction Simultaneously')

    # ==========================================================================
    # VERTICAL FLOW ARROWS: (A) & (B) -> (C) System Co-Design
    # ==========================================================================
    arrow(ax, 43.1, 23.4, 43.1, 21.3, color=CRIMSON, lw=1.85, ms=11, zorder=9)
    ax.text(44.2, 22.35, 'Exact-K & Centroid-V Vectors', color=CRIMSON, fontsize=6.8, fontweight='bold',
            ha='left', va='center', bbox=dict(boxstyle='round,pad=0.18', fc='white', ec='#F5B7B1', lw=0.6), zorder=9)
    arrow(ax, 80.9, 23.4, 80.9, 21.3, color=INDIGO, lw=1.85, ms=11, zorder=9)
    ax.text(82.0, 22.35, 'Per-Head $(S_K, S_V)$ Masks', color=INDIGO, fontsize=6.8, fontweight='bold',
            ha='left', va='center', bbox=dict(boxstyle='round,pad=0.18', fc='white', ec=INDIGO_LT, lw=0.6), zorder=9)

    # ==========================================================================
    # BOTTOM SPANNING MODULE (C): ZERO-COPY UNIFIED SLAB & KERNEL (x=25.0..99.2, y=1.2..21.2)
    # ==========================================================================
    cx_x, cx_y, cx_w, cx_h = 25.0, 1.2, 74.2, 20.0
    rbox(ax, cx_x, cx_y, cx_w, cx_h, fc='white', ec='#94A3B8', lw=1.2, r=0.7, zorder=1, shadow=True)
    header_bar(ax, cx_x, cx_y + cx_h - 3.5, cx_w, 3.5, '(C)', 'Zero-Copy Unified Slab & Dual-Indirection Kernel',
               'How to execute at HBM speed?', TEAL, zorder=4)

    # --- Stage C1: Decoupled Compact Route Tables (widened for generous text padding!) ---
    c1x, c1y, c1w, c1h = cx_x + 1.0, cx_y + 4.2, 23.2, 11.6
    rbox(ax, c1x, c1y, c1w, c1h, fc='#F8FAFC', ec='#64748B', lw=0.95, r=0.5, zorder=2)
    ax.text(c1x + c1w / 2, c1y + c1h - 1.25, '1. Compact Route Tables (<0.6% KV)',
            color=NAVY_DARK, fontsize=7.6, fontweight='bold', ha='center', va='center', zorder=4)

    rt_y, rt_h = c1y + 1.05, 8.2
    rkx, rkw = c1x + 0.65, 10.65
    rbox(ax, rkx, rt_y, rkw, rt_h, fc='white', ec=CRIMSON, lw=0.85, r=0.35, zorder=3)
    rbox(ax, rkx, rt_y + rt_h - 1.9, rkw, 1.9, fc=CRIMSON, ec='none', r=0.3, zorder=3.5)
    ax.text(rkx + rkw / 2, rt_y + rt_h - 0.95, '$\\mathrm{Route}_K[l,r,h,p]$', color='white', fontsize=7.0, fontweight='bold', ha='center', va='center', zorder=4)
    k_rows = [('r=0', '#2'), ('r=1', '#2 (alias)'), ('r=2', '#5'), ('r=3', '#5 (alias)')]
    for ri, (rl, rv) in enumerate(k_rows):
        yy = rt_y + rt_h - 2.9 - ri * 1.50
        ax.text(rkx + 0.55, yy, rl, color=MUTED_TEXT, fontsize=6.25, fontweight='bold', ha='left', va='center', zorder=4)
        ax.text(rkx + rkw - 0.55, yy, f'→ {rv}', color=CRIMSON, fontsize=6.25, fontweight='bold', ha='right', va='center', zorder=4)

    rvx = rkx + rkw + 0.6
    rbox(ax, rvx, rt_y, rkw, rt_h, fc='white', ec=TEAL, lw=0.85, r=0.35, zorder=3)
    rbox(ax, rvx, rt_y + rt_h - 1.9, rkw, 1.9, fc=TEAL, ec='none', r=0.3, zorder=3.5)
    ax.text(rvx + rkw / 2, rt_y + rt_h - 0.95, '$\\mathrm{Route}_V[l,r,h,p]$', color='white', fontsize=7.0, fontweight='bold', ha='center', va='center', zorder=4)
    v_rows = [('r=0', '#3* (cent)'), ('r=1', '#3* (cent)'), ('r=2', '#3* (cent)'), ('r=3', '#6')]
    for ri, (rl, rv) in enumerate(v_rows):
        yy = rt_y + rt_h - 2.9 - ri * 1.50
        ax.text(rvx + 0.55, yy, rl, color=MUTED_TEXT, fontsize=6.25, fontweight='bold', ha='left', va='center', zorder=4)
        ax.text(rvx + rkw - 0.55, yy, f'→ {rv}', color=TEAL, fontsize=6.25, fontweight='bold', ha='right', va='center', zorder=4)

    # --- Stage C2: Unified Physical BF16 Vector Slab ---
    c2x, c2y, c2w, c2h = c1x + c1w + 2.0, cx_y + 4.2, 24.0, 11.6
    rbox(ax, c2x, c2y, c2w, c2h, fc='#F8FAFC', ec=TEAL, lw=1.0, r=0.5, zorder=2)
    ax.text(c2x + c2w / 2, c2y + c2h - 1.25, '2. Unified Physical Slab (BF16 HBM)',
            color=NAVY_DARK, fontsize=7.6, fontweight='bold', ha='center', va='center', zorder=4)
    ax.text(c2x + c2w / 2, c2y + c2h - 2.75, 'Zero cross-layer / cross-K–V fragmentation',
            color=MUTED_TEXT, fontsize=6.45, style='italic', ha='center', va='center', zorder=4)

    slab_slots = [
        ('#0', 'K', '#FDF3F2', '#E6B0AA', 0.75),
        ('#1', 'V*', '#F1FAF9', '#A3E4D7', 0.75),
        ('#2', 'K', '#F5B7B1', CRIMSON, 1.45),
        ('#3*', 'V*', '#A3E4D7', TEAL, 1.45),
        ('#4', 'K', '#FDF3F2', '#E6B0AA', 0.75),
        ('#5', 'K', '#F5B7B1', CRIMSON, 1.45),
        ('#6', 'V*', '#A3E4D7', TEAL, 1.45),
        ('free', 'O(1)', '#F1F5F9', '#94A3B8', 0.75),
    ]
    slot_w = (c2w - 1.5) / len(slab_slots)
    sb_y, sb_h = c2y + 4.0, 4.15
    for si, (sid, stype, sfc, sec, slw) in enumerate(slab_slots):
        sx_i = c2x + 0.75 + si * slot_w
        rbox(ax, sx_i + 0.12, sb_y, slot_w - 0.24, sb_h, fc=sfc, ec=sec, lw=slw, r=0.25, zorder=4)
        ax.text(sx_i + slot_w / 2, sb_y + sb_h * 0.68, sid, color=SLATE_TEXT, fontsize=6.35, fontweight='bold', ha='center', va='center', zorder=5)
        ax.text(sx_i + slot_w / 2, sb_y + sb_h * 0.28, stype, color=CRIMSON if stype == 'K' else (TEAL if stype == 'V*' else '#64748B'),
                fontsize=6.55, fontweight='bold', ha='center', va='center', zorder=5)

    rbox(ax, c2x + 0.85, c2y + 0.95, c2w - 1.7, 2.25, fc='white', ec='#94A3B8', lw=0.75, r=0.3, zorder=3)
    ax.text(c2x + c2w / 2, c2y + 2.08, '$\\mathcal{O}(1)$ Free-Slot Stack Recycling · Zero Repacking / Zero Gather Copy',
            color=SLATE_TEXT, fontsize=6.25, fontweight='bold', ha='center', va='center', zorder=4)

    # Dual Indirection arrows C1 -> C2
    arrow(ax, c1x + c1w + 0.05, c1y + c1h / 2 + 1.0, c2x - 0.05, c1y + c1h / 2 + 1.0, color=CRIMSON, lw=1.6, ms=9, zorder=7)
    arrow(ax, c1x + c1w + 0.05, c1y + c1h / 2 - 1.0, c2x - 0.05, c1y + c1h / 2 - 1.0, color=TEAL, lw=1.6, ms=9, zorder=7)
    ax.text(c1x + c1w + 1.0, c1y + c1h / 2 + 2.35, '$K$', color=CRIMSON, fontsize=6.9, fontweight='bold', ha='center', zorder=8)
    ax.text(c1x + c1w + 1.0, c1y + c1h / 2 - 2.35, '$V$', color=TEAL, fontsize=6.9, fontweight='bold', ha='center', zorder=8)

    # --- Stage C3: Fused BF16 CUDA Kernel + Whole-Step CUDA Graph ---
    c3x, c3y, c3w, c3h = c2x + c2w + 2.0, cx_y + 4.2, 21.0, 11.6
    rbox(ax, c3x, c3y, c3w, c3h, fc='#F0FDFA', ec=NAVY_DARK, lw=1.05, r=0.5, zorder=2)
    ax.text(c3x + c3w / 2, c3y + c3h - 1.25, '3. Custom CUDA Execution',
            color=NAVY_DARK, fontsize=7.6, fontweight='bold', ha='center', va='center', zorder=4)

    kernels = [
        ('Dual-Indirection Flash-Decode', 'Direct $q\\!\\cdot\\!K[\\mathrm{rt}_K],\\;\\alpha\\!\\cdot\\!V[\\mathrm{rt}_V]$', CRIMSON, '#FFF5F5'),
        ('Fused Online Stats Accum.', 'Peak & mass in-kernel ($0$ extra pass)', INDIGO, '#F5F3FF'),
        ('Whole-Step CUDA Graph', 'All $R\\!\\times\\!L$ layers in 1 launch!', TEAL, '#ECFDF5'),
    ]
    for ki, (kt, ks, kec, kfc) in enumerate(kernels):
        ky_i = c3y + c3h - 4.75 - ki * 2.95
        rbox(ax, c3x + 0.75, ky_i, c3w - 1.5, 2.55, fc=kfc, ec=kec, lw=0.85, r=0.32, zorder=3)
        ax.text(c3x + c3w / 2, ky_i + 1.72, kt, color=kec, fontsize=6.8, fontweight='bold', ha='center', va='center', zorder=4)
        ax.text(c3x + c3w / 2, ky_i + 0.65, ks, color=SLATE_TEXT, fontsize=6.05, ha='center', va='center', zorder=4)

    arrow(ax, c2x + c2w + 0.05, c2y + c2h / 2, c3x - 0.05, c2y + c2h / 2, color=NAVY_DARK, lw=1.75, ms=10, zorder=7)

    takeaway_strip(
        ax, cx_x + 1.0, cx_y + 0.85, cx_w - 2.0, 2.65,
        'Hardware Co-Design Result: Up to 6.6×–7.7× Decode Throughput · 10× Max Batch Size · Only 1.2%–2.7% Prefill Overhead',
    )

    plt.subplots_adjust(left=0.005, right=0.995, top=0.995, bottom=0.005)
    for ext in ('pdf', 'svg'):
        p = OUT_DIR / f'fig_prismkv_overview.{ext}'
        fig.savefig(p, bbox_inches='tight', pad_inches=0.04)
        print('Saved', p)
    png_out = OUT_DIR / 'fig_prismkv_overview.png'
    png_art = ART_DIR / 'fig_prismkv_overview.png'
    fig.savefig(png_out, dpi=350, bbox_inches='tight', pad_inches=0.04)
    fig.savefig(png_art, dpi=350, bbox_inches='tight', pad_inches=0.04)
    print('Saved', png_out, 'and', png_art)
    plt.close(fig)


if __name__ == '__main__':
    draw_overview()
