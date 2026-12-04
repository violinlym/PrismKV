"""Publication-Grade Vector Algorithm & System Overview Figure for PrismKV (Aptos + Emerald-Ocean Edition).

Outputs pure vector PDF + SVG + 350-DPI inspection PNG into `/home/manager/A_liyanmin/Project/PrismKV/figures/`.
Crafted with Microsoft Aptos typography, a bespoke 8-color Emerald-Forest & Ocean-Cerulean palette,
seamless clipped card borders, rounded-elbow Bézier routing paths, layered drop shadows, and luminous hairlines.
"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Polygon, Rectangle, Circle, PathPatch
from matplotlib.path import Path as MplPath

# Register local Microsoft Aptos TrueType fonts explicitly so every run embeds real Aptos!
APTOS_DIR = Path.home() / '.local' / 'share' / 'fonts' / 'aptos'
if APTOS_DIR.exists():
    for ttf in sorted(APTOS_DIR.glob('*.ttf')):
        fm.fontManager.addfont(str(ttf))

OUT_DIR = Path('/home/manager/A_liyanmin/Project/PrismKV/figures')
ART_DIR = Path('/home/manager/.gemini/antigravity-cli/brain/a71594ef-df43-4e01-ba47-69bc408cc56c')
OUT_DIR.mkdir(parents=True, exist_ok=True)
ART_DIR.mkdir(parents=True, exist_ok=True)

# ==============================================================================
# CURATED 8-COLOR EMERALD-FOREST & OCEAN-CERULEAN PALETTE (User Specification)
# ==============================================================================
C_OBS    = '#091413'   # Deep Obsidian Pine — darkest anchors & crisp typography
C_FOREST = '#285A48'   # Deep Forest Emerald — V-path / System / positive accents
C_JADE   = '#408A71'   # Botanical Jade — Value Voronoi centroids & Route_V
C_MINT   = '#B0E4CC'   # Soft Mint Mist — delicate fills, V-slots & positive tints

C_OCEAN  = '#093C5D'   # Deep Midnight Ocean — primary headers & structural anchors
C_STEEL  = '#3B7597'   # Steel Cerulean — Key-path (K) & Dual Solver hero
C_AQUA   = '#6FD1D7'   # Bright Aqua Cyan — flow highlights, glows & dividers
C_NEON   = '#5DF8D8'   # Luminous Mint-Cyan — spotlight badges & header hairlines

# Whisper-soft harmonized canvas & card tints derived directly from the 8 colors
BG_CANVAS  = '#F6FBFA'   # Left panel whisper-mint canvas
BG_K_CARD  = '#F0F6FA'   # Pale Ocean tint for Key sub-card
BG_K_CELL  = '#D7E8F2'   # Soft Cerulean cell fill
BG_V_CARD  = '#EEF8F4'   # Pale Mint tint for Value sub-card
BG_V_CELL  = '#D2EFE2'   # Soft Jade cell fill
BG_DUAL    = '#EDF6F9'   # Pale Aqua-Ocean tint for Dual Solver
BG_REC     = '#F2FAF7'   # Pale Mint tint for Recurrent container
BORDER_SUB = '#B8D4D1'   # Harmonized soft teal-slate inner border
TEXT_DARK  = '#091413'   # Primary obsidian text
TEXT_MUTED = '#324E54'   # Harmonized muted ocean-slate subtitle text

# Restrained semantic alert accent (strictly for the 2 error/bottleneck callouts!)
C_ALERT    = '#B93838'
BG_ALERT   = '#FDF0F0'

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
    'svg.fonttype': 'none',
})


def rbox(ax, x, y, w, h, fc='#FFFFFF', ec=BORDER_SUB, lw=1.05, r=0.65, ls='-',
         zorder=2, shadow=False, alpha=1.0):
    if shadow:
        for dx, dy, a in ((0.18, -0.22, 0.045), (0.36, -0.42, 0.028)):
            ax.add_patch(FancyBboxPatch(
                (x + dx, y + dy), w, h,
                boxstyle=f'round,pad=0,rounding_size={r}',
                facecolor=C_OBS, edgecolor='none', alpha=a, zorder=zorder - 0.6,
            ))
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f'round,pad=0,rounding_size={r}',
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, alpha=alpha,
        joinstyle='round', zorder=zorder,
    )
    ax.add_patch(p)
    return p


def panel_card(ax, x, y, w, h, fc, ec, badge, title, question, bar_color,
               badge_bg, badge_fg, hairline_color=C_NEON, hdr_h=4.15, r=0.82):
    """Seamless Figma-grade clipped panel card: drop shadow + body + matched-radius header + top border stroke."""
    # 1. Soft shadow + body fill (no edge yet)
    rbox(ax, x, y, w, h, fc=fc, ec='none', lw=0, r=r, zorder=1, shadow=True)
    # 2. Header bar with exact same outer radius r, squared cleanly along bottom seam
    hy = y + h - hdr_h
    rbox(ax, x, hy, w, hdr_h, fc=bar_color, ec='none', lw=0, r=r, zorder=4)
    ax.add_patch(Rectangle((x, hy), w, hdr_h * 0.48, facecolor=bar_color, edgecolor='none', zorder=4))
    # 3. Luminous architectural accent hairline along header bottom seam
    ax.add_patch(Rectangle((x, hy), w, 0.24, facecolor=hairline_color, edgecolor='none', alpha=0.95, zorder=4.5))
    # 4. Crisp seamless outer stroke on top so top corners NEVER show a hairline gap!
    rbox(ax, x, y, w, h, fc='none', ec=ec, lw=1.35, r=r, zorder=6)

    # Badge pill
    bw = 3.45 if len(badge) <= 3 else 4.3
    rbox(ax, x + 0.90, hy + 0.72, bw, hdr_h - 1.32, fc=badge_bg, ec='none', r=0.42, zorder=5)
    ax.text(x + 0.90 + bw / 2, hy + hdr_h / 2 + 0.06, badge, color=badge_fg,
            fontsize=10.8, fontweight='bold', ha='center', va='center', zorder=5.5)

    # Header title
    ax.text(x + 1.65 + bw, hy + hdr_h / 2 + 0.06, title, color='white',
            fontsize=11.8, fontweight='bold', ha='left', va='center', zorder=5.5)

    # Italic question pill
    if question:
        qw = max(12.2, len(question) * 0.56 + 2.1)
        q_fc = '#114F73' if bar_color == C_OCEAN else ('#1D4437' if bar_color == C_FOREST else '#1A3431')
        rbox(ax, x + w - qw - 0.85, hy + 0.72, qw, hdr_h - 1.32, fc=q_fc, ec=C_AQUA,
             lw=0.80, r=0.46, zorder=5)
        ax.text(x + w - qw / 2 - 0.85, hy + hdr_h / 2 + 0.06, question, color='#E8FBF8',
                fontsize=9.0, style='italic', fontweight='bold', ha='center', va='center', zorder=5.5)


def route_card(ax, x, y, w, h, title, hdr_fc, border_ec, hairline_c, rows, val_color):
    """Seamless clipped mini-table card for Route_K and Route_V."""
    r = 0.42
    hh = 2.25
    rbox(ax, x, y, w, h, fc='white', ec='none', lw=0, r=r, zorder=3)
    hy = y + h - hh
    rbox(ax, x, hy, w, hh, fc=hdr_fc, ec='none', lw=0, r=r, zorder=3.4)
    ax.add_patch(Rectangle((x, hy), w, hh * 0.48, facecolor=hdr_fc, edgecolor='none', zorder=3.4))
    ax.add_patch(Rectangle((x, hy), w, 0.16, facecolor=hairline_c, edgecolor='none', alpha=0.9, zorder=3.6))
    rbox(ax, x, y, w, h, fc='none', ec=border_ec, lw=1.10, r=r, zorder=4.5)
    ax.text(x + w / 2, hy + hh / 2 + 0.04, title, color='white',
            fontsize=8.5, fontweight='bold', ha='center', va='center', zorder=4.2)
    for ri, (rl, rv) in enumerate(rows):
        yy = hy - 0.98 - ri * 1.54
        ax.text(x + 0.58, yy, rl, color=TEXT_MUTED, fontsize=7.8, fontweight='bold', ha='left', va='center', zorder=4.2)
        ax.text(x + w - 0.58, yy, f'→ {rv}', color=val_color, fontsize=7.8, fontweight='bold', ha='right', va='center', zorder=4.2)


def arrow(ax, x0, y0, x1, y1, color=C_OCEAN, lw=1.80, rad=0.0, ls='-', ms=11.5, zorder=8):
    a = FancyArrowPatch(
        (x0, y0), (x1, y1),
        connectionstyle=f'arc3,rad={rad}',
        arrowstyle=f'-|>,head_length={ms*0.56},head_width={ms*0.34}',
        color=color, linewidth=lw, linestyle=ls,
        capstyle='round', joinstyle='round',
        shrinkA=0, shrinkB=0, zorder=zorder,
    )
    ax.add_patch(a)
    return a


def rounded_elbow_path(ax, pts, radius=0.80, color=C_JADE, lw=1.8, ls='-', ms=10.0, zorder=7):
    """Smooth polyline with quadratic-Bézier rounded corners + seamless terminal arrowhead."""
    verts = [pts[0]]
    codes = [MplPath.MOVETO]
    for i in range(1, len(pts) - 1):
        p_prev = np.array(pts[i - 1], dtype=float)
        p_curr = np.array(pts[i], dtype=float)
        p_next = np.array(pts[i + 1], dtype=float)
        v1 = p_prev - p_curr
        v2 = p_next - p_curr
        d1 = np.linalg.norm(v1)
        d2 = np.linalg.norm(v2)
        r = min(radius, d1 * 0.45, d2 * 0.45)
        p_in = p_curr + (v1 / max(d1, 1e-6)) * r
        p_out = p_curr + (v2 / max(d2, 1e-6)) * r
        verts.extend([tuple(p_in), tuple(p_curr), tuple(p_out)])
        codes.extend([MplPath.LINETO, MplPath.CURVE3, MplPath.CURVE3])

    p_penult = np.array(pts[-2], dtype=float)
    p_end = np.array(pts[-1], dtype=float)
    v_last = p_end - p_penult
    d_last = np.linalg.norm(v_last)
    # Stop right at the base of the arrowhead triangle so dotted/dashed stems look seamless!
    p_stop = p_end - (v_last / max(d_last, 1e-6)) * min(0.32, d_last * 0.35)
    verts.append(tuple(p_stop))
    codes.append(MplPath.LINETO)

    path = MplPath(verts, codes)
    ax.add_patch(PathPatch(path, facecolor='none', edgecolor=color, linewidth=lw,
                           linestyle=ls, capstyle='round', joinstyle='round', zorder=zorder))
    arrow(ax, p_stop[0], p_stop[1], p_end[0], p_end[1], color=color, lw=lw * 0.9, ls='-', ms=ms, zorder=zorder + 1)


def takeaway_strip(ax, x, y, w, h, text, accent=C_FOREST, bg='#E7F7F0', ec=C_MINT, zorder=4):
    rbox(ax, x, y, w, h, fc=bg, ec=ec, lw=1.0, r=0.48, zorder=zorder)
    rbox(ax, x + 0.08, y + 0.14, 0.45, h - 0.28, fc=accent, ec='none', r=0.22, zorder=zorder + 1)
    cx_ic, cy_ic = x + 1.65, y + h / 2
    ax.add_patch(Circle((cx_ic, cy_ic), 0.78, facecolor=accent, edgecolor=C_NEON, linewidth=0.65, zorder=zorder + 1))
    ax.text(cx_ic, cy_ic - 0.02, '✓', color='white', fontsize=9.2, fontweight='bold',
            ha='center', va='center', zorder=zorder + 2)
    ax.text(x + 2.95, y + h / 2, text, color=TEXT_DARK, fontsize=9.3, fontweight='bold',
            ha='left', va='center', zorder=zorder + 1)


def draw_overview():
    fig, ax = plt.subplots(figsize=(18.0, 10.2), dpi=300)
    ax.set_xlim(0, 106)
    ax.set_ylim(0, 61.5)
    ax.axis('off')
    fig.patch.set_facecolor('white')

    # ==========================================================================
    # LEFT PANEL: LOOPED TRANSFORMER RECURRENT WORKFLOW (x=0.8..24.4, y=1.1..60.4)
    # ==========================================================================
    lx, ly, lw, lh = 0.8, 1.1, 23.6, 59.3
    panel_card(
        ax, lx, ly, lw, lh, fc=BG_CANVAS, ec=C_OBS,
        badge='LT', title='Looped Transformer', question='',
        bar_color=C_OBS, badge_bg=C_NEON, badge_fg=C_OBS, hairline_color=C_AQUA,
    )
    ax.text(lx + lw / 2, ly + lh - 5.6, 'Shared Weights $W_\\theta$ · $R$ Recurrent Loops',
            color=TEXT_MUTED, fontsize=9.0, style='italic', fontweight='bold', ha='center', va='center', zorder=5)

    # Input token pill
    rbox(ax, lx + 1.75, 49.3, lw - 3.50, 3.65, fc='white', ec=C_STEEL, lw=1.15, r=0.52, zorder=3)
    ax.text(lx + lw / 2, 51.12, 'Prompt / Decode Token  $x_t$', color=TEXT_DARK, fontsize=9.8,
            fontweight='bold', ha='center', va='center', zorder=4)
    arrow(ax, lx + lw / 2, 49.2, lx + lw / 2, 46.95, color=C_OCEAN, lw=1.8, ms=10.5)

    # Recurrent Block container (dashed Forest Emerald box)
    rbx, rby, rbw, rbh = lx + 1.15, 20.6, lw - 2.3, 26.2
    rbox(ax, rbx, rby, rbw, rbh, fc=BG_REC, ec=C_JADE, lw=1.30, ls='--', r=0.72, zorder=2)
    ax.text(rbx + 1.0, rby + rbh - 1.48, 'Recurrent Block $f_\\theta$ (Loops $r\\!=\\!0\\ldots R\\!-\\!1$)',
            color=C_FOREST, fontsize=8.7, fontweight='bold', ha='left', va='center', zorder=4)

    # Shared-Weight Transformer Stack inside recurrent box
    sx, sy, sw, sh = rbx + 2.65, rby + 4.35, 8.2, 18.1
    rbox(ax, sx, sy, sw, sh, fc='white', ec=C_OCEAN, lw=1.25, r=0.55, zorder=3, shadow=True)
    ax.text(sx + sw / 2, sy + sh - 1.50, 'Shared Stack', color=C_OCEAN, fontsize=9.0,
            fontweight='bold', ha='center', va='center', zorder=4)
    layer_specs = [
        ('Layer 0', BG_K_CELL, C_STEEL),
        ('Layer 1', '#E7F2F5', '#7BA2B8'),
        ('DOTS',    'none',    'none'),
        ('Layer $L\\!-\\!1$', '#E7F2F5', '#7BA2B8'),
    ]
    for idx, (lbl, fc_b, ec_b) in enumerate(layer_specs):
        by_i = sy + sh - 4.70 - idx * 3.22
        if lbl == 'DOTS':
            # 3 crisp vector ellipsis dots (zero missing Unicode glyph!)
            for dy_d in (-0.52, 0.0, 0.52):
                ax.add_patch(Circle((sx + sw / 2, by_i + 1.22 + dy_d), 0.16,
                                    facecolor=C_STEEL, edgecolor='none', zorder=5))
        else:
            rbox(ax, sx + 0.70, by_i, sw - 1.40, 2.48, fc=fc_b, ec=ec_b, lw=0.85, r=0.35, zorder=4)
            ax.text(sx + sw / 2, by_i + 1.24, lbl, color=TEXT_DARK, fontsize=8.6,
                    fontweight='bold', ha='center', va='center', zorder=5)

    # Smooth rounded-corner recurrence loop arrow strictly INSIDE dashed box
    rounded_elbow_path(
        ax,
        [(sx + 1.70, sy - 0.05), (sx + 1.70, sy - 1.35), (rbx + 1.05, sy - 1.35),
         (rbx + 1.05, sy + sh + 1.08), (sx + 1.70, sy + sh + 1.08), (sx + 1.70, sy + sh + 0.06)],
        radius=0.72, color=C_FOREST, lw=1.95, ms=9.5, zorder=7,
    )
    rbox(ax, rbx + 0.28, sy + sh / 2 - 1.60, 1.54, 3.20, fc=C_FOREST, ec=C_NEON, lw=0.75, r=0.34, zorder=8)
    ax.text(rbx + 1.05, sy + sh / 2, '$r\\!+\\!1$', color=C_NEON, fontsize=8.0, fontweight='bold',
            rotation=90, ha='center', va='center', zorder=9)
    ax.text(sx + sw / 2 - 0.25, rby + 1.95, 'Loop $h^{(r)}\\!\\to\\!h^{(r+1)}$',
            color=C_FOREST, fontsize=8.2, fontweight='bold', ha='center', va='center', zorder=6)

    # 4 Loop-Specific KV Cache Ribbons (Steel Cerulean K + Mint-Jade V)
    kx, kw = sx + sw + 1.45, 7.9
    ax.text(kx + kw / 2, sy + sh - 0.45, 'Loop-Specific KV', color=C_OCEAN, fontsize=8.6,
            fontweight='bold', ha='center', va='center', zorder=4)
    for r_i in range(4):
        ry_i = sy + sh - 4.42 - r_i * 3.80
        k_fc = '#DCEBF4' if r_i < 2 else '#C2DDEB'
        v_fc = '#D8F2E7' if r_i < 2 else C_MINT
        rbox(ax, kx, ry_i, kw * 0.475, 2.88, fc=k_fc, ec=C_STEEL, lw=1.0, r=0.32, zorder=4)
        rbox(ax, kx + kw * 0.525, ry_i, kw * 0.475, 2.88, fc=v_fc, ec=C_JADE, lw=1.0, r=0.32, zorder=4)
        ax.text(kx + kw * 0.238, ry_i + 1.44, f'$K^{{({r_i})}}$', color=C_OCEAN, fontsize=8.8,
                fontweight='bold', ha='center', va='center', zorder=5)
        ax.text(kx + kw * 0.762, ry_i + 1.44, f'$V^{{({r_i})}}$', color=C_FOREST, fontsize=8.8,
                fontweight='bold', ha='center', va='center', zorder=5)
        arrow(ax, sx + sw + 0.14, ry_i + 1.44, kx - 0.15, ry_i + 1.44, color=C_STEEL, lw=1.1, ms=7.4, zorder=5)

    # Restrained Crimson Alert Pill: R× KV Blow-Up!
    rbox(ax, kx - 0.2, rby + 0.90, kw + 0.4, 2.75, fc=BG_ALERT, ec=C_ALERT, lw=1.1, r=0.40, zorder=5)
    ax.text(kx + kw / 2, rby + 2.28, '$R\\times$ KV Blow-Up!', color=C_ALERT, fontsize=8.7,
            fontweight='bold', ha='center', va='center', zorder=6)

    # Final Norm + LM Head
    arrow(ax, lx + lw / 2, rby - 0.10, lx + lw / 2, 17.55, color=C_OCEAN, lw=1.8, ms=10.5)
    rbox(ax, lx + 1.95, 13.2, lw - 3.90, 4.18, fc='white', ec=C_OCEAN, lw=1.15, r=0.52, zorder=3)
    ax.text(lx + lw / 2, 15.98, 'Final Norm + LM Head', color=C_OCEAN, fontsize=9.6,
            fontweight='bold', ha='center', va='center', zorder=4)
    ax.text(lx + lw / 2, 14.20, 'Next Token  $y_t$', color=TEXT_MUTED, fontsize=8.9,
            fontweight='bold', ha='center', va='center', zorder=4)

    # Online Attention Telemetry Box at bottom of Left Column
    rbox(ax, lx + 1.15, 2.2, lw - 2.3, 9.1, fc=BG_DUAL, ec=C_STEEL, lw=1.20, r=0.58, zorder=3)
    ax.text(lx + lw / 2, 9.95, 'Online Attention Telemetry', color=C_OCEAN, fontsize=9.5,
            fontweight='bold', ha='center', va='center', zorder=4)
    ax.text(lx + lw / 2, 7.88, '• Recency-weighted mass $\\alpha_{l,r,h,t}$', color=TEXT_DARK,
            fontsize=8.3, ha='center', va='center', zorder=4)
    ax.text(lx + lw / 2, 6.02, '• Pooled peak $\\hat{p}_{l,h,t}$ & 6-pair $d_{rs}$', color=TEXT_DARK,
            fontsize=8.3, ha='center', va='center', zorder=4)
    rbox(ax, lx + 1.90, 2.90, lw - 3.80, 2.15, fc=C_OCEAN, ec='none', r=0.38, zorder=4)
    ax.text(lx + lw / 2, 3.98, 'Feeds (A)&(B) at Prefill + $\\Delta\\!=\\!32$', color=C_NEON,
            fontsize=8.1, fontweight='bold', ha='center', va='center', zorder=5)

    # ==========================================================================
    # MAIN BRIDGE ARROWS: Left Workflow <-> PrismKV Engine (x=24.4 <-> 27.5)
    # ==========================================================================
    mid_gap = 25.95
    arrow(ax, lx + lw + 0.16, 40.5, 27.28, 40.5, color=C_OCEAN, lw=2.4, ms=12.5, zorder=10)
    ax.text(mid_gap, 43.35, 'Raw\n$K, V$', color=C_OCEAN, fontsize=8.6, fontweight='bold',
            ha='center', va='center', zorder=11)

    arrow(ax, 27.32, 15.6, lx + lw + 0.20, 15.6, color=C_FOREST, lw=2.4, ms=12.5, zorder=11)
    ax.text(mid_gap, 18.85, 'Zero-\nCopy\nAttn', color=C_FOREST, fontsize=8.1, fontweight='bold',
            ha='center', va='center',
            bbox=dict(boxstyle='round,pad=0.18', fc='white', ec='none', alpha=0.96), zorder=12)

    arrow(ax, 27.32, 6.4, lx + lw + 0.20, 6.4, color=C_STEEL, lw=1.9, ls='--', ms=10.5, zorder=11)
    ax.text(mid_gap, 4.05, 'Fused\nStats', color=C_STEEL, fontsize=8.1, fontweight='bold',
            ha='center', va='center', zorder=11)

    rounded_elbow_path(
        ax,
        [(lx + lw + 0.10, 9.6), (mid_gap, 9.6), (mid_gap, 33.2), (27.30, 33.2)],
        radius=0.68, color=C_STEEL, lw=1.55, ls=':', ms=9.2, zorder=8,
    )
    ax.text(mid_gap, 28.4, '$\\Delta\\!=\\!32$', color=C_OCEAN, fontsize=7.8, fontweight='bold',
            ha='center', va='center',
            bbox=dict(boxstyle='round,pad=0.22', fc='white', ec=C_AQUA, lw=0.95), zorder=12)

    # ==========================================================================
    # TOP-LEFT MODULE (A): K–V STRATEGY DECOUPLING (x=27.5..65.9, y=25.0..60.4)
    # ==========================================================================
    ax_x, ax_y, ax_w, ax_h = 27.5, 25.0, 38.4, 35.4
    panel_card(
        ax, ax_x, ax_y, ax_w, ax_h, fc='white', ec=C_OCEAN,
        badge='(A)', title='K–V Strategy Decoupling', question='How to compress K vs. V?',
        bar_color=C_OCEAN, badge_bg=C_AQUA, badge_fg=C_OBS, hairline_color=C_NEON,
    )

    # --- Sub-card A1: Key Path (Steel Cerulean — On-Manifold Exact) ---
    k1x, k1y, k1w, k1h = ax_x + 1.05, ax_y + 4.75, 17.65, 25.55
    rbox(ax, k1x, k1y, k1w, k1h, fc=BG_K_CARD, ec=C_STEEL, lw=1.25, r=0.62, zorder=2)
    rbox(ax, k1x + 0.70, k1y + k1h - 3.35, k1w - 1.40, 2.65, fc=C_STEEL, ec='none', r=0.42, zorder=3)
    ax.text(k1x + k1w / 2, k1y + k1h - 2.02, 'Keys ($K$): On-Manifold Exact',
            color='white', fontsize=9.6, fontweight='bold', ha='center', va='center', zorder=4)
    ax.text(k1x + k1w / 2, k1y + k1h - 4.55, 'Non-linear RoPE / Softmax Logits',
            color=C_OCEAN, fontsize=8.4, style='italic', fontweight='bold', ha='center', va='center', zorder=4)

    gx0, gy0, gw0, gh0 = k1x + 0.85, k1y + 6.9, k1w - 1.70, 12.85
    rbox(ax, gx0, gy0, gw0, gh0, fc='white', ec='#A4C7DC', lw=1.0, r=0.46, zorder=3)

    t_arc = np.linspace(0.08, 0.92, 90)
    mx = gx0 + 1.45 + t_arc * (gw0 - 2.90)
    my = gy0 + 3.45 + 6.10 * np.sin(np.pi * t_arc) ** 0.85
    ax.plot(mx, my, color=C_OCEAN, lw=1.75, ls='--', alpha=0.82, zorder=4)
    ax.text(gx0 + gw0 / 2, gy0 + gh0 - 1.02, 'Curved RoPE Key Manifold $\\mathcal{M}_K$',
            color=C_OCEAN, fontsize=8.0, style='italic', fontweight='bold', ha='center', va='center', zorder=5)

    ts_k = [0.14, 0.34, 0.66, 0.86]
    pts_k = [(gx0 + 1.45 + t * (gw0 - 2.90), gy0 + 3.45 + 6.10 * np.sin(np.pi * t) ** 0.85) for t in ts_k]
    kept_k = {0, 2}
    arrow(ax, pts_k[1][0] - 0.38, pts_k[1][1] - 0.24, pts_k[0][0] + 0.48, pts_k[0][1] + 0.36,
          color=C_STEEL, lw=1.7, rad=0.20, ms=9.2, zorder=6)
    arrow(ax, pts_k[3][0] - 0.38, pts_k[3][1] + 0.36, pts_k[2][0] + 0.48, pts_k[2][1] - 0.22,
          color=C_STEEL, lw=1.7, rad=-0.20, ms=9.2, zorder=6)

    label_offsets_k = [(-1.32, 0.55), (-0.35, 1.48), (0.35, 1.48), (1.32, 0.55)]
    for i, (px, py) in enumerate(pts_k):
        if i in kept_k:
            ax.scatter([px], [py], s=240, color=C_AQUA, alpha=0.48, edgecolors='none', zorder=5.8)
            ax.scatter([px], [py], s=92, color=C_OCEAN, edgecolors=C_OBS, linewidths=1.0, zorder=7)
        else:
            ax.scatter([px], [py], s=68, color='white', edgecolors=C_STEEL, linewidths=1.4, zorder=7)
        dx_l, dy_l = label_offsets_k[i]
        ax.text(px + dx_l, py + dy_l, f'$k^{{({i})}}$',
                color=C_OCEAN if i in kept_k else TEXT_MUTED,
                fontsize=9.0, fontweight='bold', ha='center', va='center', zorder=8)

    # Off-manifold Centroid-K warning chord + cross (ZERO missing glyph!)
    cx_k = 0.5 * (pts_k[0][0] + pts_k[3][0])
    cy_k = 0.5 * (pts_k[0][1] + pts_k[3][1]) - 0.72
    ax.plot([pts_k[0][0], cx_k, pts_k[3][0]], [pts_k[0][1], cy_k, pts_k[3][1]],
            color='#9BB2BF', lw=1.05, ls=':', zorder=4.5)
    ax.scatter([cx_k], [cy_k], s=92, marker='X', color=C_ALERT, edgecolors='white', linewidths=0.45, zorder=7)
    ax.text(cx_k, gy0 + 1.28, 'Centroid-$K$ ×  (Off-Manifold!)', color=C_ALERT,
            fontsize=8.0, fontweight='bold', ha='center', va='center', zorder=8)

    rbox(ax, k1x + 0.85, k1y + 0.90, k1w - 1.70, 5.15, fc='white', ec='#A4C7DC', lw=1.0, r=0.42, zorder=3)
    ax.text(k1x + k1w / 2, k1y + 4.88, 'Route dropped $r$ to nearest kept $j^*\\!\\in\\!S_K$',
            color=TEXT_DARK, fontsize=8.1, fontweight='bold', ha='center', va='center', zorder=4)
    ax.text(k1x + k1w / 2, k1y + 3.25, '$j^*(r) = \\arg\\min_{j\\in S_K} \\|k^{(r)} - k^{(j)}\\|_2^2$',
            color=C_OCEAN, fontsize=8.8, fontweight='bold', ha='center', va='center', zorder=4)
    ax.text(k1x + k1w / 2, k1y + 1.62, 'Avoids logit collapse (Cent-$K$: $-30.5$ pt!)',
            color=C_ALERT, fontsize=7.8, style='italic', fontweight='bold', ha='center', va='center', zorder=4)

    # --- Sub-card A2: Value Path (Botanical Jade — Voronoi Centroids) ---
    v1x, v1y, v1w, v1h = k1x + k1w + 0.95, ax_y + 4.75, 17.65, 25.55
    rbox(ax, v1x, v1y, v1w, v1h, fc=BG_V_CARD, ec=C_JADE, lw=1.25, r=0.62, zorder=2)
    rbox(ax, v1x + 0.70, v1y + v1h - 3.35, v1w - 1.40, 2.65, fc=C_JADE, ec='none', r=0.42, zorder=3)
    ax.text(v1x + v1w / 2, v1y + v1h - 2.02, 'Values ($V$): Voronoi Centroids',
            color='white', fontsize=9.6, fontweight='bold', ha='center', va='center', zorder=4)
    ax.text(v1x + v1w / 2, v1y + v1h - 4.55, 'Linear Attention Output Combination',
            color=C_FOREST, fontsize=8.4, style='italic', fontweight='bold', ha='center', va='center', zorder=4)

    gx1, gy1, gw1, gh1 = v1x + 0.85, v1y + 6.9, v1w - 1.70, 12.85
    rbox(ax, gx1, gy1, gw1, gh1, fc='white', ec=C_MINT, lw=1.0, r=0.46, zorder=3)
    poly_c1 = Polygon([
        (gx1 + 0.25, gy1 + 0.25), (gx1 + gw1 * 0.58, gy1 + 0.25),
        (gx1 + gw1 * 0.45, gy1 + gh1 - 0.25), (gx1 + 0.25, gy1 + gh1 - 0.25),
    ], closed=True, facecolor='#F1FAF6', edgecolor='none', zorder=3.2)
    poly_c2 = Polygon([
        (gx1 + gw1 * 0.58, gy1 + 0.25), (gx1 + gw1 - 0.25, gy1 + 0.25),
        (gx1 + gw1 - 0.25, gy1 + gh1 - 0.25), (gx1 + gw1 * 0.45, gy1 + gh1 - 0.25),
    ], closed=True, facecolor='#D7F1E6', edgecolor='none', alpha=0.82, zorder=3.2)
    ax.add_patch(poly_c1); ax.add_patch(poly_c2)
    ax.plot([gx1 + gw1 * 0.58, gx1 + gw1 * 0.45], [gy1 + 0.25, gy1 + gh1 - 0.25],
            color=C_FOREST, lw=1.45, ls='--', zorder=4)
    ax.text(gx1 + 1.0, gy1 + gh1 - 1.12, 'Cell $\\mathcal{C}_1$', color=C_FOREST, fontsize=8.4,
            fontweight='bold', ha='left', va='center', zorder=5)
    ax.text(gx1 + gw1 - 1.0, gy1 + gh1 - 1.12, 'Cell $\\mathcal{C}_2$', color=C_FOREST, fontsize=8.4,
            fontweight='bold', ha='right', va='center', zorder=5)

    v_pts = [
        (gx1 + 2.4, gy1 + 8.75),
        (gx1 + 6.1, gy1 + 7.40),
        (gx1 + 3.2, gy1 + 2.75),
        (gx1 + 12.1, gy1 + 6.50),
    ]
    c1 = (gx1 + 4.15, gy1 + 6.10)
    for i in range(3):
        arrow(ax, v_pts[i][0], v_pts[i][1],
              c1[0] + 0.16 * (v_pts[i][0] - c1[0]), c1[1] + 0.16 * (v_pts[i][1] - c1[1]),
              color=C_JADE, lw=1.55, ms=8.8, zorder=5)
        ax.scatter([v_pts[i][0]], [v_pts[i][1]], s=62, color='white', edgecolors=C_JADE, linewidths=1.35, zorder=6)
    ax.scatter([c1[0]], [c1[1]], s=250, color=C_NEON, alpha=0.48, edgecolors='none', zorder=7)
    ax.scatter([c1[0]], [c1[1]], s=175, marker='*', color=C_FOREST, edgecolors=C_OBS, linewidths=0.8, zorder=8)
    ax.scatter([v_pts[3][0]], [v_pts[3][1]], s=220, color=C_NEON, alpha=0.48, edgecolors='none', zorder=7)
    ax.scatter([v_pts[3][0]], [v_pts[3][1]], s=155, marker='*', color=C_FOREST, edgecolors=C_OBS, linewidths=0.8, zorder=8)

    ax.text(v_pts[0][0] - 0.1, v_pts[0][1] + 1.38, '$v^{(0)}$', color=TEXT_MUTED, fontsize=8.5, fontweight='bold', ha='center', zorder=7)
    ax.text(v_pts[1][0] + 0.5, v_pts[1][1] + 1.32, '$v^{(1)}$', color=TEXT_MUTED, fontsize=8.5, fontweight='bold', ha='center', zorder=7)
    ax.text(v_pts[2][0] - 0.15, v_pts[2][1] - 1.38, '$v^{(2)}$', color=TEXT_MUTED, fontsize=8.5, fontweight='bold', ha='center', zorder=7)
    ax.text(c1[0] + 1.72, c1[1] - 1.58, '$\\bar{v}_1^*$', color=C_FOREST, fontsize=10.0, fontweight='bold', ha='center', zorder=9)
    ax.text(v_pts[3][0], v_pts[3][1] - 1.92, '$v^{(3)}\\!=\\!\\bar{v}_2^*$', color=C_FOREST, fontsize=9.0, fontweight='bold', ha='center', zorder=9)

    rbox(ax, v1x + 0.85, v1y + 0.90, v1w - 1.70, 5.15, fc='white', ec=C_MINT, lw=1.0, r=0.42, zorder=3)
    ax.text(v1x + v1w / 2, v1y + 4.88, 'Attention-Weighted Voronoi Centroid',
            color=TEXT_DARK, fontsize=8.1, fontweight='bold', ha='center', va='center', zorder=4)
    ax.text(v1x + v1w / 2, v1y + 3.22, '$\\bar{v}_j^* = \\sum_{r\\in\\mathcal{C}_j} \\tilde{w}_r^{(V)} v^{(r)}$',
            color=C_FOREST, fontsize=9.8, fontweight='bold', ha='center', va='center', zorder=4)
    ax.text(v1x + v1w / 2, v1y + 1.55, 'MMSE optimal for linear $\\sum \\alpha_t v_t$!',
            color=C_JADE, fontsize=7.8, style='italic', fontweight='bold', ha='center', va='center', zorder=4)

    takeaway_strip(ax, ax_x + 1.05, ax_y + 0.92, ax_w - 2.10, 3.08,
                   'Decoupled Geometry: Exact On-Manifold $K$ + Voronoi Centroid $V$',
                   accent=C_FOREST, bg='#E7F7F0', ec=C_MINT)

    # ==========================================================================
    # TOP-RIGHT MODULE (B): JOINT K–V BUDGET DECOUPLING (x=67.6..105.2, y=25.0..60.4)
    # ==========================================================================
    bx_x, bx_y, bx_w, bx_h = 67.6, 25.0, 37.6, 35.4
    panel_card(
        ax, bx_x, bx_y, bx_w, bx_h, fc='white', ec=C_OCEAN,
        badge='(B)', title='Joint Budget Decoupling', question='How much & where?',
        bar_color=C_OCEAN, badge_bg=C_NEON, badge_fg=C_OBS, hairline_color=C_AQUA,
    )

    arrow(ax, ax_x + ax_w + 0.16, 42.5, bx_x - 0.18, 42.5, color=C_OCEAN, lw=2.3, ms=12.0, zorder=9)

    # --- Sub-card B1: Global Rate-Distortion Lower Convex Hull + 4-Pass Radix Dual ---
    b1x, b1y, b1w, b1h = bx_x + 1.05, bx_y + 4.75, 19.0, 25.55
    rbox(ax, b1x, b1y, b1w, b1h, fc=BG_DUAL, ec=C_STEEL, lw=1.25, r=0.62, zorder=2)
    rbox(ax, b1x + 0.70, b1y + b1h - 3.35, b1w - 1.40, 2.65, fc=C_OCEAN, ec='none', r=0.42, zorder=3)
    ax.text(b1x + b1w / 2, b1y + b1h - 2.02, 'Global Dual Convex-Hull Solver',
            color='white', fontsize=9.3, fontweight='bold', ha='center', va='center', zorder=4)
    ax.text(b1x + b1w / 2, b1y + b1h - 4.55, 'Joint over $(l, h, t)$ & $(m_K, m_V)\\in\\{0\\}\\cup[1..R]^2$',
            color=C_OCEAN, fontsize=7.8, style='italic', fontweight='bold', ha='center', va='center', zorder=4)

    px0, py0, pw0, ph0 = b1x + 0.85, b1y + 6.9, b1w - 1.70, 12.85
    rbox(ax, px0, py0, pw0, ph0, fc='white', ec='#A4C7DC', lw=1.0, r=0.46, zorder=3)
    ox, oy = px0 + 2.45, py0 + 2.40
    ax_len_x, ax_len_y = pw0 - 3.45, ph0 - 3.65
    arrow(ax, ox, oy, ox + ax_len_x, oy, color=C_OBS, lw=1.25, ms=8.2, zorder=4)
    arrow(ax, ox, oy, ox, oy + ax_len_y, color=C_OBS, lw=1.25, ms=8.2, zorder=4)
    ax.text(ox + ax_len_x / 2, py0 + 0.95, 'Slots $s = m_K\\!+\\!m_V$ ($0$: Evict, $2..8$: Share)',
            color=TEXT_DARK, fontsize=7.5, fontweight='bold', ha='center', va='center', zorder=5)
    ax.text(px0 + 1.05, oy + ax_len_y / 2, 'Cost $E$', color=TEXT_DARK, fontsize=8.2,
            fontweight='bold', rotation=90, ha='center', va='center', zorder=5)

    hull_s = np.array([0.0, 2.0, 3.2, 4.5, 5.8, 7.0, 8.2]) / 8.8
    hull_e = np.array([0.85, 0.48, 0.30, 0.18, 0.10, 0.04, 0.00])
    hx = ox + 0.50 + hull_s * (ax_len_x - 1.45)
    hy = oy + 0.55 + hull_e * (ax_len_y - 1.45)
    dom_s = np.array([2.1, 3.3, 4.4, 5.5, 6.6]) / 8.8
    dom_e = np.array([0.67, 0.52, 0.39, 0.27, 0.17])
    ax.scatter(ox + 0.50 + dom_s * (ax_len_x - 1.45), oy + 0.55 + dom_e * (ax_len_y - 1.45),
               s=26, color='#DCEBF2', edgecolors='#7EA4B8', lw=0.75, zorder=4.5)
    ax.plot(hx, hy, color=C_STEEL, lw=2.2, zorder=5)
    ax.scatter(hx, hy, s=38, color='white', edgecolors=C_STEEL, lw=1.4, zorder=6)

    opt_i = 2
    ax.scatter([hx[opt_i]], [hy[opt_i]], s=255, color=C_NEON, alpha=0.58, edgecolors='none', zorder=7)
    ax.scatter([hx[opt_i]], [hy[opt_i]], s=155, marker='*', color=C_FOREST, edgecolors=C_OBS, lw=0.85, zorder=8)
    slope_dy = (hy[opt_i + 1] - hy[opt_i - 1]) / (hx[opt_i + 1] - hx[opt_i - 1])
    tx0, tx1 = hx[opt_i] - 3.3, hx[opt_i] + 4.4
    ty0 = hy[opt_i] + slope_dy * (tx0 - hx[opt_i])
    ty1 = hy[opt_i] + slope_dy * (tx1 - hx[opt_i])
    ax.plot([tx0, tx1], [ty0, ty1], color=C_JADE, lw=1.65, ls='--', zorder=5.5)

    ax.text(hx[0] + 0.90, hy[0] + 0.42, '$s\\!=\\!0$ (Evict)', color=TEXT_MUTED, fontsize=7.5,
            fontweight='bold', ha='left', va='center', zorder=7)
    ax.text(px0 + pw0 - 0.65, py0 + ph0 - 1.12, '● Hull   ○ Pruned', color=TEXT_MUTED, fontsize=7.2,
            fontweight='bold', ha='right', va='center', zorder=7)
    ax.text(hx[opt_i] + 1.40, hy[opt_i] + 2.45, 'Global Dual $-\\lambda^*$', color=C_FOREST,
            fontsize=8.3, fontweight='bold', ha='left', va='center', zorder=8)
    ax.annotate('$(m_K^*, m_V^*)$',
                xy=(hx[opt_i] - 0.18, hy[opt_i] - 0.35),
                xytext=(hx[opt_i] - 2.35, hy[opt_i] - 2.15),
                color=C_OCEAN, fontsize=8.4, fontweight='bold', ha='center', va='center',
                arrowprops=dict(arrowstyle='-|>', color=C_OCEAN, lw=1.15, shrinkA=1, shrinkB=2),
                zorder=9)

    rbox(ax, b1x + 0.85, b1y + 0.90, b1w - 1.70, 5.15, fc='white', ec='#A4C7DC', lw=1.0, r=0.42, zorder=3)
    ax.text(b1x + b1w / 2, b1y + 4.88, '4-Pass IEEE-754 Radix Dual on GPU',
            color=C_OCEAN, fontsize=8.2, fontweight='bold', ha='center', va='center', zorder=4)
    ax.text(b1x + b1w / 2, b1y + 3.22, '$\\min \\sum_{l,h,t} [E_{\\mathrm{evict}} \\mathbf{1}_{s=0} + \\gamma_K E_K(m_K) + E_V(m_V)]$',
            color=TEXT_DARK, fontsize=8.1, ha='center', va='center', zorder=4)
    ax.text(b1x + b1w / 2, b1y + 1.55, 's.t. $\\sum (m_K\\!+\\!m_V) \\leq B_{\\mathrm{total}}$  ($\\sim$1.3 ms @ 4K!)',
            color=C_JADE, fontsize=7.8, style='italic', fontweight='bold', ha='center', va='center', zorder=4)

    # --- Sub-card B2: Emergent Two-Regime & K–V Budget Decoupling ---
    b2x, b2y, b2w, b2h = b1x + b1w + 0.90, bx_y + 4.75, 15.6, 25.55
    rbox(ax, b2x, b2y, b2w, b2h, fc=BG_CANVAS, ec=C_FOREST, lw=1.20, r=0.62, zorder=2)
    rbox(ax, b2x + 0.65, b2y + b2h - 3.35, b2w - 1.30, 2.65, fc=C_FOREST, ec='none', r=0.42, zorder=3)
    ax.text(b2x + b2w / 2, b2y + b2h - 2.02, 'Emergent Two Regimes',
            color='white', fontsize=9.3, fontweight='bold', ha='center', va='center', zorder=4)
    ax.text(b2x + b2w / 2, b2y + b2h - 4.55, 'Zero Manual Thresholds · $m_K \\neq m_V$',
            color=TEXT_MUTED, fontsize=7.8, style='italic', fontweight='bold', ha='center', va='center', zorder=4)

    r1x, r1y, r1w, r1h = b2x + 0.70, b2y + 12.1, b2w - 1.40, 7.85
    rbox(ax, r1x, r1y, r1w, r1h, fc='white', ec='#A4C7DC', lw=1.05, r=0.46, zorder=3)
    ax.text(r1x + 0.60, r1y + r1h - 1.22, '1. Reasoning (Math / Code)', color=C_OCEAN,
            fontsize=8.3, fontweight='bold', ha='left', va='center', zorder=4)
    bar_x, bar_y, bar_w, bar_h = r1x + 0.60, r1y + 3.62, r1w - 1.20, 2.18
    rbox(ax, bar_x, bar_y, bar_w * 0.50, bar_h, fc=C_STEEL, ec=C_OCEAN, lw=0.75, r=0.24, zorder=4)
    rbox(ax, bar_x + bar_w * 0.50, bar_y, bar_w * 0.45, bar_h, fc=C_JADE, ec=C_FOREST, lw=0.75, r=0.24, zorder=4)
    rbox(ax, bar_x + bar_w * 0.95, bar_y, bar_w * 0.05, bar_h, fc='#E2ECEB', ec=BORDER_SUB, lw=0.5, r=0.10, zorder=4)
    ax.text(bar_x + bar_w * 0.25, bar_y + bar_h / 2, 'K: 52%', color='white', fontsize=7.5, fontweight='bold', ha='center', va='center', zorder=5)
    ax.text(bar_x + bar_w * 0.725, bar_y + bar_h / 2, 'V: 48%', color='white', fontsize=7.5, fontweight='bold', ha='center', va='center', zorder=5)
    ax.text(r1x + 0.60, r1y + 1.65, '95% Live · Cross-Loop Shared\n($\\bar{m}_K\\!=\\!1.12 > \\bar{m}_V\\!=\\!1.01$)',
            color=TEXT_MUTED, fontsize=7.6, fontweight='bold', ha='left', va='center', zorder=4)

    r2x, r2y, r2w, r2h = b2x + 0.70, b2y + 3.65, b2w - 1.40, 7.85
    rbox(ax, r2x, r2y, r2w, r2h, fc='white', ec=C_JADE, lw=1.05, r=0.46, zorder=3)
    ax.text(r2x + 0.60, r2y + r2h - 1.22, '2. Long Context (16K–64K)', color=C_FOREST,
            fontsize=8.3, fontweight='bold', ha='left', va='center', zorder=4)
    bar_y2 = r2y + 3.62
    rbox(ax, bar_x, bar_y2, bar_w * 0.72, bar_h, fc='#EDF4F3', ec=BORDER_SUB, lw=0.80, ls=':', r=0.24, zorder=4)
    rbox(ax, bar_x + bar_w * 0.72, bar_y2, bar_w * 0.15, bar_h, fc=C_STEEL, ec=C_OCEAN, lw=0.75, r=0.20, zorder=4)
    rbox(ax, bar_x + bar_w * 0.87, bar_y2, bar_w * 0.13, bar_h, fc=C_JADE, ec=C_FOREST, lw=0.75, r=0.20, zorder=4)
    ax.text(bar_x + bar_w * 0.36, bar_y2 + bar_h / 2, '75–85% Evicted ($s\\!=\\!0$)', color=TEXT_MUTED,
            fontsize=7.3, fontweight='bold', ha='center', va='center', zorder=5)
    ax.text(bar_x + bar_w * 0.795, bar_y2 + bar_h / 2, 'K', color='white', fontsize=7.6, fontweight='bold', ha='center', va='center', zorder=5)
    ax.text(bar_x + bar_w * 0.935, bar_y2 + bar_h / 2, 'V', color='white', fontsize=7.6, fontweight='bold', ha='center', va='center', zorder=5)
    ax.text(r2x + 0.60, r2y + 1.65, 'Sparse Needles → High Fidelity\n($\\bar{m}_K\\!=\\!3.31 > \\bar{m}_V\\!=\\!3.16$)',
            color=TEXT_MUTED, fontsize=7.6, fontweight='bold', ha='left', va='center', zorder=4)

    rbox(ax, b2x + 0.70, b2y + 0.85, b2w - 1.40, 2.15, fc=C_OCEAN, ec='none', r=0.40, zorder=3)
    ax.text(b2x + b2w / 2, b2y + 1.92, 'Beats Static by $+10$ to $+30$ pt!', color=C_NEON,
            fontsize=8.2, fontweight='bold', ha='center', va='center', zorder=4)

    takeaway_strip(ax, bx_x + 1.05, bx_y + 0.92, bx_w - 2.10, 3.08,
                   'Dynamic Per-Head Budget Allocation: Adapts $m_K$, $m_V$ & Eviction Simultaneously',
                   accent=C_OCEAN, bg='#EAF4F9', ec='#A4C7DC')

    # ==========================================================================
    # VERTICAL FLOW ARROWS: (A) & (B) -> (C) System Co-Design
    # ==========================================================================
    arrow(ax, 46.7, 24.82, 46.7, 22.68, color=C_STEEL, lw=2.3, ms=12.0, zorder=9)
    ax.text(47.95, 23.78, 'Exact-K & Centroid-V Vectors', color=C_OCEAN, fontsize=8.4, fontweight='bold',
            ha='left', va='center',
            bbox=dict(boxstyle='round,pad=0.22', fc='white', ec=C_AQUA, lw=0.95), zorder=10)

    arrow(ax, 86.4, 24.82, 86.4, 22.68, color=C_FOREST, lw=2.3, ms=12.0, zorder=9)
    ax.text(87.65, 23.78, 'Per-Head $(S_K, S_V)$ Masks', color=C_FOREST, fontsize=8.4, fontweight='bold',
            ha='left', va='center',
            bbox=dict(boxstyle='round,pad=0.22', fc='white', ec=C_MINT, lw=0.95), zorder=10)

    # ==========================================================================
    # BOTTOM SPANNING MODULE (C): ZERO-COPY UNIFIED SLAB & KERNEL (x=27.5..105.2, y=1.1..22.5)
    # ==========================================================================
    cx_x, cx_y, cx_w, cx_h = 27.5, 1.1, 77.7, 21.4
    panel_card(
        ax, cx_x, cx_y, cx_w, cx_h, fc='white', ec=C_FOREST,
        badge='(C)', title='Zero-Copy Unified Slab & Dual-Indirection Kernel',
        question='How to execute at HBM speed?',
        bar_color=C_FOREST, badge_bg=C_NEON, badge_fg=C_OBS, hairline_color=C_MINT, hdr_h=4.0,
    )

    # --- Stage C1: Decoupled Compact Route Tables ---
    c1x, c1y, c1w, c1h = cx_x + 1.05, cx_y + 4.55, 24.4, 12.1
    rbox(ax, c1x, c1y, c1w, c1h, fc=BG_CANVAS, ec=BORDER_SUB, lw=1.1, r=0.58, zorder=2)
    ax.text(c1x + c1w / 2, c1y + c1h - 1.32, '1. Compact Route Tables (<0.6% KV)',
            color=C_OBS, fontsize=9.3, fontweight='bold', ha='center', va='center', zorder=4)

    rt_y, rt_h = c1y + 0.92, 8.70
    rkx, rkw = c1x + 0.65, 11.25
    route_card(
        ax, rkx, rt_y, rkw, rt_h,
        '$\\mathrm{Route}_K[l,r,h,p]$', C_STEEL, C_STEEL, C_AQUA,
        [('r=0', '#2'), ('r=1', '#2 (alias)'), ('r=2', '#5'), ('r=3', '#5 (alias)')],
        C_OCEAN,
    )
    rvx = rkx + rkw + 0.60
    route_card(
        ax, rvx, rt_y, rkw, rt_h,
        '$\\mathrm{Route}_V[l,r,h,p]$', C_JADE, C_JADE, C_MINT,
        [('r=0', '#3* (cent)'), ('r=1', '#3* (cent)'), ('r=2', '#3* (cent)'), ('r=3', '#6')],
        C_FOREST,
    )

    # --- Stage C2: Unified Physical BF16 Vector Slab ---
    c2x, c2y, c2w, c2h = c1x + c1w + 2.35, cx_y + 4.55, 25.0, 12.1
    rbox(ax, c2x, c2y, c2w, c2h, fc=BG_CANVAS, ec=C_JADE, lw=1.20, r=0.58, zorder=2)
    ax.text(c2x + c2w / 2, c2y + c2h - 1.32, '2. Unified Physical Slab (BF16 HBM)',
            color=C_OBS, fontsize=9.3, fontweight='bold', ha='center', va='center', zorder=4)
    ax.text(c2x + c2w / 2, c2y + c2h - 2.90, 'Zero cross-layer / cross-K–V fragmentation',
            color=TEXT_MUTED, fontsize=8.0, style='italic', fontweight='bold', ha='center', va='center', zorder=4)

    slab_slots = [
        ('#0',   'K',    '#EFF6FA', '#9FC0D4', 0.90, C_STEEL),
        ('#1',   'V*',   '#EEF8F4', '#A2D4BE', 0.90, C_JADE),
        ('#2',   'K',    '#C5DFEE', C_OCEAN,   1.75, C_OCEAN),
        ('#3*',  'V*',   C_MINT,    C_FOREST,  1.75, C_FOREST),
        ('#4',   'K',    '#EFF6FA', '#9FC0D4', 0.90, C_STEEL),
        ('#5',   'K',    '#C5DFEE', C_OCEAN,   1.75, C_OCEAN),
        ('#6',   'V*',   C_MINT,    C_FOREST,  1.75, C_FOREST),
        ('free', 'O(1)', '#F1F5F4', BORDER_SUB, 0.90, TEXT_MUTED),
    ]
    slot_w = (c2w - 1.50) / len(slab_slots)
    sb_y, sb_h = c2y + 4.10, 4.35
    for si, (sid, stype, sfc, sec, slw, stc) in enumerate(slab_slots):
        sx_i = c2x + 0.75 + si * slot_w
        rbox(ax, sx_i + 0.13, sb_y, slot_w - 0.26, sb_h, fc=sfc, ec=sec, lw=slw, r=0.32, zorder=4)
        ax.text(sx_i + slot_w / 2, sb_y + sb_h * 0.68, sid, color=TEXT_DARK, fontsize=7.9,
                fontweight='bold', ha='center', va='center', zorder=5)
        ax.text(sx_i + slot_w / 2, sb_y + sb_h * 0.27, stype, color=stc, fontsize=8.2,
                fontweight='bold', ha='center', va='center', zorder=5)

    rbox(ax, c2x + 0.80, c2y + 0.90, c2w - 1.60, 2.42, fc='white', ec=BORDER_SUB, lw=0.95, r=0.38, zorder=3)
    ax.text(c2x + c2w / 2, c2y + 2.11, '$\\mathcal{O}(1)$ Free-Slot Stack · Zero Repacking / Gather',
            color=TEXT_DARK, fontsize=8.0, fontweight='bold', ha='center', va='center', zorder=4)

    arrow(ax, c1x + c1w + 0.12, c1y + c1h / 2 + 1.25, c2x - 0.16, c1y + c1h / 2 + 1.25,
          color=C_STEEL, lw=2.0, ms=10.5, zorder=7)
    arrow(ax, c1x + c1w + 0.12, c1y + c1h / 2 - 1.25, c2x - 0.16, c1y + c1h / 2 - 1.25,
          color=C_JADE, lw=2.0, ms=10.5, zorder=7)
    mid_c12 = c1x + c1w + 1.15
    ax.text(mid_c12, c1y + c1h / 2 + 2.75, '$K$', color=C_OCEAN, fontsize=8.6, fontweight='bold', ha='center', zorder=8)
    ax.text(mid_c12, c1y + c1h / 2 - 2.80, '$V$', color=C_FOREST, fontsize=8.6, fontweight='bold', ha='center', zorder=8)

    # --- Stage C3: Custom CUDA Execution ---
    c3x, c3y, c3w, c3h = c2x + c2w + 2.15, cx_y + 4.55, 21.7, 12.1
    rbox(ax, c3x, c3y, c3w, c3h, fc=BG_V_CARD, ec=C_OCEAN, lw=1.20, r=0.58, zorder=2)
    ax.text(c3x + c3w / 2, c3y + c3h - 1.32, '3. Custom CUDA Execution',
            color=C_OBS, fontsize=9.3, fontweight='bold', ha='center', va='center', zorder=4)

    kernels = [
        ('Dual-Indirection Flash-Decode', 'Direct $q\\!\\cdot\\!K[\\mathrm{rt}_K],\\;\\alpha\\!\\cdot\\!V[\\mathrm{rt}_V]$', C_OCEAN,  BG_K_CARD),
        ('Fused Online Stats Accum.',     'Peak & mass in-kernel (0 extra pass)',                                          C_STEEL,  '#EDF7F9'),
        ('Whole-Step CUDA Graph',         'All $R\\!\\times\\!L$ layers in 1 launch!',                                     C_FOREST, '#E5F6EE'),
    ]
    for ki, (kt, ks, kec, kfc) in enumerate(kernels):
        ky_i = c3y + c3h - 4.95 - ki * 3.08
        rbox(ax, c3x + 0.72, ky_i, c3w - 1.44, 2.72, fc=kfc, ec=kec, lw=1.05, r=0.40, zorder=3)
        ax.text(c3x + c3w / 2, ky_i + 1.85, kt, color=kec, fontsize=8.3, fontweight='bold', ha='center', va='center', zorder=4)
        ax.text(c3x + c3w / 2, ky_i + 0.72, ks, color=TEXT_DARK, fontsize=7.6, ha='center', va='center', zorder=4)

    arrow(ax, c2x + c2w + 0.12, c2y + c2h / 2, c3x - 0.16, c2y + c2h / 2,
          color=C_OBS, lw=2.2, ms=11.5, zorder=7)

    takeaway_strip(
        ax, cx_x + 1.05, cx_y + 0.88, cx_w - 2.10, 2.98,
        'Hardware Co-Design Result: Up to 6.6×–7.7× Decode Throughput · 10× Max Batch Size · Only 1.2%–2.7% Prefill Overhead',
        accent=C_FOREST, bg='#E7F7F0', ec=C_MINT,
    )

    plt.subplots_adjust(left=0.004, right=0.996, top=0.996, bottom=0.004)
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
