"""Two-Regime Specialization Visualization (Ablation A3, closing Section 3.3 loop).

Collects exact 5x5 joint (M_K, M_V) slot allocation histograms from REAL frozen SP_G10_C64 PrismKV
across BOTH workloads on Ouro-1.4B:
  1. Dense Reasoning (`GSM8K`, 16 prompts) at 4x (75%)
  2. Long-Context Retrieval (`RULER-16K`, 16 prompts across subtasks) at 4x (75%), 8x (87.5%), and 10x (90%)

Outputs:
  - Raw verified JSON (`TWO_REGIME_SPECIALIZATION.json`)
  - Publication-ready 3-panel figure (`fig_ablation_two_regime_specialization.pdf` & `.png`):
      (a) Regime-level stacked bar breakdown: (0,0) Evicted | (1,1) Minimal | (M_K>=2, M_V=1) K-Prioritized | (M_V>=2) Multi-V
      (b) 5x5 joint (M_K, M_V) allocation heatmap on GSM8K (4x) — showing ~96% live, M_V=1 Centroid, extra slots -> K!
      (c) 5x5 joint (M_K, M_V) allocation heatmap on RULER-16K (10x / 8x) — showing ~84% (0,0) pruned, survivors get multi-slot K!
"""
import argparse
import gc
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from transformers import AutoModelForCausalLM

HERE = Path(__file__).resolve().parent
SYS_DIR = HERE.parent
sys.path.insert(0, str(SYS_DIR))
sys.path.insert(0, str(HERE))

from a2kv_backbone import NUM_HEADS, NUM_LAYERS, PackedOuroBackbone
from a2kv_v4_k0_ops import HeadA2KVv4JointEngine, extract_shared_v4j_prefill
from datasets import MODEL_DIR, load_dataset

_POPCOUNT = np.array([bin(i).count('1') for i in range(16)], dtype=np.int32)


@torch.inference_mode()
def collect_regime_stats(packed: PackedOuroBackbone, items: list[dict], br_list: list[float], name: str) -> dict:
    hists = {str(br): np.zeros((5, 5), dtype=np.int64) for br in br_list}
    layer_evict = {str(br): np.zeros(NUM_LAYERS, dtype=np.float64) for br in br_list}
    layer_mk = {str(br): np.zeros(NUM_LAYERS, dtype=np.float64) for br in br_list}
    layer_mv = {str(br): np.zeros(NUM_LAYERS, dtype=np.float64) for br in br_list}
    layer_toks = {str(br): np.zeros(NUM_LAYERS, dtype=np.float64) for br in br_list}
    layer_live = {str(br): np.zeros(NUM_LAYERS, dtype=np.float64) for br in br_list}

    for idx_i, it in enumerate(items):
        ids = torch.tensor([it['context_ids']], device='cuda', dtype=torch.long)
        N = int(ids.shape[1])
        sh = extract_shared_v4j_prefill(
            packed, ids, obs_window=512, omp_threads=8,
            compute_qproj=False, obs_decay_tau=64.0, obs_decay_bg=0.15,
            obs_unit_mean=True, obs_pk_pow=0.50,
        )
        sh['kv_src'] = None
        for br in br_list:
            eng = HeadA2KVv4JointEngine(
                packed, max_len=N + 64, budget_ratio=br, slab_ratio_cap=0.05,
                k_weight_mode='mass', k_scale_mode='head_norm', k_scale=3.5,
                k_centroid=False, v_centroid=True, restrict_23=False,
                allow_evict=True, evict_additive=3, evict_c=0.0, evict_c2=2.0,
                evict_pk_support_gamma=1.0, evict_pk_c=64.0,
                peak_beta=0.15, peak_pool_k=15, sink_tokens=4, recent_frac=0.05, recent_min=16,
                compress_interval=32, stats_stride=4, omp_threads=8,
            )
            scale_lhk = eng._build_scales(sh['norm2'], sh['q2_lr'], sh['resv2_lr'])
            avail = np.full((NUM_LAYERS, NUM_HEADS, 2, N), 15, dtype=np.uint8)
            elig = np.ones((NUM_LAYERS, NUM_HEADS, N), dtype=np.uint8)
            chosen, _, _, _, _ = eng._solve(
                sh['d6'], scale_lhk, sh['cov_lr'], sh['cov2_lr'], sh['peak_lr'],
                float(sh['cov_queries']), elig, avail, None, budget_ratio_override=br,
            )
            mk = _POPCOUNT[chosen[:, :, 0, :]]  # [L, H, N] in 0..4
            mv = _POPCOUNT[chosen[:, :, 1, :]]  # [L, H, N] in 0..4
            joint_idx = mk * 5 + mv
            cnt = np.bincount(joint_idx.ravel(), minlength=25).reshape(5, 5)
            hists[str(br)] += cnt

            live = (mk > 0)
            for l in range(NUM_LAYERS):
                tot_l = mk[l].size
                lv_l = int(live[l].sum())
                layer_toks[str(br)][l] += tot_l
                layer_evict[str(br)][l] += (tot_l - lv_l)
                layer_live[str(br)][l] += lv_l
                layer_mk[str(br)][l] += int(mk[l][live[l]].sum())
                layer_mv[str(br)][l] += int(mv[l][live[l]].sum())
            eng.close()
            del eng
        del sh
        gc.collect()
        torch.cuda.empty_cache()

    out = {}
    for br in br_list:
        key = str(br)
        mat = hists[key]
        tot = float(mat.sum())
        pct = 100.0 * mat / max(tot, 1.0)
        live_tot = float(mat[1:, 1:].sum())
        evicted_pct = float(pct[0, 0])
        # Among ALL tokens:
        s_11 = float(pct[1, 1])
        s_kgt1_v1 = float(pct[2:, 1].sum())
        s_vgt1 = float(pct[1:, 2:].sum())
        # Among LIVE tokens:
        live_v1_pct = 100.0 * float(mat[1:, 1].sum()) / max(live_tot, 1.0)
        live_kgt1_pct = 100.0 * float(mat[2:, 1:].sum()) / max(live_tot, 1.0)
        mean_mk_live = float(sum(k * mat[k, 1:].sum() for k in range(1, 5))) / max(live_tot, 1.0)
        mean_mv_live = float(sum(v * mat[1:, v].sum() for v in range(1, 5))) / max(live_tot, 1.0)
        k_share_pct = 100.0 * mean_mk_live / max(mean_mk_live + mean_mv_live, 1e-8)
        out[key] = dict(
            n_items=len(items),
            total_head_tokens=int(tot),
            joint_5x5_pct=np.round(pct, 3).tolist(),
            evicted_00_pct=round(evicted_pct, 2),
            live_pct=round(100.0 - evicted_pct, 2),
            all_11_pct=round(s_11, 2),
            all_kgt1_v1_pct=round(s_kgt1_v1, 2),
            all_vgt1_pct=round(s_vgt1, 2),
            live_mv1_pct=round(live_v1_pct, 2),
            live_mkgt1_pct=round(live_kgt1_pct, 2),
            mean_mk_live=round(mean_mk_live, 3),
            mean_mv_live=round(mean_mv_live, 3),
            k_share_pct=round(k_share_pct, 2),
            layer_evict_pct=np.round(100.0 * layer_evict[key] / np.maximum(layer_toks[key], 1.0), 2).tolist(),
            layer_mean_mk_live=np.round(layer_mk[key] / np.maximum(layer_live[key], 1.0), 3).tolist(),
            layer_mean_mv_live=np.round(layer_mv[key] / np.maximum(layer_live[key], 1.0), 3).tolist(),
        )
        print(
            f"[{name} br={br}] Evict(0,0)={evicted_pct:5.2f}% | Live={100-evicted_pct:5.2f}% | "
            f"All:(1,1)={s_11:5.2f}% (K>=2,V=1)={s_kgt1_v1:5.2f}% (V>=2)={s_vgt1:5.2f}% | "
            f"Live: M_V=1:{live_v1_pct:5.2f}% M_K>=2:{live_kgt1_pct:5.2f}% avg(M_K,M_V)=({mean_mk_live:.2f},{mean_mv_live:.2f}) K%={k_share_pct:.1f}%",
            flush=True,
        )
    return out


def plot_two_regime(data: dict, pdf_path: Path, png_path: Path):
    plt.rcParams.update({
        'font.family': 'DejaVu Sans',
        'font.size': 9.5,
        'axes.titlesize': 10.5,
        'axes.labelsize': 9.5,
        'xtick.labelsize': 8.5,
        'ytick.labelsize': 8.5,
    })
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 3.85), gridspec_kw={'width_ratios': [1.35, 1.0, 1.0]})

    # Panel (a): Grouped / Stacked Regime Distribution across GSM8K (4x) vs RULER-16K (4x, 8x, 10x)
    ax0 = axes[0]
    configs = [
        ('GSM8K\n(4×)', data['gsm8k']['0.25']),
        ('RULER-16K\n(4×)', data['ruler16k']['0.25']),
        ('RULER-16K\n(8×)', data['ruler16k']['0.125']),
        ('RULER-16K\n(10×)', data['ruler16k']['0.1']),
    ]
    labels = [c[0] for c in configs]
    ev = np.array([c[1]['evicted_00_pct'] for c in configs])
    s11 = np.array([c[1]['all_11_pct'] for c in configs])
    sk2 = np.array([c[1]['all_kgt1_v1_pct'] for c in configs])
    sv2 = np.array([c[1]['all_vgt1_pct'] for c in configs])

    x = np.arange(len(configs))
    w = 0.56
    c_ev, c_11, c_k2, c_v2 = '#D9DEE7', '#4C8BF5', '#E85D04', '#2A9D8F'
    ax0.bar(x, ev, w, label='(0, 0) Evicted', color=c_ev, edgecolor='#6C757D', linewidth=0.7)
    ax0.bar(x, s11, w, bottom=ev, label='(1, 1) Anchor K + Centroid V', color=c_11, edgecolor='white', linewidth=0.5)
    ax0.bar(x, sk2, w, bottom=ev + s11, label='(M_K≥2, M_V=1) K-Prioritized', color=c_k2, edgecolor='white', linewidth=0.5)
    ax0.bar(x, sv2, w, bottom=ev + s11 + sk2, label='(M_V≥2) Multi-Slot V', color=c_v2, edgecolor='white', linewidth=0.5)

    for i in range(len(configs)):
        if ev[i] >= 4.0:
            ax0.text(x[i], ev[i] / 2, f'{ev[i]:.1f}%', ha='center', va='center', fontsize=8, color='#343A40', fontweight='bold')
        elif ev[i] > 0.5:
            ax0.text(x[i], ev[i] + 1.5, f'{ev[i]:.1f}%', ha='center', va='bottom', fontsize=7.5, color='#495057')
        if s11[i] >= 8.0:
            ax0.text(x[i], ev[i] + s11[i] / 2, f'{s11[i]:.1f}%', ha='center', va='center', fontsize=8, color='white', fontweight='bold')
        if sk2[i] >= 5.0:
            ax0.text(x[i], ev[i] + s11[i] + sk2[i] / 2, f'{sk2[i]:.1f}%', ha='center', va='center', fontsize=7.5, color='white', fontweight='bold')
        # Top annotation: mean (M_K, M_V) among surviving tokens
        mk_l = configs[i][1]['mean_mk_live']
        mv_l = configs[i][1]['mean_mv_live']
        ax0.text(x[i], 102.0, f'Live ({mk_l:.2f}, {mv_l:.2f})', ha='center', va='bottom', fontsize=7.5, color='#1D3557', fontweight='bold')

    ax0.set_ylim(0, 114)
    ax0.set_xticks(x)
    ax0.set_xticklabels(labels)
    ax0.set_ylabel('Fraction of All (Head, Token) Pairs (%)')
    ax0.set_title('(a) Automatic Two-Regime Specialization')
    ax0.legend(loc='lower center', bbox_to_anchor=(0.5, -0.34), ncol=2, frameon=False, fontsize=8)
    ax0.spines['top'].set_visible(False)
    ax0.spines['right'].set_visible(False)

    # Panel (b) & (c): 5x5 Joint (M_K, M_V) Heatmaps for GSM8K (4x) and RULER-16K (10x)
    for ax, title, stats in [
        (axes[1], '(b) Dense Reasoning: GSM8K (4×)', data['gsm8k']['0.25']),
        (axes[2], '(c) Long Context: RULER-16K (10×)', data['ruler16k']['0.1']),
    ]:
        mat = np.array(stats['joint_5x5_pct'], dtype=np.float64)
        # Rows = M_K (0..4), Cols = M_V (0..4)
        im = ax.imshow(np.log1p(mat), cmap='YlOrRd', origin='lower', aspect='equal', vmin=0, vmax=np.log1p(90.0))
        for r in range(5):
            for c in range(5):
                val = mat[r, c]
                if (r == 0 and c > 0) or (c == 0 and r > 0):
                    txt = '—'
                    col = '#ADB5BD'
                elif val < 0.05:
                    txt = '0.0'
                    col = '#868E96'
                else:
                    txt = f'{val:.1f}%'
                    col = 'white' if np.log1p(val) > 2.6 else '#212529'
                ax.text(c, r, txt, ha='center', va='center', fontsize=7.8, color=col, fontweight=('bold' if val >= 5.0 else 'normal'))
        ax.set_xticks(range(5))
        ax.set_yticks(range(5))
        ax.set_xlabel('Value Slots $M_V$')
        ax.set_ylabel('Key Slots $M_K$')
        ax.set_title(title)

    plt.tight_layout()
    plt.subplots_adjust(bottom=0.24, wspace=0.28)
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(pdf_path, dpi=300, bbox_inches='tight')
    fig.savefig(png_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved figure -> {pdf_path} & {png_path}', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out_json', type=str, required=True)
    ap.add_argument('--out_pdf', type=str, required=True)
    ap.add_argument('--out_png', type=str, required=True)
    args = ap.parse_args()

    torch.set_num_threads(4)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_DIR, trust_remote_code=True, local_files_only=True,
        dtype=torch.bfloat16, attn_implementation='sdpa',
    ).cuda().eval()
    packed = PackedOuroBackbone(model, free_unpacked=True)

    gsm = load_dataset('gsm8k')[:16]
    r16_all = load_dataset('ruler16k')
    # Stratified 13+3 = 16 items across RULER-16K subtasks
    seen_sub = {}
    r16 = []
    for it in r16_all:
        s = it['subtask']
        if seen_sub.get(s, 0) < 2 and len(r16) < 16:
            r16.append(it)
            seen_sub[s] = seen_sub.get(s, 0) + 1

    data = {
        'gsm8k': collect_regime_stats(packed, gsm, [0.50, 0.25], 'GSM8K'),
        'ruler16k': collect_regime_stats(packed, r16, [0.25, 0.125, 0.10], 'RULER-16K'),
    }
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(data, indent=2) + '\n')
    plot_two_regime(data, Path(args.out_pdf), Path(args.out_png))
    print(f'DONE! Saved -> {args.out_json}', flush=True)


if __name__ == '__main__':
    main()
