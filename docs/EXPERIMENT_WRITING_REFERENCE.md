# PrismKV — Section 5 (Experiments) Writing Reference (100% Verified Index)

> **Purpose**: Complete, camera-ready reference map for drafting **Section 5 (Experiments)** of *PrismKV: Efficient Looped Transformers with K–V Decoupled Compression*. Every number below is backed by a verified JSON/CSV artifact committed in [`results/`](../results/) and reproducible via [`eval/`](../eval/).

---

## 5.1 Experimental Setup (Exact Specs for Paper §5.1)

### 1. Models Evaluated (5 Looped Transformers across 2 Architectural Families)

| Model | Family | Layers ($L$) | Recurrent Loops ($R$) | Eff. Depth | Heads ($H$) | Head Dim ($D$) | Full BF16 KV / Token | Context Evaluated |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Ouro-1.4B** | Ouro Base | 24 | 4 | 96 | 16 (MHA) | 128 | `768 KiB` | up to `64K` |
| **Ouro-2.6B** | Ouro Base | 48 | 4 | 192 | 16 (MHA) | 128 | `1.50 MiB` | up to `64K` |
| **Ouro-1.4B-Thinking** | Ouro CoT (`<think>`) | 24 | 4 | 96 | 16 (MHA) | 128 | `768 KiB` | `4K` CoT |
| **Ouro-2.6B-Thinking** | Ouro CoT (`<think>`) | 48 | 4 | 192 | 16 (MHA) | 128 | `1.50 MiB` | `4K` CoT |
| **Huginn-3.5B** (`huginn-0125`) | Deep-Recurrence | 2+4×32+2 | **32** | 132 | 55 (MHA) | 96 | `2.66 MiB` | `4K` (native max) |

### 2. Benchmarks & Sample Counts (Zero-Shot / Official Protocols, Greedy Decoding `temperature=0`)

- **Dense Reasoning & Code (4 Core Tasks)**:
  - **GSM8K** (`N = 1,319`, exact match)
  - **MATH-500** (`N = 500`, symbolic equivalence)
  - **MBPP+** (`N = 378`, EvalPlus execution `pass@1`)
  - **ARC-Challenge** (`N = 1,172`, multiple-choice accuracy)
- **Long-Context Retrieval & Understanding (3 Core + 3 Full-Scale Tasks)**:
  - **RULER-16K** (13 tasks: `N = 130` core / **`N = 1,300` full**)
  - **RULER-32K** (13 tasks: `N = 130` core / **`N = 1,300` full**)
  - **LongBench-v1** (21 tasks: `N = 64` stratified core / **`N = 4,709` full**, contexts up to `64K`)
- **Hardware & Runtime Environment**:
  - `NVIDIA A100-SXM4-40GB` GPUs (PCIe PXB pairs `(0,1),(2,3),(4,5),(6,7)`), CUDA 12.4, PyTorch BF16, native `sm_80` CUDA kernels (`prismkv/build_kernels.sh`).

### 3. Baselines (18 Baselines across 4 Families + Strict Equal-Byte Matching Protocols)

1. **Uncompressed Upper Bound**: `Full KV` (100% BF16).
2. **Token-Pruning Baselines (at both 50% / 2× and 75% / 4×)**:
   - `H2O`, `SnapKV-D`, `R-KV`, `TriAttention` (implemented in [`eval/run_pruning_fast.py`](../eval/run_pruning_fast.py)).
3. **Static Cross-Loop Reuse Baselines**:
   - `FTS` (50% / 2×: Loop 0 + Loop 3 shared), `First Loop` (75% / 4×), `Last Loop` (75% / 4×), `Averaged` (75% / 4×) (implemented in [`eval/run_reuse_baselines.py`](../eval/run_reuse_baselines.py)).
4. **Loop-Aware Quantization + Sharing SOTA (Exact 1:1 Per-Request Byte-Parity Protocols)**:
   - **Protocol A (`FlashLoop`)**: 4-bit KIVI quantization + sparse cross-loop residual ([`eval/run_flashloop_baseline.py`](../eval/run_flashloop_baseline.py)). `PrismKV [FL-match]` matches **each individual request's exact prefill AND end-of-decode byte footprint** (`pre_br = fl_pre, dec_br = fl_fin`) in **pure BF16**.
   - **Protocol B (`LoopKV-M`, arXiv:2611.04137)**: Offline FP32 KL profiling + DP knapsack (INT4/INT2/Share + dynamic V-precision, [`eval/loopkv_codec.py`](../eval/loopkv_codec.py)). `PrismKV [LK-match]` matches **each individual request's exact prefill AND end-of-decode byte footprint** in **pure BF16 with zero offline profiling**.

---

## 5.2 Paper Table & Figure Master Map

| Planned Paper Asset | Content | Primary Source JSON / File | Status |
| :--- | :--- | :--- | :---: |
| **Table 1 (§3.1)** | Orthogonal Control-Variable Accuracy (`Ouro-1.4B` & `2.6B`, GSM8K + MBPP+) | [`results/SEC3_1_AND_3_2_VERIFIED.json`](../results/SEC3_1_AND_3_2_VERIFIED.json) & [`docs/SEC3_1_AND_3_2_EXPERIMENTS.md`](SEC3_1_AND_3_2_EXPERIMENTS.md) | **100% Done** |
| **Figure 2 (§3.2)** | Cross-Loop K/V Cosine Evolution (`1.4B`, `2.6B`, `Huginn-3.5B`) | [`figures/fig_sec3_2_kv_evolution_3panel.pdf`](../figures/fig_sec3_2_kv_evolution_3panel.pdf) | **100% Done** |
| **Table 2 (§3.2)** | Unified Single-Slot `Centroid` vs. `Exact` Teacher-Forcing Probe (`1.4B` & `2.6B`, 27,288 tok) | [`results/sec3_probes/table2_single_slot_centroid_vs_exact_64.json`](../results/sec3_probes/table2_single_slot_centroid_vs_exact_64.json) | **100% Done** |
| **Table 3 (§5.2)** | Main 19-Method × 7-Benchmark Accuracy Matrix (`Ouro-1.4B` & `Ouro-2.6B`, 133/133 each) | [`results/OURO_1.4B_7BENCH_19METHOD_SUMMARY.json`](../results/OURO_1.4B_7BENCH_19METHOD_SUMMARY.json) & [`results/OURO_2.6B_7BENCH_SUMMARY.json`](../results/OURO_2.6B_7BENCH_SUMMARY.json) | **100% Done** |
| **Table 4 (§5.3)** | Generalization to Long-CoT Thinking & Deep Recurrence (`1.4B-Thinking`, `2.6B-Thinking`, `Huginn-3.5B R=32`) | [`results/OURO_1.4B_THINKING_4BENCH_SUMMARY.json`](../results/OURO_1.4B_THINKING_4BENCH_SUMMARY.json), [`results/OURO_2.6B_THINKING_4BENCH_SUMMARY.json`](../results/OURO_2.6B_THINKING_4BENCH_SUMMARY.json), [`results/HUGINN_3.5B_4BENCH_SUMMARY.json`](../results/HUGINN_3.5B_4BENCH_SUMMARY.json) | **100% Done** |
| **Figure 1 (§4)** | Algorithm & System Overview (Vector PDF + SVG) | [`figures/fig_prismkv_overview.pdf`](../figures/fig_prismkv_overview.pdf) & [`.svg`](../figures/fig_prismkv_overview.svg) | **100% Done** |
| **Table 5 / Fig 5 (§5.4)** | Full-Scale Long-Context Lossless Frontier (`1× → 10× → 40×`, `RULER-16K/32K N=1,300`, `LongBench-v1 N=4,709`, `LongBench-v2 N=176`) | [`results/OURO_FULL_LONGCTX_FRONTIER_14B_26B.json`](../results/OURO_FULL_LONGCTX_FRONTIER_14B_26B.json) & [`figures/fig_longctx_lossless_frontier.pdf`](../figures/fig_longctx_lossless_frontier.pdf) | **100% Done (All 13 Tiers ✓)** |
| **Table 6 / Fig 6 (§5.5)** | Hardware Systems 4-Module Evaluation: `2K→64K` Throughput/Batch, Deep Loop Scaling (`R=2..32`, Ouro & Huginn), B1/B2 Co-Design Breakdown | [`results/HW_SYSTEMS_4MODULES_COMPLETE.json`](../results/HW_SYSTEMS_4MODULES_COMPLETE.json), [`results/ablations/ABLATION_B1_B2_SYSTEM.json`](../results/ablations/ABLATION_B1_B2_SYSTEM.json) & [`figures/fig_hw_systems_4modules.pdf`](../figures/fig_hw_systems_4modules.pdf) | **100% Done** |
| **Ablations / Fig 7–9 (§5.6)** | Dual-Model A1 (2×2 Strategy), A2 (Dynamic vs Static), A3 (Two-Regime), A4 ($\Delta, W_{\text{obs}}$), K–V Asymmetry & Iso-Memory Proof | [`docs/HW_AND_ABLATION_RESULTS.md`](HW_AND_ABLATION_RESULTS.md), [`figures/fig_ablation_a1_a2.pdf`](../figures/fig_ablation_a1_a2.pdf), [`figures/fig_ablation_two_regime_specialization.pdf`](../figures/fig_ablation_two_regime_specialization.pdf), [`figures/fig_kv_asymmetric_allocation.pdf`](../figures/fig_kv_asymmetric_allocation.pdf) | **100% Done** |

---

## 5.3 Headline Verified Tables (Ready to Cite in §5.2–§5.5)

### A. Main 19-Method × 7-Benchmark Accuracy Matrix (`Ouro-1.4B` & `Ouro-2.6B`, 133/133 Verified)

| Method | Budget | **1.4B 7-Bench Avg** | **1.4B Δ vs Full** | **2.6B 7-Bench Avg** | **2.6B Δ vs Full** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Full KV** | 100% (1×) | **59.88** | +0.00 | **68.87** | +0.00 |
| H2O / SnapKV-D / R-KV / TriAttn (50%) | 50% (2×) | 30.04 / 24.34 / 42.02 / 35.12 | -29.8 ~ -17.9 | 37.16 / 34.89 / 47.34 / 37.01 | -34.0 ~ -21.5 |
| FTS (50%) | 50% (2×) | 59.16 | -0.72 | 66.72 | -2.15 |
| **PrismKV (50% / 2×, Pure BF16)** | **50% (2×)** | **59.95** | **+0.07** | **68.86** | **-0.01** |
| First / Last / Averaged Loop (75%) | 25% (4×) | 23.20 / 2.44 / 23.78 | -57.4 ~ -36.1 | 24.46 / 36.04 / 35.99 | -44.4 ~ -32.8 |
| H2O / SnapKV-D / R-KV / TriAttn (75%) | 25% (4×) | 12.94 / 10.25 / 19.32 / 15.56 | -49.6 ~ -40.6 | 25.53 / 23.48 / 33.78 / 26.40 | -45.4 ~ -35.1 |
| **PrismKV (75% / 4×, Pure BF16)** | **25% (4×)** | **59.42** | **-0.46** | **68.52** | **-0.35** |
| FlashLoop (4-bit) vs **PrismKV [FL-match]** | 1:1 Byte | 58.37 vs **59.51** | **+1.14** | 66.62 vs **68.98** | **+2.36** |
| LoopKV-M (INT4/2+Prof) vs **PrismKV [LK-match]** | 1:1 Byte | 59.68 vs **59.82** | **+0.14** | 68.38 vs **68.87** | **+0.49** |

*Per-dataset numbers for all 7 tasks (`GSM8K, MATH-500, MBPP+, ARC-C, RULER-16K, RULER-32K, LongBench`) are in [`docs/CURRENT_VERIFIED_RESULTS.md`](CURRENT_VERIFIED_RESULTS.md) and [`results/OURO_1.4B_7BENCH_19METHOD_SUMMARY.json`](../results/OURO_1.4B_7BENCH_19METHOD_SUMMARY.json) / [`results/OURO_2.6B_7BENCH_SUMMARY.json`](../results/OURO_2.6B_7BENCH_SUMMARY.json).*

### B. Cross-Family & Long-CoT Generalization (4-Bench Avg: `ARC-C, GSM8K, MATH-500, MBPP+`)

| Model | Full KV | **PrismKV 2×** | **PrismKV 4×** | FlashLoop vs **PrismKV [FL]** | LoopKV-M vs **PrismKV [LK]** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Ouro-1.4B-Thinking** ($R{=}4$, `<think>`) | 80.44 | **82.37 (+1.93)** | 79.03 (-1.41) | 79.96 vs **82.15 (+2.19)** | 81.36 vs **81.63 (+0.27)** |
| **Ouro-2.6B-Thinking** ($R{=}4$, `<think>`) | 84.09 | 84.01 (-0.08) | **84.55 (+0.46)** | 83.22 vs **84.67 (+1.45)** | 83.48 vs **84.89 (+1.41)** |
| **Huginn-3.5B** ($R{=}32$, Deep Recurrence) | 30.13 | 29.89 (-0.24) | **30.71 (+0.58)** | 29.91 vs **30.22 (+0.31)** | 30.48 vs 30.17 (-0.31) |

- **Automatic Workload Adaptation (Emergent `Live%` & `K:V` Ratio)**: Under the exact same frozen config (`SP_G10_C64`) at 4× compression:
  - On dense reasoning (`GSM8K / MATH-500 / MBPP+`), PrismKV retains **`92.2%–95.8%`** of tokens and compresses primarily along the loop axis with `K:V ≈ 51.5–52.1% : 48.5–47.9%` (allocating more slots to Keys than Values!).
  - On long-context retrieval (`RULER-16K / 32K / LongBench`), PrismKV automatically prunes haystack distractors down to **`27.7%–34.0%`** live tokens (and **`16.8%–22.5%`** at 8×!), devoting the saved slots to exact multi-loop Keys on critical needles!

### C. Full-Scale Long-Context Validation at Extreme 8.0× (`87.5%` KV Saved, Pure BF16)

| Model | Dataset | Sample Count | Full KV | **PrismKV 8.0× (`0.1250`)** | Live% | K% | Status |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Ouro-1.4B** | `RULER-16K Full` | `1,300` | **48.96** | **47.08** (`Δ = -1.88`) | 18.6% | 51.6% | **Both Done ✓** |
| **Ouro-1.4B** | `RULER-32K Full` | `1,300` | **47.59** | **45.29** (`Δ = -2.30`) | 16.8% | 51.2% | **Both Done ✓** |
| **Ouro-1.4B** | `LongBench-v1 Full` | `4,709` | **24.66** | **25.67** (`Δ = +1.01`) | 22.5% | 52.1% | **Both Done ✓** |
| **Ouro-2.6B** | `RULER-16K Full` | `1,300` | **66.78** | **65.70** (`Δ = -1.08`) | 17.9% | 51.4% | **Both Done ✓** |
| **Ouro-2.6B** | `RULER-32K Full` | `1,300` | **62.11** | **62.09** (`Δ = -0.02`) | 16.3% | 51.0% | **Both Done ✓** |
| **Ouro-2.6B** | `LongBench-v1 Full` | `4,709` | **33.62** | **32.58** (`Δ = -1.04`) | 21.5% | 51.8% | **Both Done ✓** |
| **Macro Avg** | **All 6 Full-Scale Pairs** | **`14,618` × 2** | **47.29** | **46.40** (`Δ = -0.89`) | 18.9% | 51.5% | **12/12 Complete ✓** |

*Also verified on `Ouro-1.4B` core long-context sweep (`0% → 90%`, `docs/CURRENT_VERIFIED_RESULTS.md`): strictly lossless frontier extends all the way to **`82.5%` (`5.71×` pure BF16)** (`Long-3 Avg = 41.42` vs Full `41.38`, `+0.04`)!*

### D. Systems Evaluation on Single NVIDIA A100-40GB (`Ouro-1.4B`)

#### 1. Serving Concurrency, Latency & Decode Throughput (`V4_SERVING_BENCHMARK.json`)

| Context | Method | Max Batch ($B_{\max}$) | Conc. Gain | $B{=}1$ TPOT (ms) | $B{=}1$ Speedup | Peak Decode (tok/s) | Throughput Gain | Peak VRAM (GB) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **4K** | Full KV | 11 | 1.00× | 13.97 | 1.00× | 294.6 | 1.00× | 38.2 |
| **4K** | PrismKV 75% (4×) | **41** | **3.73×** | 13.91 | 1.00× | **799.8** | **2.71×** | 39.8 |
| **4K** | PrismKV 85% (6.7×) | **64** | **5.82×** | 13.55 | 1.03× | **1,088.0** | **3.69×** | 40.2 |
| **16K** | Full KV | 2 | 1.00× | 20.85 | 1.00× | 67.4 | 1.00× | 29.0 |
| **16K** | PrismKV 75% (4×) | **10** | **5.00×** | **15.29** | **1.36×** | **237.7** | **3.53×** | 38.3 |
| **16K** | PrismKV 82.5% *(lossless)* | **14** | **7.00×** | **14.99** | **1.39×** | **311.9** | **4.63×** | 39.1 |
| **16K** | PrismKV 85% (6.7×) | **16** | **8.00×** | **14.63** | **1.43×** | **347.8** | **5.16×** | 39.1 |
| **32K** | Full KV | 1 | 1.00× | 29.71 | 1.00× | 33.7 | 1.00× | 29.6 |
| **32K** | PrismKV 75% (4×) | **5** | **5.00×** | **17.65** | **1.68×** | **129.0** | **3.83×** | 37.9 |
| **32K** | PrismKV 82.5% *(lossless)* | **7** | **7.00×** | **16.40** | **1.81×** | **171.6** | **5.10×** | 38.0 |
| **32K** | PrismKV 85% (6.7×) | **8** | **8.00×** | **16.02** | **1.85×** | **192.3** | **5.71×** | 37.7 |
| **64K** | Full KV | **0 (OOM)** | — | OOM | — | OOM | — | >40.0 |
| **64K** | PrismKV 75% (4×) | **2** | ∞ | **22.87** | — | **60.6** | — | 31.4 |
| **64K** | PrismKV 82.5% *(lossless)* | **3** | ∞ | **20.10** | — | **85.1** | — | 33.3 |
| **64K** | PrismKV 85% (6.7×) | **4** | ∞ | **19.14** | — | **103.5** | — | 37.8 |

#### 2. Pure-GPU Compression Solver Latency & TTFT Overhead (`V4_GPU_TTFT_BENCHMARK.json`, `br=0.25`)

| Context ($N$) | Full Prefill (ms) | CPU Solver TTFT (ms) | **GPU Solver TTFT (ms)** | Post-Prefill Compress (ms) | Total TTFT Overhead | Speedup vs CPU Solver | Mask Parity vs CPU |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **4,096** | 365.4 | 1,450.7 | **329.0** | **7.96** (`d6=2.7, dual=1.3, mat=2.3`) | **0.0%** | >100× | **99.9998%** (`100%` anc) |
| **8,192** | 622.0 | 5,164.3 | **682.9** | **14.75** (`d6=5.0, dual=2.6, mat=4.0`) | **+9.8%** | **74.5×** | **99.9998%** |
| **16,384** | 1,520.0 | 9,732.1 | **1,619.4** | **28.31** (`d6=9.7, dual=5.0, mat=7.2`) | **+6.5%** | **82.7×** | **99.9998%** |
| **31,996** | 3,899.9 | 21,930.6 | **4,216.2** | **53.05** (`d6=18.9, dual=9.0, mat=13.3`) | **+8.1%** | **57.0×** | **99.9998%** |

---

## 5.4 Ablation Studies Index (`results/ablations/`)

1. **K–V Operator Asymmetry & Decoupling** ([`docs/SEC3_1_AND_3_2_EXPERIMENTS.md`](SEC3_1_AND_3_2_EXPERIMENTS.md) + [`results/ablations/M2_ISO_MEMORY_PROOF_8GPU.json`](../results/ablations/M2_ISO_MEMORY_PROOF_8GPU.json)):
   - Proves on-manifold `Exact-K` + `Centroid-V` beats symmetric `Avg-K/Avg-V`, `Centroid-K/Full-V`, and `Full-K/Exact-V`; iso-memory sweep (`K70:V30` → `K30:V70`) proves starving Keys (`K40:V60`, `K30:V70`) collapses math reasoning to `0.0%–9.4%` at 4× while favoring Keys (`K70:V30`, `K60:V40`) preserves accuracy!
2. **Online Per-Head Anchor Adaptation to Deep Recurrence ($R=32$)** ([`results/ablations/HUGINN_PER_LOOP_ALLOCATION.json`](../results/ablations/HUGINN_PER_LOOP_ALLOCATION.json)):
   - Shows PrismKV's zero-profiling online solver automatically shifts allocation across the 32 loops of Huginn-3.5B without offline KL calibration.
3. **Joint Eviction + Sharing Frontier & Design Sweeps** ([`results/ablations/EXTREME_HAYSTACK_FRONTIER.json`](../results/ablations/EXTREME_HAYSTACK_FRONTIER.json), `UNIFIED_V4*_GATE_8GPU.json`, `TAU_SENSITIVITY_SUMMARY.json`):
   - Documents the smooth lossless frontier from `50% → 82.5% → 87.5% → 90%`, the sensitivity of threshold-based vs. zero-branch `SP_G10_C64` allocation, and the Harmonic Soft-Min ceiling (`evict_additive=3`) ablation.

---

## 5.5 Reproducibility & Migration Checklist (Server Move)

After cloning `https://github.com/violinlym/PrismKV` on the new machine:
1. Build all 7 native CUDA/C++ kernels in one command:
   ```bash
   CUDA_ARCH=sm_80 bash prismkv/build_kernels.sh   # use sm_90 on H100
   ```
2. Verify GPU solver bit-exactness & TTFT in 30 seconds:
   ```bash
   python eval/bench_v4_gpu_verify.py
   ```
3. All verified paper numbers, figures, LaTeX tables, and scripts are self-contained in `docs/`, `results/`, `figures/`, `prismkv/`, and `eval/`.
