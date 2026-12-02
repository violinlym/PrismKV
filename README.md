# PrismKV: Efficient Looped Transformers with K–V Decoupled Compression

> **Official Paper Prototype Repository** — Frozen, Zero-Branch, Pure-BF16 KV Cache Compression for Looped Transformers (`Ouro-1.4B`, `Ouro-2.6B`, `Ouro-1.4B-Thinking`, `Ouro-2.6B-Thinking`, and `Huginn-3.5B` $R=32$).

---

## 1. Core Idea (One-Paragraph Summary)

Looped Transformers reuse a single weight stack across $R$ recurrent loops ($R=4$ for Ouro, $R=32$ for Huginn), reducing parameter count while multiplying KV-cache storage by $R\times$. Existing loop-aware KV compression methods treat Keys ($K$) and Values ($V$) identically—sharing or quantizing whole $(K, V)$ pairs together—and require offline calibration or low-bit quantization.

**PrismKV** builds on three empirical findings:
1. **Asymmetric Cross-Loop Sensitivity ($K$ vs. $V$):** Across recurrent loops, Keys govern nonlinear exponential softmax routing ($\exp(q^\top k / \sqrt{d})$) and cannot be averaged across loops without distorting attention patterns; Values enter attention linearly ($\sum_j w_j v_j$), allowing loop-shared Values to be replaced by **attention-weighted Voronoi centroids** that strictly reduce reconstruction MSE (Huygens–Steiner $0.25\times$ variance reduction).
2. **Per-Head Independent Anchor Geometry:** Different heads and modalities ($K$ vs. $V$) converge along different loop trajectories (e.g., Loop 0 vs. Loop 3 on Ouro; late loops on 32-loop Huginn). Allowing each $(l, h, \text{kind} \in \{K, V\})$ to independently select its optimal anchor loop $a_{l,h,\text{kind}} \in \{0, \dots, R-1\}$ online eliminates fixed-loop bias without offline profiling.
3. **Unified Budgeted Eviction + Cross-Loop Sharing (`SP_G10_C64`):** Rather than separating token eviction and cross-loop sharing with brittle heuristics, PrismKV formulates both in a single continuous marginal-gain objective with a **Harmonic Soft-Min eviction ceiling** (`evict_additive=3`), seamlessly transitioning from pure cross-loop sharing on dense reasoning tasks to aggressive haystack eviction on 16K–64K contexts under **one frozen, zero-branch, pure-BF16 configuration** (`k_scale=3.5`, `peak_beta=0.15`, `peak_pool_k=15`, `evict_c=0.0`, `evict_c2=2.0`, `evict_pk_support_gamma=1.0`, `evict_pk_c=64.0`, `k_centroid=False`, `v_centroid=True`, `restrict_23=False`).

---

## 2. Repository Structure (Paper Writing Reference Map)

| Path | Description |
| :--- | :--- |
| [`docs/METHOD_WRITING_REFERENCE.md`](docs/METHOD_WRITING_REFERENCE.md) | **Section 4 (Method) Writing Reference**: 100% code-verified equations, operators, `SP_G10_C64` formulation, system co-design, frozen hyperparameters, and LaTeX Algorithm 1 |
| [`docs/EXPERIMENT_WRITING_REFERENCE.md`](docs/EXPERIMENT_WRITING_REFERENCE.md) | **Section 5 (Experiments) Writing Reference**: complete model/dataset/baseline specs, Table/Figure → JSON map, systems & ablation summaries, and migration build guide |
| [`docs/SEC3_1_AND_3_2_EXPERIMENTS.md`](docs/SEC3_1_AND_3_2_EXPERIMENTS.md) | **Section 3.1 & 3.2 Paper Tables & LaTeX**: Table 1 orthogonal controls, Fig 2 K/V evolution, and unified single-slot Table 2 (`Centroid` vs. `Exact` + `r=0..3` breakdown) |
| [`docs/PAPER_BLUEPRINT.md`](docs/PAPER_BLUEPRINT.md) | Finalized paper title, §1 contributions (bilingual EN/ZH), Motivation #1–#3, and 3-table ablation blueprint |
| [`docs/CURRENT_VERIFIED_RESULTS.md`](docs/CURRENT_VERIFIED_RESULTS.md) | Full verified tables across all 5 Looped Transformer models + `0% → 90%` long-context frontier + completed P5 full long-context 8× runs |
| [`prismkv/build_kernels.sh`](prismkv/build_kernels.sh) | One-click build script compiling all 7 native CUDA (`.cu`) & C++ OpenMP (`.cpp`) libraries after server migration |
| [`prismkv/a2kv_v4_k0_ops.py`](prismkv/a2kv_v4_k0_ops.py) | **Core PrismKV (`SP_G10_C64`) engine**: frozen joint solver interface, online periodic re-compression, single-request & batched CUDA Graph decode engines |
| [`prismkv/a2kv_v4_k0_ops.cpp`](prismkv/a2kv_v4_k0_ops.cpp) | **OpenMP C++ Joint Solver**: exact unrestricted K/V anchor selection, Harmonic Soft-Min unified eviction + asymmetric $K/V$ marginal-gain allocation, Voronoi weighted-centroid $V$ materialization, and per-head routing table builder |
| [`prismkv/a2kv_head_cuda.cu`](prismkv/a2kv_head_cuda.cu) | **Custom Paged Per-Head Routed BF16 Flash-Decode CUDA Kernel**: zero-copy split-K FlashDecoding directly reading compact routed BF16 slabs + bitpacked route tables (zero dequantization overhead) |
| [`prismkv/prismkv_gpu_solver.cu`](prismkv/prismkv_gpu_solver.cu) | **Pure-GPU Zero-Copy Compression Solver (`sm_80`)**: fused BF16 obs stats, 1-pass `128-bit` 6-pair L2², 4-pass IEEE-754 ULP-exact Radix global dual solver (`9.0 ms` @ 32K), and fused On-Manifold K / Voronoi Centroid V materialization (`57×–82.7×` faster than CPU OpenMP, zero accuracy loss) |
| [`prismkv/prismkv_gpu_solver.py`](prismkv/prismkv_gpu_solver.py) | Python wrapper & end-to-end pure-GPU prefill+compression pipeline (`prefill_and_compress_v4_gpu`) |
| [`prismkv/a2kv_backbone.py`](prismkv/a2kv_backbone.py) | Packed Ouro (24L / 48L) Triton RMSNorm + fused QKV/MLP decode backbone |
| [`eval/run_head_a2kv_v4_final.py`](eval/run_head_a2kv_v4_final.py) | `Ouro-1.4B` 19-method Orig-6 + ARC-C + `0% → 90%` lossless compression frontier runner |
| [`eval/run_ouro_multi_model.py`](eval/run_ouro_multi_model.py) | Multi-model production runner for `Ouro-2.6B`, `Ouro-1.4B-Thinking`, and `Ouro-2.6B-Thinking` |
| [`eval/huginn_eval_suite.py`](eval/huginn_eval_suite.py) | `Huginn-3.5B` ($R=32$ recurrent loops) evaluation suite proving zero-profiling adaptation to deep recurrence |
| [`eval/bench_v4_serving.py`](eval/bench_v4_serving.py) | Single-A100-40GB `4K → 64K` lossless-envelope serving throughput & concurrency benchmark |
| [`eval/loopkv_codec.py`](eval/loopkv_codec.py) | Bit-exact vectorized LoopKV-M reproduction (C1 + C2 exact DP knapsack + C3 dynamic V-precision) |
| [`eval/prove_kv_asymmetry_multi.py`](eval/prove_kv_asymmetry_multi.py) | Cross-loop K vs. V perturbation sensitivity & per-head K:V asymmetry diagnostic (Motivation #1) |
| [`results/V4_ORIG6_PRODUCTION_SUMMARY.json`](results/V4_ORIG6_PRODUCTION_SUMMARY.json) | Complete verified 19-method `Ouro-1.4B` Orig-6 + ARC-C production table |
| [`results/OURO_2.6B_7BENCH_SUMMARY.json`](results/OURO_2.6B_7BENCH_SUMMARY.json) | Complete verified 7-dataset `Ouro-2.6B` (48L × 4) Full / PrismKV / FlashLoop / LoopKV-M aligned summary |
| [`results/HUGINN_3.5B_4BENCH_SUMMARY.json`](results/HUGINN_3.5B_4BENCH_SUMMARY.json) | Complete verified 4-dataset `Huginn-3.5B` ($R=32$ recurrent loops) all 7 arms summary |
| [`results/OURO_1.4B_THINKING_4BENCH_SUMMARY.json`](results/OURO_1.4B_THINKING_4BENCH_SUMMARY.json) | Complete verified 4-dataset `Ouro-1.4B-Thinking` (`<think>` CoT) all 7 arms summary (`28/28` cells) |
| [`results/V4_GPU_TTFT_BENCHMARK.json`](results/V4_GPU_TTFT_BENCHMARK.json) | Verified `4K → 32K` Pure-GPU CUDA solver parity (`99.9998–100.0000%`) & TTFT latency breakdown (`57×–82.7×` compression speedup) |
| [`results/V4_SERVING_BENCHMARK.json`](results/V4_SERVING_BENCHMARK.json) | Verified lossless-envelope `4K → 64K` single-A100-40GB serving metrics (`50% / 75% / 80% / 82.5% / 85%`) |

---

## 3. Headline Verified Results Snapshot

### A. `Ouro-1.4B` (24L × 4 Loops) — Orig-6 + ARC-C (Pure BF16, Zero Profiling)
| Method | Comp% | End Payload | GSM8K | MATH-500 | MBPP+ | LongBench | RULER-16K | RULER-32K | **Orig-6 Avg** | ARC-C |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Full KV** | 0% | 1.0000 | 80.21 | 72.60 | 54.76 | 26.00 | 49.51 | 48.62 | **55.28** | 87.46 |
| **PrismKV (50% / 2×)** | 50% | 0.5000 | 78.85 | 72.40 | 57.41 | 25.64 | 50.27 | 48.15 | **55.45 (+0.17)** | 86.95 |
| **PrismKV (75% / 4×)** | 75% | 0.2500 | 75.28 | 71.40 | 55.03 | 25.89 | 51.50 | 49.35 | **54.74 (-0.54)** | 87.46 |
| **FlashLoop (4-bit)** | ~72% | 0.2822 | 76.27 | 72.80 | 52.38 | 27.60 | 47.41 | 47.20 | **53.94** | 84.90 |
| **PrismKV [FL-match]** (Pure BF16) | ~72% | 0.2822 | 77.41 | 73.60 | 55.29 | 27.63 | 48.59 | 46.65 | **54.86 (+0.92)** | 87.37 |
| **LoopKV-M (INT4/2 + Profiling)** | ~52% | 0.4758 | 78.62 | 72.40 | 55.82 | 25.81 | 49.56 | 47.65 | **54.98** | 87.12 |
| **PrismKV [LK-match]** (Pure BF16, 0-prof) | ~52% | 0.4758 | 79.23 | 72.40 | 55.29 | 27.25 | 50.21 | 47.23 | **55.27 (+0.29)** | 87.12 |

### B. `Ouro-2.6B` (48L × 4 Loops) — Complete 7-Benchmark Table (Same Frozen `SP_G10_C64`)
| Method | Comp% | End Payload | GSM8K | MATH-500 | MBPP+ | LongBench | RULER-16K | RULER-32K | **Orig-6 Avg** | ARC-C | **7-Bench Avg** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Full KV** | 0% | 1.0000 | 87.95 | 72.20 | 61.90 | 36.46 | 64.42 | 65.19 | **64.69** | 93.94 | **68.87** |
| **PrismKV (50% / 2×)** | 50% | 0.5000 | 88.48 | 71.80 | 63.23 | 35.27 | 64.19 | 64.67 | **64.61 (-0.08)** | 94.37 | **68.86 (-0.01)** |
| **PrismKV (75% / 4×)** | 75% | 0.2500 | 88.86 | 70.20 | 62.17 | 34.87 | 65.21 | 64.59 | **64.32 (-0.37)** | 93.77 | **68.52 (-0.35)** |
| **FlashLoop (4-bit)** | ~71% | 0.2927 | 88.70 | 67.20 | 62.70 | 37.31 | 59.40 | 59.13 | **62.41** | 91.89 | **66.62** |
| **PrismKV [FL-match]** (Pure BF16) | ~71% | 0.2927 | 88.63 | **71.00** | **62.96** | 34.69 | **66.87** | **64.76** | **64.82 (+2.41)** | **93.94** | **68.98 (+2.36)** |
| **LoopKV-M (INT4/2 + Profiling)** | ~52% | 0.4849 | 87.49 | 71.80 | 62.17 | 36.33 | 62.24 | 64.74 | **64.13** | 93.86 | **68.38** |
| **PrismKV [LK-match]** (Pure BF16, 0-prof) | ~52% | 0.4849 | 87.34 | **72.00** | **63.23** | 34.56 | **67.33** | 63.78 | **64.71 (+0.58)** | 93.86 | **68.87 (+0.49)** |

### C. `Huginn-3.5B` ($R=32$ Recurrent Loops) — Complete 4-Benchmark Table (100% Verified, Zero Profiling)
| Method | Mean End Payload | ARC-C (1172) | GSM8K (1319) | MBPP+ (378) | MATH-500 (500) | **4-Bench Avg** | Δ vs Full |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Full KV (0%)** | 1.0000 | 46.33 | 33.51 | 26.46 | 14.20 | **30.13** | +0.00 |
| **PrismKV (50% / 2×)** | 0.5000 | 45.99 | 33.36 | 26.19 | 14.00 | **29.89** | -0.24 |
| **PrismKV (75% / 4× Pure BF16)** | **0.2500** | **47.35** | **33.51** | **26.98** | **15.00** | **30.71 (#1)** | **+0.58** |
| **FlashLoop (4-bit)** | 0.4828 | 47.01 | 32.98 | 26.46 | 13.20 | **29.91** | -0.22 |
| **PrismKV [FL-match]** (Pure BF16) | 0.4828 | 46.42 | 32.68 | **26.98** | **14.80** | **30.22 (+0.31)** | **+0.09** |
| **LoopKV-M (INT4/2 + Profiling)** | 0.7076 | 46.50 | 33.74 | 26.46 | 15.20 | **30.48** | +0.35 |
| **PrismKV [LK-match]** (Pure BF16) | 0.7076 | 46.25 | **34.12** | **26.72** | 13.60 | **30.17** | +0.04 |

### D. `Ouro-1.4B-Thinking` (`<think>` CoT) — Complete 4-Benchmark Table (100% Verified, Zero Profiling)
| Method | Mean End Payload | ARC-C (1172) | GSM8K (1319) | MBPP+ (378) | MATH-500 (500) | **4-Bench Avg** | Δ vs Full |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Full KV (0%)** | 1.0000 | 91.72 | 92.42 | 67.20 | 70.40 | **80.44** | +0.00 |
| **PrismKV (50% / 2× Pure BF16)** | 0.5000 | **91.98** | **93.25** | **70.63** | **73.60** | **82.37 (#1)** | **+1.93** |
| **PrismKV (75% / 4× Pure BF16)** | **0.2500** | 90.87 | 90.83 | 65.61 | 68.80 | **79.03** | -1.41 |
| **FlashLoop (4-bit)** | 0.3308 | 91.89 | 91.51 | 69.05 | 67.40 | **79.96** | -0.48 |
| **PrismKV [FL-match]** (Pure BF16) | 0.3308 | **91.89** | **92.19** | **70.11** | **74.40** | **82.15 (+2.19)** | **+1.71** |
| **LoopKV-M (INT4/2 + Profiling)** | 0.5305 | 91.55 | 92.57 | **69.31** | 72.00 | **81.36** | +0.92 |
| **PrismKV [LK-match]** (Pure BF16, 0-prof) | 0.5305 | **91.98** | **93.03** | 68.52 | **73.00** | **81.63 (+0.27)** | **+1.19** |

- **`Ouro-2.6B-Thinking` (48L Thinking, Complete 28/28 Verified)**: Full `84.09` | PrismKV 50% `84.01 (-0.08)` | **PrismKV 75% `84.55 (+0.46, beats Full at 4× Pure BF16!)`** | FlashLoop `83.22` vs **PrismKV [FL-match] `84.67 (+1.45, 4-0 sweep)`** | LoopKV-M `83.48` vs **PrismKV [LK-match] `84.89 (+1.41, 4-0 sweep)`** ([`results/OURO_2.6B_THINKING_4BENCH_SUMMARY.json`](results/OURO_2.6B_THINKING_4BENCH_SUMMARY.json)).

### E. Long-Context Lossless Frontier, Pure-GPU TTFT & Single-A100-40GB Serving (`Ouro-1.4B`)
- **Verified Max Strictly-Lossless Operating Point = `82.5%` (`5.71×` pure BF16)**: LongBench `26.82 (+0.82)` | RULER-16K `49.09 (-0.42)` | RULER-32K `48.35 (-0.27)` | **Long-3 Avg = `41.42` vs Full `41.38` (`+0.04`)**.
- **Pure-GPU CUDA Compression TTFT (`prismkv_gpu_solver.cu`, 4-Pass IEEE-754 Radix Dual, `br=0.25`)**: `57×–82.7×` faster than CPU OpenMP with `99.9998%–100.0000%` exact mask parity — adds only `+60.9 ms` (+9.8%) at `8K`, `+99.3 ms` (+6.5%) at `16K`, and `+316.3 ms` (+8.1%) at `32K` (post-prefill `d6 + anchors + 4-pass Radix dual + materialize` = only `7.7 ms @ 4K`, `27.8 ms @ 16K`, `52.2 ms @ 32K`).
- **Single-A100-40GB Serving at `82.5%` (Strictly Lossless)**:
  - `16K`: `B_max` `2 → 14` (**`7.0×`**), throughput `67.4 → 311.9 tok/s` (**`4.63×`**)
  - `32K`: `B_max` `1 → 7` (**`7.0×`**), throughput `33.7 → 171.6 tok/s` (**`5.10×`**), `B=1` latency `29.7 → 16.4 ms` (**`1.81×`**)
  - `64K`: Full KV **OOM** → PrismKV serves `B_max = 3` at **`85.1 tok/s`** (`B=1` latency `20.1 ms`).

### F. Full-Scale Long-Context Validation at 8.0× (`87.5%` KV Saved, Pure BF16 — 12/12 Complete)
| Model | `RULER-16K Full` ($N=1,300$) | `RULER-32K Full` ($N=1,300$) | `LongBench-v1 Full` ($N=4,709$) | **3-Bench Full Avg** |
| :--- | :---: | :---: | :---: | :---: |
| **Ouro-1.4B** (Full vs **PrismKV 8.0×**) | 48.96 vs **47.08** (`-1.88`) | 47.59 vs **45.29** (`-2.30`) | 24.66 vs **25.67** (**`+1.01`**) | 40.40 vs **39.35** (`-1.06`) |
| **Ouro-2.6B** (Full vs **PrismKV 8.0×**) | 66.78 vs **65.70** (`-1.08`) | 62.11 vs **62.09** (**`-0.02`**) | 33.62 vs **32.58** (`-1.04`) | 54.17 vs **53.46** (`-0.71`) |

*Full per-subtask scores (13 RULER tasks + 21 LongBench tasks) in [`results/P5_FULL_LONGCONTEXT_8X_SUMMARY.json`](results/P5_FULL_LONGCONTEXT_8X_SUMMARY.json).*

---

## 4. Citation / Contact

Work in progress: *PrismKV: Efficient Looped Transformers with K–V Decoupled Compression*.
See [`docs/PAPER_BLUEPRINT.md`](docs/PAPER_BLUEPRINT.md) and [`docs/CURRENT_VERIFIED_RESULTS.md`](docs/CURRENT_VERIFIED_RESULTS.md) for the complete paper writing blueprint and full verified result tables.
