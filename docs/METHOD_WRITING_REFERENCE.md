# PrismKV — Section 4 (Method) Writing Reference (100% Code-Verified)

> **Purpose**: Authoritative, implementation-exact reference for drafting **Section 4 (Method)** of *PrismKV: Efficient Looped Transformers with K–V Decoupled Compression*. Every equation, operator, data structure, complexity bound, and hyperparameter below is directly verified against [`prismkv/a2kv_v4_k0_ops.py`](../prismkv/a2kv_v4_k0_ops.py), [`prismkv/a2kv_v4_k0_ops.cpp`](../prismkv/a2kv_v4_k0_ops.cpp), [`prismkv/prismkv_gpu_solver.cu`](../prismkv/prismkv_gpu_solver.cu), [`prismkv/a2kv_head_cuda.cu`](../prismkv/a2kv_head_cuda.cu), and [`eval/run_head_a2kv_v4_final.py`](../eval/run_head_a2kv_v4_final.py).

---

## 4.1 Problem Formulation & Design Goals

Consider a Looped Transformer with $L$ unique decoder layers executed recurrently for $R$ loops ($R=4$ for Ouro-1.4B/2.6B; $R=32$ for Huginn-3.5B), $H$ attention heads per layer, and head dimension $D$. For a sequence of length $N$, the full uncompressed BF16 KV cache stores:
$$|\mathcal{M}_{\text{full}}| = 2 L R H N \text{ BF16 vectors} \quad (= 4 L R H N D \text{ bytes}).$$
For example, on Ouro-1.4B ($L{=}24, R{=}4, H{=}16, D{=}128$), full KV consumes $768\text{ KiB/tok}$ ($24\text{ GiB}$ for a single 32K request); on Ouro-2.6B ($L{=}48$), it consumes $1.5\text{ MiB/tok}$ ($48\text{ GiB}$ at 32K, exceeding a 40GB A100); on Huginn-3.5B ($L_{\text{eff}}{=}132, H{=}55, D{=}96$), it consumes $2.66\text{ MiB/tok}$.

Given a global compression budget ratio $\rho \in (0, 1]$ (e.g., $\rho = 0.50$ for $2\times$, $\rho = 0.25$ for $4\times$, $\rho = 0.125$ for $8\times$), our objective is to compress the post-RoPE KV cache in **pure BF16** (zero training, zero offline model profiling, zero low-bit quantization) subject to the strict global vector budget:
$$B_{\text{tot}} = \left\lfloor \rho \cdot 2 L R H N \right\rfloor.$$

For every triple $(l, h, t) \in [L] \times [H] \times [N]$, PrismKV **jointly** chooses a binary mask pair $(m^K_{l,h,t}, m^V_{l,h,t})$ from the unified feasible set:
$$(m^K_{l,h,t}, m^V_{l,h,t}) \in \{(0, 0)\} \;\cup\; \left(\mathcal{F}(a^K_{l,h}) \times \mathcal{F}(a^V_{l,h})\right),$$
where:
- $(0, 0)$ represents **token eviction** for head $(l, h)$ at token $t$ (cost $s = 0$ vectors), and
- $(m^K, m^V) \in \mathcal{F}(a^K) \times \mathcal{F}(a^V)$ represents **decoupled asymmetric cross-loop retention**, storing $k_K = |m^K| \in \{1,\dots,R\}$ Key vectors and $k_V = |m^V| \in \{1,\dots,R\}$ Value vectors (total cost $s = k_K + k_V \in \{2,\dots,2R\}$ vectors), where $\mathcal{F}(a) = \{m \subseteq \{0,\dots,R-1\} : a \in m\}$ enforces that the head's coherent anchor loop $a$ is always retained when token $t$ is live.

Protected tokens (the first $S_{\text{sink}} = 4$ attention sinks and the most recent $W_{\text{rec}} = \max(16, \lceil 0.05 N \rceil)$ tokens) are restricted to live states ($s \ge 2$).

---

## 4.2 Asymmetric Cross-Loop Compression Operators (Motivated by §3.1–§3.2)

Grounded in our §3.1–§3.2 finding that pre-softmax Keys fail catastrophically under cross-loop averaging while post-softmax Values benefit strongly from attention-weighted merging, PrismKV applies **strictly asymmetric operators** to $K$ and $V$ over the post-RoPE cache:

### 1. Precomputed Pairwise Squared Distances ($O(R^2)$ per token)
For each $(l, h, t)$ and modality $X \in \{K, V\}$, we compute the $\binom{R}{2}$ pairwise squared Euclidean distances across loops in a single vectorized 128-bit GPU pass (`prismkv_gpu_solver.cu`):
$$d^X_{l,h,t}(r, j) = \left\| \mathbf{x}^{(r)}_{l,h,t} - \mathbf{x}^{(j)}_{l,h,t} \right\|_2^2, \qquad 0 \le r < j < R.$$
*(Note: Because RoPE applies the identical orthogonal rotation matrix $\mathbf{R}_t$ to all loops $r \in [R]$ at position $t$, $\|\mathbf{R}_t \mathbf{k}^{(r)} - \mathbf{R}_t \mathbf{k}^{(j)}\|_2^2 = \|\mathbf{k}^{(r)} - \mathbf{k}^{(j)}\|_2^2$ is strictly RoPE-invariant.)*

We normalize Key and Value distortion onto a common dimensionless per-head energy scale (`k_scale_mode="head_norm"`):
$$s^V_{l,h} = \frac{1}{\mathbb{E}_{r,t}\left[\|\mathbf{v}^{(r)}_{l,h,t}\|_2^2\right]}, \qquad s^K_{l,h} = \frac{\kappa_K}{\mathbb{E}_{r,t}\left[\|\mathbf{k}^{(r)}_{l,h,t}\|_2^2\right]},$$
where $\kappa_K = 3.5$ (`k_scale=3.5`) reflects the higher downstream sensitivity of pre-softmax Key perturbation relative to post-softmax Value perturbation.

### 2. Keys: Strictly On-Manifold Medoid Routing (`Exact-K`, `k_centroid=False`)
Given a retained Key subset $m^K \in \mathcal{F}(a^K_{l,h})$, every unretained loop $r \notin m^K$ routes **directly** to its nearest unmodified retained loop key $j^*(r) = \arg\min_{j \in m^K} d^K(r, j)$ without any linear blending or norm contraction. Its weighted reconstruction distortion is:
$$E_K(m^K) = s^K_{l,h} \sum_{r \notin m^K} w^K_{l,h,t,r} \min_{j \in m^K} d^K_{l,h,t}(r, j).$$

### 3. Values: Voronoi Attention-Weighted Centroid Merging (`Centroid-V`, `v_centroid=True`)
Given a retained Value subset $m^V \in \mathcal{F}(a^V_{l,h})$, we assign each loop $r \in \{0,\dots,R-1\}$ to its nearest retained seed $\pi(r) = \arg\min_{j \in m^V} d^V(r, j)$ (with $\pi(j) = j$ for $j \in m^V$), forming Voronoi clusters $\mathcal{C}_j = \{r : \pi(r) = j\}$. Each retained slot $j \in m^V$ stores the **attention-weighted cluster centroid**:
$$\bar{\mathbf{v}}_j = \frac{\sum_{r \in \mathcal{C}_j} w^V_{l,h,t,r}\, \mathbf{v}^{(r)}_{l,h,t}}{\sum_{r \in \mathcal{C}_j} w^V_{l,h,t,r}} \quad \text{(computed in FP32, stored in BF16)}.$$
By the **Huygens–Steiner parallel-axis identity**, the exact weighted squared error of all Voronoi centroids can be evaluated directly from the $\binom{R}{2}$ pairwise distances $d^V(a, b)$ **without materializing any centroid vectors during optimization**:
$$E_V(m^V) = s^V_{l,h} \sum_{j \in m^V} \frac{1}{\sum_{r \in \mathcal{C}_j} w^V_{l,h,t,r}} \sum_{\substack{a < b \\ a, b \in \mathcal{C}_j}} w^V_{l,h,t,a}\, w^V_{l,h,t,b}\, d^V_{l,h,t}(a, b).$$
Crucially, because $E_V(m^V)$ is strictly smaller than medoid distortion (e.g., $\frac{1}{2}\times$ to $\frac{1}{4}\times$ on clustered loops), the joint optimizer automatically allocates **more slots to Keys than Values ($B_K > B_V$)** without hard-coding a fixed $K:V$ ratio!

### 4. Online Sink-Proof Independent Per-Head Anchor Selection
Rather than fixing static anchors (e.g., Loop 0 or Loop $R{-}1$) or requiring offline KL profiling (LoopKV), PrismKV selects an **independent coherent anchor loop** $a^X_{l,h} \in \{0,\dots,R-1\}$ online for every $(l, h)$ and modality $X \in \{K, V\}$ (`restrict_23=False`). To prevent high-norm attention-sink tokens ($t < S_{\text{sink}}$) from dominating the head-level choice, we exclude sinks and normalize per-token pairwise distances by total cross-loop spread $\tilde{d}^X_{l,h,t}(r, j) = d^X_{l,h,t}(r,j) / \max(\sum_{u<v} d^X_{l,h,t}(u,v), \varepsilon)$ and token weights $\tilde{w}^X$:
$$a^X_{l,h} = \arg\min_{a \in \{0,\dots,R-1\}} \sum_{t = S_{\text{sink}}}^{N-1} \sum_{r \neq a} \tilde{w}^X_{l,h,t,r}\, \tilde{d}^X_{l,h,t}(r, a).$$
This single rule adapts zero-shot across architectures—naturally placing anchors on early/late loops on 4-loop Ouro while automatically concentrating slots on late recurrent loops on 32-loop Huginn (verified in `results/ablations/HUGINN_PER_LOOP_ALLOCATION.json`).

---

## 4.3 Unified Zero-Branch Joint Eviction & Cross-Loop Budget Allocation (`SP_G10_C64`)

A key challenge in KV compression is that **short dense reasoning** (GSM8K, MATH-500, MBPP+) requires retaining ~95–100% of tokens and compressing along the loop axis, whereas **long-context retrieval** (16K–64K RULER, LongBench) requires evicting irrelevant haystack distractors so critical needle tokens retain multiple exact Key loops. PrismKV solves both in **one continuous, zero-branch optimization**:

### 1. Memory-Bounded Chunked Observation Telemetry ($O(N)$ VRAM)
During prefill, we observe attention over the trailing observation window $W_{\text{obs}} = \min(512, N)$ queries ($q \in [N - W_{\text{obs}}, N)$) in chunks of $C_Q = 128$ queries ($<128\text{ MB}$ transient VRAM even at $N=64\text{K}$). Queries receive a continuous exponential recency weight:
$$\omega^{\text{raw}}_q = 2^{-(N - 1 - q) / \tau_{\text{obs}}} + \beta_{\text{bg}}, \qquad \omega_q = \frac{\omega^{\text{raw}}_q}{\frac{1}{W_{\text{obs}}} \sum_{q'} \omega^{\text{raw}}_{q'}}, \qquad \omega^{\text{pk}}_q = \left(\frac{\omega^{\text{raw}}_q}{\max_{q'} \omega^{\text{raw}}_{q'}}\right)^{p_{\text{pk}}},$$
with frozen $\tau_{\text{obs}} = 64.0, \beta_{\text{bg}} = 0.15, p_{\text{pk}} = 0.50$. Unit-mean normalization ($\sum_q \omega_q = W_{\text{obs}}$) maintains exact 1:1 weight parity between prefill observation and subsequent streaming decode steps. From causal attention probabilities $\alpha_{l,r,h,q,t}$, we accumulate three sufficient statistics per $(l, r, h, t)$:
$$\bar{\alpha}_{l,r,h,t} = \frac{1}{W_{\text{obs}}} \sum_q \omega_q \alpha_{l,r,h,q,t}, \qquad \overline{\alpha^2}_{l,r,h,t} = \frac{1}{W_{\text{obs}}} \sum_q \omega_q \alpha_{l,r,h,q,t}^2, \qquad \text{pk}^{\text{raw}}_{l,r,h,t} = \max_q (\omega^{\text{pk}}_q \alpha_{l,r,h,q,t}).$$
To preserve multi-token entities/needles (e.g., UUIDs, numbers), we apply 1D local max-pooling (`kernel_size=15`, zeroing sinks beforehand) to $\text{pk}^{\text{raw}}$ to obtain $\text{pk}_{l,r,h,t}$. The loop importance weight used in $E_K, E_V$ is:
$$w^K_{l,h,t,r} = w^V_{l,h,t,r} = \bar{\alpha}_{l,r,h,t} + \beta_{\text{pk}} \frac{\text{pk}_{l,r,h,t}}{\max(\sum_{t'} \text{pk}_{l,r,h,t'}, \varepsilon)}, \qquad \beta_{\text{pk}} = 0.15.$$

### 2. Support-Normalized Quadratic Eviction Energy (`SP_G10_C64`)
Evicting token $t$ in head $(l,h)$ removes its contribution across all $R$ loops. Using the exact second-order output energy plus a **support-normalized peak term**:
$$E_{\text{evict}}(l, h, t) = c_2 \sum_{r=0}^{R-1} \overline{\alpha^2}_{l,r,h,t} + c_{\text{pk}} \sum_{r=0}^{R-1} \frac{\text{pk}_{l,r,h,t}^2}{\max\left(\sum_{t'=0}^{N-1} \text{pk}_{l,r,h,t'},\; 1\right)^{\gamma}},$$
with frozen $c_2 = 2.0, c_{\text{pk}} = 64.0, \gamma = 1.0$.
- **Why Support Normalization ($\gamma = 1$) works with zero length branches**: On sparse retrieval heads (a few needle tokens with high peak), the support sum $S = \sum_{t'} \text{pk}_{t'} \approx 1\text{--}5$ is small, giving needles massive eviction protection; on dense local/haystack heads, $S \propto N$ grows linearly with sequence length, automatically down-weighting haystack distractors by $100\times\text{--}300\times$ as $N$ grows from $512 \to 64\text{K}$ without any `if N >= 1024` branch!

### 3. Joint Live Frontier & Harmonic Soft-Min Eviction Ceiling (`evict_additive=3`)
For each $(l, h, t)$, we first compute the minimum distortion for every live slot budget $s \in \{2,\dots,2R\}$:
$$E_{\text{live}}(s) = \min_{\substack{k_K + k_V = s \\ k_K, k_V \in \{1,\dots,R\}}} \left( \min_{|m^K|=k_K} E_K(m^K) + \min_{|m^V|=k_V} E_V(m^V) \right).$$
For any evictable token ($t \notin \text{sink} \cup \text{recent}$), naively adding $E(0) = E_{\text{live}}(2) + E_{\text{evict}}$ fails because a dead haystack token with $E_{\text{evict}} \approx 0$ but large cross-loop drift $E_{\text{live}}(2)$ would look artificially expensive to evict! PrismKV eliminates this pathology via the **Harmonic Soft-Min Ceiling**:
$$E(0) = E_{\text{evict}}, \qquad E_{\text{eff}}(s) = \frac{E_{\text{evict}} \cdot E_{\text{live}}(s)}{E_{\text{evict}} + E_{\text{live}}(s)} \quad \forall\, s \in \{2,\dots,2R\}.$$
**Properties**:
1. Strictly bounded above by $E_{\text{evict}}$: a dead token ($E_{\text{evict}} \to 0$) has $E_{\text{eff}}(s) \le E_{\text{evict}} \to 0$, so its marginal gain to stay alive is strictly bounded by $E_{\text{evict}}/2 \to 0$.
2. Strictly monotone ($E(0) > E_{\text{eff}}(2) \ge \dots \ge E_{\text{eff}}(2R) = 0$) and preserves $E_{\text{eff}}(s) \approx E_{\text{live}}(s)$ whenever $E_{\text{evict}} \gg E_{\text{live}}(s)$ (critical tokens).

### 4. Global Lower Convex Hull & Exact Lagrange Dual Solver
For each group $g = (l, h, t) \in [LHN]$, we take the **lower convex hull** of its discrete rate-distortion points $\{(s, E_{\text{eff}}(s))\}$, yielding at most $2R$ segments with strictly decreasing positive marginal-gain slopes $\sigma_{g,1} > \sigma_{g,2} > \dots > \sigma_{g,K_g} > 0$, where $\sigma_{g,k} = \frac{E(s_{k-1}) - E(s_k)}{s_k - s_{k-1}}$.

Minimizing $\sum_g E_g(s_g)$ subject to $\sum_g s_g \le B_{\text{tot}}$ reduces to finding a single global dual slope $\lambda^* \ge 0$ such that selecting all hull segments with $\sigma_{g,k} > \lambda^*$ meets the exact global budget $B_{\text{tot}}$ (with deterministic tie-breaking at $\sigma = \lambda^*$).
- **CPU OpenMP (`a2kv_v4_k0_ops.cpp`)**: 40-iteration global bisection over $\lambda \in [0, \sigma_{\max}]$.
- **Pure-GPU 4-Pass IEEE-754 ULP-Exact Radix Dual (`prismkv_gpu_solver.cu`)**: converts non-negative IEEE-754 `float32` slopes to order-preserving `uint32` keys and performs 4 passes of 256-bin shared-memory radix counting (bytes 3 $\to$ 0), finding the exact 32-bit float threshold $\lambda^*$ in **4 global passes** (`8.97 ms` for $12.3\text{M}$ groups at 32K, **99.9998%–100.0000%** exact mask parity vs. CPU!).

---

## 4.4 System Co-Design: Flat BF16 Pool, Dual Indirection, Online Compaction & CUDA Graphs

Because PrismKV makes irregular decisions per `(layer, head, token, K/V)`, naive per-loop dense buffers cannot reclaim memory. PrismKV introduces four co-designed systems components:

1. **Flat Contiguous BF16 Vector Pool + Lightweight `int32` Dual-Indirection Routing**:
   - All surviving BF16 Key and Value vectors across all layers, heads, loops, and tokens are packed into a single contiguous tensor `KV_slab [MAX_VECS, D]` (BF16) managed by an $O(1)$ free-slot stack (`FreeSlotPool`).
   - Two lightweight routing tables `route_k, route_v [L, R, B, H, MAX_LEN]` (`int32`) map each logical `(l, r, b, h, pos)` slot directly to its physical vector index in `KV_slab`. Cross-loop reuse is **zero-copy** (multiple loops share the exact same `int32` slot ID!).
   - Metadata overhead is minimal: `int32` routes take only `4 bytes` per logical vector vs. `256 bytes` per BF16 vector (`1.56%` of uncompressed KV), with **zero** runtime dequantization or scale-factor unpacking.

2. **5-Kernel Pure-GPU Compression Pipeline (`prismkv_gpu_solver.cu`)**:
   - Eliminates PCIe D2H/H2D round-trips and CPU solver stalls:
     1. Fused chunked Flash-Prefill + observation telemetry (`obs_window=512`),
     2. Single-pass 128-bit `uint4` 6-pair `d6` & head-norm kernel (`2.7 ms @ 4K`, `18.9 ms @ 32K`),
     3. Fused weights, `SP_G10_C64` eviction energy & sink-proof anchor reduction (`1.5 ms @ 4K`, `11.0 ms @ 32K`),
     4. 4-pass IEEE-754 Radix global convex-hull dual solver (`1.3 ms @ 4K`, `9.0 ms @ 32K`),
     5. Prefix-sum slot assignment + fused On-Manifold K / Voronoi Centroid V scatter directly into `KV_slab` and `route_k/route_v` (`2.4 ms @ 4K`, `14.2 ms @ 32K`).
   - Total post-prefill compression latency is only **`7.96 ms` @ 4K**, **`28.31 ms` @ 16K**, and **`53.05 ms` @ 32K** (**`57×–82.7×` faster** than CPU OpenMP; end-to-end TTFT overhead is only **`0.0%–8.1%`** of Full KV prefill!).

3. **Native `sm_80` Dual-Indirection BF16 Split-K Flash-Decoding + Full-Step CUDA Graph (`a2kv_head_cuda.cu`)**:
   - Custom CUDA kernel reads `route_k[pos]` and `route_v[pos]` on the fly and fetches 128-bit vectorized BF16 rows from `KV_slab` using A100-tuned wave-balanced Split-K (`recommend_bf16_splits(B, max_len)`).
   - Optionally writes exact per-step online softmax probabilities (`peak_acc` and `step_mass_delta`) inside the same decode pass (`graph_stat`) with near-zero extra bandwidth.
   - The entire $R$-loop $\times$ $L$-layer forward pass (embedding $\to$ RoPE $\to$ append $\to$ routed Flash-Decoding $\to$ SwiGLU MLP $\to$ RMSNorm $\to$ LM head) is captured in two static CUDA Graphs (`graph_stat` and `graph_nostat`), eliminating Python/CUDA launch overhead.

4. **Periodic Online Streaming Decode Compaction (`compress_interval = 32`)**:
   - New decode tokens are appended directly into free `KV_slab` slots at full $2R$ precision for up to 32 steps.
   - Every 32 decode steps, PrismKV folds accumulated decode attention statistics into $(\text{cov}, \text{cov2}, \text{pk})$, re-runs the exact global dual solver over all active tokens, recycles freed vector slots into `FreeSlotPool`, and compacts per-head live route arrays (`live_len_attn`) in-place so decode stays strictly within the target KV budget even on long CoT chains (`>2,000` generated tokens).

---

## 4.5 Frozen Production Hyperparameters (Single Zero-Branch Config Across All Models & Tasks)

| Parameter | Symbol | Frozen Value | Role |
| :--- | :---: | :---: | :--- |
| Key operator | `k_centroid` | `False` (`Exact-K`) | Strictly on-manifold medoid routing for pre-softmax Keys |
| Value operator | `v_centroid` | `True` (`Centroid-V`) | Huygens–Steiner Voronoi attention-weighted centroids for Values |
| Anchor search space | `restrict_23` | `False` | Unrestricted independent $a^K_{l,h}, a^V_{l,h} \in \{0,\dots,R-1\}$ |
| Key sensitivity scale | $\kappa_K$ (`k_scale`) | `3.5` | Relative Key vs. Value head-norm distortion scaling |
| Eviction quadratic mass | $c_2$ (`evict_c2`) | `2.0` | Second-order output energy weight on $\mathbb{E}_q[\alpha^2]$ |
| Eviction support-norm peak | $c_{\text{pk}}, \gamma$ | `64.0`, `1.0` | `SP_G10_C64` support-normalized quadratic peak protection |
| Eviction ceiling mode | `evict_additive` | `3` | Harmonic Soft-Min ceiling $E_{\text{eff}}(s) = \frac{E_{\text{evict}} E_{\text{live}}(s)}{E_{\text{evict}} + E_{\text{live}}(s)}$ |
| Loop peak weight & pool | $\beta_{\text{pk}}, k_{\text{pool}}$ | `0.15`, `15` | Peak blend into loop weights & local span max-pooling width |
| Observation window | $W_{\text{obs}}, \tau_{\text{obs}}, \beta_{\text{bg}}, p_{\text{pk}}$ | `512`, `64.0`, `0.15`, `0.50` | Chunked ($C_Q{=}128$) unit-mean exponential recency kernel |
| Protected tokens | $S_{\text{sink}}, W_{\text{rec}}$ | `4`, $\max(16, \lceil 0.05 N \rceil)$ | Always-live attention sinks & local sliding window |
| Decode compaction period | $\Delta_{\text{flush}}$ | `32` tokens | Online re-compression & free-slot recycling interval |
| Precision | — | **Pure BF16** | Zero quantization, zero offline calibration, zero training |

---

## 4.6 Ready-to-Use LaTeX Pseudocode (Algorithm 1)

```latex
\begin{algorithm}[t]
\caption{PrismKV: Unified K--V Decoupled Cross-Loop Sharing and Token Pruning}
\label{alg:prismkv}
\begin{algorithmic}[1]
\Require Post-RoPE KV tensors $\{(\mathbf{K}^{(r)}_l, \mathbf{V}^{(r)}_l)\}_{l,r}$, observation stats $(\bar{\alpha}, \overline{\alpha^2}, \mathrm{pk})$, budget ratio $\rho$.
\State Compute total vector budget $B_{\mathrm{tot}} \gets \lfloor \rho \cdot 2 L R H N \rfloor$ and pairwise squared distances $d^K, d^V$.
\State \textbf{// 1. Online Sink-Proof Independent Anchor Selection}
\ForAll{layers $l \in [L]$, heads $h \in [H]$, modalities $X \in \{K, V\}$ \textbf{in parallel}}
    \State Select $a^X_{l,h} \gets \arg\min_{a \in [R]} \sum_{t \ge S_{\mathrm{sink}}} \sum_{r \ne a} \tilde{w}^X_{l,h,t,r}\, \tilde{d}^X_{l,h,t}(r, a)$.
\EndFor
\State \textbf{// 2. Per-Token Asymmetric Frontier \& Lower Convex Hull}
\ForAll{groups $g = (l, h, t) \in [L] \times [H] \times [N]$ \textbf{in parallel}}
    \State Evaluate on-manifold Key errors $E_K(k_K)$ ($k_K \in [R]$) and Huygens--Steiner Voronoi Value errors $E_V(k_V)$ ($k_V \in [R]$).
    \State Compute joint live frontier $E_{\mathrm{live}}(s) \gets \min_{k_K+k_V=s}(E_K(k_K) + E_V(k_V))$ for $s \in \{2,\dots,2R\}$.
    \If{$t$ is evictable (not in sink or recent window)}
        \State Compute support-normalized eviction energy $E_{\mathrm{evict}}(g)$ and apply Harmonic Soft-Min ceiling:
        \State $E(0) \gets E_{\mathrm{evict}}(g)$, \quad $E_{\mathrm{eff}}(s) \gets \frac{E_{\mathrm{evict}}(g)\, E_{\mathrm{live}}(s)}{E_{\mathrm{evict}}(g) + E_{\mathrm{live}}(s)}$ for $s \ge 2$.
    \EndIf
    \State Build lower convex hull $\mathcal{H}_g$ with decreasing marginal-gain slopes $\{\sigma_{g,k}\}$.
\EndFor
\State \textbf{// 3. Global Dual Water-Filling (4-Pass IEEE-754 Radix on GPU)}
\State Solve global threshold $\lambda^*$ so $\sum_g s_g(\lambda^*) = B_{\mathrm{tot}}$ and obtain optimal masks $(m^K_g, m^V_g)$.
\State \textbf{// 4. Flat BF16 Vector Pool Materialization \& Dual-Indirection Routing}
\State Pack exact retained Keys $\mathbf{k}^{(j)}$ ($j \in m^K_g$) and Voronoi centroids $\bar{\mathbf{v}}_j$ ($j \in m^V_g$) into contiguous BF16 \texttt{KV\_slab}; write zero-copy \texttt{int32} tables \texttt{route\_k}, \texttt{route\_v}.
\end{algorithmic}
\end{algorithm}
```
