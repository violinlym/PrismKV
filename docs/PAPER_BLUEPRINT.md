# PrismKV: Efficient Looped Transformers with K–V Decoupled Compression

> **全文一句话定位**：
> **PrismKV** 是首个面向循环 Transformer 的 **K–V 解耦、跨步共享与 Token 剪枝联合** 的纯 BF16 KV 压缩与服务框架（无需训练、无需逐模型离线 KL 校准、无需低比特量化）。

---

## 一、三个实测观察（§1–§2 Motivation）

1. **观察 1（核心驱动：跨循环步下的 K–V 本质不对称性）**
   - 现有循环 KV 压缩方法默认将每个循环步的 `(K, V)` 捆绑处理（同存同享、`1:1` 等预算）。但跨步合并时二者的数学性质截然相反：**Key 位于非线性的 `softmax(q·k)` 内积中**，跨步线性平均会改变向量方向并抹平注意力尖峰，因此**共享 Key 只能直接路由复用某一步的原始向量**；而 **Value 在注意力权重之后纯属线性加权求和**，将共享步的 Value 按各自注意力质量合并为加权均值向量，重构误差远小于单步复用。
   - 一旦用跨步加权平均合并 Value，Value 在循环步间就变得极易压缩，**跨步近似的主要误差来源随之转移到 Key 上**——在相同显存预算下，必须将 K 与 V 解耦，给 Key 保留比 Value 更多的独立循环步拷贝（$B_K > B_V$，单头最高近 `2:1`，4× 压缩下短推理 `85%–94%` 的额外步预算均分给 K）。

2. **观察 2（跨步共享与 Token 剪枝在任务上的互补性）**
   - 在数学与代码推理（`GSM8K / MATH-500 / MBPP+`）中，几乎每个历史 token 都会在后续推理步被反复读取，纯剪枝方法（`H2O / SnapKV / R-KV`）在 4× 压缩下崩至 `0.2%–24.6%`，此时应**保留 token、沿循环步轴做非对称共享**；
   - 在 `16K–32K` 长上下文检索中，`50%–80%` 的背景词在所有循环步上都几乎不被读取——如果不做剪枝（如静态跨步共享或 LoopKV *"evicts nothing"*），背景词占用的基础槽位会迫使少量关键答案词过度压缩而掉分，此时应**剪除无关背景 token，把省下的槽位留给关键 token 保留更多独立循环步**。

3. **观察 3（跨层/头与跨模型家族的敏感步异质性）**
   - 最优基准步与可共享程度随模型架构（4 步 `Ouro` 首步敏感 vs. 32 步 `Huginn` 末步敏感）、同一模型内的不同层/头、以及单条请求内的不同 token 剧烈变化；静态固定步规则在 4× 下全面失效（`2.5%–17.5%`），而逐模型离线跑 fp32 KL 校准（如 LoopKV）只能给出粗粒度的 `(层, 步)` 固定表，无法随输入 token 动态调整。

---

## 二、可直接放进论文 §1 末尾的 Contributions 原文（中英双语）

### 英文版（可直接进 LaTeX）

In summary, our main contributions are as follows:

- **Uncovering K–V asymmetry and share–prune complementarity in Looped Transformers.** We show that keys and values behave asymmetrically across loops: because softmax is nonlinear in keys whereas attention output is linear in values, shared keys must route to exact loop vectors while shared values can be merged via attention-weighted averaging—shifting the compression bottleneck to keys ($B_K > B_V$). Furthermore, we show that cross-loop sharing and token pruning fail on opposite workloads (long-context retrieval vs. dense reasoning) and vary sharply across heads and model families.
- **PrismKV: the first K–V decoupled, joint cross-loop sharing and token-pruning compression framework.** We propose **PrismKV**, a training-free, calibration-free structural KV compression method in pure BF16 that requires neither low-bit quantization nor offline per-model profiling. Given any memory budget, PrismKV selects per-head anchor loops online and jointly decides in a single pass whether each `(layer, head, token)` is evicted ($0$ vectors) or retained with $b_K$ exact key copies and $b_V$ merged value copies across loops.
- **Flat BF16 vector-pool routing engine with CUDA-graph execution.** Fine-grained per-head, per-token sharing and pruning produce irregular cache sizes across heads and loops. We pack all retained BF16 K and V vectors into one contiguous vector pool indexed by lightweight `int32` routing tables, enabling zero-copy cross-loop reuse, periodic in-place decode compaction, and full-step CUDA-graph replay without runtime dequantization overhead.
- **Broad accuracy and serving gains across five Looped Transformers.** Across `Ouro-1.4B`, `Ouro-2.6B`, `Ouro-1.4B-Thinking`, `Ouro-2.6B-Thinking`, and 32-loop `Huginn-3.5B`, PrismKV matches or surpasses full BF16 at $2\times$ compression (`+0.17` on Ouro-1.4B) and stays within `0.54` points at $4\times$ compression—beating prior token-pruning and loop-sharing baselines by `+33.8` to `+52.2` points. Under exact per-sample byte parity, pure-BF16 PrismKV outperforms 4-bit **FlashLoop** (`+0.92`) and offline-profiled INT4/INT2 **LoopKV-M** (`+0.29`), while substantially scaling resident batch concurrency and decode throughput at lossless long-context compression rates.

---

### 中文版

本文的主要贡献总结如下：

1. **揭示循环 Transformer 中的「K–V 跨步不对称性」与「共享–剪枝互补性」**：实测证明，Key 受非线性 Softmax 约束必须保原值路由复用，而 Value 具有线性可加性、可通过跨步注意力加权平均低损合并，从而将跨步压缩瓶颈转移至 Key 侧（最优分配满足 $B_K > B_V$）；同时指出纯跨步共享与纯 Token 剪枝分别在长文本检索与短链推理上失效，且敏感步分布随头与模型家族显著变化。
2. **提出 PrismKV——首个 K–V 解耦、跨步共享与 Token 剪枝联合的纯 BF16 KV 压缩框架**：无需训练、无需离线 KL 校准、无需低比特量化，在单次前向中在线选定各头独立基准步，并在给定显存预算下对每个 `(层, 头, token)` 单遍联合决定“整词剪枝（0 向量）”或“保留 $b_K$ 个原始 Key + $b_V$ 个加权合并 Value”，无分支统一适配短链推理与长上下文检索。
3. **构建扁平 BF16 向量池动态路由与 CUDA Graph 服务引擎**：将动态共享与剪枝后各头保留下来的非规则 K/V 向量统一收进单一连续 BF16 向量池，通过轻量 `int32` 路由表支持跨循环步零拷贝复用与每 32 步原地增量重压缩，免除在线反量化开销并支持整步 CUDA Graph 解码。
4. **在 5 个循环 Transformer 模型上的全面精度与吞吐验证**：在 `Ouro-1.4B/2.6B`、`Ouro-1.4B/2.6B-Thinking` 与 32 步 `Huginn-3.5B` 上，2× 压缩反超 Full BF16（`Ouro-1.4B` 均值 `+0.17`），4× 压缩仅差 `0.54` 分并领先现有剪枝与静态共享基线 `+33.8 ~ +52.2` 分；在逐样本等字节下优于 4-bit **FlashLoop**（`+0.92`）与离线校准 **LoopKV-M**（`+0.29`），并在长文本无损压缩率下显著提升单卡最大并发度与解码吞吐。

---

## 三、对齐三大机制的消融与对比实验矩阵

1. **消融表 1（验证 K–V 非对称性，对应观察 1）**：
   - **合并算子四宫格**：`(原值 K, 原值 V)` vs `(平均 K, 平均 V)` vs `(平均 K, 原值 V)` vs **`(原值 K, 加权平均 V) [PrismKV]`**（同时列出自动涌现的 `K:V` 预算比与得分）；
   - **对称锁死对比**：强制 $b_K = b_V$ vs **自由解耦 $(b_K, b_V)$ [PrismKV]**。
2. **消融表 2（验证联合跨步共享 + Token 剪枝 + 在线选锚，对应观察 2 & 3）**：
   - `Static Sharing`（First / Last / Averaged / FTS）$\rightarrow$ `+ Online Per-Head Anchor` $\rightarrow$ `Share-Only` vs `Prune-Only` vs `Two-Stage` vs **`Joint Sharing + Pruning [PrismKV]`**。
3. **消融表 3（系统引擎效率拆解，对应贡献 3）**：
   - 长文本实测无损压缩率下：`Full BF16` $\rightarrow$ `+ 扁平向量池路由` $\rightarrow$ `+ 整步 CUDA Graph` $\rightarrow$ `+ 解码期在线重压缩` 的单步延迟、最大并发 `B_max` 与峰值吞吐 `tok/s`。
