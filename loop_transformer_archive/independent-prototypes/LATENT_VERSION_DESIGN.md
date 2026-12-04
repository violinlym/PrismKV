# MICRO 当前候选：保留上下文的非均匀表示版本分配

状态：研究原型；不是已验证的 MICRO 贡献。量化工作暂缓。

## 容量约束与表示

四轮 MHA、BF16 下，Full KV 每层每 token 为 4 × 2 × d × 2 bytes。
若所有 token 均各存一份完整原生 K 和 V，已经耗尽 25% 预算，无法再增加任何版本或元数据。因此，纯版本选择必须解决这一容量下界，不能只改变选择分数。

本原型保存 attention 输入的、经过 input layernorm 的 hidden state H，使用原模型的 K/V projection 与 RoPE 按需恢复 K/V。Ouro-1.4B 中 d_hidden=d_K=d_V=2048，一份 BF16 H 为 4096 bytes，只有一份 KV pair 的一半。因此在 25% 预算内可以存平均约两份 H。这不是量化：存储和模型均为 BF16。

**已有技术必须引用**：HCache（EuroSys 2025）已提出中间激活存储及 KV 恢复，不能把 hidden-state backing 自称为新贡献。https://arxiv.org/abs/2410.05004 。本工作的待验证贡献是跨 loop 的非均匀版本配置、K/V 路由及其执行方式。

仅适用于本模型的容量关系；GQA/MQA 中 hidden state 可能比 KV 更大，不可直接推广。

## 当前算法

1. 每层、每 token 必须保留最后一轮的 H，保证 token 在每轮 attention 中均可访问。
2. 从第一轮和最后一轮两份 H 的强基线开始。少量移除第一轮版本以支付元数据；前两层和 prefill 最近 20% token 的第一轮版本受保护。
3. 对每个候选跨轮替代，分别计算 K 和 V 的误差代理：
   - K：query 二阶矩加权的 key 差异，乘 attention mass 平方和 value 能量；
   - V：value 差异平方，乘 attention mass 平方。
   再乘逐层、K/V 分开的敏感性系数。系数来自四道开发题的 teacher-forced 干预，不使用题目 gold，但仍属于开发集调参。
4. 做预算不变的版本交换：增加一个中间轮 H，移除另一层/token 上代价较小的第一轮 H。增加收益须超过移除代价的 4 倍；最多交换层-token 数的 2%。这些是暂定启发式，不是理论保证。
5. 每个 K/V、head、目标 loop 独立选择可用 H 的投影来源，限制 source loop >= target loop。K/V 共用 H 存储，因此其存储容量并非完全独立，仅路由独立。
6. decode 每个新 token 完成四轮后进行同样的跨层选择，并追加紧凑数据和目录。目前不重新分配旧 token 的预算。

设 C(a,r,s) 为上述代价，a 包括层、token、K/V、head，S 为可用 H 版本集合。最小化的代理目标为 sum[a,r] min[s in S] C(a,r,s)，在每 token 至少一份 H 和全局真实字节预算下进行受限贪心交换。该代理未建模完整跨轮动态，必须用自由生成验证。

## 实际存储与执行

每层/token 的目录为 count:uint8 加 2×16 个 uint8 路由码，共 33 bytes；每个码用四个 2-bit 指针表示四轮来源。另计 192 bytes 校准系数。每一步都有 `data_bytes + metadata_bytes <= Full_KV_bytes / 4` 断言。重建后的完整历史 KV 不跨调用保留。

当前 Python/PyTorch 实现每层重投影全部保留 H，再按 K/V/head 路由 gather，仅用于精度验证。prefill 仍使用 Full KV，并有重建临时张量；**25% 是常驻缓存，不是峰值显存，也不代表加速**。全模型权重和固定运行时对象不计入 KV 压缩比例。

后续系统可按层、版本及投影输出块组织请求，合并共享 H 的读取，仅投影实际请求的 K/V head，再流式执行 attention。可变版本数量和不同路由创造真实的不规则请求；是否能抵消额外投影计算，需另做性能模型，尚无结论。不应为“fancy”提前引入 Hamming 近似：当前主要问题是误差代理与生成精度的一致性，而不是选择器吞吐。

## 证据与缺口

`latent_fts` 固定两份 H 基线的 16 题开发集：GSM 4/4、MATH 3/4、MBPP 3/4、HumanEval 1/4，常驻 KV 比例 25%。Full 为 4/4、2/4、3/4、1/4。现有原仓库 FTS 对照约为 50% 常驻容量，不是同预算对照。

无约束非均匀版本候选 GSM 3/4；保守交换候选 GSM 4/4。四题上的 K/V 路由差异仅约 0–0.01%，因此当前结果不足以证明 K/V 非对称分配的收益。不能把保留 token 可访问性直接等同于完整上下文表征无损。

16 题属于开发集，只能用于筛选，不能支持 near-lossless 的统计结论。扩展前必须冻结配置，使用独立题目，并比较同样 25% 预算的固定两份 H 强基线；只胜过原生单份 KV 并不能证明非均匀分配有效。代码任务使用 EvalPlus 0.3.1，与原仓库 scorer 版本不同。

实现：`conservative_latent_cache.py`、`latent_versions_cache.py`、`run_conservative_pilot.py`。
原始输出与评分：`results/conservative_pilot/`、`results/code_scores/`、`results/comparison.json`。

最终本轮 16 题：保守交换与 latent_fts 同分（4/4、3/4、3/4、1/4），原始输出与评分已冻结在 retained/conservative_latent_v1。未观察到其相对固定隐藏版本的精度优势。
