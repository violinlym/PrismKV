# Ouro KV Cache 压缩实验交接：从准确率到 GPU 加速

更新于 2026-11-25。交接对象为接手 NVIDIA GPU 实现的 Antigravity。以下路径均相对此文档。

## 当前结论

Anchor Route 已完成准确率原型。Ouro-1.4B 固定执行 4 个 loop × 24 个物理层，KV 为原生 BF16。在 GSM8K、MATH500 全量测试上，50% 压缩原型保留每层 100% token 的可访问性，均优于同压缩率的 H2O、SnapKV-D、R-KV 和 TriAttention。团队对 75% 压缩档的已有实验判断是，按重要性保留并路由原始版本优于三种单版本共享基线（复用第一轮、复用最后一轮、四轮取平均）。本次交接尚未定位这三组基线可核验的同协议逐题结果；论文定稿前需补齐原始文件、样本数和分数。

下一阶段的交付是测出并改善 **Anchor Route 本身的端到端延迟和吞吐**。目前已有单请求微基准显示精度原型慢于 Full KV；常驻 KV 缩小 2× 或 4× 不能直接折算成加速比。

## 精度基线与预算口径

压缩率按当前序列长度下的 BF16 Full KV payload 计算，50% 和 75% 压缩对应分别保留 50% 和 25%。目录、mask、临时张量与整卡峰值显存另报。下表为正确题数，GSM8K 共 1,319 题，MATH500 共 500 题。四个剪枝基线使用 bound 模式，本次从全量生成文本按统一评分器重新统计。SnapKV-D 使用更新版设置。

| 方法 | 压缩率 | GSM8K | MATH500 |
|---|---:|---:|---:|
| Full KV | 0% | 1,058 | 363 |
| FTS | 50% | 968 | 349 |
| **Anchor Route，100% 上下文，严格 payload** | **50%** | **1,019** | **364** |
| H2O | 50% | 837 | 208 |
| SnapKV-D | 50% | 634 | 110 |
| R-KV | 50% | 706 | 325 |
| TriAttention | 50% | 710 | 290 |
| **Adaptive Anchor Route** | **75%** | **848**（τ=0.95） | **262**（τ=0.97） |

50% 严格 payload 版本在 MBPP+ 得到 214/378。75% 的上述配置在两个数学任务上仍落后于 50% FTS。FTS 保留第一和第四轮并共享，属于双版本方案。另有 WikiText-2 蒸馏的 LLA 4×，GSM8K 为 1,010/1,319，MATH500 为 345/500；其精度解码展开 K/V，不能据此做等常驻显存速度对比。

- [严格 50% 原型与精度报告](ouro_attention_pruning_40_source/experiments/anchor_route50_payload_full/REPORT.json)
- [75% GSM8K 配置](ouro_attention_pruning_40_source/experiments/adaptive_a1_tau95_gsm8k/)；[75% MATH500 配置](ouro_attention_pruning_40_source/experiments/adaptive_a1_tau97_math500/)
- [统一评分器](ouro_attention_pruning_40_source/experiments/adaptive_a1_tau90_full/score_full.py)；[剪枝基线原始输出](independent-prototypes/motivation_pruning_40_50/results/full/)；[更新版 SnapKV-D 输出](independent-prototypes/motivation_snapkv_d_80bb33d/results/full/)

## 优化时要保留的算法行为

1. **A1 决定可访问性。** 每个保留 token 以第四轮 K/V 为 root。50% 主基线保留全部 root；75% Adaptive 根据历史 attention peak 排序，用历史 attention mass 决定分层覆盖，并保护近期窗口。测试时明确选用的配置、阈值和预算。
2. **A2 决定额外版本。** 根据跨 loop 替换代价和访问权重，用边际收益分配额外 slot。K 和 V 独立选择，同一个 token 的 K/V 可能路由到不同 loop。优化后需沿用既有打分、选择与更新规则。
3. **A3 决定实际读取地址。** 对每个逻辑 loop 读取右侧最近保留的物理版本；被淘汰的 token 在 softmax 前屏蔽，保留原始位置与 RoPE 语义。Prefill 和逐步 decode 均审计实际 payload；已淘汰的 root 和版本不得恢复。

## 已测性能与可能的瓶颈

已有独立实验用 A100-SXM4-40GB、batch=1、每个数据集三个真实 prompt、固定 16 步 decode、相同 eager attention 计时。该实验用的是**逐请求匹配 FlashLoop 端点预算的 Adaptive 变体**；严格 50% 与 75% 两档仍需要各自的性能基线。

| 输入来源 | Full KV decode | Adaptive decode | Full KV / Adaptive 端到端耗时比 |
|---|---:|---:|---:|
| GSM8K | 11.76 token/s | 5.07 token/s | 0.44× |
| MATH500 | 11.71 token/s | 5.23 token/s | 0.45× |

从代码看，当前路径会根据 K/V 路由分别 gather，展开历史张量后调用 eager attention，同时每个 decode 步更新统计、目录和版本池。各项开销占比仍需 profiler 量化。[计时脚本](ouro_attention_pruning_40_source/experiments/adaptive_a1_flashloop_per_request/bench_latency.py) · [原始数据](ouro_attention_pruning_40_source/experiments/adaptive_a1_flashloop_per_request/latency_bs1.csv)

## 给 Antigravity 的第一轮任务

1. **先复现严格 50% 档，再覆盖 75%。** 从上述具体配置新建独立性能实验目录。固定同一组输入 token、生成步数、精度和硬件；先记录 Full KV 与原型，再比较优化版。分别测 prefill 含缓存构建时间、decode 每步延迟及输出 token/s、端到端耗时。明确标注 attention 后端，并加入可用的优化 Full KV 后端作为部署参考。
2. **定位再改 kernel。** 用 profiler 拆分路由地址计算、K/V gather 或展开、attention、A2 更新与缓存搬移。优先验证直接从压缩池按 K/V 独立路由完成 attention 的可行性；同时测试目录维护能否批处理。记录优化前后显存读写量、kernel 时间和临时内存。
3. **分清延迟与容量收益。** 一组固定 batch 和长度，比较同负载下的速度；另一组固定单卡显存上限，分别搜索可运行 batch，比较实际最大输出吞吐。覆盖短上下文以及 4K、16K 长度，报告常驻 payload、元数据、峰值显存和临时展开。八卡各跑一份模型的总吞吐与单卡算法加速比分开报告。
4. **交付正确性和可复现结果。** 在相同前缀上核对 root、K/V 版本、路由、mask、预算和 logits，记录 BF16 误差与下一 token 一致率；通过后再做任务精度回归。提交可运行命令、环境与 commit、原始计时 CSV、profiler 摘要和按场景列出的加速比。已有 Qwen TP/PP/DP 数据属于并行教学实验，不计入 Ouro 加速结果。

验收问题：**在保持对应 Anchor Route 配置的精度和 KV 预算时，什么上下文长度与 batch 下能超过 Full KV？收益来自单请求加速，还是同等显存可同时服务更多请求？**
