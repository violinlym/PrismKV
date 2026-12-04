# 每数据集 100 题固定配置评估

| 方法 | 数据集 | 正确 | 已评分 / 计划 | 最大常驻缓存比例 |
|---|---|---:|---:|---:|
| conservative | gsm8k | 77 | 100 / 100 | 0.250000 |
| conservative | humaneval | 20 | 100 / 100 | 0.250000 |
| conservative | math500 | 63 | 100 / 100 | 0.250000 |
| conservative | mbpp_plus | 49 | 100 / 100 | 0.250000 |
| fts_exact | gsm8k | 78 | 100 / 100 | 0.501466 |
| fts_exact | humaneval | 17 | 100 / 100 | 0.506173 |
| fts_exact | math500 | 64 | 100 / 100 | 0.501845 |
| fts_exact | mbpp_plus | 50 | 100 / 100 | 0.506849 |
| full | gsm8k | 82 | 100 / 100 | 1.000000 |
| full | humaneval | 15 | 100 / 100 | 1.000000 |
| full | math500 | 66 | 100 / 100 | 1.000000 |
| full | mbpp_plus | 51 | 100 / 100 | 1.000000 |
| latent_fts | gsm8k | 74 | 100 / 100 | 0.250000 |
| latent_fts | humaneval | 19 | 100 / 100 | 0.250000 |
| latent_fts | math500 | 62 | 100 / 100 | 0.250000 |
| latent_fts | mbpp_plus | 51 | 100 / 100 | 0.250000 |

原生 FTS 约 50% 缓存；latent_fts 是 25% 的同预算强基线。常驻缓存比例不是峰值显存。
GSM 使用此前的 flexible numeric diagnostic，MATH 使用 normalized boxed equivalence，代码使用 EvalPlus 0.3.1（HumanEval base / MBPP plus）。
MBPP 按官方函数反序列化测试输入；代码分数重新计算，不复用旧评分。
新增样本分数、逐题结果及未完成计数见 results/comparison.json；所有数据集和方法全部评分后 STATUS.json 才标记 complete。

## 汇总结论

四项各 100 题，总正确数：Full 214/400（53.50%）、FTS 209/400（52.25%）、固定隐藏版本 206/400（51.50%）、非均匀隐藏版本 209/400（52.25%）。

候选比同预算固定隐藏版本多 3 题，但比 Full 少 5 题，与约 50% 缓存预算的原生 FTS 总分相同。没有证明显著优于 FTS 或近无损。HumanEval 得分上升同时伴随其他任务下降，不应解释为普遍提升。

本轮仍是 K/V 共用 hidden-state 存储的历史候选，不是 K/V 独立 slot 分配算法；仅作为辅助基线保留，不用于证明新主线机制。
