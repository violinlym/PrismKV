# 每数据集 64 题固定配置评估

| 方法 | 数据集 | 正确 | 已评分 / 计划 | 最大常驻缓存比例 |
|---|---|---:|---:|---:|
| fts_exact | gsm8k | 49 | 64 / 64 | 0.501466 |
| fts_exact | humaneval | 12 | 64 / 64 | 0.503650 |
| fts_exact | math500 | 40 | 64 / 64 | 0.501845 |
| fts_exact | mbpp_plus | 31 | 64 / 64 | 0.506849 |
| full | gsm8k | 51 | 64 / 64 | 1.000000 |
| full | humaneval | 10 | 64 / 64 | 1.000000 |
| full | math500 | 40 | 64 / 64 | 1.000000 |
| full | mbpp_plus | 31 | 64 / 64 | 1.000000 |
| marginal_gain50 | gsm8k | 49 | 64 / 64 | 0.500000 |
| marginal_gain50 | humaneval | 14 | 64 / 64 | 0.500000 |
| marginal_gain50 | math500 | 35 | 64 / 64 | 0.500000 |
| marginal_gain50 | mbpp_plus | 32 | 64 / 64 | 0.500000 |

原生 FTS 约 50% 缓存；本候选使用原生BF16，传播权重也计入缓存元数据。常驻缓存比例不是峰值显存。
GSM 使用此前的 flexible numeric diagnostic，MATH 使用 normalized boxed equivalence，代码使用 EvalPlus 0.3.1（HumanEval base / MBPP plus）。
MBPP 按官方函数反序列化测试输入；基线评分经校验复用，候选评分补齐。
新增样本分数、逐题结果及未完成计数见 results/comparison.json；所有数据集和方法全部评分后 STATUS.json 才标记 complete。
