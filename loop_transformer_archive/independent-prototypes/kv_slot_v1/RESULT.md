# 每数据集 32 题固定配置评估

| 方法 | 数据集 | 正确 | 已评分 / 计划 | 最大常驻缓存比例 |
|---|---|---:|---:|---:|
| axis_trained_slots64 | gsm8k | 1 | 3 / 32 | 0.250000 |
| axis_trained_slots96 | gsm8k | 6 | 8 / 32 | 0.250000 |
| axis_trained_slots96 | math500 | 1 | 1 / 32 | 0.250000 |
| axis_trained_slots96 | mbpp_plus | 0 | 0 / 32 | 0.250000 |
| codec128 | gsm8k | 1 | 4 / 32 | 0.250000 |
| exact_axis_trained_slots96 | gsm8k | 19 | 32 / 32 | 0.250000 |
| exact_axis_trained_slots96 | humaneval | 0 | 32 / 32 | 0.250000 |
| exact_axis_trained_slots96 | math500 | 7 | 32 / 32 | 0.250000 |
| exact_axis_trained_slots96 | mbpp_plus | 8 | 32 / 32 | 0.250000 |
| fts_exact | gsm8k | 23 | 32 / 32 | 0.501466 |
| fts_exact | humaneval | 4 | 32 / 32 | 0.503226 |
| fts_exact | math500 | 24 | 32 / 32 | 0.501845 |
| fts_exact | mbpp_plus | 15 | 32 / 32 | 0.505155 |
| full | gsm8k | 24 | 32 / 32 | 1.000000 |
| full | humaneval | 4 | 32 / 32 | 1.000000 |
| full | math500 | 25 | 32 / 32 | 1.000000 |
| full | mbpp_plus | 15 | 32 / 32 | 1.000000 |
| slots96 | gsm8k | 2 | 4 / 32 | 0.250000 |
| trained_codec128 | gsm8k | 10 | 32 / 32 | 0.250000 |
| trained_codec128 | humaneval | 0 | 32 / 32 | 0.250000 |
| trained_codec128 | math500 | 2 | 32 / 32 | 0.250000 |
| trained_codec128 | mbpp_plus | 10 | 32 / 32 | 0.250000 |
| trained_slots96 | gsm8k | 2 | 4 / 32 | 0.250000 |

原生 FTS 约 50% 缓存；codec128 是 25% 的同预算均匀 codec 对照。常驻缓存比例不是峰值显存。
GSM 使用此前的 flexible numeric diagnostic，MATH 使用 normalized boxed equivalence，代码使用 EvalPlus 0.3.1（HumanEval base / MBPP plus）。
MBPP 按官方函数反序列化测试输入；代码分数重新计算，不复用旧评分。
新增样本分数、逐题结果及未完成计数见 results/comparison.json；所有数据集和方法全部评分后 STATUS.json 才标记 complete。
