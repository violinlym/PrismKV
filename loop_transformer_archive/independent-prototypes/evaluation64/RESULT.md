# 64 题固定配置评估

每个数据集 16 题；原开发 4 题 + 新增 12 题。算法和校准参数冻结。

| 方法 | 数据集 | 全部 16 题 | 新增 12 题 | 最大常驻比例 |
|---|---|---:|---:|---:|
| conservative | gsm8k | 12/16 | 8/12 | 0.250000 |
| conservative | humaneval | 3/16 | 2/12 | 0.249999 |
| conservative | math500 | 12/16 | 9/12 | 0.250000 |
| conservative | mbpp_plus | 9/16 | 6/12 | 0.249997 |
| fts_exact | gsm8k | 11/16 | 7/12 | 0.501370 |
| fts_exact | humaneval | 2/16 | 1/12 | 0.502646 |
| fts_exact | math500 | 11/16 | 9/12 | 0.501845 |
| fts_exact | mbpp_plus | 9/16 | 6/12 | 0.505155 |
| full | gsm8k | 12/16 | 8/12 | 1.000000 |
| full | humaneval | 4/16 | 3/12 | 1.000000 |
| full | math500 | 11/16 | 9/12 | 1.000000 |
| full | mbpp_plus | 9/16 | 6/12 | 1.000000 |
| latent_fts | gsm8k | 11/16 | 7/12 | 0.250000 |
| latent_fts | humaneval | 2/16 | 1/12 | 0.250000 |
| latent_fts | math500 | 14/16 | 11/12 | 0.250000 |
| latent_fts | mbpp_plus | 9/16 | 6/12 | 0.250000 |

常驻比例不是峰值显存；FTS 使用原实现约 50% 的预算，latent_fts 才是 25% 的同预算对照。
评分规则见 SCORING.json：GSM numeric diagnostic；MATH normalized boxed；EvalPlus 0.3.1。
本实验不调参，也不把 16 题结果视为全量 benchmark 或统计意义上的近无损证明。

## 结果解释

Full KV、同预算固定版本与非均匀候选均为 36/64；原生 FTS 为 33/64。非均匀候选在 GSM/HumanEval 分别比固定版本多答对 1 题，但 MATH 少答对 2 题，MBPP 持平，不能宣称整体优于同预算强基线。

新增 48 题：Full 26/48、FTS 23/48、固定版本 25/48、非均匀候选 25/48。原先 16 题上的总分优势没有延续为对 Full 的优势。整体相近，但不是逐题等价或已证明的近无损。

全部缓存预算断言与冻结参数 hash 检查通过。已人工核对 MATH 所有被判错的 boxed 答案，未发现因等价代数表达式而误判的案例；其余评分局限仍按 SCORING.json 记录。
