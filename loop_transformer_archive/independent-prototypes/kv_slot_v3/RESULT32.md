# 每数据集32题完整结果

| 方法 | GSM8K | MATH500 | MBPP+ | HumanEval | 总正确数 /128 |
|---|---:|---:|---:|---:|---:|
| full | 24 | 25 | 15 | 4 | 68 |
| fts_exact | 23 | 24 | 15 | 4 | 66 |
| trained_codec128 | 11 | 7 | 11 | 2 | 31 |
| exact_axis_trained_slots96 | 21 | 19 | 15 | 1 | 56 |
| window4_axis_trained_slots96 | 22 | 20 | 14 | 3 | 59 |

目标未达到：近期保护候选59/128，FTS66/128；比不带近期保护版本56/128增加3题。
128题预算审计全部通过，最大驻留缓存比例0.24999996688，包含历史基础码、残差、近期原生KV、目录及固定头部。共享codec参数另计；不代表峰值VRAM或性能优势。
Full、FTS、均匀codec与旧候选生成及评分复用完全相同的v2清单；仅新候选重新生成及评分。GSM为flexible numeric diagnostic，MATH为normalized boxed equivalence，HumanEval base与MBPP plus使用EvalPlus0.3.1。
窗口规则在评测前冻结；不因逐题答案变化。近期保护本身不是新颖性主张，见DESIGN.md。
