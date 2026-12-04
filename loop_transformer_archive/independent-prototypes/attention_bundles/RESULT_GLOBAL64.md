> 数学评分更正：本文件下方保留旧口径历史记录。统一复核后的最新分数见 ../math_scoring_audit/RESULT.md；Full/FTS基线均137/256（MATH45/64）。

# 全局attention组合分配：64题/数据集

| 方法 | GSM8K | MATH500 | MBPP+ | HumanEval | 总正确/256 |
|---|---:|---:|---:|---:|---:|
| Full KV |51|40|31|10|132|
| 原始FTS |49|40|31|12|132|
| 全局attention组合分配 |46|39|32|10|127|

结论：127/256（49.61%），低于FTS的132/256（51.56%），差5题，未达到50%压缩下超过FTS的目标。与首轮保护候选111/256相比有所恢复，但不构成胜过FTS的证据。MBPP+多对1题，其余数据集均未超过FTS；不宣称统计显著性。

低attention组保留第4轮，高attention组保留第1、2、4轮，第3轮使用第4轮。跨层全局按累计attention分配，高低组在K/V和head之间绑定，未证明独立K/V贡献。所有token可访问，原生BF16，不使用量化、hidden-state backing或近期保护。已丢弃版本不会恢复；历史高分组可被降级。

256份来源与容量审计通过；payload加bool目录和float32累计分数最大为Full的49.9999823%。原始FTS含奇数长度特例，最大约50.685%，不是严格同字节基线。这里报告常驻缓存，不是峰值显存或硬件加速。

四数据集使用相同冻结64题清单；Full/FTS基线复用经校验结果。评分为GSM flexible numeric diagnostic、MATH normalized boxed equivalence、EvalPlus 0.3.1的MBPP plus/HumanEval base。属于开发集比较。

层内分配现已完成，总分119/256，完整对照见RESULT64.md。原始输出在results/slots_pilot，评分在results/code_scores，逐题汇总在results/comparison.json，容量审计在results/budget_audit.json。
