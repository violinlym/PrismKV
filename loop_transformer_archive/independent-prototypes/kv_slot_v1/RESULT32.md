# 独立 K/V slot 原型：每数据集32题

| 方法 | GSM8K | MATH500 | MBPP+ | HumanEval | 总正确数 /128 |
|---|---:|---:|---:|---:|---:|
| full | 24 | 25 | 15 | 4 | 68 |
| fts_exact | 23 | 24 | 15 | 4 | 66 |
| trained_codec128 | 10 | 2 | 10 | 0 | 22 |
| exact_axis_trained_slots96 | 19 | 7 | 8 | 0 | 34 |

Complete: True
FTS约50%常驻容量；均匀codec及独立slot候选≤25%。共享codec参数额外报告，不包含在随上下文增长的KV容量中。
这是BF16低秩基础码＋独立K/V残差slot；不是hidden-state backing，也不是全向量原生版本slot。
完整设计与局限见DESIGN.md；未证明速度提升，当前参考实现会重建历史KV。

结论：目标未达成。独立slot候选34/128，比均匀codec多12题，但显著低于FTS的66/128和Full的68/128；不扩大该配置。下一步仅检查基础codec的跨任务校准覆盖，不再扫描分配阈值。
