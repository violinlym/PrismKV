# 50%核心非均匀版本分配：完整32题×4结果

| 方法 | GSM8K | MATH500 | MBPP+ | HumanEval | 总正确 /128 |
|---|---:|---:|---:|---:|---:|
| full | 24 | 25 | 15 | 4 | 68 |
| fts_exact | 23 | 24 | 15 | 4 | 66 |
| native_set50 | 22 | 7 | 16 | 4 | 49 |

未达标：native_set50为49/128，FTS66/128。主要退化在MATH500。不能将其描述为非均匀分配有效。
原生BF16 KV；无低秩codec、无量化、无近期窗口。候选目录计费后最大缓存比例0.5；FTS因原始奇数长度例外实际略高于0.5。128题通过独立字节审计，配置哈希不变。
FTS和Full生成及评分复用相同冻结清单。GSM为flexible numeric diagnostic；MATH为normalized boxed equivalence；代码使用EvalPlus0.3.1 HumanEval base及MBPP plus。
当前集合分配允许首轮版本被替代；此选择在跨loop误差传播上的影响尚未单独隔离，不能仅凭本次总分断言因果。
低成本采样上界粗筛尚未接入此原生集合实现，当前精算所有候选。没有性能优势或硬件新颖性结论。
