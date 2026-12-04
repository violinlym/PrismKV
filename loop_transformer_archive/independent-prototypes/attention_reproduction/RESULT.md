# attention-only流式版本分配复现诊断

从当前upstream快照定位StreamingCache(method='attention')，原始cache.py和streaming_cache.py逐字节复制，来源哈希见SOURCE.json。该实现与用户描述一致，但不能确认就是用户当时效果好的具体运行配置。

原方法：末轮根版本始终保留；prefill使用完整attention累计质量，decode累计后续query的attention；每步在整个历史缓存中筛选可用额外版本。K/V、head、loop在同一token/layer使用相同attention分数，不含独立K/V敏感性；不同K/V保留数量可能受同分排序和既有可用性影响。已丢弃版本不会重新生成。

16条训练域序列、8步Full轨迹诊断（不是答题准确率）：
- 原attention-only平均KL0.218068，最大数据+目录+统计比例0.540541。
- 计入全部元数据后严格50%版KL0.249207，最大比例0.5。
- 原始FTS KL0.0247193。

这次诊断未复现优于FTS，不能据此否定用户旧实验；需核对旧实验是否使用其他分组、保护策略、代码版本或数据域。当前upstream README报告的是attention+层次残差+保护/剪枝的60%压缩联合方案，不能将它的得分归因于纯attention分配。

正式64题/数据集的首轮保护版评测继续运行，未被此诊断替换。尚未启动attention-only完整benchmark。
