# 可访问基础表示 + 独立 K/V 版本细节预算

目标：四个数据集各32题，常驻KV数据与目录合计不超过Full KV的25%，正确率超过约50%容量的FTS。此前v1为34/128，FTS为66/128，未达到目标。

## 与motivation对应

1. Cross-loop error compounding：每个token、每个loop均有可访问的近似K/V，避免token直接消失。可访问并不保证精确上下文，需测重建与输出误差。
2. K/V asymmetry：K与V分别编码、分别获得残差slot；不以一个hidden-state存储决策绑定两者。
3. Layer-wise heterogeneity：利用训练域因果恢复实验与传播敏感性，把局部proxy校准到近似可比较的输出误差收益。

## 表示与预算

四轮每head的128维K或V拼接为512维；分别保留96维BF16基础码。附加slot存储一个loop的32维原始BF16残差，不是量化，也不是完整KV向量版本。每个layer/head/token/K或V的目录为8字节。基础码、目录、残差实际张量字节共同计入25%上限；共享codec参数另计模型开销，不能把该限制称为峰值显存限制。

在四轮条件下，若每个token已经保留一套完整原生K和V，就已耗尽25%预算，甚至没有目录空间。因此额外版本需要先释放基础表示容量。这是当前低秩基础码的作用；低秩本身是已有工作，不能作为核心新颖性。

## 版本增益与分配

对某个token t、loop r、layer l、head h的K残差eK，采样query后估计：
G_K = mean_q[a_t² (q_eff·eK)² ||v_t-o||² / d] × propagation × axis_calibration。
V残差用：G_V = mean_q[a_t² ||eV||²] × propagation × axis_calibration。
它们是单块、一阶局部替换代理；不是累计多块的精确边际收益，也不保证未来query的收益。

K粗筛以Cauchy上界替代内积平方，V无需昂贵内积。分层、分K/V采样估计阈值；精算候选，并对超过当前第k名的遗漏上界回查。对固定proxy保证top-k，而非保证模型精度。按收益/字节分配固定64字节slot。

prefill跨全部layer/KV/head/token候选分配。decode当前只分配新token的预算，没有对所有历史token全局重分配；这个限制需在论文中明确。

## v2与验证

v1基础码训练覆盖不足。v2使用128条跨数学、代码、通用训练域序列拟合与蒸馏，仅训练codec，原模型冻结；另16条训练域留出样本做保真度检查和K/V因果恢复校准。基础表示的均匀128维对照使用相同checkpoint。四个benchmark各32题清单与v1完全一致，复用Full和FTS结果。当前清单是开发评测，后续论文需要独立留出评测以控制反复设计选择的偏差。

## 系统研究接口（未实现）

连续基础码访问加稀疏残差流；K/V地址、长度及loop mask不同，形成不规则gather、负载不均和元数据开销。后续可研究mask/popcount索引、K/V独立调度和块化残差流，但当前GPU参考实现会重建历史KV，尚未验证加速，也不能由不规则性直接推断硬件贡献。
