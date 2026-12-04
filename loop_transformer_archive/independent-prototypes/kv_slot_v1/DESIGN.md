# 独立 K/V 跨轮残差 slot 分配：研究原型 v1

目标：四个数据集各32题，保持所有token可访问，在不超过Full KV 25%的常驻字节预算下超过原生FTS（约50%容量）。这是待验证目标，不是结果声明。不存hidden state，不量化，不做token eviction。

## 三个算法需求如何落地

1. **Context与version解耦**：每层、head、token分别有K基础码和V基础码。基础码可以恢复四轮的近似表示；额外slot决定哪些loop的哪些坐标需要更准确，而不决定token是否存在。
2. **K/V非对称**：K、V的基础码、残差payload和目录分开。每个可选slot有明确的kind、layer、head、token、loop、channel-block归属。K slot和V slot独立竞争预算，不再是共用H后的不同路由。
3. **Layer非均匀**：全局字节预算，不给层固定配额。传播敏感性和局部收益共同决定预算流向。

**粒度说明**：当前slot是一份特定loop版本的32维BF16残差块，而非整个128维head向量。完整版本由4块构成。论文必须如实称为版本细节预算/残差slot，不能把它描述成已经实现的全向量版本选择。

## 为什么需要基础codec

四轮MHA下，所有token各保留一份完整K+V已经占满25%容量；元数据及额外版本无处存放。因此必须明确基础表示的容量来源。

沿用LLA式跨轮codec作为已有技术：对每个layer、head、K/V分别将四轮128维向量堆叠为512维，保存96维BF16基础码。均值、encoder、decoder按layer/head/K/V独立，作为跨请求共享模型参数；不用H作为共同载体。

基础恢复得到每轮近似K/V；候选slot保存该轮某32维块的原始表示与恢复表示之差。slot是BF16，不做量化。K基于pre-RoPE表示编码，恢复后施加原位置的完整RoPE。当前参考实现会重建历史KV，不声称消除了重建开销。

原生K/V每个kind/head/token四轮共1024 bytes。25%预算为256 bytes。rank96基础码192 bytes，mask:int32及ptr:int32为8 bytes，剩余平均56 bytes可用于64-byte残差slot，即平均0.875个slot/每kind-head-token。实际以全局floor控制并计入目录，每步断言不超过25%。

共享codec参数的额外字节单独报告，不能称为免费；与模型权重一样不随请求长度增长。25%不是峰值显存，prefill目前仍是full attention。

## 收益proxy

写入时采样最多8个query。记某残差块为e，teacher attention为a，value为v，head输出为o。K的候选收益用平均 a²(q_eff·e)²||v−o||²/d，V用平均 a²||e||²。q_eff包含目标token位置对应的逆RoPE。再乘layer/loop/head传播权重。

传播权重来自8个训练样本上的输出分布Fisher随机探针：冻结原模型，以sqrt(p)加权Rademacher探针反传log-probability，记录attention输出梯度平方。它只是局部一阶传播估计，不是跨loop长期误差保证。

这一区分了“有差异”“被使用”“误差会传播”。分数单位统一为输出误差代理；当前固定块大小，因此按收益排序等价于按收益/byte排序。

## 采样—粗筛—精算

- 按layer及K/V分层采样候选，估计预算对应阈值。
- K粗筛使用Cauchy上界：以||q_eff块||²||e||²替代(q_eff·e)²。V proxy本来就便宜。
- 仅对上界过阈值的候选计算方向相关的精细proxy。
- 得到已精算候选的第B大分数后，对仍可能超过它的漏网候选补算，再选B个slot。

对固定的“采样query＋一阶独立块”proxy，这个上界回补保留top-k正确性；不保证真实attention误差可加，也不保证模型正确率。它借鉴FlashTopK的执行思想，不把两阶段筛选本身当作独立创新。统计实际fine_fraction和回补数量，不能只展示理想节省。

## 生命周期与系统含义

Prefill临时获得四轮原始K/V，选slot后才释放未保留版本。Decode每个新token完成四轮后，在新增预算内跨层、K/V分配其slot；当前不重新分配旧token。旧版本已丢弃后不能无代价恢复。

非均匀payload带来真实的不规则访存：每个token的slot数、K/V归属和loop不同。bitmap＋紧凑payload支持按loop取需要的块。后续可以流式恢复K并施加RoPE；V基础码使用共同decoder可先聚合后投影，残差单独稀疏累加。此处只说明可实现方向，尚未设计或验证加速器。

## 基础codec校准和蒸馏

初始PCA使用16条GSM8K训练样本；4条额外训练样本专用于proxy干预检查。最初小样本自由生成失败：uniform codec128为1/4，slots96为2/4，因此未盲目扩大该配置。

随后进行64步8卡蒸馏：原模型冻结，只更新encoder/decoder；使用128条GSM8K训练集与Code-Feedback训练数据，不使用评测答案。Code-Feedback排除含评测函数entry-point标识符的记录，但这不是完整的数据去污染保证。轮换训练rank128均匀路径和rank96残差路径，避免只训练候选而不给均匀对照同样的codec。

训练残差路径采用加权残差能量选块，评测用query-aware两阶段proxy；这一训练/评测差异需记录。短蒸馏是工程原型，不等同于LLA/HLA完整训练配方或复现。

## 必需证据

- 相同32题清单上的Full、FTS、均匀codec与非均匀slot对照。
- K/V总slot数、逐层slot数、loop分配与真实常驻bytes。
- proxy高低组补回slot后的实际输出KL变化。
- 生成精度与重建/分配成本分别报告，不能用压缩率代替加速证据。

相关已有技术：用户提供的LLA.pdf（§3、附录J）、HLA.pdf（§3、附录A/B）；FlashTopK https://github.com/Tencent-Hunyuan/FlashTopK 。基础codec及投影吸收不作为本原型的新贡献。

## 冻结进入32题评估的配置

短蒸馏后，初始传播proxy筛选仍为2/4。随后在同一4条保留训练样本上逐层、分别恢复完整K或V，完成192次单组件干预，用正KL改善/该组件proxy总量校准layer×K/V尺度（5%中位数下限）。这4条样本此后属于分配器校准集，不能再作为最终独立验证集。

冻结候选为 `axis_trained_slots96`：rank96的分开K/V基础码、32维BF16残差slot、8-query采样、跨层跨K/V全局预算、上界回补筛选。四题GSM筛选3/4；均匀同预算 `trained_codec128` 为1/4。更小基础码rank64候选完成3题时仅1/3，停止剩余筛选，不扩展。

对照均使用相同64步蒸馏产生的encoder/decoder。FROZEN32.json记录模型codec、分配器、校准权重、manifest与runner的SHA256。Full/FTS已完成的同题结果直接复用。

当前没有证明32题目标达成；监控STATUS.json，最终结果自动写入RESULT32.md。精度报告仍沿用现有诊断评分口径，不冒充官方全量benchmark。

## 校准单位修正（评估进行中发现并更正）

原 `axis_trained_slots96` 的层×K/V校准使用粗筛上界总和作为分母；K的上界在4条校准样本上平均为精细proxy的21.52倍，V为1倍，因此会人为降低K的预算。旧候选扩展已停止，原始输出保留，不能混入修正版本。

修正版本 `exact_axis_trained_slots96` 使用同一192次干预结果，但K/V均以精细proxy总和归一化。未增加benchmark标签或重新拟合基础codec。采样粗筛仍使用安全上界，只有校准分母改变。均匀codec控制进程继续，避免重跑。冻结文件见FROZEN32_EXACT.json。

## 等价执行优化

slot_cache_fast.py合并同一轮的4个残差块读取；decode新增token只有12288个候选，直接批量计算精细proxy并top-k，避免对这个小集合执行逐层Python粗筛循环。Prefill仍采用采样/上界/回补。若第B大分数为0，则回退参考选择器以保留零分tie行为。

同一真实prompt上，96组prefill缓存恢复逐位一致，5个连续decode步骤的logits和slot mask逐位一致；独立计时重复检查也通过。小检查不构成所有输入上的形式证明，但算子变换不改变数学目标。已完成结果复用，运行脚本hash区分实现。共享GPU下观察到decode selector约1.2s降至0.015–0.020s；这不是端到端加速器结果。冻结执行文件见FROZEN32_FAST.json。
