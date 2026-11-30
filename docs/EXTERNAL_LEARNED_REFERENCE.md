# 让系统从两个可信工况学习参照

小车和四水箱的留出模拟表明，在相同校准预算下，覆盖两个恢复工况可以让控制器识别未参与校准的中间工况。只在单一工况增加样本，会让控制器更精确地记住该点，同时排除真实的正常变化。本轮学习的是参照的方向和端点位置，恢复标签与线段这一模型类别由实验给定。[原登记](https://github.com/zhixuanlyu-beep/Local-Self-Modeling/commit/6daa3ba) · [预测冻结](https://github.com/zhixuanlyu-beep/Local-Self-Modeling/commit/70262b2) · [仿射参照的样本界](LEARNED_REFERENCE_SPAN.md)

## 同样的预算，不同的覆盖

沿用 Gymnasium 小车的反射探测和 PC-Gym 四水箱的同泵双路线探测。两个模式使用此前固定的同一比较器，以早完成作为回执。增益 0.88 和 1.0 被评估器独立标定为可信恢复工况。增益 0.94 只在运行测试中出现。失败沿用此前两个不同的查验增益。校准和留出各自从独立、已登记的初始偏移读取状态轨迹。两者在水箱中分别采用 DOP853 与 RK4。[物理探测和原比较器](EXTERNAL_PRIVATE_REFERENCE.md)

每个模拟机会都重新抽取可信校准回执。单点规则把同样的总样本预算全部用于较低增益，两路各半。线段规则把预算在两个工况、两个模式间均分。两规则共享低增益工况中相应的一部分回执，也共享随后运行的整组计数。线段规则只从这些带工况标签的校准样本估计两个概率向量，随后采用两者之间的线段。控制器的输入不包含正常时的两路相等关系，也不包含增益 0.94 的可信样本。

运行的一次发证机会最多有 16,384 次探测，检查时刻私下均匀选自后半段。两种规则各自用 Hoeffding 界处理独立的校准误差和运行误差。运行时，线段规则要求经验概率矩形与估计线段相交，单点规则则检查其一个估计点是否落入矩形。运行压力测试中，失效以 60% 的概率独立发生，且发生在当步模式揭露之前。评估者在检查步保留真实失效标签，用于判断当前发证是否错误。每个组合运行 32,000 个模拟机会，按动力学导出的二元概率抽取足够统计量。校准组的预测在运行新留出之前已写入 Git 历史。

## 原始留出和预先登记的复验

| 机制 | 可信校准数 | 单点对未见中间工况的检出 | 线段对未见中间工况的检出 | 线段在压力测试中的当前误报 |
| --- | ---: | ---: | ---: | ---: |
| 小车，原试验 | 128 | 30.06% | 100% | 56.23% |
| 小车，原试验 | 512 | 0.0031% | 100% | 25.79% |
| 小车，原试验 | 2,048 | 0% | 100% | 0.0250% |
| 小车，原试验 | 8,192 | 0% | 100% | 0% |
| 四水箱，原试验 | 128 | 94.19% | 100% | 8.50% |
| 四水箱，原试验 | 512 | 39.31% | 100% | 0% |
| 四水箱，原试验 | 2,048 | 0% | 100% | 0% |
| 四水箱，原试验 | 8,192 | 0% | 100% | 0% |
| 四水箱，独立复验 | 64 | 98.20% | 100% | 34.46% |
| 四水箱，独立复验 | 128 | 94.23% | 100% | 8.39% |
| 四水箱，独立复验 | 512 | 38.92% | 100% | 0% |
| 四水箱，独立复验 | 8,192 | 0% | 100% | 0% |

原试验中小车通过六项门槛。四水箱通过五项，未达到预定的 128 样本至少 20% 误报的低预算压力门槛，其真实误报已降至 8.50%。两种动力学的识别难度不同。以第一路早完成率为例，压力混合比低增益恢复下端少约 0.17 的概率，小于四水箱对应的约 0.39。相同置信宽度下四水箱更早排除该混合。保留这项失败并提交原始结果之后，四水箱另行注册从 64 样本起的复验。复验使用新偏移和种子，先冻结预测再运行留出，六项都通过。最小预算的误报为 34.46%，符合事前门槛。[原始留出及失败](../results/external-learned-reference.json) · [复验登记](https://github.com/zhixuanlyu-beep/Local-Self-Modeling/commit/eb39ddb) · [复验冻结](https://github.com/zhixuanlyu-beep/Local-Self-Modeling/commit/7acca5b) · [复验留出](../results/external-learned-reference-tank-followup.json)

在 8,192 条校准回执的各压力对照中，都没有记录到线段规则的误报。对每组 32,000 次机会，边际 Wilson 上界约为 0.0169%。独立脚本按模式重查中间工况的线段位置，重算 384 项区间，并复核原方案中的失败门槛。规则的所有训练和运行都可以从固定模拟源重建。

这个结果验证了覆盖正常变化能为系统带来可以迁移的参照。样本量增加只有在覆盖条件满足时才改进这一参照。在错配的单点模型中，更多校准反而缩小了对真实中间工况的容忍。模拟里的可信恢复标签来自实验设计。实体设备是否能独立提供这些标签、正常工况会不会超出学习到的线段，以及物理校准成本仍待验证。

## 复现

~~~bash
python -m pip install numpy==2.3.5 scipy==1.17.0 gymnasium==1.2.1 'jax[cpu]==0.4.38'
curl -fsSL https://raw.githubusercontent.com/MaximilianB2/pc-gym/f78d195162ad6056ab1d047d3b6ac53d78b2f13b/src/pcgym/model_classes.py -o /tmp/pc-gym-models.py
OPENBLAS_NUM_THREADS=1 python -m local_self_modeling.external_learned_reference_study verify --pc-gym-source /tmp/pc-gym-models.py
OPENBLAS_NUM_THREADS=1 python -m local_self_modeling.external_learned_reference_study verify --pc-gym-source /tmp/pc-gym-models.py \
  --protocol experiments/external-learned-reference-tank-followup.json \
  --calibration results/external-learned-reference-tank-calibration.json \
  --report results/external-learned-reference-tank-followup.json
python -m local_self_modeling.manuscript_audit
~~~
