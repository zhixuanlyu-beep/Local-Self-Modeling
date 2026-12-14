# 自适应正常过程能否抬高所有规则的误报下界

上轮找到了只按历史选择正常率的纯正常过程，使四条独立正常律上的近最优规则失去 95% 检出保证。本轮将这个过程纳入信息下界，检验代价是否由所有合格规则共同承担。保持小车的 512 块、私下检查时刻和原失效日程。[上轮反例](PAIRED_READOUT_ADAPTIVE_RESTORATION.md) · [本轮预注册](https://github.com/zhixuanlyu-beep/Local-Self-Modeling/commit/297c1e4)

## 从反例构造合法的比较过程

之前冻结的选择策略只读到当前块之前的计数，选择两个正常率端点之一。本轮以概率 $\rho$ 采用这个端点，其余时候按较难的固定正常律在相同两个端点之间抽取。固定律的边际由原失效混合的均值加 0.005 得到。每个块确定端点后，两次读出共享这个合法正常率及已登记的条件协方差。沿着任何观测历史，正常率一直在同一个允许区间内。因此任意 $\rho\in[0,1]$ 都产生一个合法纯正常过程 $P_A$。条件选择与私下检查时刻独立。[成对读出的条件模型](PAIRED_READOUT_TOLERANCE.md)

## 在旧证书上直接计算增量

设 $C(x)$ 是记录 $x$ 与发布时恰好失败的联合概率。令 $S_0(x)=\sum_j\lambda_jP_j(x)$ 为上轮四条正常律已冻结的加权密度。任何对这四条规律及 $P_A$ 保持至少 $1-\beta$ 检出的规则，误报下界都至少为

$$
g_1=\sum_x\min(C(x), S_0(x)+\lambda P_A(x))
-\beta\left(\sum_j\lambda_j+\lambda\right),\qquad \lambda\ge0.
$$

旧下界是 $\lambda=0$ 时的 $g_0$。逐点展开较小值，可得精确差值

$$
g_1-g_0
=\mathbb E_{P_A}\!\left[
\min\left(\lambda,\frac{(C-S_0)_+}{P_A}\right)\right]-\beta\lambda .
$$

这比重新积分整个误报下界更适合辨认小差值。只对 $P_A$ 采样即可，且被积变量始终在 $[0,\lambda]$。冻结 $\lambda$ 后，单侧置信界的误差半径为 $\lambda\sqrt{\log(1/\alpha)/(2N)}$。采样按原始顺序传播 $P_A$ 的似然，四条独立正常律及失效测度的似然仍由前缀计数和末块决定。所有测度的私下检查时刻分布相同，这个共同因子在比值中约去。27 条有理数短路径逐项核验等式和归一化。[原有限类的对偶形式](PAIRED_READOUT_COMPOSITE_POWER.md)

在共同支持的有限路径集上，$\lambda=0$ 处的右导数是 $P_A(C>S_0)-\beta$。一个固定规则在 $P_A$ 下检出不足，对应新比较过程可能提高对偶值的区域。要证明所有合格规则相对于四条律确实付出额外代价，仍需使新下界越过四律问题的可行决策上界。

## 归档留出

校准从六个历史依赖比例和六个新增权重中按预注册标准选出了 $\rho=0.12$ 和 $\lambda=0.002$。选择后，以独立的 524,288 条轨迹重估校准增量，再冻结预测。留出沿用校准得到的选择策略及两个标量，在归档的独立偏移回执律上，再用 524,288 条轨迹积分。[冻结比较过程与预测](https://github.com/zhixuanlyu-beep/Local-Self-Modeling/commit/e916849) · [校准积分](../../results/paired-readout-adaptive-certificate-calibration.json) · [留出积分](../../results/paired-readout-adaptive-certificate.json)

| 512 块小车对照 | 误报 |
| --- | ---: |
| 四条独立正常律的确定性下界 | 5.376129145% |
| 四条独立正常律的可行上界 | 5.376541432% |
| 加入该自适应正常律后的 99% 单侧下界 | **5.376765148%** |

新下界越过四律的可行上界 **0.0002237 个百分点以上**，达到预注册的严格比较。此前的反例说明某一条规则会错过正常状态。现在，对同一检查机制和失效日程，任何对新增正常过程也保持 95% 检出的规则，都要承担这部分额外误报。差值很小。99% 置信来自有界数值积分，条件是归档概率律及对应的适用合同。完整自适应类的最优误报、替代检查机制和实体装置误差仍未确定。

## 复现

~~~bash
python -m pip install numpy==2.3.5 scipy==1.17.0
OPENBLAS_NUM_THREADS=1 python -m local_self_modeling.paired_readout_adaptive_certificate_study verify
python -m local_self_modeling.manuscript_audit
~~~
