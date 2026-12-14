# 覆盖多个正常过程时的误报下界

在 512 个成对读出块和原私下随机检查方式下，小车只需覆盖先前的同均值正常过程时，最优误报为 5.039%。把检出要求施加到一组允许的正常过程后，本轮给出 99% 同时置信下的 **5.308%** 误报下界。一次补充核算发现，单独选择一个更难的正常过程便能给出 5.371% 的下界。现有证据确定了同均值比较过程偏容易，尚无法测出覆盖多种正常过程所增加的代价。[预注册](https://github.com/zhixuanlyu-beep/Local-Self-Modeling/commit/9cf2155) · [冻结预测](https://github.com/zhixuanlyu-beep/Local-Self-Modeling/commit/94a7345)

## 组合正常过程的证明

每条纯恢复过程服从正常率区间、整轮跨度和单块条件协方差约束。针对两种模拟动力学，各构造九种独立同分布的恢复过程，并构造六种在第 320 块后改变速率的恢复过程。每种过程在一轮中选择同一个合法的两端点率区间，在每块前按固定概率抽取端点。有阶段变化时，只改变抽取端点的概率。两端点采用允许的最大条件协方差。每条潜在正常率路径都满足跨度界，抽取和变化时刻均与私下检查独立。[容差条件](PAIRED_READOUT_TOLERANCE.md) · [正常矩上边界](../../docs/EXTERNAL_PAIRED_READOUT_DEADLINE.md)

令 $P_j(x)$ 表示正常过程 $j$ 产生带检查时刻的完整记录 $x$ 的概率。固定组内保持的失效日程，令 $C(x)$ 表示产生这个记录且检查当时处于失败的联合概率。它的总质量 $\epsilon$ 是本对照的逐块失败率。若规则 $A(x)\in[0,1]$ 在每个正常过程都至少以 $1-\beta$ 的概率发证，则对任意非负权重 $\lambda_j$，

$$
\mathbb E_C[A]\ge
\sum_x \min\!\left(C(x),\sum_j\lambda_jP_j(x)\right)
-\beta\sum_j\lambda_j .
$$

证明令 $S(x)=\sum_j\lambda_jP_j(x)$，则 $\sum_x S(x)A(x)\ge(1-\beta)\sum_j\lambda_j$，且 $(S(x)-C(x))A(x)\le(S(x)-C(x))_+$。若只约束给定的有限正常类，对所有非负权重取上确界时，有限线性规划的强对偶给出等号。当前计算使用先前冻结的少数权重作为可行证书。整个自适应正常类的最优值仍需覆盖更多恢复过程并给出可行发证规则。[Huber 与 Strassen 的稳健检验框架](https://doi.org/10.1214/aos/1176342363)

## 有界积分与留出

按 $M=(\bar P+C/\epsilon)/2$ 抽取轨迹，其中 $\bar P$ 是所有登记比较过程的等权混合。估计量使用 $\min(S/M,C/M)$，其取值在 $[0,2\epsilon]$。这样即使某条轨迹的比值很大，积分中的随机项仍有界。分别拟合单比较过程、独立同分布的正常类和加入预设阶段变化的正常类。用校准轨迹拟合权重后，以独立校准积分核验，再冻结权重。留出积分使用先前动力学研究的独立偏移所得到的观测律。[校准权重](../../results/paired-readout-composite-power-calibration.json) · [留出积分](../../results/paired-readout-composite-power.json)

对每个证书积分 524,288 次。Hoeffding 误差对两个物理模型、三个证书和两侧误差同时进行并集控制，区间半径为 0.07801 个百分点。小车留出结果如下。

| 正常比较过程 | 证书积分值 | 99% 同时置信下界 |
| --- | ---: | ---: |
| 先前的同均值过程 | 5.040% | 4.962% |
| 九种独立同分布过程 | 5.379% | 5.301% |
| 再加入六种预设阶段变化 | 5.386% | 5.308% |

两种动力学的证书积分均达到事前预测误差要求。小车的两组扩展证书均超过已知的同均值最优值。加入阶段变化后的证书积分和前一组相差 0.0076 个百分点，区间重叠。四水箱的优化器停在零权重，未给出正的下界。结果对该模型的复合问题没有分辨力。

在事前分析之外，分别用原单比较过程的比值计算复核小车权重最高的两个独立同分布过程。正常均值相对同均值过程上移 0.005 和 0.010，得误报下界 5.371% 和 5.163%。第一个高于多正常律证书的 99% 下界。是否存在需要组合多个过程才能识别出的额外成本，仍是开放问题。

补充核算可从报告中取 iid_5 与 iid_6 中 laws 的首行。将三种计数符号概率 $(p_0,p_1,p_2)$ 展开为 $(p_0,p_1/2,p_1/2,p_2)$，与信息最优值报告中的 operating 和 terminal_failure 共同调用 frontier，参数为 512 块、95% 检出和完整观测。[早期信息最优值代码](../../local_self_modeling/paired_readout_information_frontier_study.py) · [用于重建的比较分布](../../results/paired-readout-composite-power.json)

## 复现

有理数控制在同一短检验内给出 $1/5$ 的单过程最优值和 $9/40$ 的双过程最优值，两者都有可行决策达到。另检验 81 条有序路径的分段似然计算。

~~~bash
python -m pip install numpy==2.3.5 scipy==1.17.0
OPENBLAS_NUM_THREADS=1 python -m local_self_modeling.paired_readout_composite_power_study verify
python -m local_self_modeling.manuscript_audit
~~~
