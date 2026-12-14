# 用最后一组回执校验历史证据

小车此前在 512 组成对读出时，能覆盖整个正常类的规则仍误报约 15%。本轮保留同样的模型条件和 95% 的理论检出保证，把最后一组留作当前状态的单独证据。新留出中，小车误报从 14.95% 降到 12.35%。仅给末块固定权重时为 13.56%。历史和当下的回执在这个控制中都具有可检验的作用。[预注册](https://github.com/zhixuanlyu-beep/Local-Self-Modeling/commit/bda9ebb) · [冻结的权重与预测](https://github.com/zhixuanlyu-beep/Local-Self-Modeling/commit/51dabd7)

## 在任意允许的正常轨迹上如何保持检出

保持组内状态、两读出具有相同条件边际。纯恢复时，条件成功率 $r_i\in[a,b]$，一轮的取值跨度至多 $w$。每块绝对条件协方差至多 $\eta$。允许当前条件律依赖过去。控制器只知道这几个边界，以同样方式私下选一个检查时刻 $T$，并将末块和前缀分开处理。[条件模型](../archive/error-bounds/PAIRED_READOUT_TOLERANCE.md) · [固定时刻的历史检验](EXTERNAL_PAIRED_READOUT_DEADLINE.md)

固定 $T=t$。前 $n=t-1$ 块建立一个正常率均值置信区间。以 $G$ 表示它包含纯恢复路径真实条件平均值的事件。Hoeffding 界给出 $\Pr(G^c)\le\beta_m$。用同一置信区间计算两种历史证据，分别记作 $E_h$ 和 $E_v$，其指数系数可不同。对每个固定的指数系数，存在按实际条件矩母函数归一化的非负鞅终值 $M_n$，其期望为一。在 $G$ 上，历史证据小于等于各自对应的 $M_n$。这来自先前的矩母函数上包络和算术几何平均界。末块之前，$E_h,E_v,G$ 均已决定。

先拒绝空置信区间或 $E_h>1/\beta_h$ 的记录。然后对末块为 $00$ 的记录，用概率 $\min(1,\beta_v E_v/u)$ 决定是否拒绝。这里 $u=(1-a)^2+\eta$ 统一上界了纯恢复时末块出现 $00$ 的条件概率。末块为其他符号时通过第二项。固定权重对照将 $E_v$ 设为一。加权与固定规则的置信区间及历史检查相同。

在 $G$ 上，历史拒绝概率至多 $\beta_h$。末块拒绝在 $G$ 上的总概率至多

$$
\frac{\beta_v}{u}\,\mathbb E\!\left[M_n\mathbf1\{Z_t=00\}\right]
\le \beta_v\,\mathbb E[M_n]
= \beta_v .
$$

最后一个不等式先按末块前的历史条件化，再用 $00$ 的条件概率上界。因此完整的纯恢复检出至少为 $1-\beta_m-\beta_h-\beta_v$，不要求独立观测块。对私下抽出的检查时刻平均后结论保持。实验注册的三个预算分别为 0.012、0.008、0.030。历史证据乘以条件末块证据采用了既有的 e 值组合机制。本轮检验针对按发布时真实状态计损失的这个用法。[Safe Testing](https://doi.org/10.1093/jrsssb/qkae011)

短控制逐条传播有理数路径概率。正常率和协方差根据上一个符号改变，仍服从同一正常协议。四个候选权重在每个可能检查时刻共检查 1,344 个决定，再解析平均末块随机硬币。该对照的最小正常检出为 98.06%。一般保证来自证明。

## 两类动力学的事前留出

沿用小车与四水箱的物理探测和先前区间。校准在小车的四个候选指数中选出一个，适用于两类动力学。之后固定指数和比较增益，用新偏移和新种子检验。两个新控制器在每个机会看到相同前缀和末块，使用同一枚私有随机硬币。加入两种之前未同时施加的正常压力，其中一项把正常率定在下界且协方差取上界，另一项同时施加正常率漂移和最大允许协方差。两项均由评估器构造，控制器只读取回执。[校准轨迹概率与预测](../results/external-paired-terminal-evidence-calibration.json) · [留出记录](../results/external-paired-terminal-evidence.json)

| 动力学与截止块数 | 原累计规则误报 | 固定末块权重 | 历史加权的末块 |
| --- | ---: | ---: | ---: |
| 小车，512 | 14.950% | 13.556% | 12.353% |
| 小车，4,096 | 9.888% | 10.928% | 5.328% |
| 小车，16,384 | 0.809% | 1.575% | 0.219% |
| 四水箱，512 | 0.106% | 0.278% | 0.016% |

每格分母为 32,000，真状态保持到同一块的第二读出。两模型通过各自的事前门槛。小车主对照中，固定规则独有 508 次误报，加权规则独有 123 次误报。较长窗口里，固定权重的方案反会比原累计方案多误报，显示从前缀划出预算本身会降低检测能力。读出间重抽状态时，加权方案的误报在 512 块下依旧接近 15%。这项实验是两类独立动力学的模拟验证，配对观测的装置实现和真实时间成本仍待测量。前一项研究的 5.04% 单比较过程下界仍提示需要继续缩小短窗口差距。[信息最优值](../archive/error-bounds/PAIRED_READOUT_INFORMATION_FRONTIER.md)

## 复现

~~~bash
python -m pip install numpy==2.3.5 scipy==1.17.0 gymnasium==1.2.1 'jax[cpu]==0.4.38'
curl -fsSL https://raw.githubusercontent.com/MaximilianB2/pc-gym/f78d195162ad6056ab1d047d3b6ac53d78b2f13b/src/pcgym/model_classes.py -o /tmp/pc-gym-models.py
OPENBLAS_NUM_THREADS=1 python -m local_self_modeling.external_paired_terminal_evidence_study verify --pc-gym-source /tmp/pc-gym-models.py
python -m local_self_modeling.manuscript_audit
~~~
