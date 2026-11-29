# 环境也受试探影响时，怎样确认自身贡献

一项动作可能改变系统内部，也可能改变测量环境。即使能可靠地发现响应不同，系统仍需要对照来归因。这里用四种操作测量差异，并允许对照与真实试探之间保留一项有界的环境差别。结果给出两条边界。超过这项差别能解释的范围，系统才有证据确认自身贡献。即使已经超过，越接近边界，取得同等可靠性的代价越大。[此前的理想干预](CAUSAL_ATTRIBUTION.md) · [预注册](../experiments/imperfect-attribution.json)

## 归因边界

四个动作依次为干预真实部件、真实部件的基线、模拟同样操作的对照、对照的基线。它们的二元回执概率构成 $P=(p_1,p_2,p_3,p_4)$。观察到的差中之差是 $\Delta=p_1-p_2-p_3+p_4$。设 $\theta$ 为拟归因于自身的贡献，且物理约束给出

$$
\Delta=\theta+\delta,\qquad |\delta|\le\varepsilon .
$$

这里的 $\delta$ 表示真实试探和模拟操作之间的环境影响之差。这是模型的物理前提，需要由独立的校准或控制建立。给定 $P$ 后，兼容的 $\theta$ 位于 $[\Delta-\varepsilon,\Delta+\varepsilon]$。因此，只有 $|\Delta|>\varepsilon$ 能从这组回执排除零贡献并确定符号。在边界内，同一个 $P$ 可以解释为零贡献加环境差异。重复看到相同回执分布无法排除这种解释。

## 归因需要的最短长期期限

取一个固定的概率盒 $[\ell,u]^4$，其中 $0<\ell<u<1$。无自身贡献时，允许的回执概率向量构成凸集

$$
\mathcal N_\varepsilon=\{R\in[\ell,u]^4: |r_1-r_2-r_3+r_4|\le\varepsilon\}.
$$

真实差异在一轮内稳定。无自身贡献时，任何符合该集合的环境状态都可以随历史变化，条件是每步的概率向量在本次随机动作选定前已经确定。与此前同样要求终身误发布概率至多 $\alpha$，以及在每个入口历史下以至少 $1-\beta$ 的概率按期检出。对零集合之外的固定 $P$，每轮统一期限的最优首项为 $(\log j)/C_\varepsilon(P)$，其中 $D$ 为两个伯努利分布的 KL 散度，

$$
C_\varepsilon(P)=\min_{R\in\mathcal N_\varepsilon}\max_aD(p_a\|r_a)
=\max_{w\in\Delta_4}\min_{R\in\mathcal N_\varepsilon}\sum_a w_aD(p_a\|r_a).
$$

这里 $w$ 是动作分配概率，等式由对 $w$ 的线性和对 $R$ 的凸性得到。若 $P$ 在无贡献集合内，$C_\varepsilon(P)=0$，任何只读这些回执的判定都面对同一份无贡献解释。

### 下界和安全构造

取一对鞍点 $w^*,R^*$。在任意因果策略下，以固定的 $R^*$ 作为无贡献解释，每步对数似然的条件均值都不超过 $C_\varepsilon$。有界差上尾、换测度和终身风险的可和性给出同一个统一期限下界。[重复认证下界](RENEWAL_INFORMATION_RATE.md)

上界采用 $w^*$ 随机选择动作。见到回执 $y$ 后，读出因子 $e(a,y)=P_a(y)/R_a^*(y)$。最小化 $\sum_a w_a^*D(P_a\|R_a)$ 时，沿任一可行方向 $R-R^*$ 的方向导数非负。展开该方向导数便得到

$$
\sum_{a,y}w_a^*R_a(y)e(a,y)\le 1
\qquad\text{对所有 }R\in\mathcal N_\varepsilon.
$$

因此无贡献时，每个新因子的条件期望至多为一，即使 $R$ 在下一步改变也成立。因子连乘后按轮分配可和的误判额度。真实 $P$ 下预期对数增益为 $C_\varepsilon$，由有界集中界达到匹配的首项。若 $P$ 未知，可先分出每轮的次线性预算做均衡取样，估计其概率向量，并用估计值求鞍点。安全不等式对每个估计鞍点都成立。固定概率盒使对数因子有界，估计误差趋于零时，真实平均对数增益也趋于 $C_\varepsilon(P)$。

### 接近归因边界的代价

令 $g=|\Delta|-\varepsilon$ 为超过环境解释范围的部分。设 $P$ 在概率盒内部，固定 $P$ 并使 $g\downarrow0$。围绕每个 $p_a$ 的 KL 小球半径为 $C$ 时，最大允许概率位移为 $\sqrt{2C p_a(1-p_a)}+O(C)$。四个小球的直积第一次接触无贡献集合时，各坐标沿缩小对比的方向移动，因此

$$
C_\varepsilon(P)\sim\frac{g^2}{2\left(\sum_a\sqrt{p_a(1-p_a)}\right)^2}.
$$

在这一边界附近，把可归因余量减半，会使认证期限的首项约增至四倍。四项试探可以分配得更聪明，但任何分配都绕不过这个极限。

## 精确实验与外部验证

768 个有理配置的 KL 小球交点通过独立的凸集顶点检查。其中 274 个配置允许零自身贡献。对非对称近边界例，将 $g$ 从 $1/16$ 缩到 $1/256$，数值速率与平方近似之比从 0.9813 变为 0.9988。对称例又用整数计数计算检出和误报。在第 65,536 轮，允许的环境差别为 $1/2$ 时，1,024 步达到 95.40% 检出。允许差别增至 $3/4$ 时，2,048 步也只有 31.51%。若在后一情形仍套用零差别检验，512 步时给定无自身贡献也会有 79.17% 的误发布概率。[精确报告](../results/imperfect-attribution.json.gz)

两个外部模拟器沿用上一研究的物理步进和固定来源。仅在真实部件干预臂改变执行器增益。模拟操作臂始终使用同一执行器设置。两种模式置入同一个有限测量扰动，另有一项无部件变化的挑战，令真实和模拟操作之间仍出现 0.08 的环境差别。登记的最大差别为 $1/8$。这是刻意设置且已知的测量条件，实际设备能否证明同一差别上限要另行检验。[独立模型出处与积分方法](EXTERNAL_FEEDBACK.md)

首次达到 90% 检出率的预算如下。分配权重、分数和全部数字预测在留出数据打开之前锁定。冻结分数经过有理数的全顶点风险校验，数值卷积用独立稀疏枚举复核。[预注册提交](https://github.com/zhixuanlyu-beep/Local-Self-Modeling/commit/84c5609) · [预测锁定提交](https://github.com/zhixuanlyu-beep/Local-Self-Modeling/commit/9cfcfb4)

| 模拟器 | 第 1 轮预测 → 留出 | 第 256 轮预测 → 留出 | 第 65,536 轮预测 → 留出 | 预注册判定 |
| --- | ---: | ---: | ---: | --- |
| 倒立摆小车 | 239 → 248 | 463 → 478 | 超出 → 超出 | 保留失败 |
| 四水箱 | 149 → 145 | 292 → 286 | 390 → 382 | 通过 |

「超出」表示 512 次试探内达不到要求。两种模型的留出信息率都符合误差门槛，无部件变化的留出挑战中，冻结因子的期望分别为 0.99088 和 0.98808。小车最后一轮的缺失仍按预注册记为失败。[锁定预测](../results/imperfect-attribution-forecast.json) · [留出结果](../results/imperfect-attribution-transfer.json.gz)

## 已有研究与结论范围

负对照、有限违反的差中之差分析和复合零假设的最优增长证据均有既有理论。这里把这些部件连到主动试探和逐轮认证，给出环境解释边界上的速率系数、反例和提前锁定的外部模型验证。关键未决条件仍是系统能否自行建立并维护可信的环境差别上界。如果上界随运行失效，已有的统计证据无法单独保护原归因。[Lipsitch 等的负对照](https://pmc.ncbi.nlm.nih.gov/articles/PMC3053408/) · [Rambachan 与 Roth 的敏感性分析](https://doi.org/10.1093/restud/rdad018) · [Grünwald 等的安全检验](https://ir.cwi.nl/pub/34779)

~~~bash
python -m local_self_modeling verify --study imperfect-attribution results/imperfect-attribution.json.gz
python -m pip install numpy==2.3.5 scipy==1.17.0 gymnasium==1.2.1 'jax[cpu]==0.4.38'
curl -fsSL https://raw.githubusercontent.com/MaximilianB2/pc-gym/f78d195162ad6056ab1d047d3b6ac53d78b2f13b/src/pcgym/model_classes.py -o /tmp/pc-gym-models.py
python -m local_self_modeling.imperfect_attribution_transfer verify --pc-gym-source /tmp/pc-gym-models.py
~~~
