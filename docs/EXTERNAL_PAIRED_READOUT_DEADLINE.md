# 有限判定窗口中的误报边界

在小车上，原容差规则于 16,384 块仍有约 15% 误报。新的判定在同样窗口和同样容差下将其降到 0.74%。不过只给 512 块时，对所检验的小车失效日程，任何使用同一私下检查时刻、并对整个正常类满足 95% 检出要求的规则，误报至少为 3.77%。这区分了判定规则可以改进的余量与有限证据的限制。[预注册](https://github.com/zhixuanlyu-beep/Local-Self-Modeling/commit/bc6c909) · [冻结预测](https://github.com/zhixuanlyu-beep/Local-Self-Modeling/commit/d826237)

## 给定平均读出率，纯恢复能够产生多大的交叉矩

沿用配对读出的状态保持和相等边际条件。若一次纯恢复运行的每块读出率 $r_i$ 均在 $[a,b]$，其取值跨度至多 $w$，并且绝对条件协方差至多 $\eta$，记 $v=\min(w,b-a)$、$\mu=t^{-1}\sum_i r_i$。令 $u(\mu)=\min\{v/2,\mu-a,b-\mu\}$。平均条件交叉矩满足

$$
\nu=t^{-1}\sum_i\mathbb E[X_iY_i\mid\mathcal F_{i-1}]
\le F(\mu)=\mu^2+\eta+u(\mu)[v-u(\mu)] .
$$

证明从实际取值范围 $[l,h]$ 出发。由 $(r-l)(h-r)\ge0$，正常率的方差至多 $(\mu-l)(h-\mu)$。令 $x=\mu-l$、$y=h-\mu$。最大化 $xy$ 时可把 $x+y$ 取到 $v$，同时满足 $x\le\mu-a$、$y\le b-\mu$。较短边长取 $u(\mu)$ 即达到最大值。当 $\eta\le\min_{r\in[a,b]}r(1-r)$，两个端点的合法二值对都可以把条件协方差设为 $\eta$。取两端点的适当概率混合，即达到可生成的分布的交叉矩上边界。对有限的确定性路径，整数样本比例有时使实际最大值更低。程序用 1,815 条有理数路径核对上界，另逐点核对端点混合的等号。[Bhatia–Davis 方差不等式](https://doi.org/10.1080/00029890.2000.12005203) · [原容差模型](../archive/error-bounds/PAIRED_READOUT_TOLERANCE.md)

当均值靠近两个端点之一，$F$ 为仿射函数。中间段为二次函数，交界处斜率一致。因此整个 $F$ 为凸函数。这一上边界同时利用了正常率的范围、跨度和目前的均值。

## 用可检验的上边界作出有限样本判定

先私下选一个检查时刻 $T$，在此之前采用同样的探测。给定 $T=t$，用 $(X_i+Y_i)/2$ 的样本均值和双侧 Hoeffding 半径 $r_t=\sqrt{\log(2/\beta_m)/(2t)}$ 建立与 $[a,b]$ 有交的区间 $I_t$。在全程恢复时，以至少 $1-\beta_m$ 的概率包含实际的路径平均率 $\mu$，允许 $r_i$ 由过去自适应选定。区间为空时就不发证。[Hoeffding](https://doi.org/10.1080/01621459.1963.10500830)

令 $s=(a+b)/2$、$Z_i=(X_i-s)(Y_i-s)$，并取仅由 $t$ 决定的 $\lambda_t>0$。写 $G_i=\mathbb E[\exp(\lambda_t Z_i)\mid\mathcal F_{i-1}]$。这里滤过在读出之前包含该块所选的状态和条件概率。逐块按条件矩归一化后，$\prod_i\exp(\lambda_t Z_i)/G_i$ 的期望为一。算术几何平均界给出 $\prod_iG_i\le (t^{-1}\sum_iG_i)^t$。平均矩母函数对平均条件联合律为线性函数。在固定边际 $\mu$ 时，其交叉矩系数为

$$
e^{\lambda_t s^2}+e^{\lambda_t(1-s)^2}-2e^{-\lambda_t s(1-s)}>0 .
$$

因此在全程恢复且 $\mu\in I_t$ 的路径上，平均条件矩母函数至多为在 $I_t$ 中沿 $F(\mu)$ 取得的最大值 $G^\star$。凸性意味着只需检查 $I_t$ 的两个端点。若 $\lambda_t\sum_iZ_i-t\log G^\star>\log(1/\beta_z)$，就不发证。Markov 界与均值区间的错失预算给出整体持续恢复检出至少 $1-\beta_m-\beta_z$。对私下独立抽出的 $T$ 平均后仍成立。使用的知识是正常率区间、跨度及条件协方差预算，运行时无需可信标签或失效分布。

这个检验的数学保证是最低持续恢复检出。失效时的误报取决于具体日程及其与恢复类的分离。以下留出检验使用的是密集失效的累计检查。

## 固定私下检查下的误报下界

令 $Q$ 为组内保持的失效混合律，$D_z$ 为其中最后一块失效且读到 $z$ 的联合概率。选择一条始终恢复的观测律 $R$，使其与 $Q$ 的平均边际相同且在纯恢复上边界。$R$ 由上述端点逐块独立抽样得到。每条由该机制产生的正常率路径都满足跨度约束。

设规则在 $R$ 下的检出至少为 $1-\beta$。给定最终读出 $z$，它在 $R$ 下的接受概率至少为 $u_z=(1-\beta/R_z)_+$。在失效混合下，给定最终块失效及其符号 $z$，前面的读出 iid 服从 $Q$。固定相同且独立的检查时刻分布，两种前缀的 KL 距离是 $\mathbb E[T-1]D(R\Vert Q)$。通过将前缀和规则随机性映射到接受位，二元 KL 数据处理限制了混合下的条件接受概率。记 $L(u,k)$ 为满足 $\operatorname{kl}(u\Vert v)\le k$ 的最小 $v\in[0,u]$，则

$$
\Pr(\text{误报})\ge
\sum_z D_z\,L\!\left(u_z,\mathbb E[T-1]D(R\Vert Q)\right).
$$

若真实的 $R$ 接受率高于 $u_z$，二元 KL 在接受率高于候选 $v$ 时随前者递增，所用下界仍然成立。这个控制适用于同一随机检查时刻下的任意决策。使用的正常比较律和失效日程均已明确，自适应发布的期限另需分析。

## 两类动力学的留出结果

先发布比较增益、政策和预测，再运行新偏移与新随机种子。两种规则共用每条记录。以下为组内保持失效的误报，分母为每格 24,000 个模拟机会。[校准预测](../results/external-paired-readout-deadline-calibration.json) · [留出数据](../results/external-paired-readout-deadline.json)

| 每机会的成对块上限 | 小车原容差 | 小车新规则 | 四水箱原容差 | 四水箱新规则 |
| ---: | ---: | ---: | ---: | ---: |
| 512 | 15.313% | 15.142% | 14.538% | 0.071% |
| 4,096 | 14.775% | 9.642% | 1.571% | 0/24,000 |
| 16,384 | 14.792% | 0.742% | 0/24,000 | 0/24,000 |
| 65,536 | 15.163% | 0/24,000 | 0/24,000 | 0/24,000 |

两模型通过全部事前门槛。新规则在普通恢复及两个纯压力对照中全部发证。主期限在读出间重抽状态时仍分别误报 15.308% 与 15.146%。小车在 512 块的信息下界为 3.774%。新规则在 512 块误报约 15%，说明还有可研究的区间。小车的主期限对应约 65.5 分钟的串行上界，四水箱在 512 块时约 102.4 分钟，均未计复位。当前比较没有实测这两个装置的时间成本和传感器条件。

同一小车对照的后续计算，用当前失效联合概率构造最优比值规则，把 512 块的一般控制器下界从 3.77% 收紧至 5.04%。[单比较过程的有限样本最优值](../archive/error-bounds/PAIRED_READOUT_INFORMATION_FRONTIER.md)

## 复现

~~~bash
python -m pip install numpy==2.3.5 scipy==1.17.0 gymnasium==1.2.1 'jax[cpu]==0.4.38'
curl -fsSL https://raw.githubusercontent.com/MaximilianB2/pc-gym/f78d195162ad6056ab1d047d3b6ac53d78b2f13b/src/pcgym/model_classes.py -o /tmp/pc-gym-models.py
OPENBLAS_NUM_THREADS=1 python -m local_self_modeling.external_paired_readout_deadline_study verify --pc-gym-source /tmp/pc-gym-models.py
python -m local_self_modeling.manuscript_audit
~~~
