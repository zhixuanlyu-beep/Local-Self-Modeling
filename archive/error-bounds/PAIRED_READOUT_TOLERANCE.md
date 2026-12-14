# 正常率漂移与共享噪声的不同代价

两个读出即使只近似独立，仍可能提供无标签的恢复证据。对维持组内状态的二值读出，若同一判定机会中正常率的变化跨度为至多 $w$，两路条件协方差的绝对值为至多 $\eta$，则这两种偏离对最坏误报的影响分别按 $w^2$ 和 $\eta$ 计。这里的跨度限制整轮正常率的取值范围，允许范围内任意跳变。

## 认证保证

沿用成对读出的期限、首张证书风险、持续恢复检出要求与失败段预算。每块在证书发布之前保持同一隐蔽状态，两路读出条件边际仍相同，记其成功率为 $r_t$。正常块的 $r_t\in[a,b]$ 且这类块的实际取值跨度至多 $w$，失败块的 $r_t\in[c,d]$，其中 $0<c\le d<a<b<1$。块的状态与条件读出律可在读出前根据过去选择。给定过去、当前状态与本块所选读出律，两路的协方差 $\kappa_t$ 满足 $|\kappa_t|\le\eta$。控制器知道这些上界，不需要知道实际漂移轨迹、联合律、失败段数或恢复标签。

对固定区间及 $0<\beta<1$，存在正的 $w_0,\eta_0$，使所有 $0\le w\le w_0$、$0\le\eta\le\eta_0$、$1\le K\le H$ 及充分大的 $H$ 满足

$$
q^\star(H,K,\beta;w,\eta)
=\Theta\!\left(\min\{K/H,\ w^2+\eta+H^{-1/2}\}\right).
$$

常数对所述 $w,\eta$ 范围一致。$H$ 计成对读出块数。全程恢复的检出要求覆盖所有满足约束的正常漂移。[原始成对读出模型](../../docs/PAIRED_READOUT_REFERENCE.md)

### 上界

仍私下均匀选择后半段的检查时刻，保留结束在检查时刻的后缀约束。记样本的第一矩为 $\hat\mu_t$、样本交叉矩为 $\hat\nu_t$。以两个条件替代纯曲线兼容性检查

$$
\mathrm{dist}(\hat\mu_t,[a,b])\le A H^{-1/2},
\qquad
|\hat\nu_t-\hat\mu_t^2|\le w^2/4+\eta+3A H^{-1/2}.
$$

给定实际条件概率，写 $\mu_t=t^{-1}\sum_{i\le t}r_i$ 和 $\nu_t=t^{-1}\sum_{i\le t}(r_i^2+\kappa_i)$。读出矩与这两个量的差为两坐标中心化鞅 $M_t$ 除以 $t$。全程恢复时，$\mu_t\in[a,b]$，且 $|\nu_t-\mu_t^2|\le w^2/4+\eta$。方差界来自以已实现取值范围的中点为中心后的平方偏差均不超过 $w^2/4$。用固定时刻的两坐标 Hoeffding 界和 $|(\hat\nu_t-\hat\mu_t^2)-(\nu_t-\mu_t^2)|\le3\lVert M_t\rVert_\infty/t$，第一组检查可按任意指定常数控制错失。正常块的条件边际至少为 $a$，后缀检查的错失率仍受同一几何级数控制。

写 $\Delta=a-d$，并以 $L_t$ 记失败块数、$\lambda=L_t/t$。若 $\mu_t<a-\Delta/2$ 且通过第一矩检查，则 $t\Delta/2\le A\sqrt H+\lVert M_t\rVert_\infty$，所以 $L_t$ 也受此界限制。若 $\mu_t\ge a-\Delta/2$ 且已有失败，则正常和失败块均非空。它们的平均成功率 $\bar p,\bar q$ 满足 $\bar p-\bar q\ge\Delta$ 及 $\mu_t-\bar q\ge\Delta/2$。组间方差使

$$
\nu_t-\mu_t^2\ge\lambda(\bar p-\bar q)(\mu_t-\bar q)-\eta
\ge\lambda\Delta^2/2-\eta .
$$

将此界代入交叉矩检查。每个通过检查的失败时刻均满足 $L_t\le C[H(w^2+\eta)+\sqrt H+\max_{s\le H}\lVert M_s\rVert_\infty]$。不同失败时刻的 $L_t$ 互异，鞅最大值的期望为 $O(\sqrt H)$，所以期望候选数除以后半段长度给出 $O(w^2+\eta+H^{-1/2})$。仅用第一个读出的后缀检查仍给出 $O(K/H)$，因为依然有同样的边际间隔。

### 下界

固定恢复区间内点 $m$ 和任一允许的失败率 $q$。给定小的 $v>0$，取 $p=m+v/(m-q)$ 及 $\epsilon=v/[v+(m-q)^2]$。反复以概率 $\epsilon$ 失败时，条件独立的成对读出有共同边际 $m$，交叉矩为 $m^2+v$。共同边际与交叉矩确定四种有序二值向量的全部概率。可用两种始终恢复的过程复制这个完整联合律。

1. 令正常率在 $m-\sqrt v$ 与 $m+\sqrt v$ 之间逐块等概率独立重选，读出条件独立。只要 $v\le w^2/4$，每条正常轨迹满足跨度限制。
2. 固定正常率为 $m$，令每块的两个读出具有协方差 $v$。只要 $v\le\eta$，满足协方差预算。取 $v$ 充分小，四种有序向量均有正概率。

两种比较分别取 $v=\min(w^2/4,\rho K/H)$ 或 $v=\min(\eta,\rho K/H)$，其中 $\rho>0$ 足够小。可一致选择 $w_0,\eta_0$，使所有用到的正常率合法，且观测分布的共同支持有统一正下界。未截断的混合与纯恢复完全同分布，触发证书的概率至少为 $1-\beta$。给定完整观测记录，在任何发布时刻失败的后验在常数乘 $\epsilon$ 的上下界之间。其余失败提议数的条件均值为 $O(H\epsilon)$。通过选择 $\rho$，包含发布块的总失败提议数不超过 $K$ 的条件概率至少为一半。执行前 $K$ 个失败提议的合法日程在这些路径上完全一致，因此分别给出 $\Omega(\min(K/H,w^2))$ 和 $\Omega(\min(K/H,\eta))$。

固定正常率、条件独立的原子模型给出第三项下界 $\Omega(\min(K/H,H^{-1/2}))$。三项取最大，与所述的和被 $K/H$ 截断在固定倍数内。协方差导致的一次偏离与变化跨度导致的二次偏离都能改变完整读出律的可辨识性。

## 预注册控制与可检验含义

精确重建每种预算下的四个有序向量概率。在恢复区间 $[5/8,3/4]$、中点 $11/16$ 及失败率 $1/4$ 下，正常率漂移跨度 $1/8$ 与正常协方差 $1/256$ 产生同一个交叉矩超额，也精确地给出同一条 90% 检出误报下界 $18/7625$。把漂移跨度减半或把协方差预算降为四分之一都将引入的交叉矩超额降为四分之一。固定预算的误报下界使用不限失败段的控制，有限段结论由上面的截断证明给出。[预注册提交](https://github.com/zhixuanlyu-beep/Local-Self-Modeling/commit/8fa1b88) · [精确核验](../../results/paired-readout-tolerance.json.gz)

此处两项容差需要分别测量。当 $K/\sqrt H\to\infty$ 时，维持 $O(H^{-1/2})$ 的最坏误报阶要求整个判定期的正常率跨度为 $O(H^{-1/4})$，且条件协方差预算为 $O(H^{-1/2})$。回执的边际误差相同，不保证这两项都满足。两项容差界和组内状态保持还需通过独立动力学留出及物理测量建立。

~~~bash
python -m local_self_modeling.paired_readout_tolerance_study verify
python -m local_self_modeling.paired_readout_tolerance_study run --output /tmp/paired-readout-tolerance.json.gz
cmp results/paired-readout-tolerance.json.gz /tmp/paired-readout-tolerance.json.gz
~~~
