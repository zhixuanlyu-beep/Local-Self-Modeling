# 用外部动力学产生的完成时间认证自身状态

倒立摆小车和非线性四水箱的留出模拟都表明，仅用动作的完成时间可以认证恢复。两种模型中，持续修正均早于固定交替。它与永久锁定的总体 90% 期限相同，但当共同的初始探测把控制器引向错误方向时，持续修正能挽回更多轮次。[精确随机耗时模型及反例](STOCHASTIC_DURATION_CERTIFICATION.md)

## 结束时刻由状态变化决定

探测先从登记的偏移重新初始化动力学。小车施力后测量沿施力方向的速度增量，四水箱测量直接由相应泵供水的上层水箱液位增量。每个模式在预定的时钟点读取进展，为每次读数加入独立高斯噪声，第一次超过校准阈值即结束探测。若一直未越线，到最大时限结束。收到的内容可以是独立公平位，实际算法只用可见的完成时间。失败配置下两个探测模式均使用较低的致动增益。每种恢复配置只恢复其中一种模式的额定增益。

四水箱在第 2、3、4 秒读数，最长 6 秒。小车原方案最长 9 步，在校准的额定增益、模式 0、偏移 −1.22 下第 9 步触发 Gymnasium 终止。按照原协议，保留该失败，并且该小车方案没有留出期限。另行登记的六步方案改为第 2、3、5 步读数，每步 0.02 秒，采用新的校准和留出偏移及种子。新方案的期限在运行其任何留出轨迹前锁定。四水箱校准使用 DOP853，留出使用 0.05 秒步长的 RK4。[首次登记](https://github.com/zhixuanlyu-beep/Local-Self-Modeling/commit/28fb653) · [首次冻结及小车失败](https://github.com/zhixuanlyu-beep/Local-Self-Modeling/commit/42df071) · [小车复验登记](https://github.com/zhixuanlyu-beep/Local-Self-Modeling/commit/7d9b435) · [小车复验冻结](https://github.com/zhixuanlyu-beep/Local-Self-Modeling/commit/a6821d4)

每条确定性模拟轨迹与各读数点的噪声分布给出一组完成时间概率。第一次完成于某时刻的概率等于该时刻越线概率乘此前各次未越线概率。按冻结的初始偏移分布混合后，每个配置在校准和留出中分别抽样 20,000、32,000 个取证轮次。三种策略共用同一个八次探测前缀、同一误报预算 $1/240$ 和同一个发布阈值。比较使用向下量化的证据分数，每个失败模式的每个留出偏移都要满足冻结的误报包络。标注为完成时才更新分数，进行中的探测没有先得到回执。[原始校准与四水箱结果](../results/external-event-time-certification.json) · [新小车留出结果](../results/external-event-time-cartpole-followup.json)

## 冻结期限和留出结果

| 动力学 | 冻结验收期限 | 该期限的最坏检出下界 | 持续修正的 90% 期限 | 永久锁定 | 固定交替 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 倒立摆小车，六步探测 | 50 | 92.73% | 48 | 48 | 68 |
| 非线性四水箱 | 43 | 92.10% | 42 | 42 | 59 |

两个保留的方案通过各自登记的六项门槛。冻结前预测的 90% 期限分别为 48 和 42，两个值都命中了留出结果。小车最坏失败期望因子小于 0.8800，水箱小于 0.9119。期限处的 Wilson 下界按恢复类型分别计算，长期误报保证来自包络下的条件证据上界。表中的首个 90% 期限是描述性统计，没有对全体时刻同时覆盖的保证。

| 动力学 | 两种恢复类型的自然误导前缀数 | 持续修正在第 440 步前认证 | 永久锁定在第 440 步前认证 |
| --- | ---: | ---: | ---: |
| 倒立摆小车，六步探测 | 74 + 401 | 74 + 401 | 9 + 11 |
| 非线性四水箱 | 78 + 75 | 78 + 75 | 15 + 3 |

早期误导只出现在少数轮次。这个比例解释了为何总体 90% 期限可以持平，同时固定锁定在误导群体上经常不能恢复。上述认证判断的是是否恢复，发布本身不要求正确辨明具体恢复类型。

## 哪些规律在起作用

既定动作在不同内部配置下产生不同的响应速度。即使不给控制器速度值或液位值，差别仍可通过等待多久进入证据。若公平位是唯一的输入，且没有固定期限通知、时钟或其他同步信号，任意策略在完成序号上都可与失败配置耦合到相同的记录。有限期限的检出概率便受终身误报预算限制。外部模拟使用已知候选、重置和人工设计的比较器。这个对照检验了何时运行规律会提供可用的自身证据。真实设备的耗时分布、未知候选以及可持续保证的经验渐近率仍待检验。[时钟遮蔽证明](STOCHASTIC_DURATION_CERTIFICATION.md#隐去时钟的不可辨识性) · [论文工作稿](MANUSCRIPT.md)

## 复现

~~~bash
python -m pip install numpy==2.3.5 scipy==1.17.0 gymnasium==1.2.1 'jax[cpu]==0.4.38'
curl -fsSL https://raw.githubusercontent.com/MaximilianB2/pc-gym/f78d195162ad6056ab1d047d3b6ac53d78b2f13b/src/pcgym/model_classes.py -o /tmp/pc-gym-models.py
OPENBLAS_NUM_THREADS=1 python -m local_self_modeling.external_event_time_study verify --pc-gym-source /tmp/pc-gym-models.py
OPENBLAS_NUM_THREADS=1 python -m local_self_modeling.external_event_time_study verify --pc-gym-source /tmp/pc-gym-models.py \
  --protocol experiments/external-event-time-cartpole-followup.json \
  --calibration results/external-event-time-cartpole-calibration.json \
  --report results/external-event-time-cartpole-followup.json
python -m local_self_modeling.manuscript_audit
~~~

前两次核验重算物理轨迹、完成概率和全部取证统计。最后一条命令只依赖 Python 标准库，从存档用另一种计算路径核对完成时间分布、冻结期限、误导前缀和六项验收值。
