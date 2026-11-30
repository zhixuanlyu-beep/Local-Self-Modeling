# Local Self-Modeling · 局部规则下的自我模型

一个系统怎样从自身运行中形成内部模型？这种能力是系统规律的必然结果吗？

系统可以把自身运行留下的差异，变成预测自己在其他行动下会怎样反应的内部表示。若运行能提供足以区分目标的信号，且系统实际保留并使用这些差异，模型的形成就可由运行规律保证。若不同内部规律产生相同的可见历史，这个保证就失效。[对原问题的回答](docs/ANSWER.md)

项目用有限系统检验这一因果机制，并给出形成、保持和恢复的统一充要条件。[研究结论与验收](docs/RESEARCH_CLOSURE.md) · [系统前提](docs/CONDITIONS.md) · [证据账本](docs/CLAIM_LEDGER.md)

参考系研究验证了结论在等价的重新描述下保持，并检验观测接口、查询对象和真实试探起点如何改变可保证的认识。[参考系的证明与对照](docs/REFERENCE_FRAME.md)

因果归因实验固定混合回执的产生规律，求出分离身体贡献与环境偏移所需的精确测量下界。[最小干预与失败证书](docs/CAUSAL_ATTRIBUTION.md)

原生归因实验用同一张网取得两次受保护测量，并验证身体改写后的估计撤回、重新测量和行动核验。[原生归因与恢复](docs/FRAMEWORK_NATIVE_ATTRIBUTION.md)

归因记忆实验固定物理命令和回执，求出单路与双路任务分别迫使系统保留哪些自身信息。[任务与归因的必要性](docs/ATTRIBUTION_MEMORY.md)

改写迁移实验比较身体与环境各自可能改变时，提前保存的模型和现场补测如何配合。[跨改写的归因记忆](docs/ATTRIBUTION_TRANSFER.md)

联合改写实验穷举全部二值后继关系，并检验两端数值均可变化时，可预测的关系如何跨交接复用。[联合改写与关系不变量](docs/ATTRIBUTION_INVARIANTS.md)

多次改写实验进一步改变系统能获得的时间信息，检验旧的自我模型何时仍足以指导行动。[改写次数与模型复用](docs/ATTRIBUTION_CLOCK.md)

本地回执实验进一步检验系统何时能把新变化写入同一位自我模型，以及哪些静默或错误回执会打破保证。[用运行回执维持自我模型](docs/ATTRIBUTION_LATCH.md)

回执校准实验让系统从自身试探学习更新规则，区分能保证学会的覆盖条件与始终无法排除的隐蔽故障。[学会解释自身回执](docs/ATTRIBUTION_CALIBRATION.md)

覆盖实验让系统自己访问不同回执来源，检验本地返回怎样让未知路由下的校准获得保证。[主动取得覆盖](docs/ATTRIBUTION_COVERAGE.md)

无标签实验检验系统只能依靠回执时，怎样判断行动所需的校准已经充分。[无标签的校准与下界](docs/ATTRIBUTION_BLIND_COVERAGE.md)

连续覆盖实验取消复位，检验一条运行轨迹足以取得完整校准证据的条件。[无复位的连续校准](docs/ATTRIBUTION_LIVE_COVERAGE.md)

不确定路由实验允许每步有多种结果，逐一检验可达机会、状态反馈和无标签行动各能给出怎样的覆盖保证。[有不确定结果时的校准](docs/ATTRIBUTION_UNCERTAIN_COVERAGE.md)

随机校准实验区分概率一覆盖与有限时间的误接受风险，并求出两个风险预算的精确下界。[随机覆盖与有限时间风险](docs/ATTRIBUTION_RANDOM_COVERAGE.md)

概率下界实验允许后继分布随运行变化，计算只知道最低取证速率时的精确风险预算。[未知分布下的精确风险](docs/ATTRIBUTION_ROBUST_RISK.md)

反馈校准实验检验相同的后继概率下界下，知道当前来源能把可靠取证所需的时间缩短多少。[反馈与取证期限](docs/ATTRIBUTION_FEEDBACK_RISK.md)

持久转移实验让系统只用曾观察到的正向转移来规划，并量化缺少完整路由表时的校准期限。[持久转移与部分路由知识](docs/ATTRIBUTION_CERTIFIED_ROUTING.md)

序贯认证实验让系统从运行中学习转移概率下界，并核验随时查看证据和突然改变规律各会怎样影响保证。[序贯学习与稳定性边界](docs/ATTRIBUTION_SEQUENTIAL_ROUTES.md)

证书撤回实验核验已学转移消失后的检测延迟、终身误报预算及未确认期间的行动判定。[证书撤回与检测下界](docs/ATTRIBUTION_ROUTE_REVOCATION.md)

部分退化实验检验转移仍偶尔成功时，系统能否发现旧概率下界失效。[部分退化与辨识代价](docs/ATTRIBUTION_ROUTE_DEGRADATION.md)

重复恢复实验让同一条转移经历多次撤回、修复和重新认证，比较长期错误预算与每轮所需证据。[反复修复与重新形成](docs/ATTRIBUTION_ROUTE_RELEARNING.md)

对有限的受控系统，能否长期反复确认自身规律有一个可计算的时间条件。把终身误判概率固定后，统一认证期限的最优首项是轮次对数除以可达到的每步辨识信息。行动能改变未来的取证速率。[定理与精确验证](docs/RENEWAL_INFORMATION_RATE.md) · [长期研究目标与证据缺口](docs/RESEARCH_PROGRAM.md)

当状态隐藏、探测耗时随机时，条件再生入口仍给出同样的对数期限，速率由每单位物理时间的辨识信息决定。反复读同一个隐藏变量会使联合证据停在第一次读取的信息量。[部分观测证明与反例](docs/REGENERATIVE_CERTIFICATION.md)

入口允许受历史影响时，长期认证取决于最不利的每步信息率。两种规律的条件分布一旦能够重合，探测就可能一直无法辨识。较稳定的慢探测有时能比快探测更早给出可靠判断。[不完全再生的速率与反例](docs/IMPERFECT_REGENERATION_RATE.md)

若未知干扰在一轮内固定，两个分别无法辨识的模式可以联合排除所有固定失败解释。先试探再锁定的实现仍可能因误选而达不到保证。[共享干扰参数的条件](docs/COUPLED_NUISANCE_CERTIFICATION.md)

持续修正当前估计，可以在具体恢复类型尚未辨清时仍达到统一最优期限。可用探测在这些类型下表现相同时，现有证据仍足以支撑共同的期限保证。[可修正策略与个别最优反例](docs/REVISABLE_CERTIFICATION.md)

倒立摆小车和非线性四水箱的留出模拟都通过可修正策略的事前期限门槛。相同早期误判后，持续修正与永久锁定的检出相差显著。[两种动力学的事前验证](docs/EXTERNAL_REVISABLE_CERTIFICATION.md)

英文论文工作稿汇集统一期限定理、对抗性反例、最接近的一手定理和两套留出验证。数值表有另一条可公开运行的核验路径。[论文工作稿](docs/MANUSCRIPT.md)

若恢复能在证书发布前无声撤销，最坏误报只能按期限的倒数下降。私有检查时刻和逐段核对近期证据能达到该阶数。[隐蔽失效时的时效性保证](docs/HIDDEN_REVOCATION.md)

在两种独立发表的动力学模拟器中检验了反馈的认证期限预测。倒立摆小车通过事前门槛，四水箱保留了未达门槛的结果。[外部反馈实验](docs/EXTERNAL_FEEDBACK.md)

当任务在写入之后才公布，最少内部符号数取决于哪些身体状态能为每项任务共用最佳试探。实验同时测出复用同一记忆时的长期认证代价。[晚到任务与记忆](docs/LATE_TASK_MEMORY.md)

参照可能过时时，系统可以在同一窗口用两类内部试探重建对照。证明给出二路取证的统一次数下界，以及交错试探能应对的漂移边界。[未知参照的成本](docs/UNKNOWN_REFERENCE.md)

若真实试探与对照对环境的影响只有上界，仍然可以做有保证的归因。接近环境能解释的边界时，期限随可归因余量的平方倒数增长。[不完美对照与外部模拟验证](docs/IMPERFECT_ATTRIBUTION.md)

在公开的实体四水箱记录上，分配置模型提高了留出的预测精度。共同起始工况不足使归因校验保持不确定。[实体四水箱](docs/HARDWARE_INTASET.md)

在另一套实体三水箱上，从单漏记录学得的分箱模型识别了留出试验中重叠的两处泄漏。独立流量计核对了定位和报警时间，并保留了接近模型表现的时钟捷径。[双漏定位](docs/HARDWARE_LEAK_LOCALIZATION.md)

在实体轴承上，使用实测轴相位的冻结模型正确辨认了两种未见转速日程中的全部 18 条记录。平均转速和时序摘要的对照确认了逐时物理参照的价值。[变速轴承留出检验](docs/HARDWARE_BEARING_REFERENCE.md)

在同一试验台上，旧故障数据校准的模型只读振动，在两种新故障的全部 24 条记录中重建了可由轴编码器独立确认的转动参照。换到另一套试验台后三条留出仅一条通过，暴露出转速计脉冲尺度与微小转速误差累积的问题。[同设备验证与解析反例](docs/HARDWARE_SHAFT_RECOVERY.md) · [跨设备留出](docs/HARDWARE_SHAFT_TRANSFER.md)

在三路传感器的齿轮箱试验中，五条变速记录能判别单路转动尺度错误。使用实测参照的故障模型仍未通过留出定位。共同尺度错误则能使三路保持一致。[尺度核验和定位失败](docs/HARDWARE_GEARBOX_REFERENCE.md)

在实测相位已通过验收的轴承试验中，只替换相位来源。重建相位在滚动体与复合故障任务上保持 12/12，在健康、内圈和外圈三分类中由 18/18 降至 13/18。[相位替代的配对检验](docs/HARDWARE_PHASE_SUBSTITUTION.md)

分类边界给出了判断能否保留的精确条件。用旧日程估计误差范围时，方向规则比统一范数界多保留四个正确判断，两组仍因弃权过多而未通过验收。[判断条件与留出回放](docs/HARDWARE_TASK_MARGIN.md)

稀疏而独立的轴角读数使重建更接近实测相位，五次读数时保留振动轨迹有助于诊断。但多读之后，相位误差下降的同时，两条内圈记录由正确变成错误。[稀疏读数干预与相位误差界](docs/HARDWARE_SPARSE_REFERENCE.md)

在独立 VibroBox 试验台上，五次读数把冻结诊断从 7/14 提高到 11/14。训练挑出的时刻表和均匀读取各分对 11 条，未达到择时应有的事前增益。[独立装置择时检验](docs/HARDWARE_VIBROBOX_TASK_SAMPLING.md)

在该装置八条新留出中，按当前振动择时取得 8/8，均匀读取取得 7/8。完整参照的外圈故障诊断未达到资格线，保留为未通过的试验。[逐记录择时检验](docs/HARDWARE_VIBROBOX_TRAJECTORY_SAMPLING.md)

起源实验从常量线路开始，只按实际动作结果筛选。它检验了预测结构如何随可变线路出现，以及什么样的跨阶段信息限制会使预测成为成功的必要条件。[更深的起源问题](docs/ORIGIN.md)

起源实验提供逐次筛选重放、可导出的种子轨迹，以及区分预测、因果作用和传感失效的对照。[实验验证机制](docs/VERIFICATION.md)

继续验证使用未参与原实验的种子，并逐项改变目标时序、信道宽度和下游可见信息。[新种子与接口对照](docs/ROBUSTNESS.md)

全种子框架由局部规则装配观测、记忆和读出，阶段进展与完整探索保证正常和修复接口达标。[形成机制与全种子证明](docs/FRAMEWORK.md)

在每次采集最多一次错读与一次擦除时，重复实测和局部解码保留了全种子保证。[抗扰证明与报告](docs/FRAMEWORK_NOISE.md)

本体在控制前发生变化时，可靠代次与原子执行守卫可撤销旧命令并重新采集，最坏三次尝试。[本体变化与模型更新](docs/FRAMEWORK_DRIFT.md)

实时复测也能在同一受保护操作内核验当前行动所需的自身效应，不依赖全局代次。[局部物理核验](docs/FRAMEWORK_LOCAL_CHECK.md)

致动器在自身效应改变时撤销一次性许可，四次复测可以分开，最后只需原子核对许可并执行。[局部执行许可](docs/FRAMEWORK_PERMIT.md)

控制器只采集当前行动所需的效应。其余效应可以持续变化，只要所需效应有一次稳定的尝试机会，所有已形成结构便会完成任务。[持续变化下的局部进展](docs/FRAMEWORK_LOCAL_PROGRESS.md)

致动器让写入和行动进入同一局部队列，从运行规则内部提供稳定的行动机会。写入即使持续到达，也会按序兑现。[局部队列与等待上界](docs/FRAMEWORK_FAIR_ADMISSION.md)

原生交互组合子可以用状态包和端口连接实现局部准入。不同归约次序下，回执顺序仍由请求链决定。[原生准入与在线追加证据](docs/FRAMEWORK_NATIVE_ADMISSION.md)

原生控制图分阶段验证了目标到来前的预测、读出对命令的因果作用，以及当前物理效应对原命令的授权。[原生预测与核验](docs/FRAMEWORK_NATIVE_CONTROL.md)

固定的原生图可以从每帧四个观测位置恢复经错读和擦除的效应，并把恢复位直接交给模型与核验。[原生带噪观测](docs/FRAMEWORK_NATIVE_NOISE.md)

队列、带噪观测和控制已接到同一张原生网。行动完成时释放状态给后继，两个致动器独立推进。[原生队列与带噪控制](docs/FRAMEWORK_NATIVE_QUEUE_CONTROL.md)

空的原生校准网能从试探回执形成预测与命令表，并把它直接接入带噪行动。[原生自我模型形成](docs/FRAMEWORK_NATIVE_FORMATION.md)

原生网从单一初始状态主动改变本体以取得校准覆盖，并区分缺少信号、回执冲突与目标不可达。[主动探索与原生诊断](docs/FRAMEWORK_NATIVE_EXPLORATION.md)

原生诊断可以选择备用改变或试探回传，重新校准并把实际生成的表送入后续行动。[按诊断修复模型形成](docs/FRAMEWORK_NATIVE_RECOVERY.md)

有限系统的可行动模型可以自动求解。验证同时给出最少试探次数、失败证书，以及目标何时给出对保证的影响。[任务形成判据](docs/TASK_FORMATION.md)

有限表穷举可以求出形成模型所需的最小记忆，并检验试探速度与记忆的取舍。[最小内部状态](docs/TASK_MEMORY.md)

多步任务的判据计算目标前试探和目标后行动的最优预算，并检验行动反馈何时能替代事先辨识。[两阶段的形成与反馈控制](docs/TASK_SEQUENCE.md)

冻结预测实验给出适用于新命令序列的自我模型判据，并明确哪些关于自身的区别是所有成功实现都必须保留的。[预测迁移与内部记忆](docs/TASK_TRANSFER.md)

黑盒发现实验从可重复的自身试探回执构造最小预测模型，并给出形成保证所需的试探深度、复位条件及证据边界。[从回执发现自我模型](docs/TASK_DISCOVERY.md)

连续形成实验去掉复位接口，检验在同一运行里怎样由回执及身体变化取得对当前自身的预测保证。[无复位的连续自我认识](docs/TASK_LIVE.md)

被动形成实验进一步交出动作选择权，精确区分确定期限、最终形成和永远有歧义的调度。[日常运行何时足以形成模型](docs/TASK_PASSIVE.md)

规律改写实验检验系统何时可以撤下旧模型、恢复对当前规律的认识，以及实际稳定何时能被观察器确认。[变化下的模型恢复与维持](docs/TASK_REVISION.md)

## 复现

在仓库根目录使用 Python 3.11 或更新版本运行。首版和形成实验只依赖标准库。

```sh
python -m unittest discover -s tests -v
python -m local_self_modeling verify results/v1.json
python -m local_self_modeling run --output results/v1.json
python -m local_self_modeling verify --study formation results/formation.json
python -m local_self_modeling run --study formation --output results/formation.json
python -m local_self_modeling verify --study origin results/origin.json.gz
python -m local_self_modeling run --study origin --output /tmp/self-modeling-origin.json.gz
cmp results/origin.json.gz /tmp/self-modeling-origin.json.gz
```

默认实验重放 48 个案例的 576 个同步步骤。`formation` 实验重建穷举账目、模型形成与干预轨迹，以及有限辨识判据的实例结果。[证据账本](docs/CLAIM_LEDGER.md)

复验补强实验需要上游仓库的固定提交和其 `requirements.txt` 所指定的依赖。可用稀疏检出，仅获取根目录的 Python 源码及依赖文件。以下命令从本项目根目录运行。[固定上游版本](https://github.com/zhixuanlyu-beep/local-native-computing/tree/75e2201b4bbbf484ed2bb2260581b9b8ae8368e6)

```sh
git clone --filter=blob:none --sparse --no-checkout https://github.com/zhixuanlyu-beep/local-native-computing.git ../local-native-computing
git -C ../local-native-computing sparse-checkout set --no-cone '/*.py' '/requirements.txt'
git -C ../local-native-computing checkout --detach 75e2201b4bbbf484ed2bb2260581b9b8ae8368e6
python -m pip install -r ../local-native-computing/requirements.txt
python -m local_self_modeling verify --study validation --upstream ../local-native-computing results/validation.json.gz
python -m local_self_modeling run --study validation --upstream ../local-native-computing --output /tmp/self-modeling-validation.json.gz
cmp results/validation.json.gz /tmp/self-modeling-validation.json.gz
```

研究方法延续原项目的观测语义、局部约束、局部运行和留存结构路线。本项目的端口和干预契约可用作后续原生交互组合子（IC）实现的验收基础。[Local Native Computing 研究框架](https://github.com/zhixuanlyu-beep/local-native-computing/blob/75e2201b4bbbf484ed2bb2260581b9b8ae8368e6/docs/RESEARCH_FRAMEWORK.md) · [原生结果反馈](https://github.com/zhixuanlyu-beep/local-native-computing/blob/75e2201b4bbbf484ed2bb2260581b9b8ae8368e6/docs/RESULT_CONTROLLED_EXECUTION.md)
