# 在同一张原生网中归因、撤回与重建

**局部状态交接可以让系统取得归因所需的物理条件。** 原生队列让两次测量共享同一个未知环境。模型从实际混合回执生成。身体被改写时，队列直接撤回旧估计，并在重新测量前拒绝行动。[最小干预证明](CAUSAL_ATTRIBUTION.md) · [预注册](../experiments/framework-native-attribution.json) · [复验报告](../results/framework-native-attribution.json.gz)

## 原生机制

一张 γ/ε 网沿队列传递身体位 `b`、环境位 `e` 和可为空的估计。校准从收到准入位和状态包开始。获准时，第一个试探产生 `e` 的回执，并把状态转交给第二个试探，第二个试探产生 `e XOR b`。估计电路只连接这两份回执。直至第二次试探结束并写入估计，整个状态包才交给下一请求。排队的环境写入无法插入两次试探之间。拒绝准入时，校准回执报告拒绝，估计保持为空。

身体写入会在更新物理位的同一次状态交接中清空估计。环境写入只改变偏移。目标作为后到的输入交给行动。行动用估计选择命令，并用该请求取得的真实身体位核验估计。只有核验通过才执行。后续校准和行动沿同一张网获得更新后的状态。历史校准回执可用于外部核验，后续行动读取的是随状态交接的当前估计。[原生准入](FRAMEWORK_NATIVE_ADMISSION.md) · [晚到目标与执行核验](FRAMEWORK_NATIVE_QUEUE_CONTROL.md)

报告里的校准回执用 `2r₀+r₁` 编码两份测量，`4` 表示拒绝准入。行动回执 `0` 表示拒绝，正值 `1+2u+y` 同时记录实际发出的命令 `u` 和物理结果 `y`。估计字段 `0` 表示为空，`1+b` 表示当前保存的估计。

## 验证与限制

- **96 个正常配置**覆盖两个身体初值、两个环境初值、两次晚到目标、身体写入在第一次行动前后，以及环境写入在第一次校准后、身体写入后或第二次校准后。每个配置都在两种选对次序下运行。第二次使用均满足目标，身体写入与重新校准之间的尝试均拒绝。
- **12 个故障对照**覆盖首次准入拒绝、恢复准入拒绝和静默绕过首次保持。绕过保持能使两份回执形成错误估计。这条错误估计会到达行动请求，但独立身体核验拒绝执行。
- 验证器按独立物理规则计算每个回执和末端状态，与原生端口终态比较。归约中逐步检查已提交回执构成队列前缀，并在每次准入和目标到达的事件切口核对就绪状态。两种选对次序使用已有 γ/ε 片段的降阶检查。[归约性质](FRAMEWORK_NATIVE_NOISE.md#局部归约与观测顺序)

实验使用有界请求链和由框架提供的准入位。队列提供实际的状态保护，宿主按预先给定的事件表送入准入和目标。此处的物理效应由固定上游的原生规约器仿真。最小测量下界与建立保护的归约成本分别计量。[对原问题的回答](ANSWER.md)

```sh
python -m local_self_modeling verify --study framework-native-attribution --upstream upstream-ic results/framework-native-attribution.json.gz
python -m local_self_modeling run --study framework-native-attribution --upstream upstream-ic --output /tmp/framework-native-attribution.json.gz
cmp results/framework-native-attribution.json.gz /tmp/framework-native-attribution.json.gz
```
