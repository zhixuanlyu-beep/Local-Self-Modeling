# 旁支实验归档

[回到原问题](../README.md) · [研究历程](../docs/RESEARCH_JOURNEY.md) · [完整证据账本](../docs/CLAIM_LEDGER.md)

归档按**实验实际检验的命题**划分，不按结果成败。下面 19 项分别回答如何量得更准、给定检测任务的误报可以多低。它们能帮助选择传感和统计方法，但单独做完这些实验，仍不知道系统有没有从自身行动中学到一个会左右下一次行动的模型。

## 装置测量和故障定位（12 项）

齿轮箱实验中，6 条变速留出记录里有 5 条通过参照核验。即便如此，三种参照下的分类器在这 5 条中都只判对 1 条。能读准转动尺度、能定位故障、装置自己学会控制，是三个不同的问题。

|实验报告|方案|结果|
|---|---|---|
|[实体机器臂的读出能覆盖多久](measurement/HARDWARE_WRENCH_RETENTION.md)|[登记](../experiments/hardware-wrench-retention.json)|[归档](../results/hardware-wrench-retention.json)|
|[实测运动发生时，低载荷估计是否可靠](measurement/HARDWARE_MOTION_LOAD_OVERLAP.md)|[登记](../experiments/hardware-motion-load-overlap.json)|[归档](../results/hardware-motion-load-overlap.json)|
|[同钟记录能区分门极输入与转子运动](measurement/HARDWARE_MOTOR_GATE_RETENTION.md)|[登记](../experiments/hardware-motor-gate-retention.json)|[归档](../results/hardware-motor-gate-retention.json)|
|[实测轴参考下的变速轴承定位](measurement/HARDWARE_BEARING_REFERENCE.md)|[登记](../experiments/hardware-bearing-reference.json)|[归档](../results/hardware-bearing-reference.json.gz)|
|[从机械振动重建轴相位](measurement/HARDWARE_SHAFT_RECOVERY.md)|[登记](../experiments/hardware-shaft-recovery.json)|[归档](../results/hardware-shaft-recovery.json.gz)|
|[轴参照能否跨设备恢复](measurement/HARDWARE_SHAFT_TRANSFER.md)|[登记](../experiments/hardware-shaft-transfer.json)|[归档](../results/hardware-shaft-transfer.json)|
|[重建的轴相位能否替代实测相位](measurement/HARDWARE_PHASE_SUBSTITUTION.md)|[登记](../experiments/hardware-phase-substitution.json)|[归档](../results/hardware-phase-substitution.json)|
|[参照尺度核验与齿轮箱故障定位](measurement/HARDWARE_GEARBOX_REFERENCE.md)|[登记](../experiments/hardware-gearbox-reference.json)|[归档](../results/hardware-gearbox-reference.json)|
|[少量独立轴角读数能修复什么](measurement/HARDWARE_SPARSE_REFERENCE.md)|[登记](../experiments/hardware-sparse-reference.json)|[归档](../results/hardware-sparse-reference.json)|
|[判定重建参照是否足以作出同一个判断](measurement/HARDWARE_TASK_MARGIN.md)|[登记](../experiments/hardware-task-margin.json)|[归档](../results/hardware-task-margin.json)|
|[独立装置上的定向读数选择](measurement/HARDWARE_VIBROBOX_TASK_SAMPLING.md)|[登记](../experiments/hardware-vibrobox-task-sampling.json)|[anchors](../results/hardware-vibrobox-task-anchors.json) · [calibration](../results/hardware-vibrobox-task-calibration.json) · [predictions](../results/hardware-vibrobox-task-predictions.json) · [report](../results/hardware-vibrobox-task-report.json)|
|[根据当前振动选择读数时刻](measurement/HARDWARE_VIBROBOX_TRAJECTORY_SAMPLING.md)|[登记](../experiments/hardware-vibrobox-trajectory-sampling.json)|[predictions](../results/hardware-vibrobox-trajectory-predictions.json) · [report](../results/hardware-vibrobox-trajectory-report.json) · [timing](../results/hardware-vibrobox-trajectory-timing.json)|

## 给定成对读出后的误报优化（7 项）

[如何不用逐次真值建立参照](../docs/PAIRED_READOUT_REFERENCE.md)仍是研究自身观测的入口。下列实验转而研究读数机制给定后，正常过程的选择、证书发布时间和检出要求如何改变误报界。在这些实验里，证书可以由分析者按给定规则算出，无须证明装置自己形成了预测结构。

|实验报告|方案|结果|
|---|---|---|
|[读出规律已知时，短窗口能达到多低的误报](error-bounds/PAIRED_READOUT_INFORMATION_FRONTIER.md)|[登记](../experiments/paired-readout-information-frontier.json)|[归档](../results/paired-readout-information-frontier.json)|
|[正常率漂移与共享噪声的不同代价](error-bounds/PAIRED_READOUT_TOLERANCE.md)|[登记](../experiments/paired-readout-tolerance.json)|[归档](../results/paired-readout-tolerance.json.gz)|
|[发布时刻也是取证机制的一部分](error-bounds/PAIRED_READOUT_OPTIONAL_TIMING.md)|[登记](../experiments/paired-readout-optional-timing.json)|[归档](../results/paired-readout-optional-timing.json)|
|[覆盖多个正常过程时的误报下界](error-bounds/PAIRED_READOUT_COMPOSITE_POWER.md)|[登记](../experiments/paired-readout-composite-power.json)|[归档](../results/paired-readout-composite-power.json)|
|[同时覆盖多个正常过程是否额外增加误报](error-bounds/PAIRED_READOUT_DETERMINISTIC_COMPOSITE.md)|[登记](../experiments/paired-readout-deterministic-composite.json)|[归档](../results/paired-readout-deterministic-composite.json)|
|[只按历史选择正常率的对抗性复验](error-bounds/PAIRED_READOUT_ADAPTIVE_RESTORATION.md)|[登记](../experiments/paired-readout-adaptive-restoration.json)|[归档](../results/paired-readout-adaptive-restoration.json)|
|[自适应正常过程能否抬高所有规则的误报下界](error-bounds/PAIRED_READOUT_ADAPTIVE_CERTIFICATE.md)|[登记](../experiments/paired-readout-adaptive-certificate.json)|[归档](../results/paired-readout-adaptive-certificate.json)|

## 仍留在主线的反例

- [四水箱反馈模拟](../docs/EXTERNAL_FEEDBACK.md)未达到事前门槛，直接限制了“能按反馈试探就会明显加快辨识”的解释。
- [实体三水箱的回顾性审核](../docs/PHYSICAL_EVIDENCE_AUDIT.md)检验同一记录是否合并了必须区别的情况。相关的双漏、时间对齐和稀疏时标研究保留在原位。这段记录不能证明装置内部形成或使用了模型。

其余辅助理论和跨装置对照从[历史研究路线](../docs/RESEARCH_HISTORY.md)与[分类证据](../docs/EVIDENCE_DETAILS.md)查阅，不计为原问题的独立成功次数。

## 复验与旧链接

报告已移至本目录，旧的 `docs/文件名.md` 保留跳转，亦可查[移动前的原文](https://github.com/zhixuanlyu-beep/Local-Self-Modeling/tree/b5d2814952f361eea9b96450573b3fb2aafeae91/docs)。从**仓库根目录**执行各报告末尾的命令。表中链接指向原方案和主要输出，报告内还可查校准、冻结预测、数据来源和失败门槛。

不移动代码、登记文件和结果，也不重算历史哈希。例如[轴承输入清单](../experiments/hardware-task-margin-inputs.json)与[成对读出方案](../experiments/paired-readout-composite-power.json)同时锁定了输入路径和 SHA-256，[论文审核器](../local_self_modeling/manuscript_audit.py)也按原路径读取证据。归档不取消任何回归或原始数据检查。若[原始数据](../docs/HARDWARE_INPUTS.md)无法取得，只能报告对应复验受阻，不能把已有输出当作重放通过。
