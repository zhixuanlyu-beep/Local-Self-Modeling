# 实测运动发生时，低载荷估计是否可靠

上一轮机器臂记录发现，两次合格读出之间仍可有力载荷越界。本轮用汉诺威莱布尼茨大学的实体平行机器人记录，把同一日志中的指令、实测速度、估算力和独立测力分开。要检验的是，当内部估算一直判断载荷较低时，设备是否仍在承受超过该阈值的载荷并发生实际运动。[上轮的载荷保持结果](HARDWARE_WRENCH_RETENTION.md) · [实体机器人数据](https://doi.org/10.25835/6khpt790) · [装置及测力来源](https://doi.org/10.1109/IROS55552.2023.10342345) · [预登记](../../experiments/hardware-motion-load-overlap.json)

接触分类档案的说明列出传感器外力矩字段，但两份 CSV 实际只含估算外力和实测电机力矩，看不到独立的接触测力。分析用的是同一项目的力回归档案，其中确有独立力传感器测得的分量、投影到基坐标的分量、同坐标的观察器估计、实测速度和目标位置。投影使用机体几何，底层力通道仍来自独立传感器。用平面力的模长，避免把力与力矩相加。[分类归档的实际表头](https://data.uni-hannover.de/en/dataset/datasets-for-classification-and-regression-in-human-robot-interaction-with-parallel-robots/resource/def3fcb3-d029-4564-9bd6-83cf37739e14) · [用于分析的回归归档](https://data.uni-hannover.de/en/dataset/datasets-for-classification-and-regression-in-human-robot-interaction-with-parallel-robots/resource/87fb1ea7-ce32-479f-a41c-67429bf45e56)

## 可辨认的是运动与载荷重叠

公开序列由时间归零切为九次运行；各运行内部记录每 1 毫秒递增。每个发生接触的连杆用中点位置校准，把其余两个位置留出。在长度为 50 个采样点的非重叠窗内，如果估算力始终低于阈值减 0.5 N，称为内部低载荷。用独立测力高于阈值加 0.5 N 和实测速度至少为 5 mm/s 的重叠，查找至少三个连续采样点。0.5 N 只是预设分离余量，阈值是回放判据。目标位置的差分速度仅作独立对照。

若同一窗的力与速度序列之间允许一个共同的整数采样偏移 $d$，记 $K(d)$ 为满足两项条件的最长连续采样串。在仅有已登记偏移集合 $D$ 的模型下，这个量的锐下界与锐上界分别是 $\min_{d\in D}K(d)$ 和 $\max_{d\in D}K(d)$。每个候选偏移给出一条完整的可行对齐，所以两端都可达到。若要判定重叠是否至少持续 $k$ 个采样点，肯定成立当且仅当锐下界至少为 $k$，可能成立当且仅当锐上界至少为 $k$。例如实际运动覆盖三个时点而高载荷只有一个时点，载荷可向前或向后偏移一格。每个偏移都能发现重叠，但没有一个固定行在所有偏移下都成立。先逐行做最坏偏移再相交，会丢掉整个事件在所有候选中依然存在的证据。此前曾用共享的失效时刻界定不同窗口的先后关系，这里共享的是两条序列之间的偏移。[共享时间解释的前例](../../docs/HARDWARE_ACTION_CLOCK_QUALIFICATION.md)

这里的 ±1、±2、±5 毫秒是敏感性模型。档案没有提供跨通道采集延迟校准，因此不能断言实际偏移一定在这些范围内。连续三个采样点也不宣称采样点之间的连续载荷已知。

## 为何仍缺执行联锁的证据

实际速度确认了设备在测量网格上的运动，不能单凭它判定是控制器驱动、接触引起的运动，还是先前命令的延续。电机力矩、参考位姿与同一行的时间值也没有给出某次许可实际生效的触点。一个控制器可以较早提交一个与当前保持值相同的设定，另一个可以稍后提交同一设定，二者的目标、运动、力矩和载荷记录都可相同。若独立高载荷落在两次提交之间，关于「载荷是否先于该提交」的答案相反。这个反例不改变实测重叠结果，却限制了这些记录能支持的执行结论。

## 冻结留出结果

三个中点校准工况共 44,003 个采样点，随后才读取六个留出工况的值，共 95,756 个采样点。在所有九个运行中，目标的平面位置整段保持不变，却都记录到了超过阈值的实际运动。用目标差分作为运动信号时，所有比较的重叠计数均为零。

| 留出工况 | 10 N 的内部低载荷窗 | 10 N 稳健重叠，±5 采样点 | 20 N 内部低载荷窗 | 20 N 稳健／可能重叠，±5 采样点 |
| --- | ---: | ---: | ---: | ---: |
| 连杆 2，位置 0.25 | 113 | 5 | 261 | 1 / 1 |
| 连杆 2，位置 0.75 | 112 | 0 | 209 | 0 / 0 |
| 连杆 4，位置 0.25 | 102 | 0 | 227 | 0 / 3 |
| 连杆 4，位置 0.75 | 42 | 0 | 126 | 0 / 1 |
| 连杆 6，位置 0.25 | 232 | 0 | 452 | 0 / 0 |
| 连杆 6，位置 0.75 | 59 | 0 | 146 | 9 / 13 |

10 N 主检验只有一条留出运行观察到稳健的漏报重叠，低于要求的两条，保留整体未通过。在该运行的 3000–3050 毫秒窗口内，内部估计最大值为 8.23 N，独立测力最大值为 11.38 N。最不利偏移下仍有 35 个连续采样点同时满足高载荷和实测运动条件。20 N 结果是预登记的敏感性分析。在连杆 4、位置 0.25 的记录中，零偏移可确认三个窗口，±5 个采样点时三个均退为可能。连杆 6、位置 0.75 的对应计数从 11 个确定下降为 9 个确定，同时可能计数变为 13 个。不同阈值和时窗使用同一批记录，不作为额外独立试验。[冻结校准](../../results/hardware-motion-load-overlap-calibration.json) · [完整留出](../../results/hardware-motion-load-overlap.json)

主实现逐个偏移扫描连续样本。标准库核查器从原始 CSV 用连续索引分组独立重算全部九条运行、108 个设定。下一次实体联锁验收需要记录能与动作标识对应的实际生效触点、测力采样和状态保持结束信号，并用独立时间源测定通道偏差。现有档案验证了运动中确有超出回放阈值的载荷，也量化了部分结论对偏移的敏感性。

~~~bash
src='https://data.uni-hannover.de/dataset/9de10f70-364b-4d90-9651-d891dbb7d918/resource'
curl -fLS "$src/87fb1ea7-ce32-479f-a41c-67429bf45e56/download/regression_location_force.zip" -o /tmp/hannover-force.zip
curl -fLS "$src/def3fcb3-d029-4564-9bd6-83cf37739e14/download/classification_type.zip" -o /tmp/hannover-classification.zip
python -m local_self_modeling.hardware_motion_load_overlap_study verify --force /tmp/hannover-force.zip --classification /tmp/hannover-classification.zip
python -c 'from local_self_modeling.manuscript_audit import audit_motion_load_overlap; print(audit_motion_load_overlap("/tmp/hannover-force.zip", "/tmp/hannover-classification.zip"))'
~~~

后续电机试验用同一逻辑分析仪记录电气输入与机械位置变化，仍保留了机械反馈的分辨率边界。[同钟门极与转子证据](HARDWARE_MOTOR_GATE_RETENTION.md)
