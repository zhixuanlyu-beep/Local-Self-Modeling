# 证据分类

[原生查询环](NATIVE_QUERY_RING.md)给出 261,632 个合法输入组合的核验与两种归约顺序的完整环路和反转实验。

[八单元原生闭环](NATIVE_EIGHT_LOOP.md)在两种顺序下逐对检查原生归约，长程另有 96 条完整输入的组合核验。

[五单元原生闭环](NATIVE_COMPACT_LOOP.md)分别给出全零起步的实际归约、反转后的否决与恢复，以及 96 条长程输入的组合复验。

- [路线形成与冻结](QUERY_POLICY.md)、[单次成败与标志清除](CYCLE_RECEIPTS.md)、[切换阈值的推断](CYCLE_INFERENCE.md)覆盖一般条件、循环反例与新任务顺序的复验。 [未访问循环](CYCLE_COMPONENTS.md)给出任意初始表的全局判据。 [跨任务证据与回退](CYCLE_INTERSECTION.md)给出稳定性证明与预算内退步。

- [局部端口轮换](LOCAL_ROTORS.md)给出小图全状态、完整联合域和查询图的检验。

- [查询取得和迁移](QUERY_ACQUISITION.md)覆盖 3,424 个任务组合、反转以及跨电路调用。

- [变长查询](QUERY_LANGUAGE.md)覆盖 214 个成功程序的有限输入与未训练任务，保留十万顶点截断和补验。

- [逐项保留成功](ACTIVE_MONOTONE.md)给出 28 单元以上的全保护进展定理及两版各 1,412 条路径。 [共享首步函数](MONOTONE_SHARING.md)把充分宽度降至 22，保留两个版本的空间耗尽见证。 [分支压缩](MONOTONE_FOLD.md)进一步降至 20，含共用发布节点时的反例。 [原位改写](MONOTONE_INPLACE.md)覆盖 19 单元及无空位的情形。 [六节点编码](MONOTONE_DECODER.md)支持[18 单元全保护形成](MONOTONE_EIGHTEEN.md)。 [五节点下界](MONOTONE_FIVE.md)给出需要六节点的 12 张命令表。
- [可变写入接线](MUTABLE_PERMISSION.md)覆盖 1,152 条双段轨迹、16 种编辑判据和 4,096 类冻结重启状态。[无否决重启证书](ROUTE_RESTART_BOUND.md)判定全部组合，保留原来未判定的 150 类和两种扩宽反例。

- [从空白形成许可](PERMISSION_ORIGIN.md)包含两类写入定理、50,625 种随机去向组合、窗口函数计数、固定回执对照及 1,344 条双段轨迹。

- [五单元逐地址许可的充要条件](EROSION_PERMISSION_BOUND.md)区分任意初态与空白可达性，收录阴性搜索结果和 206,016 条编辑的封闭证书。

- [同一窗口位控制预测削弱](ACTIVE_CELL_EROSION_MAP.md)收录逐地址放行的充分条件、两处必要性反例、三步搜索、完整封闭转移图与 960 对首次清除干预。

- [原生四位预测保护](NATIVE_COMPACT_FORECAST.md)区分全输入布尔等价、实际归约、状态改写子序列与反转邻域证据。[端口证书](NATIVE_COMPACT_FORECAST.md#从布尔门到原生端口的组合证明)核验宏展开与每块归约成本。

- [小容量预测保护](ACTIVE_CELL_COMPACT.md)给出更新概率、状态位数、两批种子与确定性等待下界。[状态触发的削弱](ACTIVE_CELL_EROSION.md)对照 576 条轨迹和永不削弱的封闭失败区域。

[规则自主形成、原生全宽恢复与持续目标清单](RULE_ORIGIN.md) · [连续恢复与五单元界](ACTIVE_LIFETIME.md) · [从空白形成与奇偶编码](ACTIVE_PERSISTENCE.md)

- [不停机回放](ACTIVE_CONTINUATION.md)与[可变保持表](CONTINUING_GATE.md)分别检验首次命中后的持续性、错误吸收与反转恢复。
- [对称竞争](HOLD_COMPETITION.md)与[历史窗口](HOLD_RECURRENCE.md)检验解除保持所需的信息，保留反向参考、单一间隔和永久错误锁定路径。
- [任务换序](HOLD_SCHEDULE.md)按回执间距分类全部 16! 种排列，给出每轮可变排列下的记忆范围和编辑次数证明。
- [同质电路持续形成](ACTIVE_CELL_HOLD.md)核验五、八单元在部署反转前后的完整构造路径、冻结干预和随机失败记录。
- [同预算配对比较](ACTIVE_CELL_PAIRED.md)检验硬性保护、随机放行和保持表状态放行，包含两条随机形成与恢复见证。
- [反转时清空](ACTIVE_CELL_CARRY.md)在九个首段稳定起点上分别干预电路和保持状态，保留四组对齐的反事实轨迹摘要。[后续全因子干预](ACTIVE_CELL_CARRY.md#拆开保持状态)单独检验四种状态。
- [预测保护](ACTIVE_CELL_FORECAST.md)穷举保护表行为，复验有限强度、不可撤销反例和五单元随机恢复。[固定对照](ACTIVE_CELL_FORECAST.md#固定全保护能否解释命中)核对首次保留决定分歧。[清零与单次决定干预](ACTIVE_CELL_FORECAST.md#预测表和首次否决分别起了什么作用)核验预测强度和单次否决的作用。[强度干预](ACTIVE_CELL_FORECAST.md#正强度的大小是否必要)在同一批起点比较九种条件。
- [第二步输出的复用](ACTIVE_SECOND_TICK.md)给出 18 单元的充分界、发布时序和边界分支核验。
- [首步用途的复用](ACTIVE_REUSE.md)覆盖无空闲位置的边界情形，给出 19 单元充分界及 1,664 个核验起点。
- [固定宽度进展定理](ACTIVE_WIDTH.md)给出逐轮替换下的充分宽度、路径上界和 1,024 个复验起点。
- [逐轮保护的解除条件](ACTIVE_SHADOW.md)给出两个备用单元的构造及 512 条完整路径。
- [五单元永久失败反例](ACTIVE_COMPONENTS.md)核验从空白到封闭分量的路径、目标前选择和逐项干预。
- [联合保护](JOINT_PROTECTION.md)逐点判定全保护和前缀保护的概率一成功区域，给出永久失败的结构判据。
- [撤掉总分](ACTIVE_RECEIPTS.md)、[内部选择保护](ACTIVE_PROTECTION.md)与[持续锁存](ACTIVE_LATCHES.md)比较同质材料的有限预算表现、同历史干预和最终形成条件。
- [下一阶段的联合形成证据](NEXT_STAGE.md)汇集全部联合结构、形成代价、统一单元失败、原生变化、结构复用和认识边界。
- [核心论文](SELF_MODEL.md)对应[局部形成](../results/local-emergence.json.gz)、[自由节点](../results/free-cells.json.gz)、[原生连续运行](../results/native-cycle.json.gz)与[容量下界](../results/late-capacity.json.gz)四份归档。
- [只看行动成败的连续学习](OUTCOME_MEMORY.md)比较去重、允许重复和静态表，给出全配置判据与 24 种冻结编码。
- [逐次主动探索](ACTIVE_OUTCOMES.md)比较主动补缺、随机选择与外部任务覆盖，给出先验对证据量和恢复时间的影响。
- [目标关系学习](GOAL_RELATION.md)从成败推断目标间是否需要相反命令，检查失配撤回和重建。
- 起源与必要性见[起源](ORIGIN.md)、[端口装配](FRAMEWORK.md)、[形成判据](TASK_FORMATION.md)及[连续学习](TASK_LIVE.md)。
- [原生连续运行的闭合证明与恢复反例](NATIVE_CYCLE_CLOSURE.md)覆盖全部 96 个单轮输入和 863 种局部接线。
- [连续接入与进展](NATIVE_OVERLAP.md)区分回执就绪、后台清理和扣留目标时的停滞。
- [固定单元池](NATIVE_BOUNDED.md)检验回收、容量预留、推迟清理的增长反例和跨轮保持。
- [原生接入许可](NATIVE_CREDITS.md)验证局部回执能否代替全局容量判断，以及虚假释放何时破坏保证。
- [原生成败学习与联合迁移](NATIVE_LEARNED_MODELS.md)比较显式命令表和原生关系更新，检验新任务是否实际调用冻结的内部状态。
- 原生机制见[形成](FRAMEWORK_NATIVE_FORMATION.md)、[探索](FRAMEWORK_NATIVE_EXPLORATION.md)、[恢复](FRAMEWORK_NATIVE_RECOVERY.md)和[归因](FRAMEWORK_NATIVE_ATTRIBUTION.md)。
- 证明范围见[系统条件](CONDITIONS.md)、[研究验收](RESEARCH_CLOSURE.md)与[证据账本](CLAIM_LEDGER.md)。
- [独立物理记录的解码上界](PHYSICAL_EVIDENCE_AUDIT.md)复用既有实测数据，区分冻结标记、事后解码和机内干预。
- 辅助理论、外部实验、硬件与失败记录保留在[原入口](HISTORICAL_LINKS.md)、[逐项结论与复验链接](EVIDENCE_DETAILS.md)和[历史研究路线](RESEARCH_HISTORY.md)。
