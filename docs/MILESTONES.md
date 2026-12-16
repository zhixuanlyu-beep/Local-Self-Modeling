# 自我模型研究计划验收清单

本清单按[研究路线](RESEARCH_PROGRAM.md)记录可重放的证据、失败轨迹和结论边界。五阶段均已在下列范围内作出判定。复验通过表示原结论可重现，包括未达到原门槛的对照。

|阶段|已有判定与复验入口|剩余边界或工作|
|---|---|---|
|一、局部形成|[转移图和证明](SELF_MODEL.md#二局部变化何时产生模型)覆盖全部 49,152 个候选与环境组合。已区分可达、所有路径、概率一，保留断开、停滞和循环。|在声明的有限图内通过。没有从有限图推出一般复杂系统的必然性。|
|二、组织起源|[两单元实验](SELF_MODEL.md#三撤掉专用预测节点)比较早晚目标和单多任务，包含节点与通路干预。另有[在线命令表](OUTCOME_MEMORY.md)、[主动探索](ACTIVE_OUTCOMES.md)及[关系学习](GOAL_RELATION.md)。|[原生联合行动](NATIVE_LEARNED_MODELS.md)已通过双任务正例、单任务反例和内部干预。[后续原生学习](TRANSFER_COST.md)从成败推知组合权重，规则族和训练次序仍由设计者提供。|
|三、连续原生运行|[六轮实例](SELF_MODEL.md#四身体改变与原生恢复)、[组合证明](NATIVE_CYCLE_CLOSURE.md)、[重叠运行](NATIVE_OVERLAP.md)、[空间界](NATIVE_BOUNDED.md)及[局部许可](NATIVE_CREDITS.md)已复验。|[原生成败学习](NATIVE_LEARNED_MODELS.md)已逐项核验 56 行原生转移和 2,704 个双路恢复时间。宿主安装固定模块，不选择修复分支。|
|四、统一理论|[核心论文](SELF_MODEL.md)已有构造、全路径判据、信息下界、因果干预、恢复证明和认识边界。原[统计论文](MANUSCRIPT.md)独立保留。|[跨实现条件与文献边界](SELF_MODEL.md#六从一个实现到另一个实现什么结论能保留)已列出六项命题及反例。文献排他性与独立作者复现未建立。|
|五、跨机制|[规模下界](SELF_MODEL.md#五改变规模和局部编码)比较 1 至 3 路及两种编码，原生阶段已有多种局部机制。|[命令表与 IC 的同接口比较](NATIVE_LEARNED_MODELS.md)已通过。[独立物理记录](PHYSICAL_EVIDENCE_AUDIT.md)验证冻结标记的冲突下界和跨故障复用。机内自发形成与干预未获实测支持，继续暂停新增硬件。|

## 验收方式

[复现命令](../README.md#复现)列出全部主线入口。已在同一工作区复验 18 份主线归档、1 份四位计算证书和 1 份回顾性审核，均与归档一致。原生项目使用固定上游 75e2201b4bbbf484ed2bb2260581b9b8ae8368e6。各行计数单位不同，不能相加作为独立实验次数。

|研究|复验范围|
|---|---|
|local-emergence|49,152 个候选与环境组合|
|free-cells|128 次结构搜索|
|outcome-memory|96 条连续运行及两个配置域|
|active-outcomes|136 张图及连续运行对照|
|goal-relation|2,704 个身体与双路记录组合|
|late-capacity|5 个规模和查询条件|
|transfer-cost|9 种已知信息条件的最优查询策略及最坏应答|
|transfer-sequence|297 项最坏代价，4,896 对相容任务逐项在线复验|
|interaction-transfer|已知坐标和连续两项任务共 169 个最优深度条件，另有单项式结构与反例核对|
|interaction-horizon|16 种三任务搜索、32 个计数构造、2,136 对未问地址的替代编码核对|
|quadratic-four|988 类历史状态的转移及查询树价格复核，精确确定最早稳定点为第 8 项|
|native-transfer-cost|两种编码各 16 条仿射规则及 1 条非线性规则，四种干预条件|
|native-cycle|16 组运行，两种调度|
|native-cycle-closure|96 行接口表及局部交换检查|
|native-overlap|8 条重叠轨迹|
|native-bounded|8 条固定单元池轨迹|
|native-credits|8 条许可轨迹和 309 个缺失输入对照|
|native-goal-relation|56 行原生模拟转移、2,704 个组合恢复时间及 16 种关系查询|
|native-free-transfer|64 个冻结网络、2,048 次联合行动|
|physical-evidence-audit|3 个冻结接口各 256 张表，另从原始压缩包复验双漏定位、时钟对齐与稀疏回执|

全量回归命令为 `python -m unittest discover -s tests`。本轮通过 255 项。[完整复验脚本](../scripts/verify_milestones.sh)在任一归档不一致时退出。时钟对齐的原覆盖门槛仍失败，稀疏回执在共同错位时仍会误判。

## 物理证据的限制

[水箱时序记录](HARDWARE_ACTION_CLOCK_QUALIFICATION.md)无法据同一行数据判定目标到达、模型冻结和命令物理提交的精确顺序。[轴承重建](HARDWARE_TASK_MARGIN.md)检验的是传感替代是否保持诊断判断。二者都不能单独证明装置从自身结果形成模型，并在保持历史不变时因内部干预改变行动。物理验证必须单独注明真实观测、干预和缺失字段。
