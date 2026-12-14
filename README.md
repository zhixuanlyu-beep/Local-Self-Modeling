# Local Self-Modeling · 局部规则下的自我模型

[全保护形成的新界](docs/MONOTONE_EIGHTEEN.md)证明在固定部署下，18 个单元已足以从任意程序逐步形成满分，且每一步都保住已成功的任务。

[路线如何从失败中形成](docs/QUERY_POLICY.md)区分持续试错和冻结后复用。[单次成败](docs/CYCLE_RECEIPTS.md)与[未知切换周期](docs/CYCLE_INFERENCE.md)检验控制器能否自己调整失败记录的保留时间。

[逐位置轮换出口](docs/LOCAL_ROTORS.md)无需预先排好全局路线，在有解的连通无向图上保证取得和恢复。

[冻结后的可变时长查询](docs/QUERY_LANGUAGE.md)给出全部 214 个成功程序的迁移边界。一个五单元电路可用不超过九位的查询串执行全部 16 种二元布尔效应。

[固定宽度下逐项保留成功](docs/ACTIVE_MONOTONE.md)证明，至少 28 个单元时，任意起点都能在 200 次局部编辑内达到满分，沿途不丢失任何已有成功。

[冻结接线重启判据](docs/ROUTE_RESTART_BOUND.md)判定五单元全部 4,096 类组合，并把可变接线的编辑条件推广到任意至少五个单元。

[写入接线何时必须允许修改](docs/MUTABLE_PERMISSION.md)给出 16 种局部判据的分类、一次改接的因果干预和冻结后的迁移边界。

[许可如何从空白形成](docs/PERMISSION_ORIGIN.md)比较按反馈、随机与窗口写入，给出两类写入规则的充要条件。

[五单元预测削弱的精确条件](docs/EROSION_PERMISSION_BOUND.md)给出逐地址的形成保证、四个必要条件和可复验的永久失败区域。

[原生查询控制器](docs/NATIVE_QUERY_RING.md)用十位寄存器走遍全部 1,022 个查询串，并在效应反转后依靠行动回执重新取得可用查询。

[八单元原生闭环](docs/NATIVE_EIGHT_LOOP.md)保留了提前发布的失败装配，给出从空白形成、反转后连续否决和四次改写恢复的实际归约。

[五单元原生闭环](docs/NATIVE_COMPACT_LOOP.md)分别给出全零起步的实际归约、反转后的否决与恢复，以及 96 条长程输入的组合复验。

[规则自主形成、原生全宽恢复与持续目标清单](docs/RULE_ORIGIN.md) · [连续恢复与五单元界](docs/ACTIVE_LIFETIME.md) · [从空白形成与奇偶编码](docs/ACTIVE_PERSISTENCE.md)

一个系统如何从自身运行中形成关于自身的模型？在什么条件下，局部运行必然产生这种能力？

这里用可穷举的小系统检验三个问题。行动结果能否筛选出预测结构，哪些探索规则保证形成，以及身体改变后系统如何发现和修正错误。判断依据包括目标公开前的预测、冻结后能否复用，以及单独改动内部信号是否改变实际行动。

[原问题的回答](docs/ANSWER.md) · [核心论文与证明](docs/SELF_MODEL.md) · [研究路线](docs/RESEARCH_PROGRAM.md) · [分类证据索引](docs/EVIDENCE_INDEX.md)

[五阶段验收与证据边界](docs/MILESTONES.md) · [联合形成、探索与原生重组的新证据](docs/NEXT_STAGE.md) · [计划复核与补验](docs/NEXT_STAGE.md#对原计划的复核)

## 主要发现

[取消首次满分停机](docs/ACTIVE_CONTINUATION.md)后，逐轮替换保护在宽度至少 18 时以概率一反复经历满分与空白。[四位保持表实验](docs/CONTINUING_GATE.md)表明，一次只观察一个成败位也能形成稳定正确行为，该版本依赖外加的持续失败扰动。[对称竞争](docs/HOLD_COMPETITION.md)撤掉了这项扰动。[可变历史窗口](docs/HOLD_RECURRENCE.md)进一步省去了额外试探，在指定任务顺序下以概率一正确稳定。[同质电路持续实验](docs/ACTIVE_CELL_HOLD.md)将这一保证扩展至五单元及以上，但五、八单元的随机对照在预算内均未稳定满分。[配对比较与状态放行](docs/ACTIVE_CELL_PAIRED.md)在更长预算下获得八单元从空白形成并在反转后恢复的随机见证。[反转时的配对清空](docs/ACTIVE_CELL_CARRY.md)显示，旧结构在不同轨迹中既能促进也能阻碍恢复。[可撤销的预测保护](docs/ACTIVE_CELL_FORECAST.md)把保护范围交给试改回执训练，五单元和八单元都出现了从空白稳定执行并在反转后恢复的随机轨迹。[小容量实验](docs/ACTIVE_CELL_COMPACT.md)将预测表缩至四位。[原生 IC 复验](docs/NATIVE_COMPACT_FORECAST.md)逐步检查预测与更新，保留了未改写的实际前缀和全部改写子序列。

[固定宽度下的形成保证](docs/ACTIVE_SECOND_TICK.md)证明，在逐轮替换保护并独立均匀提出局部变化时，18 个或更多同质单元从任意程序最终以概率一形成。证明利用任务时序腾出内部位置，不要求预留空白节点。最小充分宽度仍未知。

[五个同质单元能从空白进入永久失败区](docs/ACTIVE_COMPONENTS.md)。只错两项时，保护连续前缀把系统限制在 63 个程序之内，允许等分替换后仍被限制在 648 个程序之内。两组都没有满分出口。

[逐项保护的精确界](docs/JOINT_PROTECTION.md)解释了为什么保护每一次成功会在两个有效观测条件下各阻断 16,976 个联合起点。[同质单元的累计保护](docs/ACTIVE_LATCHES.md)检验让电路自己选择保护对象能否帮助形成，同时保留了随机选择命中更多的负结果。

- **原生网络能从成败修正预测，并用冻结预测控制新行动。** 双任务组的 32 个结构都通过联合行动，单任务组各通过一半。[原生关系学习和迁移](docs/NATIVE_LEARNED_MODELS.md)
- **目标关系可以从成败中学到，也可能因旧经验而误判。** 在允许目标改变执行条件的 16 种身体中，稳定后最多三轮双路试探能修正过期模型。[关系形成与撤回](docs/GOAL_RELATION.md)
- **主动探索何时必要，取决于外部任务会遗漏什么。** 只问第一路就无法识别第二路。主动补齐缺项能在有限步内恢复，外部循环覆盖也能做到。[逐次探索与误确认](docs/ACTIVE_OUTCOMES.md)
- **只看成败也能学会自身效应。** 若每组覆盖四个问题且身体最终稳定，不重复锁定相同命令表可保证以概率一恢复。重复记录却可能耗尽可写位置。[连续学习、超时和永久失败](docs/OUTCOME_MEMORY.md)
- **局部变化可以产生模型。** 在标准和修复观测下，各有 4 个结构仅凭行动成功取得满分。严格改善从空白起点立即停滞。允许等分移动后，全部 16,384 个起点都存在成功路径，其中 60 个起点的每一条极大路径都成功。
- **任务决定必须保存的信息。** 两路独立效应都可能在冻结后被查询时，完美行动至少需要四种可区分状态。两个节点可以联合保存一路效应，任何一个单独读出都不够。
- **模型必须能被撤回。** 原生 IC 实例在身体静默变化后会错一次，随后撤回估计。缺少回执时拒绝行动，重新取得成对回执后恢复。身体稳定且无干预时，连续缺测至多 K 轮，从错误记录恢复最多需要 K + 2 轮。[任意轮数与归约顺序的证明](docs/NATIVE_CYCLE_CLOSURE.md)
- **连续运行可以取消全网等待。** 有限窗口下，预测包就绪即可公开目标，后续轮次能与前一轮的清理重叠。[进展证明与失败对照](docs/NATIVE_OVERLAP.md)
- **可以在固定单元池中持续运行。** 交付后擦除独立的审计包，并在接入时预留目标和清理空间，原生网络只需跨轮保留三值模型。[空间上界与增长反例](docs/NATIVE_BOUNDED.md)
- **接入可以由局部回执控制。** 308 份净释放回执和一次输出交付确认共同开放许可。误报一次释放就可能提前接入。[许可网与反例](docs/NATIVE_CREDITS.md)

- **同一记录上的解码能力有上限。** 在独立三水箱留出记录中，任何只看当秒两位汇总标记的固定解码表最多答对 171/208 秒。分箱标记原样答对 193 秒，时钟对照答对 192 秒。[物理证据与限制](docs/PHYSICAL_EVIDENCE_AUDIT.md)

## 复现

在仓库根目录使用 Python 3.11 或更新版本。以下六项只依赖标准库。已有归档可直接 verify，run 会重写指定文件。

```sh
python -m local_self_modeling run --study local-emergence --output results/local-emergence.json.gz
python -m local_self_modeling verify --study local-emergence results/local-emergence.json.gz
python -m local_self_modeling run --study free-cells --output results/free-cells.json.gz
python -m local_self_modeling verify --study free-cells results/free-cells.json.gz
python -m local_self_modeling run --study outcome-memory --output results/outcome-memory.json.gz
python -m local_self_modeling verify --study outcome-memory results/outcome-memory.json.gz
python -m local_self_modeling run --study active-outcomes --output results/active-outcomes.json.gz
python -m local_self_modeling verify --study active-outcomes results/active-outcomes.json.gz
python -m local_self_modeling run --study goal-relation --output results/goal-relation.json.gz
python -m local_self_modeling verify --study goal-relation results/goal-relation.json.gz
python -m local_self_modeling run --study late-capacity --output results/late-capacity.json.gz
python -m local_self_modeling verify --study late-capacity results/late-capacity.json.gz
PYTHONPATH=tests python -m unittest test_origin test_framework test_task_live test_task_formation test_formation test_local_emergence test_native_cycle_closure test_native_overlap test_native_bounded test_native_credits test_outcome_memory test_active_outcomes test_goal_relation test_native_learned_models
```

原生运行需要上游仓库的固定提交和其 `requirements.txt` 所指定的依赖。可用稀疏检出，仅获取根目录的 Python 源码及依赖文件。以下命令从本项目根目录运行。[固定上游版本](https://github.com/zhixuanlyu-beep/local-native-computing/tree/75e2201b4bbbf484ed2bb2260581b9b8ae8368e6)

```sh
git clone --filter=blob:none --sparse --no-checkout https://github.com/zhixuanlyu-beep/local-native-computing.git ../local-native-computing
git -C ../local-native-computing sparse-checkout set --no-cone '/*.py' '/requirements.txt'
git -C ../local-native-computing checkout --detach 75e2201b4bbbf484ed2bb2260581b9b8ae8368e6
python -m pip install -r ../local-native-computing/requirements.txt
python -m local_self_modeling run --study native-cycle --upstream ../local-native-computing --output results/native-cycle.json.gz
python -m local_self_modeling verify --study native-cycle --upstream ../local-native-computing results/native-cycle.json.gz
python -m local_self_modeling run --study native-cycle-closure --upstream ../local-native-computing --output results/native-cycle-closure.json.gz
python -m local_self_modeling verify --study native-cycle-closure --upstream ../local-native-computing results/native-cycle-closure.json.gz
python -m local_self_modeling run --study native-overlap --upstream ../local-native-computing --output results/native-overlap.json.gz
python -m local_self_modeling verify --study native-overlap --upstream ../local-native-computing results/native-overlap.json.gz
python -m local_self_modeling run --study native-bounded --upstream ../local-native-computing --output results/native-bounded.json.gz
python -m local_self_modeling verify --study native-bounded --upstream ../local-native-computing results/native-bounded.json.gz
python -m local_self_modeling run --study native-credits --upstream ../local-native-computing --output results/native-credits.json.gz
python -m local_self_modeling verify --study native-credits --upstream ../local-native-computing results/native-credits.json.gz
python -m local_self_modeling run --study native-goal-relation --upstream ../local-native-computing --output results/native-goal-relation.json.gz
python -m local_self_modeling verify --study native-goal-relation --upstream ../local-native-computing results/native-goal-relation.json.gz
python -m local_self_modeling run --study native-free-transfer --upstream ../local-native-computing --output results/native-free-transfer.json.gz
python -m local_self_modeling verify --study native-free-transfer --upstream ../local-native-computing results/native-free-transfer.json.gz
```

按[原始数据获取和依赖说明](docs/PHYSICAL_EVIDENCE_AUDIT.md#复验)准备三水箱压缩包后，可一次执行全量单元测试、13 份主线归档复验、三项原始数据回放和解码审核。仅复验有限系统及原生 IC 时可运行第一条。

```sh
sh scripts/verify_core.sh ../local-native-computing
sh scripts/verify_milestones.sh ../local-native-computing /tmp/workneh-tanks.zip
```

[历史复现命令与研究入口](docs/HISTORICAL_LINKS.md) · [原生框架](https://github.com/zhixuanlyu-beep/local-native-computing/tree/75e2201b4bbbf484ed2bb2260581b9b8ae8368e6)
