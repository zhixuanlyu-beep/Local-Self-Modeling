# Local Self-Modeling · 局部规则下的自我模型

一个系统如何从自身运行中形成关于自身的模型？在什么条件下，局部运行必然产生这种能力？

这里用可穷举的小系统检验三个问题。行动结果能否筛选出预测结构，哪些探索规则保证形成，以及身体改变后系统如何发现和修正错误。判断依据包括目标公开前的预测、冻结后能否复用，以及单独改动内部信号是否改变实际行动。

[原问题的回答](docs/ANSWER.md) · [核心论文与证明](docs/SELF_MODEL.md) · [研究路线](docs/RESEARCH_PROGRAM.md) · [分类证据索引](docs/EVIDENCE_INDEX.md)

[五阶段验收与证据边界](docs/MILESTONES.md)

## 主要发现

- **四位二次操作的最坏总学习成本有精确分界点。** 在固定未知编码、回执可靠且允许任务重复的条件下，前七项每多一项增加 15 次试探，第八项增加 14 次，再往后每项增加 13 次。结论由 988 类历史状态上的查询树上下界共同确定。[证明与计算证书](docs/QUADRATIC_FOUR.md)

- **区分了全部身体状态，学习下一项操作仍可能毫无节省。** 四位系统允许任意二次操作时，前五项最坏共需 75 次试探。如果二位相互作用必须经过同一个中心点，五项只需 68 次。两者长期每增加一项的最坏成本都稳定为 13 次。[短期与长期的证明、反例和复验](docs/INTERACTION_HORIZON.md)

- **一项操作学得准确，仍可能无法代替身体坐标。** 四位系统中，已知一个身体坐标能把学习任意二次操作的最坏试探次数从 15 降到 14。一张同样把地址平分为两组的二次操作表却未必能省下这一次。误当作坐标会在给出的反例中错两处。[非线性迁移的精确代价与反例](docs/INTERACTION_TRANSFER.md)

- **已有模型能省多少试探，取决于它能解释哪些身体差异。** 三位身体采用固定未知编码，新操作为未知仿射函数。已知 0、1、2、3 个独立坐标时，最坏分别需要 7、6、5、4 次成败回执。连续任务中，先学一位从第 8 项起就比从零开始更省。原生网络从四次成败学出新规则，复用旧表时 256 次仿射留出行动全部成功，非线性对照只成功一半。[一般证明、在线算法和干预](docs/TRANSFER_COST.md)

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

在仓库根目录使用 Python 3.11 或更新版本。以下十项只依赖标准库。已有归档可直接 verify，run 会重写指定文件。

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
python -m local_self_modeling run --study transfer-cost --output results/transfer-cost.json.gz
python -m local_self_modeling verify --study transfer-cost results/transfer-cost.json.gz
python -m local_self_modeling run --study transfer-sequence --output results/transfer-sequence.json.gz
python -m local_self_modeling verify --study transfer-sequence results/transfer-sequence.json.gz
python -m local_self_modeling run --study interaction-transfer --output results/interaction-transfer.json.gz
python -m local_self_modeling verify --study interaction-transfer results/interaction-transfer.json.gz
python -m local_self_modeling run --study interaction-horizon --output results/interaction-horizon.json.gz
python -m local_self_modeling verify --study interaction-horizon results/interaction-horizon.json.gz
PYTHONPATH=tests python -m unittest test_origin test_framework test_task_live test_task_formation test_formation test_local_emergence test_native_cycle_closure test_native_overlap test_native_bounded test_native_credits test_outcome_memory test_active_outcomes test_goal_relation test_native_learned_models test_transfer_cost test_interaction_transfer test_interaction_horizon
```

四位二次任务的计算证书另用 C++17 检查查询树，需要支持 OpenMP 的 g++。复验归档无需安装图计算库。[从头重建的环境和步骤](docs/QUADRATIC_FOUR.md#五复验和重建)

```sh
sh scripts/verify_quadratic.sh
python -m unittest discover -s tests -p 'test_quadratic_four.py'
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
python -m local_self_modeling run --study native-transfer-cost --upstream ../local-native-computing --output results/native-transfer-cost.json.gz
python -m local_self_modeling verify --study native-transfer-cost --upstream ../local-native-computing results/native-transfer-cost.json.gz
```

按[原始数据获取和依赖说明](docs/PHYSICAL_EVIDENCE_AUDIT.md#复验)准备三水箱压缩包后，可一次执行全量单元测试、18 份主线归档复验、四位计算证书检查、三项原始数据回放和解码审核。仅复验有限系统及原生 IC 时可运行第一条。

```sh
sh scripts/verify_core.sh ../local-native-computing
sh scripts/verify_milestones.sh ../local-native-computing /tmp/workneh-tanks.zip
```

[历史复现命令与研究入口](docs/HISTORICAL_LINKS.md) · [原生框架](https://github.com/zhixuanlyu-beep/local-native-computing/tree/75e2201b4bbbf484ed2bb2260581b9b8ae8368e6)
