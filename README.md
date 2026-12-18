# Local Self-Modeling · 局部规则下的自我模型

**一个系统怎样从自身运行中学会预测自己的行为？在什么条件下，它一定会学会？**

想象一个开关，旁边有两个按钮。每个按钮的作用固定：要么翻转开关，要么什么都不做。系统起初不知道哪个按钮管用。如果它只按过左键，而且始终没看到变化，那么「只有右键能翻转」和「两个键都无效」仍然无法区分。再按一万次左键也一样。

[首版实验](docs/RESEARCH.md)让控制器把两个按钮各试一次，记下前后状态，再冻结记忆。8 个完整案例中，它对没试过的「状态与按钮」组合做了 16 次预测，全部正确。怎样知道控制器真的用了记忆？在只有一个按钮有效的 4 个案例里，保持开关和经历不变，只交换记忆里两个按钮的作用，成功翻转就从 **4 次变成 0 次**。

## 新进展 · 知道该怎么做时，机会还在吗？

[不可逆行动与自我模型的形成](docs/IRREVERSIBLE_SELF_MODEL.md)解释了 44 个一次性机会为什么会失去控制保证，并给出了能把两种任务要求分开的双向反例。全零原生学习器同样训练 10 次，重复更新编码答对 4/8，第二遍改为更新解码答对 8/8。[独立算法核查与五项复验](docs/SELF_MODEL_REPRODUCTION.md)

[三个与四个候选的分界](docs/SUPPORT_INFORMATION.md)给出一个更细的问题。每步只告诉控制器哪些机制还没被排除，什么时候会损失控制能力？

## 从这个例子往下拆

1. **一定要认全自己吗？** 只要还分不开的情况对每个后续问题都有共同的正确行动，就不必认全。换成三路各自可能反转的命令，冻结后才知道要用哪一路，又不准补测，保证全对至少要区分 8 种记录；只问第一路，2 种就够。[任务与记忆](docs/TASK_FORMATION.md) · [容量实验](docs/SELF_MODEL.md#五改变规模和局部编码)
2. **不直接给候选表，也不能复位呢？** 若被控部分（下文称“身体”）的转移和反馈确定，控制器又知道状态数上限，就能自己列举候选，沿一条轨迹学会预测接下来会怎样。但试探可能让两种身体进入相同处境，过去没选的分支就未必还能辨认。[复位学习](docs/TASK_DISCOVERY.md) · [连续轨迹](docs/TASK_LIVE.md)
3. **只奖励行动成功，模型就会自己长出来吗？** 在一张有限的局部变化图上，严格要求每步变好，空白起点一步也走不出。允许同分移动后，16,384 个起点都有成功路径，但只有 60 个起点能保证无论怎么走都达到满分。其他起点可能一直绕圈。[路径和反例](docs/SELF_MODEL.md#二局部变化何时产生模型)
4. **只告诉它成败，而且按钮会变呢？** 身体稳定后，主动补试遗漏项可以恢复；外界若已保证循环覆盖，系统也能被动学会。旧经验与新经验混在一起时，它可能先给出错误判断，再撤回重学。[主动和被动](docs/ACTIVE_OUTCOMES.md) · [误判与撤回](docs/GOAL_RELATION.md)
5. **学到的东西能换个任务用吗？** 在原生交互组合子网络中，32 个双任务结构都完成了新的联合行动。但其中 26 个同时翻转两个内部节点，联合结果仍全对：两处错误恰好抵消。只看最后的分数会漏掉它们。[冻结迁移与单点干预](docs/NATIVE_LEARNED_MODELS.md)

**「想成功就必须记住什么」和「运行下去一定能学到什么」是两道题。** 前者取决于任务，后者还取决于能观察什么、如何探索、记录能否留下。这些小系统给出有条件的答案，不证明任意复杂系统都会产生自我模型。

## 继续拆前提

[研究历程](docs/RESEARCH_JOURNEY.md)逐项说明哪些条件真的撤掉了，哪些只是换了形式。例如，不给候选表，仍可能预先给了状态数上限；不提供直接读数，仍可能规定了反馈含义。检验时先找两种经历：对系统来说一模一样，下一步却要它做出相反的选择。

本轮做了三组对照：[反馈与正确命令](docs/PROTOCOL_ABLATION.md) · [形成、调度与局部改动](docs/FORMATION_ABLATION.md) · [汇总读数与一位记忆](docs/EVIDENCE_ABLATION.md)。[研究历程末节](docs/RESEARCH_JOURNEY.md#8-本轮撤掉了什么)说明每组结论仍依赖什么。

[简短回答](docs/ANSWER.md) · [证明](docs/SELF_MODEL.md) · [研究计划](docs/RESEARCH_PROGRAM.md) · [五阶段验收](docs/MILESTONES.md) · [分类证据](docs/EVIDENCE_INDEX.md) · [旁支实验归档](archive/README.md)

## 复现

从仓库根目录执行，Python 3.11+，以下三项只用标准库，依次核对开关、记忆容量和局部变化实验：

```sh
python -m local_self_modeling verify results/v1.json
python -m local_self_modeling verify --study late-capacity results/late-capacity.json.gz
python -m local_self_modeling verify --study local-emergence results/local-emergence.json.gz
```

[完整复现命令、原生依赖与数据要求](docs/REPLAY.md) · [历史命令](docs/HISTORICAL_LINKS.md) · [实测记录能证明什么](docs/PHYSICAL_EVIDENCE_AUDIT.md)
