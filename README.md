# Local Self-Modeling · 局部规则下的自我模型

**一个系统怎样从自身运行中学会预测自己的行为？在什么条件下，它一定会学会？**

想象一个开关，旁边有两个按钮。每个按钮的作用固定：要么翻转开关，要么什么都不做。系统起初不知道哪个按钮管用。如果它只按过左键，而且始终没看到变化，那么「只有右键能翻转」和「两个键都无效」仍然无法区分。再按一万次左键也一样。

[首版实验](docs/RESEARCH.md)让控制器把两个按钮各试一次，记下前后状态，再冻结记忆。8 个完整案例中，它对没试过的「状态与按钮」组合做了 16 次预测，全部正确。怎样知道控制器真的用了记忆？在只有一个按钮有效的 4 个案例里，保持开关和经历不变，只交换记忆里两个按钮的作用，成功翻转就从 **4 次变成 0 次**。

## 新进展 · 知道该怎么做时，机会还在吗？

[不可逆行动与自我模型的形成](docs/IRREVERSIBLE_SELF_MODEL.md)解释了 44 个一次性机会为什么会失去控制保证，并给出了能把两种任务要求分开的双向反例。全零原生学习器同样训练 10 次，重复更新编码答对 4/8，第二遍改为更新解码答对 8/8。[独立算法核查与五项复验](docs/SELF_MODEL_REPRODUCTION.md)

[三个与四个候选的分界](docs/SUPPORT_INFORMATION.md)给出一个更细的问题。每步只告诉控制器哪些机制还没被排除，什么时候会损失控制能力？

[能否撤掉主机的阶段选择？](docs/STATIONARY_FORMATION.md) 一条固定规则从任意损坏的表出发，至多五轮完整覆盖就能恢复。若更新器看不到目标编号，一条七步循环就能卡住全部 256 条候选规则。

[初值可靠，能省多少记忆？](docs/ANONYMOUS_MEMORY.md) 每个身体只能读写自己的一位记忆时，可信全零启动只需两个共享状态。初值任意时，共享状态数须随双目标代表数线性增长。[固定解码表接口的单比特修复](docs/ONE_BIT_REPAIR.md) · [即使记得全部历史，最少还会错几次？](docs/ANONYMOUS_HISTORY.md) · [共享状态再多也无法抵消的启动代价](docs/ANONYMOUS_SUFFIX.md) · [最少需要几种共享状态？](docs/ANONYMOUS_EXACT.md)

[损坏 B 位要增加多少记忆？](docs/ANONYMOUS_WALK.md) 双目标代表数 $k\ge 2B+1$ 时，容许 B 次局部位翻转恰好需要 B+2 个共享状态。[限制更新依据](docs/ANONYMOUS_ORIENTATION.md)会使全零无故障时的最小状态数从 2 提高到 k+1。

[任意初值下的记忆与错误代价](docs/ANONYMOUS_RAMP.md) 全部身体都是代表时，可用 $\lceil3k/2\rceil$ 个共享状态实现有限错误。文中给出两种关系下的精确成本和增加一个单目标身体后的失效循环。

[更新还需要读取局部位吗？](docs/ANONYMOUS_SIMULATION.md) 全部身体都能接受两个目标且共享状态数不限时，限制更新方式不会增加最少最坏错误数。转换最多将共享状态数翻倍。文中也给出部分代表时的失败循环。

[两种关系共用一次错误](docs/ANONYMOUS_OVERLAP.md) 共享记忆与局部位的初值都不可靠时，最坏错误数可控制在 $\min(n+2k,\lfloor(5n-1)/2\rfloor)$ 以内。给出了每个阈值的精确代价与达到它的训练串。

[共享初值不可信，究竟会多错几次？](docs/ANONYMOUS_EDGE_GAME.md) 对任意 $n\ge2$，每个身体都能接受两个目标时，最优最坏错误数从 $2n$ 升至 $\lfloor(5n-1)/2\rfloor$。给定任意控制表，提取器可在线性步数内找出迫使它连续犯这么多次错误的固定世界和问题串。

[可信起点的完整错误公式](docs/ANONYMOUS_MINORITY.md) n 个身体中有 k 个接受两个目标。共享初态可信时，最优最坏错误数恰为 $n+\min(n,2k)-\mathbf1_{\{n=2k\}}$。[至少一半能接受两个目标时的证明](docs/ANONYMOUS_ALIGNMENT.md)和[少于一半时的证明](docs/ANONYMOUS_MINORITY.md#2策略)都能从指定起点提取逐题可查的训练串。少于一半时，任意共享初值也达到同一最优值。

[临界点少错一次需要什么？](docs/ANONYMOUS_CRITICAL.md) 恰好一半身体能接受两个目标时，既要共享初态可信，又要允许控制器根据局部位调整更新。任一条件缺失都会多错一次。由此，任意共享初值下所有 $n\ge2k$ 的最优值都等于 $n+2k$。

[刚过半时，任意启动仍多错一次](docs/ANONYMOUS_FIRST_MAJORITY.md) 能接受两个目标的身体比其余身体多一名时，任意启动的最优值是 $4k-1$，可信启动为 $4k-2$。141 行短证书把 $S(n,k)=n+2k$ 的范围扩大到 $n\ge2k-1$。

[只找上次写出的位，就能逼出最坏结果吗？](docs/ANONYMOUS_PROVER.md) 当代表数不超过五名，或身体数不超过七个时，上面的错误上界恰好最优。输入任意控制表可以[提取真实的全错训练串](docs/ANONYMOUS_PROVER.md#3复验和提取一条训练串)。[先前的四代表证明与交叉核查](docs/ANONYMOUS_SCALE.md)

[试探后只准留一位记忆，会多错多少？](docs/FROZEN_ACTION.md) 对一个四候选系统，单独限制观察精度或记忆时最小最坏误差都是 1/5。两项一起限制就升到 5/13。

[试探本身会改变位置时](docs/TERMINAL_TRACKING.md)，三次试探的反馈策略能把末态误差从 1/7 降到零。对同类积分器，偶数次试探总有固定动作达到最优。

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
