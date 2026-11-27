# Local Self-Modeling · 局部规则下的自我模型

一个系统怎样从自身运行中形成内部模型？在哪些条件下，这个过程必然发生？本项目以有限的三组件系统为研究对象，检验它能否从内部观测辨识自己一部分未知的转移规律、预测未见行为，并用模型控制后续状态。

首版的答案是有条件的。真实观测覆盖两个动作且记忆得到保留时，候选规律必然收敛到唯一真值。只运行一个动作时，两条不同的规律产生相同的内部观测，自我辨识因此可能失败。[模型与证明](docs/RESEARCH.md)

完整组在 8 个案例中全部形成正确模型，正确预测全部 16 个留出查询，并在 6 个目标可达案例中全部实现翻转。在 4 个只有一个有效动作的案例中，保持被控状态和训练历史，只交换模型的两个动作参数，翻转次数由 4 次降为 0 次。[证据账本](docs/CLAIM_LEDGER.md) · [逐步报告](results/v1.json)

## 复现

在仓库根目录使用 Python 3.11 或更新版本运行。实验只依赖标准库。

```sh
python -m unittest discover -s tests -v
python -m local_self_modeling verify results/v1.json
python -m local_self_modeling run --output results/v1.json
```

`run` 生成固定矩阵的 48 个案例。`verify` 从初始条件重建矩阵，重放 576 个同步步骤并核对预测、控制结果和汇总。[证据账本](docs/CLAIM_LEDGER.md)

研究方法延续原项目的观测语义、局部约束、局部运行和留存结构路线。本项目的端口和干预契约可用作后续原生交互组合子（IC）实现的验收基础。[Local Native Computing 研究框架](https://github.com/zhixuanlyu-beep/local-native-computing/blob/75e2201b4bbbf484ed2bb2260581b9b8ae8368e6/docs/RESEARCH_FRAMEWORK.md) · [原生结果反馈](https://github.com/zhixuanlyu-beep/local-native-computing/blob/75e2201b4bbbf484ed2bb2260581b9b8ae8368e6/docs/RESULT_CONTROLLED_EXECUTION.md)
