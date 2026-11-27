# Local Self-Modeling · 局部规则下的自我模型

一个系统怎样从自身运行中形成内部模型？在哪些条件下，这个过程必然发生？本项目以有限的三组件系统为研究对象，检验它能否从内部观测辨识自己一部分未知的转移规律、预测未见行为，并用模型控制后续状态。

系统运行产生能区分自身行为的信息，局部更新在记忆中保留该差异，固定读出器用它预测自身行为。自我模型是否必然形成取决于可执行的区分策略与实际记忆规则。对于有限确定性系统，项目给出精确辨识的判据，并构造在任意有限探测预算下都无法保证辨识的确定性反例。[对原问题的回答与证明](docs/ANSWER.md)

系统前提归纳了观测可辨识性、记忆预算内的实现、预测读出和控制保证，并给出如何逐项核查。[形成可用自我模型的系统前提](docs/CONDITIONS.md)

补强验证在 22,720 个运行条件中检查从空链生成模型记录、不同接线的观测等价与有界错读或擦除。另有不可逆自适应探测、匹配控制干预和原生 IC 留存与消费见证。[补强验证与证明](docs/VALIDATION.md) · [预注册矩阵](experiments/validation.json)

完整组在 8 个案例中全部形成正确模型，正确预测全部 16 个留出查询，并在 6 个目标可达案例中全部实现翻转。在 4 个只有一个有效动作的案例中，保持被控状态和训练历史，只交换模型的两个动作参数，翻转次数由 4 次降为 0 次。[证据账本](docs/CLAIM_LEDGER.md) · [逐步报告](results/v1.json)

形成机制实验进一步穷举了 66,282 张无语义标签的局部记忆更新表，其中 5,376 张能保留四条规律的全部预测差异。有限探测试验分别检查自适应优势、不可逆探测和相同外部行为下的结构不可辨识性。[穷举与探测报告](results/formation.json)

## 复现

在仓库根目录使用 Python 3.11 或更新版本运行。实验只依赖标准库。

```sh
python -m unittest discover -s tests -v
python -m local_self_modeling verify results/v1.json
python -m local_self_modeling run --output results/v1.json
python -m local_self_modeling verify --study formation results/formation.json
python -m local_self_modeling run --study formation --output results/formation.json
```

默认实验重放 48 个案例的 576 个同步步骤。`formation` 实验重建穷举账目、模型形成与干预轨迹，以及有限辨识判据的实例结果。[证据账本](docs/CLAIM_LEDGER.md)

复验补强实验需要上游仓库的固定提交和其 `requirements.txt` 所指定的依赖。可用稀疏检出，仅获取根目录的 Python 源码及依赖文件。以下命令从本项目根目录运行。[固定上游版本](https://github.com/zhixuanlyu-beep/local-native-computing/tree/75e2201b4bbbf484ed2bb2260581b9b8ae8368e6)

```sh
git clone --filter=blob:none --sparse --no-checkout https://github.com/zhixuanlyu-beep/local-native-computing.git ../local-native-computing
git -C ../local-native-computing sparse-checkout set --no-cone '/*.py' '/requirements.txt'
git -C ../local-native-computing checkout --detach 75e2201b4bbbf484ed2bb2260581b9b8ae8368e6
python -m pip install -r ../local-native-computing/requirements.txt
python -m local_self_modeling verify --study validation --upstream ../local-native-computing results/validation.json.gz
python -m local_self_modeling run --study validation --upstream ../local-native-computing --output /tmp/self-modeling-validation.json.gz
cmp results/validation.json.gz /tmp/self-modeling-validation.json.gz
```

研究方法延续原项目的观测语义、局部约束、局部运行和留存结构路线。本项目的端口和干预契约可用作后续原生交互组合子（IC）实现的验收基础。[Local Native Computing 研究框架](https://github.com/zhixuanlyu-beep/local-native-computing/blob/75e2201b4bbbf484ed2bb2260581b9b8ae8368e6/docs/RESEARCH_FRAMEWORK.md) · [原生结果反馈](https://github.com/zhixuanlyu-beep/local-native-computing/blob/75e2201b4bbbf484ed2bb2260581b9b8ae8368e6/docs/RESULT_CONTROLLED_EXECUTION.md)
