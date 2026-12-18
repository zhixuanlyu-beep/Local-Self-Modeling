# 自我模型形成与不可逆控制复验包

[论文初稿与证明](IRREVERSIBLE_SELF_MODEL.md) · [原有里程碑](MILESTONES.md) · [研究路线](RESEARCH_PROGRAM.md)

## 最短独立核查

在项目根目录使用 Python 3.11+。仅保留以下三份文件的相对路径也能完成这项检查。无需导入项目模块或安装第三方库。

```sh
python scripts/audit_self_model_program.py
```

另两份文件为 [冻结协议](../experiments/self-model-program.json) 和 [控制结果](../results/irreversible-certification.json.gz)。核查器重建全部初态归零的二、三状态行为，比较长度一到五的输出，用菜单前缀自动机、错误消耗计数和反向传播逐格复算。应输出 17,400 格一致。此核查仅涵盖原 3,480 个基线以及五列指标。独立作者应依据论文先实现评分器，再揭示归档并按行为签名及菜单顺序比较。

## 五项研究的完整复验

按[现有复现指南](REPLAY.md)准备上游 local-native-computing 提交 `75e2201b4bbbf484ed2bb2260581b9b8ae8368e6`，安装其依赖。以下命令从仓库根目录执行，使用上游的实际路径。

```sh
export UPSTREAM=/path/to/local-native-computing
python -m unittest discover -s tests
sh scripts/verify_core.sh "$UPSTREAM"
sh scripts/verify_self_model_program.sh "$UPSTREAM"
```

对单项研究重建报告时选择新输出目录，保留原档。仅原生因果研究需要上游。生成和复验分别选择首个和末个活跃对，复验其余研究时使用相同参数重新计算。

```sh
study=causal-self-model
python -m local_self_modeling run --study "$study" --upstream "$UPSTREAM" --output "replay/$study.json.gz"
python -m local_self_modeling verify --study "$study" --upstream "$UPSTREAM" "replay/$study.json.gz"
```

| 研究入口与数据 | 阅读方式 |
|---|---|
| [irreversible-certification](../results/irreversible-certification.json.gz) | baseline_rows 每行依次为单独承诺前探测数、无错在线总步数和一次位错在一、二、三报告下的总步数。null 表示无有限保证。small_first 保存小表枚举的首个见证，post_search_deadline 为事后反向构造。 |
| [self-model-frontier](../results/self-model-frontier.json.gz) | 每个资源组合附最少控制状态数、首个可行表和实际最坏步数。合法结果允许主动提前停止。 |
| [autonomous-composition](../results/autonomous-composition.json.gz) | full、ablation 分列各组全图。some、all、probability_one 各记录总数与全零起点。配置数不赋予概率分布。 |
| [causal-self-model](../results/causal-self-model.json.gz) | trace 的八个表项为本次更新后值，末两位为本次命令与失败标记。rows 按身体 00、01、10、11，目标 0、1，模式 normal、live、shadow、spoof 排序。每行依次为内部位、影子位、末端替换前命令、执行命令、联合结果。effect_controls 为效应表、重复组和修复组成功数。 |
| [cross-mechanism-holdout](../results/cross-mechanism-holdout.json.gz) | finite 保存全部候选、预测及回执博弈深度。continuous 原样保存末态预测被推翻的四组结果。process_repair 单列修正。三列计数依次对应临界值减、等于、加百万分之一。 |

## 研究记录与外部复现

- 基线研究前登记提交为 `892430d`。旧 44 例和原论文结果已知。新增候选没有独立第三方保管。
- [空白学习器修复](../experiments/blank-repair.json)和[过程误差修复](../experiments/process-history-repair.json)分别记录在 `86dde97` 和 `b8f42f4`。二者均为观察失败后的新分析，归档也保留了初次失败。各协议先于对应运行在工作区写入，代码和结果随后统一归档。
- 第三方复现时记录提交、Python 与原生依赖、未修改协议的散列、首个不一致实例、原始轨迹和停止理由。对照原生机内作用时须在输出替换之前单独读出，不能只检查命令成功率。
- 尚未安排外部团队或真实硬件。若合作方提供独立机制，先锁定身份、菜单、故障、预算和评分器，再交给控制器执行。因果干预与真实物理事件证据分别验收。
