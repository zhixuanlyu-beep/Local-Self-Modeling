# 五阶段研究与首版实验的复现命令

所有命令从仓库根目录执行，使用 Python 3.11 或更新版本。`verify` 重建并核对归档，`run` 会重写指定文件。只想核验时不要执行 `run`。先看[原问题](../README.md)或[研究历程](RESEARCH_JOURNEY.md)选择实验。

## 首版实验

只需要标准库。核对 48 个案例的完整轨迹，其中 8 个是观测、记忆和双动作覆盖都完好的基线；不要把其余对照算成独立的成功样本。

```sh
python -m local_self_modeling verify results/v1.json
```

## 六项有限系统实验

下列六组 `run` 与 `verify` 只依赖标准库。末行另列一组相关测试。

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

## 原生网络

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

## 跨实验复验

按[原始数据获取和依赖说明](PHYSICAL_EVIDENCE_AUDIT.md#复验)准备三水箱压缩包后，可一次执行全量单元测试、五阶段的 13 份主线归档复验、三项原始数据回放和解码审核。仅复验有限系统及原生 IC 时可运行第一条。

```sh
sh scripts/verify_core.sh ../local-native-computing
sh scripts/verify_milestones.sh ../local-native-computing /tmp/workneh-tanks.zip
```

[历史复现命令与研究入口](HISTORICAL_LINKS.md) · [原生框架](https://github.com/zhixuanlyu-beep/local-native-computing/tree/75e2201b4bbbf484ed2bb2260581b9b8ae8368e6)

其他实验请从[历史主线](HISTORICAL_LINKS.md)或[归档索引](../archive/README.md)进入各自的执行说明。[硬件原始文件的获取与核验](HARDWARE_INPUTS.md)与仅检查仓库内已有输出是两种不同的复验。
