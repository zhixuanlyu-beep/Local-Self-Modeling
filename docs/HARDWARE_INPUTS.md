# Mendeley 硬件原始文件复验

默认的 `fetch` 向原发布方下载数据。若返回 HTTP 403，代表本次请求未能取得原始文件，**不是实验通过，也不是实验结论被否定**。下载或校验失败时，命令和相关 CI 作业仍以失败退出。此处只说明八个依赖 Mendeley 的作业；其他数据源不受影响。

如果已经依法取得原件，可将环境变量 `LSM_MENDELEY_DIR` 指向独立的只读输入目录。设置后，这些 `fetch` 命令只读本地文件，不回退到网络。保留各命令原有的 `--dataset` 作为工作目录，按 [CI 的步骤](../.github/workflows/audit.yml) 逐项执行 `fetch` 和 `verify`。这不会自动给 GitHub 托管运行器提供本机文件。

| 输入子目录与来源 | 复验所需的原件 |
| --- | --- |
| `v43hmbwxpm/`：[Ottawa v1](https://doi.org/10.17632/v43hmbwxpm.1) 和 [v2](https://doi.org/10.17632/v43hmbwxpm.2) | 保留 [v1 清单](../experiments/hardware-bearing-v1-files.json) 和 [v2 增量清单](../experiments/hardware-bearing-v2-new-files.json) 里的原始文件名。当前 CI 合集为 B-A-1、B-C-1、C-B-1、C-D-1、H-A-1、H-C-1、I-B-1、I-C-1、I-D-1、O-D-1，均为 `.mat`；全量复验还需其余文件。 |
| `sp3fbf8d9y/`：[Tecnalia 轴承](https://doi.org/10.17632/sp3fbf8d9y.1) | [四份原始 TXT](../experiments/hardware-shaft-transfer.json)，使用 `entries` 中的文件名。 |
| `whj3wxhw8j/`：[Tecnalia 齿轮箱](https://doi.org/10.17632/whj3wxhw8j.1) | [十份登记 TXT](../experiments/hardware-gearbox-reference.json)，使用 `entries` 中的文件名。 |
| `6k6fbzc6vv/`：[VibroBox](https://doi.org/10.17632/6k6fbzc6vv.1) | [原始 ZIP](../experiments/hardware-vibrobox-task-sampling.json) 文件重命名为 `d9b9eea9-97c8-48dc-bf2b-1b0087139a98.zip`，1,160,365,607 字节。 |
| `gphc6wy6p5/`：[BLDC](https://doi.org/10.17632/gphc6wy6p5.1) | [原始 ZIP](../experiments/hardware-motor-gate-retention.json) 文件重命名为 `6d7710fe-d167-44f3-8cae-c4eb84e007c5.zip`，8,166,135,697 字节。 |

只需准备所运行作业的输入。单文件按大小和 SHA-256 检查；ZIP 须为登记文件本身，不是平台整库导出的外层压缩包，也不能重新压缩。程序核对归档大小、目录尾段 SHA-256、登记的成员偏移、大小及 CRC；另有 VibroBox 整包 SHA-256 和 BLDC 成员 SHA-256。复用工作目录中已有的文件时仍会检查其完整性。

例如，从仓库根目录使用 Python 3.12 和工作流指定的依赖复验轴承研究：

```sh
export LSM_MENDELEY_DIR=/path/to/originals
export OPENBLAS_NUM_THREADS=1
work=$(mktemp -d)
python -m local_self_modeling.hardware_bearing_study fetch --split ci --dataset "$work/ottawa-v1"
python -m local_self_modeling.hardware_bearing_study verify --dataset "$work/ottawa-v1"
```

用 `unset LSM_MENDELEY_DIR` 恢复线上获取。纯标准库的输入链路测试使用临时数据，不代表真实原始记录已复验：

```sh
python -m unittest discover -s tests -p test_hardware_mendeley.py -v
```
