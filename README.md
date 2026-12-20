# 单局部位控制器的证明档案

本分支保存可选的大型反证文件。解包后是二进制 DRUP 数据。各文件名末两位为从 00 开始的分片号，每个证明只压缩一次，再按 32 MiB 切分。请在独立目录检出本分支。研究分支提供固定提交号、分片和原始数据的 SHA-256、从问题定义重建公式的代码及不依赖求解器的检查程序。

* [四个身体、三名代表、五个共享状态](https://github.com/zhixuanlyu-beep/Local-Self-Modeling/blob/research/self-model-frontiers/docs/ANONYMOUS_GENERAL_EXTENSION.md) 对应 `four-body/sign-0` 和 `four-body/sign-1`。
* [三名代表、五个共享状态、九次错误预算](https://github.com/zhixuanlyu-beep/Local-Self-Modeling/blob/research/self-model-frontiers/docs/ANONYMOUS_MEMORY_COST.md) 对应 `three-body/budget-nine`。

## Proof data for local one-bit controllers

Each binary DRUP stream was compressed as one XZ member and then split into 32 MiB parts, numbered from 00. Check out this branch in a separate directory. The research branch pins the archive revisions and supplies the manifests, independent formula builders, and a C++17 unit propagation checker. Use the instructions linked above to run a complete offline check. No proof data is executable.
