# 最少的记忆和最少的错误能否同时取得？

[研究方案](../experiments/anonymous-memory-cost.json) · [表和反证清单](../experiments/anonymous-memory-cost-checks.json) · [秩约束](../local_self_modeling/anonymous_memory_cost.py) · [独立核查](../scripts/audit_anonymous_memory_cost.py) · [结果与最坏路径](../results/anonymous-memory-cost.json.gz)

**三个身体都接受两个目标时，保证有限错误最少需要五个共享状态。只给五个状态，最好的规则最多错 10 次。给六个状态就能做到 8 次。允许更多记忆时最优值为 7 次。**

每个身体保存一位，所有共享状态和局部位都可以成为初值。标签 $z_i$ 覆盖 0、1，正确命令是 $z_i\oplus rg$，r 是固定关系，g 是当前目标。控制器只能读到当前身体的局部位 m、共享状态 q 和 g。规则确定，成败可见，编辑限于当前位和共享状态。各结论对任意合法题串成立，无需公平条件。

令 $C_N$ 为三个代表上最多使用 N 个共享状态时，能保证的最小最坏累计错误数。

|状态上限|$C_N$ 的下界|已实现的上界|证据|
|---:|---:|---:|---|
|1 至 4|无穷|无穷|[四状态无环性反证](ANONYMOUS_EXACT.md)|
|5|10|10|本文九次预算反证和五状态表|
|6 至 23|7|8|[不限容量的下界](ANONYMOUS_EDGE_GAME.md)和六状态循环|
|至少 24|7|7|相同下界和 24 状态表|

因此，要将最坏代价降到 8 或 9 次，最少恰需六状态。表中 24 是已验证的充分状态数。两个最小值不能同时取得的结论已经由五状态的精确代价推出。

在相邻的两种规模，两项目标可以兼得。两个身体全为代表时，三状态能达到 4 次。三个身体中两个为代表时，四状态能达到 7 次。状态下界来自[最小容量](ANONYMOUS_EXACT.md)，错误下界分别来自[全代表公式](ANONYMOUS_EDGE_GAME.md)和[刚过半的公式](ANONYMOUS_FIRST_MAJORITY.md)。这两种情形和三个代表的结果都不能直接外推到更大规模。

## 1　排除五状态九次错误

先让成功更新保持不变。这样删去成功题会保留所有错误和对应编辑。反过来，对允许任意成功编辑的规则，任何长度为十的全错路径都足以推翻九次预算。于是只需判断失败表是否存在。从任意配置可以启动，因此对全错图的**每一个顶点**都有相同的九次限制。

### 对称性与配置

沿用[五状态的规范化论证](ANONYMOUS_GENERAL_EXTENSION.md#2怎样完整覆盖一般规则)。每个关系必须有一个能同时答对两类代表的解码器。失败后不能留在原配置。共享状态的边不能有非空真闭集，否则在前三个身体上得到已被反证排除的四状态表。作用于读写位、关系和标签的变换，按解码器的目标 0 选项排序，以及按首次出现给予新编号，都是路径长度保持的归约。

本题中所有身体都接受两个目标。若交换两目标，取 $z'_i=z_i\oplus r$，则 $z'_i\oplus rg=z_i\oplus r(1-g)$，标签覆盖保持。交换目标会翻转两个解码器的相对符号。先选符号为零的版本，再按上述步骤规范化。于是两个指定解码器的命令分别为 m 和 $m\oplus g$。

按标签分两组。组人数只能为 $(1,2)$ 或 $(2,1)$。记录共享状态和各组局部 1 的个数，每个世界有 $5\times2\times3=30$ 个配置。结合两个关系共有四个世界。每条计数路径都可逐步选择真实身体实现。

### 一元秩

对每个配置 v 引入 $H(v,j)$，表示其高度至少为 j，$1\le j\le9$。高度取可从该配置连续犯错的最长步数。要求 $H(v,j+1)\Rightarrow H(v,j)$。当选项 x 激活一条从 v 到 w 的错误边时，加入

$$
x\Rightarrow H(v,1),\qquad
x\Rightarrow\neg H(w,9),\qquad
x\wedge H(w,j)\Rightarrow H(v,j+1)\quad(1\le j<9).
$$

每条错误边令高度至少下降 1，十步全错便不可能。若满足九次预算，把各配置真实最长路径写入即可满足全部高度约束。全式有 288 个选择位和 $4\times30\times9=1080$ 个高度位，共 43,656 条子句。归档的二进制反证含 4,558,889 个添加步骤，最后推得空子句。

作为相邻预算对照，把同一编码的上限增至十，已知五状态表给出全部 1,488 个变量的满足赋值。使用九层时，其实际最长路径赋值违反约束。后者只检查一张表，所有五状态表都不可行依赖上面的反证。

## 2　六状态与 24 状态的正例

六状态表沿 $0,2,4,1,3,5,0$ 循环，失败才前进。在任意局部位 m 上发出 $m\oplus d$，失败写入 $m\oplus f$。下表每格为 $(d,f)$。

|q|目标 0|目标 1|后继|
|---:|---|---|---:|
|0|(0,1)|(0,1)|2|
|2|(0,1)|(0,0)|4|
|4|(0,1)|(1,1)|1|
|1|(0,1)|(1,1)|3|
|3|(0,1)|(1,0)|5|
|5|(0,1)|(0,1)|0|

同样使用六状态的[对称切换](ANONYMOUS_MEMORY.md)最坏为 9 次。上表在两个关系下都能把最坏值降至 8。只为达到 7 次，本轮另找到一张 24 状态表，见[清单](../experiments/anonymous-memory-cost-checks.json)中的 `seven_mistakes`。每项按 $2q+g$ 编址，存 $4q'+2f+d$。搜索时使用全代表的[计数模拟](ANONYMOUS_SIMULATION.md)。形成表后重新在带编号的每个身体、每组合法标签、两个关系和全部初态上搜索最长错误路径，未限制下一题必须选某个特定局部位。

[固定时钟的一般定理](ANONYMOUS_CLOCK.md)进一步说明了六状态表中的循环。在方向规则中，若下一共享状态与失败目标无关，三个代表最少需要五状态，此时最坏错 15 次。六状态的 8 次已是任意容量的固定时钟最优值。达到 7 次需要放开这一限制。

## 3　独立复验

快速核查重建公式、重放已有的四状态 LRAT、核算六组物理代价和每条实际最坏路径。可选的 `--dimacs` 同时保存独立公式。常规 CI 不下载大型反证。

```sh
python -m local_self_modeling verify --study anonymous-memory-cost results/anonymous-memory-cost.json.gz
python scripts/audit_anonymous_memory_cost.py --dimacs /tmp/budget-nine.cnf
```

**完整检查**用 [固定提交的六个分片](https://github.com/zhixuanlyu-beep/Local-Self-Modeling/tree/877481d4a91398166485a7b9efa8b03978a14515/three-body)和 C++17。若已有对应版本的数据目录，只需最后一行。该版本同时包含四身体反证。已有旧数据目录时可以在单独目录检出，避免改动原文件。

```sh
git init ../memory-proofs
git -C ../memory-proofs fetch --depth=1 https://github.com/zhixuanlyu-beep/Local-Self-Modeling.git 877481d4a91398166485a7b9efa8b03978a14515
git -C ../memory-proofs checkout --detach FETCH_HEAD
python scripts/audit_anonymous_memory_cost.py --archive ../memory-proofs
```

[重放程序](../scripts/anonymous_refutations.py)核对每个分片、整个 XZ 流和解出的二进制文件，再用[单元传播检查器](../scripts/check_anonymous_rup.cpp)检查每次添加。还可在隔离环境安装 `python-sat==1.9.dev27` 后改用 `--regenerate`，重新求解并检查新的推导。
