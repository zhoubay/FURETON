# 数据

[English](README.md) | 简体中文

FURETON 提供包含 **89,116 个蛋白**的固定数据集，包括序列、检索标签、搜索结果、嵌入、描述和投影头。从 [XibinBayesZhou/FURETON](https://huggingface.co/datasets/XibinBayesZhou/FURETON) 下载已经构建好的数据即可使用。

## 按任务下载

完成[环境安装](../environment/README.zh-CN.md)后，从仓库根目录运行：

```bash
python -m pip install -e ".[data]"
python scripts/download_data.py --package benchmark-core
```

重复使用 `--package` 可以选择多个包；不指定时下载全部五个包。

| 任务 | 数据包 |
|---|---|
| 评估自己模型的排名 | `benchmark-core` |
| 评估随附的 MMseqs2 / Foldseek 结果 | `benchmark-core`、`search-records` |
| 评估蛋白嵌入 | `benchmark-core`、`protein-caches` |
| 编码描述或评估文本嵌入 | `benchmark-core`、`text-methods` |
| 训练新的投影头 | `benchmark-core`、`protein-caches` |
| 使用随附的投影头或适配嵌入 | `benchmark-core`、`protein-caches`、`adaptation` |

```bash
python scripts/download_data.py --package benchmark-core --package protein-caches
```

| 数据包 | 下载大小 | 安装后的数据 |
|---|---:|---:|
| `benchmark-core` | 173 MB | 353 MB |
| `protein-caches` | 3.51 GB | 3.51 GB |
| `text-methods` | 2.85 GB | 3.12 GB |
| `adaptation` | 354 MB | 355 MB |
| `search-records` | 834 MB | 2.44 GB |

大小使用十进制单位。全部安装后约占 **9.78 GB**，还需为下载压缩包和临时解压预留空间。运行模型或新的结构搜索时，模型权重、PDB 坐标和 3Di 输入需要另行提供。

文件恢复到 `data/`。下载器检查压缩包和文件哈希，复用内容一致的文件，并拒绝覆盖冲突的本地文件。仅安装保留流程所需的数据。可以用 `--revision` 指定版本，默认使用 `main`。

离线使用时，指定包含相同五个压缩包的目录：

```bash
python scripts/download_data.py --archive-dir /path/to/FURETON-data --package benchmark-core
```

## 会用到的文件

| `data/` 下的路径 | 用途 |
|---|---|
| `benchmark/benchmark_final.json` | 固定训练关系与评估标签 |
| `benchmark/split_train_val_test.json` | 训练、验证和测试 accession 列表 |
| `inputs/full_pool.fasta` | 搜索和模型输入所用的蛋白序列 |
| `inputs/full_filtered_accessions.txt` | 完整蛋白池，每行一个 accession |
| `search/` | MMseqs2 和 Foldseek 的 M8 结果 |
| `embeddings/` | 蛋白、文本和适配后的 NPZ 缓存 |
| `text/` | 五类来源的描述，采用 accession/description JSONL |
| `checkpoints/` | 八个已训练的投影头 |
| `metadata/` | 加载器所需的缓存、描述和 checkpoint 元数据 |

较小的划分文件和元数据随代码提供。缓存或 checkpoint 应与对应元数据一起保留，加载器会检查它们的身份。方法 ID 和缓存位置见[方法注册表](../configs/methods.json)。用户生成的输出写入 `local/` 下的新路径。

## 基准定义

蛋白池来自 reviewed Swiss-Prot，序列长度为 40–2,000 个残基，具有对应 AlphaFold 结构 accession 和保留的 GO 证据。资格筛选使用 Swiss-Prot `2026_02`；注释来自头信息引用 GO `2026-07-26` 的 GPAD 文件，祖先传播使用 `2025-07-22` 版 ontology。使用随附序列和标签即可保持基准一致。

| 阶段 | 查询／蛋白数 | 候选库 |
|---|---:|---|
| 训练 | 88,116 个蛋白 | 训练蛋白 |
| 验证 | 500 个查询 | 全部 88,116 个训练蛋白 |
| 测试 | 500 个查询 | 全部 88,616 个训练和验证蛋白 |

划分以联合序列／结构相似性图的完整连通分量为单位。连边依据已返回记录中的 MMseqs2 序列一致性大于 50%，或 Foldseek alignment TM-score 大于 0.5，并要求两个蛋白的覆盖率均至少为 0.8。这些控制适用于已返回的搜索记录。

GO 注释沿 `is_a` 祖先传播。两个蛋白共享满足 `IC(t) = -log10(f(t) / 89116) >= 3` 的条目时被视为相关，`f(t)` 是该条目在完整蛋白池中的频数。分子功能（MF）、生物过程（BP）和细胞组分（CC）分别评估，ALL 使用三者并集。指标和提交格式见[评估指南](../docs/evaluation.zh-CN.md)。

训练关系用于适配，验证集用于模型选择。测试标签用于最终评分；零样本表示和排名不得使用评估标签或等价 GO 监督。缺少相关性表示共享注释证据不足，不代表已证明生物学功能不同。注释文本与纯序列方法获取的信息不同，相似性控制也不排除模型预训练数据重叠。

[返回使用指南](../README.zh-CN.md)
