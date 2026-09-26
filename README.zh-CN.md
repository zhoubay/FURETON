# FURETON

[English](README.md) | 简体中文

FURETON 是一个**在联合序列与结构相似性控制下进行蛋白功能检索**的基准。使用已构建的数据运行传统搜索、蛋白嵌入检索、文本检索、对比学习适配，或评估自己的模型。

## 先得到一个结果

在仓库根目录使用 Python 3.10+ 执行以下命令。示例从 [XibinBayesZhou/FURETON](https://huggingface.co/datasets/XibinBayesZhou/FURETON) 下载数据，在 CPU 上评估已有 ESM2-8M 嵌入，无需模型权重或 GPU。

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -e ".[data,evaluation]"
python3 scripts/download_data.py --package benchmark-core --package protein-caches
python3 scripts/evaluate.py --method esm2_8M --split test \
  --output local/examples/esm2-test.json
```

查看 `local/examples/esm2-test.json` 的 `results`，可得到 ALL/MF/BP/CC 的 MAP、Recall@1/5/10/100 和 AUROC；指标取值为小数比例。所有生成输出使用 **`local/` 下的新路径**，重复运行时需更换输出路径。

## 选择使用流程

| 任务 | 指南 |
|---|---|
| 下载已有数据并了解文件用途 | [数据](data/README.zh-CN.md) |
| 配置 CPU、搜索、模型或训练环境 | [环境](environment/README.zh-CN.md) |
| 运行 MMseqs2 或 Foldseek | [传统搜索](docs/search.zh-CN.md) |
| 使用或计算蛋白嵌入 | [蛋白嵌入检索](docs/protein-retrieval.zh-CN.md) |
| 生成、提取和编码功能描述 | [文本检索](docs/text-retrieval.zh-CN.md) |
| 训练并应用对比学习投影头 | [对比学习适配](docs/adaptation.zh-CN.md) |
| 评估新模型并理解指标 | [模型评估](docs/evaluation.zh-CN.md) |

基准包含 89,116 个蛋白：训练集 88,116、验证集 500、测试集 500。功能相关性由信息量足够的共有 GO 祖先定义。适配使用训练关系，选择模型使用验证集，测试集仅用于最终评估；具体协议见[评估指南](docs/evaluation.zh-CN.md)。

已有缓存评估和小规模 CPU 训练测试已检查；真实预训练模型的前向运行及完整的全新 20 轮适配训练尚未验证。
