# 评估新模型

[English](evaluation.md) | 简体中文

[首页](../README.zh-CN.md) · [数据](../data/README.zh-CN.md) · [环境](../environment/README.zh-CN.md)

在模型自己的环境中运行推理，然后提交完整候选排名。该评估接口无需注册模型或编写嵌入适配器，也不需要 GPU 或 NumPy。

## 准备数据和排名

```bash
python3 -m pip install -e ".[data]"
python3 scripts/download_data.py --package benchmark-core
```

从 `data/benchmark/split_train_val_test.json` 读取查询和候选 ID。每个查询必须将每个候选恰好排列一次：

| 划分 | 查询列表 | 每个查询的候选集 |
|---|---|---|
| `test` | `split["test"]`：500 个蛋白 | `split["train"] + split["val"]`：88,616 个蛋白 |
| `val` | `split["val"]`：500 个蛋白 | `split["train"]`：88,116 个蛋白 |

在 `local/` 下写入 UTF-8 JSONL，每行一个查询。以下仅用微型候选集说明格式：

```json
{"query":"TOY_QUERY","candidates":["TOY_P3","TOY_P1","TOY_P2"],"scores":[0.9,0.4,0.4]}
```

分数必须是有限数值，越大表示越相似；按分数降序排列，同分时按 accession 升序。仅有排名时，每行均省略 `scores`：仍可计算 MAP 和 Recall，AUROC 为 `null`。整个文件必须采用同一种模式。仅含 top-k 的排名、查询或候选缺失/多余、重复 ID 均会被拒绝。

## 评估自己的模型

```bash
python3 scripts/evaluate_rankings.py --input local/my-model/rankings.jsonl \
  --name my-model --split test --include-per-query \
  --output local/my-model/test.json
```

选择模型时使用验证集排名和 `--split val`。输出 JSON 的 `results["ALL"]`、`results["MF"]`、`results["BP"]`、`results["CC"]` 各自包含有效查询数量和指标；`--include-per-query` 增加逐查询结果。每次运行使用新的输出路径。

## 可运行的格式示例

以下不读取相关性标签，生成完整随机排名，写入约 401 MB。实际评估时，将随机打乱替换为模型输出的排名。

```bash
python3 - <<'PY'
import json
import random
from pathlib import Path

split = json.loads(Path("data/benchmark/split_train_val_test.json").read_text())
gallery = sorted(split["train"] + split["val"])
rng = random.Random(42)
output = Path("local/evaluation/random-ranking.jsonl")
output.parent.mkdir(parents=True, exist_ok=True)
with output.open("x", encoding="utf-8") as stream:
    for query in split["test"]:
        candidates = gallery.copy()
        rng.shuffle(candidates)
        stream.write(json.dumps({"query": query, "candidates": candidates},
                                separators=(",", ":")) + "\n")
PY
python3 scripts/evaluate_rankings.py --input local/evaluation/random-ranking.jsonl \
  --name random-demo --split test \
  --output local/evaluation/random-test.json
```

## 理解指标

功能相关性由信息量 `IC >= 3` 的共有 GO `is_a` 祖先定义。MF、BP、CC 分别评估，ALL 使用三者相关标签的并集。负标签表示缺少足够的共有 GO 证据，并不表示实验已经证明功能不同。

MAP 是主要指标。Recall@1/5/10/100 用前 k 位检索到的相关候选数除以全部相关候选数。指标对具有相关候选的查询作宏平均；AUROC 还要求存在负候选，并使用原始分数，同分的正负样本对计半分。应结合各指标的有效查询分母解读，它可能小于 500。指标为小数比例：`0.05` 表示 5%。

已有或新生成的注册嵌入及搜索结果使用各方法指南中的 `scripts/evaluate.py`。其 `paper-full-gallery-v1` 协议保留完整候选集，MAP/Recall 同分时按 accession 排序。论文历史数值采用过不同的覆盖、同分及 AUROC 约定，因此新指标可能不同。外部纯排名提交则保留提交顺序。

适配使用训练关系，调参使用验证集。构建表示、候选打分和模型选择均不得使用测试标签。零样本方法也不得使用等价的 GO 监督信息；具有此类监督的注释参考方法应单独说明。
