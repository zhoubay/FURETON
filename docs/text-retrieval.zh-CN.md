# 基于文本的蛋白检索

[English](text-retrieval.md) | 简体中文

[首页](../README.zh-CN.md) · [环境](../environment/README.zh-CN.md) · [评估](evaluation.zh-CN.md)

流程为**蛋白 → 功能描述 → 文本嵌入 → 余弦检索**。Evolla、Prot2Text-V2 和 InstructBioMol 生成描述，InterProScan 和 Swiss-Prot 提供注释文本。五种主要方法均使用 all-MiniLM-L6-v2 编码描述。

## 评估已有嵌入

```bash
python3 -m pip install -e ".[data,evaluation]"
python3 scripts/download_data.py --package benchmark-core --package text-methods
python3 scripts/evaluate.py --method evolla_minilm --split test \
  --output local/text/evolla-saved-test.json
```

已有缓存示例在 CPU 上运行，无需生成模型或文本编码器权重。可将 `--method` 换成下表中的方法，并指定新的结果路径。

| 流程 | 方法 ID | 已有描述 JSONL |
|---|---|---|
| Evolla | `evolla_minilm` | `data/text/evolla_10B_dpo_v4.jsonl` |
| Prot2Text-V2 | `prot2text_v2` | `data/text/prot2text_v2.jsonl` |
| InstructBioMol | `instructbiomol` | `data/text/instructbiomol.jsonl` |
| InterProScan | `interproscan` | `data/text/interproscan_text.jsonl` |
| Swiss-Prot | `swissprot` | `data/text/swissprot_text.jsonl` |

## 生成或提取描述

生成新描述前，按[环境指南](../environment/README.zh-CN.md)准备对应运行环境和本地模型文件。默认蛋白输入为 `data/inputs/full_pool.fasta` 与 `data/inputs/full_filtered_accessions.txt`。

### 生成模型

```bash
python3 scripts/generate_descriptions.py --method evolla \
  --model-dir /path/to/evolla --processor-dir /path/to/evolla-processor \
  --three-di /path/to/accession-to-3di.json --device cuda \
  --output local/text/evolla-generated.jsonl --execute

python3 scripts/generate_descriptions.py --method prot2text_v2 \
  --model-dir /path/to/prot2text-v2 \
  --esm-tokenizer-dir /path/to/esm-tokenizer \
  --llama-tokenizer-dir /path/to/llama-tokenizer --device cuda \
  --output local/text/prot2text-generated.jsonl --execute

python3 scripts/generate_descriptions.py --method instructbiomol \
  --model-dir /path/to/instructbiomol --checkout /path/to/InstructBioMol \
  --esm-model-dir /path/to/esm-model --saprot-model-dir /path/to/saprot-model \
  --motif-file /path/to/ordered-motifs.txt \
  --three-di /path/to/accession-to-3di.json --device cuda \
  --output local/text/instructbiomol-generated.jsonl --execute
```

Evolla 和 InstructBioMol 需要覆盖所需蛋白的 accession-to-3Di JSON 对象；InstructBioMol 要求序列与 token 严格等长，motif 文件须为 4,712 行文本，每行一个 motif，并保留官方列表顺序。Prot2Text-V2 仅使用序列。生成采用贪心解码，最多产生 256 个新 token。每条命令输出描述 JSONL 和 `.metadata.json`；去掉 `--execute` 可预览，按运行环境调整 `--batch-size` 或 `--dtype`。

### InterProScan

按环境指南准备本地 Docker 镜像与 InterProScan 数据库。先运行注释，再从该次运行生成的唯一 TSV 中提取描述：

```bash
python3 scripts/run_interproscan.py --fasta data/inputs/full_pool.fasta \
  --data-dir /path/to/interproscan/data --cpu 8 \
  --output-dir local/text/interproscan-run --run
python3 scripts/build_descriptions.py --source interproscan \
  --input local/text/interproscan-run/*.tsv \
  --accessions data/inputs/full_filtered_accessions.txt \
  --output-dir local/text/interproscan-descriptions --build
```

解析器读取 signature description 与 InterPro description（TSV 第 6、13 列），不使用 GO 或 pathway 字段。编码前查看 `audit.json`，确认是否有蛋白缺失描述。

### Swiss-Prot

准备本地 Swiss-Prot DAT 或 DAT.gz 文件；提取仅需基础 Python 环境：

```bash
python3 scripts/build_descriptions.py --source swissprot \
  --input /path/to/uniprot_sprot.dat.gz \
  --accessions data/inputs/full_filtered_accessions.txt \
  --output-dir local/text/swissprot-descriptions --build
```

该流程提取 `DE` 完整名称、FUNCTION 文本及之后缩进的 `CC` 续行、`KW` 关键词，输出 `descriptions.jsonl`、`audit.json` 和 `provenance.json`。Swiss-Prot 是注释参考方法，其功能文本可能与 GO 相关性依据的信息重叠。

## 编码描述并评估

准备文本编码环境及完整的本地 Sentence-Transformers MiniLM 目录。可使用上表的已有 JSONL，也可使用上述新描述。JSONL 每行包含 `accession` 和 `description`，所有所需蛋白均须有非空文本。

```bash
python3 scripts/embed_descriptions.py --method evolla_minilm \
  --texts data/text/evolla_10B_dpo_v4.jsonl \
  --model-dir /path/to/all-MiniLM-L6-v2 --device cuda \
  --output local/text/evolla-new.npz --build
python3 scripts/evaluate.py --method evolla_minilm --split test \
  --emb-cache local/text/evolla-new.npz \
  --output local/text/evolla-new-test.json
```

使用新生成的 Evolla 描述时，设置 `--texts local/text/evolla-generated.jsonl`。切换其他流程时，同时更换 `--method`、`--texts` 和输出路径；注释提取结果位于 `<output-dir>/descriptions.jsonl`。编码产生 NPZ 及 `.metadata.json`，评估时两者均需保留。去掉 `--build` 可预览，CPU 编码使用 `--device cpu`。

另外三种 Evolla 方法复用同一描述文件：`evolla_jasper` 使用 `infgrad/Jasper-Token-Compression-600M`，`evolla_qzhou` 使用 `Kingsoft-LLM/QZhou-Embedding`，`evolla_sts` 使用 `Gameselo/STS-multilingual-mpnet-base-v2`。在相同编码命令中提供对应本地模型目录即可。MiniLM 最多接受 256 个 token，Jasper 和 QZhou 为 32,768，STS 为 128。安装步骤见[环境指南](../environment/README.zh-CN.md)。真实生成模型和文本编码器前向运行尚未验证。
