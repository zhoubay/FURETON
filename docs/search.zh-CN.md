# 传统搜索

[English](search.md) | 简体中文

[首页](../README.zh-CN.md) · [环境](../environment/README.zh-CN.md) · [评估](evaluation.zh-CN.md)

MMseqs2 按序列一致性排序；Foldseek 按 alignment-normalized TM-score 排序。可以直接评估已有搜索记录，也可以对已提供的蛋白集合重新运行搜索。

## 评估已有搜索记录

准备基础环境和数据下载依赖。评估已有记录无需安装搜索程序。

```bash
python3 scripts/download_data.py --package benchmark-core --package search-records
python3 scripts/evaluate.py --method mmseqs --split test \
  --output local/search/mmseqs-saved.json
python3 scripts/evaluate.py --method foldseek --split test \
  --output local/search/foldseek-saved.json
```

## 运行 MMseqs2

按[环境指南](../environment/README.zh-CN.md)安装 `mmseqs`。默认输入为 `benchmark-core` 中的 `data/inputs/full_pool.fasta`。

```bash
python3 scripts/run_searches.py --profile paper_mmseqs2 --tool mmseqs \
  --threads 8 --output-dir local/search/mmseqs-new --execute
python3 scripts/evaluate.py --method mmseqs --split test \
  --seq-m8 local/search/mmseqs-new/seq_results_all.m8 \
  --output local/search/mmseqs-new-test.json
```

## 运行 Foldseek

安装 `foldseek`，并提供结构目录：`data/inputs/full_filtered_accessions.txt` 中每个 ID 都须有对应的 `ACCESSION.pdb`。结构坐标需要另行准备。

```bash
python3 scripts/run_searches.py --profile paper_foldseek --tool foldseek \
  --structures /path/to/accession_named_pdbs --threads 8 \
  --output-dir local/search/foldseek-new --execute
python3 scripts/evaluate.py --method foldseek --split test \
  --struct-m8 local/search/foldseek-new/struct_results_all.m8 \
  --output local/search/foldseek-new-test.json
```

每个搜索输出目录包含 M8 记录和命令日志。去掉 `--execute` 可预览；`--tool` 可指定可执行文件路径，`--fasta` 或 `--structures` 可指定输入。用于基准评估时须保持完整的蛋白 ID 覆盖。两种配方都搜索完整集合，再由评估器选择相应划分。

重复命中取最高分；未返回的候选仍保留在完整候选集中，得分为 `-inf`；同分按 accession 升序排序。输出 JSON 包含汇总指标，增加 `--include-per-query` 可查看逐查询结果。
