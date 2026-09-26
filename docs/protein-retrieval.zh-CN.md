# 蛋白嵌入检索

[English](protein-retrieval.md) | 简体中文

[首页](../README.zh-CN.md) · [环境](../environment/README.zh-CN.md) · [评估](evaluation.zh-CN.md)

蛋白编码器为每个蛋白产生一个向量，检索按 float32 余弦相似度对固定候选集排序。

## 评估已有嵌入

```bash
python3 -m pip install -e ".[data,evaluation]"
python3 scripts/download_data.py --package benchmark-core --package protein-caches
python3 scripts/evaluate.py --method esm2_8M --split test \
  --include-per-query --output local/protein/esm2-saved-test.json
```

此流程在 CPU 上运行，无需预训练权重。可以把 `esm2_8M` 替换为下表的方法 ID，并使用新的输出路径。

| 家族 | 新嵌入的 `--model` → `--method-id`；右侧 ID 也用于已有缓存评估 |
|---|---|
| ESM2 | `esm2_t6_8M` → `esm2_8M`; `esm2_t12_35M` → `esm2_35M`; `esm2_t30_150M` → `esm2_150M`; `esm2_t33_650M` → `esm2_650M` |
| ESMC | `esmc_300m` → `esmc_300M`; `esmc_600m` → `esmc_600M` |
| SaProt | `saprot_35m_af2` → `saprot_35M`; `saprot_650m_af2` → `saprot_650M` |
| ProTrek | `protrek_35m` → `protrek_35m`; `protrek_650m` → `protrek_650m` |
| ProtST | `esm1b` → `protst_esm1b`; `esm2` → `protst_esm2`; `protbert` → `protst_protbert` |
| ProteinDT | `infonce` → `proteindt_infonce`; `ebm_nce_1` → `proteindt_ebm1`; `ebm_nce_2` → `proteindt_ebm2` |


## 计算新嵌入

按[环境指南](../environment/README.zh-CN.md)准备各家族的运行环境和本地权重。所有家族默认读取 `data/inputs/full_pool.fasta` 与 `data/inputs/full_filtered_accessions.txt`。以下每个家族展示一种配置，其余配置使用上表中对应的模型与 ID。

```bash
python3 scripts/embed_proteins.py --family esm2 --model esm2_t6_8M \
  --method-id esm2_8M --model-dir /path/to/esm2_t6_8M_UR50D \
  --device cuda --output local/protein/esm2-new.npz --execute

python3 scripts/embed_proteins.py --family esmc --model esmc_300m \
  --method-id esmc_300M --model-dir /path/to/esmc_300m \
  --device cuda --output local/protein/esmc-new.npz --execute

python3 scripts/embed_proteins.py --family saprot --model saprot_35m_af2 \
  --method-id saprot_35M --model-dir /path/to/SaProt_35M_AF2 \
  --three-di /path/to/accession-to-3di.json \
  --device cuda --output local/protein/saprot-new.npz --execute

python3 scripts/embed_proteins.py --family protrek --model protrek_35m \
  --method-id protrek_35m --model-dir /path/to/protrek-weights \
  --checkout /path/to/ProTrek --checkpoint /path/to/protrek-weights/model.pt \
  --backbone-dir /path/to/protrek-weights/esm2-config \
  --device cuda --output local/protein/protrek-new.npz --execute

python3 scripts/embed_proteins.py --family protst --model esm2 \
  --method-id protst_esm2 --model-dir /path/to/protst-base-weights \
  --checkout /path/to/ProtST --checkpoint /path/to/protst-contrastive.pth \
  --backbone-dir /path/to/protst-base-weights \
  --device cuda --output local/protein/protst-new.npz --execute

python3 scripts/embed_proteins.py --family proteindt --model infonce \
  --method-id proteindt_infonce --model-dir /path/to/proteindt-infonce \
  --backbone-dir /path/to/protbert \
  --device cuda --output local/protein/proteindt-new.npz --execute
```

SaProt 需要 JSON 对象，将每个 accession 映射到与氨基酸序列严格等长的 3Di 字符串。ProtST ESM2 的 backbone 目录须包含 `esm2_t33_650M_UR50D.pt`；ESM1b 须包含 `esm1b_t33_650M_UR50S.pt` 与 `esm1b_t33_650M_UR50S-contact-regression.pt`；ProtBERT 使用本地 Transformers 模型及 tokenizer。ProteinDT 的每个权重目录须包含所选训练目标对应的 `protein_model.pth` 与 `protein2latent_model.pth`。

去掉 `--execute` 可预览。`--batch-size` 控制推理批大小；CPU 推理使用 `--device cpu --dtype float32`。评估注册方法时保留默认池化和长度策略：ESM2/ESMC/SaProt 使用包含特殊 token 的非 padding 均值；ProTrek 使用原生 CLS 投影，ProtST 使用原生 ESM 残基均值或 ProtBERT pooler 投影，ProteinDT 使用原生 BERT pooler 投影。

## 评估新缓存

每条命令生成 NPZ 和同名 `.metadata.json` 元数据文件，两者均需保留。评估时选择对应的方法 ID 和缓存：

```bash
python3 scripts/evaluate.py --method esm2_8M --split test \
  --emb-cache local/protein/esm2-new.npz \
  --output local/protein/esm2-new-test.json
```

输出 JSON 包含汇总指标，`--include-per-query` 可增加逐查询结果。注册配置之外的新模型使用[排名提交接口](evaluation.zh-CN.md)。真实预训练模型前向运行尚未验证。
