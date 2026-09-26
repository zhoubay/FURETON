# 对比学习适配

[English](adaptation.md) | 简体中文

[首页](../README.zh-CN.md) · [环境](../environment/README.zh-CN.md) · [蛋白嵌入检索](protein-retrieval.zh-CN.md)

适配在冻结的蛋白嵌入上，通过对称 InfoNCE 训练投影头，backbone 保持不变。训练集相关关系提供正样本，验证集 ALL-MAP 用于选择投影头，再进行一次最终测试集评估。

## 准备数据并评估已有适配缓存

```bash
python3 -m pip install -e ".[data,evaluation]"
python3 scripts/download_data.py --package benchmark-core \
  --package protein-caches --package adaptation
python3 scripts/evaluate.py --method esm2_8M_ft --split test \
  --output local/adaptation/esm2-saved-test.json
```

评估已有缓存仅需 NumPy，可在 CPU 上运行。适配方法 ID 为 `esm2_8M_ft`、`esm2_35M_ft`、`esm2_150M_ft`、`esm2_650M_ft`、`esmc_300M_ft`、`esmc_600M_ft`、`saprot_35M_ft`、`saprot_650M_ft`，分别使用对应的冻结 backbone 缓存。

## 训练新投影头

安装[训练环境](../environment/README.zh-CN.md)。训练直接使用已有 backbone 嵌入，无需预训练 backbone 权重。

```bash
python3 -m pip install -e ".[training]"
python3 scripts/train_projection.py --method esm2_8M_ft \
  --device cuda --output-dir local/adaptation/esm2-run --execute
```

CPU 训练使用 `--device cpu`，去掉 `--execute` 可预览。[training.json](../configs/training.json) 中的默认配方运行 20 轮，每轮采样 3,500,000 对正样本，批大小为 256。投影头为 `Linear(d,512) → GELU → LayerNorm → Linear(512,128) → L2`。AdamW 更新投影头和可学习 logit scale，批内所有非对角配对均作为负样本。按最高验证集 ALL-MAP 选择，同分时保留较早轮次。

通过 `selection.json` 查看选定 checkpoint，通过 `test.json` 查看最终指标。各轮 checkpoint 及对应 `.metadata.json` 位于 `checkpoints/`，`summary.json` 记录完成情况。训练流程已完成最终测试，无需额外命令才能得到该结果。

## 将投影头应用到嵌入

以下使用已有投影头，生成新缓存：

```bash
python3 scripts/project_embeddings.py --method esm2_8M_ft \
  --output local/adaptation/esm2-projected.npz --execute
python3 scripts/evaluate.py --method esm2_8M_ft --split test \
  --emb-cache local/adaptation/esm2-projected.npz \
  --output local/adaptation/esm2-projected-test.json
```

要改用新训练的投影头，在 `project_embeddings.py` 中增加 `--checkpoint local/adaptation/esm2-run/<checkpoint>`，将 `<checkpoint>` 替换为 `selection.json` 中的相对路径（例如 `checkpoints/epoch-0003.pt`），并使用新的输出路径。脚本会自动查找同名元数据。生成的 NPZ 与 `.metadata.json` 须一起保留。

## 继续中断的训练

```bash
python3 scripts/train_projection.py --method esm2_8M_ft --device cuda \
  --resume local/adaptation/esm2-run/checkpoints/epoch-0003.pt \
  --output-dir local/adaptation/esm2-continued --execute
```

将 checkpoint 替换为实际已完成轮次的文件。保留原 checkpoint 目录，并使用相同配置、输入、运行环境与设备类型。恢复用于尚未开始最终测试的中断训练；已有历史投影头不能用于恢复训练。

训练和投影要求覆盖完整的固定蛋白集合。历史 SaProt 缓存不完整，需先计算完整且对齐的嵌入，再在训练和投影时传入相同的 `--backbone-cache local/...npz`。小规模 CPU 训练与恢复测试已检查，完整的全新 20 轮训练尚未验证。
