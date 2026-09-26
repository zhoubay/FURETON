# Contrastive adaptation

English | [简体中文](adaptation.zh-CN.md)

[Home](../README.md) · [Environment](../environment/README.md) · [Protein retrieval](protein-retrieval.md)

Adaptation trains a projection head on frozen protein embeddings using symmetric InfoNCE. The backbone stays fixed. Train relations supply positives; validation ALL-MAP selects the head, followed by one final test evaluation.

## Prepare data and evaluate an existing adapted cache

```bash
python3 -m pip install -e ".[data,evaluation]"
python3 scripts/download_data.py --package benchmark-core \
  --package protein-caches --package adaptation
python3 scripts/evaluate.py --method esm2_8M_ft --split test \
  --output local/adaptation/esm2-saved-test.json
```

Existing-cache evaluation needs only NumPy and runs on CPU. Adapted method IDs are `esm2_8M_ft`, `esm2_35M_ft`, `esm2_150M_ft`, `esm2_650M_ft`, `esmc_300M_ft`, `esmc_600M_ft`, `saprot_35M_ft` and `saprot_650M_ft`. Each uses its corresponding frozen backbone cache.

## Train a new projection

Install the [training environment](../environment/README.md). Training uses saved backbone embeddings, so pretrained backbone weights are unnecessary.

```bash
python3 -m pip install -e ".[training]"
python3 scripts/train_projection.py --method esm2_8M_ft \
  --device cuda --output-dir local/adaptation/esm2-run --execute
```

Use `--device cpu` for CPU training; omit `--execute` to preview. The default recipe in [training.json](../configs/training.json) runs 20 epochs with 3,500,000 sampled positive pairs per epoch and batch size 256. The head is `Linear(d,512) → GELU → LayerNorm → Linear(512,128) → L2`. AdamW updates the head and learned logit scale; all off-diagonal batch pairs are negatives. The highest validation ALL-MAP wins, with the earliest epoch retained on ties.

Read `selection.json` for the selected checkpoint and `test.json` for final metrics. Per-epoch checkpoints live in `checkpoints/` with matching `.metadata.json` files. `summary.json` records the completed run; no separate evaluation command is needed for its final test result.

## Apply a projection to embeddings

The following uses the supplied projection head and writes a new cache:

```bash
python3 scripts/project_embeddings.py --method esm2_8M_ft \
  --output local/adaptation/esm2-projected.npz --execute
python3 scripts/evaluate.py --method esm2_8M_ft --split test \
  --emb-cache local/adaptation/esm2-projected.npz \
  --output local/adaptation/esm2-projected-test.json
```

To apply your newly trained head instead, pass `--checkpoint local/adaptation/esm2-run/<checkpoint>` to `project_embeddings.py`, replacing `<checkpoint>` with the relative path in `selection.json` (for example, `checkpoints/epoch-0003.pt`), and choose a new output path. Its same-stem metadata is found automatically. Keep the resulting NPZ and `.metadata.json` together.

## Continue an interrupted run

```bash
python3 scripts/train_projection.py --method esm2_8M_ft --device cuda \
  --resume local/adaptation/esm2-run/checkpoints/epoch-0003.pt \
  --output-dir local/adaptation/esm2-continued --execute
```

Replace the checkpoint with an existing completed epoch. Preserve the original checkpoint directory and keep the same configuration, inputs, runtime and device type. Resume is for an interrupted run before final testing; supplied historical heads cannot resume training.

Complete fixed-pool coverage is required. Historical SaProt caches are incomplete: first compute complete, aligned embeddings, then pass the same `--backbone-cache local/...npz` to training and projection. Small CPU training/continuation tests have been checked; a complete new 20-epoch run remains unverified.
