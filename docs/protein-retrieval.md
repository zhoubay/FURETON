# Protein-embedding retrieval

English | [简体中文](protein-retrieval.zh-CN.md)

[Home](../README.md) · [Environment](../environment/README.md) · [Evaluation](evaluation.md)

Protein encoders produce one vector per protein; retrieval ranks the fixed gallery by float32 cosine similarity.

## Evaluate supplied embeddings

```bash
python3 -m pip install -e ".[data,evaluation]"
python3 scripts/download_data.py --package benchmark-core --package protein-caches
python3 scripts/evaluate.py --method esm2_8M --split test \
  --include-per-query --output local/protein/esm2-saved-test.json
```

This runs on CPU without pretrained weights. Replace `esm2_8M` with a method ID below and choose a new output path.

| Family | `--model` → `--method-id` for new embeddings; the right-hand ID also selects cached evaluation |
|---|---|
| ESM2 | `esm2_t6_8M` → `esm2_8M`; `esm2_t12_35M` → `esm2_35M`; `esm2_t30_150M` → `esm2_150M`; `esm2_t33_650M` → `esm2_650M` |
| ESMC | `esmc_300m` → `esmc_300M`; `esmc_600m` → `esmc_600M` |
| SaProt | `saprot_35m_af2` → `saprot_35M`; `saprot_650m_af2` → `saprot_650M` |
| ProTrek | `protrek_35m` → `protrek_35m`; `protrek_650m` → `protrek_650m` |
| ProtST | `esm1b` → `protst_esm1b`; `esm2` → `protst_esm2`; `protbert` → `protst_protbert` |
| ProteinDT | `infonce` → `proteindt_infonce`; `ebm_nce_1` → `proteindt_ebm1`; `ebm_nce_2` → `proteindt_ebm2` |

## Compute new embeddings

Prepare the family-specific runtime and local weights using the [environment guide](../environment/README.md). All families use `data/inputs/full_pool.fasta` and `data/inputs/full_filtered_accessions.txt` by default. The following commands show one configuration per family; select another model/ID pair from the table as needed.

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

SaProt requires a JSON object mapping every accession to a 3Di string with exactly the amino-acid sequence length. ProtST ESM2 requires `esm2_t33_650M_UR50D.pt` in its backbone directory; ESM1b requires `esm1b_t33_650M_UR50S.pt` and `esm1b_t33_650M_UR50S-contact-regression.pt`; ProtBERT requires its local Transformers model/tokenizer. Each ProteinDT checkpoint directory must contain `protein_model.pth` and `protein2latent_model.pth` for the chosen objective.

Omit `--execute` to preview. `--batch-size` controls inference batching; use `--device cpu --dtype float32` for CPU inference. Preserve default pooling/length policies for registered evaluation: ESM2/ESMC/SaProt use non-padding mean including special tokens; ProTrek uses native CLS projection, ProtST uses its native ESM residue mean or ProtBERT pooler projection, and ProteinDT uses the native BERT pooler projection.

## Evaluate the new cache

Each command writes an NPZ and a same-stem `.metadata.json` sidecar. Keep both. Select the matching method ID and cache when evaluating:

```bash
python3 scripts/evaluate.py --method esm2_8M --split test \
  --emb-cache local/protein/esm2-new.npz \
  --output local/protein/esm2-new-test.json
```

The JSON contains aggregate metrics; `--include-per-query` adds individual scores. For a model outside the registered configurations, use the [ranking submission interface](evaluation.md). Real pretrained forward passes remain unverified.
