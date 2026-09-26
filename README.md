# FURETON

English | [简体中文](README.zh-CN.md)

A benchmark for **functional protein retrieval under joint sequence and structure similarity controls**. Use the prepared data to run conventional searches, protein or text retrieval, contrastive adaptation, and evaluation of your own model.

## Get a first result

Run these commands from the repository root with Python 3.10+. The example downloads data from [XibinBayesZhou/FURETON](https://huggingface.co/datasets/XibinBayesZhou/FURETON) and evaluates the supplied ESM2-8M embeddings on CPU; model weights and a GPU are unnecessary.

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -e ".[data,evaluation]"
python3 scripts/download_data.py --package benchmark-core --package protein-caches
python3 scripts/evaluate.py --method esm2_8M --split test \
  --output local/examples/esm2-test.json
```

Read `results` in `local/examples/esm2-test.json` for MAP, Recall@1/5/10/100 and AUROC across ALL/MF/BP/CC. Metrics are fractions. All generated outputs use **new paths under `local/`**; choose another output path when repeating a command.

## Choose your workflow

| Task | Guide |
|---|---|
| Get the prepared data and understand its files | [Data](data/README.md) |
| Set up CPU, search, model or training environments | [Environment](environment/README.md) |
| Run MMseqs2 or Foldseek | [Conventional search](docs/search.md) |
| Use or compute protein embeddings | [Protein retrieval](docs/protein-retrieval.md) |
| Generate, extract and encode descriptions | [Text retrieval](docs/text-retrieval.md) |
| Train and apply a contrastive projection | [Adaptation](docs/adaptation.md) |
| Score a new model and understand the metrics | [Evaluation](docs/evaluation.md) |

The benchmark contains 89,116 proteins: 88,116 train, 500 validation and 500 test. Functional relevance comes from informative shared GO ancestors. Use training relations for adaptation, validation for selection, and test only for final evaluation. See the [evaluation guide](docs/evaluation.md) for the precise protocol.

Cached evaluation and small CPU training tests have been checked; real pretrained-model forward passes and a complete new 20-epoch adaptation run remain unverified.
