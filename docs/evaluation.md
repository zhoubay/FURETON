# Evaluate a new model

English | [简体中文](evaluation.zh-CN.md)

[Home](../README.md) · [Data](../data/README.md) · [Environment](../environment/README.md)

Run your model in its own environment, then submit complete candidate rankings. No model registration, embedding adapter, GPU or NumPy is required by this evaluation interface.

## Prepare data and rankings

```bash
python3 -m pip install -e ".[data]"
python3 scripts/download_data.py --package benchmark-core
```

Read query and candidate IDs from `data/benchmark/split_train_val_test.json`. Every query must rank every candidate exactly once:

| Split | Query list | Gallery for every query |
|---|---|---|
| `test` | `split["test"]`: 500 proteins | `split["train"] + split["val"]`: 88,616 proteins |
| `val` | `split["val"]`: 500 proteins | `split["train"]`: 88,116 proteins |

Write UTF-8 JSONL under `local/`, one query per line. This example shows the format only, with a toy gallery:

```json
{"query":"TOY_QUERY","candidates":["TOY_P3","TOY_P1","TOY_P2"],"scores":[0.9,0.4,0.4]}
```

Scores must be finite numbers, larger meaning more similar. Sort by descending score, then ascending accession for ties. Omit `scores` on every row for rank-only input: MAP and Recall are computed, while AUROC is `null`. Use one mode throughout the file. Top-k-only rankings, missing/extra queries or candidates, and duplicates are rejected.

## Evaluate your model

```bash
python3 scripts/evaluate_rankings.py --input local/my-model/rankings.jsonl \
  --name my-model --split test --include-per-query \
  --output local/my-model/test.json
```

Use `--split val` and validation rankings during model selection. Output is a JSON report with `results["ALL"]`, `results["MF"]`, `results["BP"]` and `results["CC"]`; each contains its eligible query count and metrics. `--include-per-query` adds individual query results. Choose a new output path on every run.

## Runnable format example

This generates complete random rankings without reading relevance labels. It writes approximately 401 MB. Replace the shuffle with your model ranking for an actual evaluation.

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

## Interpret the metrics

Functional relevance uses shared GO `is_a` ancestors with information content `IC >= 3`. MF, BP and CC are evaluated separately; ALL uses their relevance union. A negative label means insufficient shared GO evidence, not experimentally established functional dissimilarity.

MAP is the primary metric. Recall@1/5/10/100 divides the relevant items retrieved in the first k positions by all relevant candidates. Metrics are query-level macro averages over queries with relevant candidates. AUROC additionally requires negative candidates and uses the original scores, awarding half credit to tied positive/negative pairs. Read each metric’s query denominator; it can be smaller than 500. Values are fractions: `0.05` means 5%.

For saved or newly generated registered embeddings/search outputs, use `scripts/evaluate.py` as shown in the method guides. Its `paper-full-gallery-v1` protocol keeps the complete gallery and uses accession order for MAP/Recall score ties. Historical paper numbers used different coverage, tie and AUROC conventions, so new metrics may differ. External rank-only submissions preserve their supplied order.

Use training relations for adaptation and validation for tuning. Keep test labels out of representation construction, candidate scoring and model selection. Zero-shot methods must also exclude equivalent GO supervision; identify annotation references with such supervision separately.
