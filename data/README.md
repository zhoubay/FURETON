# Data

English | [简体中文](README.zh-CN.md)

FURETON provides a fixed collection of **89,116 proteins** with sequences, retrieval labels, search results, embeddings, descriptions, and projection heads. Download the ready-to-use data from [XibinBayesZhou/FURETON](https://huggingface.co/datasets/XibinBayesZhou/FURETON).

## Download what you need

Run from the repository root after [installation](../environment/README.md):

```bash
python -m pip install -e ".[data]"
python scripts/download_data.py --package benchmark-core
```

Repeat `--package` to select several packages; omit it to download all five.

| Task | Packages |
|---|---|
| Evaluate your model's rankings | `benchmark-core` |
| Evaluate supplied MMseqs2 / Foldseek results | `benchmark-core`, `search-records` |
| Evaluate protein embeddings | `benchmark-core`, `protein-caches` |
| Encode descriptions or evaluate text embeddings | `benchmark-core`, `text-methods` |
| Train a new projection head | `benchmark-core`, `protein-caches` |
| Use supplied projection heads or adapted embeddings | `benchmark-core`, `protein-caches`, `adaptation` |

```bash
python scripts/download_data.py --package benchmark-core --package protein-caches
```

| Package | Download size | Installed data |
|---|---:|---:|
| `benchmark-core` | 173 MB | 353 MB |
| `protein-caches` | 3.51 GB | 3.51 GB |
| `text-methods` | 2.85 GB | 3.12 GB |
| `adaptation` | 354 MB | 355 MB |
| `search-records` | 834 MB | 2.44 GB |

Sizes use decimal units. All packages require about **9.78 GB** of installed data, plus downloaded archives and temporary extraction space. Model weights, PDB coordinates, and 3Di inputs are supplied separately when running models or new structure searches.

Files are restored to `data/`. The downloader checks archive and file hashes, reuses matching files, and rejects conflicting local files. It installs only data needed by the supported workflows. An explicit version can be selected with `--revision`; the default is `main`.

For offline use, point to the directory containing the same five archives:

```bash
python scripts/download_data.py --archive-dir /path/to/FURETON-data --package benchmark-core
```

## Files you will use

| Path under `data/` | Purpose |
|---|---|
| `benchmark/benchmark_final.json` | Fixed training relations and evaluation labels |
| `benchmark/split_train_val_test.json` | Train, validation, and test accession lists |
| `inputs/full_pool.fasta` | Protein sequences for searches and model input |
| `inputs/full_filtered_accessions.txt` | One accession per line for the full protein pool |
| `search/` | MMseqs2 and Foldseek M8 results |
| `embeddings/` | Protein, text, and adapted NPZ caches |
| `text/` | Five sources of descriptions as accession/description JSONL |
| `checkpoints/` | Eight trained projection heads |
| `metadata/` | Cache, description, and checkpoint metadata required by the loaders |

The small split file and metadata accompany the code checkout. Keep each cache or checkpoint with its metadata; loaders check their identities. Method IDs and cache locations are listed in [the method registry](../configs/methods.json). User-generated outputs belong under a new `local/` path.

## Benchmark definition

The pool consists of reviewed Swiss-Prot proteins, 40–2,000 residues long, with an available AlphaFold structure accession and retained GO evidence. Eligibility used Swiss-Prot `2026_02`; annotations used a GPAD file whose header references GO `2026-07-26`, with ontology release `2025-07-22` for ancestor propagation. Use the supplied sequences and labels to keep the benchmark fixed.

| Stage | Queries / proteins | Candidate collection |
|---|---:|---|
| Training | 88,116 proteins | Training proteins |
| Validation | 500 queries | All 88,116 training proteins |
| Test | 500 queries | All 88,616 training + validation proteins |

Whole components of the joint sequence/structure similarity graph are assigned to splits. Edges use returned MMseqs2 sequence identity above 50% or Foldseek alignment TM-score above 0.5, with at least 0.8 coverage on both proteins. These controls apply to returned search records.

GO annotations propagate through `is_a` ancestors. Two proteins are relevant when they share a term with `IC(t) = -log10(f(t) / 89116) >= 3`, where `f(t)` is its frequency in the full pool. Molecular Function (MF), Biological Process (BP), and Cellular Component (CC) are evaluated separately; ALL is their union. See [evaluation](../docs/evaluation.md) for metrics and submission formats.

Use training relations for adaptation and validation for model selection. Test labels are for final scoring; zero-shot representations and rankings must not use evaluation labels or equivalent GO supervision. Missing relevance means insufficient shared annotation evidence, not proven biological dissimilarity. Annotation-derived text has different information access from sequence-only methods, and similarity controls do not rule out overlap with model pretraining data.

[Back to the usage guide](../README.md)
