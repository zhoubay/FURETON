# Conventional search

English | [简体中文](search.zh-CN.md)

[Home](../README.md) · [Environment](../environment/README.md) · [Evaluation](evaluation.md)

MMseqs2 ranks by sequence identity; Foldseek ranks by alignment-normalized TM-score. Start with saved search records, or run either tool on the supplied protein pool.

## Evaluate saved records

Prepare the base environment plus the data download extra. Saved-record evaluation needs no search executable.

```bash
python3 scripts/download_data.py --package benchmark-core --package search-records
python3 scripts/evaluate.py --method mmseqs --split test \
  --output local/search/mmseqs-saved.json
python3 scripts/evaluate.py --method foldseek --split test \
  --output local/search/foldseek-saved.json
```

## Run MMseqs2

Install `mmseqs` using the [environment guide](../environment/README.md). The default input is `data/inputs/full_pool.fasta` from `benchmark-core`.

```bash
python3 scripts/run_searches.py --profile paper_mmseqs2 --tool mmseqs \
  --threads 8 --output-dir local/search/mmseqs-new --execute
python3 scripts/evaluate.py --method mmseqs --split test \
  --seq-m8 local/search/mmseqs-new/seq_results_all.m8 \
  --output local/search/mmseqs-new-test.json
```

## Run Foldseek

Install `foldseek` and supply a structure directory containing `ACCESSION.pdb` for every ID in `data/inputs/full_filtered_accessions.txt`. Structure coordinates are separate inputs.

```bash
python3 scripts/run_searches.py --profile paper_foldseek --tool foldseek \
  --structures /path/to/accession_named_pdbs --threads 8 \
  --output-dir local/search/foldseek-new --execute
python3 scripts/evaluate.py --method foldseek --split test \
  --struct-m8 local/search/foldseek-new/struct_results_all.m8 \
  --output local/search/foldseek-new-test.json
```

Each search directory contains its M8 records and command logs. Omit `--execute` to preview; `--tool` accepts an executable path, and `--fasta` or `--structures` changes the input. Keep the benchmark accession coverage when evaluating. Both recipes search the full pool; the evaluator selects the requested split.

Repeated hits use the maximum score. Unreturned candidates remain in the full gallery with score `-inf`; equal scores use ascending accession order. Read aggregate metrics in the output JSON, or add `--include-per-query` for individual queries.
