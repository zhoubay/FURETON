# Text-based protein retrieval

English | [简体中文](text-retrieval.zh-CN.md)

[Home](../README.md) · [Environment](../environment/README.md) · [Evaluation](evaluation.md)

The pipeline is **protein → functional description → text embedding → cosine retrieval**. Evolla, Prot2Text-V2 and InstructBioMol generate descriptions; InterProScan and Swiss-Prot provide annotation text. The five primary methods use all-MiniLM-L6-v2 to encode descriptions.

## Evaluate supplied embeddings

```bash
python3 -m pip install -e ".[data,evaluation]"
python3 scripts/download_data.py --package benchmark-core --package text-methods
python3 scripts/evaluate.py --method evolla_minilm --split test \
  --output local/text/evolla-saved-test.json
```

The saved-cache example runs on CPU without generator or encoder weights. Select any method below with `--method` and a new result path.

| Pipeline | Method ID | Supplied description JSONL |
|---|---|---|
| Evolla | `evolla_minilm` | `data/text/evolla_10B_dpo_v4.jsonl` |
| Prot2Text-V2 | `prot2text_v2` | `data/text/prot2text_v2.jsonl` |
| InstructBioMol | `instructbiomol` | `data/text/instructbiomol.jsonl` |
| InterProScan | `interproscan` | `data/text/interproscan_text.jsonl` |
| Swiss-Prot | `swissprot` | `data/text/swissprot_text.jsonl` |

## Generate or extract descriptions

For new descriptions, prepare the method-specific runtime and local model assets from the [environment guide](../environment/README.md). The default protein inputs are `data/inputs/full_pool.fasta` and `data/inputs/full_filtered_accessions.txt`.

### Learned generators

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

Evolla and InstructBioMol require an accession-to-3Di JSON object covering the requested proteins; InstructBioMol requires exact sequence/token length alignment. Its motif file must contain 4,712 text lines, one motif per line, in the official order. Prot2Text-V2 uses sequences only. Generation is greedy with at most 256 new tokens. Each command writes the description JSONL and a `.metadata.json` sidecar; omit `--execute` to preview, and adjust `--batch-size` or `--dtype` for your runtime.

### InterProScan

Prepare the local Docker image and InterProScan database as described in the environment guide. Run annotation, then extract descriptions from its single TSV output:

```bash
python3 scripts/run_interproscan.py --fasta data/inputs/full_pool.fasta \
  --data-dir /path/to/interproscan/data --cpu 8 \
  --output-dir local/text/interproscan-run --run
python3 scripts/build_descriptions.py --source interproscan \
  --input local/text/interproscan-run/*.tsv \
  --accessions data/inputs/full_filtered_accessions.txt \
  --output-dir local/text/interproscan-descriptions --build
```

The parser uses signature descriptions and InterPro descriptions (TSV columns 6 and 13); GO and pathway fields are excluded. Check `audit.json` for proteins with missing descriptions before encoding.

### Swiss-Prot

Supply a local Swiss-Prot DAT or DAT.gz file. Extraction needs only the base Python environment:

```bash
python3 scripts/build_descriptions.py --source swissprot \
  --input /path/to/uniprot_sprot.dat.gz \
  --accessions data/inputs/full_filtered_accessions.txt \
  --output-dir local/text/swissprot-descriptions --build
```

This extracts `DE` full names, FUNCTION text and following indented `CC` continuation lines, and `KW` keywords. It writes `descriptions.jsonl`, `audit.json` and `provenance.json`. Swiss-Prot is an annotation reference: its functional text may overlap the information underlying GO relevance.

## Encode descriptions and evaluate

Prepare the text-encoder environment and a complete local Sentence-Transformers MiniLM directory. Use a supplied JSONL from the table, or the new descriptions above. JSONL rows have `accession` and `description`; every requested protein needs nonempty text.

```bash
python3 scripts/embed_descriptions.py --method evolla_minilm \
  --texts data/text/evolla_10B_dpo_v4.jsonl \
  --model-dir /path/to/all-MiniLM-L6-v2 --device cuda \
  --output local/text/evolla-new.npz --build
python3 scripts/evaluate.py --method evolla_minilm --split test \
  --emb-cache local/text/evolla-new.npz \
  --output local/text/evolla-new-test.json
```

For freshly generated Evolla descriptions, set `--texts local/text/evolla-generated.jsonl`. For other pipelines, change `--method`, `--texts` and output paths together; annotation outputs use `<output-dir>/descriptions.jsonl`. Encoding writes an NPZ plus `.metadata.json`, both needed by evaluation. Omit `--build` to preview. CPU encoding uses `--device cpu`.

The additional Evolla methods reuse its description file: `evolla_jasper` uses `infgrad/Jasper-Token-Compression-600M`, `evolla_qzhou` uses `Kingsoft-LLM/QZhou-Embedding`, and `evolla_sts` uses `Gameselo/STS-multilingual-mpnet-base-v2`. Supply the matching local model directory to the same encoding command. MiniLM accepts up to 256 tokens, Jasper and QZhou 32,768, and STS 128. Installation is covered by the [environment guide](../environment/README.md). Real generator and text-encoder forward passes remain unverified.
