# Environment setup

English | [简体中文](README.zh-CN.md)

[Home](../README.md) · [Data](../data/README.md) · [Search](../docs/search.md) · [Protein retrieval](../docs/protein-retrieval.md) · [Text retrieval](../docs/text-retrieval.md) · [Adaptation](../docs/adaptation.md) · [Evaluation](../docs/evaluation.md)

Run installation commands from the repository root. FURETON requires Python 3.10 or later. Downloading data and evaluating supplied caches need only the base environment below; pretrained inference uses separate environments and local model assets.

## Base installation and projection training

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -e '.[data,evaluation]'
python3 -m pip check
```

This installs the Hugging Face client and NumPy. Cached evaluation runs on CPU without PyTorch, Transformers or model weights. [Download the data](../data/README.md) before evaluating.

Two optional locks preserve specific lightweight installations: [core-cp310.txt](locks/core-cp310.txt) pins the TOML backport for Python 3.10; [evaluation-cp313-linux-x86_64.txt](locks/evaluation-cp313-linux-x86_64.txt) pins NumPy 2.4.4 for CPython 3.13, Linux x86_64, glibc ≥ 2.27. In the matching environment, install the selected lock with `python3 -m pip install --require-hashes --only-binary=:all: -r PATH_TO_LOCK` before the base extra. They do not lock the Hugging Face client or model dependencies.

For contrastive projection training, create a separate environment:

```bash
python3 -m venv .venv-training
source .venv-training/bin/activate
python3 -m pip install -e '.[training]'
python3 -m pip check
```

Training uses frozen embeddings and needs NumPy and PyTorch, without backbone model weights. [projection-observed.txt](references/projection-observed.txt) records NumPy 2.4.4 and Torch 2.12.1 from the observed Python 3.13 CPU-test environment; it is a reference constraint set, not a complete installation lock. Choose a [PyTorch build](https://pytorch.org/get-started/locally/) for your device before installing the training extra if you need a particular CUDA version. Continue with [adaptation](../docs/adaptation.md).

## Protein inference environments

Install only the environment for the family you will run. The recipes below use observed versions or upstream requirements as starting points; full pretrained inference and fresh installation of every model environment have not been verified. Keep older model packages separate from the training extra and ESMC. CUDA examples require a compatible NVIDIA driver; CPU-only installations can use the PyTorch CPU wheel index.

For **ESM2, SaProt and ProteinDT**, create one environment per family. Set `FURETON_MODEL` to `esm2`, `saprot` or `proteindt`; the package versions below come from the observed ESM2/SaProt environment and provide the dependencies used by FURETON's ProteinDT loader.

```bash
FURETON_MODEL=esm2
conda create -n "fureton-${FURETON_MODEL}" python=3.10 pip -y
conda activate "fureton-${FURETON_MODEL}"
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install numpy==1.26.4 transformers==4.30.1 tokenizers==0.13.3
python -m pip install -e .
```

| Family and upstream assets | Required local inputs |
|---|---|
| [ESM2](https://github.com/facebookresearch/esm) | Transformers-format model weights, configuration and tokenizer in `--model-dir`. |
| [SaProt](https://github.com/mingkaid/SaProt) | Model/tokenizer directory plus `--three-di`: accession-to-3Di JSON with complete, sequence-aligned coverage. |
| [ProteinDT](https://github.com/chao1224/ProteinDT) | Selected objective's `protein_model.pth` and `protein2latent_model.pth` in `--model-dir`, plus local ProtBERT model/tokenizer assets in `--backbone-dir`. No ProteinDT checkout is required. |

**ESMC** uses the supplied [isolated environment](esmc-fixed.yml): Python 3.12.14, Torch 2.11.0+cu126, Transformers 4.57.6 and `esm` 3.4.1.

```bash
conda env create -f environment/esmc-fixed.yml
conda activate fureton-esmc-fixed
python -m pip install -e '.[evaluation]'
```

Supply the selected ESMC model's local checkpoint, config and tokenizer directory. The loader uses FP32/SDPA; keep `fair-esm`, `xformers`, `flash_attn` and `transformer_engine` out of this environment.

**ProTrek** uses its [protein encoder source](https://github.com/westlake-repl/ProTrek/tree/6b3877fedfaa13855ca7dd969e3ea259ebb309b3). Its required protein-path packages are Torch, Transformers and tqdm; the upstream reference pins Torch 2.0.1 and Transformers 4.28.0.

```bash
conda create -n fureton-protrek python=3.10 pip -y
conda activate fureton-protrek
git clone https://github.com/westlake-repl/ProTrek.git local/upstream/ProTrek
git -C local/upstream/ProTrek checkout 6b3877fedfaa13855ca7dd969e3ea259ebb309b3
python -m pip install torch==2.0.1 transformers==4.28.0 'numpy<2' tqdm
python -m pip install -e .
```

Pass that directory as `--checkout`, together with the ProTrek checkpoint and its matching protein-backbone configuration directory.

**ProtST** needs [TorchDrug and its graph extensions](https://github.com/DeepGraphLearning/ProtST/tree/db53a76ed2430eb66dd9c8134ace99fd60980fb3). The following adapts the upstream environment to FURETON's Python 3.10 minimum; the original upstream recipe used Python 3.9.

```bash
conda create -n fureton-protst python=3.10 pip -y
conda activate fureton-protst
conda install pytorch=2.0.0 pytorch-cuda=11.7 -c pytorch -c nvidia -y
conda install torchdrug pytorch-sparse pytorch-scatter pytorch-cluster -c pytorch -c pyg -c milagraph -y
python -m pip install fair-esm==2.0.0 transformers==4.30.1 'numpy<2' easydict pyyaml lmdb
python -m pip install -e .
git clone https://github.com/DeepGraphLearning/ProtST.git local/upstream/ProtST
git -C local/upstream/ProtST checkout db53a76ed2430eb66dd9c8134ace99fd60980fb3
```

Supply `--checkout`, the contrastive `--checkpoint` and the selected ESM/ProtBERT backbone assets. See [protein retrieval](../docs/protein-retrieval.md) for exact filenames and commands for all six families.

## Text encoding

Create a separate Python 3.10 environment using the [text-encoding dependencies](text-encoding.txt):

```bash
conda create -n fureton-text python=3.10 pip -y
conda activate fureton-text
python -m pip install --extra-index-url https://download.pytorch.org/whl/cu124 \
  -r environment/text-encoding.txt
python -m pip install -e .
```

This installs Torch 2.6.0+cu124, Transformers 4.40.2 and Sentence-Transformers 3.0.1. Start with [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2), the shared encoder for the five primary text methods. Download a complete local Sentence-Transformers model, including tokenizer and pooling modules, then pass it through `--model-dir`. Jasper, QZhou and STS additionally require their own complete model assets and any dependencies declared by their custom modules; this dependency recipe does not establish that all four models execute successfully. Encoder IDs and assets are listed in [text retrieval](../docs/text-retrieval.md).

## Text generation

Use a separate environment for each generator. Set `FURETON_GENERATOR` to `evolla`, `prot2text` or `instructbiomol`, create its base environment, then install only that generator's packages below.

```bash
FURETON_GENERATOR=evolla
conda create -n "fureton-${FURETON_GENERATOR}" python=3.10 pip -y
conda activate "fureton-${FURETON_GENERATOR}"
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install 'numpy<2' -e .
```

| Generator | Install in its own environment |
|---|---|
| [Evolla](https://github.com/westlake-repl/Evolla) | `python -m pip install transformers==4.57.6 sentencepiece` — this Transformers release includes the Evolla model and processor classes. |
| [Prot2Text-V2](https://huggingface.co/xiao-fei/Prot2Text-V2-11B-Instruct-hf) | `python -m pip install transformers==4.50.3 accelerate sentencepiece` — 4.50.3 is the version recorded in the supplied model config, an installation starting point rather than a verified requirement. |
| [InstructBioMol](https://github.com/HICAI-ZJU/InstructBioMol/tree/ff8433f7a894205e491136fd86fbdf14f6878d04) | `python -m pip install transformers==4.31.0 tokenizers==0.13.3 sentencepiece==0.2.0 einops==0.6.1 selfies==2.1.2 torch-geometric==2.3.1` |

For InstructBioMol, also install the graph extension imported by the upstream code and obtain its source:

```bash
python -m pip install torch-scatter==2.1.2 -f https://data.pyg.org/whl/torch-2.6.0+cu124.html
git clone https://github.com/HICAI-ZJU/InstructBioMol.git local/upstream/InstructBioMol
git -C local/upstream/InstructBioMol checkout ff8433f7a894205e491136fd86fbdf14f6878d04
```

The InstructBioMol recipe above combines upstream protein-path dependencies with Python 3.10 and Torch 2.6 for this CLI; upstream originally used Python 3.8. Its imported modules still need graph packages even when generating only protein descriptions. If you change Torch/CUDA, select the corresponding [PyG extension wheels](https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html).

| Generator | Assets required by `generate_descriptions.py` |
|---|---|
| Evolla | Transformers-compatible model and processor directories, plus accession-to-3Di JSON. |
| Prot2Text-V2 | Model weights and local custom Python model files, ESM tokenizer and Llama tokenizer directories. |
| InstructBioMol | Model directory containing `pytorch_model.bin`, Llama config/tokenizer, the source checkout, ESM and SaProt model/tokenizer directories, ordered 4,712-motif vocabulary and aligned 3Di JSON. |

InterProScan descriptions need Docker and the matching InterProScan data directory. Install Docker using its [official guide](https://docs.docker.com/engine/install/), then fetch the image with `docker pull interpro/interproscan:5.78-109.0`. Swiss-Prot extraction needs a local DAT(.gz) file. Continue with [text retrieval](../docs/text-retrieval.md) for generation, parsing and encoding commands.

## Search tools and output paths

Install [MMseqs2](https://github.com/soedinglab/MMseqs2) and [Foldseek](https://github.com/steineggerlab/foldseek) only when running new searches; supplied M8 records can be evaluated in the base environment.

```bash
conda create -n fureton-search -c conda-forge -c bioconda python=3.10 pip mmseqs2 foldseek -y
conda activate fureton-search
python -m pip install -e .
mmseqs version
foldseek version
```

Foldseek needs one `ACCESSION.pdb` file per selected protein in a local directory. Use `--tool` to select an existing executable; see [search](../docs/search.md) for complete commands. The installation above selects available tool builds; benchmark recipe revisions are recorded in `configs/search.toml`.

Model weights, external source checkouts, structure coordinates and 3Di inputs are supplied separately from the benchmark packages. Inference reads the explicit local assets. Use new repository-relative paths under `local/` for generated caches, descriptions, checkpoints and evaluation reports; keep each cache's `.metadata.json` sidecar. External model/input paths may be absolute. CLI paths resolve relative to this checkout; `PROJECT_ROOT` can select a different checkout. Generation and protein embedding use `--execute`, text parsing/encoding use `--build`, and InterProScan uses `--run`; omitting these flags previews the operation.
