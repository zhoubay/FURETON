# 环境安装

[English](README.md) | 简体中文

[首页](../README.zh-CN.md) · [数据](../data/README.zh-CN.md) · [传统搜索](../docs/search.zh-CN.md) · [蛋白嵌入检索](../docs/protein-retrieval.zh-CN.md) · [文本检索](../docs/text-retrieval.zh-CN.md) · [对比学习适配](../docs/adaptation.zh-CN.md) · [评估](../docs/evaluation.zh-CN.md)

请在仓库根目录执行安装命令。FURETON 需要 Python 3.10 或更新版本。下载数据、评估已有缓存只需下面的基础环境；预训练模型推理使用独立环境和本地模型文件。

## 基础安装与投影训练

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -e '.[data,evaluation]'
python3 -m pip check
```

这会安装 Hugging Face 客户端和 NumPy。缓存评估可在 CPU 上运行，无需 PyTorch、Transformers 或模型权重。评估前先[下载数据](../data/README.zh-CN.md)。

两份可选锁文件保留了特定的轻量安装组合：[core-cp310.txt](locks/core-cp310.txt) 固定 Python 3.10 的 TOML 兼容包；[evaluation-cp313-linux-x86_64.txt](locks/evaluation-cp313-linux-x86_64.txt) 固定适用于 CPython 3.13、Linux x86_64、glibc ≥ 2.27 的 NumPy 2.4.4。在对应环境中，可先运行 `python3 -m pip install --require-hashes --only-binary=:all: -r PATH_TO_LOCK` 安装所选锁文件，再安装基础 extra。它们不锁定 Hugging Face 客户端或模型依赖。

对比学习投影训练请另建环境：

```bash
python3 -m venv .venv-training
source .venv-training/bin/activate
python3 -m pip install -e '.[training]'
python3 -m pip check
```

训练读取固定蛋白嵌入，需要 NumPy 和 PyTorch，无需骨干模型权重。[projection-observed.txt](references/projection-observed.txt) 记录了已有 Python 3.13 CPU 测试环境的 NumPy 2.4.4 和 Torch 2.12.1；它是参考约束，不是完整安装锁。需要特定 CUDA 版本时，先为设备选择对应的 [PyTorch 安装包](https://pytorch.org/get-started/locally/)，再安装 training extra。使用方法见[对比学习适配](../docs/adaptation.zh-CN.md)。

## 蛋白模型推理环境

只安装将要运行的模型环境。下面以已有版本记录或上游依赖作为安装起点；尚未验证每个模型环境的全新安装及真实预训练权重推理。旧模型依赖应与 training extra、ESMC 分开。CUDA 示例需要兼容的 NVIDIA 驱动；仅用 CPU 时可使用 PyTorch 的 CPU wheel 源。

**ESM2、SaProt 和 ProteinDT** 各建独立环境。将 `FURETON_MODEL` 设为 `esm2`、`saprot` 或 `proteindt`；下面的版本来自已有 ESM2/SaProt 环境，也覆盖 FURETON 的 ProteinDT 加载器所用基础依赖。

```bash
FURETON_MODEL=esm2
conda create -n "fureton-${FURETON_MODEL}" python=3.10 pip -y
conda activate "fureton-${FURETON_MODEL}"
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install numpy==1.26.4 transformers==4.30.1 tokenizers==0.13.3
python -m pip install -e .
```

| 模型及上游资源 | 所需本地输入 |
|---|---|
| [ESM2](https://github.com/facebookresearch/esm) | `--model-dir` 中的 Transformers 格式权重、配置和 tokenizer。 |
| [SaProt](https://github.com/mingkaid/SaProt) | 模型/tokenizer 目录，以及 `--three-di` 指定的 accession 到 3Di 字符串 JSON；必须完整覆盖并与序列等长。 |
| [ProteinDT](https://github.com/chao1224/ProteinDT) | `--model-dir` 中与所选目标对应的 `protein_model.pth`、`protein2latent_model.pth`，以及 `--backbone-dir` 中的 ProtBERT 模型/tokenizer；无需 ProteinDT 源码目录。 |

**ESMC** 使用已有[独立环境文件](esmc-fixed.yml)：Python 3.12.14、Torch 2.11.0+cu126、Transformers 4.57.6 和 `esm` 3.4.1。

```bash
conda env create -f environment/esmc-fixed.yml
conda activate fureton-esmc-fixed
python -m pip install -e '.[evaluation]'
```

提供所选 ESMC 模型的本地 checkpoint、配置和 tokenizer 目录。加载器使用 FP32/SDPA；不要在此环境安装 `fair-esm`、`xformers`、`flash_attn` 或 `transformer_engine`。

**ProTrek** 使用其[蛋白编码器源码](https://github.com/westlake-repl/ProTrek/tree/6b3877fedfaa13855ca7dd969e3ea259ebb309b3)。蛋白分支所需依赖为 Torch、Transformers 和 tqdm；上游参考版本为 Torch 2.0.1、Transformers 4.28.0。

```bash
conda create -n fureton-protrek python=3.10 pip -y
conda activate fureton-protrek
git clone https://github.com/westlake-repl/ProTrek.git local/upstream/ProTrek
git -C local/upstream/ProTrek checkout 6b3877fedfaa13855ca7dd969e3ea259ebb309b3
python -m pip install torch==2.0.1 transformers==4.28.0 'numpy<2' tqdm
python -m pip install -e .
```

将该源码目录作为 `--checkout`，同时提供 ProTrek checkpoint 及其匹配的蛋白骨干配置目录。

**ProtST** 需要 [TorchDrug 及图计算扩展](https://github.com/DeepGraphLearning/ProtST/tree/db53a76ed2430eb66dd9c8134ace99fd60980fb3)。下面将上游环境调整为 FURETON 所需的 Python 3.10；原上游示例使用 Python 3.9。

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

提供 `--checkout`、对比学习 `--checkpoint` 和所选 ESM/ProtBERT 骨干文件。六类模型的具体文件名及运行命令见[蛋白嵌入检索](../docs/protein-retrieval.zh-CN.md)。

## 文本编码

使用[文本编码依赖](text-encoding.txt)创建独立 Python 3.10 环境：

```bash
conda create -n fureton-text python=3.10 pip -y
conda activate fureton-text
python -m pip install --extra-index-url https://download.pytorch.org/whl/cu124 \
  -r environment/text-encoding.txt
python -m pip install -e .
```

这会安装 Torch 2.6.0+cu124、Transformers 4.40.2 和 Sentence-Transformers 3.0.1。建议从五条主要文本流程共同使用的 [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) 开始。下载完整的本地 Sentence-Transformers 模型，包括 tokenizer 和 pooling 模块，通过 `--model-dir` 指定。Jasper、QZhou 和 STS 还需要各自完整模型文件及自定义模块声明的依赖；该依赖配置不代表四个模型都已成功执行。编码器 ID 和模型资源见[文本检索](../docs/text-retrieval.zh-CN.md)。

## 文本生成

每个生成器各建独立环境。将 `FURETON_GENERATOR` 设为 `evolla`、`prot2text` 或 `instructbiomol`，创建基础环境后，只安装下表中对应生成器的包。

```bash
FURETON_GENERATOR=evolla
conda create -n "fureton-${FURETON_GENERATOR}" python=3.10 pip -y
conda activate "fureton-${FURETON_GENERATOR}"
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install 'numpy<2' -e .
```

| 生成器 | 在其独立环境中安装 |
|---|---|
| [Evolla](https://github.com/westlake-repl/Evolla) | `python -m pip install transformers==4.57.6 sentencepiece`；该 Transformers 版本包含 Evolla 模型和 processor 类。 |
| [Prot2Text-V2](https://huggingface.co/xiao-fei/Prot2Text-V2-11B-Instruct-hf) | `python -m pip install transformers==4.50.3 accelerate sentencepiece`；4.50.3 来自已有模型配置，是安装起点，尚未确认为推理必需版本。 |
| [InstructBioMol](https://github.com/HICAI-ZJU/InstructBioMol/tree/ff8433f7a894205e491136fd86fbdf14f6878d04) | `python -m pip install transformers==4.31.0 tokenizers==0.13.3 sentencepiece==0.2.0 einops==0.6.1 selfies==2.1.2 torch-geometric==2.3.1` |

InstructBioMol 还需安装上游源码导入的图计算扩展，并取得源码：

```bash
python -m pip install torch-scatter==2.1.2 -f https://data.pyg.org/whl/torch-2.6.0+cu124.html
git clone https://github.com/HICAI-ZJU/InstructBioMol.git local/upstream/InstructBioMol
git -C local/upstream/InstructBioMol checkout ff8433f7a894205e491136fd86fbdf14f6878d04
```

上述 InstructBioMol 配方将上游蛋白分支依赖与本 CLI 的 Python 3.10、Torch 2.6 组合使用；上游原环境为 Python 3.8。即使只生成蛋白描述，其模块导入也需要图计算依赖。若更换 Torch/CUDA，请选择对应的 [PyG 扩展 wheel](https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html)。

| 生成器 | `generate_descriptions.py` 所需模型资源 |
|---|---|
| Evolla | Transformers 兼容的模型目录、processor 目录，以及 accession 到 3Di 字符串的 JSON。 |
| Prot2Text-V2 | 模型权重、本地自定义 Python 模型文件、ESM tokenizer 和 Llama tokenizer 目录。 |
| InstructBioMol | 包含 `pytorch_model.bin`、Llama 配置/tokenizer 的模型目录、上游源码、ESM 与 SaProt 模型/tokenizer 目录、有序的 4,712 个 motif 词表、等长对齐的 3Di JSON。 |

InterProScan 描述需要 Docker 和匹配版本的 InterProScan 数据目录。按[官方说明](https://docs.docker.com/engine/install/)安装 Docker，然后执行 `docker pull interpro/interproscan:5.78-109.0` 获取镜像。Swiss-Prot 描述提取需要本地 DAT(.gz) 文件。生成、解析和编码命令见[文本检索](../docs/text-retrieval.zh-CN.md)。

## 搜索工具与输出路径

只有运行新搜索时才需要安装 [MMseqs2](https://github.com/soedinglab/MMseqs2) 和 [Foldseek](https://github.com/steineggerlab/foldseek)；已有 M8 记录可直接在基础环境中评估。

```bash
conda create -n fureton-search -c conda-forge -c bioconda python=3.10 pip mmseqs2 foldseek -y
conda activate fureton-search
python -m pip install -e .
mmseqs version
foldseek version
```

Foldseek 需要本地结构目录，其中每个选中的蛋白都有对应的 `ACCESSION.pdb`。可用 `--tool` 指定已有可执行文件；完整命令见[传统搜索](../docs/search.zh-CN.md)。上述安装会选择可用的工具构建版本；基准搜索配方的参考版本记录在 `configs/search.toml`。

模型权重、外部源码、结构坐标及 3Di 输入需另行准备，不包含在基准数据包内。推理读取显式指定的本地文件。新缓存、描述、checkpoint 和评估报告使用仓库相对路径，写入 `local/` 下的新文件或目录；保留缓存对应的 `.metadata.json`。外部模型和输入可以使用绝对路径。CLI 相对路径以本仓库为基准，`PROJECT_ROOT` 可指定另一份 checkout。生成和蛋白编码使用 `--execute`，文本解析/编码使用 `--build`，InterProScan 使用 `--run`；省略这些参数时只预览。
