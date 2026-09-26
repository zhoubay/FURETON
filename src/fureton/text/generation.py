"""Local protein-to-text generation with explicit, inspectable input recipes.

Imports are lightweight. Only load_generator allocates a pretrained model;
recipe and preparation helpers neither import frameworks nor read GO labels.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path

from fureton.paths import project_root, repository_path

METHODS = ("evolla", "prot2text_v2", "instructbiomol")


def generation_recipe(method, root=None):
    if method not in METHODS:
        raise ValueError("Unknown generation method")
    config = json.loads(repository_path(project_root(root), "configs/text_generation.json").read_text())
    if config.get("schema_version") != "1.0" or set(config.get("methods", {})) != set(METHODS):
        raise ValueError("Invalid generation recipe catalogue")
    recipe = config["methods"][method]
    if recipe.get("decoding") != {"do_sample": False, "num_beams": 1, "max_new_tokens": 256}:
        raise ValueError("The paper recipe requires greedy decoding and 256 new tokens")
    fixed_limits = {
        "evolla":{"protein_max_length_residues":1024,"protein_tokenizer_positions_with_special_tokens":1026,"text_max_length_tokens":512},
        "prot2text_v2":{"sequence_max_length_residues":1024,"esm_special_tokens":2},
        "instructbiomol":{"esm_max_length_tokens":512,"saprot_max_length_tokens":512,"llama_max_length_tokens":450,
            "projector_hidden_size":512,"projector_encoder_layers":2,"projector_decoder_layers":2,
            "projector_num_protein_tokens":32,"num_protein_motifs":4712},
    }
    if any(type(recipe.get(k)) is not int or recipe[k] != value for k,value in fixed_limits[method].items()):
        raise ValueError("Generation limits/architecture differ from the paper recipe")
    return {"method": method, "recipe_kind": config["recipe_kind"], **recipe}


def _sequences(sequences):
    sequences = list(sequences)
    if not sequences or any(not isinstance(s, str) or not s or any(c.isspace() for c in s) for s in sequences):
        raise ValueError("Expected nonempty protein sequence strings without whitespace")
    return sequences


def prepare_proteins(method, sequences, three_di=None):
    """Apply only the source-specific structure alignment/truncation policy."""
    sequences = _sequences(sequences)
    if method not in METHODS:
        raise ValueError("Unknown generation method")
    if method == "prot2text_v2":
        if three_di is not None:
            raise ValueError("Prot2Text-V2 receives sequence only")
        return [s[:1024] for s in sequences]
    if three_di is None or len(three_di) != len(sequences):
        raise ValueError("Every requested protein requires a 3Di input")
    if any(not isinstance(s, str) or any(c.isspace() for c in s) for s in three_di):
        raise ValueError("3Di inputs must be strings without whitespace")
    if method == "evolla":
        return [{"aa_seq": aa, "foldseek": structural[:len(aa)].ljust(len(aa), "#")}
                for aa, structural in zip(sequences, three_di)]
    from fureton.models.adapters import interleave_saprot
    return (sequences, interleave_saprot(sequences, three_di))


def postprocess_evolla(text):
    if "assistant\n\n" in text:
        return "".join(text.split("assistant\n\n")[1:]).strip()
    for marker in ("<|eot_id|>", "<|start_header_id|>assistant<|end_header_id|>"):
        if marker in text:
            return text.split(marker)[-1].strip()
    return text.strip()


def local_asset(path, name, *, directory=True):
    if path is None:
        raise ValueError(f"{name} requires an explicit local input")
    value = Path(path).expanduser().resolve()
    if not (value.is_dir() if directory else value.is_file()):
        raise ValueError(f"Missing local {name}")
    return value


def asset_files(directory, label):
    suffixes = {".json", ".txt", ".model", ".safetensors", ".bin", ".pt", ".pth", ".py", ".jinja"}
    return {f"{label}/{p.relative_to(directory).as_posix()}": p for p in sorted(directory.rglob("*"))
            if p.is_file() and p.suffix in suffixes and not any(part.startswith(".") for part in p.relative_to(directory).parts)}


@dataclass
class TextGenerator:
    method: str
    recipe: dict
    model: object
    device: object
    dtype: str
    processor: object = None
    esm_tokenizer: object = None
    llama_tokenizer: object = None
    motifs: tuple = ()
    source_files: dict = field(default_factory=dict)
    loader_metadata: dict = field(default_factory=dict)
    source_stats: dict = field(default_factory=dict)

    @property
    def metadata(self):
        return {"method": self.method, "recipe": self.recipe, "dtype": self.dtype,
                "model_revision": "unknown", "processor_revision": "unknown",
                "generation_commit": "unknown", "new_generation": True,
                "historical_generation_reproduction_claimed": False, **self.loader_metadata}

    def generate_batch(self, sequences, three_di=None):
        import torch
        sequences = _sequences(sequences)
        prepared = prepare_proteins(self.method, sequences, three_di)
        with torch.no_grad():
            if self.method == "evolla":
                messages = [{"role":"system", "content":self.recipe["system_prompt"]},
                            {"role":"user", "content":self.recipe["user_prompt"]}]
                inputs = self.processor(proteins=prepared, messages_list=[messages for _ in sequences],
                                        return_tensors="pt", padding="longest").to(self.device)
                generated = self.model.generate(**inputs, **self.recipe["decoding"],
                                                pad_token_id=self.processor.tokenizer.pad_token_id)
                answers = [postprocess_evolla(t) for t in self.processor.batch_decode(generated, skip_special_tokens=True)]
            elif self.method == "prot2text_v2":
                proteins = self.esm_tokenizer(prepared, return_tensors="pt", padding="longest").to(self.device)
                expected = [len(s) + self.recipe["esm_special_tokens"] for s in prepared]
                counts = proteins["attention_mask"].sum(dim=1).tolist()
                if counts != expected:
                    raise ValueError("ESM token count must equal residues plus two special tokens")
                conversations = [[{"role":"system", "content":self.recipe["system_prompt"]},
                    {"role":"user", "content":self.recipe["user_prompt_prefix"] + self.recipe["placeholder_token"] * n}]
                    for n in expected]
                prompt = self.llama_tokenizer.apply_chat_template(conversations, add_generation_prompt=True,
                    tokenize=True, return_tensors="pt", return_dict=True, padding=True)
                placeholder_counts = ((prompt["input_ids"] == self.recipe["placeholder_token_id"]) * prompt["attention_mask"]).sum(dim=1).tolist()
                if placeholder_counts != expected:
                    raise ValueError("Decoder placeholders do not align with ESM tokens")
                generated = self.model.generate(inputs=prompt["input_ids"].to(self.device),
                    attention_mask=prompt["attention_mask"].to(self.device),
                    protein_input_ids=proteins["input_ids"], protein_attention_mask=proteins["attention_mask"],
                    **self.recipe["decoding"], eos_token_id=self.recipe["eos_token_id"],
                    pad_token_id=self.recipe["pad_token_id"], return_dict_in_generate=False)
                if isinstance(generated, tuple):
                    generated = generated[0]
                if generated.ndim == 3:
                    generated = generated[:, 0]
                answers = [text.strip() for text in self.llama_tokenizer.batch_decode(generated, skip_special_tokens=True)]
            else:
                aa, saprot = prepared
                inputs = {"input_seqs":list(aa), "target_seqs":[""] * len(aa), "input_enc_seqs":list(aa),
                    "input_enc_fps":[[i for i,motif in enumerate(self.motifs) if motif in s] for s in aa],
                    "input_modality":"protein", "target_modality":"text",
                    "instructions":[self.recipe["instruction"]] * len(aa), "data_name":"fureton_generation"}
                self.model.llama_model.generation_config.do_sample = False
                answers = self.model.generate((aa, saprot), inputs, "text", num_beams=1, max_new_tokens=256)
                answers = [text.strip() for text in answers]
        if len(answers) != len(sequences) or any(not isinstance(text, str) for text in answers):
            raise ValueError("Generator output is not aligned with the requested proteins")
        return answers


def load_generator(method, *, assets, root=None, device="cpu", dtype="bfloat16"):
    recipe = generation_recipe(method, root)
    paths = {key:local_asset(assets.get(key), key, directory=key != "motif_file")
             for key in recipe["required_assets"]}
    if dtype not in {"bfloat16", "float16", "float32"}:
        raise ValueError("Unsupported generation dtype")
    sources = {}
    for key, path in paths.items():
        if key != "checkout":
            sources.update(asset_files(path, key) if path.is_dir() else {key:path})
    motifs = ()
    if method == "instructbiomol":
        sources.update(asset_files(paths["checkout"] / "code","external_code"))
        motifs = tuple(line.strip() for line in paths["motif_file"].read_text().splitlines() if line.strip())
        if len(motifs) != recipe["num_protein_motifs"]:
            raise ValueError("InstructBioMol requires the ordered 4712-motif vocabulary")
    source_stats = {name:(path.stat().st_size,path.stat().st_mtime_ns,path.stat().st_ino) for name,path in sources.items()}
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    target = torch.device(device)
    if method == "evolla":
        from transformers import EvollaForProteinText2Text, EvollaProcessor
        processor = EvollaProcessor.from_pretrained(str(paths["processor_dir"]), local_files_only=True)
        if (getattr(processor, "protein_max_length", None), getattr(processor, "text_max_length", None)) != (1024, 512):
            raise ValueError("Evolla processor must retain protein_max_length=1024 and text_max_length=512")
        model = EvollaForProteinText2Text.from_pretrained(str(paths["model_dir"]), local_files_only=True,
                                                        torch_dtype=getattr(torch,dtype)).to(target).eval()
        adapter = TextGenerator(method,recipe,model,target,dtype,processor=processor,source_files=sources)
    elif method == "prot2text_v2":
        # The custom architecture is executed only from the explicit local model directory.
        model = AutoModelForCausalLM.from_pretrained(str(paths["model_dir"]), trust_remote_code=True,
            local_files_only=True, torch_dtype=getattr(torch,dtype)).to(target).eval()
        esm = AutoTokenizer.from_pretrained(str(paths["esm_tokenizer_dir"]), local_files_only=True)
        llama = AutoTokenizer.from_pretrained(str(paths["llama_tokenizer_dir"]), local_files_only=True,
                                             pad_token=recipe["pad_token"])
        llama.padding_side = "left"
        if (llama.convert_tokens_to_ids(recipe["placeholder_token"]) != recipe["placeholder_token_id"]
                or llama.pad_token_id != recipe["pad_token_id"]
                or getattr(model.config,"placeholder_id",None) != recipe["placeholder_token_id"]):
            raise ValueError("Prot2Text-V2 tokenizer/config special token identities differ from its recipe")
        adapter = TextGenerator(method,recipe,model,target,dtype,esm_tokenizer=esm,llama_tokenizer=llama,source_files=sources)
    else:
        from .generation_instructbiomol import load_protein_generator
        model, evidence, code = load_protein_generator(paths,recipe,target,getattr(torch,dtype))
        adapter = TextGenerator(method,recipe,model,target,dtype,motifs=motifs,
                                source_files={**sources,**code},loader_metadata=evidence)
    adapter.source_stats = source_stats
    for name,path in adapter.source_files.items():
        if (path.stat().st_size,path.stat().st_mtime_ns,path.stat().st_ino) != source_stats[name]:
            raise ValueError("Generation asset changed while loading")
    for parameter in adapter.model.parameters():
        parameter.requires_grad_(False)
    return adapter
