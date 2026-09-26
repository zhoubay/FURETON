"""Offline protein-only adapters for the benchmark's six model families.

Framework imports and model allocation happen only in load_adapter/embedding.
External code and weights are explicit local inputs. Native projection heads
retain their actual readouts; they are not relabelled as ESM masked means.
"""
from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass, field
import hashlib
import importlib
import importlib.util
from pathlib import Path
import sys

from .pooling import MODES, SPECIAL_TOKEN_POLICIES, pool_hidden, residue_mask

FAMILIES = ("esm2", "esmc", "saprot", "protrek", "protst", "proteindt")
_ESM2 = {"esm2_t6_8m": 320, "esm2_t12_35m": 480, "esm2_t30_150m": 640, "esm2_t33_650m": 1280}
_SAPROT = {"saprot_35m_af2": 480, "saprot_650m_af2": 1280}
_PROTREK = {"protrek_35m": 1024, "protrek_650m": 1024}
_PROTST = {"esm1b": "ESM-1b", "esm2": "ESM-2-650M", "protbert": None}
_PROTEINDT = {"infonce", "ebm_nce_1", "ebm_nce_2"}


def adapter_spec(family, model_name, *, pooling=None, max_length=None):
    """Resolve protocol identity without importing any model framework."""
    family = family.lower()
    name = model_name.lower().removesuffix("_ur50d")
    if family not in FAMILIES:
        raise ValueError(f"Unknown protein model family: {family}")
    if family in {"esm2", "saprot"}:
        choices = _ESM2 if family == "esm2" else _SAPROT
        if name not in choices:
            raise ValueError(f"Unsupported {family} model: {model_name}")
        dimension = choices[name]
        pooling = pooling or "mean"
        if pooling not in MODES:
            raise ValueError(f"Unsupported token pooling: {pooling}")
        max_length = 1024 if max_length is None else max_length
        policy = SPECIAL_TOKEN_POLICIES[pooling]
        length_unit = "total_tokens_including_special_tokens"
    elif family == "esmc":
        from .esmc import FIXED_MODELS, resolve_model
        name = resolve_model(model_name)
        dimension = FIXED_MODELS[name]["hidden_size"]
        pooling = pooling or "mean"
        max_length = 1024 if max_length is None else max_length
        if pooling != "mean" or max_length != 1024:
            raise ValueError("The fixed ESMC primary interface requires mean pooling and 1024 total tokens")
        policy, length_unit = SPECIAL_TOKEN_POLICIES["mean"], "total_tokens_including_special_tokens"
    else:
        if family == "protrek":
            if name not in _PROTREK:
                raise ValueError(f"Unsupported ProTrek model: {model_name}")
            dimension, native = 1024, "cls_projection_l2"
            policy, expected_length, length_unit = "raw_cls_then_native_projection_and_l2", None, "native_wrapper_no_truncation"
        elif family == "protst":
            name = name.removeprefix("protst_")
            if name not in _PROTST:
                raise ValueError(f"Unsupported ProtST backbone: {model_name}")
            dimension = 512
            native = "pooler_projection" if name == "protbert" else "residue_mean_projection"
            policy = "native_bert_pooler_then_graph_mlp" if name == "protbert" else "residue_only_mean_then_graph_mlp"
            expected_length, length_unit = (None, "native_wrapper_no_truncation") if name == "protbert" else (1022, "residues_before_bos_eos")
        else:
            name = name.removeprefix("proteindt_").replace("ebm-nce-", "ebm_nce_")
            if name not in _PROTEINDT:
                raise ValueError("ProteinDT model must identify infonce, ebm_nce_1, or ebm_nce_2")
            dimension, native = 256, "pooler_projection"
            policy, expected_length, length_unit = "native_bert_pooler_then_protein2latent", 512, "total_tokens_including_special_tokens"
        if pooling is not None and pooling != native:
            raise ValueError(f"{family} uses native {native}; a token-pooling override would change the method")
        pooling = native
        if max_length is not None and max_length != expected_length:
            raise ValueError(f"{family} native length policy is {expected_length!r} ({length_unit})")
        max_length = expected_length
    if max_length is not None and (isinstance(max_length, bool) or not isinstance(max_length, int) or max_length < 3):
        raise ValueError("max_length must be an integer of at least 3")
    return {"family": family, "model_name": name, "dimension": dimension, "pooling": pooling,
            "max_length": max_length, "length_unit": length_unit, "special_token_policy": policy,
            "input_modalities": ["sequence", "foldseek_3di"] if family == "saprot" else ["sequence"],
            "normalization": "l2" if family == "protrek" else "none", "branch": "protein_only"}


def interleave_saprot(sequences, three_di):
    """Pair every AA with its aligned lowercase 3Di token; never drop members."""
    if three_di is None or len(sequences) != len(three_di):
        raise ValueError("SaProt requires one 3Di string for every sequence")
    combined = []
    for sequence, structural in zip(sequences, three_di):
        if (not isinstance(sequence, str) or not sequence or not isinstance(structural, str)
                or len(sequence) != len(structural) or any(c.isspace() for c in sequence + structural)):
            raise ValueError("SaProt amino-acid/3Di inputs must be nonempty, aligned strings of equal length")
        combined.append("".join(aa + token.lower() for aa, token in zip(sequence, structural)))
    return combined


def _directory(path, label):
    if path is None:
        raise ValueError(f"{label} requires an explicit local path")
    path = Path(path).expanduser().resolve()
    if not path.is_dir():
        raise FileNotFoundError(f"{label} directory is missing")
    return path


def _file(path, label):
    if path is None:
        raise ValueError(f"{label} requires an explicit local path")
    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"{label} file is missing")
    return path


def _one(paths, label):
    paths = sorted(paths)
    if len(paths) != 1:
        raise ValueError(f"Expected exactly one {label}; supply its explicit path when ambiguous")
    return paths[0]


def _freeze(model, device):
    model.to(device).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


def _torch_load(path, *, weights_only=True):
    import torch
    return torch.load(path, map_location="cpu", weights_only=weights_only)


def _hf_assets(directory, prefix="model"):
    extensions = {".json", ".txt", ".model", ".safetensors", ".bin", ".py"}
    return {f"{prefix}/{path.name}": path for path in sorted(Path(directory).iterdir())
            if path.is_file() and path.suffix in extensions}


def _tokenizer_identity(tokenizer):
    return {"class": f"{type(tokenizer).__module__}.{type(tokenizer).__qualname__}",
            "special_token_ids": {key: getattr(tokenizer, f"{key}_token_id", None)
                                  for key in ("cls", "bos", "eos", "pad", "mask")},
            "truncation_side": getattr(tokenizer, "truncation_side", "native")}


@dataclass
class ProteinAdapter:
    spec: dict
    model: object
    tokenizer: object
    device: object
    compute_dtype: str
    projection: object = None
    protein_class: object = None
    extra_metadata: dict = field(default_factory=dict)
    source_files: dict = field(default_factory=dict)

    @property
    def metadata(self):
        return {**self.spec, "compute_dtype": self.compute_dtype, "storage_dtype": "float32",
                "tokenizer": _tokenizer_identity(self.tokenizer), "model_revision": "unknown",
                "generation_commit": "unknown", **self.extra_metadata}

    def embed_batch(self, sequences, *, three_di=None):
        """Return finite CPU float32 [B,D] features in exactly the input order."""
        import torch

        sequences = list(sequences)
        if not sequences or any(not isinstance(s, str) or not s or any(c.isspace() for c in s) for s in sequences):
            raise ValueError("Embedding batch must contain nonempty sequence strings without whitespace")
        family = self.spec["family"]
        if family != "saprot" and three_di is not None:
            raise ValueError("Only the SaProt adapter accepts structure tokens")
        with torch.no_grad():
            if family in {"esm2", "esmc", "saprot"}:
                texts = interleave_saprot(sequences, three_di) if family == "saprot" else sequences
                encoded = self.tokenizer(texts, padding=True, truncation=True,
                                         max_length=self.spec["max_length"], return_tensors="pt")
                inputs = {key: value.to(self.device) for key, value in encoded.items()}
                if family == "saprot":
                    hidden = self.model(**inputs, output_hidden_states=True).hidden_states[-1]
                else:
                    hidden = self.model(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"]).last_hidden_state
                mask = inputs["attention_mask"].unsqueeze(-1).float()
                if self.spec["pooling"] == "residue_mean":
                    mask = residue_mask(inputs["input_ids"], inputs["attention_mask"], self.tokenizer).to(dtype=hidden.dtype)
                output = pool_hidden(hidden, mask, self.spec["pooling"])
            elif family == "protrek":
                output = self.model.get_repr(sequences, batch_size=len(sequences), verbose=False)
            elif family == "protst":
                proteins = [self.protein_class.from_sequence(s, atom_feature=None, bond_feature=None) for s in sequences]
                packed = self.protein_class.pack(proteins).to(self.device)
                output = self.model(packed, packed.residue_feature.float())["graph_feature"]
            else:
                encoded = self.tokenizer([" ".join(s) for s in sequences], truncation=True,
                                         max_length=self.spec["max_length"], padding=True, return_tensors="pt")
                input_ids, attention_mask = encoded["input_ids"].to(self.device), encoded["attention_mask"].to(self.device)
                context = torch.amp.autocast("cuda") if str(self.device).startswith("cuda") else nullcontext()
                with context:
                    pooled = self.model(input_ids, attention_mask)["pooler_output"]
                    output = self.projection(pooled)
        output = output.detach().float().cpu()
        if output.shape != (len(sequences), self.spec["dimension"]) or not torch.isfinite(output).all():
            raise ValueError("Adapter returned an unexpected shape or nonfinite protein features")
        return output


def _load_protrek(model_dir, checkpoint, checkout, backbone_dir):
    """Use the official ProteinEncoder without allocating text/structure models."""
    checkout = _directory(checkout, "ProTrek checkout")
    source = _file(checkout / "model/ProTrek/protein_encoder.py", "ProTrek protein encoder")
    module_name = "_fureton_protrek_" + hashlib.sha256(str(source).encode()).hexdigest()[:16]
    module_spec = importlib.util.spec_from_file_location(module_name, source)
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    protein_config = _directory(backbone_dir, "ProTrek protein config") if backbone_dir else _one(
        (p for p in model_dir.glob("esm2_*") if p.is_dir()), "ProTrek protein config")
    checkpoint = _file(checkpoint, "ProTrek checkpoint") if checkpoint else _one(model_dir.glob("*.pt"), "ProTrek checkpoint")
    model = module.ProteinEncoder(str(protein_config), out_dim=1024, load_pretrained=False)
    payload = _torch_load(checkpoint)
    if not isinstance(payload, dict) or not isinstance(payload.get("model"), dict):
        raise ValueError("ProTrek checkpoint must contain its model state dictionary")
    states = [{key[len(prefix):]: value for key, value in payload["model"].items() if key.startswith(prefix)}
              for prefix in ("1.", "protein_encoder.")]
    states = [state for state in states if state]
    if len(states) != 1:
        raise ValueError("ProTrek checkpoint must identify exactly one protein encoder state")
    model.load_state_dict(states[0], strict=True)
    evidence = {"external_encoder_source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                "native_protein_api": "ProteinEncoder.get_repr", "external_code_revision": "unknown"}
    sources = {**_hf_assets(protein_config, "protein_config"), "checkpoint/protrek.pt": checkpoint,
               "external_code/protein_encoder.py": source}
    return model, model.tokenizer, evidence, sources


def _import_protst(checkout):
    checkout = _directory(checkout, "ProtST checkout")
    _file(checkout / "protst/model.py", "ProtST model source")
    existing = sys.modules.get("protst")
    if existing is not None:
        origin = getattr(existing, "__file__", None)
        if origin is None or not Path(origin).resolve().is_relative_to(checkout):
            raise ValueError("A different ProtST checkout is already imported")
    sys.path.insert(0, str(checkout))
    try:
        model_module = importlib.import_module("protst.model")
        data_module = importlib.import_module("protst.data")
    finally:
        sys.path.remove(str(checkout))
    return model_module, data_module, checkout


def _load_protst(model_name, model_dir, checkpoint, checkout, backbone_dir):
    model_module, data_module, checkout = _import_protst(checkout)
    weights = _directory(backbone_dir or model_dir, "ProtST base weights")
    checkpoint = _file(checkpoint, "ProtST contrastive checkpoint")
    if model_name == "protbert":
        class LocalProtBert(model_module.PretrainProtBert):
            def load_weight(self, path):
                from transformers import BertModel, BertTokenizer
                return (BertModel.from_pretrained(path, local_files_only=True),
                        BertTokenizer.from_pretrained(path, do_lower_case=False, local_files_only=True))
        model = LocalProtBert(str(weights), output_dim=512)
        tokenizer = model.tokenizer
    else:
        filename = "esm1b_t33_650M_UR50S.pt" if model_name == "esm1b" else "esm2_t33_650M_UR50D.pt"
        primary = _file(weights / filename, "ProtST fair-esm base checkpoint")
        regression = _file(weights / "esm1b_t33_650M_UR50S-contact-regression.pt", "ProtST ESM1b regression") if model_name == "esm1b" else None
        class LocalESM(model_module.PretrainEvolutionaryScaleModeling):
            def load_weight(self, path, model):
                import esm
                if not hasattr(esm, "pretrained"):
                    raise RuntimeError("ProtST ESM requires fair-esm in a separate environment from ESMC")
                # fair-esm base archives contain architecture namespaces as well as tensors.
                data = _torch_load(primary, weights_only=False)
                regression_data = _torch_load(regression, weights_only=False) if regression else None
                return esm.pretrained.load_model_and_alphabet_core(filename, data, regression_data)
        model = LocalESM(str(weights), model=_PROTST[model_name], output_dim=512)
        tokenizer = model.alphabet
    state = _torch_load(checkpoint)
    if not isinstance(state, dict) or not isinstance(state.get("model"), dict):
        raise ValueError("ProtST checkpoint must contain a model state dictionary")
    protein_state = {key.removeprefix("protein_model."): value for key, value in state["model"].items()
                     if key.startswith("protein_model.") and key != "protein_model.mapping"}
    if not protein_state:
        raise ValueError("ProtST checkpoint contains no protein_model weights")
    incompatible = model.load_state_dict(protein_state, strict=False)
    if set(incompatible.missing_keys) - {"mapping"} or incompatible.unexpected_keys:
        raise ValueError("ProtST protein weights are incomplete or incompatible")
    evidence = {"external_model_source_sha256": hashlib.sha256((checkout / "protst/model.py").read_bytes()).hexdigest(),
                "native_protein_api": "PretrainESM/PretrainProtBert.graph_feature", "external_code_revision": "unknown",
                "mapping_policy": "rebuild_residue_to_token_mapping_from_current_alphabet"}
    sources = {"checkpoint/protst.pth": checkpoint, "external_code/protst_model.py": checkout / "protst/model.py",
               "external_code/protst_data.py": Path(data_module.__file__)}
    if model_name == "protbert":
        sources.update(_hf_assets(weights, "protbert"))
    else:
        sources["backbone/" + primary.name] = primary
        if regression:
            sources["backbone/" + regression.name] = regression
    return model, tokenizer, data_module.Protein, evidence, sources


def _load_proteindt(model_dir, checkpoint, backbone_dir):
    import torch
    from transformers import BertConfig, BertModel, BertTokenizer

    folder = Path(checkpoint).expanduser().resolve() if checkpoint else model_dir
    if folder.is_file():
        folder = folder.parent
    folder = _directory(folder, "ProteinDT checkpoint")
    protein_path = _file(folder / "protein_model.pth", "ProteinDT protein weights")
    projection_path = _file(folder / "protein2latent_model.pth", "ProteinDT projection")
    weights = _directory(backbone_dir, "ProteinDT ProtBERT config/tokenizer")
    tokenizer = BertTokenizer.from_pretrained(str(weights), do_lower_case=False, local_files_only=True)
    config = BertConfig.from_pretrained(str(weights), local_files_only=True)
    if config.hidden_size != 1024:
        raise ValueError("ProteinDT requires the 1024-dimensional ProtBERT encoder")
    model = BertModel(config)
    state = dict(_torch_load(protein_path))
    state.pop("embeddings.position_ids", None)
    model.load_state_dict(state, strict=True)
    projection = torch.nn.Linear(1024, 256)
    projection.load_state_dict(_torch_load(projection_path), strict=True)
    sources = {**_hf_assets(weights, "protbert"), "checkpoint/protein_model.pth": protein_path,
               "checkpoint/protein2latent_model.pth": projection_path}
    return model, tokenizer, projection, sources


def load_adapter(family, model_name, *, model_dir, checkout=None, checkpoint=None,
                 backbone_dir=None, device="cpu", pooling=None, max_length=None, dtype=None):
    """Instantiate a supported protein encoder from explicit local resources."""
    spec = adapter_spec(family, model_name, pooling=pooling, max_length=max_length)
    model_dir = _directory(model_dir, "Model")
    import torch

    device = torch.device(device)
    family = spec["family"]
    projection = protein_class = None
    extra, sources = {}, {}
    if family == "esmc":
        if dtype not in (None, "float32"):
            raise ValueError("Fixed ESMC requires float32")
        from .esmc import load_esmc
        model, tokenizer = load_esmc(spec["model_name"], model_dir, device)
        compute_dtype = "float32"
        extra = {"attention_backend": "sdpa", "loader_validation": model.fureton_validation}
        sources = _hf_assets(model_dir)
    elif family in {"esm2", "saprot"}:
        from transformers import AutoModel, AutoTokenizer, EsmForMaskedLM, EsmTokenizer
        if dtype not in (None, "float32", "float16"):
            raise ValueError("ESM2/SaProt dtype must be float16 or float32")
        compute_dtype = dtype or "float16"
        tokenizer_class, model_class = (EsmTokenizer, EsmForMaskedLM) if family == "saprot" else (AutoTokenizer, AutoModel)
        tokenizer = tokenizer_class.from_pretrained(str(model_dir), local_files_only=True)
        model = model_class.from_pretrained(str(model_dir), torch_dtype=getattr(torch, compute_dtype), local_files_only=True)
        if model.config.hidden_size != spec["dimension"]:
            raise ValueError("Model hidden dimension does not match its selected variant")
        if getattr(tokenizer, "truncation_side", "right") != "right":
            raise ValueError("The frozen ESM-family truncation policy is right truncation")
        sources = _hf_assets(model_dir)
    else:
        if dtype not in (None, "float32"):
            raise ValueError("Native projected encoders load float32 weights")
        compute_dtype = "float32"
        if family == "protrek":
            model, tokenizer, extra, sources = _load_protrek(model_dir, checkpoint, checkout, backbone_dir)
        elif family == "protst":
            model, tokenizer, protein_class, extra, sources = _load_protst(spec["model_name"], model_dir, checkpoint, checkout, backbone_dir)
        else:
            model, tokenizer, projection, sources = _load_proteindt(model_dir, checkpoint, backbone_dir)
            compute_dtype = "float16_autocast" if device.type == "cuda" else "float32"
            _freeze(projection, device)
    _freeze(model, device)
    return ProteinAdapter(spec, model, tokenizer, device, compute_dtype, projection, protein_class, extra, sources)
