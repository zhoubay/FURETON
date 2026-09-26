"""Reuse native InstructBioMol protein generation with explicit local assets.

Only the protein path is constructed. Native preparation/generation methods
and projector forward are retained; inactive molecular weights are ignored.
"""
import hashlib
import importlib
from pathlib import Path
import sys
import types


def _native_modules(checkout):
    code = checkout / "code"
    for name in ("model/unimodel.py", "model/encoder.py", "model/encoder_projector.py", "exp_utils.py"):
        if not (code / name).is_file():
            raise ValueError(f"InstructBioMol source misses {name}")
    name = "_fureton_ibm_" + hashlib.sha256(str(code).encode()).hexdigest()[:16]
    existing = sys.modules.get("exp_utils")
    if existing is not None and not Path(getattr(existing,"__file__","")).resolve().is_relative_to(code):
        raise ValueError("A different exp_utils module is already imported")
    if name not in sys.modules:
        package = types.ModuleType(name)
        package.__path__ = [str(code / "model")]
        sys.modules[name] = package
    old_path, old_bytecode = list(sys.path), sys.dont_write_bytecode
    try:
        sys.path.insert(0,str(code))
        sys.dont_write_bytecode = True
        model = importlib.import_module(name + ".unimodel")
        encoder = importlib.import_module(name + ".encoder")
        projector = importlib.import_module(name + ".encoder_projector")
    finally:
        sys.path[:] = old_path
        sys.dont_write_bytecode = old_bytecode
    return model, encoder, projector


def load_protein_generator(paths, recipe, device, dtype):
    import torch
    from torch import nn
    from transformers import AutoTokenizer, EsmModel, EsmTokenizer, LlamaConfig, LlamaForCausalLM
    from .generation import asset_files

    native, encoders, projectors = _native_modules(paths["checkout"])
    checkpoint = paths["model_dir"] / "pytorch_model.bin"
    if not checkpoint.is_file():
        raise ValueError("InstructBioMol model_dir requires pytorch_model.bin")

    def protein_weights(directory):
        encoder = EsmModel.from_pretrained(str(directory), local_files_only=True)
        tokenizer = EsmTokenizer.from_pretrained(str(directory), local_files_only=True)
        if getattr(tokenizer,"truncation_side","right") != "right":
            raise ValueError("InstructBioMol protein tokenizers require right truncation")
        encoder.eval()
        for parameter in encoder.parameters(): parameter.requires_grad_(False)
        return encoder, tokenizer

    class LocalSequenceEncoder(encoders.Protein1dEncoder):
        def init_encoder(self): return protein_weights(paths["esm_model_dir"])

    class LocalStructureEncoder(encoders.Protein3dEncoder):
        def init_encoder(self): return protein_weights(paths["saprot_model_dir"])

    # Bypass native constructors' CUDA-only and inactive molecular allocations.
    # All protein module names/shapes match the native checkpoint exactly.
    model = native.UniModel.__new__(native.UniModel)
    nn.Module.__init__(model)
    model.args = {"debug":False,"local_rank":0,"num_prot_fp":recipe["num_protein_motifs"]}
    model.max_length = recipe["llama_max_length_tokens"]
    model.device = device
    model.llama_model = LlamaForCausalLM(LlamaConfig.from_pretrained(str(paths["model_dir"]), local_files_only=True))
    model.llama_tokenizer = AutoTokenizer.from_pretrained(str(paths["model_dir"]), use_fast=False, local_files_only=True)
    model.llama_tokenizer.pad_token = model.llama_tokenizer.eos_token
    model.llama_tokenizer.padding_side = "left"
    if getattr(model.llama_tokenizer,"truncation_side","right") != "right":
        raise ValueError("InstructBioMol Llama tokenizer requires right truncation")
    projection = projectors.EncoderProjector.__new__(projectors.EncoderProjector)
    nn.Module.__init__(projection)
    projection.args, projection.input_modality, projection.cur_device = model.args, "protein", device
    projection.input_encoder_1 = LocalSequenceEncoder()
    projection.input_encoder_2 = LocalStructureEncoder()
    projection.input_dim_1, projection.input_dim_2 = projection.input_encoder_1.get_dim(), projection.input_encoder_2.get_dim()
    hidden = recipe["projector_hidden_size"]
    projection.encoder_linear_1 = nn.Sequential(nn.LayerNorm(projection.input_dim_1),nn.Linear(projection.input_dim_1,hidden))
    projection.encoder_linear_2 = nn.Sequential(nn.LayerNorm(projection.input_dim_2),nn.Linear(projection.input_dim_2,hidden))
    projection.out_linear = nn.Linear(hidden,model.llama_model.config.hidden_size)
    projection.transformer = nn.Transformer(d_model=hidden, num_encoder_layers=recipe["projector_encoder_layers"],
        num_decoder_layers=recipe["projector_decoder_layers"],batch_first=True)
    projection.fp_embedding = nn.Linear(recipe["num_protein_motifs"],hidden,bias=False)
    projection.query_tokens = nn.Parameter(torch.randn(1,recipe["projector_num_protein_tokens"]-1,hidden))
    model.enc_proj_dict = nn.ModuleDict({"prot_enc":projection})
    state = torch.load(checkpoint,map_location="cpu",weights_only=True)
    if not isinstance(state,dict) or not state or any(not isinstance(k,str) for k in state):
        raise ValueError("InstructBioMol checkpoint must be a tensor state dictionary")
    retained = {k:v for k,v in state.items() if not k.startswith("enc_proj_dict.mol_enc.")}
    incompatible = model.load_state_dict(retained,strict=False)
    # Official delta checkpoints can omit frozen ESM/SaProt weights, loaded above.
    allowed_missing = ("enc_proj_dict.prot_enc.input_encoder_1.encoder.",
                       "enc_proj_dict.prot_enc.input_encoder_2.encoder.")
    missing = [k for k in incompatible.missing_keys if not k.startswith(allowed_missing)]
    if missing or incompatible.unexpected_keys:
        raise ValueError("InstructBioMol checkpoint misses decoder/projector weights or has unexpected keys")
    model.to(device=device,dtype=dtype).eval()
    model.llama_model.generation_config.do_sample = False
    return model, {"native_generation_api":"UniModel.generate", "active_branch":"protein_to_text",
                   "checkpoint_policy":"require_complete_decoder_and_protein_projector; frozen protein encoders may come from explicit local assets",
                   "external_code_revision":"unknown"}, asset_files(paths["checkout"] / "code","external_code")
