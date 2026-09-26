"""Portable projection checkpoints with explicit input and continuation identity."""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import tempfile

from fureton.data.artifacts import install_bytes, json_bytes, sha256_file, verify_file
from fureton.models.cache import _portable

METHOD_BACKBONES = {
    "esm2_8M_ft": ("esm2_8M", 320), "esm2_35M_ft": ("esm2_35M", 480),
    "esm2_150M_ft": ("esm2_150M", 640), "esm2_650M_ft": ("esm2_650M", 1280),
    "esmc_300M_ft": ("esmc_300M", 960), "esmc_600M_ft": ("esmc_600M", 1152),
    "saprot_35M_ft": ("saprot_35M", 480), "saprot_650M_ft": ("saprot_650M", 1280),
}
HEAD_KEYS = ("net.0.weight", "net.0.bias", "net.2.weight", "net.2.bias", "net.3.weight", "net.3.bias")
INPUT_HASHES = ("backbone_cache_sha256", "backbone_accessions_sha256", "benchmark_sha256", "split_sha256")
STATE_KEYS = ("optimizer_state", "scheduler_state", "rng_state")
PAYLOAD_KEYS = {"schema_version", "metadata", "head_state", "log_temp", *STATE_KEYS, "epoch", "best_val_map", "seed"}
SHA256 = re.compile(r"[0-9a-f]{64}\Z")


def _torch():
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("Projection checkpoints require the training environment with PyTorch") from exc
    return torch


def architecture(input_dim):
    """Return the fixed projection/readout declaration."""
    return {"input_dim": input_dim, "hidden_dim": 512, "output_dim": 128,
            "activation": "gelu", "layer_norm": True, "l2_normalize": True,
            "log_temp_semantics": "exp_logit_scale"}


def _integer(value, name, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _number(value, name, minimum=None, maximum=None):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    if minimum is not None and value < minimum or maximum is not None and value > maximum:
        raise ValueError(f"{name} is out of range")
    return value


def _tensor(value, shape, name, dtype=None):
    torch = _torch()
    if (not isinstance(value, torch.Tensor) or value.layout != torch.strided or value.device.type != "cpu"
            or tuple(value.shape) != tuple(shape) or dtype is not None and value.dtype != dtype):
        raise ValueError(f"{name} has an invalid tensor shape, dtype, layout or device")
    if value.is_complex() or value.is_floating_point() and not bool(torch.isfinite(value).all()):
        raise ValueError(f"{name} contains invalid or nonfinite tensor values")
    return value


def _safe_tree(value, name="state"):
    """Allow only tensor and primitive containers handled by weights_only."""
    torch = _torch()
    if isinstance(value, torch.Tensor):
        _tensor(value, value.shape, name)
    elif isinstance(value, dict):
        for key, item in value.items():
            if type(key) not in (str, int):
                raise ValueError(f"{name} contains an unsupported dictionary key")
            _safe_tree(item, f"{name}.{key}")
    elif type(value) in (list, tuple):
        for index, item in enumerate(value):
            _safe_tree(item, f"{name}[{index}]")
    elif value is None or type(value) in (str, int, bool):
        return
    elif type(value) is float and math.isfinite(value):
        return
    else:
        raise ValueError(f"{name} contains an unsupported or nonfinite value")


def _cpu_tree(value):
    torch = _torch()
    if isinstance(value, torch.Tensor):
        if value.layout != torch.strided:
            raise ValueError("Checkpoint tensors must use a dense strided layout")
        return value.detach().cpu().contiguous().clone()
    if isinstance(value, dict):
        return {key: _cpu_tree(item) for key, item in value.items()}
    if type(value) in (list, tuple):
        return type(value)(_cpu_tree(item) for item in value)
    return value


def _tensor_identity(tensor):
    raw = tensor.detach().cpu().contiguous().view(_torch().uint8).numpy().tobytes()
    return {"shape": list(tensor.shape), "dtype": str(tensor.dtype).removeprefix("torch."),
            "sha256": hashlib.sha256(raw).hexdigest()}


def _validate_optimizer(state, shapes):
    if not isinstance(state, dict) or set(state) != {"state", "param_groups"} or not isinstance(state["state"], dict):
        raise ValueError("optimizer_state must be an AdamW state dictionary")
    groups = state["param_groups"]
    if not isinstance(groups, list) or len(groups) != 2 or any(not isinstance(group, dict) for group in groups):
        raise ValueError("Optimizer requires separate projection and log_temp parameter groups")
    if any(not isinstance(group.get("params"), list) for group in groups) or [len(group["params"]) for group in groups] != [6, 1]:
        raise ValueError("Optimizer parameter groups must contain six head tensors then log_temp")
    ids = [index for group in groups for index in group["params"]]
    if any(type(index) is not int or index < 0 for index in ids) or len(set(ids)) != 7:
        raise ValueError("Optimizer parameter identities must be seven distinct nonnegative integers")
    if not set(state["state"]) <= set(ids):
        raise ValueError("Optimizer contains state for unregistered parameters")
    for group in groups:
        _number(group.get("lr"), "optimizer learning rate", minimum=0)
        _number(group.get("weight_decay"), "optimizer weight decay", minimum=0)
        _number(group.get("eps"), "optimizer epsilon", minimum=0)
        betas = group.get("betas")
        if type(betas) not in (list, tuple) or len(betas) != 2:
            raise ValueError("Optimizer betas require two finite values")
        for beta in betas:
            _number(beta, "optimizer beta", minimum=0)
            if beta >= 1:
                raise ValueError("Optimizer beta must be below one")
    for index, shape in zip(ids, [*shapes.values(), ()]):
        item = state["state"].get(index)
        if item is None:
            continue
        if not isinstance(item, dict) or not {"step", "exp_avg", "exp_avg_sq"} <= set(item):
            raise ValueError("Optimizer state misses AdamW moments or step")
        step = item["step"]
        if isinstance(step, _torch().Tensor):
            _tensor(step, (), "optimizer step")
            step = step.item()
        _number(step, "optimizer step", minimum=0)
        if int(step) != step:
            raise ValueError("Optimizer steps must be whole numbers")
        for key in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
            if key in item:
                _tensor(item[key], shape, f"optimizer {key}", _torch().float32)
                if key != "exp_avg" and bool((item[key] < 0).any()):
                    raise ValueError("Optimizer squared moments must be nonnegative")


def _validate_scheduler(state, optimizer_state):
    if not isinstance(state, dict):
        raise ValueError("scheduler_state must be a CosineAnnealingLR state dictionary")
    _integer(state.get("T_max"), "scheduler T_max", minimum=1)
    _integer(state.get("last_epoch"), "scheduler last_epoch", minimum=-1)
    _integer(state.get("_step_count"), "scheduler step count")
    _number(state.get("eta_min"), "scheduler eta_min", minimum=0)
    rates = state.get("base_lrs")
    if not isinstance(rates, list) or len(rates) != 2:
        raise ValueError("Scheduler must track both parameter groups")
    for rate in rates:
        _number(rate, "scheduler base learning rate", minimum=0)
    if "_last_lr" not in state:
        raise ValueError("Scheduler must record its current learning rates")
    if "_last_lr" in state:
        last = state["_last_lr"]
        if not isinstance(last, list) or len(last) != 2:
            raise ValueError("Scheduler last learning rates must track both groups")
        for rate in last:
            _number(rate, "scheduler last learning rate", minimum=0)
        if optimizer_state is not None and last != [group["lr"] for group in optimizer_state["param_groups"]]:
            raise ValueError("Scheduler and optimizer current learning rates disagree")


def _validate_rng(state):
    torch = _torch()
    if not isinstance(state, dict) or set(state) != {"python", "numpy", "torch", "cuda"}:
        raise ValueError("rng_state must contain Python, NumPy, torch and CUDA states")
    try:
        random.Random().setstate(state["python"])
    except (ValueError, TypeError) as exc:
        raise ValueError("Invalid Python RNG state") from exc
    numpy_state = state["numpy"]
    required = {"bit_generator", "keys", "position", "has_gauss", "cached_gaussian"}
    if not isinstance(numpy_state, dict) or set(numpy_state) != required or numpy_state["bit_generator"] != "MT19937":
        raise ValueError("NumPy RNG state must describe MT19937")
    keys = numpy_state["keys"]
    if not isinstance(keys, list) or len(keys) != 624 or any(type(key) is not int or not 0 <= key < 2**32 for key in keys):
        raise ValueError("Invalid NumPy MT19937 keys")
    _integer(numpy_state["position"], "NumPy RNG position")
    if numpy_state["position"] > 624 or type(numpy_state["has_gauss"]) is not int or numpy_state["has_gauss"] not in (0, 1):
        raise ValueError("Invalid NumPy RNG position or Gaussian flag")
    _number(numpy_state["cached_gaussian"], "NumPy cached Gaussian")
    values = [state["torch"]]
    if not isinstance(state["cuda"], list):
        raise ValueError("CUDA RNG state must be a list")
    values += state["cuda"]
    for item in values:
        if not isinstance(item, torch.Tensor) or item.ndim != 1 or not item.numel():
            raise ValueError("Torch RNG states must be nonempty byte vectors")
        _tensor(item, item.shape, "torch RNG", torch.uint8)
    try:
        torch.Generator(device="cpu").set_state(state["torch"])
    except RuntimeError as exc:
        raise ValueError("Invalid CPU torch RNG state") from exc


def capture_rng_state():
    """Capture restorable random states using only tensors and Python primitives."""
    import numpy as np
    torch = _torch()
    name, keys, position, has_gauss, cached = np.random.get_state()
    return {"python": random.getstate(),
            "numpy": {"bit_generator": name, "keys": [int(key) for key in keys], "position": int(position),
                      "has_gauss": int(has_gauss), "cached_gaussian": float(cached)},
            "torch": torch.get_rng_state().clone(),
            "cuda": [state.cpu().clone() for state in torch.cuda.get_rng_state_all()] if torch.cuda.is_initialized() else []}


def restore_rng_state(state):
    """Restore validated RNG states; reject a different CUDA device topology."""
    import numpy as np
    torch = _torch()
    _validate_rng(state)
    if state["cuda"] and (not torch.cuda.is_available() or len(state["cuda"]) != torch.cuda.device_count()):
        raise ValueError("Saved CUDA RNG states require the same number of available CUDA devices")
    random.setstate(state["python"])
    n = state["numpy"]
    np.random.set_state((n["bit_generator"], np.asarray(n["keys"], dtype=np.uint32), n["position"], n["has_gauss"], n["cached_gaussian"]))
    torch.set_rng_state(state["torch"])
    if state["cuda"]:
        torch.cuda.set_rng_state_all(state["cuda"])


def validate_checkpoint(payload, *, expected_method=None, expected_backbone=None, expected_inputs=None, resume=False):
    """Validate one projection checkpoint without loading models or changing RNGs.

    Unrecorded continuation state remains explicitly absent. Such checkpoints
    can be read for projection, while ``resume=True`` requires complete state.
    Expected identities are checked before callers consume any tensor.
    """
    torch = _torch()
    if not isinstance(payload, dict) or set(payload) != PAYLOAD_KEYS or payload["schema_version"] != "1.0":
        raise ValueError("Invalid projection checkpoint schema")
    _safe_tree(payload)
    metadata = payload["metadata"]
    required = {"method_id", "backbone_id", "architecture", "input_hashes", "training_parameters", "code_commit",
                "source_code_sha256", "state_availability"}
    if not isinstance(metadata, dict) or not required <= set(metadata) or not _portable(metadata):
        raise ValueError("Checkpoint metadata require portable model, input, training and code identities")
    method = metadata["method_id"]
    if not isinstance(method, str) or method not in METHOD_BACKBONES:
        raise ValueError("Checkpoint method must be one of the eight registered adapted models")
    backbone, dimension = METHOD_BACKBONES[method]
    expected_architecture = architecture(dimension)
    declared_architecture = metadata["architecture"]
    if (metadata["backbone_id"] != backbone or declared_architecture != expected_architecture
            or any(type(declared_architecture[k]) is not type(v) for k, v in expected_architecture.items())):
        raise ValueError("Checkpoint backbone or projection architecture differs from the registered method")
    if expected_method is not None and method != expected_method or expected_backbone is not None and backbone != expected_backbone:
        raise ValueError("Checkpoint model identity differs from the requested method/backbone")
    inputs = metadata["input_hashes"]
    if not isinstance(inputs, dict) or not set(INPUT_HASHES) <= set(inputs):
        raise ValueError("Checkpoint input identities must include backbone, accessions, benchmark and split")
    for key, digest in inputs.items():
        if not isinstance(key, str) or digest not in (None, "unknown") and (not isinstance(digest, str) or not SHA256.fullmatch(digest)):
            raise ValueError("Checkpoint input hashes must be SHA-256 or explicitly unknown")
    if expected_inputs is not None and (not isinstance(expected_inputs, dict) or any(inputs.get(k) != v for k, v in expected_inputs.items())):
        raise ValueError("Checkpoint input identity differs from the requested inputs")
    if not isinstance(metadata["training_parameters"], dict) or not metadata["training_parameters"]:
        raise ValueError("Checkpoint requires explicit training parameters")
    commit = metadata["code_commit"]
    if commit != "unknown" and (not isinstance(commit, str) or not re.fullmatch(r"[0-9a-f]{40}", commit)):
        raise ValueError("Code commit must be a commit hash or unknown")
    code = metadata["source_code_sha256"]
    if not isinstance(code, dict) or not code or any(not isinstance(name, str) or not name or not isinstance(digest, str) or not SHA256.fullmatch(digest) for name, digest in code.items()):
        raise ValueError("Checkpoint source code identities require named SHA-256 values")
    shapes = dict(zip(HEAD_KEYS, [(512, dimension), (512,), (512,), (512,), (128, 512), (128,)]))
    head = payload["head_state"]
    if not isinstance(head, dict) or set(head) != set(shapes):
        raise ValueError("Projection head has unexpected parameter names")
    for name, shape in shapes.items():
        _tensor(head[name], shape, name, torch.float32)
    log_temp = payload["log_temp"]
    if isinstance(log_temp, torch.Tensor):
        _tensor(log_temp, (), "log_temp", torch.float32)
        log_temp = log_temp.item()
    _number(log_temp, "log_temp")
    scale = torch.tensor(log_temp, dtype=torch.float32).exp().item()
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("log_temp must produce a finite positive float32 logit scale")
    _integer(payload["epoch"], "epoch")
    if payload["best_val_map"] is not None:
        _number(payload["best_val_map"], "best_val_map", minimum=0, maximum=1)
    if payload["seed"] is not None:
        _integer(payload["seed"], "seed")
    availability = metadata["state_availability"]
    expected_availability = {key: "available" if payload[key] is not None else "unrecorded" for key in STATE_KEYS}
    if availability != expected_availability:
        raise ValueError("Recorded continuation-state availability disagrees with checkpoint contents")
    if payload["optimizer_state"] is not None:
        _validate_optimizer(payload["optimizer_state"], shapes)
    if payload["scheduler_state"] is not None:
        _validate_scheduler(payload["scheduler_state"], payload["optimizer_state"])
    if payload["rng_state"] is not None:
        _validate_rng(payload["rng_state"])
    missing = [key for key in STATE_KEYS if payload[key] is None]
    if payload["epoch"] > 0 and payload["optimizer_state"] is not None:
        optimizer = payload["optimizer_state"]
        if set(optimizer["state"]) != {index for group in optimizer["param_groups"] for index in group["params"]}:
            missing.append("optimizer_parameter_states")
    missing += [key for key in ("seed", "best_val_map") if payload[key] is None]
    missing += ["input_hashes." + key for key in INPUT_HASHES if inputs[key] in (None, "unknown")]
    if resume and missing:
        raise ValueError("Checkpoint cannot resume; unrecorded state: " + ", ".join(missing))
    return {"pass": True, "schema_version": "1.0", "artifact_kind": "projection_checkpoint", "method_id": method,
            "backbone_id": backbone, "architecture": metadata["architecture"], "epoch": payload["epoch"],
            "best_val_map": payload["best_val_map"], "seed": payload["seed"], "log_temp": log_temp,
            "state_availability": expected_availability, "resumable": not missing, "resume_missing": missing,
            "input_hashes": inputs, "metadata_sha256": hashlib.sha256(json_bytes(metadata)).hexdigest(),
            "head_tensors": {name: _tensor_identity(head[name]) for name in HEAD_KEYS}, "models_executed": False}


def write_checkpoint(path, payload, metadata=None, *, metadata_path=None):
    """Atomically create a CPU checkpoint and JSON sidecar, without overwrites."""
    path = Path(path)
    sidecar = Path(metadata_path) if metadata_path is not None else path.with_suffix(".metadata.json")
    if path.resolve() == sidecar.resolve() or any(p.exists() or p.is_symlink() for p in (path, sidecar)):
        raise FileExistsError("Checkpoint and sidecar require distinct new output files")
    if metadata is not None:
        if "metadata" in payload and payload["metadata"] != metadata:
            raise ValueError("Conflicting checkpoint metadata")
        payload = {**payload, "metadata": metadata}
    prepared = _cpu_tree(payload)
    report = validate_checkpoint(prepared)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    linked = False
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".checkpoint-", suffix=".pt", delete=False) as stream:
            temporary = Path(stream.name)
            _torch().save(prepared, stream)
            stream.flush()
            os.fsync(stream.fileno())
        report.update(checkpoint_file=path.name, checkpoint_sha256=sha256_file(temporary), size_bytes=temporary.stat().st_size)
        encoded = json_bytes(report)
        temporary.chmod(0o644)
        os.link(temporary, path)
        linked = True
        install_bytes(sidecar, encoded)
    except BaseException:
        if linked:
            path.unlink(missing_ok=True)
        raise
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return report


def load_checkpoint(path, *, metadata_path=None, expected_method=None, expected_backbone=None, expected_inputs=None, resume=False):
    """Read only the portable schema using CPU mapping and weights_only loading."""
    path = Path(path)
    sidecar = Path(metadata_path) if metadata_path is not None else path.with_suffix(".metadata.json")
    if path.is_symlink() or sidecar.is_symlink():
        raise ValueError("Checkpoint and sidecar must be materialized files, not symlinks")
    record = json.loads(sidecar.read_text(encoding="utf-8"))
    if not isinstance(record, dict) or record.get("checkpoint_file") != path.name:
        raise ValueError("Checkpoint filename disagrees with sidecar metadata")
    verify_file(path, record.get("checkpoint_sha256"), record.get("size_bytes"))
    payload = _torch().load(path, map_location="cpu", weights_only=True)
    report = validate_checkpoint(payload, expected_method=expected_method, expected_backbone=expected_backbone,
                                 expected_inputs=expected_inputs, resume=resume)
    report.update(checkpoint_file=path.name, checkpoint_sha256=record["checkpoint_sha256"], size_bytes=path.stat().st_size)
    if report != record:
        raise ValueError("Checkpoint contents disagree with the metadata sidecar")
    verify_file(path, record["checkpoint_sha256"], record["size_bytes"])
    return payload


def validate_repository_checkpoint(root, checkpoint_name, *, metadata_name=None, method_id=None,
                                   config_name="configs/training.json", resume=False,
                                   backbone_cache=None, backbone_metadata=None):
    """Verify a registered or local head against its current backbone and inputs.

    Backbone cache bytes and sidecars are verified without loading a backbone
    model or its embedding matrix. Projection tensors are read on the CPU.
    """
    from fureton.models.registry import load_registry
    from fureton.paths import project_root, repository_path
    from fureton.train.registry import get_training_recipe

    root = project_root(root)
    checkpoint_path = repository_path(root, checkpoint_name)
    matches = [method for method in load_registry(root)["methods"] if method.get("checkpoint_path") == checkpoint_name]
    registered = len(matches) == 1
    if len(matches) > 1:
        raise ValueError("Checkpoint path must identify exactly one method")
    if not registered and not checkpoint_path.is_relative_to(root / "local"):
        raise ValueError("An unregistered checkpoint must be under local/")
    if backbone_cache is None and backbone_metadata is not None:
        raise ValueError("A metadata override requires a backbone cache override")
    if registered and backbone_cache is not None:
        raise ValueError("A registered checkpoint requires its registered backbone cache")
    if registered:
        recipe = get_training_recipe(root, method_id or matches[0]["id"], config_name)
        if recipe["method"]["checkpoint_path"] != checkpoint_name:
            raise ValueError("Checkpoint path differs from the requested method")
        expected_metadata = recipe["checkpoint_metadata_path"]
        if metadata_name is not None and metadata_name != expected_metadata:
            raise ValueError("Checkpoint sidecar differs from its registered binding")
        metadata_name = expected_metadata
    else:
        metadata_name = metadata_name or str(Path(checkpoint_name).with_suffix(".metadata.json"))
        candidate_sidecar = repository_path(root, metadata_name)
        if not candidate_sidecar.is_relative_to(root / "local"):
            raise ValueError("An unregistered checkpoint sidecar must be under local/")
        sidecar_record = json.loads(candidate_sidecar.read_text(encoding="utf-8"))
        recipe = get_training_recipe(root, method_id or sidecar_record.get("method_id"), config_name)
    metadata_path = repository_path(root, metadata_name)
    manifest = json.loads(repository_path(root, "MANIFEST.json").read_text())
    rows = manifest["artifacts"]
    entries = {row["path"]: row for row in rows}
    if len(entries) != len(rows):
        raise ValueError("Duplicate MANIFEST artifact path")
    bindings = {}

    def verify_registered(name):
        entry = entries.get(name)
        if (entry is None or entry.get("availability") != "local" or not isinstance(entry.get("sha256"), str)
                or not SHA256.fullmatch(entry["sha256"]) or type(entry.get("size_bytes")) is not int):
            raise ValueError(f"A registered input requires complete local identity: {name}")
        bindings[name] = verify_file(repository_path(root, name), entry["sha256"], entry["size_bytes"])
        return entry

    def verify_local(name):
        path = repository_path(root, name)
        if not path.is_relative_to(root / "local"):
            raise ValueError("Backbone overrides and sidecars must be under local/")
        identity = {"sha256": sha256_file(path), "size_bytes": path.stat().st_size, "registered": False}
        bindings[name] = identity
        return identity

    if registered:
        verify_registered(checkpoint_name)
        verify_registered(metadata_name)
    # Validate the head before opening a potentially large backbone cache.
    payload = load_checkpoint(checkpoint_path, metadata_path=metadata_path,
                              expected_method=recipe["method"]["id"], expected_backbone=recipe["backbone"]["id"], resume=resume)
    recorded_configurations = (payload["metadata"].get("training_config_sha256"),
                               payload["metadata"]["input_hashes"].get("training_config_sha256"))
    if any(value is not None and value != recipe["config_sha256"] for value in recorded_configurations):
        raise ValueError("Projection checkpoint differs from the declared training configuration")
    registry_digest = sha256_file(repository_path(root, "configs/methods.json"))
    recorded_registries = (payload["metadata"].get("source_registry_sha256"),
                           payload["metadata"]["input_hashes"].get("method_registry_sha256"))
    if any(value is not None and value != registry_digest for value in recorded_registries):
        raise ValueError("Projection checkpoint differs from the current method registry")
    backbone = recipe["backbone"]
    cache_name = backbone_cache or backbone["cache_path"]
    cache_metadata_name = ((backbone_metadata or str(Path(cache_name).with_suffix(".metadata.json")))
                           if backbone_cache else backbone["cache_metadata_path"])
    verify_backbone = verify_local if backbone_cache else verify_registered
    cache_entry = verify_backbone(cache_name)
    verify_backbone(cache_metadata_name)
    cache_metadata = json.loads(repository_path(root, cache_metadata_name).read_text())
    if (cache_metadata.get("method_id") != backbone["id"] or cache_metadata.get("cache_sha256") != cache_entry["sha256"]
            or cache_metadata.get("size_bytes") != cache_entry["size_bytes"]
            or cache_metadata.get("dimension") != payload["metadata"]["architecture"]["input_dim"]
            or cache_metadata.get("pooling") != backbone["pooling"]
            or cache_metadata.get("special_token_policy") != backbone["special_token_policy"]
            or not isinstance(cache_metadata.get("accessions_sha256"), str)
            or not SHA256.fullmatch(cache_metadata["accessions_sha256"])):
        raise ValueError("Backbone cache metadata differ from the head, registry or registered bytes")
    if backbone_cache and backbone["family"] == "esmc":
        from fureton.models.esmc import canonical_digest, _fixed_policy
        fixed = cache_metadata.get("esmc_fixed", {})
        portable = fixed.get("portable_provenance", {})
        _fixed_policy(portable, backbone["model_name"], artifact_kind="backbone", original=False)
        if (fixed.get("portable_provenance_sha256") != canonical_digest(portable)
                or portable.get("checkpoint_fingerprint") != backbone["checkpoint_fingerprint"]
                or portable.get("checkpoint_files") != backbone["checkpoint_files"]
                or portable.get("accession_count") != cache_metadata.get("accession_count")):
            raise ValueError("Local ESMC cache lacks the registered fixed checkpoint/readout identity")
    expected_inputs = {"backbone_cache_sha256": cache_entry["sha256"],
                       "backbone_accessions_sha256": cache_metadata["accessions_sha256"]}
    for field in ("benchmark", "split"):
        name = recipe["inputs"][field]
        if name in entries:
            digest = verify_registered(name)["sha256"]
        else:
            path = repository_path(root, name)
            if not path.is_relative_to(root / "local"):
                raise ValueError("An unregistered training input must be under local/")
            digest = sha256_file(path)
            bindings[name] = {"sha256": digest, "size_bytes": path.stat().st_size, "registered": False}
        expected_inputs[field + "_sha256"] = digest
    report = validate_checkpoint(payload, expected_inputs=expected_inputs, resume=resume)
    if registered:
        source_digest = payload["metadata"].get("source_checkpoint_sha256")
        entry = entries[checkpoint_name]
        if (not isinstance(source_digest, str) or not SHA256.fullmatch(source_digest)
                or source_digest != entry.get("source_sha256")
                or source_digest != entry.get("source_identity", {}).get("sha256")):
            raise ValueError("Projection source checkpoint identity differs from MANIFEST")
    if (sha256_file(repository_path(root, config_name)) != recipe["config_sha256"]
            or sha256_file(repository_path(root, "configs/methods.json")) != registry_digest):
        raise ValueError("Training configuration or method registry changed during checkpoint validation")
    return {**report, "checkpoint_path": checkpoint_name, "metadata_path": metadata_name,
            "backbone_cache_path": cache_name, "backbone_metadata_path": cache_metadata_name,
            "registered": registered, "manifest_bindings": bindings, "training_config_sha256": recipe["config_sha256"],
            "backbone_arrays_loaded": False, "checkpoint_loaded": True, "backbone_model_loaded": False}
