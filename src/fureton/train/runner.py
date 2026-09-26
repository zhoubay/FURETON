"""Train a shared projection on frozen caches and select it with validation only."""
from __future__ import annotations

import math
from pathlib import Path
import random
import subprocess

from fureton.data.artifacts import install_bytes, json_bytes, sha256_file
from fureton.eval.evaluator import evaluate
from fureton.eval.ranking import build_embedding_scorer
from fureton.models.cache import _portable


def _code_identity():
    root = Path(__file__).resolve().parents[3]
    names = ("src/fureton/train/runner.py", "src/fureton/train/core.py", "src/fureton/train/sampling.py",
             "src/fureton/train/checkpoints.py", "src/fureton/train/data.py", "src/fureton/train/registry.py",
             "src/fureton/eval/evaluator.py", "src/fureton/eval/ranking.py", "src/fureton/eval/metrics.py",
             "src/fureton/data/benchmark_stream.py", "src/fureton/data/artifacts.py",
             "src/fureton/models/cache.py", "src/fureton/models/registry.py", "src/fureton/paths.py",
             "scripts/train_projection.py")
    code = {name: sha256_file(root / name) for name in names if (root / name).is_file()}
    try:
        result = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, text=True, capture_output=True, check=True)
        commit = result.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        commit = "unknown"
    return commit, code


def _device(value):
    import torch
    device = torch.device(value)
    if device.type not in {"cpu", "cuda"}:
        raise ValueError("Training and projection support CPU or CUDA devices")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable in the current training runtime")
    return device


def _seed(seed, device):
    import numpy as np
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)


def project_features(model, cache, accessions=None, *, batch_size=256, device="cpu"):
    """Project requested cache rows without labels or backbone gradients."""
    import numpy as np
    import torch
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("Projection batch_size must be positive")
    ids = tuple(cache.accessions if accessions is None else accessions)
    row = {acc: index for index, acc in enumerate(cache.accessions)}
    if not ids or len(set(ids)) != len(ids) or any(acc not in row for acc in ids):
        raise ValueError("Projection requires unique accession IDs with complete cache coverage")
    model.eval()
    outputs = []
    with torch.no_grad():
        for start in range(0, len(ids), batch_size):
            batch = ids[start:start + batch_size]
            features = torch.as_tensor(cache.embeddings[[row[acc] for acc in batch]], dtype=torch.float32, device=device)
            projected = model.embed_features(features)
            if not bool(torch.isfinite(projected).all()) or bool((projected.norm(dim=-1) == 0).any()):
                raise ValueError("Projection produced invalid or zero vectors")
            outputs.append(projected.detach().cpu().numpy())
    return ids, np.concatenate(outputs, axis=0)


def evaluate_projection(model, cache, labels, *, method_id, batch_size=256, device="cpu"):
    ids = tuple(sorted(set(labels.queries) | set(labels.gallery)))
    ids, matrix = project_features(model, cache, ids, batch_size=batch_size, device=device)
    scorer = build_embedding_scorer(ids, matrix, labels.queries, labels.gallery)
    return evaluate(labels, scorer, method=method_id)


def _validate_config(config):
    required = {"epochs", "batch_size", "samples_per_epoch", "seed", "head_lr", "temperature_lr",
                "weight_decay", "temperature", "grad_clip", "projection_batch_size", "protocol"}
    if not isinstance(config, dict) or not required <= config.keys() or not _portable(config):
        raise ValueError("Training configuration is incomplete or nonportable")
    for key, minimum in (("epochs", 1), ("batch_size", 2), ("samples_per_epoch", 2), ("seed", 0), ("projection_batch_size", 1)):
        if type(config[key]) is not int or config[key] < minimum:
            raise ValueError(f"Invalid training {key}")
    for key in ("head_lr", "temperature_lr", "weight_decay", "temperature", "grad_clip"):
        if type(config[key]) not in (float, int) or not math.isfinite(config[key]) or config[key] < 0 or key != "weight_decay" and config[key] == 0:
            raise ValueError(f"Invalid training {key}")
    from .registry import PARAMETERS, PROTOCOL
    if config["protocol"] not in {PROTOCOL, "custom-frozen-backbone-infonce-v1"}:
        raise ValueError("Unknown training protocol")
    if config["protocol"] == PROTOCOL and any(config[key] != value for key, value in PARAMETERS.items()):
        raise ValueError("Changed training parameters require the custom experiment protocol")
    return dict(config)


def _restore_model(payload, device):
    import torch
    from .core import ContrastiveProjector, ProjectionHead
    model = ContrastiveProjector(ProjectionHead(payload["metadata"]["architecture"]["input_dim"])).to(device=device, dtype=torch.float32)
    model.head.load_state_dict(payload["head_state"], strict=True)
    with torch.no_grad():
        model.log_temp.copy_(torch.as_tensor(payload["log_temp"], device=device))
    return model


def train_on_data(*, graph, cache, validation_labels, test_label_loader, config, output_dir,
                  method, backbone, identities, verify_inputs=None, device="cpu", resume=None,
                  progress=None, evaluate_fn=None, stop_after_epoch=None):
    """Train whole epochs, checkpoint complete state, then evaluate the selected head.

    ``test_label_loader`` is called once, after all epochs and checkpoint selection.
    A resume uses a new output directory and only complete epoch-boundary state.
    ``stop_after_epoch`` is a programmatic interruption hook for controlled runs;
    it never changes the configured schedule horizon or performs final testing.
    """
    import numpy as np
    import torch
    from .checkpoints import (METHOD_BACKBONES, STATE_KEYS, architecture, capture_rng_state, load_checkpoint,
                              restore_rng_state, write_checkpoint)
    from .core import ContrastiveProjector, ProjectionHead, make_optimizer_and_scheduler, symmetric_infonce_loss
    from .sampling import UniformPositiveBatchSampler

    config = _validate_config(config)
    output = Path(output_dir)
    if output.exists() or output.is_symlink():
        raise FileExistsError("Training requires a new output directory")
    device = _device(device)
    if method.get("supervision") != "adapted_train_relations" or method.get("id") == backbone.get("id"):
        raise ValueError("Training requires an adapted method and its distinct frozen backbone")
    if METHOD_BACKBONES.get(method["id"]) != (backbone["id"], cache.embeddings.shape[1]):
        raise ValueError("Training backbone or input dimension differs from the registered architecture")
    if cache.metadata.get("method_id") != backbone["id"]:
        raise ValueError("Backbone cache method identity disagrees with the training method")
    if validation_labels.split_name != "val":
        raise ValueError("Checkpoint selection requires validation labels")
    if set(graph.accessions) != set(validation_labels.gallery) or set(graph.accessions) & set(validation_labels.queries):
        raise ValueError("Training graph must cover the validation training gallery and exclude validation queries")
    rows = {acc: i for i, acc in enumerate(cache.accessions)}
    if not (set(graph.accessions) | set(validation_labels.queries)) <= rows.keys():
        raise ValueError("Formal training requires complete train/validation cache coverage")
    if not callable(test_label_loader):
        raise ValueError("Final test labels require a deferred loader")
    if verify_inputs is None:
        verify_inputs = lambda: None
    verify_inputs()
    sampler = UniformPositiveBatchSampler(graph, config["samples_per_epoch"], config["batch_size"], config["seed"])
    total_steps = config["epochs"] * len(sampler)
    train_rows = np.asarray([rows[acc] for acc in graph.accessions], dtype=np.int64)
    commit, code = _code_identity()
    runtime = {"torch": str(torch.__version__), "numpy": str(np.__version__), "device_type": device.type}
    _seed(config["seed"], device)
    model = ContrastiveProjector(ProjectionHead(cache.embeddings.shape[1]), temperature=config["temperature"]).to(device=device, dtype=torch.float32)
    optimizer, scheduler = make_optimizer_and_scheduler(model, total_steps, config["head_lr"], config["temperature_lr"], config["weight_decay"])
    evaluate_fn = evaluate_fn or evaluate_projection
    start_epoch, best_epoch, best_metric, history, best_payload = 0, None, None, [], None
    if resume is not None:
        resume_path = Path(resume)
        if (resume_path.parent.parent / "test_started.json").exists():
            raise ValueError("Cannot resume a run that has already started final test evaluation")
        payload = load_checkpoint(resume_path, expected_method=method["id"], expected_backbone=backbone["id"], expected_inputs=identities, resume=True)
        metadata = payload["metadata"]
        if metadata["training_parameters"] != config or payload["seed"] != config["seed"]:
            raise ValueError("Resume configuration differs from the original training run")
        if metadata.get("runtime") != runtime:
            raise ValueError("Resume requires the same runtime versions and device type")
        if metadata["source_code_sha256"] != code:
            raise ValueError("Resume requires the same training implementation identities")
        start_epoch = payload["epoch"]
        if start_epoch > config["epochs"] or metadata.get("global_step") != start_epoch * len(sampler):
            raise ValueError("Checkpoint epoch/global step differs from the configured training schedule")
        if payload["scheduler_state"]["T_max"] != total_steps or payload["scheduler_state"]["last_epoch"] != metadata["global_step"]:
            raise ValueError("Checkpoint scheduler state differs from the configured training schedule")
        history = metadata.get("history")
        best_epoch, best_metric = metadata.get("best_epoch"), payload["best_val_map"]
        if not isinstance(history, list) or [row.get("epoch") for row in history] != list(range(1, start_epoch + 1)):
            raise ValueError("Resume checkpoint lacks complete epoch selection history")
        if type(best_epoch) is not int or not 1 <= best_epoch <= start_epoch:
            raise ValueError("Resume checkpoint has an invalid selected epoch")
        recorded_best = max(history, key=lambda row: row["validation_all_map"])
        if (recorded_best["epoch"], recorded_best["validation_all_map"]) != (best_epoch, best_metric):
            raise ValueError("Checkpoint selected epoch disagrees with validation history")
        best_path = resume_path.parent / f"epoch-{best_epoch:04d}.pt"
        if best_epoch == start_epoch:
            best_payload = payload
        else:
            if metadata.get("best_checkpoint_sha256") != sha256_file(best_path):
                raise ValueError("Selected checkpoint hash differs from the resumed selection")
            best_payload = load_checkpoint(best_path, expected_method=method["id"], expected_backbone=backbone["id"], expected_inputs=identities, resume=True)
        if best_payload["epoch"] != best_epoch or best_payload["best_val_map"] != best_metric or best_payload["metadata"]["training_parameters"] != config:
            raise ValueError("Selected checkpoint differs from the resumed validation selection")
        model.head.load_state_dict(payload["head_state"])
        with torch.no_grad():
            model.log_temp.copy_(torch.as_tensor(payload["log_temp"], device=device))
        optimizer.load_state_dict(payload["optimizer_state"])
        scheduler.load_state_dict(payload["scheduler_state"])
        restore_rng_state(payload["rng_state"])
    if stop_after_epoch is not None and (type(stop_after_epoch) is not int or not start_epoch < stop_after_epoch <= config["epochs"]):
        raise ValueError("stop_after_epoch must be after the resumed epoch and within the schedule")
    output.mkdir(parents=True, exist_ok=False)
    checkpoints = output / "checkpoints"
    checkpoints.mkdir()
    if best_payload is not None:
        write_checkpoint(checkpoints / f"epoch-{best_epoch:04d}.pt", best_payload)
    run = {"method_id": method["id"], "backbone_id": backbone["id"], "config": config,
           "input_hashes": identities, "device": str(device), "code_commit": commit,
           "source_code_sha256": code, "runtime": runtime, "resumed_after_epoch": start_epoch,
           "updates_per_epoch": len(sampler), "total_updates": total_steps,
           "last_batch_pairs": sampler.batch_sizes[-1], "backbone_trainable": False}
    install_bytes(output / "run.json", json_bytes(run))
    last_checkpoint = None
    for epoch in range(start_epoch + 1, config["epochs"] + 1):
        sampler.set_epoch(epoch - 1)
        model.train()
        total_loss, steps, pairs = 0.0, 0, 0
        for batch in sampler:
            q_rows = train_rows[[q for q, c in batch]]
            c_rows = train_rows[[c for q, c in batch]]
            q = torch.as_tensor(cache.embeddings[q_rows], dtype=torch.float32, device=device)
            c = torch.as_tensor(cache.embeddings[c_rows], dtype=torch.float32, device=device)
            q_emb, c_emb, scale = model.forward_features(q, c)
            loss = symmetric_infonce_loss(q_emb, c_emb, scale)
            if not bool(torch.isfinite(loss)):
                raise ValueError("Contrastive loss became nonfinite")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config["grad_clip"], error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            total_loss += float(loss.detach().cpu())
            steps += 1
            pairs += len(batch)
        if pairs != config["samples_per_epoch"] or steps != len(sampler):
            raise ValueError("Sampler did not produce the complete configured epoch")
        validation = evaluate_fn(model, cache, validation_labels, method_id=method["id"],
                                 batch_size=config["projection_batch_size"], device=device)
        metric = validation["results"]["ALL"]["metrics"]["MAP"]
        if type(metric) not in (float, int) or not math.isfinite(metric) or not 0 <= metric <= 1:
            raise ValueError("Validation ALL-MAP requires a nonempty finite metric denominator")
        if best_metric is None or metric > best_metric:
            best_epoch, best_metric = epoch, metric
        record = {"epoch": epoch, "sampler_seed": config["seed"] + epoch - 1,
                  "sampled_pairs": pairs, "updates": steps, "global_step": epoch * steps,
                  "mean_batch_loss": total_loss / steps, "validation_all_map": metric,
                  "learning_rates": scheduler.get_last_lr(), "best_epoch": best_epoch}
        history.append(record)
        metadata = {"method_id": method["id"], "backbone_id": backbone["id"],
                    "architecture": architecture(cache.embeddings.shape[1]), "input_hashes": identities,
                    "training_parameters": config, "training_config_sha256": identities.get("training_config_sha256", "unknown"),
                    "code_commit": commit, "source_code_sha256": code,
                    "state_availability": {key: "available" for key in STATE_KEYS},
                    "epoch_semantics": "completed_epochs", "global_step": epoch * steps,
                    "best_epoch": best_epoch, "history": list(history), "validation": validation,
                    "best_checkpoint_sha256": sha256_file(checkpoints / f"epoch-{best_epoch:04d}.pt") if best_epoch < epoch else None,
                    "runtime": runtime,
                    "selection_protocol": "maximum_validation_ALL_MAP; earliest_epoch_on_equal_MAP",
                    "retrieval_protocol": "paper-full-gallery-v1", "device_type": device.type}
        payload = {"schema_version": "1.0", "metadata": metadata, "head_state": model.head.state_dict(),
                   "log_temp": model.log_temp.detach(), "optimizer_state": optimizer.state_dict(),
                   "scheduler_state": scheduler.state_dict(), "rng_state": capture_rng_state(),
                   "epoch": epoch, "best_val_map": best_metric, "seed": config["seed"]}
        verify_inputs()
        last_checkpoint = checkpoints / f"epoch-{epoch:04d}.pt"
        write_checkpoint(last_checkpoint, payload)
        install_bytes(output / f"epoch-{epoch:04d}.json", json_bytes(record))
        if progress:
            progress(f"Epoch {epoch}/{config['epochs']}: validation ALL-MAP={metric:.6f}; best epoch={best_epoch}")
        if stop_after_epoch is not None and epoch >= stop_after_epoch:
            return {"status": "stopped_after_epoch", "completed_epochs": epoch, "best_epoch": best_epoch,
                    "best_val_map": best_metric, "checkpoint": last_checkpoint.name, "test_evaluations": 0}
    if best_epoch is None:
        raise ValueError("No validation-selected checkpoint is available")
    best_path = checkpoints / f"epoch-{best_epoch:04d}.pt"
    selected = load_checkpoint(best_path, expected_method=method["id"], expected_inputs=identities, resume=True)
    model = _restore_model(selected, device)
    selection = {"best_epoch": best_epoch, "best_validation_all_map": best_metric,
                 "checkpoint": f"checkpoints/{best_path.name}", "checkpoint_sha256": sha256_file(best_path),
                 "selection_metric": "validation_ALL_MAP", "test_used_for_selection": False}
    install_bytes(output / "selection.json", json_bytes(selection))
    verify_inputs()
    install_bytes(output / "test_started.json", json_bytes({"selected_checkpoint_sha256": selection["checkpoint_sha256"]}))
    test_labels = test_label_loader()
    if test_labels.split_name != "test" or set(test_labels.queries) & (set(validation_labels.queries) | set(graph.accessions)):
        raise ValueError("Final test queries must be disjoint from training and validation")
    if set(test_labels.gallery) != set(graph.accessions) | set(validation_labels.queries):
        raise ValueError("Final test requires the fixed training-plus-validation gallery")
    test = evaluate_fn(model, cache, test_labels, method_id=method["id"],
                       batch_size=config["projection_batch_size"], device=device)
    test.update(result_kind="recomputed_paper_protocol", training_protocol=config["protocol"],
                projection_selection=selection, input_hashes=identities)
    verify_inputs()
    install_bytes(output / "test.json", json_bytes(test))
    summary = {"status": "complete", "method_id": method["id"], "training_protocol": config["protocol"],
               "epochs": config["epochs"], "sampled_pair_instances": config["epochs"] * config["samples_per_epoch"],
               "optimizer_updates": total_steps, **selection, "test_evaluations": 1,
               "models_executed": {"frozen_backbone": False, "projection_head": True},
               "backbone_gradients": False, "resumable_epoch_checkpoints": True}
    install_bytes(output / "summary.json", json_bytes(summary))
    return summary
