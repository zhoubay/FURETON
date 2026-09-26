"""The eight frozen-backbone adaptation recipes and their input identities."""
import json
import math

from fureton.data.artifacts import sha256_file
from fureton.models.registry import get_method
from fureton.paths import project_root, repository_path


METHODS = frozenset(("esm2_8M_ft", "esm2_35M_ft", "esm2_150M_ft", "esm2_650M_ft",
                     "esmc_300M_ft", "esmc_600M_ft", "saprot_35M_ft", "saprot_650M_ft"))
PROTOCOL = "frozen-backbone-infonce-v1"
PARAMETERS = {"epochs": 20, "samples_per_epoch": 3_500_000, "batch_size": 256, "seed": 42,
              "head_lr": 1e-3, "temperature_lr": 1e-4, "weight_decay": 1e-4,
              "temperature": 0.07, "grad_clip": 1.0, "projection_batch_size": 256}
EXPECTED = {"pool_size": 89116, "train_size": 88116, "val_size": 500, "test_size": 500,
            "train_positive_pairs": 3517524, "validation_positive_pairs": 38832}
INPUTS = {"benchmark": "data/benchmark/benchmark_final.json", "split": "data/benchmark/split_train_val_test.json"}


def get_training_recipe(root, method_id, config_name="configs/training.json"):
    """Read control files only; custom experiments have a distinct protocol."""
    root = project_root(root)
    method = get_method(root, method_id)
    if method["id"] not in METHODS or method["supervision"] != "adapted_train_relations":
        raise ValueError("Projection adaptation supports only the eight registered backbone methods")
    path = repository_path(root, config_name)
    if not path.is_relative_to(root / "configs") and not path.is_relative_to(root / "local"):
        raise ValueError("Training configuration must be under configs/ or local/")
    before = sha256_file(path)
    value = json.loads(path.read_text())
    if (not isinstance(value, dict) or value.get("schema_version") != "1.0"
            or not isinstance(value.get("methods"), dict) or set(value["methods"]) != METHODS):
        raise ValueError("Training configuration must bind exactly the eight adapted methods")
    if value.get("protocol") not in {PROTOCOL, "custom-frozen-backbone-infonce-v1"}:
        raise ValueError("Unknown training protocol")
    for ident, binding in value["methods"].items():
        if (not isinstance(binding, dict) or set(binding) != {"backbone_id", "checkpoint_metadata_path"}
                or binding["backbone_id"] != ident.removesuffix("_ft")):
            raise ValueError("Adaptation method is bound to the wrong backbone")
        repository_path(root, binding["checkpoint_metadata_path"])
    architecture = {"hidden_dim": 512, "output_dim": 128, "activation": "gelu",
                    "layer_norm": True, "l2_normalize": True}
    if (value.get("architecture") != architecture
            or any(type(value["architecture"][key]) is not type(item) for key, item in architecture.items())):
        raise ValueError("Projection architecture must be Linear(512)/GELU/LayerNorm/Linear(128)/L2")
    if value.get("selection") != {"split": "val", "criterion": "ALL", "metric": "MAP",
            "frequency": "each_epoch", "tie": "earliest_epoch", "test_evaluations": 1}:
        raise ValueError("Selection requires every-epoch validation ALL-MAP and one final test evaluation")
    if value.get("sampling") != {"query": "uniform_eligible_training_protein", "partner": "uniform_relevant_partner",
            "replacement": "across_batches_and_epochs", "unique_endpoints_per_batch": True,
            "epoch_seed": "seed + zero_based_epoch", "negative_policy": "all_off_diagonal_in_batch_pairs"}:
        raise ValueError("Unsupported positive sampling or negative policy")
    settings = value.get("training", {})
    if not isinstance(settings, dict) or set(settings) != set(PARAMETERS):
        raise ValueError("Incomplete or unknown training parameters")
    for key in ("epochs", "samples_per_epoch", "batch_size", "seed", "projection_batch_size"):
        minimum = 0 if key == "seed" else 2 if key in {"samples_per_epoch", "batch_size"} else 1
        if type(settings[key]) is not int or settings[key] < minimum:
            raise ValueError(f"Invalid integer training parameter: {key}")
    for key in ("head_lr", "temperature_lr", "weight_decay", "temperature", "grad_clip"):
        number = settings[key]
        if isinstance(number, bool) or not isinstance(number, (int, float)) or not math.isfinite(number) or number <= 0:
            raise ValueError(f"Invalid positive training parameter: {key}")
    expected = value.get("expected", {})
    if not isinstance(expected, dict) or set(expected) != set(EXPECTED) or any(type(number) is not int or number < 1 for number in expected.values()):
        raise ValueError("Expected dataset counts must be explicit positive integers")
    if value["protocol"] == PROTOCOL and (settings != PARAMETERS or expected != EXPECTED):
        raise ValueError("Changed training parameters or corpus counts require the custom experiment protocol")
    if not isinstance(value.get("inputs"), dict) or set(value["inputs"]) != {"benchmark", "split"}:
        raise ValueError("Training requires benchmark and split inputs")
    if value["protocol"] == PROTOCOL and value["inputs"] != INPUTS:
        raise ValueError("Changed benchmark/split inputs require the custom experiment protocol")
    for name in value["inputs"].values():
        repository_path(root, name)
    binding = value["methods"][method["id"]]
    backbone = get_method(root, binding["backbone_id"])
    if backbone["family"] != method["family"] or backbone["supervision"] != "zero_shot_or_control":
        raise ValueError("Frozen backbone family or supervision differs from the adapted method")
    if sha256_file(path) != before:
        raise ValueError("Training configuration changed while reading")
    return {**value, "method": method, "backbone": backbone,
            "checkpoint_metadata_path": binding["checkpoint_metadata_path"],
            "config_path": config_name, "config_sha256": before}
