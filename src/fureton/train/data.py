"""Authenticate frozen inputs and isolate training/validation from test labels."""
import json
from pathlib import Path

from fureton.data.artifacts import sha256_file, verify_file
from fureton.data.benchmark_stream import BenchmarkReader
from fureton.eval.evaluator import ASPECTS, EvaluationLabels, load_evaluation_labels
from fureton.models.cache import load_cache
from fureton.paths import project_root, repository_path
from .registry import get_training_recipe


def _identity(root, name, entries):
    path = repository_path(root, name)
    entry = entries.get(name)
    if entry is not None:
        if entry.get("availability") != "local" or not entry.get("sha256"):
            raise ValueError(f"Training input is not materialized: {name}")
        return verify_file(path, entry["sha256"], entry["size_bytes"])["sha256"]
    if Path(name).parts[0] != "local":
        raise ValueError(f"Unregistered training input: {name}")
    return sha256_file(path)


def _split_ids(value):
    if not isinstance(value, dict):
        raise ValueError("Train/val/test split must be an object")
    result, seen = {}, set()
    for stage in ("train", "val", "test"):
        values = value.get(stage)
        if (not isinstance(values, list) or not values
                or any(not isinstance(x, str) or not x or "\0" in x or any(c.isspace() for c in x) for x in values)
                or len(set(values)) != len(values) or seen.intersection(values)):
            raise ValueError("Train/val/test must contain distinct, nonempty, disjoint accession lists")
        result[stage] = tuple(sorted(values))
        seen.update(values)
    return result


def load_backbone_inputs(root, method_id, config_name="configs/training.json", *,
                         backbone_cache=None, backbone_metadata=None, progress=None):
    """Load one complete frozen cache; no relevance labels are decoded here."""
    root = project_root(root)
    recipe = get_training_recipe(root, method_id, config_name)
    method, backbone = recipe["method"], recipe["backbone"]
    manifest_path = repository_path(root, "MANIFEST.json")
    manifest_hash = sha256_file(manifest_path)
    manifest = json.loads(manifest_path.read_text())
    entries = {entry["path"]: entry for entry in manifest["artifacts"]}
    if len(entries) != len(manifest["artifacts"]):
        raise ValueError("MANIFEST contains duplicate artifact paths")
    if backbone_cache is None and backbone_metadata is not None:
        raise ValueError("A metadata override requires a backbone cache override")
    cache_name = backbone_cache or backbone["cache_path"]
    metadata_name = (backbone_metadata or str(Path(cache_name).with_suffix(".metadata.json"))) if backbone_cache else backbone["cache_metadata_path"]
    if backbone_cache and any(Path(name).parts[0] != "local" for name in (cache_name, metadata_name)):
        raise ValueError("Backbone overrides and sidecars must be under local/")
    input_names = (cache_name, metadata_name, recipe["inputs"]["benchmark"], recipe["inputs"]["split"])
    measured = {name: _identity(root, name, entries) for name in input_names}
    measured["configs/methods.json"] = sha256_file(repository_path(root, "configs/methods.json"))
    measured[config_name] = recipe["config_sha256"]
    cache = load_cache(repository_path(root, cache_name), repository_path(root, metadata_name), expected_method=backbone["id"])
    for field, expected in (("dimension", backbone["embedding_dimension"]), ("pooling", backbone["pooling"]),
                            ("special_token_policy", backbone["special_token_policy"])):
        if cache.metadata.get(field) != expected:
            raise ValueError(f"Frozen backbone {field} differs from the registered readout")
    if cache.metadata["cache_sha256"] != measured[cache_name]:
        raise ValueError("Backbone cache changed while loading")
    if backbone["family"] == "esmc":
        if not backbone_cache:
            from fureton.models.esmc import validate_registered_cache
            validate_registered_cache(root, cache_name, metadata_name, model_name=backbone["model_name"])
        else:
            from fureton.models.esmc import canonical_digest, _fixed_policy
            fixed = cache.metadata.get("esmc_fixed", {})
            portable = fixed.get("portable_provenance", {})
            _fixed_policy(portable, backbone["model_name"], artifact_kind="backbone", original=False)
            if (fixed.get("portable_provenance_sha256") != canonical_digest(portable)
                    or portable.get("checkpoint_fingerprint") != backbone["checkpoint_fingerprint"]
                    or portable.get("checkpoint_files") != backbone["checkpoint_files"]
                    or portable.get("accession_count") != len(cache.accessions)
                    or portable.get("accessions_sha256") != canonical_digest(sorted(cache.accessions))):
                raise ValueError("Local ESMC cache lacks the registered fixed checkpoint/readout identity")
    split = _split_ids(json.loads(repository_path(root, recipe["inputs"]["split"]).read_text()))
    pool = set().union(*map(set, split.values()))
    expected = recipe["expected"]
    if (len(pool) != expected["pool_size"]
            or any(len(split[stage]) != expected[f"{stage}_size"] for stage in split)):
        raise ValueError("Frozen split counts differ from the training recipe")
    if set(cache.accessions) != pool:
        raise ValueError(f"Training/projection requires the complete fixed protein pool; missing={len(pool-set(cache.accessions))}, extra={len(set(cache.accessions)-pool)}")

    def verify_inputs():
        if sha256_file(manifest_path) != manifest_hash:
            raise ValueError("MANIFEST changed during training/projection")
        for name, digest in measured.items():
            if sha256_file(repository_path(root, name)) != digest:
                raise ValueError(f"Input changed during training/projection: {name}")

    identities = {"backbone_cache_sha256": measured[cache_name],
                  "backbone_accessions_sha256": cache.metadata["accessions_sha256"],
                  "benchmark_sha256": measured[recipe["inputs"]["benchmark"]],
                  "split_sha256": measured[recipe["inputs"]["split"]],
                  "method_registry_sha256": measured["configs/methods.json"],
                  "training_config_sha256": recipe["config_sha256"]}
    verify_inputs()
    if progress:
        progress(f"Authenticated {len(pool)} frozen backbone rows; no test labels decoded")
    return {"cache": cache, "method": method, "backbone": backbone,
            "config": {**recipe["training"], "protocol": recipe["protocol"]}, "identities": identities,
            "split": split, "verify_inputs": verify_inputs}


def load_training_inputs(root, method_id, config_name="configs/training.json", *,
                         backbone_cache=None, backbone_metadata=None, progress=None):
    """Construct train-only adjacency and validation labels from a frozen prefix."""
    import numpy as np
    from .sampling import PositivePairGraph

    root = project_root(root)
    recipe = get_training_recipe(root, method_id, config_name)
    loaded = load_backbone_inputs(root, method_id, config_name, backbone_cache=backbone_cache,
                                 backbone_metadata=backbone_metadata, progress=progress)
    if loaded["identities"]["training_config_sha256"] != recipe["config_sha256"]:
        raise ValueError("Training configuration changed while preparing inputs")
    split = loaded.pop("split")
    train, val = set(split["train"]), set(split["val"])
    ids = {accession: index for index, accession in enumerate(split["train"])}
    expected = recipe["expected"]
    # Compact endpoint indices avoid retaining millions of strings/dictionaries.
    indexed = np.empty((expected["train_positive_pairs"], 2), dtype=np.int32)
    counts, previous = {"train": 0, "val": 0}, {"train": None, "val": None}
    positives = {query: {aspect: set() for aspect in ASPECTS} for query in split["val"]}
    benchmark_path = repository_path(root, recipe["inputs"]["benchmark"])
    with benchmark_path.open(encoding="utf-8") as stream:
        reader = BenchmarkReader(stream)
        for stage, record in reader.pairs(stop_after="val"):
            if set(record) != {"query", "candidate", "shared"}:
                raise ValueError("Training relations require query, candidate and shared fields")
            query, candidate, shared = record["query"], record["candidate"], record["shared"]
            if not isinstance(query, str) or not isinstance(candidate, str):
                raise ValueError("Relevance endpoints must be accession strings")
            pair = (query, candidate)
            if previous[stage] is not None and pair <= previous[stage]:
                raise ValueError("Relevance pairs must be strictly sorted and unique")
            previous[stage] = pair
            if (not isinstance(shared, dict) or not shared or not set(shared) <= set(ASPECTS)
                    or any(not isinstance(terms, list) or not terms
                           or any(not isinstance(term, str) or not term for term in terms)
                           or terms != sorted(set(terms)) for terms in shared.values())):
                raise ValueError("Shared GO ancestors must be nonempty sorted unique MF/BP/CC lists")
            if candidate not in train or query not in (train if stage == "train" else val):
                raise ValueError("Relation crosses the permitted training/validation split")
            if stage == "train":
                if query >= candidate or counts[stage] >= len(indexed):
                    raise ValueError("Training pairs must be unique unordered pairs within the expected count")
                indexed[counts[stage]] = ids[query], ids[candidate]
            else:
                for aspect in shared:
                    positives[query][aspect].add(candidate)
            counts[stage] += 1
            if progress and stage == "train" and counts[stage] % 500000 == 0:
                progress(f"Read {counts[stage]} training positive pairs")
    if (reader.metadata.get("version") != "final" or not isinstance(reader.metadata.get("config"), dict)
            or _split_ids(reader.metadata.get("split", {})) != split):
        raise ValueError("Benchmark accession split differs from the frozen split file")
    if counts != {"train": expected["train_positive_pairs"], "val": expected["validation_positive_pairs"]}:
        raise ValueError("Training/validation relation counts differ from the recipe")
    accessions = split["train"]
    graph = PositivePairGraph(accessions, lambda: ((accessions[int(q)], accessions[int(c)]) for q, c in indexed))
    del indexed
    for aspects in positives.values():
        aspects["ALL"] = set().union(*(aspects[aspect] for aspect in ASPECTS))
    labels = EvaluationLabels("val", split["val"], split["train"],
              {query: {aspect: frozenset(values) for aspect, values in aspects.items()} for query, aspects in positives.items()},
              reader.metadata)
    loaded["identities"]["train_relations_sha256"] = graph.relation_order_sha256
    test_loaded = False

    def test_label_loader():
        nonlocal test_loaded
        if test_loaded:
            raise ValueError("Test labels may be loaded only once after validation selection")
        loaded["verify_inputs"]()
        test_loaded = True
        result = load_evaluation_labels(benchmark_path, "test")
        if result.queries != split["test"] or result.gallery != tuple(sorted(split["train"] + split["val"])):
            raise ValueError("Test labels changed the fixed split/gallery")
        loaded["verify_inputs"]()
        return result

    loaded["verify_inputs"]()
    return {**loaded, "graph": graph, "validation_labels": labels, "test_label_loader": test_label_loader}
