"""Read the explicit method catalogue without importing model frameworks."""
import json

from fureton.paths import project_root, repository_path


def load_registry(root=None):
    root = project_root(root)
    value = json.loads(repository_path(root, "configs/methods.json").read_text())
    if value.get("schema_version") != "1.0" or not isinstance(value.get("methods"), list):
        raise ValueError("Invalid method registry")
    seen = set()
    for method in value["methods"]:
        for key in ("id", "label", "family", "inputs", "pooling", "score", "supervision", "historical_revision", "license_status", "result_path"):
            if key not in method:
                raise ValueError(f"Method registry misses {key}")
        for name in [method["id"], *method.get("aliases", [])]:
            if name in seen:
                raise ValueError("Duplicate registry method ID or alias")
            seen.add(name)
        for key in ("result_path", "cache_path", "cache_metadata_path", "checkpoint_path"):
            if method.get(key):
                repository_path(root, method[key])
    return value


def get_method(root, method_id):
    for method in load_registry(root)["methods"]:
        if method_id == method["id"] or method_id in method.get("aliases", []):
            return method
    raise ValueError(f"Unknown method: {method_id}")


def get_effective_method(root, method_id):
    """Overlay text readouts without changing the frozen raw catalogue.

    Historical method IDs, paths and source identities remain in methods.json.
    Text encoder recipes describe the actual readout separately; their declared
    model revisions are not treated as historical cache execution revisions.
    """
    method = get_method(root, method_id)
    if method["family"] != "text":
        return method
    from fureton.data.artifacts import sha256_file
    from fureton.text.encoders import load_text_encoder_recipes

    root = project_root(root)
    names = ("configs/text_methods.json", "configs/text_encoders.json")
    hashes = {name:sha256_file(repository_path(root,name)) for name in names}
    document = json.loads(repository_path(root,names[0]).read_text())
    if document.get("schema_version") != "1.0" or not isinstance(document.get("methods"),list):
        raise ValueError("Invalid text method binding registry")
    recipes = load_text_encoder_recipes(root)
    raw_text_ids = {m["id"] for m in load_registry(root)["methods"] if m["family"] == "text"}
    bindings = {}
    for binding in document["methods"]:
        required = {"id","encoder_id","description_path","description_metadata_path","description_source"}
        if not isinstance(binding,dict) or not required <= binding.keys():
            raise ValueError("Incomplete text method binding")
        name = binding["id"]
        if name in bindings or name not in raw_text_ids or binding["encoder_id"] not in recipes:
            raise ValueError("Duplicate, unregistered or invalid text method binding")
        for field in ("description_path","description_metadata_path"):
            repository_path(root,binding[field])
        # Bind descriptions and encoder recipes, never frozen cache/result
        # identity, score or source lineage from the raw catalogue.
        bindings[name] = {key: binding[key] for key in required}
    if method["id"] not in bindings:
        raise ValueError("Text method lacks an effective encoder binding")
    binding = bindings[method["id"]]
    recipe = recipes[binding["encoder_id"]]
    if method.get("embedding_dimension") != recipe["dimension"]:
        raise ValueError("Text encoder dimension differs from the frozen method identity")
    if any(sha256_file(repository_path(root,name)) != digest for name,digest in hashes.items()):
        raise ValueError("Text recipe configuration changed while reading")
    return {**method, **binding,
            "pooling":recipe["pooling"], "special_token_policy":recipe["special_token_policy"],
            "upstream_model_id":recipe["model_id"], "embedding_dimension":recipe["dimension"],
            "text_max_seq_length":recipe["max_seq_length"], "text_length_unit":recipe.get("length_unit"),
            "text_tokenizer":recipe["tokenizer"],
            "paper_declared_revision":recipe["paper_declared_revision"], "historical_revision":"unknown",
            "encoder_registry_sha256":hashes[names[1]], "text_method_registry_sha256":hashes[names[0]],
            "effective_recipe_source":"text_method_binding_and_encoder_recipe; raw historical catalogue preserved"}
