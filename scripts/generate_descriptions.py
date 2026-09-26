#!/usr/bin/env python3
"""Preview protein descriptions; --execute runs explicit local generation assets."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
sys.path.insert(0,str(Path(__file__).resolve().parents[1] / "src"))
from fureton.paths import project_root, repository_path
from fureton.text.generation import METHODS, generation_recipe, load_generator, prepare_proteins


def _input(root,value):
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else repository_path(root,path.as_posix())


def _identity(path):
    from fureton.data.artifacts import sha256_file
    return {"sha256":sha256_file(path),"size_bytes":path.stat().st_size}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method",required=True,choices=METHODS)
    parser.add_argument("--model-dir",required=True)
    for name in ("processor-dir","esm-tokenizer-dir","llama-tokenizer-dir","checkout","esm-model-dir","saprot-model-dir","motif-file"):
        parser.add_argument("--"+name)
    parser.add_argument("--fasta",default="data/inputs/full_pool.fasta")
    parser.add_argument("--accessions",default="data/inputs/full_filtered_accessions.txt")
    parser.add_argument("--three-di",help="Explicit accession-to-3Di JSON; Evolla and InstructBioMol require it")
    parser.add_argument("--output",default="local/descriptions/generated.jsonl")
    parser.add_argument("--batch-size",type=int,default=1)
    parser.add_argument("--device",default="cpu")
    parser.add_argument("--dtype",choices=("bfloat16","float16","float32"),default="bfloat16")
    parser.add_argument("--model-revision",default="unknown")
    parser.add_argument("--processor-revision",default="unknown")
    parser.add_argument("--generation-commit",default="unknown")
    parser.add_argument("--project-root",type=Path)
    parser.add_argument("--execute",action="store_true")
    args = parser.parse_args(argv)
    try:
        root = project_root(args.project_root)
        recipe = generation_recipe(args.method,root)
        output = repository_path(root,args.output)
        sidecar = output.with_suffix(".metadata.json")
        if not args.output.startswith("local/") or output.suffix != ".jsonl" or output.exists() or sidecar.exists() or sidecar.is_symlink():
            raise ValueError("Description JSONL and metadata must be new files under local/")
        if args.batch_size < 1: raise ValueError("batch-size must be positive")
        asset_values = {name:getattr(args,name) for name in recipe["required_assets"]}
        if any(not value for value in asset_values.values()):
            raise ValueError("Explicit assets required: " + ", ".join(recipe["required_assets"]))
        if (args.method != "prot2text_v2") != bool(args.three_di):
            raise ValueError("Evolla/InstructBioMol require --three-di; Prot2Text-V2 uses sequence only")
        if not args.execute:
            print(json.dumps({"action":"preview","will_execute":False,"will_write":False,
                "recipe":recipe,"output":args.output,"device":args.device,"dtype":args.dtype,
                "batch_size":args.batch_size,"requires_explicit_execute":True},indent=2))
            return 0
        from fureton.data.corpus import iter_fasta
        from fureton.data.artifacts import install_bytes, json_bytes
        from fureton.text.descriptions import write_descriptions, audit_descriptions
        fasta, accession_file = _input(root,args.fasta), _input(root,args.accessions)
        recipe_identity = _identity(root / "configs/text_generation.json")
        inputs = {"fasta":_identity(fasta),"accessions":_identity(accession_file)}
        ids = [line.strip() for line in accession_file.read_text().splitlines() if line.strip()]
        if not ids or len(ids) != len(set(ids)) or any(any(c.isspace() for c in a) for a in ids):
            raise ValueError("Accessions must be nonempty unique identifiers")
        ids.sort()
        wanted, sequences = set(ids), {}
        for record in iter_fasta(fasta):
            if record.accession in wanted:
                if record.accession in sequences: raise ValueError("Duplicate requested accession in FASTA")
                sequences[record.accession] = record.sequence
        if set(sequences) != wanted: raise ValueError("FASTA misses requested accessions")
        structural = None
        if args.three_di:
            path = _input(root,args.three_di)
            inputs["three_di"] = _identity(path)
            structural = json.loads(path.read_text())
            if not isinstance(structural,dict) or not wanted <= structural.keys():
                raise ValueError("3Di map misses requested accessions")
        prepare_proteins(args.method,[sequences[a] for a in ids],
                         [structural[a] for a in ids] if structural is not None else None)
        adapter = load_generator(args.method,assets={k:_input(root,v) for k,v in asset_values.items()},
                                 root=root,device=args.device,dtype=args.dtype)
        resources = {name:_identity(path) for name,path in sorted(adapter.source_files.items())}
        if not resources: raise ValueError("Generation adapter did not record local assets")
        for name,path in adapter.source_files.items():
            before = getattr(adapter,"source_stats",{}).get(name)
            if before is not None and before != (path.stat().st_size,path.stat().st_mtime_ns,path.stat().st_ino):
                raise ValueError("Generation asset changed after loading")
        descriptions = {}
        for start in range(0,len(ids),args.batch_size):
            batch = ids[start:start+args.batch_size]
            answers = adapter.generate_batch([sequences[a] for a in batch],
                three_di=[structural[a] for a in batch] if structural is not None else None)
            if len(answers) != len(batch): raise ValueError("Generator returned an incomplete batch")
            descriptions.update(zip(batch,answers))
        for name,path in (("fasta",fasta),("accessions",accession_file)):
            if _identity(path) != inputs[name]: raise ValueError("Generation input changed during execution")
        if args.three_di and _identity(_input(root,args.three_di)) != inputs["three_di"]:
            raise ValueError("3Di input changed during execution")
        if _identity(root / "configs/text_generation.json") != recipe_identity:
            raise ValueError("Generation recipe changed during execution")
        source_root = Path(__file__).resolve().parents[1]
        code_names = ["scripts/generate_descriptions.py","src/fureton/text/generation.py"]
        if args.method == "instructbiomol": code_names.append("src/fureton/text/generation_instructbiomol.py")
        metadata = {"schema_version":"1.0",**adapter.metadata,"model_revision":args.model_revision,
            "processor_revision":args.processor_revision,"generation_commit":args.generation_commit,
            "inputs":inputs,"model_resources":resources,"batch_size":args.batch_size,
            "recipe_file":recipe_identity,
            "code_resources":{name:_identity(source_root/name) for name in code_names},
            "audit":audit_descriptions(descriptions,expected_accessions=ids)}
        # Validate serialization before installing either output.
        json_bytes(metadata)
        identity = write_descriptions(output,descriptions)
        try:
            metadata["descriptions"] = identity
            install_bytes(sidecar,json_bytes(metadata))
        except BaseException:
            output.unlink(missing_ok=True)
            raise
        print(json.dumps(metadata,indent=2,ensure_ascii=False))
        return 0
    except (OSError,ValueError,TypeError,KeyError,RuntimeError,ImportError) as exc:
        print(json.dumps({"pass":False,"error":str(exc)}))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
