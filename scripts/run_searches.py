#!/usr/bin/env python3
"""Preview search recipes; only --execute invokes an external search tool.

Search regeneration reads the configured sequence or structure inputs. Every run
uses a new local/ directory. Reference revisions and recipe parameters describe
the selected recipe; they do not establish the historical production command.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

# Preview must not create an import cache in the repository.
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fureton.paths import project_root, repository_path, tomllib


def _input_path(root, value):
    if not value:
        return None
    candidate = Path(value).expanduser()
    return candidate.resolve() if candidate.is_absolute() else repository_path(root, value)


def _positive_integer(value):
    number = int(value)
    if number < 1:
        raise ValueError("threads must be a positive integer")
    return number


def build_plan(root, args):
    """Read configuration and produce argv arrays, without reading inputs/tools."""
    config_path = repository_path(root, args.config)
    config_bytes = config_path.read_bytes()
    config = tomllib.loads(config_bytes.decode("utf-8"))
    if config.get("schema_version") != "1.0":
        raise ValueError("Unsupported search configuration schema")
    profile_name = args.profile or config["default_profile"]
    profile = config["profiles"][profile_name]
    backend = profile["backend"]
    if backend not in {"mmseqs2", "foldseek"}:
        raise ValueError("Search backend must be mmseqs2 or foldseek")
    output_name = args.output_dir or profile["output_dir"]
    if not isinstance(output_name, str) or not output_name.startswith("local/"):
        raise ValueError("Search output must be a new directory under local/")
    output = repository_path(root, output_name)
    if output.exists():
        raise FileExistsError("Search output already exists; select a new --output-dir")
    if not output.is_relative_to(root / "local"):
        raise ValueError("Search output must remain under local/")
    tool = args.tool or config["tools"][backend]
    if not isinstance(tool, str) or not tool or "\x00" in tool:
        raise ValueError("Tool must be an executable name or path")
    if Path(tool).is_absolute():
        tool = str(Path(tool).expanduser().resolve())
    elif "/" in tool:
        tool = str(repository_path(root, tool))
    threads = args.threads if args.threads is not None else profile.get("threads")
    if threads is not None:
        if isinstance(threads, bool) or not isinstance(threads, int) or threads < 1:
            raise ValueError("threads must be a positive integer")
    options = config["inputs"]
    fasta = _input_path(root, args.fasta if args.fasta is not None else options["fasta"])
    accessions = _input_path(root, args.accessions if args.accessions is not None else options["accessions"])
    structures = _input_path(root, args.structures if args.structures is not None else options["structures"])
    inputs = {"fasta": fasta} if backend == "mmseqs2" else {"accessions": accessions, "structures": structures}
    for name, path in inputs.items():
        if path is None:
            continue
        if path.is_relative_to(output) or (name == "structures" and output.is_relative_to(path)):
            raise ValueError("Search output must be separate from source inputs")
    for field in ["createdb_arguments", "search_arguments", "m8_columns"]:
        if not isinstance(profile[field], list) or not all(isinstance(v, str) and v and "\x00" not in v for v in profile[field]):
            raise ValueError(f"{field} must be an array of nonempty strings")
    database = output / "poolDB"
    result_database = output / ("searchDB" if backend == "mmseqs2" else "alignDB")
    search_tmp = output / "search_tmp"
    m8 = output / ("seq_results_all.m8" if backend == "mmseqs2" else "struct_results_all.m8")
    pdb_pool = output / "pdb_pool"
    source = str(fasta) if fasta else "<FASTA_REQUIRED>"
    if backend == "foldseek":
        source = str(pdb_pool)
    commands = [
        [tool, "createdb", source, str(database), *profile["createdb_arguments"]],
        [tool, "search", str(database), str(database), str(result_database), str(search_tmp), *profile["search_arguments"]],
        [tool, "convertalis", str(database), str(database), str(result_database), str(m8), "--format-output", ",".join(profile["m8_columns"])],
    ]
    if threads is not None:
        if "--threads" in commands[1]:
            raise ValueError("Set threads via the profile field or --threads, not search_arguments")
        commands[1].extend(["--threads", str(threads)])
    return {
        "action": "preview",
        "will_execute": False,
        "will_write": False,
        "will_read_source_inputs": False,
        "profile": profile_name,
        "backend": backend,
        "description": profile["description"],
        "reference_kind": profile["reference_kind"],
        "reference_revision": profile["reference_revision"],
        "reference_revision_status": "recipe reference only; executable revision is not inferred",
        "historical_production_command": "not established by this recipe",
        "configuration_sha256": hashlib.sha256(config_bytes).hexdigest(),
        "output_dir": output_name,
        "inputs": {name: str(path) if path is not None else None for name, path in inputs.items()},
        "missing_configuration": [name for name, path in inputs.items() if path is None],
        "threads": threads,
        "commands": commands,
        "command_display": [shlex.join(command) for command in commands],
        "m8_path": m8.relative_to(root).as_posix(),
        "m8_columns": profile["m8_columns"],
        "structure_staging": "symlink only selected ACCESSION.pdb names into the new output directory" if backend == "foldseek" else None,
    }


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False)
        stream.write("\n")


def execute_plan(root, plan, runner=None):
    """Execute an explicitly requested plan after read-only input preflight."""
    if plan["missing_configuration"]:
        raise ValueError("Missing inputs: " + ", ".join(plan["missing_configuration"]))
    output = repository_path(root, plan["output_dir"])
    if output.exists():
        raise FileExistsError("Search output already exists; select a new --output-dir")
    tool = shutil.which(plan["commands"][0][0])
    if tool is None:
        raise ValueError("Search executable was not found; configure --tool explicitly")
    selected_structures = []
    if plan["backend"] == "mmseqs2":
        if not Path(plan["inputs"]["fasta"]).is_file():
            raise ValueError("FASTA input must be a readable file")
    else:
        structure_root = Path(plan["inputs"]["structures"])
        if not structure_root.is_dir():
            raise ValueError("Structure input must be a directory")
        with Path(plan["inputs"]["accessions"]).open(encoding="utf-8") as stream:
            accessions = [line.strip() for line in stream if line.strip()]
        if not accessions or len(accessions) != len(set(accessions)):
            raise ValueError("Accession input must be nonempty and contain no duplicates")
        for accession in sorted(accessions):
            if any(c.isspace() for c in accession) or "/" in accession or "\\" in accession or accession in {".", ".."}:
                raise ValueError("Accessions must be plain filename-safe identifiers")
            source = structure_root / (accession + ".pdb")
            if not source.is_file():
                raise ValueError(f"Missing selected PDB file: {accession}")
            selected_structures.append((accession, source.resolve()))
    # Record the chosen executable's complete bytes, without claiming its revision.
    executable_hash = _sha256(Path(tool))
    output.mkdir(parents=True, exist_ok=False)
    execution_plan = {**plan, "action": "execution", "will_execute": True, "will_write": True,
                      "will_read_source_inputs": True, "executable": tool,
                      "executable_sha256": executable_hash}
    _write_json(output / "recipe.json", execution_plan)
    report = {"pass": False, "profile": plan["profile"], "completed_commands": 0,
              "output_dir": plan["output_dir"], "selected_structure_count": len(selected_structures)}
    runner = subprocess.run if runner is None else runner
    try:
        if selected_structures:
            pool = output / "pdb_pool"
            pool.mkdir()
            for accession, source in selected_structures:
                (pool / (accession + ".pdb")).symlink_to(source)
        for index, argv in enumerate(plan["commands"], 1):
            actual = [tool, *argv[1:]]
            with (output / f"command-{index}.log").open("x", encoding="utf-8") as log:
                runner(actual, cwd=output, stdout=log, stderr=subprocess.STDOUT, check=True, shell=False)
            report["completed_commands"] += 1
        if not repository_path(root, plan["m8_path"]).is_file():
            raise ValueError("Search tool completed without producing the requested M8 file")
        report["pass"] = True
        report["m8_path"] = plan["m8_path"]
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        report["error"] = str(exc)
        _write_json(output / "execution.json", report)
        raise
    _write_json(output / "execution.json", report)
    return report


def argument_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path)
    parser.add_argument("--config", default="configs/search.toml", help="Search recipe configuration relative to the repository root")
    parser.add_argument("--profile", help="Named profile: paper_mmseqs2 or paper_foldseek")
    parser.add_argument("--fasta", help="FASTA input; external absolute paths are allowed")
    parser.add_argument("--structures", help="External directory containing ACCESSION.pdb inputs")
    parser.add_argument("--accessions", help="Pool accession list used to select the Foldseek inputs")
    parser.add_argument("--tool", help="Executable path or name on PATH for this profile's backend")
    parser.add_argument("--threads", type=_positive_integer, help="Positive search thread count; overrides the profile")
    parser.add_argument("--output-dir", help="New repository-relative directory under local/")
    parser.add_argument("--execute", action="store_true", help="Explicitly invoke the three search-tool commands")
    return parser


def main(argv=None):
    args = argument_parser().parse_args(argv)
    try:
        root = project_root(args.project_root)
        plan = build_plan(root, args)
        report = execute_plan(root, plan) if args.execute else plan
    except (OSError, ValueError, KeyError, TypeError, subprocess.CalledProcessError) as exc:
        print(json.dumps({"pass": False, "error": str(exc)}))
        return 1
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
