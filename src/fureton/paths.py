"""Resolve repository paths independently of the process working directory."""
from dataclasses import dataclass
import os
from pathlib import Path, PurePosixPath
try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10 uses the same TOML API from its backport.
    import tomli as tomllib


def project_root(override: str | Path | None = None) -> Path:
    """Use an explicit root, then PROJECT_ROOT, then the source checkout.

    Installed packages must be pointed at a checkout with PROJECT_ROOT or an
    explicit root; no current-working-directory fallback is used.
    """
    requested = override if override is not None else os.environ.get("PROJECT_ROOT")
    root = Path(requested).expanduser().resolve() if requested is not None else Path(__file__).resolve().parents[2]
    if not (root / "pyproject.toml").is_file() or not (root / "configs/project.toml").is_file():
        raise ValueError("Project root must contain pyproject.toml and configs/project.toml")
    return root


def repository_path(root: Path, value: str) -> Path:
    """Resolve a portable, relative POSIX path inside the repository."""
    if not isinstance(value, str) or not value or "\\" in value or ":" in value:
        raise ValueError(f"Expected a relative POSIX repository path: {value!r}")
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts or path.as_posix() != value or value == ".":
        raise ValueError(f"Expected a normalized relative repository path: {value!r}")
    candidate = root.resolve()
    for part in path.parts:
        candidate = candidate / part
        if candidate.is_symlink():
            raise ValueError(f"Repository path must not contain a symlink: {value!r}")
    resolved = (root / value).resolve()
    if not resolved.is_relative_to(root.resolve()):
        raise ValueError(f"Repository path escapes project root: {value!r}")
    return resolved


@dataclass(frozen=True)
class ProjectConfig:
    root: Path
    values: dict

    def path(self, name: str) -> Path:
        return repository_path(self.root, self.values["paths"][name])


def load_config(root: str | Path | None = None, config: str = "configs/project.toml") -> ProjectConfig:
    base = project_root(root)
    with repository_path(base, config).open("rb") as stream:
        values = tomllib.load(stream)
    if values.get("project", {}).get("name") != "FURETON":
        raise ValueError("Configuration must identify the FURETON project")
    paths = values.get("paths", {})
    if not {"data", "results", "manifest"} <= paths.keys():
        raise ValueError("Configuration must define data, results and manifest paths")
    for path in paths.values():
        repository_path(base, path)
    return ProjectConfig(base, values)
