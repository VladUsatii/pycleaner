from __future__ import annotations

from pathlib import Path


EXCLUDED_DIRS = {
    ".git",
    ".hg",
    ".svn",
    ".venv",
    "venv",
    "__pycache__",
    ".mypy_cache",
    ".pytest_cache",
    "node_modules",
    "dist",
    "build",
}


def normalize_inputs(paths: list[str]) -> list[Path]:
    normalized = [Path(path).expanduser().resolve() for path in paths]
    if not normalized:
        raise ValueError("At least one file or directory path is required.")
    return normalized


def discover_python_files(paths: list[Path]) -> tuple[list[Path], list[Path]]:
    roots: list[Path] = []
    files: set[Path] = set()
    for path in paths:
        if path.is_file() and path.suffix == ".py":
            roots.append(path.parent)
            files.add(path.resolve())
            continue
        if path.is_dir():
            roots.append(path.resolve())
            for file in path.rglob("*.py"):
                if any(part in EXCLUDED_DIRS for part in file.parts):
                    continue
                files.add(file.resolve())
            continue
        raise FileNotFoundError(f"Path does not exist or is not a Python target: {path}")
    return sorted(set(root.resolve() for root in roots)), sorted(files)
