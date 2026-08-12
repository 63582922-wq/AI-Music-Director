"""Application version loaded from the canonical package metadata source."""

from __future__ import annotations

import tomllib
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path


def _resolve_version() -> str:
    pyproject_path = Path(__file__).resolve().parents[3] / "pyproject.toml"
    if pyproject_path.is_file():
        payload = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
        project_version = payload.get("project", {}).get("version")
        if isinstance(project_version, str) and project_version:
            return project_version
        raise RuntimeError("pyproject.toml is missing project.version")
    try:
        return version("ai-music-director")
    except PackageNotFoundError as exc:
        raise RuntimeError("AI Music Director version metadata is unavailable") from exc


__version__ = _resolve_version()
