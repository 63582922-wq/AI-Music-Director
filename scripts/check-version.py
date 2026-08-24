#!/usr/bin/env python3
"""Fail when user-visible package versions drift from the canonical version."""

from __future__ import annotations

import json
from pathlib import Path

from app.backend.music_director.version import __version__


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _load_json(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    frontend_package = _load_json(PROJECT_ROOT / "app" / "frontend" / "package.json")
    frontend_lock = _load_json(PROJECT_ROOT / "app" / "frontend" / "package-lock.json")
    lock_packages = frontend_lock.get("packages")
    lock_root = lock_packages.get("") if isinstance(lock_packages, dict) else None
    observed = {
        "python": __version__,
        "frontend": frontend_package.get("version"),
        "frontend_lock": frontend_lock.get("version"),
        "frontend_lock_root": lock_root.get("version") if isinstance(lock_root, dict) else None,
    }
    mismatches = {name: value for name, value in observed.items() if value != __version__}
    if mismatches:
        details = ", ".join(f"{name}={value!r}" for name, value in mismatches.items())
        raise SystemExit(f"version drift: expected {__version__}; {details}")
    print(f"version verified: {__version__}")


if __name__ == "__main__":
    main()
