"""Read-only integrity checks for registered local media."""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class FileAudit:
    status: str
    reason: str
    observed_size_bytes: int | None
    checksum_verified: bool


def audit_registered_file(
    *,
    root: Path,
    relative_path: str,
    expected_size_bytes: int,
    expected_sha256: str,
    verify_checksum: bool,
    require_readable_audio: bool,
    forbidden_top_level: str | None = None,
) -> FileAudit:
    relative = Path(relative_path)
    if relative.is_absolute() or not relative.parts or ".." in relative.parts:
        return FileAudit("UNREADABLE", "registered path is invalid", None, False)
    if forbidden_top_level and relative.parts[0].casefold() == forbidden_top_level.casefold():
        return FileAudit("UNREADABLE", "registered path points to a forbidden namespace", None, False)
    resolved_root = root.expanduser().resolve()
    resolved = (resolved_root / relative).resolve()
    if resolved_root not in resolved.parents:
        return FileAudit("UNREADABLE", "registered path escaped the media root", None, False)
    if not resolved.exists():
        return FileAudit("MISSING", "registered physical file is missing", None, False)
    if not resolved.is_file():
        return FileAudit("UNREADABLE", "registered path is not a file", None, False)
    try:
        observed_size = os.stat(resolved).st_size
    except OSError:
        return FileAudit("UNREADABLE", "registered physical file cannot be read", None, False)
    if observed_size != expected_size_bytes:
        return FileAudit(
            "SIZE_MISMATCH",
            "physical file size no longer matches its record",
            observed_size,
            False,
        )

    checksum_verified = False
    if verify_checksum:
        digest = hashlib.sha256()
        try:
            with resolved.open("rb") as handle:
                for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                    digest.update(chunk)
        except OSError:
            return FileAudit(
                "UNREADABLE",
                "registered physical file cannot be read",
                observed_size,
                False,
            )
        if digest.hexdigest() != expected_sha256:
            return FileAudit(
                "CHECKSUM_MISMATCH",
                "physical file checksum no longer matches its record",
                observed_size,
                False,
            )
        checksum_verified = True

    if require_readable_audio:
        try:
            from mutagen import File

            parsed = File(resolved)
            duration = getattr(getattr(parsed, "info", None), "length", None)
            if parsed is None or duration is None or duration <= 0:
                raise ValueError
        except Exception:
            return FileAudit(
                "UNREADABLE",
                "physical audio can no longer be decoded as registered media",
                observed_size,
                checksum_verified,
            )
    return FileAudit(
        "READY",
        "physical file matches the registered evidence",
        observed_size,
        checksum_verified,
    )


__all__ = ["FileAudit", "audit_registered_file"]
