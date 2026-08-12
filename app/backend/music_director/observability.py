"""Local-only, privacy-safe structured operational events.

This is deliberately not a product analytics pipeline.  Project/Run/Job JSON
remains the source of truth for a work; this log is only for maintenance and
upgrade diagnosis.
"""

from __future__ import annotations

import json
import logging
import os
import re
from datetime import UTC, datetime
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any


EVENT_LOGGER_NAME = "ai_music_director.events"
EVENT_LOG_FILENAME = "events.jsonl"
MAX_BYTES = 5 * 1024 * 1024
BACKUP_COUNT = 14

_SAFE_FIELDS = frozenset(
    {
        "request_id",
        "method",
        "path",
        "status_code",
        "duration_ms",
        "project_id",
        "run_id",
        "batch_id",
        "job_id",
        "take_id",
        "provider",
        "model",
        "state",
        "error_code",
        "error_type",
        "operation",
    }
)
_REQUEST_ID = re.compile(r"^[A-Za-z0-9._-]{8,100}$")


def event_log_directory() -> Path:
    configured = os.getenv("AMD_LOG_DIR")
    if configured:
        return Path(configured).expanduser()
    return Path.home() / "Library/Application Support/AI Music Director/logs"


def normalize_request_id(value: str | None) -> str | None:
    if value is None:
        return None
    candidate = value.strip()
    return candidate if _REQUEST_ID.fullmatch(candidate) else None


def _safe_value(field: str, value: Any) -> str | int | float | None:
    if value is None:
        return None
    if field == "duration_ms":
        return max(0, min(int(value), 86_400_000))
    if field == "status_code":
        return max(0, min(int(value), 999))
    text = str(value).strip()
    if not text:
        return None
    return text[:240]


class _JsonEventFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "timestamp": datetime.now(UTC).isoformat(),
            "level": record.levelname,
            "event": record.getMessage(),
        }
        fields = getattr(record, "event_fields", {})
        for key, value in fields.items():
            if key not in _SAFE_FIELDS:
                continue
            safe = _safe_value(key, value)
            if safe is not None:
                payload[key] = safe
        return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def configure_observability() -> Path:
    """Configure one rotating, private JSONL handler; safe to call repeatedly."""

    directory = event_log_directory()
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    try:
        os.chmod(directory, 0o700)
    except OSError:
        pass
    path = directory / EVENT_LOG_FILENAME
    logger = logging.getLogger(EVENT_LOGGER_NAME)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    if not any(getattr(handler, "_amd_event_handler", False) for handler in logger.handlers):
        handler = RotatingFileHandler(
            path, maxBytes=MAX_BYTES, backupCount=BACKUP_COUNT, encoding="utf-8"
        )
        handler._amd_event_handler = True  # type: ignore[attr-defined]
        handler.setFormatter(_JsonEventFormatter())
        logger.addHandler(handler)
        try:
            os.chmod(path, 0o600)
        except OSError:
            pass
    return path


def emit_event(event: str, *, level: int = logging.INFO, **fields: Any) -> None:
    """Write an allowlisted lifecycle event without raw user/provider payloads."""

    if not re.fullmatch(r"[a-z][a-z0-9_.-]{2,120}", event):
        raise ValueError("event must be a stable lowercase operational name")
    configure_observability()
    logging.getLogger(EVENT_LOGGER_NAME).log(level, event, extra={"event_fields": fields})


def reset_observability_for_tests() -> None:
    logger = logging.getLogger(EVENT_LOGGER_NAME)
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()
