import json
import logging

from app.backend.music_director.observability import (
    EVENT_LOG_FILENAME,
    configure_observability,
    emit_event,
    normalize_request_id,
    reset_observability_for_tests,
)


def test_event_log_is_json_allowlisted_and_private(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("AMD_LOG_DIR", str(tmp_path))
    reset_observability_for_tests()

    path = configure_observability()
    emit_event(
        "agent_run.finished",
        project_id="project-1",
        run_id="run-1",
        state="SUCCEEDED",
        error_code="AGENT_TOKEN_BUDGET_INSUFFICIENT",
        api_key="must-not-be-recorded",
        lyrics="must-not-be-recorded",
    )
    reset_observability_for_tests()

    assert path == tmp_path / EVENT_LOG_FILENAME
    assert path.stat().st_mode & 0o777 == 0o600
    payload = json.loads(path.read_text(encoding="utf-8").strip())
    assert payload["event"] == "agent_run.finished"
    assert payload["project_id"] == "project-1"
    assert payload["error_code"] == "AGENT_TOKEN_BUDGET_INSUFFICIENT"
    assert "api_key" not in payload
    assert "lyrics" not in payload


def test_request_ids_are_bounded_and_non_sensitive() -> None:
    assert normalize_request_id("client-1234") == "client-1234"
    assert normalize_request_id("short") is None
    assert normalize_request_id("x" * 101) is None
    assert normalize_request_id("bad space") is None


def test_event_name_is_stable_and_safe(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("AMD_LOG_DIR", str(tmp_path))
    reset_observability_for_tests()
    try:
        emit_event("Bad Event", level=logging.INFO)
    except ValueError as exc:
        assert "stable lowercase" in str(exc)
    else:
        raise AssertionError("unsafe event names must not be written")
