from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest
from pydantic import ValidationError

from app.backend.music_director.take_comparison import (
    CreateTakeComparisonRequest,
    TakeComparisonContractError,
    TakeComparisonEvidence,
    build_take_comparison_evidence,
)


def _take(take_id: str, *, run_id: str = "run-1", project_id: str = "project-1") -> dict:
    return {
        "id": take_id,
        "project_id": project_id,
        "run_id": run_id,
        "sha256": ("a" if take_id == "take-a" else "b") * 64,
        "provider": "Mureka",
        "generation_job_id": "job-1",
        "adapter": "mureka_music",
        "model_id": "auto",
    }


def _request(**updates: object) -> CreateTakeComparisonRequest:
    payload = {
        "candidate_take_ids": ("take-a", "take-b"),
        "selected_take_id": "take-b",
        "reason": "版本 B 的副歌推进更清楚，同时保留了主歌的克制感。",
    }
    payload.update(updates)
    return CreateTakeComparisonRequest.model_validate(payload)


def test_pairwise_evidence_freezes_both_audio_hashes_and_user_choice() -> None:
    evidence = build_take_comparison_evidence(
        evidence_id="comparison-1",
        project_id="project-1",
        request=_request(),
        candidate_takes=(_take("take-a"), _take("take-b")),
        created_at=datetime(2026, 8, 10, tzinfo=timezone.utc),
    )

    assert evidence.selected_take_id == "take-b"
    assert evidence.preferred_over_take_id == "take-a"
    assert [item.take_id for item in evidence.candidates] == ["take-a", "take-b"]
    assert [item.sha256 for item in evidence.candidates] == ["a" * 64, "b" * 64]
    assert evidence.preference_boundary == "PAIRWISE_CONTEXT_ONLY"
    assert evidence.created_at.utcoffset() == timedelta(0)
    assert TakeComparisonEvidence.model_validate(
        evidence.model_dump(mode="json")
    ) == evidence


def test_pairwise_evidence_hash_rejects_reason_tampering() -> None:
    evidence = build_take_comparison_evidence(
        evidence_id="comparison-1",
        project_id="project-1",
        request=_request(),
        candidate_takes=(_take("take-a"), _take("take-b")),
        created_at=datetime(2026, 8, 10, tzinfo=timezone.utc),
    )

    with pytest.raises(ValidationError, match="selection_sha256"):
        TakeComparisonEvidence.model_validate(
            {**evidence.model_dump(mode="json"), "reason": "换一个理由"}
        )


def test_record_hash_binds_event_identity_and_timestamp() -> None:
    evidence = build_take_comparison_evidence(
        evidence_id="comparison-1",
        project_id="project-1",
        request=_request(),
        candidate_takes=(_take("take-a"), _take("take-b")),
        created_at=datetime(2026, 8, 10, tzinfo=timezone.utc),
    )

    with pytest.raises(ValidationError, match="record_sha256"):
        TakeComparisonEvidence.model_validate(
            {**evidence.model_dump(mode="json"), "id": "comparison-2"}
        )


def test_builder_normalizes_offset_time_and_rejects_naive_time() -> None:
    evidence = build_take_comparison_evidence(
        evidence_id="comparison-1",
        project_id="project-1",
        request=_request(),
        candidate_takes=(_take("take-a"), _take("take-b")),
        created_at=datetime(2026, 8, 10, 8, tzinfo=timezone(timedelta(hours=8))),
    )
    assert evidence.created_at == datetime(2026, 8, 10, tzinfo=timezone.utc)

    with pytest.raises(TakeComparisonContractError) as naive:
        build_take_comparison_evidence(
            evidence_id="comparison-2",
            project_id="project-1",
            request=_request(),
            candidate_takes=(_take("take-a"), _take("take-b")),
            created_at=datetime(2026, 8, 10),
        )
    assert naive.value.code == "TAKE_COMPARISON_TIME_INVALID"


def test_builder_rejects_same_physical_audio_under_two_ids() -> None:
    duplicate = {**_take("take-b"), "sha256": "a" * 64}
    with pytest.raises(TakeComparisonContractError) as caught:
        build_take_comparison_evidence(
            evidence_id="comparison-1",
            project_id="project-1",
            request=_request(),
            candidate_takes=(_take("take-a"), duplicate),
            created_at=datetime.now(timezone.utc),
        )
    assert caught.value.code == "TAKE_COMPARISON_AUDIO_DUPLICATE"


@pytest.mark.parametrize(
    ("updates", "message"),
    [
        ({"candidate_take_ids": ("take-a", "take-a")}, "distinct"),
        ({"selected_take_id": "take-c"}, "selected Take"),
        ({"reason": "短"}, "at least 3"),
    ],
)
def test_request_rejects_invalid_pairwise_choice(
    updates: dict[str, object],
    message: str,
) -> None:
    with pytest.raises(ValidationError, match=message):
        _request(**updates)


def test_builder_rejects_cross_run_or_cross_project_candidates() -> None:
    with pytest.raises(TakeComparisonContractError) as cross_run:
        build_take_comparison_evidence(
            evidence_id="comparison-1",
            project_id="project-1",
            request=_request(),
            candidate_takes=(_take("take-a"), _take("take-b", run_id="run-2")),
            created_at=datetime.now(timezone.utc),
        )
    assert cross_run.value.code == "TAKE_COMPARISON_RUN_MISMATCH"

    with pytest.raises(TakeComparisonContractError) as cross_project:
        build_take_comparison_evidence(
            evidence_id="comparison-1",
            project_id="project-1",
            request=_request(),
            candidate_takes=(
                _take("take-a"),
                _take("take-b", project_id="project-2"),
            ),
            created_at=datetime.now(timezone.utc),
        )
    assert cross_project.value.code == "TAKE_COMPARISON_PROJECT_MISMATCH"


def test_builder_and_persisted_model_reject_cross_job_candidates() -> None:
    cross_job_take = {**_take("take-b"), "generation_job_id": "job-2"}
    with pytest.raises(TakeComparisonContractError) as cross_job:
        build_take_comparison_evidence(
            evidence_id="comparison-1",
            project_id="project-1",
            request=_request(),
            candidate_takes=(_take("take-a"), cross_job_take),
            created_at=datetime.now(timezone.utc),
        )
    assert cross_job.value.code == "TAKE_COMPARISON_JOB_MISMATCH"

    valid = build_take_comparison_evidence(
        evidence_id="comparison-2",
        project_id="project-1",
        request=_request(),
        candidate_takes=(_take("take-a"), _take("take-b")),
        created_at=datetime.now(timezone.utc),
    )
    tampered = valid.model_dump(mode="json")
    tampered["candidates"][1]["generation_job_id"] = "job-2"
    with pytest.raises(ValidationError, match="one identified generation task"):
        TakeComparisonEvidence.model_validate(tampered)
