from datetime import datetime, timezone

import pytest

from app.backend.music_director.audio_evidence import (
    AudioEvidenceContractError,
    validate_audio_evidence_candidate,
)
from app.backend.music_director.creative_search import (
    CreativeSearchContractError,
    create_search_round,
)
from app.backend.music_director.generation import canonical_sha256
from app.backend.music_director.models import (
    AudioEvidenceMarker,
    CreateProjectRequest,
    CreativeProject,
    GenerationJob,
    GenerationQuote,
    GenerationTake,
    SearchBudgetPolicy,
)


NOW = datetime(2026, 7, 31, tzinfo=timezone.utc)


def _project() -> CreativeProject:
    return CreativeProject(
        id="00000000-0000-0000-0000-000000000006",
        created_at=NOW,
        updated_at=NOW,
        source=CreateProjectRequest(
            title="Evidence boundary",
            inspiration="只允许真实注册并具有可测量时长的音频进入证据时间轴",
        ),
    )


def _manual_take(project_id: str) -> GenerationTake:
    return GenerationTake(
        id="take-1",
        project_id=project_id,
        run_id="run-1",
        filename="verified.mp3",
        relative_path=f"{project_id}/verified.mp3",
        sha256="a" * 64,
        mime_type="audio/mpeg",
        size_bytes=1024,
        duration_seconds=10.0,
        provider="manual verified import",
        imported_at=NOW,
    )


def _marker(project_id: str, *, end_ms: int = 2500) -> AudioEvidenceMarker:
    return AudioEvidenceMarker(
        id="marker-1",
        project_id=project_id,
        take_id="take-1",
        start_ms=1000,
        end_ms=end_ms,
        category="observation",
        observation="这一范围由人工定位，尚未产生自动听感结论",
        confidence=1,
        created_at=NOW,
        updated_at=NOW,
    )


def test_creating_search_round_is_local_and_does_not_mutate_project() -> None:
    project = _project()
    search_round = create_search_round(
        project,
        budget_policy=SearchBudgetPolicy(
            max_agent_requests=32,
            max_total_tokens=240_000,
        ),
        round_id="round-1",
        created_at=NOW,
    )

    assert search_round.source_snapshot == project.source
    assert search_round.budget_policy.music_generation_authorized is False
    assert project.search_rounds == []
    assert project.runs == []
    assert project.generation_jobs == []


def test_project_cannot_open_two_search_rounds_at_once() -> None:
    project = _project()
    project.search_rounds.append(
        create_search_round(
            project,
            budget_policy=SearchBudgetPolicy(
                max_agent_requests=32,
                max_total_tokens=240_000,
            ),
            round_id="round-1",
            created_at=NOW,
        )
    )

    with pytest.raises(CreativeSearchContractError):
        create_search_round(
            project,
            budget_policy=SearchBudgetPolicy(
                max_agent_requests=32,
                max_total_tokens=240_000,
            ),
        )


def test_manual_verified_take_can_enter_timeline_within_measured_duration() -> None:
    project = _project()
    take = _manual_take(project.id)
    project.takes.append(take)

    assert validate_audio_evidence_candidate(project, _marker(project.id)) == take


def test_audio_evidence_rejects_unknown_take_and_out_of_range_marker() -> None:
    project = _project()
    with pytest.raises(AudioEvidenceContractError):
        validate_audio_evidence_candidate(project, _marker(project.id))

    project.takes.append(_manual_take(project.id))
    with pytest.raises(AudioEvidenceContractError):
        validate_audio_evidence_candidate(project, _marker(project.id, end_ms=10_001))


def test_generated_take_requires_verified_generation_job_lineage() -> None:
    project = _project()
    project.takes.append(
        _manual_take(project.id).model_copy(
            update={"origin": "generated_api", "generation_job_id": "job-1"}
        )
    )

    with pytest.raises(AudioEvidenceContractError):
        validate_audio_evidence_candidate(project, _marker(project.id))


def test_generated_take_with_verified_lineage_can_enter_timeline() -> None:
    project = _project()
    request_sha256 = "b" * 64
    take = _manual_take(project.id).model_copy(
        update={
            "origin": "generated_api",
            "generation_job_id": "job-1",
            "adapter": "eleven_music",
            "model_id": "music_v2",
            "request_sha256": request_sha256,
        }
    )
    project.takes.append(take)
    project.generation_jobs.append(
        GenerationJob(
            id="job-1",
            project_id=project.id,
            run_id=take.run_id,
            source_revision=1,
            vocal_status="undecided",
            duration_ms=10_000,
            request_payload={"prompt": "frozen"},
            payload_sha256=canonical_sha256({"prompt": "frozen"}),
            request_sha256=request_sha256,
            local_idempotency_key_hash="c" * 64,
            quote=GenerationQuote(
                rate_usd_per_minute=0.15,
                pricing_observed_at=NOW,
                pricing_source_url="https://example.invalid/pricing",
                estimated_cost_usd=0.025,
                max_cost_usd=0.03,
                expires_at=NOW,
            ),
            terms_attested=True,
            status="VERIFIED",
            take_id=take.id,
            created_at=NOW,
            authorized_at=NOW,
            submitted_at=NOW,
            completed_at=NOW,
        )
    )

    assert validate_audio_evidence_candidate(project, _marker(project.id)) == take
