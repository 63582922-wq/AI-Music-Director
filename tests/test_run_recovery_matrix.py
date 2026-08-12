from __future__ import annotations

import asyncio
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.backend.music_director import main
from app.backend.music_director.deepseek_engine import DeepSeekAgentEngine
from app.backend.music_director.models import (
    CreateProjectRequest,
    CreateRunRevisionRequest,
    GenerationTake,
    RunError,
    RunRevisionPreflightRequest,
    StartRunRequest,
)
from app.backend.music_director.repository import JsonProjectRepository
from app.backend.music_director.service import (
    InvalidRunStateError,
    MusicDirectorService,
    RunConflictError,
)


NOW = datetime(2026, 8, 2, 8, 0, tzinfo=timezone.utc)


@dataclass(frozen=True)
class RecoveryCase:
    name: str
    status: str
    engine: str
    resume_count: int
    current_stage: str
    category: str
    primary_action: str
    can_resume: bool


def _source(*, title: str = "全局恢复状态机") -> CreateProjectRequest:
    return CreateProjectRequest(
        title=title,
        inspiration="用同一份状态合同决定唯一下一动作，不按项目标题或项目 ID 特判。",
        creation_mode="instrumental_music",
        vocals="instrumental",
        target_duration_seconds=90,
    )


def _lyrics_source() -> CreateProjectRequest:
    return CreateProjectRequest(
        title="歌词质量门通用样本",
        inspiration="用户给出带重复行、段落标签和说明的完整歌词。",
        creation_mode="vocal_song",
        vocals="vocal",
        lyrics_language="中文",
        lyrics_seed="""【主歌一】
甲
乙
丙

【副歌】
丁
戊
丁

【桥段】
己
庚
辛

注：这一行是说明，不应进入演唱歌词。""",
        target_duration_seconds=90,
    )


def _service(root: Path) -> MusicDirectorService:
    async def provider_must_not_run(_agent, _prompt):
        raise AssertionError("recovery matrix tests must not call a real or fake provider")

    return MusicDirectorService(
        JsonProjectRepository(root),
        deepseek_engine=DeepSeekAgentEngine(runner=provider_must_not_run),
    )


def _new_queued_run(
    service: MusicDirectorService,
    *,
    engine: str = "deepseek",
    source: CreateProjectRequest | None = None,
):
    project = service.create_project(source or _source())
    run = service.create_run(project.id, StartRunRequest(engine=engine))
    return project, run


def _force_state(
    service: MusicDirectorService,
    project_id: str,
    run_id: str,
    *,
    status: str,
    current_stage: str,
    resume_count: int = 0,
    error_stage: str | None = None,
    retryable: bool = False,
):
    def mutate(project):
        index = next(i for i, item in enumerate(project.runs) if item.id == run_id)
        current = project.runs[index]
        error = (
            RunError(
                code="LOCAL_PROCESS_RESTARTED" if status == "INTERRUPTED" else "AGENT_STAGE_FAILED",
                stage=error_stage or current_stage,
                message="隔离状态夹具，不代表真实 Provider 结果。",
                retryable=retryable,
            )
            if status in {"FAILED", "INTERRUPTED", "NEEDS_REVIEW"}
            else None
        )
        project.runs[index] = current.model_copy(
            update={
                "status": status,
                "current_stage": current_stage,
                "resume_count": resume_count,
                "error": error,
                "completed_at": None if status in {"QUEUED", "RUNNING"} else NOW,
            }
        )
        project.updated_at = NOW
        return project.runs[index]

    return service.repository.mutate(project_id, mutate)


def _project_bytes(service: MusicDirectorService, project_id: str) -> bytes:
    return (service.repository.root / f"{project_id}.json").read_bytes()


def _read_recovery_without_effects(service: MusicDirectorService, project_id: str, run_id: str):
    before = _project_bytes(service, project_id)
    recovery = service.get_run_recovery(run_id)
    assert _project_bytes(service, project_id) == before
    assert recovery.credential_reads == 0
    assert recovery.repository_writes == 0
    assert recovery.external_requests == 0
    return recovery


@pytest.mark.parametrize(
    "case",
    [
        RecoveryCase("queued", "QUEUED", "deepseek", 0, "queued", "active", "wait", False),
        RecoveryCase("running", "RUNNING", "deepseek", 0, "composer", "active", "wait", False),
        # Explicit continuation is a workflow authorization. It intentionally does not
        # claim that the provider classified the preceding receipt as retryable.
        RecoveryCase("failed-resumable", "FAILED", "deepseek", 0, "composer", "resumable_failure", "resume", True),
        RecoveryCase("interrupted", "INTERRUPTED", "deepseek", 0, "composer", "resumable_failure", "resume", True),
        RecoveryCase("failed-after-four-resumes", "FAILED", "deepseek", 4, "composer", "resumable_failure", "resume", True),
        RecoveryCase("failed-heuristic", "FAILED", "heuristic", 0, "quality_guard", "terminal_failure", "start_new_run", False),
        RecoveryCase("cancelled", "CANCELLED", "deepseek", 0, "cancelled", "cancelled", "start_new_run", False),
        RecoveryCase("review-other", "NEEDS_REVIEW", "deepseek", 0, "critic", "review_required", "start_new_run", False),
    ],
    ids=lambda case: case.name,
)
def test_recovery_projection_is_global_read_only_and_has_one_primary_action(
    tmp_path: Path,
    case: RecoveryCase,
) -> None:
    service = _service(tmp_path / case.name / "projects")
    project, run = _new_queued_run(service, engine=case.engine)
    _force_state(
        service,
        project.id,
        run.id,
        status=case.status,
        current_stage=case.current_stage,
        resume_count=case.resume_count,
        error_stage=case.current_stage,
        retryable=False,
    )

    recovery = _read_recovery_without_effects(service, project.id, run.id)

    assert recovery.status == case.status
    assert recovery.category == case.category
    assert recovery.primary_action == case.primary_action
    assert recovery.can_resume is case.can_resume
    assert recovery.can_create_corrective_revision is False
    assert recovery.quality_review is None


def test_succeeded_projection_auto_selects_then_keeps_generate_and_listen_mutually_exclusive(
    tmp_path: Path,
) -> None:
    service = _service(tmp_path / "projects")
    project, queued = _new_queued_run(service, engine="heuristic")
    completed = asyncio.run(service.execute_run(project.id, queued.id))
    assert completed.status == "SUCCEEDED"

    selected = _read_recovery_without_effects(service, project.id, completed.id)
    assert (selected.category, selected.primary_action) == (
        "ready_to_generate",
        "generate",
    )
    assert selected.can_resume is False
    assert selected.can_create_corrective_revision is True

    def add_take(latest):
        latest.takes.append(
            GenerationTake(
                id="take-recovery-matrix",
                project_id=latest.id,
                run_id=completed.id,
                filename="matrix.wav",
                relative_path=f"{latest.id}/matrix.wav",
                sha256="a" * 64,
                mime_type="audio/wav",
                size_bytes=1024,
                duration_seconds=1,
                provider="isolated matrix fixture",
                imported_at=NOW,
            )
        )
        latest.updated_at = NOW

    service.repository.mutate(project.id, add_take)
    with_take = _read_recovery_without_effects(service, project.id, completed.id)
    assert (with_take.category, with_take.primary_action) == (
        "ready_to_listen",
        "listen",
    )
    assert with_take.can_create_corrective_revision is True


@pytest.mark.parametrize("status", ["FAILED", "INTERRUPTED"])
def test_resume_primary_action_matches_the_backend_resume_gate(
    tmp_path: Path,
    status: str,
) -> None:
    service = _service(tmp_path / status.lower() / "projects")
    project, run = _new_queued_run(service)
    original = _force_state(
        service,
        project.id,
        run.id,
        status=status,
        current_stage="composer",
        error_stage="composer",
        retryable=False,
    )
    recovery = _read_recovery_without_effects(service, project.id, run.id)
    assert recovery.primary_action == "resume"

    resumed = service.resume_run(project.id, run.id)
    persisted = service.get_project(project.id)

    assert resumed.id == original.id
    assert resumed.status == "QUEUED"
    assert resumed.resume_count == 1
    assert len(persisted.runs) == 1
    assert persisted.runs[0].id == original.id
    assert persisted.runs[0].source_snapshot == original.source_snapshot
    assert persisted.runs[0].source_asset_snapshot == original.source_asset_snapshot


@pytest.mark.parametrize(
    ("name", "status", "engine", "resume_count"),
    [
        ("active", "QUEUED", "deepseek", 0),
        ("heuristic", "FAILED", "heuristic", 0),
        ("cancelled", "CANCELLED", "deepseek", 0),
        ("needs-review", "NEEDS_REVIEW", "deepseek", 0),
        ("succeeded", "SUCCEEDED", "deepseek", 0),
    ],
)
def test_non_resumable_states_are_rejected_without_mutating_the_run(
    tmp_path: Path,
    name: str,
    status: str,
    engine: str,
    resume_count: int,
) -> None:
    service = _service(tmp_path / name / "projects")
    project, run = _new_queued_run(service, engine=engine)
    _force_state(
        service,
        project.id,
        run.id,
        status=status,
        current_stage="quality_guard" if status == "NEEDS_REVIEW" else status.lower(),
        resume_count=resume_count,
        error_stage="quality_guard" if status == "NEEDS_REVIEW" else "composer",
    )
    before = _project_bytes(service, project.id)

    with pytest.raises((InvalidRunStateError, RunConflictError)):
        service.resume_run(project.id, run.id)

    assert _project_bytes(service, project.id) == before


def test_v2_resume_after_four_attempts_remains_bounded_by_the_frozen_budget(
    tmp_path: Path,
) -> None:
    service = _service(tmp_path / "bounded-v2-resume" / "projects")
    project, run = _new_queued_run(service)
    _force_state(
        service,
        project.id,
        run.id,
        status="FAILED",
        current_stage="composer",
        resume_count=4,
        error_stage="composer",
    )

    queued = service.resume_run(project.id, run.id)

    assert queued.status == "QUEUED"
    assert queued.resume_count == 5
    assert queued.budget_policy is not None
    assert queued.budget_policy.max_agent_requests <= 128
    assert queued.budget_policy.resume_request_allowance <= 64


def test_failed_quality_guard_is_terminal_and_cannot_resume(
    tmp_path: Path,
) -> None:
    service = _service(tmp_path / "projects")
    project, run = _new_queued_run(service)
    _force_state(
        service,
        project.id,
        run.id,
        status="FAILED",
        current_stage="quality_guard",
        error_stage="quality_guard",
    )

    recovery = _read_recovery_without_effects(service, project.id, run.id)
    assert recovery.category == "terminal_failure"
    assert recovery.primary_action == "start_new_run"
    assert recovery.can_resume is False

    before = _project_bytes(service, project.id)
    with pytest.raises(InvalidRunStateError, match=r"quality[_-]guard"):
        service.resume_run(project.id, run.id)
    assert _project_bytes(service, project.id) == before


def test_schema_v8_revision_hash_remains_resumable_after_section_role_migration(
    tmp_path: Path,
) -> None:
    service = _service(tmp_path / "schema-v8-revision" / "projects")
    project, queued = _new_queued_run(
        service,
        engine="heuristic",
        source=_lyrics_source(),
    )
    parent = asyncio.run(service.execute_run(project.id, queued.id))
    revision = service.create_run_revision(
        project.id,
        parent.id,
        CreateRunRevisionRequest(),
    )
    schema_v8_context = service._build_schema_v8_revision_context(
        parent,
        user_instruction=None,
    )
    schema_v8_sha256 = service._revision_context_sha256(schema_v8_context)
    current_legacy_sha256 = service._revision_context_sha256(
        service._build_legacy_revision_context(
            parent,
            user_instruction=None,
        )
    )
    assert schema_v8_sha256 != current_legacy_sha256

    def persist_interrupted_legacy_child(latest):
        child = next(item for item in latest.runs if item.id == revision.id)
        latest.runs[latest.runs.index(child)] = child.model_copy(
            update={
                "status": "INTERRUPTED",
                "current_stage": "interrupted_by_restart",
                "revision_context_sha256": schema_v8_sha256,
            }
        )

    service.repository.mutate(project.id, persist_interrupted_legacy_child)
    recovery = _read_recovery_without_effects(service, project.id, revision.id)

    assert recovery.category == "resumable_failure"
    assert recovery.primary_action == "resume"
    assert recovery.can_resume is True
    resumed = service.resume_run(project.id, revision.id)
    assert resumed.status == "QUEUED"
    assert resumed.revision_context_sha256 == schema_v8_sha256


def test_search_role_failure_cannot_bypass_parent_round_or_revive_cancellation(
    tmp_path: Path,
) -> None:
    service = _service(tmp_path / "cancelled-search-role" / "projects")
    project, run = _new_queued_run(service)

    def persist_cancelled_round_role_shape(latest):
        current = next(item for item in latest.runs if item.id == run.id)
        latest.runs[latest.runs.index(current)] = current.model_copy(
            update={
                "status": "FAILED",
                "current_stage": "composer",
                "search_round_id": "cancelled-search-round",
                "search_role": "counterfactual",
                "search_instruction": "isolated cancelled parent shape",
                "error": RunError(
                    code="AGENT_STAGE_FAILED",
                    stage="composer",
                    message="parent Search Round is already cancelled",
                    retryable=False,
                ),
            }
        )

    service.repository.mutate(project.id, persist_cancelled_round_role_shape)
    before = _project_bytes(service, project.id)
    recovery = service.get_run_recovery(run.id)

    assert recovery.category == "terminal_failure"
    assert recovery.primary_action == "start_new_run"
    assert recovery.can_resume is False
    with pytest.raises(InvalidRunStateError, match="Search role runs cannot be resumed"):
        service.resume_run(project.id, run.id)
    assert _project_bytes(service, project.id) == before


def test_quality_guard_requires_reproducible_complete_evidence_for_corrective_revision(
    tmp_path: Path,
) -> None:
    service = _service(tmp_path / "projects")
    project, queued = _new_queued_run(
        service,
        engine="heuristic",
        source=_lyrics_source(),
    )
    completed = asyncio.run(service.execute_run(project.id, queued.id))
    assert completed.status == "SUCCEEDED"

    def make_quality_conflict(latest):
        current = next(item for item in latest.runs if item.id == completed.id)
        assert current.outputs.song_plan is not None
        current.outputs.song_plan.sections[0].lyrics.pop()
        current.outputs.song_plan.sections[0].lyrics.append("Agent 新增的一行")
        current.engine = "deepseek"
        current.engine_version = "deepseek-chat-completions-v4"
        current.model = "deepseek-v4-flash"
        current.status = "NEEDS_REVIEW"
        current.current_stage = "quality_guard"
        current.error = RunError(
            code="QUALITY_REVIEW_REQUIRED",
            stage="quality_guard",
            message=(
                "supplied_lyric_line_not_preserved; lyrics_seed_origin_mismatch; "
                "generation_package_lyrics_mismatch_song_plan"
            ),
            retryable=False,
        )
        current.completed_at = NOW
        latest.updated_at = NOW

    service.repository.mutate(project.id, make_quality_conflict)
    recovery = _read_recovery_without_effects(service, project.id, completed.id)

    assert recovery.category == "quality_review"
    assert recovery.primary_action == "create_corrective_revision"
    assert recovery.can_create_corrective_revision is True
    assert recovery.can_resume is False
    assert recovery.quality_review is not None
    assert recovery.quality_review.scope == "lyrics"
    assert recovery.quality_review.missing_user_lyric_lines == ["丙"]
    assert recovery.quality_review.additional_song_plan_lyric_lines == [
        "Agent 新增的一行"
    ]

    before_resume = _project_bytes(service, project.id)
    with pytest.raises(InvalidRunStateError):
        service.resume_run(project.id, completed.id)
    assert _project_bytes(service, project.id) == before_resume

    def remove_required_critic(latest):
        current = next(item for item in latest.runs if item.id == completed.id)
        current.outputs.critique = None
        latest.updated_at = NOW

    service.repository.mutate(project.id, remove_required_critic)
    incomplete = _read_recovery_without_effects(service, project.id, completed.id)
    assert incomplete.category == "quality_review"
    assert incomplete.primary_action == "start_new_run"
    assert incomplete.can_create_corrective_revision is False


def test_failed_cancelled_and_interrupted_runs_cannot_borrow_the_revision_gate(
    tmp_path: Path,
) -> None:
    for status in ("FAILED", "INTERRUPTED", "CANCELLED"):
        service = _service(tmp_path / status.lower() / "projects")
        project, run = _new_queued_run(service)
        _force_state(
            service,
            project.id,
            run.id,
            status=status,
            current_stage="composer",
            error_stage="composer",
        )
        before = _project_bytes(service, project.id)

        with pytest.raises(InvalidRunStateError):
            service.preview_run_revision(
                project.id,
                run.id,
                RunRevisionPreflightRequest(),
            )

        assert _project_bytes(service, project.id) == before


def test_recovery_get_endpoint_is_http_200_and_does_not_write_the_project(
    tmp_path: Path,
) -> None:
    service = _service(tmp_path / "projects")
    project, queued = _new_queued_run(service, engine="heuristic")
    completed = asyncio.run(service.execute_run(project.id, queued.id))
    assert completed.status == "SUCCEEDED"
    before = _project_bytes(service, project.id)
    original_service = main.service
    main.service = service
    try:
        with TestClient(main.app) as client:
            response = client.get(f"/api/runs/{completed.id}/recovery")
    finally:
        main.service = original_service

    assert response.status_code == 200
    payload = response.json()
    assert payload["run_id"] == completed.id
    assert payload["category"] == "ready_to_generate"
    assert payload["primary_action"] == "generate"
    assert payload["credential_reads"] == 0
    assert payload["repository_writes"] == 0
    assert payload["external_requests"] == 0
    assert _project_bytes(service, project.id) == before
