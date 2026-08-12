import asyncio
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.backend.music_director import main
from app.backend.music_director.deepseek_engine import DeepSeekAgentEngine
from app.backend.music_director.models import (
    CreateProjectRequest,
    CreateRunRevisionRequest,
    RunError,
    RunRevisionPreflightRequest,
    StartRunRequest,
)
from app.backend.music_director.repository import JsonProjectRepository
from app.backend.music_director.service import InvalidRunStateError, MusicDirectorService


LYRICS = """【主歌】
甲在清晨留下旧信
乙把回声收进行囊
丙沿河岸等一盏灯

【副歌】
丁说远方仍有微光
戊让名字穿过风浪
丁说远方仍有微光

【桥段】
己在夜里认出方向
庚把沉默写成乐章
辛等天亮回到身旁"""


def _source(title: str) -> CreateProjectRequest:
    return CreateProjectRequest(
        title=title,
        inspiration="用户完整歌词需要被保留，同时允许编曲层面的原创判断",
        creation_mode="vocal_song",
        intent="完成一首可交接的原创歌曲",
        vocals="vocal",
        lyrics_language="中文",
        lyrics_seed=LYRICS,
        lyrics_fidelity="preserve_exact",
        target_duration_seconds=90,
    )


def _service(root: Path) -> MusicDirectorService:
    async def no_agent_call(_agent, _prompt):
        raise AssertionError("read-only review and local gates must not call DeepSeek")

    return MusicDirectorService(
        JsonProjectRepository(root),
        deepseek_engine=DeepSeekAgentEngine(runner=no_agent_call),
    )


def _quality_blocked_project(
    root: Path,
    *,
    title: str,
) -> tuple[MusicDirectorService, str, str]:
    service = _service(root)
    project = service.create_project(_source(title))
    queued = service.create_run(project.id, StartRunRequest(engine="heuristic"))
    parent = asyncio.run(service.execute_run(project.id, queued.id))
    assert parent.status == "SUCCEEDED"

    def introduce_conflict(latest):
        current = next(run for run in latest.runs if run.id == parent.id)
        outputs = current.outputs.model_copy(deep=True)
        song_plan = outputs.song_plan
        assert song_plan is not None
        sections = [section.model_copy(deep=True) for section in song_plan.sections]
        assert sections[0].lyrics.pop() == "丙沿河岸等一盏灯"
        sections[0].lyrics.append("模型写下额外一行")
        sections[1].lyrics.append("丁说远方仍有微光")
        outputs.song_plan = song_plan.model_copy(update={"sections": sections})
        blocked = current.model_copy(
            update={
                "status": "NEEDS_REVIEW",
                "current_stage": "quality_guard",
                "error": RunError(
                    code="QUALITY_REVIEW_REQUIRED",
                    stage="quality_guard",
                    message="persisted deterministic quality conflict",
                    retryable=False,
                ),
                "outputs": outputs,
            }
        )
        latest.runs[latest.runs.index(current)] = blocked

    service.repository.mutate(project.id, introduce_conflict)
    return service, project.id, parent.id


def test_quality_review_reports_occurrence_aware_lyric_conflict_without_writes(
    tmp_path: Path,
) -> None:
    root = tmp_path / "first-project"
    service, project_id, run_id = _quality_blocked_project(
        root,
        title="归航信号",
    )
    project_path = root / f"{project_id}.json"
    before_bytes = project_path.read_bytes()
    before_project = service.get_project(project_id)

    report = service.get_run_quality_review(run_id)
    recovery = service.get_run_recovery(run_id)

    assert report.scope == "lyrics"
    assert report.user_lyric_line_count == 9
    assert report.song_plan_lyric_line_count == 10
    assert report.generation_package_lyric_line_count == 9
    assert report.missing_user_lyric_lines == ["丙沿河岸等一盏灯"]
    assert report.additional_song_plan_lyric_lines == [
        "模型写下额外一行",
        "丁说远方仍有微光",
    ]
    assert "supplied_lyric_line_not_preserved" in report.issue_codes
    assert "lyrics_seed_origin_mismatch" in report.issue_codes
    assert "generation_package_lyrics_mismatch_song_plan" in report.issue_codes
    assert report.song_plan_lyrics_origin == "user_provided"
    assert report.expected_origin == "mixed"
    assert report.package_matches_user_lyrics is True
    assert report.package_matches_song_plan is False
    assert "额外 Song Plan 歌词行次" in report.summary
    assert "可按结构需要保留、改写或删除" in report.recommended_instruction
    assert report.credential_reads == 0
    assert report.repository_writes == 0
    assert report.external_requests == 0
    assert recovery.category == "quality_review"
    assert recovery.primary_action == "create_corrective_revision"
    assert recovery.can_resume is False
    assert recovery.can_create_corrective_revision is True
    assert recovery.quality_review == report
    assert project_path.read_bytes() == before_bytes
    assert service.get_project(project_id) == before_project


def test_quality_review_api_is_global_and_rejects_non_applicable_runs(
    tmp_path: Path,
) -> None:
    service, project_id, run_id = _quality_blocked_project(
        tmp_path / "api-project",
        title="潮汐回声",
    )
    other = service.create_project(_source("另一条河流"))
    other_queued = service.create_run(other.id, StartRunRequest(engine="heuristic"))
    other_run = asyncio.run(service.execute_run(other.id, other_queued.id))
    original_service = main.service
    main.service = service
    try:
        with TestClient(main.app) as client:
            response = client.get(f"/api/runs/{run_id}/quality-review")
            assert response.status_code == 200
            assert response.json()["project_id"] == project_id
            recovery = client.get(f"/api/runs/{run_id}/recovery")
            assert recovery.status_code == 200
            assert recovery.json()["quality_review"]["scope"] == "lyrics"
            non_applicable = client.get(
                f"/api/runs/{other_run.id}/quality-review"
            )
            assert non_applicable.status_code == 409
            assert "NEEDS_REVIEW" in non_applicable.json()["detail"]
    finally:
        main.service = original_service


def test_general_quality_failure_does_not_invent_a_lyric_rewrite_task(
    tmp_path: Path,
) -> None:
    service = _service(tmp_path / "general-quality-project")
    project = service.create_project(_source("雾港来信"))
    queued = service.create_run(project.id, StartRunRequest(engine="heuristic"))
    parent = asyncio.run(service.execute_run(project.id, queued.id))

    def introduce_provider_reference(latest):
        current = next(run for run in latest.runs if run.id == parent.id)
        outputs = current.outputs.model_copy(deep=True)
        package = outputs.generation_package
        assert package is not None
        outputs.generation_package = package.model_copy(
            update={"prompt_zh": "参考《镜海》的配乐风格，写成克制的原创歌曲"}
        )
        blocked = current.model_copy(
            update={
                "status": "NEEDS_REVIEW",
                "current_stage": "quality_guard",
                "error": RunError(
                    code="QUALITY_REVIEW_REQUIRED",
                    stage="quality_guard",
                    message="named_existing_work_reference_instruction",
                    retryable=False,
                ),
                "outputs": outputs,
            }
        )
        latest.runs[latest.runs.index(current)] = blocked

    service.repository.mutate(project.id, introduce_provider_reference)
    report = service.get_run_quality_review(parent.id)
    recovery = service.get_run_recovery(parent.id)

    assert report.scope == "general"
    assert report.issue_codes == ["named_existing_work_reference_instruction"]
    assert "不属于用户歌词保真冲突" in report.summary
    assert "不要把非歌词问题转换成歌词改写任务" in report.recommended_instruction
    assert "lyrics_origin" not in report.recommended_instruction
    assert recovery.category == "quality_review"
    assert recovery.primary_action == "create_corrective_revision"
    assert recovery.can_create_corrective_revision is True
    assert recovery.quality_review == report


def test_quality_guard_parent_creates_append_only_corrective_revision_and_binds_failures(
    tmp_path: Path,
) -> None:
    service, project_id, parent_id = _quality_blocked_project(
        tmp_path / "second-project",
        title="河岸留声",
    )
    parent_before = service.get_run(parent_id)
    preview = service.preview_run_revision(
        project_id,
        parent_id,
        RunRevisionPreflightRequest(),
    )
    assert any(
        "Deterministic quality failures" in item
        for item in preview.work_order.unresolved_questions
    )

    revision = service.create_run_revision(
        project_id,
        parent_id,
        CreateRunRevisionRequest(),
    )
    restored = service.get_project(project_id)
    restored_parent = next(run for run in restored.runs if run.id == parent_id)
    assert len(restored.runs) == 2
    assert restored.runs[0] == parent_before
    assert restored_parent == parent_before
    assert revision.id != parent_id
    assert revision.parent_run_id == parent_id
    assert revision.status == "QUEUED"
    assert "supplied_lyric_line_not_preserved" in revision.revision_unresolved_items
    source, _, failures = service._validate_revision_parent(restored, restored_parent)
    assert source == parent_before.source_snapshot
    context = service._build_revision_context(
        restored_parent,
        user_instruction=None,
        deterministic_quality_failures=failures,
    )
    assert context["context_version"] == "critic-revision-context-v2"
    assert context["parent_status"] == "NEEDS_REVIEW"
    assert context["deterministic_quality_failures"] == list(failures)
    assert revision.revision_context_sha256 == service._revision_context_sha256(context)

    def invalidate_parent(latest):
        current = next(run for run in latest.runs if run.id == parent_id)
        latest.runs[latest.runs.index(current)] = current.model_copy(
            update={"status": "FAILED"}
        )

    service.repository.mutate(project_id, invalidate_parent)
    failed_revision = asyncio.run(service.execute_run(project_id, revision.id))
    assert failed_revision.status == "FAILED"
    assert failed_revision.error is not None
    assert "SUCCEEDED parent" in failed_revision.error.message
    assert service.get_run(parent_id).status == "FAILED"
    assert len(service.get_project(project_id).runs) == 2


def test_quality_stage_without_legacy_error_still_uses_the_same_safe_parent_gate(
    tmp_path: Path,
) -> None:
    service, project_id, parent_id = _quality_blocked_project(
        tmp_path / "stage-only-quality",
        title="旧版质量阶段兼容样本",
    )

    def remove_legacy_error(latest):
        current = next(run for run in latest.runs if run.id == parent_id)
        latest.runs[latest.runs.index(current)] = current.model_copy(
            update={"error": None}
        )

    service.repository.mutate(project_id, remove_legacy_error)
    recovery = service.get_run_recovery(parent_id)
    preview = service.preview_run_revision(
        project_id,
        parent_id,
        RunRevisionPreflightRequest(),
    )

    assert recovery.category == "quality_review"
    assert recovery.primary_action == "create_corrective_revision"
    assert recovery.can_create_corrective_revision is True
    assert preview.parent_run_id == parent_id


def test_quality_parent_with_active_corrective_child_projects_wait_and_child_link(
    tmp_path: Path,
) -> None:
    service, project_id, parent_id = _quality_blocked_project(
        tmp_path / "active-child",
        title="活动纠偏版本样本",
    )
    child = service.create_run_revision(
        project_id,
        parent_id,
        CreateRunRevisionRequest(),
    )
    project_path = service.repository.root / f"{project_id}.json"
    before = project_path.read_bytes()

    recovery = service.get_run_recovery(parent_id)

    assert recovery.category == "quality_review"
    assert recovery.primary_action == "wait"
    assert recovery.active_child_run_id == child.id
    assert recovery.can_create_corrective_revision is False
    assert "不要重复创建" in recovery.summary
    assert project_path.read_bytes() == before


@pytest.mark.parametrize("status", ["FAILED", "INTERRUPTED", "CANCELLED"])
def test_terminal_parent_statuses_cannot_enter_corrective_revision(
    tmp_path: Path,
    status: str,
) -> None:
    service = _service(tmp_path / status.lower())
    project = service.create_project(_source(f"状态门禁 {status}"))
    queued = service.create_run(project.id, StartRunRequest(engine="heuristic"))
    parent = asyncio.run(service.execute_run(project.id, queued.id))

    def set_status(latest):
        current = next(run for run in latest.runs if run.id == parent.id)
        latest.runs[latest.runs.index(current)] = current.model_copy(
            update={"status": status}
        )

    service.repository.mutate(project.id, set_status)
    with pytest.raises(InvalidRunStateError, match="SUCCEEDED parent"):
        service.preview_run_revision(
            project.id,
            parent.id,
            RunRevisionPreflightRequest(),
        )
    with pytest.raises(InvalidRunStateError, match="SUCCEEDED parent"):
        service.create_run_revision(
            project.id,
            parent.id,
            CreateRunRevisionRequest(),
        )
