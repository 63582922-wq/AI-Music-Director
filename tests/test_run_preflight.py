from datetime import timedelta

import pytest

from app.backend.music_director.deepseek_engine import DeepSeekAgentEngine
from app.backend.music_director.models import (
    CreateProjectRequest,
    RunPreflightConfirmation,
    RunPreflightRequest,
    StartRunRequest,
    UpdateProjectRequest,
)
from app.backend.music_director.repository import JsonProjectRepository
from app.backend.music_director.service import (
    MusicDirectorService,
    RunPreflightConflictError,
)


def source() -> CreateProjectRequest:
    return CreateProjectRequest(
        title="Preflight contract",
        inspiration="从窄带脉冲开始，让空间逐渐打开，但不要预设传统高潮。",
        creation_mode="instrumental_music",
        intent="两分钟器乐作品",
        vocals="instrumental",
        target_duration_seconds=120,
    )


def confirmation(preflight) -> RunPreflightConfirmation:
    return RunPreflightConfirmation(
        preflight_id=preflight.preflight_id,
        source_revision=preflight.source_revision,
        compiled_at=preflight.compiled_at,
        work_order_sha256=preflight.work_order_sha256,
    )


async def unused_runner(agent, prompt):
    raise AssertionError("preflight tests must not call the Agent runner")


def test_preflight_is_zero_side_effect_and_binds_the_created_work_order(tmp_path) -> None:
    repository = JsonProjectRepository(tmp_path / "projects")
    service = MusicDirectorService(
        repository,
        deepseek_engine=DeepSeekAgentEngine(runner=unused_runner),
    )
    project = service.create_project(source())
    project_file = repository.root / f"{project.id}.json"
    before = project_file.read_bytes()

    preflight = service.preview_run(
        project.id,
        RunPreflightRequest(engine="deepseek", max_total_tokens=90_000),
    )

    assert preflight.execution_available is True
    assert preflight.runtime_status == "TEST_RUNNER"
    # New Runs use the three shared-context creative stages.  Each stage keeps
    # bounded structural and transient recovery allowance inside the frozen
    # request budget; this is not the legacy six-agent graph.
    assert preflight.budget_policy.planned_agent_requests == 3
    assert preflight.budget_policy.structural_repair_allowance == 6
    assert preflight.budget_policy.transient_retry_allowance == 9
    assert preflight.budget_policy.max_agent_requests == 18
    assert preflight.budget_policy.max_total_tokens == 90_000
    assert service.get_project(project.id).runs == []
    assert project_file.read_bytes() == before

    queued = service.create_run(
        project.id,
        StartRunRequest(
            engine="deepseek",
            max_total_tokens=90_000,
            preflight=confirmation(preflight),
        ),
    )

    assert queued.work_order_sha256 == preflight.work_order_sha256
    assert queued.work_order == preflight.work_order
    assert queued.task_graph == preflight.task_graph
    assert queued.budget_policy == preflight.budget_policy


def test_preflight_rejects_project_revision_and_budget_drift(tmp_path) -> None:
    service = MusicDirectorService(
        JsonProjectRepository(tmp_path / "projects"),
        deepseek_engine=DeepSeekAgentEngine(runner=unused_runner),
    )
    project = service.create_project(source())
    preflight = service.preview_run(
        project.id,
        RunPreflightRequest(engine="deepseek", max_total_tokens=90_000),
    )

    with pytest.raises(RunPreflightConflictError, match="contract changed"):
        service.create_run(
            project.id,
            StartRunRequest(
                engine="deepseek",
                max_total_tokens=100_000,
                preflight=confirmation(preflight),
            ),
        )

    service.update_project(
        project.id,
        UpdateProjectRequest(
            expected_revision=project.revision,
            source=source().model_copy(update={"intent": "修改后的交付目的"}),
        ),
    )
    with pytest.raises(RunPreflightConflictError, match="project changed"):
        service.create_run(
            project.id,
            StartRunRequest(
                engine="deepseek",
                max_total_tokens=90_000,
                preflight=confirmation(preflight),
            ),
        )
    assert service.get_project(project.id).runs == []


def test_expired_preflight_cannot_create_a_run(tmp_path) -> None:
    service = MusicDirectorService(
        JsonProjectRepository(tmp_path / "projects"),
        deepseek_engine=DeepSeekAgentEngine(runner=unused_runner),
    )
    project = service.create_project(source())
    preflight = service.preview_run(project.id, RunPreflightRequest(engine="deepseek"))
    expired = confirmation(preflight).model_copy(
        update={"compiled_at": preflight.compiled_at - timedelta(minutes=16)}
    )

    with pytest.raises(RunPreflightConflictError, match="expired"):
        service.create_run(
            project.id,
            StartRunRequest(engine="deepseek", preflight=expired),
        )
    assert service.get_project(project.id).runs == []
