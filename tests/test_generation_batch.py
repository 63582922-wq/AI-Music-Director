from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.backend.music_director import main
from app.backend.music_director.models import (
    ConfirmGenerationBatchRequest,
    CreateProjectRequest,
    GenerationBatch,
    GenerationBatchPreviewRequest,
    GenerationJob,
    GenerationTake,
    SelectGenerationBatchTakeRequest,
    SelectRunRequest,
    StartRunRequest,
)
from app.backend.music_director.repository import JsonProjectRepository
from app.backend.music_director.service import (
    GenerationJobConflictError,
    GenerationPreflightError,
    MusicDirectorService,
)


def _selected_vocal_project(
    tmp_path: Path,
) -> tuple[MusicDirectorService, str, str]:
    service = MusicDirectorService(JsonProjectRepository(tmp_path / "projects"))
    project = service.create_project(
        CreateProjectRequest(
            title="多模型批次离线测试",
            inspiration="克制的中文主歌进入有释放感的副歌",
            creation_mode="vocal_song",
            intent="创作一首原创中文人声作品",
            style_tags=["流行", "抒情"],
            vocals="vocal",
            lyrics_language="中文",
            target_duration_seconds=90,
        )
    )
    run = service.create_run(project.id, StartRunRequest(engine="heuristic"))
    completed = asyncio.run(service.execute_run(project.id, run.id))
    assert completed.status == "SUCCEEDED"
    service.select_run(project.id, SelectRunRequest(run_id=run.id))
    return service, project.id, run.id


def _selected_instrumental_project(
    tmp_path: Path,
) -> tuple[MusicDirectorService, str, str]:
    service = MusicDirectorService(JsonProjectRepository(tmp_path / "instrumental-projects"))
    project = service.create_project(
        CreateProjectRequest(
            title="五模型纯器乐离线测试",
            inspiration="宏大但克制的原创科幻配乐",
            creation_mode="screen_score",
            intent="原创电影配乐",
            vocals="instrumental",
            target_duration_seconds=120,
        )
    )
    run = service.create_run(project.id, StartRunRequest(engine="heuristic"))
    completed = asyncio.run(service.execute_run(project.id, run.id))
    assert completed.status == "SUCCEEDED"
    service.select_run(project.id, SelectRunRequest(run_id=run.id))
    return service, project.id, run.id


def _set_routes(
    service: MusicDirectorService,
    monkeypatch: pytest.MonkeyPatch,
    *,
    eleven: bool,
    minimax: bool,
    mureka: bool = False,
    stable: bool = False,
    suno: bool = False,
) -> None:
    for adapter, ready in (
        (service.eleven_music_adapter, eleven),
        (service.minimax_music_adapter, minimax),
        (service.mureka_music_adapter, mureka),
        (service.stable_audio_adapter, stable),
        (service.sunoapi_adapter, suno),
    ):
        monkeypatch.setattr(adapter, "credentials_available", lambda value=ready: value)


def _authorized_two_route_batch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[MusicDirectorService, str, str, GenerationBatch, list[GenerationJob]]:
    service, project_id, run_id = _selected_vocal_project(tmp_path)
    _set_routes(service, monkeypatch, eleven=True, minimax=True)
    project = service.get_project(project_id)
    preview = service.preview_generation_batch(
        project_id,
        GenerationBatchPreviewRequest(
            run_id=run_id,
            mode="compare_all_compatible",
        ),
    )
    batch, jobs = service.create_generation_batch(
        project_id,
        ConfirmGenerationBatchRequest(
            run_id=run_id,
            mode="compare_all_compatible",
            rights_attested=True,
            authorize=True,
            expected_creative_contract_sha256=(
                project.runs[-1].creative_contract_sha256
            ),
            expected_batch_preview_sha256=preview.batch_preview_sha256,
        ),
    )
    return service, project_id, run_id, batch, jobs


def _set_job_status(
    service: MusicDirectorService,
    project_id: str,
    job_id: str,
    status: str,
):
    def update(project):
        job = next(item for item in project.generation_jobs if item.id == job_id)
        replacement = job.model_copy(
            update={
                "status": status,
                "error": None,
                "completed_at": datetime.now(timezone.utc),
            }
        )
        service._replace_generation_job(project, replacement)
        return replacement

    return service.repository.mutate(project_id, update)


def test_compare_all_preview_is_zero_write_and_excludes_incompatible_stable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service, project_id, run_id = _selected_vocal_project(tmp_path)
    _set_routes(service, monkeypatch, eleven=True, minimax=True, stable=True)
    before = service.get_project(project_id)

    preview = service.preview_generation_batch(
        project_id,
        GenerationBatchPreviewRequest(
            run_id=run_id,
            mode="compare_all_compatible",
            expected_creative_contract_sha256=(
                before.runs[-1].creative_contract_sha256
            ),
        ),
    )

    assert [route.adapter for route in preview.routes] == [
        "eleven_music",
        "minimax_music",
    ]
    assert preview.total_generation_requests == 2
    assert preview.total_paid_outputs == 2
    assert preview.external_requests == 0
    assert preview.repository_writes == 0
    assert any(
        item.adapter == "stable_audio"
        and item.projection_status == "INCOMPATIBLE"
        for item in preview.excluded_routes
    )
    after = service.get_project(project_id)
    assert after.generation_jobs == []
    assert after.generation_batches == []


def test_previewing_a_viewed_version_never_changes_primary_selection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service, project_id, primary_run_id = _selected_vocal_project(tmp_path)
    _set_routes(service, monkeypatch, eleven=True, minimax=True)
    child = service.create_run(project_id, StartRunRequest(engine="heuristic"))
    viewed = asyncio.run(service.execute_run(project_id, child.id))
    assert viewed.status == "SUCCEEDED"
    service.select_run(project_id, SelectRunRequest(run_id=primary_run_id))
    before = service.get_project(project_id)
    assert before.selected_run_id == primary_run_id

    preview = service.preview_generation_batch(
        project_id,
        GenerationBatchPreviewRequest(
            run_id=viewed.id,
            mode="agent_recommended",
            expected_creative_contract_sha256=viewed.creative_contract_sha256,
        ),
    )

    assert preview.run_id == viewed.id
    assert preview.external_requests == 0
    assert preview.repository_writes == 0
    after = service.get_project(project_id)
    assert after.selected_run_id == primary_run_id
    assert after.generation_jobs == []
    assert after.generation_batches == []


def test_compare_all_instrumental_uses_five_tasks_and_seven_real_outputs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service, project_id, run_id = _selected_instrumental_project(tmp_path)
    _set_routes(
        service,
        monkeypatch,
        eleven=True,
        minimax=True,
        mureka=True,
        stable=True,
        suno=True,
    )

    preview = service.preview_generation_batch(
        project_id,
        GenerationBatchPreviewRequest(
            run_id=run_id,
            mode="compare_all_compatible",
        ),
    )

    assert [route.adapter for route in preview.routes] == [
        "eleven_music",
        "minimax_music",
        "mureka_music",
        "stable_audio",
        "sunoapi_org",
    ]
    assert [route.max_paid_outputs for route in preview.routes] == [1, 1, 2, 1, 2]
    assert preview.total_generation_requests == 5
    assert preview.total_paid_outputs == 7
    assert preview.excluded_routes == []


def test_selected_providers_preview_and_confirmation_bind_only_the_chosen_routes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service, project_id, run_id = _selected_instrumental_project(tmp_path)
    _set_routes(
        service,
        monkeypatch,
        eleven=True,
        minimax=True,
        mureka=True,
        stable=True,
        suno=True,
    )
    project = service.get_project(project_id)
    chosen = ["mureka_music", "eleven_music"]
    preview = service.preview_generation_batch(
        project_id,
        GenerationBatchPreviewRequest(
            run_id=run_id,
            mode="selected_providers",
            requested_adapters=chosen,
            expected_creative_contract_sha256=project.runs[-1].creative_contract_sha256,
        ),
    )

    assert [route.adapter for route in preview.routes] == chosen
    assert preview.requested_adapters == chosen
    assert preview.total_generation_requests == 2
    assert preview.total_paid_outputs == 3
    assert preview.external_requests == 0
    assert preview.repository_writes == 0
    assert service.get_project(project_id).generation_jobs == []

    batch, jobs = service.create_generation_batch(
        project_id,
        ConfirmGenerationBatchRequest(
            run_id=run_id,
            mode="selected_providers",
            requested_adapters=chosen,
            rights_attested=True,
            authorize=True,
            expected_creative_contract_sha256=project.runs[-1].creative_contract_sha256,
            expected_batch_preview_sha256=preview.batch_preview_sha256,
        ),
    )

    assert batch.requested_adapters == chosen
    assert [job.adapter for job in jobs] == chosen
    assert batch.total_generation_requests == 2
    assert batch.total_paid_outputs == 3


def test_selected_providers_rejects_any_incompatible_choice_before_job_write(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service, project_id, run_id = _selected_vocal_project(tmp_path)
    _set_routes(service, monkeypatch, eleven=True, minimax=True, stable=True)

    with pytest.raises(GenerationPreflightError) as caught:
        service.preview_generation_batch(
            project_id,
            GenerationBatchPreviewRequest(
                run_id=run_id,
                mode="selected_providers",
                requested_adapters=["eleven_music", "stable_audio"],
            ),
        )

    assert caught.value.code == "SELECTED_GENERATION_ROUTE_INCOMPATIBLE"
    persisted = service.get_project(project_id)
    assert persisted.generation_jobs == []
    assert persisted.generation_batches == []


def test_selected_incompatible_provider_is_blocked_before_job_write(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service, project_id, run_id = _selected_vocal_project(tmp_path)
    _set_routes(service, monkeypatch, eleven=True, minimax=False, stable=True)

    with pytest.raises(GenerationPreflightError) as caught:
        service.preview_generation_batch(
            project_id,
            GenerationBatchPreviewRequest(
                run_id=run_id,
                mode="selected_provider",
                requested_adapter="stable_audio",
            ),
        )

    assert caught.value.code == "SELECTED_GENERATION_ROUTE_INCOMPATIBLE"
    persisted = service.get_project(project_id)
    assert persisted.generation_jobs == []
    assert persisted.generation_batches == []


def test_batch_confirmation_is_idempotent_and_does_not_call_providers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service, project_id, run_id = _selected_vocal_project(tmp_path)
    _set_routes(service, monkeypatch, eleven=True, minimax=True)
    project = service.get_project(project_id)
    contract_sha = project.runs[-1].creative_contract_sha256
    preview = service.preview_generation_batch(
        project_id,
        GenerationBatchPreviewRequest(
            run_id=run_id,
            mode="compare_all_compatible",
            expected_creative_contract_sha256=contract_sha,
        ),
    )
    request = ConfirmGenerationBatchRequest(
        run_id=run_id,
        mode="compare_all_compatible",
        rights_attested=True,
        authorize=True,
        expected_creative_contract_sha256=contract_sha,
        expected_batch_preview_sha256=preview.batch_preview_sha256,
    )

    first, first_jobs = service.create_generation_batch(project_id, request)
    second, second_jobs = service.create_generation_batch(project_id, request)

    assert first.id == second.id
    assert [job.id for job in first_jobs] == [job.id for job in second_jobs]
    assert first.total_generation_requests == 2
    assert first.total_paid_outputs == 2
    persisted = service.get_project(project_id)
    assert len(persisted.generation_batches) == 1
    assert len(persisted.generation_jobs) == 2
    assert all(job.status == "AWAITING_AUTHORIZATION" for job in persisted.generation_jobs)


def test_batch_executor_claims_routes_sequentially_and_resume_is_idempotent(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service, project_id, _, batch, jobs = _authorized_two_route_batch(
        tmp_path,
        monkeypatch,
    )
    execution_order: list[str] = []

    async def deterministic_execution(job_id: str):
        current = service.get_generation_job(job_id)
        assert current.status == "SUBMITTING"
        assert [
            job.id
            for project in service.repository.list()
            for job in project.generation_jobs
            if job.status == "SUBMITTING"
        ] == [job_id]
        execution_order.append(job_id)
        return _set_job_status(service, project_id, job_id, "VERIFIED")

    monkeypatch.setattr(service, "execute_generation_job", deterministic_execution)
    finished = asyncio.run(service.execute_generation_batch(project_id, batch.id))

    assert finished.status == "COMPLETED"
    assert execution_order == [job.id for job in jobs]
    assert all(
        job.status == "VERIFIED"
        for job in service.get_project(project_id).generation_jobs
    )

    repeated = asyncio.run(service.execute_generation_batch(project_id, batch.id))
    assert repeated.status == "COMPLETED"
    assert execution_order == [job.id for job in jobs]


def test_batch_executor_preserves_completed_job_and_only_runs_remaining_route(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service, project_id, _, batch, jobs = _authorized_two_route_batch(
        tmp_path,
        monkeypatch,
    )
    _set_job_status(service, project_id, jobs[0].id, "VERIFIED")
    execution_order: list[str] = []

    async def deterministic_execution(job_id: str):
        execution_order.append(job_id)
        return _set_job_status(service, project_id, job_id, "VERIFIED")

    monkeypatch.setattr(service, "execute_generation_job", deterministic_execution)
    finished = asyncio.run(service.execute_generation_batch(project_id, batch.id))

    assert finished.status == "COMPLETED"
    assert execution_order == [jobs[1].id]


def test_batch_executor_stops_before_later_paid_route_on_unknown_submission(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service, project_id, _, batch, jobs = _authorized_two_route_batch(
        tmp_path,
        monkeypatch,
    )
    execution_order: list[str] = []

    async def ambiguous_first_execution(job_id: str):
        execution_order.append(job_id)
        return _set_job_status(service, project_id, job_id, "UNKNOWN_SUBMISSION")

    monkeypatch.setattr(service, "execute_generation_job", ambiguous_first_execution)
    stopped = asyncio.run(service.execute_generation_batch(project_id, batch.id))
    persisted = service.get_project(project_id)

    assert stopped.status == "PARTIAL"
    assert execution_order == [jobs[0].id]
    assert [job.status for job in persisted.generation_jobs] == [
        "UNKNOWN_SUBMISSION",
        "AWAITING_AUTHORIZATION",
    ]


def test_batch_claim_uses_frozen_authorization_time_not_worker_start_time(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service, project_id, _, batch, jobs = _authorized_two_route_batch(
        tmp_path,
        monkeypatch,
    )

    def shorten_quote(project):
        job = next(item for item in project.generation_jobs if item.id == jobs[0].id)
        quote = job.quote.model_copy(
            update={"expires_at": batch.created_at + timedelta(microseconds=1)}
        )
        replacement = job.model_copy(update={"quote": quote})
        service._replace_generation_job(project, replacement)
        return replacement

    expired_for_new_authorization = service.repository.mutate(
        project_id,
        shorten_quote,
    )
    request = service._generation_execution_request(expired_for_new_authorization)
    with pytest.raises(GenerationJobConflictError, match="quote expired"):
        service.claim_generation_job(expired_for_new_authorization.id, request)

    claimed, claimed_now = service.claim_generation_batch_job(
        project_id,
        batch.id,
        expired_for_new_authorization.id,
    )
    assert claimed_now is True
    assert claimed.status == "SUBMITTING"
    assert claimed.authorized_at == batch.created_at


def test_batch_confirm_endpoint_schedules_one_sequential_worker_instead_of_409(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original_service = main.service
    service, project_id, run_id = _selected_vocal_project(tmp_path)
    main.service = service
    _set_routes(service, monkeypatch, eleven=True, minimax=True)
    project = service.get_project(project_id)
    preview = service.preview_generation_batch(
        project_id,
        GenerationBatchPreviewRequest(
            run_id=run_id,
            mode="compare_all_compatible",
        ),
    )
    execution_order: list[str] = []

    async def deterministic_execution(job_id: str):
        execution_order.append(job_id)
        return _set_job_status(service, project_id, job_id, "VERIFIED")

    monkeypatch.setattr(service, "execute_generation_job", deterministic_execution)
    try:
        with TestClient(main.app) as client:
            response = client.post(
                f"/api/projects/{project_id}/generation/batch/confirm",
                json={
                    "run_id": run_id,
                    "mode": "compare_all_compatible",
                    "requested_adapter": None,
                    "rights_attested": True,
                    "authorize": True,
                    "expected_creative_contract_sha256": (
                        project.runs[-1].creative_contract_sha256
                    ),
                    "expected_batch_preview_sha256": preview.batch_preview_sha256,
                },
            )
            assert response.status_code == 202
            batch_id = response.json()["id"]
            for _ in range(100):
                latest = service.get_project(project_id)
                batch = next(
                    item for item in latest.generation_batches if item.id == batch_id
                )
                if batch.status == "COMPLETED":
                    break
                import time

                time.sleep(0.01)
            else:
                raise AssertionError("generation batch worker did not complete")

        assert len(execution_order) == 2
        assert execution_order == service.get_project(project_id).generation_batches[0].job_ids
    finally:
        main.service = original_service


def test_paused_batch_keeps_pending_jobs_and_can_reenter_running_state(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service, project_id, _, batch, jobs = _authorized_two_route_batch(
        tmp_path,
        monkeypatch,
    )
    paused = service.pause_generation_batch(
        project_id,
        batch.id,
        code="PROVIDER_CONNECTION_UNAVAILABLE",
        message="剩余服务暂时不可用；尚未提交的任务已经保留。",
    )
    assert paused.status == "PAUSED"
    assert paused.pause_code == "PROVIDER_CONNECTION_UNAVAILABLE"
    assert all(
        service.get_generation_job(job.id).status == "AWAITING_AUTHORIZATION"
        for job in jobs
    )

    refreshed = service.refresh_generation_batch_status(project_id, batch.id)
    assert refreshed.status == "PAUSED"
    validated = service.validate_generation_batch_resume(
        project_id,
        batch.id,
        expected_batch_preview_sha256=batch.batch_preview_sha256,
    )
    assert validated.id == batch.id
    running, should_start = service.start_generation_batch_execution(
        project_id,
        batch.id,
    )
    assert should_start is True
    assert running.status == "RUNNING"
    assert running.pause_code is None
    assert running.pause_message is None


def test_startup_recovery_turns_orphaned_running_batch_into_resumable_pause(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service, project_id, _, batch, jobs = _authorized_two_route_batch(
        tmp_path,
        monkeypatch,
    )
    running, should_start = service.start_generation_batch_execution(
        project_id,
        batch.id,
    )
    assert should_start is True
    assert running.status == "RUNNING"

    restarted = MusicDirectorService(service.repository)
    recovered_count = restarted.recover_interrupted_runs()
    recovered = restarted.get_project(project_id)
    recovered_batch = next(
        item for item in recovered.generation_batches if item.id == batch.id
    )

    assert recovered_count == 1
    assert recovered_batch.status == "PAUSED"
    assert recovered_batch.pause_code == "LOCAL_PROCESS_RESTARTED"
    assert all(
        restarted.get_generation_job(job.id).status == "AWAITING_AUTHORIZATION"
        for job in jobs
    )


def test_batch_winner_must_be_a_real_take_from_that_batch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service, project_id, run_id = _selected_vocal_project(tmp_path)
    _set_routes(service, monkeypatch, eleven=True, minimax=True)
    project = service.get_project(project_id)
    contract_sha = project.runs[-1].creative_contract_sha256
    preview = service.preview_generation_batch(
        project_id,
        GenerationBatchPreviewRequest(run_id=run_id, mode="compare_all_compatible"),
    )
    batch, jobs = service.create_generation_batch(
        project_id,
        ConfirmGenerationBatchRequest(
            run_id=run_id,
            mode="compare_all_compatible",
            rights_attested=True,
            authorize=True,
            expected_creative_contract_sha256=contract_sha,
            expected_batch_preview_sha256=preview.batch_preview_sha256,
        ),
    )

    take_ids: list[str] = []
    now = datetime.now(timezone.utc)

    def attach_takes(latest):
        for index, job in enumerate(latest.generation_jobs):
            take_id = f"batch-take-{index}"
            take_ids.append(take_id)
            job.status = "VERIFIED"
            job.take_id = take_id
            latest.takes.append(
                GenerationTake(
                    id=take_id,
                    project_id=latest.id,
                    run_id=run_id,
                    filename=f"take-{index}.mp3",
                    relative_path=f"{latest.id}/{take_id}.mp3",
                    sha256=str(index + 1) * 64,
                    mime_type="audio/mpeg",
                    size_bytes=100,
                    duration_seconds=90,
                    provider=job.provider,
                    origin="generated_api",
                    generation_job_id=job.id,
                    adapter=job.adapter,
                    model_id=job.model_id,
                    output_format=job.output_format,
                    request_sha256=job.request_sha256,
                    imported_at=now,
                )
            )
        return latest

    service.repository.mutate(project_id, attach_takes)
    selected = service.select_generation_batch_take(
        project_id,
        batch.id,
        SelectGenerationBatchTakeRequest(
            take_id=take_ids[1],
            reason="这一版的副歌更有释放感",
        ),
    )
    assert selected.selected_take_id == take_ids[1]
    assert selected.selection_reason == "这一版的副歌更有释放感"

    with pytest.raises(GenerationJobConflictError, match="不属于这个多模型生成批次"):
        service.select_generation_batch_take(
            project_id,
            batch.id,
            SelectGenerationBatchTakeRequest(
                take_id="another-project-take",
                reason="不应该被接受",
            ),
        )
