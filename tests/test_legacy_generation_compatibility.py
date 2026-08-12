from __future__ import annotations

import asyncio
import re
from pathlib import Path

import pytest
from pydantic import ValidationError

from app.backend.music_director.models import (
    AutonomousGenerationPreviewRequest,
    ConfirmGenerationBatchRequest,
    CreateProjectRequest,
    GenerationBatchPreviewRequest,
    SelectRunRequest,
    StartRunRequest,
)
from app.backend.music_director.repository import JsonProjectRepository
from app.backend.music_director.service import (
    GenerationJobConflictError,
    MusicDirectorService,
)


def _completed_vocal_project(
    tmp_path: Path,
) -> tuple[MusicDirectorService, str, str]:
    service = MusicDirectorService(JsonProjectRepository(tmp_path / "projects"))
    project = service.create_project(
        CreateProjectRequest(
            title="旧方案生成兼容测试",
            inspiration="克制的中文主歌在副歌有一次明确释放。",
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


def _enable_eleven_route(
    service: MusicDirectorService,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(service.eleven_music_adapter, "credentials_available", lambda: True)
    monkeypatch.setattr(service.minimax_music_adapter, "credentials_available", lambda: False)
    monkeypatch.setattr(service.mureka_music_adapter, "credentials_available", lambda: False)
    monkeypatch.setattr(service.stable_audio_adapter, "credentials_available", lambda: False)
    monkeypatch.setattr(service.sunoapi_adapter, "credentials_available", lambda: False)


def _strip_new_contracts(
    service: MusicDirectorService,
    project_id: str,
    run_id: str,
) -> None:
    """Persist a schema-valid old-run shape in an isolated test repository."""

    def make_legacy(project):
        index = next(i for i, run in enumerate(project.runs) if run.id == run_id)
        run = project.runs[index]
        project.runs[index] = run.model_copy(
            update={
                "creative_contract": None,
                "creative_contract_sha256": None,
                "work_order": None,
                "work_order_sha256": None,
            }
        )
        return project.runs[index]

    service.repository.mutate(project_id, make_legacy)


def test_project_summaries_skip_legacy_runs_without_song_plan(tmp_path: Path) -> None:
    service, project_id, first_run_id = _completed_vocal_project(tmp_path)
    second = service.create_run(project_id, StartRunRequest(engine="heuristic"))
    second = asyncio.run(service.execute_run(project_id, second.id))
    assert second.status == "SUCCEEDED"
    service.select_run(project_id, SelectRunRequest(run_id=first_run_id))

    def remove_selected_song_plan(project):
        selected_index = next(
            index for index, run in enumerate(project.runs) if run.id == first_run_id
        )
        selected = project.runs[selected_index]
        project.runs[selected_index] = selected.model_copy(
            update={
                "outputs": selected.outputs.model_copy(
                    update={"song_plan": None}
                )
            }
        )
        project.source = project.source.model_copy(
            update={"title": "_cgi-bin_imported_title_that_needs_a_plan_name"}
        )
        return project

    service.repository.mutate(project_id, remove_selected_song_plan)

    summaries = service.list_project_summaries()

    assert len(summaries) == 1
    assert summaries[0].display_title == second.outputs.song_plan.working_title


def test_legacy_run_uses_read_only_binding_for_preview_and_batch_confirmation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service, project_id, run_id = _completed_vocal_project(tmp_path)
    _strip_new_contracts(service, project_id, run_id)
    _enable_eleven_route(service, monkeypatch)
    legacy = service.get_project(project_id).runs[0]
    assert legacy.creative_contract is None
    assert legacy.creative_contract_sha256 is None

    batch_preview = service.preview_generation_batch(
        project_id,
        GenerationBatchPreviewRequest(run_id=run_id, mode="agent_recommended"),
    )
    autonomous_preview = service.preview_autonomous_generation(
        project_id,
        AutonomousGenerationPreviewRequest(run_id=run_id),
    )

    assert re.fullmatch(r"[0-9a-f]{64}", batch_preview.creative_contract_sha256)
    assert batch_preview.creative_contract_sha256 == autonomous_preview.creative_contract_sha256
    assert batch_preview.external_requests == 0
    assert batch_preview.repository_writes == 0
    assert service.get_project(project_id).generation_jobs == []
    assert service.get_project(project_id).generation_batches == []

    with pytest.raises(GenerationJobConflictError, match="创作上下文已变化"):
        service.preview_generation_batch(
            project_id,
            GenerationBatchPreviewRequest(
                run_id=run_id,
                mode="agent_recommended",
                expected_creative_contract_sha256="0" * 64,
            ),
        )

    batch, jobs = service.create_generation_batch(
        project_id,
        ConfirmGenerationBatchRequest(
            run_id=run_id,
            mode="agent_recommended",
            rights_attested=True,
            authorize=True,
            expected_creative_contract_sha256=batch_preview.creative_contract_sha256,
            expected_batch_preview_sha256=batch_preview.batch_preview_sha256,
        ),
    )

    assert batch.creative_contract_sha256 == batch_preview.creative_contract_sha256
    assert len(jobs) == 1
    assert jobs[0].status == "AWAITING_AUTHORIZATION"


def test_legacy_generation_binding_changes_with_frozen_generation_inputs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service, project_id, run_id = _completed_vocal_project(tmp_path)
    _strip_new_contracts(service, project_id, run_id)
    _enable_eleven_route(service, monkeypatch)
    before = service.preview_generation_batch(
        project_id,
        GenerationBatchPreviewRequest(run_id=run_id),
    )

    def alter_generation_input(project):
        index = next(i for i, run in enumerate(project.runs) if run.id == run_id)
        run = project.runs[index]
        package = run.outputs.generation_package
        assert package is not None
        project.runs[index] = run.model_copy(
            update={
                "outputs": run.outputs.model_copy(
                    update={
                        "generation_package": package.model_copy(
                            update={"prompt_zh": package.prompt_zh + " 保留一次留白。"}
                        )
                    }
                )
            }
        )
        return project.runs[index]

    service.repository.mutate(project_id, alter_generation_input)
    after = service.preview_generation_batch(
        project_id,
        GenerationBatchPreviewRequest(run_id=run_id),
    )

    assert after.creative_contract_sha256 != before.creative_contract_sha256


def test_batch_confirmation_hash_remains_required() -> None:
    with pytest.raises(ValidationError):
        ConfirmGenerationBatchRequest(
            run_id="legacy-run",
            mode="agent_recommended",
            rights_attested=True,
            authorize=True,
            expected_creative_contract_sha256=None,
            expected_batch_preview_sha256="a" * 64,
        )
