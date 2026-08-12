from __future__ import annotations

import asyncio

import pytest

from app.backend.music_director.director import HeuristicMusicEngine
from app.backend.music_director.generation import GenerationPreflightError
from app.backend.music_director.models import (
    CreateGenerationJobRequest,
    CreateProjectRequest,
    SelectRunRequest,
    StartRunRequest,
)
from app.backend.music_director.quality import QualityGateError, validate_direction_outputs
from app.backend.music_director.repository import JsonProjectRepository
from app.backend.music_director.service import (
    GenerationJobConflictError,
    MusicDirectorService,
)


def _request(*, target: int = 180, vocals: bool = False) -> CreateProjectRequest:
    return CreateProjectRequest(
        title="Duration policy",
        inspiration="让完整作品结构、模型能力边界与付费授权保持清晰可审计",
        creation_mode="vocal_song" if vocals else "instrumental_music",
        vocals="vocal" if vocals else "instrumental",
        target_duration_seconds=target,
    )


def test_duration_plan_keeps_full_target_without_preselecting_provider_capability() -> None:
    instrumental = HeuristicMusicEngine().direct(
        "00000000-0000-0000-0000-000000000301",
        _request(),
    )
    vocal = HeuristicMusicEngine().direct(
        "00000000-0000-0000-0000-000000000302",
        _request(vocals=True),
    )

    instrumental_plan = instrumental.outputs.duration_plan
    vocal_plan = vocal.outputs.duration_plan
    assert instrumental_plan is not None and vocal_plan is not None
    assert instrumental_plan.recommended_seconds == 180
    assert instrumental_plan.preview_seconds == 30
    assert instrumental_plan.arrangement_seconds == 180
    assert instrumental_plan.planning_scope == "provider_neutral"
    assert vocal_plan.planning_scope == "provider_neutral"
    assert instrumental_plan.provider is None
    assert vocal_plan.provider is None
    assert instrumental_plan.provider_auto_duration_supported is None
    assert vocal_plan.provider_auto_duration_supported is None


def test_duration_plan_does_not_cap_creative_target_to_one_provider() -> None:
    run = HeuristicMusicEngine().direct(
        "00000000-0000-0000-0000-000000000303",
        _request(target=900),
    )
    plan = run.outputs.duration_plan

    assert plan is not None
    assert plan.project_target_seconds == 900
    assert plan.arrangement_seconds == 900
    assert plan.recommended_seconds == 900
    assert plan.fits_single_generation is None


def test_quality_gate_rejects_provider_capability_leaking_into_neutral_plan() -> None:
    request = _request(vocals=True)
    run = HeuristicMusicEngine().direct(
        "00000000-0000-0000-0000-000000000304",
        request,
    )
    assert run.outputs.duration_plan is not None
    run.outputs.duration_plan.provider_auto_duration_supported = True

    with pytest.raises(QualityGateError) as caught:
        validate_direction_outputs(request, run.outputs)

    assert "duration_plan_leaks_provider_capability" in caught.value.failures


def test_generation_modes_are_bound_to_plan_and_provider_limit_stays_in_adapter(tmp_path) -> None:
    service = MusicDirectorService(JsonProjectRepository(tmp_path / "projects"))
    project = service.create_project(_request())
    queued = service.create_run(project.id, StartRunRequest(engine="heuristic"))
    run = asyncio.run(service.execute_run(project.id, queued.id))
    service.select_run(project.id, SelectRunRequest(run_id=run.id))

    preview = service.create_generation_job(
        project.id,
        CreateGenerationJobRequest(
            run_id=run.id,
            duration_mode="validation_preview",
            duration_seconds=30,
            max_cost_usd=0.10,
            terms_attested=True,
        ),
    )
    assert preview.duration_mode == "validation_preview"

    with pytest.raises(GenerationJobConflictError, match="must match"):
        service.create_generation_job(
            project.id,
            CreateGenerationJobRequest(
                run_id=run.id,
                duration_mode="agent_recommended",
                duration_seconds=179,
                max_cost_usd=1,
                terms_attested=True,
            ),
        )

    long_project = service.create_project(_request(target=900))
    long_queued = service.create_run(long_project.id, StartRunRequest(engine="heuristic"))
    long_run = asyncio.run(service.execute_run(long_project.id, long_queued.id))
    service.select_run(long_project.id, SelectRunRequest(run_id=long_run.id))
    with pytest.raises(GenerationPreflightError) as caught:
        service.create_generation_job(
            long_project.id,
            CreateGenerationJobRequest(
                run_id=long_run.id,
                duration_mode="agent_recommended",
                duration_seconds=900,
                max_cost_usd=2,
                terms_attested=True,
            ),
        )
    assert caught.value.code == "DURATION_OUT_OF_RANGE"
