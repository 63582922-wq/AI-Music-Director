from __future__ import annotations

from datetime import datetime, timezone

import pytest

from app.backend.music_director.director import HeuristicMusicEngine
from app.backend.music_director.models import (
    CreateProjectRequest,
    CreativeProject,
    CreativeSearchRound,
    DirectionHypothesis,
    SearchBudgetPolicy,
    SearchRoleExecution,
)
from app.backend.music_director.service import (
    GenerationJobConflictError,
    MusicDirectorService,
)


NOW = datetime(2026, 8, 9, tzinfo=timezone.utc)


def _partial_search_project(*, include_role_execution: bool = True) -> tuple[CreativeProject, object]:
    source = CreateProjectRequest(
        title="未完成搜索中的可用方向",
        inspiration="四个探索方向尚未全部完成，但当前器乐方向已经形成可生成的完整方案",
        creation_mode="instrumental_music",
        vocals="instrumental",
        target_duration_seconds=60,
    )
    run = HeuristicMusicEngine().direct(
        "project-search-boundary",
        source,
        run_id="run-search-core",
        source_revision=1,
    ).model_copy(
        update={
            "search_round_id": "round-partial",
            "search_role": "core",
            "search_instruction": "先验证当前核心方向，不等待其他探索方向",
        }
    )
    hypotheses = [
        DirectionHypothesis(
            search_round_id="round-partial",
            run_id=run.id,
            role="core",
            thesis="以最少的器乐材料确认叙事主线是否成立",
            risk_statement="其他探索尚未完成，当前方向可能不是最终偏好",
            expected_learning="先试听已完成方向，再决定是否继续扩展搜索",
        )
    ]
    role_executions = None
    if include_role_execution:
        role_executions = [
            SearchRoleExecution(
                role="core",
                status="SUCCEEDED",
                attempt_run_ids=[run.id],
                successful_run_id=run.id,
                started_at=NOW,
                completed_at=NOW,
            ),
            SearchRoleExecution(role="counterfactual"),
            SearchRoleExecution(role="minimal"),
            SearchRoleExecution(role="wildcard"),
        ]
    search_round = CreativeSearchRound(
        id="round-partial",
        project_id="project-search-boundary",
        source_revision=1,
        source_snapshot=source,
        status="RUNNING",
        budget_policy=SearchBudgetPolicy(
            max_agent_requests=32,
            max_total_tokens=240_000,
        ),
        **({"role_executions": role_executions} if role_executions is not None else {}),
        hypotheses=hypotheses,
        created_at=NOW,
    )
    project = CreativeProject(
        id="project-search-boundary",
        revision=1,
        created_at=NOW,
        updated_at=NOW,
        source=source,
        runs=[run],
        selected_run_id=run.id,
        search_rounds=[search_round],
    )
    return project, project.runs[0]


def test_selected_partial_search_direction_can_enter_generation() -> None:
    project, run = _partial_search_project()

    # Search completeness and pairwise audits are creative evidence, not an
    # authorization, payment, or provider-safety boundary.
    MusicDirectorService._validate_generation_source(project, run)


def test_partial_search_direction_still_requires_exact_successful_role_lineage() -> None:
    project, run = _partial_search_project(include_role_execution=False)

    with pytest.raises(GenerationJobConflictError, match="successful role lineage"):
        MusicDirectorService._validate_generation_source(project, run)
