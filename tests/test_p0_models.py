from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from app.backend.music_director.models import (
    AudioEvidenceMarker,
    CreateProjectRequest,
    CreativeSearchRound,
    DeclaredDifference,
    DirectionHypothesis,
    SearchBudgetPolicy,
)
from app.backend.music_director.creative_search_quality import (
    MINIMUM_STRUCTURAL_DIFFERENCES,
    declared_dimensions,
)


NOW = datetime(2026, 7, 31, tzinfo=timezone.utc)


def _source() -> CreateProjectRequest:
    return CreateProjectRequest(
        title="Four directions",
        inspiration="同一个创作意图需要产生四个结构上真正不同且可以审计的音乐假设",
    )


def _difference(dimension: str) -> DeclaredDifference:
    return DeclaredDifference(
        dimension=dimension,
        baseline_value="持续铺陈",
        candidate_value="分段留白",
        rationale="验证更少材料能否承载叙事张力",
        provider_projection_paths=["composition_plan.sections"],
    )


def test_search_round_freezes_roles_and_never_authorizes_music_generation() -> None:
    search_round = CreativeSearchRound(
        id="round-1",
        project_id="project-1",
        source_revision=1,
        source_snapshot=_source(),
        budget_policy=SearchBudgetPolicy(
            max_agent_requests=32,
            max_total_tokens=240_000,
        ),
        created_at=NOW,
    )

    assert search_round.roles_required == ["core", "counterfactual", "minimal", "wildcard"]
    assert search_round.budget_policy.music_generation_authorized is False
    assert search_round.hypotheses == []


def test_search_round_rejects_duplicate_role_and_run_lineage() -> None:
    hypothesis = DirectionHypothesis(
        search_round_id="round-1",
        run_id="run-1",
        role="core",
        thesis="用最直接的叙事弧线建立基线",
        risk_statement="可能过于稳妥",
        expected_learning="确认核心意图的最低成立条件",
        declared_differences=[_difference("arrangement")],
    )

    with pytest.raises(ValidationError):
        CreativeSearchRound(
            id="round-1",
            project_id="project-1",
            source_revision=1,
            source_snapshot=_source(),
            budget_policy=SearchBudgetPolicy(
                max_agent_requests=32,
                max_total_tokens=240_000,
            ),
            hypotheses=[hypothesis, hypothesis.model_copy(update={"run_id": "run-2"})],
            created_at=NOW,
        )


def test_hypothesis_rejects_duplicate_difference_dimensions() -> None:
    with pytest.raises(ValidationError):
        DirectionHypothesis(
            search_round_id="round-1",
            run_id="run-1",
            role="minimal",
            thesis="减少材料以验证表达本体",
            risk_statement="动态变化可能不足",
            expected_learning="确认核心旋律是否无需厚重制作",
            declared_differences=[_difference("arrangement"), _difference("arrangement")],
        )


def test_quality_boundary_counts_structured_dimensions_not_prompt_wording() -> None:
    hypothesis = DirectionHypothesis(
        search_round_id="round-1",
        run_id="run-1",
        role="counterfactual",
        thesis="推翻持续堆叠的第一直觉",
        risk_statement="留白可能削弱短时抓取力",
        expected_learning="验证结构反差是否比声音数量更有效",
        declared_differences=[
            _difference("arrangement"),
            _difference("rhythm"),
            _difference("production"),
        ],
    )

    assert len(declared_dimensions(hypothesis)) == MINIMUM_STRUCTURAL_DIFFERENCES


def test_audio_evidence_requires_a_positive_bounded_range() -> None:
    marker = AudioEvidenceMarker(
        id="marker-1",
        project_id="project-1",
        take_id="take-1",
        start_ms=1200,
        end_ms=3600,
        category="vocal",
        observation="尾音进入下一段前出现一次不稳定的气声转换",
        confidence=0.8,
        source="manual",
        created_at=NOW,
        updated_at=NOW,
    )
    assert marker.end_ms - marker.start_ms == 2400

    with pytest.raises(ValidationError):
        AudioEvidenceMarker.model_validate({**marker.model_dump(), "end_ms": 1200})
