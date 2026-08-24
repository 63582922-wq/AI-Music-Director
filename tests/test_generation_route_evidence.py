from __future__ import annotations

from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from app.backend.music_director.generation_route_evidence import (
    GenerationJobEvidence,
    LyricsFidelityEvidence,
    RouteTaskBucket,
    RouteTaskContext,
    TakeEvaluationEvidence,
    adapt_project_route_evidence,
    classify_generation_job_outcome,
    normalized_take_quality,
    route_context_from_project,
    score_candidate_route,
)


BUCKET = RouteTaskBucket.from_values(
    vocals="required",
    lyrics_language="中文",
    creation_mode="vocal_song",
    target_duration_seconds=180,
)
OTHER_BUCKET = RouteTaskBucket.from_values(
    vocals="forbidden",
    lyrics_language="English",
    creation_mode="screen_score",
    target_duration_seconds=300,
)
TARGET = RouteTaskContext(
    project_lineage_id="project-a",
    run_id="run-current",
    creative_contract_sha256="c" * 64,
    task_bucket=BUCKET,
)


def evaluation(
    evidence_id: str,
    *,
    score: int,
    favorite: bool = False,
    adapter: str = "minimax_music",
    project: str = "project-z",
    run: str = "run-z",
    contract: str | None = None,
    bucket: RouteTaskBucket = BUCKET,
    kind: str = "aesthetic",
) -> TakeEvaluationEvidence:
    return TakeEvaluationEvidence(
        evidence_id=evidence_id,
        take_id=f"take-{evidence_id}",
        adapter=adapter,
        project_lineage_id=project,
        run_id=run,
        creative_contract_sha256=contract,
        task_bucket=bucket,
        score=score,
        favorite=favorite,
        kind=kind,  # type: ignore[arg-type]
        reason="human listening note",
    )


def job(
    evidence_id: str,
    *,
    outcome: str,
    bucket: RouteTaskBucket = BUCKET,
    adapter: str = "mureka_music",
    model_id: str | None = "auto",
) -> GenerationJobEvidence:
    return GenerationJobEvidence(
        evidence_id=evidence_id,
        job_id=evidence_id,
        adapter=adapter,
        task_bucket=bucket,
        status="VERIFIED" if outcome == "verified" else "REJECTED",
        compiler_version="current-compiler",
        submitted=True,
        error_code=None,
        error_message=None,
        ambiguous_submission=False,
        outcome=outcome,  # type: ignore[arg-type]
        outcome_reason=f"{outcome} fixture",
        model_id=model_id,
    )


def lyric(
    evidence_id: str,
    *,
    status: str,
    adapter: str = "sunoapi_org",
    model_id: str | None = "V5",
    bucket: RouteTaskBucket = BUCKET,
    contract_bound: bool = True,
) -> LyricsFidelityEvidence:
    return LyricsFidelityEvidence(
        evidence_id=evidence_id,
        take_id=f"take-{evidence_id}",
        adapter=adapter,
        model_id=model_id,
        task_bucket=bucket,
        status=status,  # type: ignore[arg-type]
        contract_bound=contract_bound,
    )


def test_human_quality_formula_uses_relationship_weights_and_excludes_non_aesthetic() -> None:
    evidence = [
        evaluation("same-run-positive", score=5, run="run-current"),
        evaluation("same-contract-negative", score=1, contract="c" * 64),
        evaluation(
            "same-project-vocal",
            score=4,
            favorite=True,
            project="project-a",
            bucket=RouteTaskBucket.from_values(
                vocals="required",
                lyrics_language="English",
                creation_mode="experimental_sound",
                target_duration_seconds=300,
            ),
        ),
        evaluation("same-bucket", score=2),
        evaluation(
            "technical-check",
            score=1,
            run="run-current",
            kind="technical",
        ),
        evaluation(
            "fixture-check",
            score=5,
            favorite=True,
            run="run-current",
            kind="fixture",
        ),
        evaluation("other-provider", score=5, adapter="eleven_music"),
    ]

    result = score_candidate_route(
        adapter="minimax_music",
        context=TARGET,
        evaluations=evidence,
        jobs=(),
    )

    # weighted q = 4*1 + 4*-1 + 2*.75 + 1*-.5 = 1; sum weight = 11.
    assert result.quality.score == pytest.approx(12 / 15)
    assert result.reliability.score == 0
    assert result.total_delta == pytest.approx(0.8)
    assert result.quality.evidence_ids == (
        "same-run-positive",
        "same-contract-negative",
        "same-project-vocal",
        "same-bucket",
    )
    assert {item.relationship for item in result.quality.contributions} == {
        "same_run_or_creative_contract",
        "same_project_lineage_and_vocal_class",
        "same_task_bucket",
    }
    assert {item.code for item in result.quality.exclusions} == {
        "NON_AESTHETIC_TECHNICAL",
        "NON_AESTHETIC_FIXTURE",
    }


def test_normalized_take_quality_is_bounded_and_favourite_is_small_positive_signal() -> None:
    assert normalized_take_quality(3, False) == 0
    assert normalized_take_quality(3, True) == 0.25
    assert normalized_take_quality(5, True) == 1
    assert normalized_take_quality(1, False) == -1
    with pytest.raises(ValueError):
        normalized_take_quality(6, False)


def test_q_and_r_components_remain_inside_their_declared_bounds() -> None:
    result = score_candidate_route(
        adapter="mureka_music",
        context=TARGET,
        evaluations=[
            evaluation(
                f"positive-{index}",
                score=5,
                favorite=True,
                adapter="mureka_music",
                run="run-current",
            )
            for index in range(100)
        ],
        jobs=[job(f"verified-{index}", outcome="verified") for index in range(100)],
    )

    assert 0 < result.quality.score <= 12
    assert 0 < result.reliability.score <= 3
    assert result.version == "generation-route-evidence-v2"


def test_lyrics_fidelity_is_a_separate_small_recoverable_posterior() -> None:
    result = score_candidate_route(
        adapter="sunoapi_org",
        model_id="V5",
        context=TARGET,
        evaluations=(),
        jobs=(),
        lyrics=(
            lyric("deviated-a", status="DEVIATED"),
            lyric("deviated-b", status="DEVIATED"),
            lyric("unavailable", status="UNAVAILABLE"),
            lyric("wrong-model", status="MATCHED", model_id="V4_5"),
            lyric("unbound", status="MATCHED", contract_bound=False),
        ),
    )

    # beta(2,2) posterior: 6 * ((0 + 2) / (0 + 2 + 4) - .5) = -1
    assert result.lyrics_fidelity.score == pytest.approx(-1)
    assert result.total_delta == pytest.approx(-1)
    assert result.lyrics_fidelity.evidence_ids == ("deviated-a", "deviated-b")
    assert {item.code for item in result.lyrics_fidelity.exclusions} == {
        "LYRICS_EVIDENCE_UNAVAILABLE",
        "DIFFERENT_MODEL",
        "LYRICS_CONTRACT_MISMATCH",
    }


def test_reliability_beta_posterior_uses_only_same_bucket_deterministic_outcomes() -> None:
    jobs = [
        job("verified-1", outcome="verified"),
        job("verified-2", outcome="verified"),
        job("failure-1", outcome="definitive_failure"),
        job("different-bucket", outcome="definitive_failure", bucket=OTHER_BUCKET),
        job("unknown", outcome="ignored"),
        job("fixed-compiler", outcome="excluded_superseded_compiler"),
        job("other-provider", outcome="definitive_failure", adapter="eleven_music"),
    ]

    result = score_candidate_route(
        adapter="mureka_music",
        context=TARGET,
        evaluations=(),
        jobs=jobs,
    )

    # beta(2,2) posterior: 6 * ((2 + 2) / (2 + 1 + 4) - .5)
    assert result.reliability.score == pytest.approx(3 / 7)
    assert result.reliability.evidence_ids == (
        "verified-1",
        "verified-2",
        "failure-1",
    )
    assert {item.code for item in result.reliability.exclusions} == {
        "DIFFERENT_TASK_BUCKET",
        "IGNORED",
        "EXCLUDED_SUPERSEDED_COMPILER",
    }
    audit = result.to_dict()
    assert audit["quality"]["formula"].startswith("clamp(12")
    assert audit["reliability"]["formula"].startswith("clamp(6")
    assert audit["evidence_ids"] == ["verified-1", "verified-2", "failure-1"]


def test_reliability_excludes_another_model_when_route_model_is_known() -> None:
    result = score_candidate_route(
        adapter="mureka_music",
        model_id="auto",
        context=TARGET,
        evaluations=(),
        jobs=[
            job("same-model", outcome="verified", model_id="auto"),
            job("other-model", outcome="definitive_failure", model_id="legacy"),
        ],
    )

    assert result.reliability.evidence_ids == ("same-model",)
    assert {item.code for item in result.reliability.exclusions} == {
        "DIFFERENT_MODEL"
    }


@pytest.mark.parametrize(
    ("status", "submitted", "ambiguous", "expected"),
    [
        ("VERIFIED", True, False, "verified"),
        ("REJECTED", False, False, "ignored"),
        ("REJECTED", True, True, "ignored"),
        ("UNKNOWN_SUBMISSION", True, True, "ignored"),
        ("RECONCILED_NO_RESULT", True, True, "definitive_failure"),
        ("VALIDATION_FAILED", True, False, "definitive_failure"),
    ],
)
def test_job_outcome_requires_deterministic_post_submission_fact(
    status: str,
    submitted: bool,
    ambiguous: bool,
    expected: str,
) -> None:
    outcome, _reason = classify_generation_job_outcome(
        adapter="minimax_music",
        status=status,
        compiler_version="minimax-music-intent-v3",
        submitted=submitted,
        error_code="EXAMPLE",
        error_message="example",
        ambiguous_submission=ambiguous,
    )
    assert outcome == expected


def test_fixed_mureka_v1_prompt_limit_rejection_is_not_negative_evidence() -> None:
    outcome, reason = classify_generation_job_outcome(
        adapter="mureka_music",
        status="REJECTED",
        compiler_version="mureka-music-intent-v1",
        submitted=True,
        error_code="MUREKA_REQUEST_REJECTED",
        error_message="Invalid Request, The prompt exceeds 1024 characters.",
        ambiguous_submission=False,
    )

    assert outcome == "excluded_superseded_compiler"
    assert "mureka-music-intent-v2" in reason

    unrelated_outcome, _ = classify_generation_job_outcome(
        adapter="mureka_music",
        status="REJECTED",
        compiler_version="mureka-music-intent-v1",
        submitted=True,
        error_code="MUREKA_REQUEST_REJECTED",
        error_message="Provider rejected the request for an unrelated policy reason.",
        ambiguous_submission=False,
    )
    assert unrelated_outcome == "definitive_failure"


def test_project_adapter_uses_real_fields_and_keeps_technical_fixture_out_of_q() -> None:
    source = SimpleNamespace(
        vocals="vocal",
        lyrics_language="中文",
        creation_mode="vocal_song",
        target_duration_seconds=180,
    )
    outputs = SimpleNamespace(
        generation_package=SimpleNamespace(vocal_status="required")
    )
    run = SimpleNamespace(
        id="run-1",
        source_snapshot=source,
        outputs=outputs,
        creative_contract_sha256="d" * 64,
    )
    now = datetime.now(timezone.utc)
    technical_take = SimpleNamespace(
        id="take-technical",
        run_id="run-1",
        generation_job_id=None,
        adapter=None,
        origin="manual_import",
        evaluation=SimpleNamespace(
            score=3,
            favorite=False,
            reason="只验证文件闭环，不把静音测试件解释为审美偏好。",
            created_at=now,
        ),
    )
    aesthetic_take = SimpleNamespace(
        id="take-aesthetic",
        run_id="run-1",
        generation_job_id="job-ok",
        adapter="minimax_music",
        origin="generated_api",
        evaluation=SimpleNamespace(
            score=4,
            favorite=True,
            reason="还行，但声线不太好",
            created_at=now,
        ),
    )
    verified_job = SimpleNamespace(
        id="job-ok",
        run_id="run-1",
        adapter="minimax_music",
        status="VERIFIED",
        compiler_version="minimax-music-intent-v3",
        submitted_at=now,
        error=None,
    )
    project = SimpleNamespace(
        id="project-a",
        source=source,
        runs=[run],
        takes=[technical_take, aesthetic_take],
        generation_jobs=[verified_job],
    )

    corpus = adapt_project_route_evidence([project])
    context = route_context_from_project(project, "run-1")
    result = score_candidate_route(
        adapter="minimax_music",
        context=context,
        evaluations=corpus.evaluations,
        jobs=corpus.jobs,
    )

    kinds = {item.take_id: item.kind for item in corpus.evaluations}
    assert kinds == {
        "take-technical": "technical",
        "take-aesthetic": "aesthetic",
    }
    assert result.quality.evidence_ids == ("take-evaluation:take-aesthetic",)
    assert result.quality.score == pytest.approx(12 * (4 * 0.75) / 8)
    assert result.reliability.score == pytest.approx(0.6)
    assert context.task_bucket.key == "vocal:zh:song:standard"


def test_explicit_kind_override_is_migration_seam_for_old_generated_fixture() -> None:
    source = SimpleNamespace(
        vocals="instrumental",
        lyrics_language="English",
        creation_mode="instrumental_music",
        target_duration_seconds=30,
    )
    run = SimpleNamespace(
        id="run-1",
        source_snapshot=None,
        outputs=SimpleNamespace(generation_package=None),
        creative_contract_sha256=None,
    )
    take = SimpleNamespace(
        id="generated-fixture",
        run_id="run-1",
        generation_job_id="job-1",
        adapter="eleven_music",
        origin="generated_api",
        evaluation=SimpleNamespace(score=5, favorite=True, reason="test fixture"),
    )
    project = SimpleNamespace(
        id="project-fixture",
        source=source,
        runs=[run],
        takes=[take],
        generation_jobs=[],
    )

    corpus = adapt_project_route_evidence(
        [project],
        evaluation_kind_by_take_id={"generated-fixture": "fixture"},
    )
    assert corpus.evaluations[0].kind == "fixture"
