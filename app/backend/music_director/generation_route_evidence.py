"""Auditable human-taste and delivery evidence for generation routing.

This module is intentionally provider-I/O free.  It does not choose a route,
read credentials, mutate projects, or infer that a technically valid file is
good music.  It only turns already-persisted facts into two bounded score
components that a deterministic router may add to its capability score:

``Q``
    A human-aesthetic posterior built from Take ratings/favourites.  Technical
    checks, fixtures and unclassified manual imports carry zero weight.

``R``
    A small delivery-reliability posterior built from physically VERIFIED jobs
    and deterministic post-submission failures in the same task bucket.
    Pending/unknown/pre-submission failures do not become negative evidence.

``L``
    A small, separate sung-lyrics fidelity posterior for vocal tasks.  It uses
    only checksum-bound ``MATCHED``/``DEVIATED`` reports; unavailable evidence
    is never guessed and physical delivery remains independent.

The persisted schema currently has no explicit ``evaluation_kind`` field.
``adapt_project_route_evidence`` therefore accepts an explicit per-Take kind
override and otherwise classifies conservatively.  This keeps the scoring
contract useful now without pretending that free-form text is a reliable
ground-truth taxonomy.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Iterable, Literal, Mapping, Sequence


GenerationAdapter = Literal[
    "eleven_music",
    "minimax_music",
    "mureka_music",
    "stable_audio",
    "sunoapi_org",
]
EvaluationKind = Literal["aesthetic", "technical", "fixture", "unknown"]
JobOutcome = Literal[
    "verified",
    "definitive_failure",
    "ignored",
    "excluded_superseded_compiler",
]

SUPPORTED_ADAPTERS: tuple[GenerationAdapter, ...] = (
    "eleven_music",
    "minimax_music",
    "mureka_music",
    "stable_audio",
    "sunoapi_org",
)

_DEFINITIVE_FAILURE_STATUSES = frozenset(
    {"REJECTED", "VALIDATION_FAILED", "RECONCILED_NO_RESULT"}
)
_EXPLICIT_NON_AESTHETIC_MARKERS = (
    "不把静音测试件解释为审美偏好",
    "不把测试件解释为审美偏好",
    "只验证文件闭环",
    "仅验证文件闭环",
    "not an aesthetic preference",
    "technical verification only",
)


def _clamp(value: float, lower: float, upper: float) -> float:
    return max(lower, min(upper, value))


@dataclass(frozen=True, slots=True)
class RouteTaskBucket:
    """Coarse context used only to decide whether old evidence is relevant."""

    vocal_class: Literal["vocal", "instrumental", "undecided"]
    language_group: Literal["zh", "other"]
    creation_mode_group: str
    duration_bucket: Literal["short", "standard", "long"]

    @property
    def key(self) -> str:
        return ":".join(
            (
                self.vocal_class,
                self.language_group,
                self.creation_mode_group,
                self.duration_bucket,
            )
        )

    @classmethod
    def from_values(
        cls,
        *,
        vocals: str,
        lyrics_language: str,
        creation_mode: str,
        target_duration_seconds: int,
    ) -> "RouteTaskBucket":
        normalized_vocals = (vocals or "undecided").strip().lower()
        vocal_class: Literal["vocal", "instrumental", "undecided"]
        if normalized_vocals in {"required", "vocal"}:
            vocal_class = "vocal"
        elif normalized_vocals in {"forbidden", "instrumental"}:
            vocal_class = "instrumental"
        else:
            vocal_class = "undecided"

        language = (lyrics_language or "").strip().lower()
        zh_markers = ("中文", "国语", "普通话", "华语", "粤语", "chinese", "mandarin")
        language_group: Literal["zh", "other"] = (
            "zh" if any(marker in language for marker in zh_markers) else "other"
        )

        mode_groups = {
            "vocal_song": "song",
            "instrumental_music": "instrumental",
            "screen_score": "narrative_score",
            "game_score": "narrative_score",
            "functional_music": "functional",
            "remix_arrangement": "remix",
            "experimental_sound": "experimental",
            "undecided": "undecided",
        }
        creation_mode_group = mode_groups.get(
            (creation_mode or "undecided").strip().lower(),
            "other",
        )

        if target_duration_seconds <= 60:
            duration_bucket: Literal["short", "standard", "long"] = "short"
        elif target_duration_seconds <= 240:
            duration_bucket = "standard"
        else:
            duration_bucket = "long"

        return cls(
            vocal_class=vocal_class,
            language_group=language_group,
            creation_mode_group=creation_mode_group,
            duration_bucket=duration_bucket,
        )


@dataclass(frozen=True, slots=True)
class RouteTaskContext:
    project_lineage_id: str
    run_id: str
    creative_contract_sha256: str | None
    task_bucket: RouteTaskBucket


@dataclass(frozen=True, slots=True)
class TakeEvaluationEvidence:
    evidence_id: str
    take_id: str
    adapter: str
    project_lineage_id: str
    run_id: str
    creative_contract_sha256: str | None
    task_bucket: RouteTaskBucket
    score: int
    favorite: bool
    kind: EvaluationKind
    reason: str

    def __post_init__(self) -> None:
        if not 1 <= self.score <= 5:
            raise ValueError("Take evaluation score must be between 1 and 5")


@dataclass(frozen=True, slots=True)
class GenerationJobEvidence:
    evidence_id: str
    job_id: str
    adapter: str
    task_bucket: RouteTaskBucket
    status: str
    compiler_version: str
    submitted: bool
    error_code: str | None
    error_message: str | None
    ambiguous_submission: bool
    outcome: JobOutcome
    outcome_reason: str
    model_id: str | None = None


@dataclass(frozen=True, slots=True)
class LyricsFidelityEvidence:
    evidence_id: str
    take_id: str
    adapter: str
    model_id: str | None
    task_bucket: RouteTaskBucket
    status: Literal["MATCHED", "DEVIATED", "UNAVAILABLE"]
    contract_bound: bool


@dataclass(frozen=True, slots=True)
class SupersededCompilerFailureRule:
    """Exclude one fixed compiler defect without erasing unrelated failures."""

    adapter: str
    superseded_versions: frozenset[str]
    superseded_by: str
    explicit_error_codes: frozenset[str] = frozenset()
    conditional_error_codes: frozenset[str] = frozenset()
    message_markers: tuple[str, ...] = ()

    def matches(
        self,
        *,
        adapter: str,
        compiler_version: str,
        error_code: str | None,
        error_message: str | None,
    ) -> bool:
        if adapter != self.adapter or compiler_version not in self.superseded_versions:
            return False
        code = error_code or ""
        if code in self.explicit_error_codes:
            return True
        if code not in self.conditional_error_codes:
            return False
        message = (error_message or "").lower()
        return any(marker.lower() in message for marker in self.message_markers)


DEFAULT_SUPERSEDED_COMPILER_FAILURE_RULES: tuple[
    SupersededCompilerFailureRule, ...
] = (
    SupersededCompilerFailureRule(
        adapter="mureka_music",
        superseded_versions=frozenset({"mureka-music-intent-v1"}),
        superseded_by="mureka-music-intent-v2",
        explicit_error_codes=frozenset({"MUREKA_PROMPT_LIMIT_EXCEEDED"}),
        conditional_error_codes=frozenset({"MUREKA_REQUEST_REJECTED"}),
        message_markers=(
            "prompt exceeds 1024",
            "prompt exceeds the 1024",
            "prompt too long",
            "prompt limit",
        ),
    ),
)


@dataclass(frozen=True, slots=True)
class EvidenceContribution:
    evidence_id: str
    relationship: str
    weight: float
    normalized_value: float
    weighted_value: float
    reason: str


@dataclass(frozen=True, slots=True)
class EvidenceExclusion:
    evidence_id: str
    code: str
    reason: str


@dataclass(frozen=True, slots=True)
class RouteEvidenceComponent:
    name: Literal["Q", "R", "L"]
    score: float
    formula: str
    reason: str
    evidence_ids: tuple[str, ...]
    contributions: tuple[EvidenceContribution, ...]
    exclusions: tuple[EvidenceExclusion, ...]


@dataclass(frozen=True, slots=True)
class CandidateRouteEvidenceScore:
    adapter: str
    quality: RouteEvidenceComponent
    reliability: RouteEvidenceComponent
    lyrics_fidelity: RouteEvidenceComponent
    total_delta: float
    version: Literal["generation-route-evidence-v2"] = "generation-route-evidence-v2"

    @property
    def evidence_ids(self) -> tuple[str, ...]:
        return tuple(
            dict.fromkeys(
                self.quality.evidence_ids
                + self.reliability.evidence_ids
                + self.lyrics_fidelity.evidence_ids
            )
        )

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible audit payload for future route decisions."""

        payload = asdict(self)
        payload["evidence_ids"] = list(self.evidence_ids)
        return payload


@dataclass(frozen=True, slots=True)
class RouteEvidenceCorpus:
    evaluations: tuple[TakeEvaluationEvidence, ...]
    jobs: tuple[GenerationJobEvidence, ...]
    lyrics: tuple[LyricsFidelityEvidence, ...] = ()


def normalized_take_quality(score: int, favorite: bool) -> float:
    """Map one 1--5 rating/favourite pair to the bounded q observation."""

    if not 1 <= score <= 5:
        raise ValueError("Take evaluation score must be between 1 and 5")
    return _clamp((score - 3) / 2 + (0.25 if favorite else 0.0), -1.0, 1.0)


def classify_generation_job_outcome(
    *,
    adapter: str,
    status: str,
    compiler_version: str,
    submitted: bool,
    error_code: str | None,
    error_message: str | None,
    ambiguous_submission: bool,
    superseded_rules: Sequence[
        SupersededCompilerFailureRule
    ] = DEFAULT_SUPERSEDED_COMPILER_FAILURE_RULES,
) -> tuple[JobOutcome, str]:
    """Classify only facts safe to use as route reliability evidence."""

    if status == "VERIFIED":
        return "verified", "physical output reached the persisted VERIFIED state"

    if status not in _DEFINITIVE_FAILURE_STATUSES:
        return "ignored", f"{status} is not a deterministic terminal delivery outcome"

    if not submitted:
        return "ignored", "failure occurred before the provider-submission boundary"

    if status != "RECONCILED_NO_RESULT" and ambiguous_submission:
        return "ignored", "submission outcome remains ambiguous and cannot be penalized"

    for rule in superseded_rules:
        if rule.matches(
            adapter=adapter,
            compiler_version=compiler_version,
            error_code=error_code,
            error_message=error_message,
        ):
            return (
                "excluded_superseded_compiler",
                f"fixed prompt-budget defect in {compiler_version}; superseded by "
                f"{rule.superseded_by}",
            )

    return (
        "definitive_failure",
        f"{status} is a deterministic post-submission failure",
    )


def score_candidate_route(
    *,
    adapter: str,
    model_id: str | None = None,
    context: RouteTaskContext,
    evaluations: Iterable[TakeEvaluationEvidence],
    jobs: Iterable[GenerationJobEvidence],
    lyrics: Iterable[LyricsFidelityEvidence] = (),
) -> CandidateRouteEvidenceScore:
    """Calculate bounded Q/R/L deltas for one provider candidate."""

    q_contributions: list[EvidenceContribution] = []
    q_exclusions: list[EvidenceExclusion] = []
    weighted_q = 0.0
    total_weight = 0.0

    for evidence in evaluations:
        if evidence.kind != "aesthetic":
            q_exclusions.append(
                EvidenceExclusion(
                    evidence_id=evidence.evidence_id,
                    code=f"NON_AESTHETIC_{evidence.kind.upper()}",
                    reason="only explicit human aesthetic evaluations may influence Q",
                )
            )
            continue
        if evidence.adapter != adapter:
            continue

        if evidence.run_id == context.run_id or (
            evidence.creative_contract_sha256 is not None
            and context.creative_contract_sha256 is not None
            and evidence.creative_contract_sha256 == context.creative_contract_sha256
        ):
            relationship = "same_run_or_creative_contract"
            weight = 4.0
        elif (
            evidence.project_lineage_id == context.project_lineage_id
            and evidence.task_bucket.vocal_class == context.task_bucket.vocal_class
        ):
            relationship = "same_project_lineage_and_vocal_class"
            weight = 2.0
        elif evidence.task_bucket == context.task_bucket:
            relationship = "same_task_bucket"
            weight = 1.0
        else:
            q_exclusions.append(
                EvidenceExclusion(
                    evidence_id=evidence.evidence_id,
                    code="UNRELATED_CREATIVE_CONTEXT",
                    reason=(
                        "evaluation matches neither contract, project/vocal lineage, "
                        "nor task bucket"
                    ),
                )
            )
            continue

        q_value = normalized_take_quality(evidence.score, evidence.favorite)
        contribution = weight * q_value
        weighted_q += contribution
        total_weight += weight
        q_contributions.append(
            EvidenceContribution(
                evidence_id=evidence.evidence_id,
                relationship=relationship,
                weight=weight,
                normalized_value=q_value,
                weighted_value=contribution,
                reason=(
                    f"human rating {evidence.score}/5"
                    + (" with favourite" if evidence.favorite else "")
                ),
            )
        )

    q_score = _clamp(12.0 * weighted_q / (4.0 + total_weight), -12.0, 12.0)
    quality = RouteEvidenceComponent(
        name="Q",
        score=q_score,
        formula="clamp(12 * sum(weight*q) / (4 + sum(weight)), -12, 12)",
        reason=(
            f"{len(q_contributions)} aesthetic evaluation(s); weighted q "
            f"{weighted_q:.6g} over evidence weight {total_weight:.6g} with prior mass 4"
        ),
        evidence_ids=tuple(item.evidence_id for item in q_contributions),
        contributions=tuple(q_contributions),
        exclusions=tuple(q_exclusions),
    )

    r_contributions: list[EvidenceContribution] = []
    r_exclusions: list[EvidenceExclusion] = []
    verified = 0
    definitive_failures = 0
    for evidence in jobs:
        if evidence.adapter != adapter:
            continue
        if (
            model_id is not None
            and evidence.model_id is not None
            and evidence.model_id != model_id
        ):
            r_exclusions.append(
                EvidenceExclusion(
                    evidence_id=evidence.evidence_id,
                    code="DIFFERENT_MODEL",
                    reason=(
                        f"delivery outcome belongs to model {evidence.model_id}, "
                        f"not the selected {model_id}"
                    ),
                )
            )
            continue
        if evidence.outcome in {"ignored", "excluded_superseded_compiler"}:
            r_exclusions.append(
                EvidenceExclusion(
                    evidence_id=evidence.evidence_id,
                    code=evidence.outcome.upper(),
                    reason=evidence.outcome_reason,
                )
            )
            continue
        if evidence.task_bucket != context.task_bucket:
            r_exclusions.append(
                EvidenceExclusion(
                    evidence_id=evidence.evidence_id,
                    code="DIFFERENT_TASK_BUCKET",
                    reason=(
                        "delivery outcome belongs to a different "
                        "vocal/language/mode/duration bucket"
                    ),
                )
            )
            continue

        if evidence.outcome == "verified":
            verified += 1
            value = 1.0
        else:
            definitive_failures += 1
            value = -1.0
        r_contributions.append(
            EvidenceContribution(
                evidence_id=evidence.evidence_id,
                relationship="same_task_bucket",
                weight=1.0,
                normalized_value=value,
                weighted_value=value,
                reason=evidence.outcome_reason,
            )
        )

    success_posterior = (verified + 2.0) / (
        verified + definitive_failures + 4.0
    )
    r_score = _clamp(6.0 * (success_posterior - 0.5), -3.0, 3.0)
    reliability = RouteEvidenceComponent(
        name="R",
        score=r_score,
        formula=(
            "clamp(6 * ((verified + 2) / "
            "(verified + definitive_failure + 4) - 0.5), -3, 3)"
        ),
        reason=(
            f"same-bucket delivery evidence: {verified} verified, "
            f"{definitive_failures} definitive failure(s), beta prior 2/2"
        ),
        evidence_ids=tuple(item.evidence_id for item in r_contributions),
        contributions=tuple(r_contributions),
        exclusions=tuple(r_exclusions),
    )

    l_contributions: list[EvidenceContribution] = []
    l_exclusions: list[EvidenceExclusion] = []
    matched_lyrics = 0
    deviated_lyrics = 0
    for evidence in lyrics:
        if evidence.adapter != adapter:
            continue
        if (
            model_id is not None
            and evidence.model_id is not None
            and evidence.model_id != model_id
        ):
            l_exclusions.append(
                EvidenceExclusion(
                    evidence_id=evidence.evidence_id,
                    code="DIFFERENT_MODEL",
                    reason="lyrics evidence belongs to another provider model",
                )
            )
            continue
        if evidence.task_bucket != context.task_bucket:
            l_exclusions.append(
                EvidenceExclusion(
                    evidence_id=evidence.evidence_id,
                    code="DIFFERENT_TASK_BUCKET",
                    reason="lyrics evidence belongs to another task bucket",
                )
            )
            continue
        if not evidence.contract_bound:
            l_exclusions.append(
                EvidenceExclusion(
                    evidence_id=evidence.evidence_id,
                    code="LYRICS_CONTRACT_MISMATCH",
                    reason="lyrics evidence checksum does not match its frozen generation job",
                )
            )
            continue
        if evidence.status == "UNAVAILABLE":
            l_exclusions.append(
                EvidenceExclusion(
                    evidence_id=evidence.evidence_id,
                    code="LYRICS_EVIDENCE_UNAVAILABLE",
                    reason="unavailable timestamp evidence is not guessed",
                )
            )
            continue
        value = 1.0 if evidence.status == "MATCHED" else -1.0
        if evidence.status == "MATCHED":
            matched_lyrics += 1
        else:
            deviated_lyrics += 1
        l_contributions.append(
            EvidenceContribution(
                evidence_id=evidence.evidence_id,
                relationship="same_model_and_task_bucket",
                weight=1.0,
                normalized_value=value,
                weighted_value=value,
                reason=(
                    "provider timestamped lyrics matched the frozen lyric contract"
                    if value > 0
                    else "provider timestamped lyrics deviated from the frozen lyric contract"
                ),
            )
        )

    lyrics_success_posterior = (matched_lyrics + 2.0) / (
        matched_lyrics + deviated_lyrics + 4.0
    )
    l_score = _clamp(6.0 * (lyrics_success_posterior - 0.5), -3.0, 3.0)
    lyrics_fidelity = RouteEvidenceComponent(
        name="L",
        score=l_score,
        formula=(
            "clamp(6 * ((matched + 2) / "
            "(matched + deviated + 4) - 0.5), -3, 3)"
        ),
        reason=(
            f"same-model same-bucket lyric evidence: {matched_lyrics} matched, "
            f"{deviated_lyrics} deviated, beta prior 2/2"
        ),
        evidence_ids=tuple(item.evidence_id for item in l_contributions),
        contributions=tuple(l_contributions),
        exclusions=tuple(l_exclusions),
    )

    return CandidateRouteEvidenceScore(
        adapter=adapter,
        quality=quality,
        reliability=reliability,
        lyrics_fidelity=lyrics_fidelity,
        total_delta=q_score + r_score + l_score,
    )


def score_candidate_routes(
    *,
    adapters: Iterable[str],
    model_ids_by_adapter: Mapping[str, str | None] | None = None,
    context: RouteTaskContext,
    corpus: RouteEvidenceCorpus,
) -> dict[str, CandidateRouteEvidenceScore]:
    """Score several adapters over the exact same frozen evidence corpus."""

    return {
        adapter: score_candidate_route(
            adapter=adapter,
            model_id=(model_ids_by_adapter or {}).get(adapter),
            context=context,
            evaluations=corpus.evaluations,
            jobs=corpus.jobs,
            lyrics=corpus.lyrics,
        )
        for adapter in adapters
    }


def route_context_from_project(project: Any, run_id: str) -> RouteTaskContext:
    """Adapt the current Pydantic project/run shape without changing its schema."""

    run = _run_by_id(project, run_id)
    return _context_for_run(project, run)


def adapt_project_route_evidence(
    projects: Iterable[Any],
    *,
    evaluation_kind_by_take_id: Mapping[str, EvaluationKind] | None = None,
    fixture_take_ids: frozenset[str] = frozenset(),
    superseded_rules: Sequence[
        SupersededCompilerFailureRule
    ] = DEFAULT_SUPERSEDED_COMPILER_FAILURE_RULES,
) -> RouteEvidenceCorpus:
    """Normalize current ``CreativeProject`` objects into the pure score input.

    ``evaluation_kind_by_take_id`` is the migration seam for a future explicit
    persisted field.  Callers should use it whenever they know an old rating is
    a technical check or fixture.  The fallback only treats attributable API
    generations as aesthetic, and honours explicit non-aesthetic declarations.
    """

    overrides = dict(evaluation_kind_by_take_id or {})
    evaluations: list[TakeEvaluationEvidence] = []
    jobs: list[GenerationJobEvidence] = []
    lyrics: list[LyricsFidelityEvidence] = []

    for project in projects:
        project_jobs = {job.id: job for job in getattr(project, "generation_jobs", ())}
        for take in getattr(project, "takes", ()):
            linked_job = project_jobs.get(getattr(take, "generation_job_id", None))
            fidelity = getattr(take, "lyrics_fidelity", None)
            if fidelity is not None:
                adapter = getattr(take, "adapter", None) or getattr(
                    linked_job, "adapter", ""
                )
                try:
                    fidelity_context = _context_for_run(
                        project,
                        _run_by_id(project, take.run_id),
                    )
                except ValueError:
                    fidelity_context = _fallback_context(project, take.run_id)
                lyrics.append(
                    LyricsFidelityEvidence(
                        evidence_id=f"lyrics-fidelity:{take.id}",
                        take_id=take.id,
                        adapter=adapter,
                        model_id=(
                            getattr(take, "model_id", None)
                            or getattr(linked_job, "model_id", None)
                        ),
                        task_bucket=fidelity_context.task_bucket,
                        status=fidelity.status,
                        contract_bound=bool(
                            linked_job is not None
                            and getattr(linked_job, "lyrics_sha256", None)
                            == fidelity.requested_lyrics_sha256
                            and getattr(take, "provider_job_id", None)
                            == fidelity.provider_audio_id
                        ),
                    )
                )
            evaluation = getattr(take, "evaluation", None)
            if evaluation is None:
                continue
            adapter = getattr(take, "adapter", None) or getattr(linked_job, "adapter", "")
            evidence_id = f"take-evaluation:{take.id}"
            kind = _evaluation_kind(
                take=take,
                adapter=adapter,
                reason=evaluation.reason,
                override=overrides.get(take.id),
                is_fixture=take.id in fixture_take_ids,
            )
            try:
                context = _context_for_run(project, _run_by_id(project, take.run_id))
            except ValueError:
                context = _fallback_context(project, take.run_id)
            evaluations.append(
                TakeEvaluationEvidence(
                    evidence_id=evidence_id,
                    take_id=take.id,
                    adapter=adapter,
                    project_lineage_id=context.project_lineage_id,
                    run_id=take.run_id,
                    creative_contract_sha256=context.creative_contract_sha256,
                    task_bucket=context.task_bucket,
                    score=evaluation.score,
                    favorite=evaluation.favorite,
                    kind=kind,
                    reason=evaluation.reason,
                )
            )

        for job in getattr(project, "generation_jobs", ()):
            try:
                context = _context_for_run(project, _run_by_id(project, job.run_id))
            except ValueError:
                context = _fallback_context(project, job.run_id)
            error = getattr(job, "error", None)
            error_code = getattr(error, "code", None)
            error_message = getattr(error, "message", None)
            ambiguous = bool(getattr(error, "ambiguous_submission", False))
            submitted = getattr(job, "submitted_at", None) is not None
            outcome, outcome_reason = classify_generation_job_outcome(
                adapter=job.adapter,
                status=job.status,
                compiler_version=job.compiler_version,
                submitted=submitted,
                error_code=error_code,
                error_message=error_message,
                ambiguous_submission=ambiguous,
                superseded_rules=superseded_rules,
            )
            jobs.append(
                GenerationJobEvidence(
                    evidence_id=f"generation-job:{job.id}",
                    job_id=job.id,
                    adapter=job.adapter,
                    task_bucket=context.task_bucket,
                    status=job.status,
                    compiler_version=job.compiler_version,
                    submitted=submitted,
                    error_code=error_code,
                    error_message=error_message,
                    ambiguous_submission=ambiguous,
                    outcome=outcome,
                    outcome_reason=outcome_reason,
                    model_id=getattr(job, "model_id", None),
                )
            )

    return RouteEvidenceCorpus(
        evaluations=tuple(evaluations),
        jobs=tuple(jobs),
        lyrics=tuple(lyrics),
    )


def _evaluation_kind(
    *,
    take: Any,
    adapter: str,
    reason: str,
    override: EvaluationKind | None,
    is_fixture: bool,
) -> EvaluationKind:
    if is_fixture:
        return "fixture"
    if override is not None:
        return override
    normalized_reason = (reason or "").strip().lower()
    if any(
        marker.lower() in normalized_reason
        for marker in _EXPLICIT_NON_AESTHETIC_MARKERS
    ):
        return "technical"
    if getattr(take, "origin", None) == "generated_api" and adapter in SUPPORTED_ADAPTERS:
        return "aesthetic"
    return "unknown"


def _run_by_id(project: Any, run_id: str) -> Any:
    run = next((item for item in getattr(project, "runs", ()) if item.id == run_id), None)
    if run is None:
        raise ValueError(f"run {run_id} does not exist in project {project.id}")
    return run


def _context_for_run(project: Any, run: Any) -> RouteTaskContext:
    source = getattr(run, "source_snapshot", None) or project.source
    package = getattr(getattr(run, "outputs", None), "generation_package", None)
    vocals = getattr(package, "vocal_status", None) or source.vocals
    return RouteTaskContext(
        project_lineage_id=project.id,
        run_id=run.id,
        creative_contract_sha256=getattr(run, "creative_contract_sha256", None),
        task_bucket=RouteTaskBucket.from_values(
            vocals=vocals,
            lyrics_language=source.lyrics_language,
            creation_mode=source.creation_mode,
            target_duration_seconds=source.target_duration_seconds,
        ),
    )


def _fallback_context(project: Any, run_id: str) -> RouteTaskContext:
    source = project.source
    return RouteTaskContext(
        project_lineage_id=project.id,
        run_id=run_id,
        creative_contract_sha256=None,
        task_bucket=RouteTaskBucket.from_values(
            vocals=source.vocals,
            lyrics_language=source.lyrics_language,
            creation_mode=source.creation_mode,
            target_duration_seconds=source.target_duration_seconds,
        ),
    )


__all__ = [
    "CandidateRouteEvidenceScore",
    "DEFAULT_SUPERSEDED_COMPILER_FAILURE_RULES",
    "EvidenceContribution",
    "EvidenceExclusion",
    "EvaluationKind",
    "GenerationAdapter",
    "GenerationJobEvidence",
    "LyricsFidelityEvidence",
    "JobOutcome",
    "RouteEvidenceComponent",
    "RouteEvidenceCorpus",
    "RouteTaskBucket",
    "RouteTaskContext",
    "SUPPORTED_ADAPTERS",
    "SupersededCompilerFailureRule",
    "TakeEvaluationEvidence",
    "adapt_project_route_evidence",
    "classify_generation_job_outcome",
    "normalized_take_quality",
    "route_context_from_project",
    "score_candidate_route",
    "score_candidate_routes",
]
