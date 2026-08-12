"""Deterministic structural and provider-projection audits for Creative Search."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from itertools import combinations
from typing import Any

from .creative_search import ROLE_CONTRACTS
from .models import (
    CreativeSearchQualityAudit,
    CreativeSearchRound,
    CreativeSearchIntegration,
    DeclaredDifference,
    DifferenceDimension,
    DirectionHypothesis,
    DirectionRun,
    IntegratedSearchCandidate,
    PairwiseDifferenceAudit,
    ProviderProjectionAudit,
    SearchRole,
    SEARCH_ROLES,
)


MINIMUM_STRUCTURAL_DIFFERENCES = 3
DIMENSIONS: tuple[DifferenceDimension, ...] = (
    "arrangement",
    "harmony",
    "rhythm",
    "instrumentation",
    "vocal_persona",
    "production",
)


def integrate_search_hypotheses(
    hypotheses: list[DirectionHypothesis],
    quality_audit: CreativeSearchQualityAudit,
) -> CreativeSearchIntegration:
    """Preserve candidate identities and tradeoffs without auto-selecting or averaging them."""

    by_role = {hypothesis.role: hypothesis for hypothesis in hypotheses}
    candidates = []
    for role in SEARCH_ROLES:
        hypothesis = by_role[role]
        candidates.append(
            IntegratedSearchCandidate(
                role=role,
                run_id=hypothesis.run_id,
                thesis=hypothesis.thesis,
                differentiated_dimensions=[
                    difference.dimension for difference in hypothesis.declared_differences
                ],
                tradeoff=(
                    f"Risk: {ROLE_CONTRACTS[role]['risk']} Expected learning: "
                    f"{ROLE_CONTRACTS[role]['expected_learning']}"
                ),
            )
        )
    tensions = [
        (
            f"{pair.left_role} vs {pair.right_role}: preserve the choice across "
            f"{', '.join(pair.differing_dimensions)} until blind review."
        )
        for pair in quality_audit.pairwise
    ]
    return CreativeSearchIntegration(
        candidates=candidates,
        unresolved_tensions=tensions,
        selection_rule=(
            "Do not average candidates or auto-select by text score. Compare provider-projectable differences "
            "blindly, then require an explicit human selection reason."
        ),
        evidence_boundary=(
            "This integration compares structured text directions only. It does not prove audible quality, "
            "generation success, or user preference."
        ),
    )


def declared_dimensions(hypothesis: DirectionHypothesis) -> frozenset[DifferenceDimension]:
    """Return structured declarations only; wording similarity is never inferred."""

    return frozenset(difference.dimension for difference in hypothesis.declared_differences)


def _normalized(value: str) -> str:
    return " ".join(value.casefold().split())


def direction_signature(run: DirectionRun) -> dict[DifferenceDimension, Any]:
    """Extract auditable decisions from typed outputs instead of generated prose similarity."""

    outputs = run.outputs
    dna = outputs.music_dna
    vocal = outputs.vocal_design
    sound = outputs.sound_plan
    return {
        "arrangement": [
            {
                "name": _normalized(section.name),
                "function": _normalized(section.narrative_function),
                "energy_band": round(section.energy * 4),
                "actions": sorted(_normalized(action) for action in section.sound_actions),
            }
            for section in outputs.arrangement
        ],
        "harmony": _normalized(dna.key_mode) if dna else "missing",
        "rhythm": {
            "bpm": dna.bpm if dna else None,
            "meter": _normalized(dna.meter) if dna else "missing",
        },
        "instrumentation": sorted(
            {_normalized(item) for item in (dna.instrumentation if dna else [])}
        ),
        "vocal_persona": (
            {
                "role": _normalized(vocal.voice_role),
                "character": _normalized(vocal.character),
                "delivery": _normalized(vocal.delivery),
                "harmony": _normalized(vocal.harmony_strategy),
            }
            if vocal
            else "instrumental_or_unresolved"
        ),
        "production": {
            "texture": sorted({_normalized(item) for item in (dna.texture if dna else [])}),
            "mix_perspective": _normalized(dna.mix_perspective) if dna else "missing",
            "spatial": _normalized(sound.spatial_strategy) if sound else "missing",
            "dynamic": _normalized(sound.dynamic_strategy) if sound else "missing",
        },
    }


def _structurally_different(
    dimension: DifferenceDimension,
    left: Any,
    right: Any,
) -> bool:
    if dimension == "rhythm":
        left_bpm = left.get("bpm")
        right_bpm = right.get("bpm")
        return left.get("meter") != right.get("meter") or (
            isinstance(left_bpm, int)
            and isinstance(right_bpm, int)
            and abs(left_bpm - right_bpm) >= 8
        )
    if dimension == "instrumentation":
        left_set, right_set = set(left), set(right)
        if left_set == right_set:
            return False
        union = left_set | right_set
        similarity = len(left_set & right_set) / len(union) if union else 1.0
        return similarity <= 0.66 or abs(len(left_set) - len(right_set)) >= 2
    return left != right


def differing_dimensions(
    left: DirectionRun,
    right: DirectionRun,
) -> list[DifferenceDimension]:
    left_signature = direction_signature(left)
    right_signature = direction_signature(right)
    return [
        dimension
        for dimension in DIMENSIONS
        if _structurally_different(
            dimension,
            left_signature[dimension],
            right_signature[dimension],
        )
    ]


def _render(value: Any) -> str:
    rendered = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return rendered[:1200]


def _projection(
    *,
    role: SearchRole,
    run: DirectionRun,
    dimension: DifferenceDimension,
    adapter: str,
) -> ProviderProjectionAudit:
    package = run.outputs.generation_package
    vocal_required = bool(package and package.vocal_status == "required")
    paths: list[str]
    reason: str
    if adapter == "eleven_music":
        if dimension == "arrangement" and vocal_required:
            paths = ["request_payload.composition_plan.chunks"]
            reason = "The Eleven vocal compiler binds typed arrangement timing to composition chunks."
        elif dimension == "vocal_persona" and not vocal_required:
            paths = []
            reason = "This direction forbids or does not resolve vocals, so no vocal control is projected."
        elif vocal_required:
            paths = ["request_payload.composition_plan.chunks[].positive_styles"]
            reason = "The Eleven vocal compiler projects this decision into frozen chunk styles."
        elif _instrumental_prompt_contains(run, dimension):
            paths = ["request_payload.prompt"]
            reason = (
                "The exact frozen instrumental prompt contains auditable markers for this "
                "typed decision."
            )
        else:
            paths = []
            reason = (
                "The Eleven instrumental compiler only forwards prompt_en, and this "
                "direction's frozen prompt does not preserve the typed decision."
            )
    else:
        if dimension == "arrangement":
            if _instrumental_prompt_contains(run, dimension):
                paths = ["request_payload.prompt"]
                reason = "The frozen prompt explicitly preserves typed arrangement markers."
            else:
                paths = []
                reason = (
                    "The MiniMax compiler does not ingest typed arrangement sections, and "
                    "the frozen prompt does not preserve them."
                )
        elif dimension == "vocal_persona" and not vocal_required:
            paths = []
            reason = "This direction has no provider-facing vocal persona."
        elif dimension == "vocal_persona":
            paths = ["request_payload.prompt", "request_payload.lyrics"]
            reason = "MiniMax binds vocal direction to the frozen prompt and sectioned lyrics."
        else:
            paths = ["request_payload.prompt"]
            reason = "MiniMax projects the typed Music DNA or production direction into the frozen prompt."
    return ProviderProjectionAudit(
        role=role,
        run_id=run.id,
        adapter=adapter,  # type: ignore[arg-type]
        dimension=dimension,
        status="PROJECTABLE" if paths else "UNSUPPORTED",
        provider_paths=paths,
        reason=reason,
    )


def _instrumental_prompt_contains(
    run: DirectionRun,
    dimension: DifferenceDimension,
) -> bool:
    """Prove prompt-only projection from frozen text instead of assuming it."""

    package = run.outputs.generation_package
    if package is None:
        return False
    prompt = _normalized(package.prompt_en)
    dna = run.outputs.music_dna
    if dimension == "arrangement":
        markers = [_normalized(section.name) for section in run.outputs.arrangement]
        return bool(markers) and sum(marker in prompt for marker in markers) >= min(2, len(markers))
    if dna is None:
        return False
    if dimension == "harmony":
        return _normalized(dna.key_mode) in prompt
    if dimension == "rhythm":
        return str(dna.bpm) in prompt and _normalized(dna.meter) in prompt
    if dimension == "instrumentation":
        markers = [_normalized(item) for item in dna.instrumentation]
        required = max(1, (len(markers) + 1) // 2)
        return sum(marker in prompt for marker in markers) >= required
    if dimension == "production":
        markers = [
            *[_normalized(item) for item in dna.texture],
            _normalized(dna.dynamic_arc),
            _normalized(dna.mix_perspective),
        ]
        return any(marker and marker in prompt for marker in markers)
    return False


def build_hypothesis(
    search_round: CreativeSearchRound,
    run: DirectionRun,
    *,
    core_run: DirectionRun,
) -> DirectionHypothesis:
    role = run.search_role
    if role is None:
        raise ValueError("search run is missing its role lineage")
    signature = direction_signature(run)
    baseline = direction_signature(core_run)
    dimensions = list(DIMENSIONS) if role == "core" else differing_dimensions(core_run, run)
    differences: list[DeclaredDifference] = []
    for dimension in dimensions:
        projections = [
            projection
            for adapter in ("eleven_music", "minimax_music")
            if (
                projection := _projection(
                    role=role,
                    run=run,
                    dimension=dimension,
                    adapter=adapter,
                )
            ).status
            == "PROJECTABLE"
        ]
        differences.append(
            DeclaredDifference(
                dimension=dimension,
                baseline_value=(
                    "frozen_source_brief" if role == "core" else _render(baseline[dimension])
                ),
                candidate_value=_render(signature[dimension]),
                rationale=(
                    "This typed output establishes the core comparison baseline."
                    if role == "core"
                    else "The typed output crosses the structural threshold against the core direction."
                ),
                provider_projection_paths=[
                    f"{projection.adapter}:{path}"
                    for projection in projections
                    for path in projection.provider_paths
                ],
            )
        )
    contract = ROLE_CONTRACTS[role]
    creative_brief = run.outputs.creative_brief
    thesis = (
        creative_brief.emotional_thesis
        if creative_brief is not None
        else str(contract["objective"])
    )
    return DirectionHypothesis(
        search_round_id=search_round.id,
        run_id=run.id,
        role=role,
        thesis=thesis,
        assumptions_challenged=list(contract["must_do"]),
        risk_statement=str(contract["risk"]),
        expected_learning=str(contract["expected_learning"]),
        declared_differences=differences,
    )


def audit_search_round(
    search_round: CreativeSearchRound,
    runs_by_role: dict[SearchRole, DirectionRun],
    *,
    audited_at: datetime | None = None,
) -> tuple[list[DirectionHypothesis], CreativeSearchQualityAudit]:
    """Audit all six pairs and every declared provider projection deterministically."""

    now = audited_at or datetime.now(timezone.utc)
    missing = [role for role in search_round.roles_required if role not in runs_by_role]
    if missing:
        return [], CreativeSearchQualityAudit(
            status="FAILED",
            issues=[f"missing succeeded role: {role}" for role in missing],
            audited_at=now,
        )

    pairwise: list[PairwiseDifferenceAudit] = []
    issues: list[str] = []
    for left_role, right_role in combinations(search_round.roles_required, 2):
        left = runs_by_role[left_role]
        right = runs_by_role[right_role]
        dimensions = differing_dimensions(left, right)
        passed = len(dimensions) >= MINIMUM_STRUCTURAL_DIFFERENCES
        if not passed:
            issues.append(
                f"{left_role} vs {right_role}: {len(dimensions)} structural differences; 3 required"
            )
        pairwise.append(
            PairwiseDifferenceAudit(
                left_role=left_role,
                right_role=right_role,
                differing_dimensions=dimensions,
                evidence={
                    dimension: "typed output differs beyond the dimension threshold"
                    for dimension in dimensions
                },
                passed=passed,
            )
        )

    core = runs_by_role["core"]
    hypotheses = [
        build_hypothesis(search_round, runs_by_role[role], core_run=core)
        for role in search_round.roles_required
    ]
    projections = [
        _projection(
            role=hypothesis.role,
            run=runs_by_role[hypothesis.role],
            dimension=difference.dimension,
            adapter=adapter,
        )
        for hypothesis in hypotheses
        for difference in hypothesis.declared_differences
        for adapter in ("eleven_music", "minimax_music")
    ]
    return hypotheses, CreativeSearchQualityAudit(
        status="PASSED" if not issues else "FAILED",
        pairwise=pairwise,
        provider_projections=projections,
        issues=issues,
        audited_at=now,
    )


def projectable_dimensions_for_role(
    audit: CreativeSearchQualityAudit,
    *,
    role: SearchRole,
    adapter: str,
) -> frozenset[DifferenceDimension]:
    return frozenset(
        projection.dimension
        for projection in audit.provider_projections
        if projection.role == role
        and projection.adapter == adapter
        and projection.status == "PROJECTABLE"
    )
