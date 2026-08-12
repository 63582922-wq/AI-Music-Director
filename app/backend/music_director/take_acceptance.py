"""Four-layer acceptance derived from contracts, physical media, evidence, and user verdict."""

from __future__ import annotations

from datetime import datetime

from .media_health import FileAudit
from .models import (
    AssessTakeRequest,
    CreativeProject,
    DirectionRun,
    GenerationTake,
    TakeAcceptanceAssessment,
    TakeAcceptanceCriterion,
    WorkAcceptanceRubric,
)


class TakeAcceptanceContractError(ValueError):
    pass


def build_take_acceptance(
    *,
    project: CreativeProject,
    run: DirectionRun,
    take: GenerationTake,
    rubric: WorkAcceptanceRubric,
    work_order_sha256: str,
    media_audit: FileAudit,
    request: AssessTakeRequest,
    assessment_id: str,
    created_at: datetime,
    updated_at: datetime,
) -> TakeAcceptanceAssessment:
    rubric_by_id = {criterion.id: criterion for criterion in rubric.criteria}
    reviews = {review.criterion_id: review for review in request.reviews}
    unknown = sorted(set(reviews) - set(rubric_by_id))
    if unknown:
        raise TakeAcceptanceContractError(
            f"acceptance review references unknown criteria: {', '.join(unknown)}"
        )
    markers = {
        marker.id: marker
        for marker in project.audio_evidence
        if marker.take_id == take.id
    }
    criteria: list[TakeAcceptanceCriterion] = []

    criteria.append(
        TakeAcceptanceCriterion(
            criterion_id="physical-file",
            layer="physical",
            dimension="实体媒体",
            requirement="登记文件必须存在、大小与 checksum 一致，并且仍可解码。",
            hard_failure=True,
            status="PASS" if media_audit.status == "READY" else "FAIL",
            rationale=media_audit.reason,
            source="deterministic",
        )
    )

    for criterion in rubric.criteria:
        if criterion.id == "duration-target":
            actual = take.duration_seconds
            target = project.source.target_duration_seconds
            tolerance = max(3.0, target * 0.1)
            passed = actual is not None and abs(actual - target) <= tolerance
            criteria.append(
                TakeAcceptanceCriterion(
                    criterion_id=criterion.id,
                    layer=criterion.layer,
                    dimension=criterion.dimension,
                    requirement=criterion.requirement,
                    hard_failure=criterion.hard_failure,
                    status="PASS" if passed else "FAIL",
                    rationale=(
                        f"物理时长 {actual:.3f}s，目标 {target}s，允许偏差 ±{tolerance:.1f}s。"
                        if actual is not None
                        else "Take 没有可用的物理时长。"
                    ),
                    source="deterministic",
                )
            )
            continue
        if criterion.id == "originality-rights":
            criteria.append(
                TakeAcceptanceCriterion(
                    criterion_id=criterion.id,
                    layer=criterion.layer,
                    dimension=criterion.dimension,
                    requirement=criterion.requirement,
                    hard_failure=criterion.hard_failure,
                    status="PASS" if request.rights_and_delivery_confirmed else "FAIL",
                    rationale=(
                        "用户确认本次交付所用材料与权利边界。"
                        if request.rights_and_delivery_confirmed
                        else "尚未确认本次交付的材料与权利边界。"
                    ),
                    source="human_review",
                )
            )
            continue
        if criterion.id == "lyrics-completeness":
            package = run.outputs.generation_package
            lyric_content = package.lyric_content if package else None
            passed = bool(run.outputs.song_plan and lyric_content and lyric_content.strip())
            criteria.append(
                TakeAcceptanceCriterion(
                    criterion_id=criterion.id,
                    layer=criterion.layer,
                    dimension=criterion.dimension,
                    requirement=criterion.requirement,
                    hard_failure=criterion.hard_failure,
                    status="PASS" if passed else "FAIL",
                    rationale=(
                        "冻结方向包含通过领域质量门的完整歌词与供应商交接文本。"
                        if passed
                        else "冻结方向没有可核验的完整歌词交接文本。"
                    ),
                    source="direction_contract",
                )
            )
            continue

        review = reviews.get(criterion.id)
        if review is None:
            criteria.append(
                TakeAcceptanceCriterion(
                    criterion_id=criterion.id,
                    layer=criterion.layer,
                    dimension=criterion.dimension,
                    requirement=criterion.requirement,
                    hard_failure=criterion.hard_failure,
                    status="NEEDS_REVIEW",
                    rationale="尚未基于实际音频提交这一项人工判断。",
                    source="human_review",
                )
            )
            continue
        missing_markers = [marker_id for marker_id in review.evidence_marker_ids if marker_id not in markers]
        if missing_markers:
            raise TakeAcceptanceContractError(
                f"criterion {criterion.id} references evidence outside this Take"
            )
        requires_audio_marker = criterion.layer in {"creative", "music"} or criterion.evidence_required == "audio_review"
        if review.status in {"PASS", "FAIL"} and requires_audio_marker and not review.evidence_marker_ids:
            raise TakeAcceptanceContractError(
                f"criterion {criterion.id} requires time-bounded audio evidence"
            )
        criteria.append(
            TakeAcceptanceCriterion(
                criterion_id=criterion.id,
                layer=criterion.layer,
                dimension=criterion.dimension,
                requirement=criterion.requirement,
                hard_failure=criterion.hard_failure,
                status=review.status,
                rationale=review.rationale,
                evidence_marker_ids=review.evidence_marker_ids,
                source="human_review",
            )
        )

    criteria.append(
        TakeAcceptanceCriterion(
            criterion_id="user-decision",
            layer="user",
            dimension="最终裁决",
            requirement="用户必须基于实际试听明确接受或拒绝；模型和总分不能代替。",
            hard_failure=False,
            status=(
                "PASS"
                if request.user_verdict == "ACCEPT"
                else "FAIL"
                if request.user_verdict == "REJECT"
                else "NEEDS_REVIEW"
            ),
            rationale=request.user_reason or "用户尚未完成最终裁决。",
            source="human_review",
        )
    )

    if any(item.hard_failure and item.status == "FAIL" for item in criteria):
        overall = "BLOCKED"
    elif request.user_verdict == "REJECT" or any(item.status == "FAIL" for item in criteria):
        overall = "REJECTED"
    elif any(item.status == "NEEDS_REVIEW" for item in criteria):
        overall = "NEEDS_REVIEW"
    elif request.user_verdict == "ACCEPT":
        overall = "ACCEPTED"
    else:
        overall = "NEEDS_REVIEW"

    return TakeAcceptanceAssessment(
        id=assessment_id,
        project_id=project.id,
        take_id=take.id,
        run_id=run.id,
        work_order_sha256=work_order_sha256,
        criteria=criteria,
        user_verdict=request.user_verdict,
        user_reason=request.user_reason,
        overall_status=overall,
        created_at=created_at,
        updated_at=updated_at,
    )


__all__ = ["TakeAcceptanceContractError", "build_take_acceptance"]
