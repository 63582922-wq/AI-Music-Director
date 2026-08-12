from __future__ import annotations

from collections.abc import Sequence

from .models import (
    ArrangementSection,
    CreateProjectRequest,
    GenerationDurationPlan,
)


VALIDATION_PREVIEW_SECONDS = 30


def build_generation_duration_plan(
    request: CreateProjectRequest,
    arrangement: Sequence[ArrangementSection],
) -> GenerationDurationPlan:
    """Build the creative timing target without selecting a provider.

    The project target stays authoritative even when the Agent proposes pickup,
    overlap, silence or an open ending. Provider feasibility and exact request
    bounds are deliberately deferred to the selected adapter projection.
    """

    project_target = request.target_duration_seconds
    arrangement_seconds = max(
        (section.end_seconds for section in arrangement),
        default=0,
    )
    recommended = project_target
    preview = min(VALIDATION_PREVIEW_SECONDS, project_target)

    rationale = [
        (
            f"项目目标为 {project_target} 秒；"
            f"当前 {len(arrangement)} 个编曲段落覆盖 {arrangement_seconds or project_target} 秒。"
        ),
        "该计划只冻结作品时长意图，不预选音乐模型或将单一供应商能力写入创作结构。",
    ]
    if arrangement_seconds and arrangement_seconds != project_target:
        rationale.append(
            "编曲时间轴与项目目标不一致；这是待审阅的创作差异，不是阻断关卡。"
        )
    rationale.append(
        f"完整作品目标保持 {recommended} 秒；{preview} 秒只是可选的快速试听目标。"
    )
    rationale.append(
        "自动选路后，适配器才核验单次时长、分段、自动时长与费用能力；不兼容时应换路或说明差异。"
    )

    return GenerationDurationPlan(
        project_target_seconds=project_target,
        arrangement_seconds=arrangement_seconds,
        recommended_seconds=recommended,
        preview_seconds=preview,
        section_count=len(arrangement),
        rationale=rationale,
    )
