"""Small, versioned creative capability packs.

These packs make a narrow user need executable and auditable.  They do not
pretend to hear music and deliberately do not create a new multi-agent role.
"""

from __future__ import annotations

from .models import (
    CreateProjectRequest,
    CreativeSkillPackDirective,
    DirectionOutputs,
    UserRevisionBasis,
)


_LYRIC_REALITY_CUES = (
    "不贴现实", "不贴近现实", "太ai", "ai味", "太 AI", "真实", "现实",
    "生活细节", "具体", "场景", "空泛", "陈词滥调", "俗套",
)
_HOOK_DYNAMIC_CUES = (
    "太平", "记不住", "记忆点", "hook", "副歌", "释放", "爆发",
    "起伏", "动态", "能量", "高潮", "留白", "推进",
)


def select_creative_skill_packs(
    source: CreateProjectRequest,
    *,
    user_revision_basis: UserRevisionBasis | None = None,
) -> list[CreativeSkillPackDirective]:
    """Select only explicitly relevant packs from frozen user-owned text."""

    feedback = user_revision_basis.instruction if user_revision_basis else ""
    source_text = "\n".join(
        value for value in (
            source.inspiration, source.intent, source.lyrics_seed or "",
            source.reference_notes or "", feedback,
        ) if value
    )
    normalized = source_text.lower()
    refs = ["project.source.inspiration", "project.source.intent"]
    if source.lyrics_seed:
        refs.append("project.source.lyrics_seed")
    if user_revision_basis:
        refs.append("run.revision_basis.instruction")
    packs: list[CreativeSkillPackDirective] = []
    lyric_revision = user_revision_basis is not None and (
        user_revision_basis.scope == "lyrics"
        or any(term in normalized for term in ("歌词", "填词", "演唱词"))
    )
    if lyric_revision and any(cue.lower() in normalized for cue in _LYRIC_REALITY_CUES):
        packs.append(
            CreativeSkillPackDirective(
                id="lyric_reality_v1", version="LyricReality-v1", title="歌词真实感",
                trigger_reason="用户要求歌词贴近真实生活、避免空泛或 AI 腔。",
                source_refs=refs,
                prompt_contract=[
                    "仅把用户提供的事实、场景和动作当作事实；其余叙事必须标为 Agent 提案。",
                    "返回 lyric_reality，列出事实锚点、场景锚点、避免的空泛表达和 Hook 的落地方式。",
                    "至少改写一条实际演唱歌词；不得只改方案说明或同义替换。",
                ],
                required_output_paths=["song_plan.sections[].lyrics", "lyric_reality", "song_plan.core_hook"],
                provider_requirement_id="skill-lyric-reality-v1",
                provider_statement="Preserve concrete, user-grounded everyday scene details in the sung lyric and hook; avoid generic destiny, light, forever, and empty romance phrasing unless explicitly supplied.",
            )
        )
    # Capability packs are a response to an expressed revision need, not a
    # hidden first-draft gate.  Terms such as "留白" or "推进" are normal
    # creative vocabulary in an initial instrumental brief; turning them into
    # a MUST-evidence contract before the user has asked for a correction
    # makes ordinary first-generation routes fail for the wrong reason.
    if user_revision_basis is not None and any(
        cue.lower() in normalized for cue in _HOOK_DYNAMIC_CUES
    ):
        packs.append(
            CreativeSkillPackDirective(
                id="hook_dynamic_v1", version="HookDynamic-v1", title="Hook 与动态",
                trigger_reason="用户要求更有记忆点、段落起伏或副歌释放。",
                source_refs=refs,
                prompt_contract=[
                    "返回 hook_dynamic，明确 Hook 首次出现、回归、一次对比段和释放机制。",
                    "人声歌曲的 core_hook、melodic_strategy 与 arrangement.energy/sound_actions 必须互相对应；纯器乐则以反复的主旋律或节奏动机承担同一职责。",
                    "至少一个段落形成清晰留白或能量回撤，并在后续段落回归或释放。",
                ],
                required_output_paths=["arrangement[].energy", "arrangement[].sound_actions", "hook_dynamic"],
                provider_requirement_id="skill-hook-dynamic-v1",
                provider_statement="Make the core hook recur with a clear variation; create one audible contrast through reduced density or silence, then a later energy release using section-specific entrances and exits.",
            )
        )
    return packs


def skill_pack_prompt(packs: list[CreativeSkillPackDirective]) -> str:
    if not packs:
        return ""
    lines = ["Active versioned capability packs (these are required text-plan contracts):"]
    for pack in packs:
        lines.append(f"[{pack.id} / {pack.version}] {pack.trigger_reason}")
        lines.extend(f"- {item}" for item in pack.prompt_contract)
    return "\n".join(lines)


def validate_skill_pack_outputs(
    packs: list[CreativeSkillPackDirective], outputs: DirectionOutputs
) -> None:
    """Fail only a deliberately activated pack whose required text evidence is absent."""

    ids = {pack.id for pack in packs}
    if "lyric_reality_v1" in ids:
        if outputs.song_plan is None or outputs.lyric_reality is None:
            raise ValueError("LyricReality v1 was activated but lyric_reality evidence or a vocal SongPlan is missing")
        if not any(section.lyrics for section in outputs.song_plan.sections if section.section_type == "vocal"):
            raise ValueError("LyricReality v1 requires at least one reviewed sung lyric line")
    if "hook_dynamic_v1" in ids:
        if outputs.hook_dynamic is None:
            raise ValueError("HookDynamic v1 was activated but its text-plan evidence is missing")
        energies = [section.energy for section in outputs.arrangement]
        if not energies or max(energies) - min(energies) < 0.15:
            raise ValueError("HookDynamic v1 requires measurable section energy contrast")
