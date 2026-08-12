"""Deterministic evidence for user-led text-plan revisions.

This module deliberately does not call a language model or a music Provider.
It records what the user literally asked to keep/change, makes a small and
explicit scope inference where necessary, and compares only persisted text-plan
surfaces after a child Run finishes.  It never claims that a changed plan made
the resulting audio better.
"""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any

from .models import (
    ChangeManifest,
    ChangeManifestDelta,
    ChangeManifestUnresolved,
    DirectionRun,
    FeedbackInterpretation,
    FeedbackInterpretationItem,
    UserRevisionBasis,
    UserRevisionTargetSurface,
)


SURFACE_ORDER: tuple[UserRevisionTargetSurface, ...] = (
    "creative_direction",
    "lyrics",
    "composition",
    "arrangement",
    "vocal_design",
    "sound_design",
    "generation_handoff",
)

SURFACE_LABELS: dict[UserRevisionTargetSurface, str] = {
    "creative_direction": "创作方向",
    "lyrics": "演唱歌词",
    "composition": "Hook、旋律与曲式",
    "arrangement": "段落编曲",
    "vocal_design": "人声设计",
    "sound_design": "声音设计",
    "generation_handoff": "生成交接",
}

# The vocabulary is intentionally small and inspectable. It provides a scope
# hint, not semantic comprehension; unmatched overall feedback transparently
# falls back to the broad creative-direction surface only.
SURFACE_CUES: dict[UserRevisionTargetSurface, tuple[str, ...]] = {
    "lyrics": (
        "歌词",
        "填词",
        "词句",
        "措辞",
        "文案",
        "现实",
        "真实",
        "场景",
        "细节",
        "比喻",
        "押韵",
        "口语",
        "第一人称",
    ),
    "composition": (
        "hook",
        "副歌记忆点",
        "记忆点",
        "旋律",
        "旋律线",
        "和弦",
        "曲式",
        "主旋律",
    ),
    "arrangement": (
        "编曲",
        "段落",
        "主歌",
        "副歌",
        "bridge",
        "桥段",
        "前奏",
        "间奏",
        "尾奏",
        "推进",
        "能量",
        "起伏",
        "留白",
        "节奏",
        "速度",
        "bpm",
        "配器",
        "鼓",
        "贝斯",
        "高潮",
        "铺垫",
        "动态",
        "密度",
        "爆发",
    ),
    "vocal_design": (
        "人声",
        "演唱",
        "嗓音",
        "咬字",
        "气息",
        "和声",
        "男声",
        "女声",
        "声线",
        "假声",
        "唱腔",
        "vocal",
    ),
    "sound_design": (
        "音色",
        "混音",
        "空间",
        "质感",
        "响度",
        "压缩",
        "低频",
        "高频",
        "失真",
        "rhodes",
        "808",
        "pad",
        "弦乐",
        "合成器",
        "吉他",
        "钢琴",
    ),
    "creative_direction": (
        "主题",
        "故事",
        "情绪",
        "风格",
        "曲风",
        "氛围",
        "调性",
        "叙事",
        "表达",
        "感觉",
        "听感",
    ),
    "generation_handoff": ("提示词", "生成模型", "生成方式"),
}

KEEP_CUES = ("保留", "保持", "维持", "不丢", "别丢", "继续沿用", "不要改", "不要动")
CHANGE_CUES = (
    "改",
    "调整",
    "重写",
    "替换",
    "增加",
    "减少",
    "加强",
    "降低",
    "提升",
    "弱化",
    "删除",
    "去掉",
    "去除",
    "让",
    "希望",
    "需要",
    "必须",
    "不贴",
    "不够",
    "太平",
    "太满",
    "太慢",
    "不自然",
    "陈词滥调",
    "千篇一律",
    "ai味",
    "不要",
)


class RevisionManifestNoEffectError(RuntimeError):
    """No requested target surface changed in the completed text plan."""

    def __init__(self, message: str, *, error_code: str = "REQUESTED_TARGET_NOT_CHANGED"):
        super().__init__(message)
        self.error_code = error_code


def interpret_user_revision(basis: UserRevisionBasis) -> FeedbackInterpretation:
    """Return a stable, inspectable reading of the frozen user instruction."""

    instruction = basis.instruction.strip()
    clauses = _clauses(instruction)
    keep = _dedupe_items(
        FeedbackInterpretationItem(
            text=clause,
            source="user_explicit",
            target_surface=_first_surface_for_text(clause, basis.scope),
        )
        for clause in clauses
        if _is_keep_clause(clause)
    )

    explicit_changes = [clause for clause in clauses if _is_change_clause(clause)]
    targets: list[FeedbackInterpretationItem] = []
    for clause in explicit_changes:
        for surface in _surfaces_for_text(clause, basis.scope):
            targets.append(
                FeedbackInterpretationItem(
                    text=clause,
                    source="user_explicit",
                    target_surface=surface,
                )
            )
    uncertain: list[FeedbackInterpretationItem] = []
    if not targets:
        fallback_surfaces = _surfaces_for_text(instruction, basis.scope)
        for surface in fallback_surfaces:
            targets.append(
                FeedbackInterpretationItem(
                    text=(
                        f"按用户选择的“{SURFACE_LABELS[surface]}”范围处理：{instruction}"
                    ),
                    source="deterministic_inference",
                    target_surface=surface,
                )
            )
        uncertain.append(
            FeedbackInterpretationItem(
                text=(
                    "未识别到可单独拆分的改动动作；结果只会以所列文字表面是否实际变化来确认。"
                ),
                source="deterministic_inference",
                target_surface=None,
            )
        )

    if basis.scope == "overall" and not _matched_any_surface(instruction):
        uncertain.append(
            FeedbackInterpretationItem(
                text=(
                    "没有明确指向歌词、曲式、编曲、人声或声音设计；"
                    "本次仅把创作方向作为可验证目标，不会把其它字段的改动当作完成依据。"
                ),
                source="deterministic_inference",
                target_surface="creative_direction",
            )
        )

    non_goals = [
        FeedbackInterpretationItem(
            text="不把文字方案变化表述为已经改善音频或完成真实试听。",
            source="deterministic_inference",
            target_surface=None,
        )
    ]
    if basis.replacement_lyrics is not None:
        targets = [
            FeedbackInterpretationItem(
                text="采用用户提供的完整新版歌词，并逐行保留。",
                source="deterministic_inference",
                target_surface="lyrics",
            )
        ]
        non_goals.append(
            FeedbackInterpretationItem(
                text="不改写用户提供的完整新版歌词。",
                source="deterministic_inference",
                target_surface="lyrics",
            )
        )

    return FeedbackInterpretation(
        selection_sha256=basis.selection_sha256,
        scope=basis.scope,
        original_feedback=instruction,
        keep=keep,
        change_targets=_dedupe_items(targets),
        non_goals=_dedupe_items(non_goals),
        uncertain=_dedupe_items(uncertain),
    )


def build_change_manifest(
    parent: DirectionRun,
    result: DirectionRun,
    basis: UserRevisionBasis,
    interpretation: FeedbackInterpretation,
) -> ChangeManifest:
    """Compare only the requested text-plan surfaces after a child Run finishes."""

    if interpretation.selection_sha256 != basis.selection_sha256:
        raise RevisionManifestNoEffectError(
            "修改说明与冻结的用户输入不一致；本次不能把文字变化标记为完成。",
            error_code="FEEDBACK_INTERPRETATION_MISMATCH",
        )

    requested = list(interpretation.change_targets)
    requested_by_surface: dict[UserRevisionTargetSurface, list[FeedbackInterpretationItem]] = {}
    for item in requested:
        assert item.target_surface is not None
        requested_by_surface.setdefault(item.target_surface, []).append(item)

    applied: list[ChangeManifestDelta] = []
    unresolved: list[ChangeManifestUnresolved] = []
    for surface in SURFACE_ORDER:
        items = requested_by_surface.get(surface)
        if not items:
            continue
        before, fields, before_excerpt = _surface_snapshot(parent, surface)
        after, _, after_excerpt = _surface_snapshot(result, surface)
        requested_text = "；".join(item.text for item in items)
        if before != after:
            applied.append(
                ChangeManifestDelta(
                    target_surface=surface,
                    requested_text=requested_text,
                    changed_fields=fields,
                    before_excerpt=before_excerpt,
                    after_excerpt=after_excerpt,
                    before_sha256=_sha256(before),
                    after_sha256=_sha256(after),
                )
            )
        else:
            unresolved.append(
                ChangeManifestUnresolved(
                    target_surface=surface,
                    requested_text=requested_text,
                    reason=(
                        "新版在这个目标表面没有可验证的文字差异；"
                        "不会把其它字段的变化算作已经响应。"
                    ),
                )
            )

    for item in interpretation.uncertain:
        unresolved.append(
            ChangeManifestUnresolved(
                target_surface=item.target_surface,
                requested_text=item.text,
                reason="这是范围解释中的不确定项，不能据此声称已完成修改。",
            )
        )

    if not applied:
        labels = "、".join(
            SURFACE_LABELS[surface] for surface in requested_by_surface
        )
        raise RevisionManifestNoEffectError(
            f"你要求调整{labels}，但新版只改变了其它文字字段或没有变化；"
            "本次不会被标记为已按要求修改。请补充想保留和想改变的具体内容后重试。"
        )

    applied_labels = "、".join(SURFACE_LABELS[item.target_surface] for item in applied)
    unresolved_labels = "、".join(
        SURFACE_LABELS[item.target_surface]
        for item in unresolved
        if item.target_surface is not None
    )
    summary = f"已验证文字方案在{applied_labels}发生变化。"
    if unresolved_labels:
        summary += f"{unresolved_labels}仍没有可验证变化或需要进一步说明。"
    summary += "这不是对音频效果的判断，是否更接近期待仍需试听确认。"

    return ChangeManifest(
        selection_sha256=basis.selection_sha256,
        scope=basis.scope,
        requested=requested,
        applied=applied,
        # Parent plan/audio are append-only by architecture; do not pretend
        # that a semantic "keep" phrase itself was proven preserved by a field
        # diff. The user-facing interpretation remains available separately.
        preserved=[
            FeedbackInterpretationItem(
                text="父版本方案与已有音频仍保留，未被本次文字方案覆盖。",
                source="deterministic_inference",
                target_surface=None,
            )
        ],
        unresolved=_dedupe_unresolved(unresolved),
        summary=summary,
    )


def _clauses(text: str) -> list[str]:
    return [part.strip() for part in re.split(r"[，。；！？\n]+", text) if part.strip()]


def _is_keep_clause(clause: str) -> bool:
    return any(token in clause for token in KEEP_CUES)


def _is_change_clause(clause: str) -> bool:
    if any(token in clause for token in ("不要改", "不要动", "不改")):
        return False
    return any(token in clause.lower() for token in CHANGE_CUES)


def _matched_any_surface(text: str) -> bool:
    lowered = text.lower()
    return any(cue in lowered for cues in SURFACE_CUES.values() for cue in cues)


def _surfaces_for_text(
    text: str,
    scope: str,
) -> tuple[UserRevisionTargetSurface, ...]:
    if scope == "lyrics":
        return ("lyrics",)
    if scope == "arrangement":
        return ("arrangement",)
    lowered = text.lower()
    matched = tuple(
        surface
        for surface in SURFACE_ORDER
        if any(cue in lowered for cue in SURFACE_CUES[surface])
    )
    return matched or ("creative_direction",)


def _first_surface_for_text(
    text: str,
    scope: str,
) -> UserRevisionTargetSurface | None:
    return _surfaces_for_text(text, scope)[0] if text else None


def _dedupe_items(
    items: list[FeedbackInterpretationItem] | Any,
) -> list[FeedbackInterpretationItem]:
    seen: set[tuple[str, str, str | None]] = set()
    result: list[FeedbackInterpretationItem] = []
    for item in items:
        key = (item.text, item.source, item.target_surface)
        if key not in seen:
            seen.add(key)
            result.append(item)
    return result


def _dedupe_unresolved(
    items: list[ChangeManifestUnresolved],
) -> list[ChangeManifestUnresolved]:
    seen: set[tuple[str | None, str, str]] = set()
    result: list[ChangeManifestUnresolved] = []
    for item in items:
        key = (item.target_surface, item.requested_text, item.reason)
        if key not in seen:
            seen.add(key)
            result.append(item)
    return result


def _reviewed_lyric_lines(run: DirectionRun) -> list[str]:
    song_plan = run.outputs.song_plan
    if song_plan is None:
        return []
    return [
        line.strip()
        for section in song_plan.sections
        if section.section_type == "vocal"
        for line in section.lyrics
        if line.strip()
    ]


def _surface_snapshot(
    run: DirectionRun,
    surface: UserRevisionTargetSurface,
) -> tuple[str, list[str], str]:
    outputs = run.outputs
    if surface == "lyrics":
        value: object = {"lyrics": _reviewed_lyric_lines(run)}
        fields = ["song_plan.sections[].lyrics"]
    elif surface == "composition":
        song_plan = outputs.song_plan
        value = (
            None
            if song_plan is None
            else {
                "working_title": song_plan.working_title,
                "language": song_plan.language,
                "perspective": song_plan.perspective,
                "core_hook": song_plan.core_hook,
                "structure": song_plan.structure,
                "melodic_strategy": song_plan.melodic_strategy,
                "lyrical_arc": song_plan.lyrical_arc,
                "writing_notes": song_plan.writing_notes,
                "avoid": song_plan.avoid,
            }
        )
        fields = [
            "song_plan.core_hook",
            "song_plan.melodic_strategy",
            "song_plan.structure",
        ]
    elif surface == "arrangement":
        value = {"arrangement": outputs.arrangement}
        fields = ["arrangement[].energy", "arrangement[].sound_actions"]
    elif surface == "vocal_design":
        value = {"vocal_design": outputs.vocal_design}
        fields = ["vocal_design"]
    elif surface == "sound_design":
        value = {"sound_plan": outputs.sound_plan}
        fields = ["sound_plan"]
    elif surface == "generation_handoff":
        value = {"generation_package": outputs.generation_package}
        fields = ["generation_package"]
    else:
        value = {
            "creative_brief": outputs.creative_brief,
            "emotion_profile": outputs.emotion_profile,
            "music_dna": outputs.music_dna,
        }
        fields = ["creative_brief", "emotion_profile", "music_dna"]
    canonical = _canonical(value)
    return canonical, fields, _excerpt(canonical)


def _canonical(value: object) -> str:
    def default(item: object) -> object:
        if hasattr(item, "model_dump"):
            return item.model_dump(mode="json", exclude_none=True)  # type: ignore[union-attr]
        raise TypeError(f"unsupported revision manifest value: {type(item).__name__}")

    return json.dumps(
        value,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
        default=default,
    )


def _sha256(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _excerpt(value: str) -> str:
    compact = re.sub(r"\s+", " ", value).strip() or "（无）"
    return compact if len(compact) <= 800 else compact[:799] + "…"
