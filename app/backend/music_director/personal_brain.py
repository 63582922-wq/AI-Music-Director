"""Deterministic, user-correctable personal taste aggregation.

The profile is derived only from persisted human listening evidence.  It does
not listen to audio, call a model, mutate projects, or turn one click into a
permanent preference.  Signals become applicable only after cross-project
repetition or an explicit user confirmation.
"""

from __future__ import annotations

import fcntl
import json
import os
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable
from uuid import uuid4

from .generation_route_evidence import SUPPORTED_ADAPTERS
from .models import (
    CreateProjectRequest,
    PersonalTasteEvidenceSource,
    PersonalTasteProfile,
    PersonalTasteSignal,
    WorkOrderEvidence,
    WorkOrderPreference,
)


PROFILE_VERSION = "personal-taste-profile-v1"
CONTROL_STORE_VERSION = "personal-taste-controls-v1"
_INTERNAL_PROJECT = re.compile(r"(?:系统|验收|测试|fixture)|^E2E\b", re.IGNORECASE)
_TECHNICAL_MARKERS = (
    "只验证文件闭环",
    "仅验证文件闭环",
    "不把静音测试件解释为审美偏好",
    "不把测试件解释为审美偏好",
    "technical verification only",
    "not an aesthetic preference",
)


class PersonalBrainStoreError(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class TasteSignalControl:
    enabled: bool
    reason: str | None
    updated_at: datetime


@dataclass(frozen=True, slots=True)
class _SignalSpec:
    id: str
    dimension: str
    title: str
    statement: str
    boundary: str
    matches: Callable[[PersonalTasteEvidenceSource], bool]


def _contains_any(value: str, markers: tuple[str, ...]) -> bool:
    normalized = value.casefold()
    return any(marker.casefold() in normalized for marker in markers)


def _low_or_unscored(source: PersonalTasteEvidenceSource) -> bool:
    return source.score is None or source.score <= 3


_SIGNAL_SPECS: tuple[_SignalSpec, ...] = (
    _SignalSpec(
        id="dynamic-contrast-v1",
        dimension="dynamic_arc",
        title="关键段落需要更明显的起伏",
        statement=(
            "暂定偏好：保留克制与释放之间的动态层次，在当前作品真正需要的关键转折处"
            "形成可感知的能量、密度、配器或演唱力度变化，避免全曲平均铺开。"
            "具体段落、结构和实现机制完全由当前项目决定；它是可挑战的软偏好，"
            "也不是每首作品都必须做大幅度动态。"
        ),
        boundary="只依据用户在多个真实项目中重复写出的‘太平/没有起伏/情绪不足’；不判断音频是否好听。",
        matches=lambda source: _low_or_unscored(source)
        and _contains_any(
            source.reason,
            (
                "太平",
                "没有起伏",
                "没又任何起伏",
                "没任何起伏",
                "缺少起伏",
                "不够饱满",
                "情绪表达不够",
                "情绪不够",
                "动态不足",
                "不够炸",
                "缺少高潮",
            ),
        ),
    ),
    _SignalSpec(
        id="memorable-chorus-v1",
        dimension="melodic_memory",
        title="副歌的记忆点值得保留",
        statement=(
            "观察：当副歌有清楚、可记住的旋律或节奏动机时，用户更容易指出具体优点；"
            "在证据不足前只作为探索方向，不自动要求每首作品采用同一种 Hook。"
        ),
        boundary="当前只识别用户理由中同时出现的副歌与记忆/打动表述；单项目证据不会自动带入创作。",
        matches=lambda source: "副歌" in source.reason
        and _contains_any(source.reason, ("记忆点", "打动", "最喜欢", "最满意")),
    ),
    _SignalSpec(
        id="piano-melody-v1",
        dimension="instrumental_motif",
        title="钢琴旋律可能是有效的情感锚点",
        statement=(
            "观察：用户曾明确指出钢琴旋律是打动点；在跨项目重复之前，只把它保留为可探索变量，"
            "不把钢琴变成默认配器。"
        ),
        boundary="当前要求用户理由同时出现钢琴、旋律和明确正向表述；单项目证据不会自动带入创作。",
        matches=lambda source: "钢琴" in source.reason
        and "旋律" in source.reason
        and _contains_any(source.reason, ("打动", "喜欢", "最")),
    ),
    _SignalSpec(
        id="vocal-naturalness-v1",
        dimension="vocal_timbre",
        title="人声自然度与声线匹配需要优先检查",
        statement=(
            "暂定偏好：人声作品优先保证声线、咬字和角色一致性；如果模型无法可靠承载，"
            "应把人声方案作为待比较变量，而不是用文字评分冒充已解决。"
        ),
        boundary="只依据用户明确写出的声线、人声自然度、咬字或角色问题；不从物理音频指标推断演唱审美。",
        matches=lambda source: _low_or_unscored(source)
        and _contains_any(
            source.reason,
            ("声线不好", "声线不", "人声不自然", "咬字", "唱腔不", "男女角色"),
        ),
    ),
)


class PersonalTasteControlStore:
    """Small non-secret global control ledger with atomic, process-safe writes."""

    def __init__(self, path: Path | str):
        self.path = Path(path).expanduser().resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.lock_path = self.path.with_suffix(self.path.suffix + ".lock")

    def load(self) -> dict[str, TasteSignalControl]:
        if not self.path.exists():
            return {}
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
            if payload.get("version") != CONTROL_STORE_VERSION:
                raise ValueError("unsupported control store version")
            controls: dict[str, TasteSignalControl] = {}
            for signal_id, raw in payload.get("controls", {}).items():
                controls[str(signal_id)] = TasteSignalControl(
                    enabled=bool(raw["enabled"]),
                    reason=str(raw["reason"]) if raw.get("reason") else None,
                    updated_at=datetime.fromisoformat(str(raw["updated_at"])),
                )
            return controls
        except Exception as exc:
            raise PersonalBrainStoreError("personal taste controls cannot be validated") from exc

    def set(self, signal_id: str, *, enabled: bool, reason: str | None) -> None:
        now = datetime.now(timezone.utc)
        with self.lock_path.open("a+", encoding="utf-8") as lock_file:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
            try:
                controls = self.load()
                controls[signal_id] = TasteSignalControl(
                    enabled=enabled,
                    reason=reason.strip() if reason and reason.strip() else None,
                    updated_at=now,
                )
                payload = {
                    "version": CONTROL_STORE_VERSION,
                    "controls": {
                        key: {
                            "enabled": value.enabled,
                            "reason": value.reason,
                            "updated_at": value.updated_at.astimezone(timezone.utc).isoformat(),
                        }
                        for key, value in sorted(controls.items())
                    },
                }
                temporary = self.path.parent / f".{self.path.name}.{uuid4().hex}.tmp"
                try:
                    temporary.write_text(
                        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                        encoding="utf-8",
                    )
                    os.chmod(temporary, 0o600)
                    os.replace(temporary, self.path)
                finally:
                    if temporary.exists():
                        temporary.unlink()
            finally:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


def _is_internal_title(title: str) -> bool:
    return bool(_INTERNAL_PROJECT.search(title.strip()))


def _is_technical_reason(reason: str) -> bool:
    return _contains_any(reason, _TECHNICAL_MARKERS)


def _collect_sources(projects: Iterable[Any]) -> tuple[list[PersonalTasteEvidenceSource], int]:
    sources: list[PersonalTasteEvidenceSource] = []
    excluded = 0
    for project in projects:
        title = str(project.source.title).strip() or "未命名作品"
        project_internal = _is_internal_title(title)
        jobs = {job.id: job for job in getattr(project, "generation_jobs", ())}
        for take in getattr(project, "takes", ()):
            evaluation = getattr(take, "evaluation", None)
            if evaluation is None:
                continue
            job = jobs.get(getattr(take, "generation_job_id", None))
            adapter = getattr(take, "adapter", None) or getattr(job, "adapter", "")
            reason = str(evaluation.reason or "").strip()
            aesthetic = (
                not project_internal
                and getattr(take, "origin", None) == "generated_api"
                and adapter in SUPPORTED_ADAPTERS
                and bool(reason)
                and not _is_technical_reason(reason)
            )
            if not aesthetic:
                excluded += 1
                continue
            sources.append(
                PersonalTasteEvidenceSource(
                    evidence_id=f"take-evaluation:{take.id}",
                    evidence_kind="take_evaluation",
                    project_id=project.id,
                    project_title=title,
                    take_id=take.id,
                    reason=reason,
                    score=evaluation.score,
                    favorite=evaluation.favorite,
                    created_at=evaluation.created_at,
                )
            )

        if project_internal:
            excluded += len(getattr(project, "take_comparisons", ()))
            excluded += sum(
                1
                for batch in getattr(project, "generation_batches", ())
                if getattr(batch, "selection_reason", None)
            )
            continue
        for comparison in getattr(project, "take_comparisons", ()):
            reason = str(comparison.reason or "").strip()
            if not reason or _is_technical_reason(reason):
                excluded += 1
                continue
            sources.append(
                PersonalTasteEvidenceSource(
                    evidence_id=f"take-comparison:{comparison.id}",
                    evidence_kind="take_comparison",
                    project_id=project.id,
                    project_title=title,
                    take_id=comparison.selected_take_id,
                    reason=reason,
                    created_at=comparison.created_at,
                )
            )
        for batch in getattr(project, "generation_batches", ()):
            reason = str(getattr(batch, "selection_reason", None) or "").strip()
            if not reason:
                continue
            if _is_technical_reason(reason):
                excluded += 1
                continue
            sources.append(
                PersonalTasteEvidenceSource(
                    evidence_id=f"batch-selection:{batch.id}",
                    evidence_kind="batch_selection",
                    project_id=project.id,
                    project_title=title,
                    take_id=batch.selected_take_id,
                    reason=reason,
                    created_at=batch.selected_at or batch.updated_at,
                )
            )
    sources.sort(key=lambda item: (item.created_at, item.evidence_id))
    return sources, excluded


def build_personal_taste_profile(
    projects: Iterable[Any],
    *,
    controls: dict[str, TasteSignalControl] | None = None,
    generated_at: datetime | None = None,
) -> PersonalTasteProfile:
    controls = controls or {}
    sources, excluded = _collect_sources(projects)
    signals: list[PersonalTasteSignal] = []
    for spec in _SIGNAL_SPECS:
        matches = [source for source in sources if spec.matches(source)]
        if not matches:
            continue
        project_count = len({source.project_id for source in matches})
        control = controls.get(spec.id)
        inferred_active = project_count >= 2
        if control is not None and not control.enabled:
            status = "MUTED"
            confidence = "MEDIUM" if project_count >= 3 else "LOW"
        elif control is not None and control.enabled:
            status = "ACTIVE"
            confidence = "USER_CONFIRMED"
        elif inferred_active:
            status = "ACTIVE"
            confidence = "MEDIUM" if project_count >= 3 else "LOW"
        else:
            status = "EVIDENCE_ONLY"
            confidence = "LOW"
        signals.append(
            PersonalTasteSignal(
                id=spec.id,
                dimension=spec.dimension,
                title=spec.title,
                statement=spec.statement,
                status=status,
                confidence=confidence,
                evidence_count=len(matches),
                project_count=project_count,
                sources=matches[:24],
                applied_to_new_runs=status == "ACTIVE",
                control_reason=control.reason if control is not None else None,
                boundary=spec.boundary,
            )
        )
    status_order = {"ACTIVE": 0, "MUTED": 1, "EVIDENCE_ONLY": 2}
    signals.sort(key=lambda signal: (status_order[signal.status], -signal.project_count, signal.id))
    return PersonalTasteProfile(
        generated_at=generated_at or datetime.now(timezone.utc),
        eligible_project_count=len({source.project_id for source in sources}),
        eligible_evidence_count=len(sources),
        excluded_evidence_count=excluded,
        active_signal_count=sum(signal.status == "ACTIVE" for signal in signals),
        signals=signals,
        boundary=(
            "只聚合非测试项目里可归因到真实 API 成品的用户试听评价，以及真实成对/批次选择。"
            "物理指标、文字 Critic、系统验收和文件闭环测试不参与审美推断；所有结论均可停用。"
        ),
    )


def work_order_context_from_profile(
    profile: PersonalTasteProfile,
    *,
    preference_capacity: int,
    evidence_capacity: int,
    request: CreateProjectRequest | None = None,
) -> tuple[list[WorkOrderPreference], list[WorkOrderEvidence]]:
    preferences: list[WorkOrderPreference] = []
    evidence: list[WorkOrderEvidence] = []
    for signal in profile.signals:
        if signal.status != "ACTIVE" or not signal.applied_to_new_runs:
            continue
        if not _signal_is_relevant_to_request(signal.id, request):
            continue
        if len(preferences) >= preference_capacity or len(evidence) >= evidence_capacity:
            break
        source_ids = ", ".join(source.evidence_id for source in signal.sources)
        project_ids = ", ".join(dict.fromkeys(source.project_id for source in signal.sources))
        excerpts = "；".join(f"《{source.project_title}》：{source.reason}" for source in signal.sources)
        preferences.append(
            WorkOrderPreference(
                id=f"personal-brain-{signal.id}"[:120],
                statement=signal.statement,
                source="system_policy",
                challengeable=True,
            )
        )
        evidence.append(
            WorkOrderEvidence(
                id=f"personal-brain-evidence-{signal.id}"[:240],
                source_kind="personal_taste_evidence",
                provenance=(f"用户试听证据 {source_ids}；来源项目 {project_ids}")[:500],
                confidence="user_stated",
                observation=excerpts[:1200],
                boundary=(
                    f"跨 {signal.project_count} 个项目的暂定聚合；只支持可挑战软偏好“{signal.title}”，"
                    "不得覆盖当前项目明确要求，也不得冒充音频语义听评。"
                )[:1200],
            )
        )
    return preferences, evidence


_PIANO_REQUEST_MARKERS = re.compile(
    r"(?:钢琴|琴键|键盘琴?|电钢|rhodes|electric\s+piano|acoustic\s+piano|piano|\bkeys\b)",
    re.IGNORECASE,
)
_HOOK_REQUEST_MARKERS = re.compile(
    r"(?:副歌|记忆点|旋律钩子|抓耳|hook|chorus|refrain)",
    re.IGNORECASE,
)


def _request_creative_text(request: CreateProjectRequest) -> str:
    scalar_fields = (
        request.title,
        request.inspiration,
        request.intent,
        request.vocal_direction,
        request.reference_notes,
    )
    return "\n".join(
        [str(value) for value in scalar_fields if value]
        + [str(value) for value in request.keywords]
        + [str(value) for value in request.style_tags]
    )


def _signal_is_relevant_to_request(
    signal_id: str,
    request: CreateProjectRequest | None,
) -> bool:
    """Admit a global taste signal only when the current project can use it.

    ``None`` deliberately preserves the historical internal/test behavior.
    New and revised Work Orders pass their frozen source request explicitly.
    """

    if request is None:
        return True
    if signal_id == "piano-melody-v1":
        return bool(_PIANO_REQUEST_MARKERS.search(_request_creative_text(request)))
    if signal_id == "memorable-chorus-v1":
        return bool(_HOOK_REQUEST_MARKERS.search(_request_creative_text(request)))
    if signal_id == "vocal-naturalness-v1":
        return not (
            request.creation_mode == "instrumental_music"
            or request.vocals == "instrumental"
        )
    return True


__all__ = [
    "PersonalBrainStoreError",
    "PersonalTasteControlStore",
    "TasteSignalControl",
    "build_personal_taste_profile",
    "work_order_context_from_profile",
]
