"""Provider-neutral generation contracts shared by pure music compilers.

This module intentionally imports neither the persisted project models nor a
provider adapter.  ``generation_projection`` is the only production bridge
allowed to read a ``DirectionRun`` and compile these immutable contracts.
Provider compilers consume only ``MusicGenerationIntent`` plus route/billing
parameters, which prevents a second set of creative facts from bypassing the
reviewed intent.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable, Sequence
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


ProjectionStatus = Literal["DIRECT", "COMPILED", "APPROXIMATE", "UNSUPPORTED"]
ProjectionCriticality = Literal["MUST", "SHOULD", "OPTIONAL"]
ProjectionSurface = Literal[
    "provider_creative",
    "local_policy",
    "post_generation_evidence",
]
ProjectionBudgetOutcome = Literal[
    "not_applicable",
    "kept",
    "compressed",
    "dropped",
]


class GenerationContractModel(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        str_strip_whitespace=True,
    )


class GenerationRequirement(GenerationContractModel):
    id: str = Field(min_length=1, max_length=160)
    statement: str = Field(min_length=1, max_length=2000)
    source_refs: tuple[str, ...] = ()
    enforcement_surface: ProjectionSurface
    criticality: ProjectionCriticality
    approximation_allowed: bool = False


class GenerationLyricSection(GenerationContractModel):
    id: str = Field(min_length=1, max_length=120)
    order: int = Field(ge=0)
    name: str = Field(min_length=1, max_length=240)
    role: Literal[
        "verse",
        "pre_chorus",
        "chorus",
        "bridge",
        "intro",
        "interlude",
        "solo",
        "outro",
        "instrumental",
        "other",
    ]
    section_type: Literal["vocal", "instrumental"]
    purpose: str = Field(default="", max_length=1200)
    lyrics: tuple[str, ...] = Field(default=(), max_length=100)
    vocal_delivery: str = Field(default="", max_length=1200)

    @model_validator(mode="after")
    def lyrics_match_type(self) -> "GenerationLyricSection":
        if self.section_type == "vocal" and not self.lyrics:
            raise ValueError("vocal intent sections require reviewed lyrics")
        if self.section_type == "instrumental" and self.lyrics:
            raise ValueError("instrumental intent sections cannot contain lyrics")
        return self


class GenerationLyricsContract(GenerationContractModel):
    decision: Literal["none", "reviewed_song_plan"]
    language: str | None = None
    origin: Literal["user_provided", "agent_original", "mixed"] | None = None
    song_plan_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    source_lyrics_sha256: str | None = Field(
        default=None,
        pattern=r"^[0-9a-f]{64}$",
    )
    sections: tuple[GenerationLyricSection, ...] = ()
    provider_rewrite_allowed: Literal[False] = False
    preservation_boundary: str = Field(min_length=3, max_length=1200)

    @model_validator(mode="after")
    def reviewed_fields_are_atomic(self) -> "GenerationLyricsContract":
        reviewed = self.decision == "reviewed_song_plan"
        required = (self.language, self.origin, self.song_plan_sha256)
        if reviewed and (any(value is None for value in required) or not self.sections):
            raise ValueError("reviewed lyrics require metadata and section snapshots")
        if not reviewed and (any(value is not None for value in required) or self.sections):
            raise ValueError("instrumental intent cannot claim reviewed lyrics")
        section_ids = [section.id for section in self.sections]
        if len(section_ids) != len(set(section_ids)):
            raise ValueError("lyric intent section IDs must be unique")
        if [section.order for section in self.sections] != list(range(len(self.sections))):
            raise ValueError("lyric intent sections must use contiguous order")
        return self


class MusicIdentityIntent(GenerationContractModel):
    genre: str = Field(min_length=1, max_length=1200)
    # This is the reviewed creative pulse, not a provider capability bound.
    bpm: int = Field(gt=0)
    key_mode: str = Field(min_length=1, max_length=500)
    meter: str = Field(min_length=1, max_length=120)
    texture: tuple[str, ...] = Field(default=(), max_length=24)
    instrumentation: tuple[str, ...] = Field(default=(), max_length=32)
    dynamic_arc: str = Field(default="", max_length=2000)
    mix_perspective: str = Field(default="", max_length=2000)


class SectionGenerationIntent(GenerationContractModel):
    id: str = Field(min_length=1, max_length=120)
    order: int = Field(ge=0)
    name: str = Field(min_length=1, max_length=240)
    role: Literal[
        "verse",
        "pre_chorus",
        "chorus",
        "bridge",
        "intro",
        "interlude",
        "solo",
        "outro",
        "instrumental",
        "other",
    ]
    start_ms: int = Field(ge=0)
    end_ms: int = Field(gt=0)
    energy: float = Field(ge=0, le=1)
    narrative_function: str = Field(min_length=1, max_length=1600)
    sound_actions: tuple[str, ...] = Field(min_length=1, max_length=24)
    lyric_section_ids: tuple[str, ...] = Field(default=(), max_length=30)
    vocal_delivery: str = Field(default="", max_length=1600)

    @model_validator(mode="after")
    def end_follows_start(self) -> "SectionGenerationIntent":
        if self.end_ms <= self.start_ms:
            raise ValueError("intent section end must follow start")
        return self


class VocalGenerationIntent(GenerationContractModel):
    decision: Literal["required", "forbidden"]
    voice_role: str = Field(default="", max_length=800)
    character: str = Field(default="", max_length=1600)
    vocal_range: str = Field(default="", max_length=500)
    delivery: str = Field(default="", max_length=2000)
    harmony_strategy: str = Field(default="", max_length=1600)
    processing: tuple[str, ...] = Field(default=(), max_length=24)
    pronunciation_notes: tuple[str, ...] = Field(default=(), max_length=24)
    avoid: tuple[str, ...] = Field(default=(), max_length=24)
    source_direction: str = Field(default="", max_length=1200)


class SoundGenerationIntent(GenerationContractModel):
    foreground: tuple[str, ...] = Field(default=(), max_length=24)
    midground: tuple[str, ...] = Field(default=(), max_length=24)
    background: tuple[str, ...] = Field(default=(), max_length=24)
    spatial_strategy: str = Field(default="", max_length=2000)
    dynamic_strategy: str = Field(default="", max_length=2000)
    mix_notes: tuple[str, ...] = Field(default=(), max_length=32)
    avoid: tuple[str, ...] = Field(default=(), max_length=24)


class GenerationRevisionDirective(GenerationContractModel):
    id: str = Field(min_length=1, max_length=160)
    evidence_refs: tuple[str, ...] = ()
    problem_statement: str = Field(min_length=1, max_length=2000)
    preserve: tuple[str, ...] = Field(default=(), max_length=16)
    change: tuple[str, ...] = Field(default=(), max_length=16)
    unconfirmed_hypotheses: tuple[str, ...] = Field(default=(), max_length=16)


class MusicGenerationIntent(GenerationContractModel):
    version: Literal["music-generation-intent-v2"] = "music-generation-intent-v2"
    project_id: str
    run_id: str
    source_revision: int = Field(ge=1)
    input_brief_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    delivery_target: str = Field(min_length=1, max_length=2000)
    target_duration_ms: int = Field(gt=0)
    creative_goal: str = Field(min_length=1, max_length=5000)
    creative_summary_zh: str = Field(default="", max_length=5000)
    creative_summary_en: str = Field(default="", max_length=5000)
    requirements: tuple[GenerationRequirement, ...]
    vocal: VocalGenerationIntent
    lyrics: GenerationLyricsContract
    identity: MusicIdentityIntent
    sections: tuple[SectionGenerationIntent, ...] = Field(min_length=1)
    sound: SoundGenerationIntent
    emotional_causality: tuple[str, ...] = Field(default=(), max_length=32)
    allowed_approximations: tuple[str, ...] = Field(default=(), max_length=32)
    prohibited: tuple[str, ...] = Field(default=(), max_length=64)
    open_variables: tuple[str, ...] = Field(default=(), max_length=32)
    unresolved_decisions: tuple[str, ...] = Field(default=(), max_length=32)
    evidence_refs: tuple[str, ...] = Field(default=(), max_length=64)
    revision_directives: tuple[GenerationRevisionDirective, ...] = Field(
        default=(),
        max_length=16,
    )

    @model_validator(mode="after")
    def intent_is_self_contained_and_ordered(self) -> "MusicGenerationIntent":
        if self.vocal.decision == "required" and self.lyrics.decision != "reviewed_song_plan":
            raise ValueError("required vocals need reviewed lyric snapshots")
        if self.vocal.decision == "forbidden" and self.lyrics.decision != "none":
            raise ValueError("instrumental intent cannot carry reviewed lyrics")
        ids = [section.id for section in self.sections]
        if len(ids) != len(set(ids)):
            raise ValueError("intent section IDs must be unique")
        if [section.order for section in self.sections] != list(range(len(self.sections))):
            raise ValueError("intent sections must use contiguous order")
        # Section timestamps preserve the Agent's creative form, including
        # pickup, silence, overlap, asynchronous layers and open endings. A
        # selected provider adapter may later compile or reject that timing;
        # the provider-neutral contract must not pre-shape every work into one
        # adapter's contiguous chunk model.
        requirement_ids = [requirement.id for requirement in self.requirements]
        if len(requirement_ids) != len(set(requirement_ids)):
            raise ValueError("generation requirement IDs must be unique")
        lyric_ids = {section.id for section in self.lyrics.sections}
        linked = [item for section in self.sections for item in section.lyric_section_ids]
        if set(linked) != lyric_ids or len(linked) != len(set(linked)):
            raise ValueError("every lyric section must link to exactly one intent section")
        return self

    @property
    def vocal_decision(self) -> Literal["required", "forbidden"]:
        return self.vocal.decision

    @property
    def lyrics_contract(self) -> GenerationLyricsContract:
        """Compatibility name retained for the current API response."""

        return self.lyrics


class IntentProjectionCoverage(GenerationContractModel):
    intent_path: str = Field(min_length=1, max_length=500)
    criticality: ProjectionCriticality
    enforcement_surface: Literal["provider_creative"] = "provider_creative"
    source_value_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    status: ProjectionStatus
    provider_paths: tuple[str, ...] = Field(default=(), max_length=16)
    reason: str = Field(min_length=1, max_length=1200)
    budget_outcome: ProjectionBudgetOutcome = "not_applicable"

    @model_validator(mode="after")
    def paths_match_status(self) -> "IntentProjectionCoverage":
        if self.status == "UNSUPPORTED" and self.provider_paths:
            raise ValueError("unsupported coverage cannot claim provider paths")
        if self.status != "UNSUPPORTED" and not self.provider_paths:
            raise ValueError("projected coverage requires provider paths")
        if self.budget_outcome == "dropped" and self.status != "UNSUPPORTED":
            raise ValueError("dropped prompt atoms must be unsupported")
        return self


class ProjectionLossReport(GenerationContractModel):
    version: Literal["provider-projection-loss-v1"] = "provider-projection-loss-v1"
    blocking_paths: tuple[str, ...] = ()
    approximate_paths: tuple[str, ...] = ()
    unsupported_paths: tuple[str, ...] = ()
    compressed_paths: tuple[str, ...] = ()
    dropped_paths: tuple[str, ...] = ()

    @property
    def passed(self) -> bool:
        return not self.blocking_paths


def contract_sha256(value: Any) -> str:
    if isinstance(value, BaseModel):
        value = value.model_dump(mode="json")
    rendered = json.dumps(
        value,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(rendered.encode("utf-8")).hexdigest()


def coverage_item(
    *,
    intent_path: str,
    value: Any,
    criticality: ProjectionCriticality,
    status: ProjectionStatus,
    provider_paths: Sequence[str] = (),
    reason: str,
    budget_outcome: ProjectionBudgetOutcome = "not_applicable",
) -> IntentProjectionCoverage:
    return IntentProjectionCoverage(
        intent_path=intent_path,
        criticality=criticality,
        source_value_sha256=contract_sha256(value),
        status=status,
        provider_paths=tuple(provider_paths),
        reason=reason,
        budget_outcome=budget_outcome,
    )


def projection_loss_report(
    intent: MusicGenerationIntent,
    coverage: Iterable[IntentProjectionCoverage],
) -> ProjectionLossReport:
    items = tuple(coverage)
    by_path = {item.intent_path: item for item in items}
    blockers: list[str] = []

    for item in items:
        if (
            item.enforcement_surface == "provider_creative"
            and item.criticality == "MUST"
            and (
                item.status == "UNSUPPORTED"
                or item.budget_outcome == "dropped"
            )
        ):
            blockers.append(item.intent_path)

    for requirement in intent.requirements:
        if (
            requirement.enforcement_surface == "provider_creative"
            and requirement.criticality == "MUST"
        ):
            path = f"requirements[{requirement.id}]"
            item = by_path.get(path)
            if (
                item is None
                or item.status == "UNSUPPORTED"
                or item.budget_outcome == "dropped"
                or (
                    item.status == "APPROXIMATE"
                    and not requirement.approximation_allowed
                )
            ):
                blockers.append(path)

    required_paths = ["identity.genre", "identity.instrumentation"]
    if intent.vocal.decision == "required":
        required_paths.append("lyrics.sections")
    for section in intent.sections:
        required_paths.extend(
            (
                f"sections[{section.id}].energy",
                f"sections[{section.id}].sound_actions",
            )
        )
    for path in required_paths:
        item = by_path.get(path)
        if (
            item is None
            or item.status == "UNSUPPORTED"
            or item.budget_outcome == "dropped"
        ):
            blockers.append(path)

    # A source arc that materially changes energy must not be flattened into a
    # single generic provider instruction.  Section compilers demonstrate this
    # by covering every section energy path independently.
    source_energies = [section.energy for section in intent.sections]
    if source_energies and max(source_energies) - min(source_energies) >= 0.15:
        covered_energy_paths = {
            item.intent_path
            for item in items
            if item.intent_path.endswith(".energy")
            and item.status != "UNSUPPORTED"
            and item.budget_outcome != "dropped"
        }
        expected_energy_paths = {
            f"sections[{section.id}].energy" for section in intent.sections
        }
        if covered_energy_paths != expected_energy_paths:
            blockers.append("sections.energy_arc")

    unsupported = tuple(
        item.intent_path for item in items if item.status == "UNSUPPORTED"
    )
    approximate = tuple(
        item.intent_path for item in items if item.status == "APPROXIMATE"
    )
    compressed = tuple(
        item.intent_path for item in items if item.budget_outcome == "compressed"
    )
    dropped = tuple(
        item.intent_path for item in items if item.budget_outcome == "dropped"
    )
    return ProjectionLossReport(
        blocking_paths=_stable_unique(blockers),
        approximate_paths=_stable_unique(approximate),
        unsupported_paths=_stable_unique(unsupported),
        compressed_paths=_stable_unique(compressed),
        dropped_paths=_stable_unique(dropped),
    )


def section_role(value: str, explicit: str | None = None) -> str:
    if explicit and explicit != "other":
        return explicit
    normalized = re.sub(r"[^a-z0-9\u4e00-\u9fff]+", "", value.casefold())
    checks = (
        (("prechorus", "预副歌", "前副歌"), "pre_chorus"),
        (("chorus", "refrain", "副歌"), "chorus"),
        (("verse", "主歌"), "verse"),
        (("bridge", "middle8", "桥段", "桥"), "bridge"),
        (("intro", "opening", "前奏", "开场"), "intro"),
        (("interlude", "间奏"), "interlude"),
        (("solo", "独奏"), "solo"),
        (("outro", "ending", "尾奏", "结尾", "尾声"), "outro"),
        (("instrumental", "inst", "器乐"), "instrumental"),
    )
    for tokens, role in checks:
        if any(token in normalized for token in tokens):
            return role
    return "other"


def _stable_unique(values: Iterable[str]) -> tuple[str, ...]:
    result: list[str] = []
    seen: set[str] = set()
    for value in values:
        normalized = str(value).strip()
        if normalized and normalized not in seen:
            seen.add(normalized)
            result.append(normalized)
    return tuple(result)


__all__ = [
    "GenerationContractModel",
    "GenerationLyricSection",
    "GenerationLyricsContract",
    "GenerationRequirement",
    "GenerationRevisionDirective",
    "IntentProjectionCoverage",
    "MusicGenerationIntent",
    "MusicIdentityIntent",
    "ProjectionLossReport",
    "SectionGenerationIntent",
    "SoundGenerationIntent",
    "VocalGenerationIntent",
    "contract_sha256",
    "coverage_item",
    "projection_loss_report",
    "section_role",
]
