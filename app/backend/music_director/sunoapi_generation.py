from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Literal

from .generation import GenerationPreflightError, canonical_sha256
from .generation_contracts import (
    IntentProjectionCoverage,
    MusicGenerationIntent,
    ProjectionLossReport,
    coverage_item,
    projection_loss_report,
)
from .lyrics_contract import (
    provider_lyric_lines,
    provider_vocal_role_instruction,
    provider_vocal_roles,
)
from .sunoapi_adapter import (
    SUNOAPI_COMPILER_VERSION,
    SUNOAPI_DEFAULT_MODEL_ID,
    SUNOAPI_MODEL_IDS,
    SUNOAPI_POLLING_CALLBACK_URL,
)


SUNOAPI_PRICING_SOURCE_URL = "https://docs.sunoapi.org/suno-api/generate-music"
SUNOAPI_DOCUMENTATION_OBSERVED_AT = datetime(2026, 8, 9, tzinfo=timezone.utc)
SUNOAPI_MAX_PROVIDER_SECONDS = 480
SUNOAPI_V4_MAX_PROVIDER_SECONDS = 240
SUNOAPI_V5_MAX_PROVIDER_SECONDS = 240
SUNOAPI_V5_5_MAX_PROVIDER_SECONDS = 360
SUNOAPI_STYLE_LIMIT = 1000
SUNOAPI_V4_STYLE_LIMIT = 200
SUNOAPI_PROMPT_LIMIT = 5000
SUNOAPI_V4_PROMPT_LIMIT = 3000
SUNOAPI_TITLE_LIMIT = 100
SUNOAPI_SHORT_TITLE_LIMIT = 80


@dataclass(frozen=True)
class SunoApiGenerationPreflight:
    payload: dict[str, object]
    request_sha256: str
    model_id: str
    target_duration_ms: int
    duration_contract: Literal["provider_inferred_target"]
    lyrics_sha256: str | None
    intent_coverage: tuple[IntentProjectionCoverage, ...]
    projection_loss: ProjectionLossReport
    created_at: datetime
    expires_at: datetime
    external_requests: int = 0
    repository_writes: int = 0
    credential_reads: int = 0


@dataclass(frozen=True)
class _SunoStyleCompilation:
    style: str
    sound_action_outcomes: tuple[tuple[str, Literal["kept", "compressed"]], ...]
    role_instruction_outcome: Literal["none", "kept", "dropped"]
    requirement_outcomes: tuple[
        tuple[
            str,
            Literal["COMPILED", "APPROXIMATE", "UNSUPPORTED"],
            Literal["kept", "compressed", "dropped"],
        ],
        ...,
    ]


def compile_sunoapi_generation_preflight_from_intent(
    *,
    intent: MusicGenerationIntent,
    title: str,
    creation_mode: str,
    model_id: str | None = None,
    now: datetime | None = None,
) -> SunoApiGenerationPreflight:
    """Compile one exact, zero-network SunoAPI.org request.

    The model is selected from the frozen creation mode, duration, and music
    identity.  The creator never chooses provider mechanics.  Custom Mode is
    mandatory so a vocal request sends the reviewed words as strict lyrics;
    provider-side lyric invention is never enabled.
    """

    if intent.vocal_decision not in {"required", "forbidden"}:
        raise GenerationPreflightError(
            "SunoAPI.org projection requires a decided vocal mode",
            code="VOCAL_DECISION_REQUIRED",
        )
    target_seconds = max(1, round(intent.target_duration_ms / 1000))
    selected_model = model_id or select_sunoapi_model(
        intent,
        creation_mode=creation_mode,
    )
    if selected_model not in SUNOAPI_MODEL_IDS:
        raise GenerationPreflightError(
            "SunoAPI.org projection selected an unsupported model",
            code="SUNOAPI_MODEL_UNSUPPORTED",
        )
    maximum_seconds = {
        "V4": SUNOAPI_V4_MAX_PROVIDER_SECONDS,
        "V4_5": SUNOAPI_MAX_PROVIDER_SECONDS,
        "V4_5PLUS": SUNOAPI_MAX_PROVIDER_SECONDS,
        "V4_5ALL": SUNOAPI_MAX_PROVIDER_SECONDS,
        # The current reference page does not publish a V5 duration window;
        # stay within the V4 documented 4-minute boundary rather than infer it.
        "V5": SUNOAPI_V5_MAX_PROVIDER_SECONDS,
        "V5_5": SUNOAPI_V5_5_MAX_PROVIDER_SECONDS,
    }[selected_model]
    if target_seconds > maximum_seconds:
        raise GenerationPreflightError(
            "SunoAPI.org cannot safely represent this work in one documented generation",
            code="SUNOAPI_DURATION_UNSUPPORTED",
        )

    style_limit = (
        SUNOAPI_V4_STYLE_LIMIT if selected_model == "V4" else SUNOAPI_STYLE_LIMIT
    )
    style_compilation = _compile_style(intent, max_characters=style_limit)
    title_limit = (
        SUNOAPI_SHORT_TITLE_LIMIT
        if selected_model in {"V4", "V4_5ALL"}
        else SUNOAPI_TITLE_LIMIT
    )
    provider_title = _provider_title(title, limit=title_limit)
    payload: dict[str, object] = {
        "customMode": True,
        "instrumental": intent.vocal_decision == "forbidden",
        "model": selected_model,
        "callBackUrl": SUNOAPI_POLLING_CALLBACK_URL,
        "style": style_compilation.style,
        "title": provider_title,
    }
    lyrics_sha256: str | None = None
    if intent.vocal_decision == "required":
        lyrics = _render_reviewed_lyrics(intent)
        prompt_limit = (
            SUNOAPI_V4_PROMPT_LIMIT
            if selected_model == "V4"
            else SUNOAPI_PROMPT_LIMIT
        )
        if len(lyrics) > prompt_limit:
            raise GenerationPreflightError(
                "Reviewed lyrics exceed the selected SunoAPI.org model limit",
                code="SUNOAPI_LYRICS_LIMIT_EXCEEDED",
            )
        payload["prompt"] = lyrics
        lyrics_sha256 = hashlib.sha256(lyrics.encode("utf-8")).hexdigest()
    if intent.prohibited:
        negative_tags = ", ".join(_stable_unique(intent.prohibited))
        # The provider documents this independent field but publishes no
        # character limit. Do not reuse the style limit as an invented gate.
        payload["negativeTags"] = negative_tags

    coverage = _coverage(
        intent,
        includes_lyrics=intent.vocal_decision == "required",
        style_compilation=style_compilation,
    )
    loss = projection_loss_report(intent, coverage)
    if not loss.passed:
        raise GenerationPreflightError(
            "SunoAPI.org projection would lose a mandatory creative requirement",
            code="PROJECTION_LOSS_BLOCKED",
        )
    created_at = now or datetime.now(timezone.utc)
    return SunoApiGenerationPreflight(
        payload=payload,
        request_sha256=canonical_sha256(payload),
        model_id=selected_model,
        target_duration_ms=intent.target_duration_ms,
        duration_contract="provider_inferred_target",
        lyrics_sha256=lyrics_sha256,
        intent_coverage=coverage,
        projection_loss=loss,
        created_at=created_at,
        expires_at=created_at + timedelta(minutes=15),
    )


def select_sunoapi_model(
    intent: MusicGenerationIntent,
    *,
    creation_mode: str,
) -> str:
    """Return an auditable heuristic choice, not a claim of measured quality."""

    mode = creation_mode.casefold()
    target_seconds = max(1, round(intent.target_duration_ms / 1000))
    identity_text = " ".join(
        (
            intent.identity.genre,
            *intent.identity.texture,
            intent.identity.dynamic_arc,
        )
    ).casefold()
    structured = mode in {
        "screen_score",
        "game_score",
        "functional_music",
    }
    experimental = mode in {"experimental_sound", "remix_arrangement"} or any(
        token in identity_text
        for token in ("experimental", "hybrid", "fusion", "实验", "融合", "先锋")
    )
    if structured:
        return "V4_5ALL"
    if experimental:
        return "V4_5PLUS"
    if target_seconds > SUNOAPI_V4_MAX_PROVIDER_SECONDS:
        # The documentation explicitly grants V4.5 variants up to eight
        # minutes, while it does not publish a V5 duration window on the
        # generation reference page.  Prefer the documented long-form route.
        return "V4_5"
    return SUNOAPI_DEFAULT_MODEL_ID


def _compile_style(
    intent: MusicGenerationIntent,
    *,
    max_characters: int,
) -> _SunoStyleCompilation:
    """Compile a bounded style while preserving the model-neutral intent.

    Genre, instrumentation and every section energy remain exact. Section sound
    actions may be deterministically summarized and are then explicitly marked
    APPROXIMATE/compressed in projection evidence. A non-approximable provider
    MUST is the only provider requirement that can legitimately block the route.
    """

    identity = intent.identity
    instrumentation = ",".join(_stable_unique(identity.instrumentation))
    if not instrumentation:
        raise GenerationPreflightError(
            "SunoAPI.org projection requires reviewed instrumentation",
            code="SUNOAPI_INSTRUMENTATION_REQUIRED",
        )
    energy_arc = ",".join(
        f"{section.order + 1}{_section_role_code(section.role)}@{section.energy:.2f}"
        for section in intent.sections
    )
    parts = [
        "G:" + _normalized_atom(identity.genre),
        "I:" + instrumentation,
        "Pulse:"
        + "/".join(
            value
            for value in (
                f"{identity.bpm}BPM",
                identity.key_mode,
                identity.meter,
            )
            if value
        ),
        "Arc:" + energy_arc,
    ]
    if len(";".join(parts)) > max_characters:
        raise GenerationPreflightError(
            "Core genre, instrumentation and energy arc cannot fit the selected SunoAPI.org model",
            code="SUNOAPI_CORE_STYLE_LIMIT_EXCEEDED",
        )

    provider_requirements = [
        requirement
        for requirement in intent.requirements
        if requirement.enforcement_surface == "provider_creative"
    ]
    requirement_outcomes: list[
        tuple[
            str,
            Literal["COMPILED", "APPROXIMATE", "UNSUPPORTED"],
            Literal["kept", "compressed", "dropped"],
        ]
    ] = []
    all_lines = [line for section in intent.lyrics.sections for line in section.lyrics]
    role_instruction = provider_vocal_role_instruction(all_lines)
    role_atom = (
        "Roles:" + _normalized_atom(role_instruction)
        if role_instruction
        else ""
    )
    # Protect room for one auditable action summary per section and the compact
    # singer-role guidance before lower-priority production detail is considered.
    action_reserve = sum(8 for _ in intent.sections) + max(0, len(intent.sections) - 1)
    for requirement in provider_requirements:
        if requirement.criticality != "MUST":
            continue
        path = f"requirements[{requirement.id}]"
        atom = "M:" + _normalized_atom(requirement.statement)
        available = (
            max_characters
            - len(";".join(parts))
            - action_reserve
            - 1
        )
        if len(atom) <= available:
            parts.append(atom)
            requirement_outcomes.append((path, "COMPILED", "kept"))
            continue
        if not requirement.approximation_allowed:
            raise GenerationPreflightError(
                "A non-approximable mandatory requirement cannot fit the selected SunoAPI.org model",
                code="SUNOAPI_MANDATORY_REQUIREMENT_LIMIT_EXCEEDED",
            )
        compact = _compact_semantic_text(
            requirement.statement,
            max_characters=max(0, available - 2),
        )
        if not compact:
            raise GenerationPreflightError(
                "A mandatory requirement has no safe SunoAPI.org representation",
                code="SUNOAPI_MANDATORY_REQUIREMENT_LIMIT_EXCEEDED",
            )
        parts.append("M:" + compact)
        requirement_outcomes.append((path, "APPROXIMATE", "compressed"))

    role_instruction_outcome: Literal["none", "kept", "dropped"] = "none"
    if role_atom:
        candidate = ";".join((*parts, role_atom))
        if len(candidate) + action_reserve <= max_characters:
            parts.append(role_atom)
            role_instruction_outcome = "kept"
        else:
            role_instruction_outcome = "dropped"

    sound_action_outcomes: list[tuple[str, Literal["kept", "compressed"]]] = []
    for index, section in enumerate(intent.sections):
        remaining_sections = len(intent.sections) - index
        available_total = max_characters - len(";".join(parts)) - 1
        reserve_for_later = max(0, remaining_sections - 1) * 8
        fair_budget = max(0, available_total - reserve_for_later)
        prefix = f"A{section.order + 1}:"
        full_actions = "|".join(
            _normalized_atom(action) for action in section.sound_actions
        )
        full_atom = prefix + full_actions
        if len(full_atom) <= fair_budget:
            parts.append(full_atom)
            sound_action_outcomes.append((section.id, "kept"))
            continue
        compact = _compact_semantic_text(
            full_actions,
            max_characters=max(0, fair_budget - len(prefix)),
        )
        if not compact:
            raise GenerationPreflightError(
                "Section sound actions cannot fit even the compressed SunoAPI.org style budget",
                code="SUNOAPI_CORE_STYLE_LIMIT_EXCEEDED",
            )
        parts.append(prefix + compact)
        sound_action_outcomes.append((section.id, "compressed"))

    optional_parts = [
        "V:"
        + "/".join(
            _normalized_atom(value)
            for value in (
                intent.vocal.voice_role,
                intent.vocal.character,
                intent.vocal.vocal_range,
                intent.vocal.delivery,
                intent.vocal.harmony_strategy,
            )
            if value
        ),
        "X:" + ",".join(identity.texture),
        "A:" + identity.dynamic_arc,
        "Mix:" + identity.mix_perspective,
        "FG:" + ",".join(intent.sound.foreground),
        "MG:" + ",".join(intent.sound.midground),
        "BG:" + ",".join(intent.sound.background),
        "Space:" + intent.sound.spatial_strategy,
        "Dyn:" + intent.sound.dynamic_strategy,
    ]
    if intent.revision_directives:
        optional_parts.append(
            "R:"
            + " | ".join(
                "; ".join(
                    (
                        directive.problem_statement,
                        *(f"preserve {value}" for value in directive.preserve),
                        *(f"change {value}" for value in directive.change),
                    )
                )
                for directive in intent.revision_directives
            )
        )
    for part in optional_parts:
        atom = _normalized_atom(part)
        if not atom.rstrip(":"):
            continue
        candidate = ";".join((*parts, atom))
        if len(candidate) <= max_characters:
            parts.append(atom)

    for requirement in provider_requirements:
        if requirement.criticality == "MUST":
            continue
        path = f"requirements[{requirement.id}]"
        atom = "Q:" + _normalized_atom(requirement.statement)
        candidate = ";".join((*parts, atom))
        if len(candidate) <= max_characters:
            parts.append(atom)
            requirement_outcomes.append((path, "COMPILED", "kept"))
        else:
            requirement_outcomes.append((path, "UNSUPPORTED", "dropped"))

    style = ";".join(parts)
    if not style or len(style) > max_characters:
        raise GenerationPreflightError(
            "SunoAPI.org style budget could not be compiled deterministically",
            code="SUNOAPI_STYLE_LIMIT_EXCEEDED",
        )
    return _SunoStyleCompilation(
        style=style,
        sound_action_outcomes=tuple(sound_action_outcomes),
        role_instruction_outcome=role_instruction_outcome,
        requirement_outcomes=tuple(requirement_outcomes),
    )


def _normalized_atom(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip(" ,;/")


def _compact_semantic_text(value: str, *, max_characters: int) -> str:
    """Create a deterministic phrase summary for an explicit approximation."""

    if max_characters <= 0:
        return ""
    normalized = _normalized_atom(value)
    if len(normalized) <= max_characters:
        return normalized
    clauses = [
        _normalized_atom(item)
        for item in re.split(r"[，。；、,;|/]+", normalized)
        if _normalized_atom(item)
    ]
    selected: list[str] = []
    for clause in clauses:
        candidate = "·".join((*selected, clause))
        if len(candidate) <= max_characters:
            selected.append(clause)
    if selected:
        return "·".join(selected)
    if max_characters == 1:
        return normalized[:1]
    if max_characters <= 4:
        return normalized[:max_characters]
    head = max(1, (max_characters - 1) * 2 // 3)
    tail = max_characters - head - 1
    return normalized[:head] + "…" + (normalized[-tail:] if tail else "")


def _section_role_code(role: str) -> str:
    return {
        "verse": "V",
        "pre_chorus": "P",
        "chorus": "C",
        "bridge": "B",
        "intro": "I",
        "interlude": "N",
        "solo": "S",
        "outro": "O",
        "instrumental": "X",
        "other": "T",
    }.get(role, "T")


def _render_reviewed_lyrics(intent: MusicGenerationIntent) -> str:
    blocks: list[str] = []
    emitted_lines: list[str] = []
    expected_lines: list[str] = []
    provider_tags = {
        "verse": "Verse",
        "pre_chorus": "Pre-Chorus",
        "chorus": "Chorus",
        "bridge": "Bridge",
        "intro": "Intro",
        "interlude": "Interlude",
        "solo": "Solo",
        "outro": "Outro",
    }
    for section in intent.lyrics.sections:
        lines = provider_lyric_lines(section.lyrics)
        if lines:
            expected_lines.extend(lines)
            emitted_lines.extend(lines)
            tag = provider_tags.get(section.role)
            blocks.append(((f"[{tag}]\n" if tag else "") + "\n".join(lines)))
    rendered = "\n\n".join(blocks).strip()
    if not rendered:
        raise GenerationPreflightError(
            "SunoAPI.org vocal projection requires reviewed lyric lines",
            code="INCOMPLETE_LYRICS",
        )
    if tuple(emitted_lines) != tuple(expected_lines):
        raise GenerationPreflightError(
            "SunoAPI.org lyric rendering changed the reviewed singable-line sequence",
            code="LYRIC_PRESERVATION_FAILED",
        )
    return rendered


def _coverage(
    intent: MusicGenerationIntent,
    *,
    includes_lyrics: bool,
    style_compilation: _SunoStyleCompilation,
) -> tuple[IntentProjectionCoverage, ...]:
    sound_action_outcomes = dict(style_compilation.sound_action_outcomes)
    requirement_outcomes = {
        path: (status, budget)
        for path, status, budget in style_compilation.requirement_outcomes
    }
    coverage: list[IntentProjectionCoverage] = [
        coverage_item(
            intent_path="identity.genre",
            value=intent.identity.genre,
            criticality="MUST",
            status="COMPILED",
            provider_paths=("style",),
            reason="Genre is preserved in the complete, locally bounded style field.",
            budget_outcome="kept",
        ),
        coverage_item(
            intent_path="identity.instrumentation",
            value=intent.identity.instrumentation,
            criticality="MUST",
            status="COMPILED",
            provider_paths=("style",),
            reason="All reviewed instrumentation is preserved in the style field.",
            budget_outcome="kept",
        ),
        coverage_item(
            intent_path="target_duration_ms",
            value=intent.target_duration_ms,
            criticality="SHOULD",
            status="APPROXIMATE",
            provider_paths=("style",),
            reason="The composition plan remains a target; ordinary generation does not promise an exact duration.",
        ),
        coverage_item(
            intent_path="vocal.decision",
            value=intent.vocal.decision,
            criticality="MUST",
            status="DIRECT",
            provider_paths=("instrumental",),
            reason="The reviewed vocal decision maps directly to Custom Mode instrumental.",
        ),
    ]
    if includes_lyrics:
        source_lines = [
            line
            for section in intent.lyrics.sections
            for line in section.lyrics
        ]
        coverage.append(
            coverage_item(
                intent_path="lyrics.sections",
                value=[section.model_dump(mode="json") for section in intent.lyrics.sections],
                criticality="MUST",
                status="COMPILED",
                provider_paths=("prompt",),
                reason=(
                    "Custom Mode uses prompt strictly as reviewed singable words. Only documented-style structural tags are emitted; singer labels are removed from words and represented as approximate style direction."
                ),
            )
        )
        roles = provider_vocal_roles(source_lines)
        if roles:
            role_kept = style_compilation.role_instruction_outcome == "kept"
            coverage.append(
                coverage_item(
                    intent_path="vocal.source_role_labels",
                    value=roles,
                    criticality="SHOULD",
                    status=("APPROXIMATE" if role_kept else "UNSUPPORTED"),
                    provider_paths=(("style",) if role_kept else ()),
                    reason=(
                        "Speaker labels are removed from singable words. Their male/female performance intent is expressed only as natural-language style guidance because this route documents no per-line singer-assignment field."
                        if role_kept
                        else "Speaker labels were removed from singable words, but the bounded style could not retain the optional role guidance; this route cannot claim per-line singer assignment."
                    ),
                    budget_outcome=("kept" if role_kept else "dropped"),
                )
            )
    for requirement in intent.requirements:
        if requirement.enforcement_surface != "provider_creative":
            continue
        path = f"requirements[{requirement.id}]"
        status, budget_outcome = requirement_outcomes.get(
            path,
            ("UNSUPPORTED", "dropped"),
        )
        coverage.append(
            coverage_item(
                intent_path=path,
                value=requirement,
                criticality=requirement.criticality,
                status=status,
                provider_paths=(() if status == "UNSUPPORTED" else ("style",)),
                reason=(
                    "The provider-facing requirement was kept as a complete style atom."
                    if budget_outcome == "kept"
                    else "The requirement was deterministically compressed within its allowed approximation boundary."
                    if budget_outcome == "compressed"
                    else "The optional provider-facing requirement did not fit after mandatory creative intent."
                ),
                budget_outcome=budget_outcome,
            )
        )
    for section in intent.sections:
        action_outcome = sound_action_outcomes.get(section.id, "compressed")
        coverage.extend(
            (
                coverage_item(
                    intent_path=f"sections[{section.id}].energy",
                    value=section.energy,
                    criticality="MUST",
                    status="COMPILED",
                    provider_paths=("style",),
                    reason="Every section energy value is present in the bounded form sequence.",
                    budget_outcome="kept",
                ),
                coverage_item(
                    intent_path=f"sections[{section.id}].sound_actions",
                    value=section.sound_actions,
                    criticality="MUST",
                    status=(
                        "COMPILED" if action_outcome == "kept" else "APPROXIMATE"
                    ),
                    provider_paths=("style",),
                    reason=(
                        "Every section sound action is present as a complete style atom."
                        if action_outcome == "kept"
                        else "Section sound actions were deterministically summarized rather than dropped; the approximation remains visible in projection loss."
                    ),
                    budget_outcome=action_outcome,
                ),
            )
        )
    return tuple(coverage)


def _provider_title(value: str, *, limit: int) -> str:
    normalized = re.sub(r"\s+", " ", value).strip() or "Untitled Work"
    if len(normalized) <= limit:
        return normalized
    return normalized[: limit - 1].rstrip() + "…"


def _stable_unique(values: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(value.strip() for value in values if value.strip()))


__all__ = [
    "SUNOAPI_DOCUMENTATION_OBSERVED_AT",
    "SUNOAPI_MAX_PROVIDER_SECONDS",
    "SUNOAPI_PRICING_SOURCE_URL",
    "SunoApiGenerationPreflight",
    "compile_sunoapi_generation_preflight_from_intent",
    "select_sunoapi_model",
]
