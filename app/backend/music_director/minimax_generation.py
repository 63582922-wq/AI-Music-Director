from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Literal

from .generation import GenerationPreflightError, canonical_sha256
from .generation_contracts import (
    IntentProjectionCoverage,
    MusicGenerationIntent,
    ProjectionLossReport,
    coverage_item,
    projection_loss_report,
)
from .models import GenerationPackage, MusicDNA, SongPlan, VocalDesign
from .lyrics_contract import (
    provider_lyric_lines,
    provider_vocal_role_instruction,
)


LEGACY_MINIMAX_COMPILER_VERSION = "minimax-music-tokenplan-v2"
PREVIOUS_MINIMAX_COMPILER_VERSION = "minimax-music-intent-v3"
MINIMAX_COMPILER_VERSION = "minimax-music-intent-v4"
MINIMAX_EXECUTABLE_FROZEN_COMPILER_VERSIONS = frozenset(
    {
        LEGACY_MINIMAX_COMPILER_VERSION,
        PREVIOUS_MINIMAX_COMPILER_VERSION,
        MINIMAX_COMPILER_VERSION,
    }
)
MINIMAX_DEFAULT_MODEL_ID = "music-3.0"
MINIMAX_COMPATIBLE_MODEL_IDS = frozenset({"music-3.0", "music-2.6"})
MINIMAX_OUTPUT_FORMAT = "mp3_44100_256"
MINIMAX_MAX_PROMPT_CHARACTERS = 2_000
MINIMAX_MAX_LYRICS_CHARACTERS = 3_500
MINIMAX_CATALOG_VALUE_CNY = 1.0
MINIMAX_FALLBACK_POINTS_ESTIMATE = 143
MINIMAX_PRICING_OBSERVED_AT = datetime(2026, 7, 31, tzinfo=timezone.utc)
MINIMAX_PRICING_SOURCE_URL = (
    "https://platform.minimaxi.com/docs/guides/pricing-paygo"
)
MINIMAX_TOKEN_PLAN_SOURCE_URL = (
    "https://platform.minimaxi.com/docs/guides/pricing-token-plan"
)
QUOTE_TTL = timedelta(hours=24)

# These requirements already have dedicated payload fields or compact control
# atoms. Repeating their full Work Order wording in the 2,000-character prompt
# consumed the same semantics twice and could block a valid long-form song.
_STRUCTURED_REQUIREMENT_IDS = frozenset(
    {
        "intent-fact",
        "duration-delivery",
        "creation-mode",
        "vocal-decision",
        "lyrics-language",
        "vocal-preference",
    }
)


@dataclass(frozen=True)
class MiniMaxTokenPlanQuote:
    created_at: datetime
    expires_at: datetime
    catalog_value_cny: float = MINIMAX_CATALOG_VALUE_CNY
    estimated_points_if_fallback: int = MINIMAX_FALLBACK_POINTS_ESTIMATE
    max_generation_requests: Literal[1] = 1
    pricing_observed_at: datetime = MINIMAX_PRICING_OBSERVED_AT
    pricing_source_url: str = MINIMAX_PRICING_SOURCE_URL
    quota_statement: str = (
        "This authorization permits at most one MiniMax Music generation request. "
        "Token Plan allowance is used according to the provider account; if that "
        "allowance is exhausted and points fallback is enabled, the provider may "
        "deduct approximately 143 points from the current CNY 1 catalog value."
    )
    boundary: str = (
        "The remaining Token Plan allowance, fallback setting, and actual provider "
        "deduction are not available to this local preflight and must be confirmed "
        "in the MiniMax control console. No USD estimate is asserted."
    )

    def as_model_kwargs(self) -> dict[str, object]:
        return {
            "billing_mode": "token_plan_quota",
            "rate_usd_per_minute": None,
            "pricing_observed_at": self.pricing_observed_at,
            "pricing_source_url": self.pricing_source_url,
            "estimated_cost_usd": None,
            "max_cost_usd": None,
            "catalog_value_cny": self.catalog_value_cny,
            "estimated_points_if_fallback": self.estimated_points_if_fallback,
            "max_generation_requests": self.max_generation_requests,
            "quota_statement": self.quota_statement,
            "boundary": self.boundary,
            "expires_at": self.expires_at,
        }


@dataclass(frozen=True)
class MiniMaxGenerationPreflight:
    """A deterministic MiniMax request package that performs no I/O."""

    payload: dict[str, object]
    request_sha256: str
    target_duration_ms: int
    vocal_status: Literal["required", "forbidden"]
    quote: MiniMaxTokenPlanQuote
    lyrics_sha256: str | None
    intent_coverage: tuple[IntentProjectionCoverage, ...] = ()
    projection_loss: ProjectionLossReport | None = None
    external_requests: int = 0


@dataclass(frozen=True)
class _PromptAtom:
    path: str
    value: Any
    text: str
    criticality: Literal["MUST", "SHOULD", "OPTIONAL"]
    base_status: Literal["DIRECT", "COMPILED", "APPROXIMATE"] = "COMPILED"
    approximation_allowed: bool = True
    compact_text: str | None = None


def compile_minimax_generation_preflight(
    *,
    generation_package: GenerationPackage,
    song_plan: SongPlan | None,
    target_duration_ms: int,
    model_id: str = MINIMAX_DEFAULT_MODEL_ID,
    music_dna: MusicDNA | None = None,
    vocal_design: VocalDesign | None = None,
    now: datetime | None = None,
) -> MiniMaxGenerationPreflight:
    """Legacy compatibility compiler for pre-Intent callers.

    MiniMax Music's documented request does not expose a duration parameter.
    `target_duration_ms` is therefore creative intent and authorization context,
    not a promise about the physical duration of the returned audio.  This
    compatibility path emits no v2 coverage/loss proof and cannot create a new
    authoritative projection; new jobs use the intent-only compiler below.
    """

    if model_id not in MINIMAX_COMPATIBLE_MODEL_IDS:
        raise GenerationPreflightError(
            "MiniMax Music supports music-3.0 or music-2.6 in this adapter",
            code="MINIMAX_MODEL_UNSUPPORTED",
        )
    if not 3_000 <= target_duration_ms <= 600_000:
        raise GenerationPreflightError(
            "MiniMax target duration must be between 3 and 600 seconds",
            code="DURATION_OUT_OF_RANGE",
        )
    if generation_package.vocal_status == "undecided":
        raise GenerationPreflightError(
            "Vocal status must be decided before external generation",
            code="VOCAL_DECISION_REQUIRED",
        )

    prompt = _compile_prompt(
        generation_package=generation_package,
        music_dna=music_dna,
        vocal_design=vocal_design,
        song_plan=song_plan,
        target_duration_ms=target_duration_ms,
    )
    payload: dict[str, object] = {
        "model": model_id,
        "prompt": prompt,
        "stream": False,
        "output_format": "url",
        "audio_setting": {
            "sample_rate": 44_100,
            "bitrate": 256_000,
            "format": "mp3",
        },
        # The Music Director owns lyric decisions. Provider-side rewriting
        # would destroy the auditable SongPlan -> lyrics provenance boundary.
        "lyrics_optimizer": False,
        "aigc_watermark": False,
    }

    lyrics_sha256: str | None = None
    if generation_package.vocal_status == "required":
        if song_plan is None:
            raise GenerationPreflightError(
                "A vocal MiniMax Music request requires the complete SongPlan",
                code="SONG_PLAN_REQUIRED",
            )
        lyrics = _compile_lyrics(song_plan)
        payload["lyrics"] = lyrics
        lyrics_sha256 = hashlib.sha256(lyrics.encode("utf-8")).hexdigest()
        vocal_status: Literal["required", "forbidden"] = "required"
    else:
        if song_plan is not None:
            raise GenerationPreflightError(
                "An instrumental request cannot include a SongPlan",
                code="INSTRUMENTAL_SONG_PLAN_CONFLICT",
            )
        payload["is_instrumental"] = True
        vocal_status = "forbidden"

    created_at = _utc_now(now)
    quote = MiniMaxTokenPlanQuote(
        created_at=created_at,
        expires_at=created_at + QUOTE_TTL,
    )
    return MiniMaxGenerationPreflight(
        payload=payload,
        request_sha256=canonical_sha256(payload),
        target_duration_ms=target_duration_ms,
        vocal_status=vocal_status,
        quote=quote,
        lyrics_sha256=lyrics_sha256,
    )


def compile_minimax_generation_preflight_from_intent(
    *,
    intent: MusicGenerationIntent,
    target_duration_ms: int,
    model_id: str = MINIMAX_DEFAULT_MODEL_ID,
    now: datetime | None = None,
) -> MiniMaxGenerationPreflight:
    """Compile MiniMax Music from one frozen, fully sufficient intent.

    The compiler treats the 2,000-character prompt as a semantic budget rather
    than truncating one monolithic string.  Every atom records whether it was
    kept, compacted, or dropped, and a provider-facing MUST or key section atom
    that cannot fit blocks preflight before any external request can exist.
    """

    if model_id not in MINIMAX_COMPATIBLE_MODEL_IDS:
        raise GenerationPreflightError(
            "MiniMax Music supports music-3.0 or music-2.6 in this adapter",
            code="MINIMAX_MODEL_UNSUPPORTED",
        )
    if not 3_000 <= target_duration_ms <= 600_000:
        raise GenerationPreflightError(
            "MiniMax target duration must be between 3 and 600 seconds",
            code="DURATION_OUT_OF_RANGE",
        )

    atoms = _intent_prompt_atoms(intent, target_duration_ms=target_duration_ms)
    prompt, coverage = _pack_prompt_atoms(atoms)
    if not prompt:
        raise GenerationPreflightError(
            "MiniMax Music requires a non-empty prompt",
            code="PROMPT_REQUIRED",
        )

    payload: dict[str, object] = {
        "model": model_id,
        "prompt": prompt,
        "stream": False,
        "output_format": "url",
        "audio_setting": {
            "sample_rate": 44_100,
            "bitrate": 256_000,
            "format": "mp3",
        },
        "lyrics_optimizer": False,
        "aigc_watermark": False,
    }
    lyrics_sha256: str | None = None
    if intent.vocal.decision == "required":
        lyrics = _compile_intent_lyrics(intent)
        payload["lyrics"] = lyrics
        lyrics_sha256 = hashlib.sha256(
            json.dumps(
                [section.model_dump(mode="json") for section in intent.lyrics.sections],
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()
        coverage.append(
            coverage_item(
                intent_path="lyrics.sections",
                value=[
                    section.model_dump(mode="json")
                    for section in intent.lyrics.sections
                ],
                criticality="MUST",
                status="COMPILED",
                provider_paths=("lyrics",),
                reason=(
                    "Reviewed singable words and supported section roles are compiled into the lyrics field; "
                    "local section IDs and performance metadata are not claimed as direct provider controls, "
                    "and unambiguous speaker labels are moved to vocal direction rather than sung text."
                ),
                budget_outcome="kept",
            )
        )
        vocal_status: Literal["required", "forbidden"] = "required"
    else:
        payload["is_instrumental"] = True
        vocal_status = "forbidden"

    coverage.extend(_minimax_structured_requirement_coverage(intent))

    loss = projection_loss_report(intent, coverage)
    if not loss.passed:
        raise GenerationPreflightError(
            "Provider projection loses required intent paths: "
            + ", ".join(loss.blocking_paths),
            code="PROJECTION_LOSS_BLOCKED",
        )
    created_at = _utc_now(now)
    quote = MiniMaxTokenPlanQuote(
        created_at=created_at,
        expires_at=created_at + QUOTE_TTL,
    )
    return MiniMaxGenerationPreflight(
        payload=payload,
        request_sha256=canonical_sha256(payload),
        target_duration_ms=target_duration_ms,
        vocal_status=vocal_status,
        quote=quote,
        lyrics_sha256=lyrics_sha256,
        intent_coverage=tuple(coverage),
        projection_loss=loss,
    )


def _intent_prompt_atoms(
    intent: MusicGenerationIntent,
    *,
    target_duration_ms: int,
) -> list[_PromptAtom]:
    mode_text = (
        "Mode: original vocal song with reviewed lyrics; provider lyric rewrite off."
        if intent.vocal.decision == "required"
        else "Mode: original instrumental composition; no vocals."
    )
    atoms: list[_PromptAtom] = [
        _PromptAtom(
            path="provider.mode",
            value={
                "vocal_decision": intent.vocal.decision,
                "lyrics_decision": intent.lyrics.decision,
            },
            text=mode_text,
            compact_text=mode_text,
            criticality="MUST",
            approximation_allowed=False,
        )
    ]
    for requirement in intent.requirements:
        if requirement.enforcement_surface != "provider_creative":
            continue
        if requirement.id in _STRUCTURED_REQUIREMENT_IDS:
            continue
        atoms.append(
            _PromptAtom(
                path=f"requirements[{requirement.id}]",
                value=requirement.model_dump(mode="json"),
                text=f"Required: {requirement.statement}",
                compact_text=_bounded_prompt_component(
                    f"Required: {requirement.statement}",
                    180,
                ),
                criticality=requirement.criticality,
                base_status=(
                    "APPROXIMATE"
                    if requirement.id in {"duration-delivery", "vocal-preference"}
                    else "COMPILED"
                ),
                approximation_allowed=requirement.approximation_allowed,
            )
        )

    for directive in intent.revision_directives:
        preserve = "; ".join(directive.preserve)
        change = "; ".join(directive.change)
        hypotheses = "; ".join(directive.unconfirmed_hypotheses)
        atoms.append(
            _PromptAtom(
                path=f"revision_directives[{directive.id}]",
                value=directive.model_dump(mode="json"),
                text=(
                    f"Controlled revision {directive.id}. "
                    f"Preserve: {preserve}. Change only: {change}. "
                    f"Treat as unverified hypothesis: {hypotheses or directive.problem_statement}."
                ),
                criticality="MUST",
                approximation_allowed=False,
            )
        )

    summary = intent.creative_summary_en or intent.creative_summary_zh or intent.creative_goal
    atoms.extend(
        [
            _PromptAtom(
                path="creative_goal",
                value=intent.creative_goal,
                text=f"Creative direction: {summary}",
                compact_text=_complete_prompt_component(
                    f"Creative direction: {summary}",
                    180,
                ),
                criticality="MUST",
                approximation_allowed=True,
            ),
            _PromptAtom(
                path="identity.genre",
                value=intent.identity.genre,
                text=(
                    "Music identity: "
                    f"{intent.identity.genre}; {intent.identity.bpm} BPM; "
                    f"{intent.identity.key_mode}; {intent.identity.meter}."
                ),
                compact_text=_compact_genre_identity(intent),
                criticality="MUST",
            ),
            _PromptAtom(
                path="identity.instrumentation",
                value=intent.identity.instrumentation,
                text="Instrumentation: " + "; ".join(intent.identity.instrumentation) + ".",
                compact_text=_compact_instrumentation(intent.identity.instrumentation),
                criticality="MUST",
            ),
            _PromptAtom(
                path="identity.texture",
                value=intent.identity.texture,
                text="Texture: " + "; ".join(intent.identity.texture) + ".",
                compact_text="Texture: " + "; ".join(intent.identity.texture[:2]) + ".",
                criticality="SHOULD",
            ),
            _PromptAtom(
                path="identity.dynamic_arc",
                value=intent.identity.dynamic_arc,
                text=f"Whole-song arc: {intent.identity.dynamic_arc}",
                compact_text=_complete_prompt_component(
                    f"Whole-song arc: {intent.identity.dynamic_arc}",
                    140,
                ),
                criticality="MUST",
            ),
        ]
    )
    for section in intent.sections:
        seconds = f"{section.start_ms / 1000:g}-{section.end_ms / 1000:g}s"
        atoms.extend(
            [
                _PromptAtom(
                    path=f"sections[{section.id}].energy",
                    value=section.energy,
                    text=(
                        f"Section {section.order + 1} {section.name} ({seconds}): "
                        f"energy {section.energy:.2f}; {section.narrative_function}."
                    ),
                    compact_text=(
                        f"S{section.order + 1} {section.role} {seconds} "
                        f"e{section.energy:.2f}."
                    ),
                    criticality="MUST",
                ),
                _PromptAtom(
                    path=f"sections[{section.id}].sound_actions",
                    value=section.sound_actions,
                    text="Actions: " + "; ".join(section.sound_actions) + ".",
                    compact_text=_compact_section_actions(
                        section.order + 1,
                        section.sound_actions,
                    ),
                    criticality="MUST",
                ),
            ]
        )
    if intent.vocal.decision == "required":
        role_instruction = provider_vocal_role_instruction(
            line
            for section in intent.lyrics.sections
            for line in section.lyrics
        )
        if role_instruction:
            atoms.append(
                _PromptAtom(
                    path="lyrics.performance_labels",
                    value=role_instruction,
                    text=f"Vocal performance: {role_instruction}.",
                    criticality="MUST",
                    approximation_allowed=False,
                )
            )
        atoms.append(
            _PromptAtom(
                path="vocal",
                value=intent.vocal.model_dump(mode="json"),
                text=(
                    "Vocal direction: "
                    f"{intent.vocal.character}; {intent.vocal.delivery}; "
                    f"{intent.vocal.harmony_strategy}; {intent.vocal.source_direction}."
                ),
                compact_text=_bounded_prompt_component(
                    f"Vocal direction: {intent.vocal.delivery}",
                    160,
                ),
                criticality="SHOULD",
            )
        )
        if intent.vocal.source_direction:
            atoms.append(
                _PromptAtom(
                    path="vocal.source_direction",
                    value=intent.vocal.source_direction,
                    text=f"Vocal identity: {intent.vocal.source_direction}.",
                    compact_text=_compact_vocal_identity(
                        intent.vocal.source_direction
                    ),
                    criticality="MUST",
                    base_status="APPROXIMATE",
                    approximation_allowed=True,
                )
            )
    atoms.extend(
        [
            _PromptAtom(
                path="sound",
                value=intent.sound.model_dump(mode="json"),
                text=(
                    "Sound design: "
                    + "; ".join(
                        [
                            *intent.sound.foreground,
                            *intent.sound.midground,
                            *intent.sound.background,
                            intent.sound.spatial_strategy,
                            intent.sound.dynamic_strategy,
                        ]
                    )
                    + "."
                ),
                compact_text=_bounded_prompt_component(
                    f"Sound design: {intent.sound.spatial_strategy}",
                    140,
                ),
                criticality="SHOULD",
            ),
            _PromptAtom(
                path="prohibited",
                value=intent.prohibited,
                text="Avoid: " + "; ".join(intent.prohibited) + ".",
                compact_text="Avoid: " + "; ".join(intent.prohibited[:5]) + ".",
                criticality="SHOULD",
            ),
            _PromptAtom(
                path="target_duration_ms",
                value=target_duration_ms,
                text=(
                    "Creative duration target: approximately "
                    f"{round(target_duration_ms / 1000)} seconds; actual duration is provider inferred."
                ),
                compact_text=(
                    f"Duration target ~{round(target_duration_ms / 1000)}s; "
                    "provider determines final length."
                ),
                criticality="MUST",
                base_status="APPROXIMATE",
            ),
        ]
    )
    return [atom for atom in atoms if atom.text.strip(" .:;")]


def _minimax_structured_requirement_coverage(
    intent: MusicGenerationIntent,
) -> list[IntentProjectionCoverage]:
    """Prove standard requirements without repeating their full prose."""

    result: list[IntentProjectionCoverage] = []
    mode_path = "lyrics" if intent.vocal.decision == "required" else "is_instrumental"
    for requirement in intent.requirements:
        if (
            requirement.enforcement_surface != "provider_creative"
            or requirement.id not in _STRUCTURED_REQUIREMENT_IDS
        ):
            continue
        if requirement.id == "duration-delivery":
            paths = ("prompt",)
            status: Literal["COMPILED", "APPROXIMATE"] = "APPROXIMATE"
            reason = "Duration is carried once as a compact provider-inferred target"
            budget_outcome = "compressed"
        elif requirement.id in {"creation-mode", "vocal-decision"}:
            paths = ("prompt", mode_path)
            status = "COMPILED"
            reason = "Creation and vocal mode are bound to the compact mode atom and payload shape"
            budget_outcome = "not_applicable"
        elif requirement.id == "lyrics-language":
            paths = ("lyrics",)
            status = "COMPILED"
            reason = "The reviewed words carry the requested sung language in the lyrics field"
            budget_outcome = "not_applicable"
        elif requirement.id == "vocal-preference":
            paths = ("prompt",)
            status = "APPROXIMATE"
            reason = "The requested vocal role is carried once as a compact vocal identity"
            budget_outcome = "compressed"
        else:
            paths = ("prompt",)
            status = "COMPILED"
            reason = "The requested work type is represented by the creative direction and mode atom"
            budget_outcome = "not_applicable"
        result.append(
            coverage_item(
                intent_path=f"requirements[{requirement.id}]",
                value=requirement.model_dump(mode="json"),
                criticality=requirement.criticality,
                status=status,
                provider_paths=paths,
                reason=reason,
                budget_outcome=budget_outcome,
            )
        )
    return result


def _compact_genre_identity(intent: MusicGenerationIntent) -> str:
    label = _complete_label(intent.identity.genre, max_characters=105)
    if not label:
        genre_tokens = _controlled_music_tokens((intent.identity.genre,))
        label = ", ".join(genre_tokens[:3])
    if not label:
        return ""
    candidate = (
        f"Music identity: {label}; {intent.identity.bpm} BPM; "
        f"{intent.identity.key_mode}; {intent.identity.meter}."
    )
    return candidate if len(candidate) <= 170 else ""


def _compact_instrumentation(values: Sequence[str]) -> str:
    tokens = _controlled_music_tokens(values)
    if not tokens:
        tokens = [
            label
            for value in values
            if (label := _complete_label(value, max_characters=36))
        ]
    selected: list[str] = []
    for token in tokens:
        candidate = "Instrumentation: " + ", ".join((*selected, token)) + "."
        if len(candidate) > 160:
            break
        selected.append(token)
    return "Instrumentation: " + ", ".join(selected) + "." if selected else ""


def _compact_section_actions(section_number: int, values: Sequence[str]) -> str:
    joined = " ".join(values).casefold()
    instruments = _controlled_music_tokens(values)[:5]
    action_map: tuple[tuple[tuple[str, ...], str], ...] = (
        (("key change", "转调"), "key-change"),
        (("drop out", "fade out", "撤去", "淡出"), "drop"),
        (("fade in", "enters", "re-enter", "加入", "进入"), "enter"),
        (("build", "rises", "increases", "peak", "full arrangement", "增强", "推进", "峰值"), "build"),
        (("swell", "渐强"), "swell"),
        (("sustained", "holds", "延音", "保持"), "sustain"),
        (("sparse", "low volume", "soft", "稀疏", "轻柔", "低音量"), "sparse"),
        (("exposed", "alone", "独奏", "暴露"), "expose"),
        (("echo", "回声"), "echo"),
        (("brighter", "brightness", "明亮"), "brighten"),
    )
    actions = [
        token
        for needles, token in action_map
        if any(needle in joined for needle in needles)
    ][:3]
    tokens = _stable_unique_strings([*instruments, *actions])
    if not tokens:
        first = next(
            (
                label
                for value in values
                if (label := _complete_label(value, max_characters=62))
            ),
            "",
        )
        tokens = [first] if first else []
    prefix = f"S{section_number} actions: "
    selected: list[str] = []
    for token in tokens:
        candidate = prefix + ", ".join((*selected, token)) + "."
        if len(candidate) > 88:
            break
        selected.append(token)
    return prefix + ", ".join(selected) + "." if selected else ""


def _compact_vocal_identity(value: str) -> str:
    normalized = " ".join(value.split()).casefold()
    if "alternating male and female" in normalized or "duet" in normalized:
        return "Vocal identity: alternating male/female leads."
    if "male lead" in normalized:
        return "Vocal identity: original male lead."
    if "female lead" in normalized:
        return "Vocal identity: original female lead."
    complete = _complete_label(value, max_characters=72)
    return f"Vocal identity: {complete}." if complete else ""


def _complete_prompt_component(value: str, max_characters: int) -> str:
    """Keep complete source sentences without an ambiguous trailing fragment."""

    bounded = _bounded_prompt_component(value, max_characters)
    if bounded.endswith("…"):
        return bounded.removesuffix("…").rstrip(" .;,:，；。") + "."
    return bounded


def _complete_label(value: str, *, max_characters: int) -> str:
    """Return one complete label/clause; never take a raw character slice."""

    compact = _compact_prompt_text(value)
    candidates = re.split(
        r"\s+/\s+User style anchors:|\s+[—–]\s+|[;(（；\n]",
        compact,
        maxsplit=1,
    )
    label = candidates[0].strip(" .,:，。")
    if label and len(label) <= max_characters:
        return label
    bounded = _bounded_prompt_component(compact, max_characters)
    return bounded.removesuffix("…").strip(" .;,:，；。") if bounded else ""


def _controlled_music_tokens(values: Sequence[str]) -> list[str]:
    joined = " ".join(values).casefold()
    mappings: tuple[tuple[tuple[str, ...], str], ...] = (
        (("alternating male and female", "男女对唱"), "male/female duet"),
        (("backing vocal", "harmony vocal", "和声"), "backing vocals"),
        (("male lead vocal", "男声主唱"), "male lead"),
        (("female lead vocal", "女声主唱"), "female lead"),
        (("lead vocal", "主唱"), "lead vocal"),
        (("felt piano", "毛毡钢琴"), "felt piano"),
        (("piano", "钢琴"), "piano"),
        (("acoustic guitar", "原声吉他", "木吉他"), "acoustic guitar"),
        (("guitar", "吉他"), "guitar"),
        (("cello", "大提琴"), "cello"),
        (("violin", "viola", "strings", "弦乐"), "strings"),
        (("brushed drum", "brushes", "刷鼓"), "brushed drums"),
        (("frame drum", "框鼓"), "frame drum"),
        (("hand percussion", "手打击乐"), "hand percussion"),
        (("drum", "鼓"), "drums"),
        (("percussion", "打击乐"), "percussion"),
        (("analog pad", "模拟 pad"), "analog pad"),
        (("pad", "铺底"), "pad"),
        (("synth", "合成器"), "synth"),
        (("bass", "贝斯", "低音"), "bass"),
        (("brass", "铜管"), "brass"),
        (("flute", "长笛"), "flute"),
        (("sax", "萨克斯"), "saxophone"),
    )
    return _stable_unique_strings(
        token
        for needles, token in mappings
        if any(needle in joined for needle in needles)
    )


def _stable_unique_strings(values: Sequence[str] | Any) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for value in values:
        normalized = " ".join(str(value).split())
        key = normalized.casefold()
        if normalized and key not in seen:
            seen.add(key)
            result.append(normalized)
    return result


def _pack_prompt_atoms(
    atoms: list[_PromptAtom],
) -> tuple[str, list[IntentProjectionCoverage]]:
    # Preserve source order within each priority, but admit all MUST atoms
    # before any optional colour.  A compact reservation prevents an early
    # verbose atom from starving a later section action.
    ordered = [
        atom
        for priority in ("MUST", "SHOULD", "OPTIONAL")
        for atom in atoms
        if atom.criticality == priority
    ]
    rendered: list[str] = []
    used = 0
    coverage: list[IntentProjectionCoverage] = []
    for index, atom in enumerate(ordered):
        full = _compact_prompt_text(atom.text)
        compact = _compact_prompt_text(
            atom.compact_text if atom.compact_text is not None else full
        )
        separator_cost = 1 if rendered else 0
        remaining = MINIMAX_MAX_PROMPT_CHARACTERS - used - separator_cost
        future_must = [
            candidate
            for candidate in ordered[index + 1 :]
            if candidate.criticality == "MUST"
        ]
        reserved = sum(
            len(
                _compact_prompt_text(
                    candidate.compact_text
                    if candidate.compact_text is not None
                    else candidate.text
                )
            )
            + 1
            for candidate in future_must
        )
        available = max(0, remaining - reserved)
        selected: str | None = None
        outcome: Literal["kept", "compressed", "dropped"]
        status: Literal["DIRECT", "COMPILED", "APPROXIMATE", "UNSUPPORTED"]
        if len(full) <= available:
            selected = full
            outcome = "kept"
            status = atom.base_status
        elif compact and len(compact) <= available and atom.approximation_allowed:
            selected = compact
            outcome = "compressed"
            status = "APPROXIMATE"
        else:
            outcome = "dropped"
            status = "UNSUPPORTED"
        if selected is not None:
            rendered.append(selected)
            used += separator_cost + len(selected)
        coverage.append(
            coverage_item(
                intent_path=atom.path,
                value=atom.value,
                criticality=atom.criticality,
                status=status,
                provider_paths=("prompt",) if selected is not None else (),
                reason=(
                    "Semantic atom fits the MiniMax prompt budget"
                    if outcome == "kept"
                    else "Semantic atom was compacted at a readable boundary"
                    if outcome == "compressed"
                    else "Semantic atom could not fit the bounded provider prompt"
                ),
                budget_outcome=outcome,
            )
        )
    prompt = "\n".join(rendered)
    if len(prompt) > MINIMAX_MAX_PROMPT_CHARACTERS:
        raise AssertionError("semantic prompt packer exceeded its hard limit")
    return prompt, coverage


def _compile_intent_lyrics(intent: MusicGenerationIntent) -> str:
    if intent.lyrics.decision != "reviewed_song_plan":
        raise GenerationPreflightError(
            "MiniMax vocal generation requires reviewed lyrics",
            code="LYRICS_REQUIRED",
        )
    sections: list[str] = []
    for section in intent.lyrics.sections:
        if section.section_type == "instrumental":
            continue
        if not section.lyrics:
            raise GenerationPreflightError(
                "Every vocal section must contain lyrics",
                code="INCOMPLETE_LYRICS",
            )
        lines = provider_lyric_lines(section.lyrics)
        if not lines:
            raise GenerationPreflightError(
                "Every vocal section must contain lyric words after removing performance labels",
                code="INCOMPLETE_LYRICS",
            )
        sections.append(f"[{_normalized_lyric_tag(section.name)}]\n" + "\n".join(lines))
    lyrics = "\n\n".join(sections).strip()
    if not lyrics:
        raise GenerationPreflightError(
            "MiniMax vocal generation requires lyrics",
            code="LYRICS_REQUIRED",
        )
    if len(lyrics) > MINIMAX_MAX_LYRICS_CHARACTERS:
        raise GenerationPreflightError(
            f"MiniMax lyrics exceed {MINIMAX_MAX_LYRICS_CHARACTERS} characters",
            code="LYRICS_TOO_LONG",
        )
    return lyrics


def _compile_prompt(
    *,
    generation_package: GenerationPackage,
    music_dna: MusicDNA | None,
    vocal_design: VocalDesign | None,
    song_plan: SongPlan | None,
    target_duration_ms: int,
) -> str:
    has_music_dna = music_dna is not None
    has_vocal_direction = (
        vocal_design is not None and generation_package.vocal_status == "required"
    )
    if has_music_dna and has_vocal_direction:
        creative_direction_budget = 700
        avoid_budget = 180
    elif has_music_dna:
        creative_direction_budget = 1_050
        avoid_budget = 170
    elif has_vocal_direction:
        creative_direction_budget = 1_100
        avoid_budget = 250
    else:
        creative_direction_budget = 1_500
        avoid_budget = 300

    parts: list[str] = []
    creative_direction = _compact_prompt_text(generation_package.prompt_en)
    if creative_direction:
        parts.append(
            _bounded_prompt_component(
                f"Creative direction: {creative_direction}",
                creative_direction_budget,
            )
        )
    if music_dna is not None:
        parts.append(
            _bounded_prompt_component(
                "Music DNA: "
                f"{music_dna.genre}; {music_dna.bpm} BPM; "
                f"{music_dna.key_mode}; {music_dna.meter}.",
                260,
            )
        )
        parts.append(
            _bounded_prompt_component(
                "Sound and arc: "
                f"{', '.join(music_dna.instrumentation)}; {music_dna.dynamic_arc}.",
                320 if has_vocal_direction else 400,
            )
        )
    if has_vocal_direction and vocal_design is not None:
        parts.append(
            _bounded_prompt_component(
                "Vocal direction: "
                f"{vocal_design.character}; {vocal_design.delivery}; "
                f"{vocal_design.harmony_strategy}.",
                390,
            )
        )
    if song_plan is not None and generation_package.vocal_status == "required":
        role_instruction = provider_vocal_role_instruction(
            line
            for section in song_plan.sections
            if section.section_type == "vocal"
            for line in section.lyrics
        )
        if role_instruction:
            parts.append("Vocal performance: " + role_instruction + ".")
    parts.append(
        "Creative duration target: approximately "
        f"{round(target_duration_ms / 1000)} seconds; actual duration is provider inferred."
    )
    if generation_package.negative_guidance:
        parts.append(
            _bounded_prompt_component(
                "Avoid: "
                + "; ".join(generation_package.negative_guidance[:8])
                + ".",
                avoid_budget,
            )
        )
    prompt = "\n".join(part for part in parts if part).strip()
    if not prompt:
        raise GenerationPreflightError(
            "MiniMax Music requires a non-empty prompt",
            code="PROMPT_REQUIRED",
        )
    if len(prompt) > MINIMAX_MAX_PROMPT_CHARACTERS:
        raise GenerationPreflightError(
            f"MiniMax prompt exceeds {MINIMAX_MAX_PROMPT_CHARACTERS} characters",
            code="PROMPT_TOO_LONG",
        )
    return prompt


def _compact_prompt_text(value: str) -> str:
    return " ".join(value.split()).strip()


def _bounded_prompt_component(value: str, max_characters: int) -> str:
    """Fit one component using only complete semantic units.

    The previous last-resort character slice could emit incomplete instructions
    such as ``Structure: ... bridge…`` or split an unbroken token.  Returning an
    empty string when no complete unit fits lets the semantic atom packer record
    a drop (and block a mandatory atom) instead of sending a fragment.
    """

    compact = _compact_prompt_text(value)
    if len(compact) <= max_characters:
        return compact
    if max_characters < 2:
        return ""

    units = tuple(
        unit.strip(" .;,:，；。")
        for unit in re.split(
            r"(?:[。！？；]+|[.!?;](?:\s+|$))",
            compact,
        )
        if unit.strip(" .;,:，；。")
    )
    selected: list[str] = []
    content_budget = max_characters - 1  # reserve one visible omission marker
    for unit in units:
        candidate = "; ".join((*selected, unit))
        if len(candidate) > content_budget:
            break
        selected.append(unit)
    if not selected:
        return ""
    return "; ".join(selected) + "…"


def _compile_lyrics(song_plan: SongPlan) -> str:
    rendered_sections: list[str] = []
    for section in song_plan.sections:
        if section.section_type == "instrumental":
            continue
        lines = list(provider_lyric_lines(section.lyrics))
        if not lines:
            raise GenerationPreflightError(
                "Every vocal section must contain lyrics",
                code="INCOMPLETE_LYRICS",
            )
        name = _normalized_lyric_tag(section.name)
        rendered_sections.append(f"[{name}]\n" + "\n".join(lines))
    lyrics = "\n\n".join(rendered_sections).strip()
    if not lyrics:
        raise GenerationPreflightError(
            "MiniMax vocal generation requires lyrics",
            code="LYRICS_REQUIRED",
        )
    if len(lyrics) > MINIMAX_MAX_LYRICS_CHARACTERS:
        raise GenerationPreflightError(
            f"MiniMax lyrics exceed {MINIMAX_MAX_LYRICS_CHARACTERS} characters",
            code="LYRICS_TOO_LONG",
        )
    return lyrics


def _normalized_lyric_tag(value: str) -> str:
    """Map free-form Agent section names to MiniMax's documented section tags."""

    normalized = " ".join(
        value.casefold().replace("_", " ").replace("-", " ").split()
    )
    if "post" in normalized and "chorus" in normalized:
        return "Post Chorus"
    if "pre" in normalized and "chorus" in normalized:
        return "Pre Chorus"
    if "chorus" in normalized or "refrain" in normalized:
        return "Chorus"
    if "verse" in normalized:
        return "Verse"
    if "bridge" in normalized:
        return "Bridge"
    if "intro" in normalized:
        return "Intro"
    if "outro" in normalized:
        return "Outro"
    if "hook" in normalized:
        return "Hook"
    if "build" in normalized:
        return "Build Up"
    if "transition" in normalized:
        return "Transition"
    if "break" in normalized:
        return "Break"
    if "solo" in normalized:
        return "Solo"
    if "interlude" in normalized:
        return "Interlude"
    if "instrument" in normalized or normalized == "inst":
        return "Inst"
    # Free-form names are useful locally but must not be emitted as unsupported
    # provider control syntax. Verse is the least assumptive lyrical fallback.
    return "Verse"


def _utc_now(value: datetime | None) -> datetime:
    current = value or datetime.now(timezone.utc)
    if current.tzinfo is None:
        return current.replace(tzinfo=timezone.utc)
    return current.astimezone(timezone.utc)


__all__ = [
    "MINIMAX_COMPATIBLE_MODEL_IDS",
    "MINIMAX_COMPILER_VERSION",
    "MINIMAX_EXECUTABLE_FROZEN_COMPILER_VERSIONS",
    "LEGACY_MINIMAX_COMPILER_VERSION",
    "PREVIOUS_MINIMAX_COMPILER_VERSION",
    "MINIMAX_DEFAULT_MODEL_ID",
    "MINIMAX_FALLBACK_POINTS_ESTIMATE",
    "MINIMAX_OUTPUT_FORMAT",
    "MiniMaxGenerationPreflight",
    "MiniMaxTokenPlanQuote",
    "compile_minimax_generation_preflight",
    "compile_minimax_generation_preflight_from_intent",
]
