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
SUNOAPI_DOCUMENTATION_OBSERVED_AT = datetime(2026, 8, 16, tzinfo=timezone.utc)
SUNOAPI_MAX_PROVIDER_SECONDS = 480
SUNOAPI_V4_MAX_PROVIDER_SECONDS = 240
SUNOAPI_V5_MAX_PROVIDER_SECONDS = 240
SUNOAPI_V5_5_MIN_PROVIDER_SECONDS = 10
SUNOAPI_V5_5_MAX_PROVIDER_SECONDS = 360
SUNOAPI_STYLE_LIMIT = 1000
SUNOAPI_V4_STYLE_LIMIT = 200
SUNOAPI_PROMPT_LIMIT = 5000
SUNOAPI_V4_PROMPT_LIMIT = 3000
SUNOAPI_TITLE_LIMIT = 100
SUNOAPI_SHORT_TITLE_LIMIT = 80
# Observed from real SunoAPI.org rejected submissions on 2026-08-12.  This is
# an independent provider field, not the style budget.  Keep it explicit so a
# locally compiled request cannot be rejected before music generation for a
# deterministic, recoverable reason.
SUNOAPI_NEGATIVE_TAGS_LIMIT = 500


@dataclass(frozen=True)
class SunoApiGenerationPreflight:
    payload: dict[str, object]
    request_sha256: str
    model_id: str
    target_duration_ms: int
    duration_contract: Literal["exact_requested"]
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
    genre_outcome: Literal["kept", "compressed"]
    instrumentation_outcome: Literal["kept", "compressed"]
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


@dataclass(frozen=True)
class _SunoNegativeTagsCompilation:
    text: str
    outcome: Literal["none", "kept", "compressed"]


def compile_sunoapi_generation_preflight_from_intent(
    *,
    intent: MusicGenerationIntent,
    title: str,
    creation_mode: str,
    model_id: str | None = None,
    now: datetime | None = None,
) -> SunoApiGenerationPreflight:
    """Compile one exact, zero-network SunoAPI.org request.

    New ordinary requests are fixed to the latest documented model, V5_5.  Old
    frozen Jobs keep their original model and payload and execute through the
    adapter without entering this compiler. Custom Mode is mandatory so a vocal
    request sends the reviewed words as the complete lyric prompt. Provider
    delivery still requires per-output sung-lyrics verification; provider-side
    lyric invention is never enabled.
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
    if selected_model != SUNOAPI_DEFAULT_MODEL_ID:
        raise GenerationPreflightError(
            "新的 SunoAPI.org 普通生成固定使用 V5_5；旧模型只用于恢复已经冻结的历史任务",
            code="SUNOAPI_NEW_GENERATION_REQUIRES_V5_5",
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
    if not SUNOAPI_V5_5_MIN_PROVIDER_SECONDS <= target_seconds <= maximum_seconds:
        raise GenerationPreflightError(
            "SunoAPI.org V5_5 单次生成只支持 10–360 秒，请先调整目标长度",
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
        "duration": target_seconds,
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
    negative_tags_compilation = _compile_negative_tags(intent.prohibited)
    if negative_tags_compilation.text:
        payload["negativeTags"] = negative_tags_compilation.text

    coverage = _coverage(
        intent,
        includes_lyrics=intent.vocal_decision == "required",
        style_compilation=style_compilation,
        negative_tags_outcome=negative_tags_compilation.outcome,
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
        duration_contract="exact_requested",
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
    """Select V5_5 for every new ordinary request.

    ``intent`` and ``creation_mode`` remain in the signature because they are
    part of the stable projection call contract. They no longer silently move
    a creator onto an older model. Compatibility is checked explicitly before
    authorization instead.
    """

    _ = intent, creation_mode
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
    instrumentation_source = _stable_unique(identity.instrumentation)
    if not instrumentation_source:
        raise GenerationPreflightError(
            "SunoAPI.org projection requires reviewed instrumentation",
            code="SUNOAPI_INSTRUMENTATION_REQUIRED",
        )
    energy_arc = ",".join(f"{section.energy:g}" for section in intent.sections)
    pulse = "/".join(
        value
        for value in (
            f"{identity.bpm}BPM",
            _suno_semantic_excerpt(identity.key_mode, max_characters=36),
            _suno_semantic_excerpt(identity.meter, max_characters=16),
        )
        if value
    )
    fixed_parts = ["P:" + pulse, "E:" + energy_arc]
    vocal_summary = _suno_vocal_summary(intent)
    if vocal_summary:
        fixed_parts.append("V:" + vocal_summary)

    # The style field is a provider projection, not the creative source of
    # truth.  Reserve space for every section before choosing concise genre and
    # instrumentation renderings.  This prevents one verbose identity field
    # from making the whole 10-section work look incompatible.
    action_token_budget = 1 if max_characters <= SUNOAPI_V4_STYLE_LIMIT else 3
    minimum_action_atoms = [
        f"A{section.order + 1}:"
        + _suno_controlled_action_summary(
            section.sound_actions,
            max_tokens=action_token_budget,
        )
        for section in intent.sections
    ]
    action_reserve = sum(1 + len(atom) for atom in minimum_action_atoms)
    identity_budget = (
        max_characters
        - len(";".join(fixed_parts))
        - action_reserve
        - 4  # separators and G:/I: labels
    )
    if identity_budget < 12:
        raise GenerationPreflightError(
            "The selected SunoAPI.org model cannot carry the reviewed section map",
            code="SUNOAPI_CORE_STYLE_LIMIT_EXCEEDED",
        )
    genre_budget = max(5, min(160, identity_budget * 2 // 5))
    instrumentation_budget = max(5, identity_budget - genre_budget)
    genre = _suno_genre_summary(identity.genre, max_characters=genre_budget)
    instrumentation = _suno_instrumentation_summary(
        instrumentation_source,
        max_characters=instrumentation_budget,
    )
    if not genre or not instrumentation:
        raise GenerationPreflightError(
            "SunoAPI.org cannot safely summarize the reviewed music identity",
            code="SUNOAPI_CORE_STYLE_LIMIT_EXCEEDED",
        )
    genre_outcome: Literal["kept", "compressed"] = (
        "kept" if genre == _normalized_atom(identity.genre) else "compressed"
    )
    instrumentation_outcome: Literal["kept", "compressed"] = (
        "kept"
        if instrumentation == ",".join(instrumentation_source)
        else "compressed"
    )
    parts = ["G:" + genre, "I:" + instrumentation, *fixed_parts]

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
    if len(";".join(parts)) + action_reserve > max_characters:
        raise GenerationPreflightError(
            "The controlled section map cannot fit the selected SunoAPI.org style budget",
            code="SUNOAPI_CORE_STYLE_LIMIT_EXCEEDED",
        )

    standard_requirement_ids = {
        "intent-fact",
        "duration-delivery",
        "creation-mode",
        "vocal-decision",
        "lyrics-language",
        "vocal-preference",
    }
    for requirement in provider_requirements:
        if requirement.criticality != "MUST":
            continue
        path = f"requirements[{requirement.id}]"
        if requirement.id in standard_requirement_ids:
            if requirement.id == "vocal-preference":
                requirement_outcomes.append((path, "APPROXIMATE", "kept"))
            else:
                requirement_outcomes.append((path, "COMPILED", "kept"))
            continue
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
        compact = _pack_complete_semantic_units(
            (requirement.statement,),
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
        available_total = max_characters - len(";".join(parts)) - 1
        reserve_for_later = sum(
            1 + len(atom) for atom in minimum_action_atoms[index + 1 :]
        )
        fair_budget = max(0, available_total - reserve_for_later)
        prefix = f"A{section.order + 1}:"
        action_units = tuple(_normalized_atom(action) for action in section.sound_actions)
        full_actions = "|".join(action_units)
        full_atom = prefix + full_actions
        if (
            len(action_units) <= 2
            and len(full_atom) <= min(fair_budget, 80)
        ):
            parts.append(full_atom)
            sound_action_outcomes.append((section.id, "kept"))
            continue
        compact = _suno_controlled_action_summary(
            section.sound_actions,
            max_tokens=action_token_budget,
        )
        if not compact or len(prefix + compact) > fair_budget:
            raise GenerationPreflightError(
                "The controlled section action summary cannot fit the SunoAPI.org style budget",
                code="SUNOAPI_CORE_STYLE_LIMIT_EXCEEDED",
            )
        parts.append(prefix + compact)
        sound_action_outcomes.append((section.id, "compressed"))

    optional_parts = [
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
        prefix, separator, body = atom.partition(":")
        if not atom or (separator and prefix and not body.strip()):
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
        genre_outcome=genre_outcome,
        instrumentation_outcome=instrumentation_outcome,
        sound_action_outcomes=tuple(sound_action_outcomes),
        role_instruction_outcome=role_instruction_outcome,
        requirement_outcomes=tuple(requirement_outcomes),
    )


_SUNO_MUSIC_TAXONOMY: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("acoustic", ("acoustic", "原声")),
    ("singer-songwriter", ("singer-songwriter", "songwriter", "唱作")),
    ("pop", ("pop", "流行")),
    ("rock", ("rock", "摇滚")),
    ("folk", ("folk", "民谣")),
    ("r&b", ("r&b", "rhythm and blues", "节奏布鲁斯")),
    ("jazz", ("jazz", "爵士")),
    ("electronic", ("electronic", "electronica", "电子")),
    ("ambient", ("ambient", "氛围")),
    ("cinematic", ("cinematic", "电影感", "影视")),
    ("experimental", ("experimental", "实验")),
    ("intimate", ("intimate", "亲密", "贴耳")),
    ("restrained", ("restrained", "克制")),
    ("piano", ("piano", "keys", "钢琴", "键盘")),
    ("guitar", ("guitar", "吉他")),
    ("bass", ("bass", "贝斯", "低音")),
    ("strings", ("strings", "violin", "viola", "cello", "弦乐", "小提琴", "大提琴")),
    ("drums", ("drum", "kick", "snare", "percussion", "鼓", "打击乐")),
    ("synth", ("synth", "pad", "analog", "合成器", "铺底")),
    ("vocals", ("vocal", "voice", "choir", "harmony", "人声", "主唱", "和声")),
)

_SUNO_ACTION_TAXONOMY: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("pno", ("piano", "keys", "钢琴", "键盘")),
    ("gtr", ("guitar", "吉他")),
    ("bass", ("bass", "贝斯", "低音")),
    ("str", ("strings", "string", "violin", "viola", "cello", "弦乐", "小提琴", "大提琴")),
    ("drm", ("drum", "kick", "snare", "percussion", "鼓", "打击乐")),
    ("syn", ("synth", "pad", "analog", "合成器", "铺底")),
    ("vox", ("vocal", "voice", "choir", "harmony", "人声", "主唱", "和声")),
    ("add", ("enter", "add", "introduce", "加入", "进入", "引入")),
    ("rise", ("rise", "lift", "build", "swell", "crescendo", "上升", "抬升", "渐强", "推进")),
    ("drop", ("drop", "strip", "remove", "退出", "抽离", "减少")),
    ("fade", ("fade", "decay", "release", "淡出", "衰减", "释放")),
    ("sparse", ("sparse", "solo", "alone", "稀疏", "独奏", "留白")),
    ("dense", ("dense", "full", "layer", "thicken", "密集", "饱满", "叠加")),
    ("pulse", ("pulse", "groove", "rhythm", "pattern", "脉冲", "律动", "节奏")),
    ("mod", ("key change", "modulat", "转调", "变调")),
    ("wide", ("wide", "stereo", "widen", "加宽", "立体声")),
    ("space", ("reverb", "delay", "room", "ambient", "混响", "延迟", "空间")),
)


def _suno_semantic_excerpt(value: str, *, max_characters: int) -> str:
    normalized = re.sub(r"[—–]+", ";", _normalized_atom(value))
    units = tuple(
        unit.strip()
        for unit in re.split(r"[;；。]", normalized)
        if unit.strip()
    )
    return _pack_complete_semantic_units(units, max_characters=max_characters)


def _suno_taxonomy_tokens(
    value: str,
    taxonomy: tuple[tuple[str, tuple[str, ...]], ...],
) -> tuple[str, ...]:
    source = value.casefold()
    return tuple(
        token
        for token, markers in taxonomy
        if any(marker in source for marker in markers)
    )


def _suno_genre_summary(value: str, *, max_characters: int) -> str:
    normalized = _normalized_atom(value)
    # Provider style prose should stay musical.  Long parenthetical rationale
    # and em-dash commentary belong to the frozen intent, not the paid request.
    if (
        len(normalized) <= min(max_characters, 120)
        and not re.search(r"[()（）—–]", normalized)
    ):
        return normalized
    tokens = _suno_taxonomy_tokens(value, _SUNO_MUSIC_TAXONOMY)
    controlled = _pack_complete_semantic_units(
        tokens or ("original",),
        max_characters=max_characters,
    )
    if controlled:
        return controlled
    return _suno_semantic_excerpt(value, max_characters=max_characters)


def _suno_instrumentation_summary(
    values: tuple[str, ...],
    *,
    max_characters: int,
) -> str:
    exact = ",".join(values)
    if (
        len(exact) <= min(max_characters, 240)
        and all(len(value) <= 80 for value in values)
    ):
        return exact
    tokens = _suno_taxonomy_tokens(" ".join(values), _SUNO_MUSIC_TAXONOMY)
    instrument_tokens = tuple(
        token
        for token in tokens
        if token in {"piano", "guitar", "bass", "strings", "drums", "synth", "vocals"}
    )
    return _pack_complete_semantic_units(
        instrument_tokens or ("ensemble",),
        max_characters=max_characters,
    )


def _suno_controlled_action_summary(
    actions: tuple[str, ...],
    *,
    max_tokens: int,
) -> str:
    tokens = _suno_taxonomy_tokens(" ".join(actions), _SUNO_ACTION_TAXONOMY)
    return "+".join((tokens or ("evolve",))[:max_tokens])


def _suno_vocal_summary(intent: MusicGenerationIntent) -> str:
    if intent.vocal_decision != "required":
        return ""
    source = " ".join(
        value
        for value in (intent.vocal.voice_role, intent.vocal.source_direction)
        if value
    ).casefold()
    duet = any(token in source for token in ("duet", "male and female", "男女", "轮唱"))
    female = any(token in source for token in ("female", "woman", "女声", "女主唱"))
    male = any(token in source for token in ("male", "man", "男声", "男主唱"))
    if duet or (female and male):
        return "male+female duet"
    if female:
        return "female lead"
    if male:
        return "male lead"
    return "original lead"


def _normalized_atom(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip(" ,;/")


def _pack_complete_semantic_units(
    values: tuple[str, ...],
    *,
    max_characters: int,
) -> str:
    """Pack complete source-owned units; never synthesize substrings.

    A section sound action, a requirement, and an avoidance are the smallest
    auditable creative units in this compiler.  Punctuation inside one unit may
    carry a time qualifier or musical subject, so it is deliberately not used
    as a truncation boundary.
    """

    if max_characters <= 0:
        return ""
    selected: list[str] = []
    for value in values:
        unit = _normalized_atom(value)
        if not unit:
            continue
        candidate = "·".join((*selected, unit))
        if len(candidate) <= max_characters:
            selected.append(unit)
    return "·".join(selected)


def _compile_negative_tags(values: tuple[str, ...]) -> _SunoNegativeTagsCompilation:
    """Compile provider ``negativeTags`` without silently dropping safety scope.

    The frozen intent remains the complete source of truth.  This field is only
    one bounded provider projection: repeated legal/identity prohibitions are
    represented by one explicit umbrella clause, while remaining creative
    avoidances are retained in deterministic source order until the observed
    provider boundary is reached.  If compression occurs, projection coverage
    says so rather than claiming every original sentence was transmitted.
    """

    source = tuple(
        value for value in _stable_unique(values) if _normalized_atom(value)
    )
    if not source:
        return _SunoNegativeTagsCompilation(text="", outcome="none")
    original = ", ".join(_normalized_atom(value) for value in source)
    if len(original) <= SUNOAPI_NEGATIVE_TAGS_LIMIT:
        return _SunoNegativeTagsCompilation(text=original, outcome="kept")

    legal_markers = (
        "模仿",
        "复制",
        "克隆",
        "具名艺术家",
        "具名歌手",
        "既有歌曲",
        "现有歌曲",
        "真实人物声音",
        "named artist",
        "named singer",
        "named work",
        "existing song",
        "real voice",
        "parody",
        "franchise",
    )
    role_markers = ("人声标签", "speaker label", "role label")
    legal_present = any(
        any(marker in value.casefold() for marker in legal_markers)
        for value in source
    )
    role_present = any(
        any(marker in value.casefold() for marker in role_markers)
        for value in source
    )
    # These clauses are short, model-neutral and deliberately survive any
    # creative-detail compression.  They are not a substitute for the system
    # safety policy or source-rights checks; they only preserve the same intent
    # in this provider-specific field.
    mandatory: list[str] = []
    if legal_present:
        mandatory.append("no imitation or copying of named artists, works, or real voices")
    if role_present:
        mandatory.append("do not sing speaker or role labels as lyrics")

    selected = list(mandatory)
    selected_normalized = {item.casefold() for item in selected}
    for raw in source:
        atom = _normalized_atom(raw)
        lower = atom.casefold()
        if any(marker in lower for marker in legal_markers) or any(
            marker in lower for marker in role_markers
        ):
            continue
        if lower in selected_normalized:
            continue
        candidate = ", ".join((*selected, atom))
        if len(candidate) <= SUNOAPI_NEGATIVE_TAGS_LIMIT:
            selected.append(atom)
            selected_normalized.add(lower)
            continue
        # The source avoidance is the smallest auditable unit.  Do not append a
        # character fragment merely to fill the field boundary.
        break

    compiled = ", ".join(selected)
    if not compiled or len(compiled) > SUNOAPI_NEGATIVE_TAGS_LIMIT:
        # The mandatory safety clauses are intentionally short. Reaching this
        # branch means a future edit changed them or the provider contract; fail
        # before a paid request rather than truncating blind.
        raise GenerationPreflightError(
            "SunoAPI.org negative guidance cannot fit its documented provider boundary",
            code="SUNOAPI_NEGATIVE_TAGS_LIMIT_EXCEEDED",
        )
    return _SunoNegativeTagsCompilation(text=compiled, outcome="compressed")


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
    negative_tags_outcome: Literal["none", "kept", "compressed"],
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
            status=(
                "COMPILED"
                if style_compilation.genre_outcome == "kept"
                else "APPROXIMATE"
            ),
            provider_paths=("style",),
            reason=(
                "The reviewed genre is preserved in the bounded style field."
                if style_compilation.genre_outcome == "kept"
                else "The reviewed genre is represented by complete semantic units or controlled style tokens; the frozen intent remains the full source."
            ),
            budget_outcome=style_compilation.genre_outcome,
        ),
        coverage_item(
            intent_path="identity.instrumentation",
            value=intent.identity.instrumentation,
            criticality="MUST",
            status=(
                "COMPILED"
                if style_compilation.instrumentation_outcome == "kept"
                else "APPROXIMATE"
            ),
            provider_paths=("style",),
            reason=(
                "All reviewed instrumentation is preserved in the style field."
                if style_compilation.instrumentation_outcome == "kept"
                else "Instrumentation is represented by a deterministic controlled instrument list; detailed arrangement remains in the frozen intent."
            ),
            budget_outcome=style_compilation.instrumentation_outcome,
        ),
        coverage_item(
            intent_path="target_duration_ms",
            value=intent.target_duration_ms,
            criticality="SHOULD",
            status="DIRECT",
            provider_paths=("duration",),
            reason=(
                "V5_5 Custom Mode receives the reviewed whole-second target through its documented duration field."
            ),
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
                    "Custom Mode receives the complete reviewed singable words. Only documented-style structural tags are emitted; singer labels are removed from words and represented as approximate style direction. Actual sung adherence must be checked per returned output."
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
    if intent.prohibited:
        coverage.append(
            coverage_item(
                intent_path="intent.prohibited",
                value=intent.prohibited,
                criticality="SHOULD",
                status=(
                    "COMPILED"
                    if negative_tags_outcome == "kept"
                    else "APPROXIMATE"
                ),
                provider_paths=(("negativeTags",) if negative_tags_outcome != "none" else ()),
                reason=(
                    "All reviewed avoidances are preserved in the bounded provider negativeTags field."
                    if negative_tags_outcome == "kept"
                    else "Repeated and lower-priority avoidances were deterministically compressed to the observed provider negativeTags boundary; frozen intent remains the complete source record."
                ),
                budget_outcome=(
                    "kept" if negative_tags_outcome == "kept" else "compressed"
                ),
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
        if requirement.id == "vocal-preference" and status == "COMPILED":
            # This vendor accepts a bounded style prompt, not a documented
            # immutable singer/role field.  Keep the request visible without
            # pretending the result is a guaranteed voice assignment.
            status = "APPROXIMATE"
        provider_paths: tuple[str, ...]
        if status == "UNSUPPORTED":
            provider_paths = ()
        elif requirement.id == "duration-delivery":
            provider_paths = ("duration",)
        elif requirement.id in {"creation-mode", "vocal-decision"}:
            provider_paths = ("instrumental",)
        elif requirement.id == "lyrics-language":
            provider_paths = ("prompt",)
        elif requirement.id == "intent-fact" and includes_lyrics:
            provider_paths = ("style", "prompt")
        else:
            provider_paths = ("style",)
        coverage.append(
            coverage_item(
                intent_path=path,
                value=requirement,
                criticality=requirement.criticality,
                status=status,
                provider_paths=provider_paths,
                reason=(
                    "The user-selected lead-vocal target is passed as bounded style guidance; Custom Mode does not document a fixed singer-identity or per-line assignment field."
                    if requirement.id == "vocal-preference" and budget_outcome != "dropped"
                    else "V5_5 Custom Mode receives the requested whole-second target through its documented duration field."
                    if requirement.id == "duration-delivery" and budget_outcome != "dropped"
                    else "The creation and vocal mode are represented by the dedicated Custom Mode instrumental switch."
                    if requirement.id in {"creation-mode", "vocal-decision"} and budget_outcome != "dropped"
                    else "The reviewed lyric language is carried by the unchanged Custom Mode lyric prompt."
                    if requirement.id == "lyrics-language" and budget_outcome != "dropped"
                    else "The declared creative objective is represented across the bounded style and unchanged reviewed lyrics, without repeating Work Order prose."
                    if requirement.id == "intent-fact" and budget_outcome != "dropped"
                    else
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
