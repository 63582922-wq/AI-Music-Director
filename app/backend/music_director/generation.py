from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation, ROUND_CEILING
from typing import Any, Literal

from .eleven_music_adapter import ELEVEN_MUSIC_MODEL_ID
from .generation_contracts import (
    IntentProjectionCoverage,
    MusicGenerationIntent,
    ProjectionLossReport,
    SectionGenerationIntent,
    coverage_item,
    projection_loss_report,
)
from .models import ArrangementSection, GenerationPackage, MusicDNA, SongPlan, VocalDesign
from .lyrics_contract import (
    provider_lyric_lines,
    provider_vocal_role_instruction,
)


# These are Eleven Music adapter limits, not creative-plan limits.  They live
# beside the provider compiler so changing one provider never reshapes the
# provider-neutral composition plan.
ELEVEN_MUSIC_MINIMUM_SECONDS = 3
ELEVEN_MUSIC_MAXIMUM_SECONDS = 600
MIN_MUSIC_DURATION_MS = ELEVEN_MUSIC_MINIMUM_SECONDS * 1_000
MAX_MUSIC_DURATION_MS = ELEVEN_MUSIC_MAXIMUM_SECONDS * 1_000
MIN_CHUNK_DURATION_MS = ELEVEN_MUSIC_MINIMUM_SECONDS * 1_000
MAX_CHUNK_DURATION_MS = 120_000
MAX_COMPOSITION_CHUNKS = 30
MAX_PROMPT_CHARACTERS = 4_100
MAX_LOCAL_COST_USD = Decimal("2.00")
LEGACY_GENERATION_COMPILER_VERSION = "vocal-naturalness-v1"
PREVIOUS_GENERATION_COMPILER_VERSION = "eleven-music-intent-v2"
GENERATION_COMPILER_VERSION = "eleven-music-intent-v3"
ELEVEN_EXECUTABLE_FROZEN_COMPILER_VERSIONS = frozenset(
    {
        LEGACY_GENERATION_COMPILER_VERSION,
        PREVIOUS_GENERATION_COMPILER_VERSION,
        GENERATION_COMPILER_VERSION,
    }
)

ELEVEN_MUSIC_RATE_USD_PER_MINUTE = Decimal("0.15")
ELEVEN_MUSIC_PRICING_OBSERVED_AT = datetime(2026, 7, 27, tzinfo=timezone.utc)
ELEVEN_MUSIC_PRICING_SOURCE_URL = "https://elevenlabs.io/pricing/api"
QUOTE_TTL = timedelta(hours=24)


class GenerationPreflightError(ValueError):
    def __init__(self, message: str, *, code: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class LocalGenerationQuote:
    rate_usd_per_minute: Decimal
    pricing_observed_at: datetime
    pricing_source_url: str
    estimated_cost_usd: Decimal
    max_cost_usd: Decimal
    created_at: datetime
    expires_at: datetime
    boundary: str = (
        "Local estimate from observed list pricing; taxes, account entitlements, "
        "billing granularity, discounts, and actual provider charges are not verified"
    )

    def as_model_kwargs(self) -> dict[str, object]:
        """Return values accepted by the project's Pydantic GenerationQuote."""

        return {
            "billing_mode": "metered_usd",
            "rate_usd_per_minute": float(self.rate_usd_per_minute),
            "pricing_observed_at": self.pricing_observed_at,
            "pricing_source_url": self.pricing_source_url,
            "estimated_cost_usd": float(self.estimated_cost_usd),
            "max_cost_usd": float(self.max_cost_usd),
            "boundary": self.boundary,
            "expires_at": self.expires_at,
        }


@dataclass(frozen=True)
class GenerationPreflight:
    """A deterministic, zero-network preparation result.

    `payload` is ready for ElevenMusicAdapter.compose, but creating this object
    neither reads a credential nor contacts ElevenLabs.
    """

    payload: dict[str, object]
    request_sha256: str
    duration_ms: int
    vocal_status: Literal["required", "forbidden"]
    quote: LocalGenerationQuote
    lyrics_sha256: str | None
    intent_coverage: tuple[IntentProjectionCoverage, ...] = ()
    projection_loss: ProjectionLossReport | None = None
    external_requests: int = 0
    cost_incurred_usd: Decimal = Decimal("0")


@dataclass(frozen=True)
class _LyricBlock:
    name: str
    lines: tuple[str, ...]
    vocal_delivery: str


@dataclass(frozen=True)
class _ChunkMaterial:
    """Local source material for one provider composition-plan chunk."""

    name: str
    blocks: tuple[_LyricBlock, ...]
    duration_ms: int


def compile_generation_preflight(
    *,
    generation_package: GenerationPackage,
    song_plan: SongPlan | None,
    duration_ms: int,
    max_cost_usd: Decimal | float | str,
    music_dna: MusicDNA | None = None,
    vocal_design: VocalDesign | None = None,
    source_vocal_direction: str | None = None,
    arrangement: Sequence[ArrangementSection] | None = None,
    is_preview: bool = False,
    now: datetime | None = None,
) -> GenerationPreflight:
    """Legacy compatibility compiler for pre-Intent callers.

    It remains deterministic and zero-network for historical tests and frozen
    payload support, but it emits no v2 coverage/loss proof.  New GenerationJob
    creation must use :func:`compile_generation_preflight_from_intent`; the
    projection layer rejects compilers that omit that proof.
    """

    _validate_duration(duration_ms)
    created_at = _utc_now(now)
    quote = build_local_quote(
        duration_ms=duration_ms,
        max_cost_usd=max_cost_usd,
        now=created_at,
    )

    if generation_package.vocal_status == "undecided":
        raise GenerationPreflightError(
            "Vocal status must be decided before external generation",
            code="VOCAL_DECISION_REQUIRED",
        )
    if generation_package.vocal_status == "required":
        if song_plan is None:
            raise GenerationPreflightError(
                "A vocal Music v2 request requires the complete SongPlan",
                code="SONG_PLAN_REQUIRED",
            )
        payload, lyrics_sha256 = _compile_vocal_payload(
            song_plan=song_plan,
            duration_ms=duration_ms,
            generation_package=generation_package,
            music_dna=music_dna,
            vocal_design=vocal_design,
            source_vocal_direction=source_vocal_direction,
            arrangement=arrangement,
            is_preview=is_preview,
        )
        vocal_status: Literal["required", "forbidden"] = "required"
    else:
        if song_plan is not None:
            raise GenerationPreflightError(
                "An instrumental request cannot include a SongPlan",
                code="INSTRUMENTAL_SONG_PLAN_CONFLICT",
            )
        payload = _compile_instrumental_payload(
            prompt_en=generation_package.prompt_en,
            duration_ms=duration_ms,
        )
        lyrics_sha256 = None
        vocal_status = "forbidden"

    return GenerationPreflight(
        payload=payload,
        request_sha256=canonical_sha256(payload),
        duration_ms=duration_ms,
        vocal_status=vocal_status,
        quote=quote,
        lyrics_sha256=lyrics_sha256,
    )


# A readable alias for service-layer call sites.
build_generation_preflight = compile_generation_preflight


def compile_generation_preflight_from_intent(
    *,
    intent: MusicGenerationIntent,
    duration_ms: int,
    max_cost_usd: Decimal | float | str,
    is_preview: bool = False,
    now: datetime | None = None,
) -> GenerationPreflight:
    """Compile Music v2 from the frozen provider-neutral intent only.

    This is the authoritative v2 compiler.  It deliberately has no
    ``GenerationPackage``, ``SongPlan``, ``MusicDNA`` or arrangement argument:
    once the intent has been frozen, provider projection cannot reach around it
    to read a second creative truth.  Both vocal and instrumental works use a
    section-aware composition plan so energy and sound actions remain visible.
    """

    _validate_duration(duration_ms)
    created_at = _utc_now(now)
    quote = build_local_quote(
        duration_ms=duration_ms,
        max_cost_usd=max_cost_usd,
        now=created_at,
    )
    if intent.vocal.decision not in {"required", "forbidden"}:
        raise GenerationPreflightError(
            "Vocal status must be decided before external generation",
            code="VOCAL_DECISION_REQUIRED",
        )

    chunks, coverage = _compile_intent_composition_chunks(
        intent,
        duration_ms=duration_ms,
        is_preview=is_preview,
    )
    payload: dict[str, object] = {
        "composition_plan": {"chunks": chunks},
        "model_id": ELEVEN_MUSIC_MODEL_ID,
        "sign_with_c2pa": True,
        "store_for_inpainting": False,
    }
    _validate_chunks(chunks, expected_total_ms=duration_ms)

    lyrics_sha256: str | None = None
    if intent.vocal.decision == "required":
        rendered_lyrics = [
            line
            for section in intent.lyrics.sections
            for line in provider_lyric_lines(section.lyrics)
        ]
        emitted = "\n".join(str(chunk.get("text", "")) for chunk in chunks)
        if not rendered_lyrics or any(line not in emitted for line in rendered_lyrics):
            raise GenerationPreflightError(
                "Composition plan did not preserve every reviewed lyric line",
                code="LYRIC_PRESERVATION_FAILED",
            )
        lyrics_sha256 = hashlib.sha256(
            canonical_json_bytes(
                {
                    "song_plan_sha256": intent.lyrics.song_plan_sha256,
                    "sections": [
                        section.model_dump(mode="json")
                        for section in intent.lyrics.sections
                    ],
                }
            )
        ).hexdigest()

    loss = projection_loss_report(intent, coverage)
    if not loss.passed:
        raise GenerationPreflightError(
            "Provider projection loses required intent paths: "
            + ", ".join(loss.blocking_paths),
            code="PROJECTION_LOSS_BLOCKED",
        )
    return GenerationPreflight(
        payload=payload,
        request_sha256=canonical_sha256(payload),
        duration_ms=duration_ms,
        vocal_status=intent.vocal.decision,
        quote=quote,
        lyrics_sha256=lyrics_sha256,
        intent_coverage=tuple(coverage),
        projection_loss=loss,
    )


def _compile_intent_composition_chunks(
    intent: MusicGenerationIntent,
    *,
    duration_ms: int,
    is_preview: bool,
) -> tuple[list[dict[str, object]], list[IntentProjectionCoverage]]:
    del is_preview  # Preview changes duration, never silently drops sections.
    sections = tuple(intent.sections)
    if len(sections) > MAX_COMPOSITION_CHUNKS:
        raise GenerationPreflightError(
            f"Intent exceeds {MAX_COMPOSITION_CHUNKS} provider chunks",
            code="TOO_MANY_ARRANGEMENT_SECTIONS",
        )
    source_durations = [section.end_ms - section.start_ms for section in sections]
    durations = _proportional_chunk_durations(
        duration_ms,
        source_durations,
        context="intent arrangement",
    )
    lyric_by_id = {section.id: section for section in intent.lyrics.sections}
    coverage: list[IntentProjectionCoverage] = []
    global_styles, _identity_status, identity_reason = _intent_identity_styles(intent)
    mapped_genre = _controlled_genre_styles(intent.identity.genre)
    mapped_instruments = _controlled_english_styles(intent.identity.instrumentation)
    emitted_instruments = mapped_instruments[:8]
    coverage.extend(
        [
            coverage_item(
                intent_path="identity.genre",
                value=intent.identity.genre,
                criticality="MUST",
                status=(
                    "DIRECT"
                    if _is_english_style(intent.identity.genre)
                    else "COMPILED"
                    if mapped_genre
                    else "UNSUPPORTED"
                ),
                provider_paths=("composition_plan.chunks[0].positive_styles",)
                if (_is_english_style(intent.identity.genre) or mapped_genre)
                else (),
                reason=(
                    identity_reason
                    if (_is_english_style(intent.identity.genre) or mapped_genre)
                    else "Genre identity has no controlled English provider mapping"
                ),
            ),
            coverage_item(
                intent_path="identity.instrumentation",
                value=intent.identity.instrumentation,
                criticality="MUST",
                status=(
                    "DIRECT"
                    if intent.identity.instrumentation
                    and len(emitted_instruments) == len(intent.identity.instrumentation)
                    else "APPROXIMATE"
                    if mapped_instruments
                    else "UNSUPPORTED"
                ),
                provider_paths=("composition_plan.chunks[0].positive_styles",)
                if mapped_instruments
                else (),
                reason=(
                    "Controlled English instrument names are emitted in the global identity style"
                    if emitted_instruments
                    else "No instrument identity could be translated to supported English styles"
                ),
            ),
        ]
    )

    negative_styles = _intent_negative_styles(intent)
    chunks: list[dict[str, object]] = []
    for index, (section, chunk_duration) in enumerate(
        zip(sections, durations, strict=True)
    ):
        section_styles, action_status, action_reason = _intent_section_styles(
            section,
            first=index == 0,
            global_styles=global_styles,
            vocal_required=intent.vocal.decision == "required",
        )
        linked_lyrics = [
            lyric_by_id[lyric_id]
            for lyric_id in section.lyric_section_ids
            if lyric_id in lyric_by_id
        ]
        text_parts: list[str] = []
        for lyric in linked_lyrics:
            lines = provider_lyric_lines(lyric.lyrics)
            if lines:
                text_parts.append(f"[{lyric.name}]\n" + "\n".join(lines))
        text = "\n\n".join(text_parts).strip()
        role_instruction = provider_vocal_role_instruction(
            line
            for lyric in linked_lyrics
            for line in lyric.lyrics
        )
        if role_instruction:
            section_styles.append(role_instruction)
        if not text:
            text = f"[{_clean_section_name(section.name)}]\n{{instrumental}}"
        chunks.append(
            {
                "text": text,
                "duration_ms": chunk_duration,
                "positive_styles": section_styles,
                "negative_styles": negative_styles,
                "context_adherence": (
                    "high" if linked_lyrics else "medium"
                ),
            }
        )
        coverage.extend(
            [
                coverage_item(
                    intent_path=f"sections[{section.id}].energy",
                    value=section.energy,
                    criticality="MUST",
                    status="COMPILED",
                    provider_paths=(
                        f"composition_plan.chunks[{index}].positive_styles",
                    ),
                    reason="Numeric energy is compiled to a section-specific controlled energy band",
                ),
                coverage_item(
                    intent_path=f"sections[{section.id}].sound_actions",
                    value=section.sound_actions,
                    criticality="MUST",
                    status=action_status,
                    provider_paths=(
                        f"composition_plan.chunks[{index}].positive_styles",
                    )
                    if action_status != "UNSUPPORTED"
                    else (),
                    reason=action_reason,
                ),
                coverage_item(
                    intent_path=f"sections[{section.id}].narrative_function",
                    value=section.narrative_function,
                    criticality="SHOULD",
                    status="COMPILED",
                    provider_paths=(
                        f"composition_plan.chunks[{index}].positive_styles",
                    ),
                    reason="Narrative function is compiled with role and section-development controls",
                ),
            ]
        )

    if intent.vocal.decision == "required":
        coverage.append(
            coverage_item(
                intent_path="lyrics.sections",
                value=[
                    section.model_dump(mode="json")
                    for section in intent.lyrics.sections
                ],
                criticality="MUST",
                status="DIRECT",
                provider_paths=("composition_plan.chunks[*].text",),
                reason=(
                    "Reviewed lyric words are preserved in order; line-leading performance "
                    "labels are compiled into vocal direction and are not sent as sung text"
                ),
            )
        )
    coverage.extend(_eleven_requirement_coverage(intent))
    coverage.extend(_eleven_revision_coverage(intent))
    coverage.extend(_eleven_optional_coverage(intent))
    return chunks, coverage


def _intent_identity_styles(
    intent: MusicGenerationIntent,
) -> tuple[list[str], Literal["COMPILED", "APPROXIMATE", "UNSUPPORTED"], str]:
    raw = [intent.identity.genre, *intent.identity.instrumentation, *intent.identity.texture]
    instruments = _controlled_english_styles(intent.identity.instrumentation)[:8]
    textures = _controlled_english_styles(intent.identity.texture)[:2]
    sound = _controlled_english_styles(
        (
            intent.identity.dynamic_arc,
            intent.identity.mix_perspective,
            intent.sound.spatial_strategy,
            intent.sound.dynamic_strategy,
        )
    )[:2]
    emitted_brief_requirements = _emitted_brief_requirement_styles(intent)
    requirement_styles = [
        style for _requirement_id, style in emitted_brief_requirements
    ]
    revision_styles = [
        style
        for directive in intent.revision_directives
        if (style := _controlled_revision_style(directive.id))
    ]
    summary = _english_prompt_fragments(intent.creative_summary_en)[:1]
    genre_style = (
        intent.identity.genre
        if _is_english_style(intent.identity.genre)
        else (_controlled_genre_styles(intent.identity.genre) or [""])[0]
    )
    # Keep the genre independently expressible even when another identity
    # field contains provider-unsafe text. Rich-text punctuation is normalised
    # and unsupported key/meter prose cannot cause the whole genre atom to be
    # filtered from the emitted style list.
    technical_identity = _controlled_english_styles(
        (intent.identity.key_mode, intent.identity.meter)
    )
    music_spec = "; ".join(
        [genre_style, f"{intent.identity.bpm} BPM", *technical_identity]
    )
    timbre_parts = [
        "instrumentation featuring " + ", ".join(instruments)
        if instruments
        else "",
        "texture shaped by " + "; ".join(textures) if textures else "",
        *sound,
    ]
    timbre_identity = "; ".join(part for part in timbre_parts if part)
    requirement_identity = "; ".join([*requirement_styles, *revision_styles])
    if intent.vocal.decision == "forbidden":
        performance = "instrumental composition without vocals"
    else:
        vocal = _controlled_english_styles(
            (
                intent.vocal.character,
                intent.vocal.delivery,
                intent.vocal.source_direction,
            )
        )[:2]
        performance = "; ".join(vocal) or "original intelligible lead vocal identity"
    styles = _unique_strings(
        [performance, *summary, music_spec, timbre_identity, requirement_identity],
        limit=5,
    )
    if not styles:
        return [], "UNSUPPORTED", "No music identity could be translated to English provider styles"
    direct_count = sum(1 for item in raw if _is_english_style(item))
    return (
        styles,
        "COMPILED" if direct_count == len(raw) else "APPROXIMATE",
        "Music identity is emitted through direct or controlled English style terms",
    )


def _intent_section_styles(
    section: SectionGenerationIntent,
    *,
    first: bool,
    global_styles: Sequence[str],
    vocal_required: bool,
) -> tuple[list[str], Literal["COMPILED", "APPROXIMATE", "UNSUPPORTED"], str]:
    action_styles = _controlled_english_styles(section.sound_actions)
    mapped_action_count = sum(
        1 for action in section.sound_actions if _controlled_english_styles((action,))
    )
    narrative_styles = _controlled_english_styles((section.narrative_function,))
    role_style = {
        "intro": "opening section establishes the central musical identity",
        "verse": "restrained narrative verse development",
        "pre_chorus": "focused pre-chorus lift",
        "chorus": "memorable chorus release with a clear hook",
        "bridge": "contrasting bridge that changes perspective",
        "interlude": "instrumental interlude with coherent continuity",
        "solo": "expressive solo development",
        "outro": "resolved outro with a memorable final gesture",
        "instrumental": "instrumental section development",
        "other": "distinct section development",
    }[section.role]
    energy_style = _energy_style(section.energy)
    identity_candidates = list(global_styles[:5]) if first else list(global_styles[:1])
    candidates = [
        *identity_candidates,
        role_style,
        energy_style,
        *narrative_styles[:1],
        *action_styles[:3],
        *(_controlled_english_styles((section.vocal_delivery,))[:1] if vocal_required else ()),
        "cohesive continuity with the established composition" if not first else "",
    ]
    styles = _unique_strings(
        (item for item in candidates if _is_english_style(item)),
        limit=10,
    )
    if not action_styles:
        action_status: Literal["COMPILED", "APPROXIMATE", "UNSUPPORTED"] = "UNSUPPORTED"
        action_reason = "No sound action could be translated to a controlled English style"
    elif mapped_action_count < len(section.sound_actions) or len(action_styles) > 3:
        action_status = "APPROXIMATE"
        action_reason = (
            "Section actions were translated to controlled English styles and compacted to the three "
            "highest-signal provider style slots; the full source actions remain in coverage evidence"
        )
    else:
        action_status = "COMPILED"
        action_reason = "Every section action has a controlled English provider instruction"
    return styles, action_status, action_reason


def _energy_style(energy: float) -> str:
    if energy < 0.2:
        return "near-silent energy with exposed detail and ample space"
    if energy < 0.4:
        return "low restrained energy with sparse rhythmic density"
    if energy < 0.6:
        return "moderate controlled energy with clear forward motion"
    if energy < 0.8:
        return "high expanding energy with increased density but preserved clarity"
    return "peak energy with strong release while avoiding constant maximal loudness"


def _controlled_english_styles(values: Sequence[str]) -> list[str]:
    styles: list[str] = []
    mappings: tuple[tuple[tuple[str, ...], str], ...] = (
        (("古风", "国风"), "Chinese gufeng-inspired melodic language"),
        (("说唱", "饶舌"), "narrative rap flow with crisp articulation"),
        (("R&B", "R＆B"), "R&B phrasing and pocket"),
        (("流行",), "accessible pop songwriting contour"),
        (("融合", "结合", "混合"), "coherent genre fusion without losing a central identity"),
        (("古筝",), "guzheng"),
        (("琵琶",), "pipa"),
        (("二胡",), "erhu"),
        (("笛子", "竹笛"), "dizi bamboo flute"),
        (("洞箫", "箫"), "xiao end-blown flute"),
        (("主音", "主材料", "核心材料", "动机"), "clearly recognizable central motif"),
        (("节奏", "脉冲", "节拍"), "clearly shaped rhythmic pulse"),
        (("和声", "谐波"), "purposeful harmonic movement"),
        (("人声", "主唱", "歌唱", "演唱"), "centered intelligible lead vocal performance"),
        (("电子鼓", "鼓点", "鼓组", "真鼓"), "electronic drum groove with controlled accents"),
        (("低音鼓", "底鼓"), "low kick pulse"),
        (("镲片", "踩镲", "hi-hat"), "sparse cymbal and hi-hat accents"),
        (("贝斯",), "bass foundation with forward motion"),
        (("钢琴",), "piano support and harmonic punctuation"),
        (("弦乐",), "warm string pad and sustained support"),
        (("合成器", "电子合成器"), "ambient synthesizer pad"),
        (("哼唱",), "background hummed harmony"),
        (("混响",), "spacious reverb tail"),
        (("留白", "句尾", "尾音"), "phrase-ending space and resonance"),
        (("渐强", "渐升", "音量渐强"), "gradual dynamic and textural lift"),
        (("渐弱", "音量渐弱", "淡出", "消失"), "controlled decrescendo and fading release"),
        (("点缀", "穿插", "装饰", "短促"), "sparse ornamental instrumental interjections"),
        (("稀疏", "简化", "减少", "大幅简化"), "sparse arrangement with exposed detail"),
        (("密集", "加密", "增强", "全奏", "饱满"), "increased rhythmic density with preserved clarity"),
        (("低吟", "低声", "低音"), "low intimate vocal register"),
        (("风声", "水声", "环境音效"), "subtle environmental ambience"),
        (("旋律", "钩子"), "memorable melodic contour"),
        (("音区",), "contrasting register movement"),
        (("对位",), "restrained contrapuntal layer"),
        (("主唱",), "centered intelligible lead vocal"),
        (("伴奏", "声部", "层"), "section-aware accompaniment layers"),
        (("密度", "铺满"), "controlled density with audible space"),
        (("撤去", "减少", "逐层撤离"), "progressively remove nonessential layers"),
        (("增加", "加入", "打开"), "introduce one clearly audible new layer"),
        (("回归", "回收", "保留"), "return the transformed central motif"),
        (("变形", "改变", "重构"), "audibly transform the established material"),
        (("对照", "冲突"), "create a distinct contrast without changing the core identity"),
        (("空间", "余韵", "残影"), "leave spacious resonance and a coherent afterimage"),
        (("静默", "沉默"), "use silence as an active structural event"),
        (("低频",), "controlled low-frequency weight without masking"),
        (("近景", "靠前", "贴耳"), "close foreground presence with tactile detail"),
        (("清晰", "可理解"), "preserve musical and lyrical clarity"),
        (("克制",), "restrained dynamics and uncluttered phrasing"),
        (("渐强", "推进", "升级"), "gradual dynamic and textural lift"),
        (("回落", "收束", "离场"), "controlled decrescendo and structural release"),
        (("循环",), "seamless loop-compatible transition"),
        (("对白",), "leave midrange space for dialogue"),
        (("建立", "提出", "声明"), "establish one clear audible idea"),
        (("避免", "不制造", "不能"), "avoid abrupt or generic musical gestures"),
        (("控制",), "keep the stated element deliberately controlled"),
        (("保持", "兼容"), "preserve the established musical identity"),
        (("暴露", "显影"), "expose the source texture as a foreground event"),
        (("引入",), "introduce a distinct contrasting element"),
        (("完成",), "complete the primary structural transformation"),
        (("标记", "占位"), "retain an explicit reference placeholder without imitation"),
        (("触感", "声源"), "foreground a tactile identifiable sound source"),
        (("疲劳", "认知负担"), "maintain low listening fatigue and low cognitive load"),
        (("峰值",), "form a controlled density peak"),
        (("终止", "结尾", "尾部"), "shape a deliberate ending transition"),
        (("入口", "第一句"), "leave a clear entrance for the first vocal phrase"),
        (("主题材料", "互相影响"), "let the central thematic materials interact audibly"),
        (("出口", "向下切换"), "leave a clear transition back to lower intensity"),
        (("音色变化", "微小音色"), "use only subtle timbral variation"),
        (("参考音频", "下一轮"), "leave an unresolved placeholder for later source review"),
        (("不同尺度", "堆叠"), "layer contrasting time scales into a controlled density field"),
    )
    for value in values:
        compact = " ".join(str(value).split())
        if _is_english_style(compact):
            styles.extend(_english_prompt_fragments(compact) or [compact[:180]])
            continue
        matches = [style for tokens, style in mappings if any(token in compact for token in tokens)]
        if matches:
            styles.append("; ".join(_unique_strings(matches, limit=3)))
    return _unique_strings(styles, limit=24)


def _controlled_genre_styles(value: str) -> list[str]:
    """Translate common creator-facing Chinese genre names at the adapter edge.

    Genre translation is intentionally separate from the broader sound-action
    dictionary: matching a generic token such as ``电子`` in ``电子鼓`` must not
    accidentally turn an instrument into an electronic-music genre.  Unknown
    genres remain unsupported so projection loss stays observable and the
    autonomous router can safely try another provider before any paid request.
    """

    # Provider styles must be ASCII, but English creative text commonly uses
    # typographic punctuation copied from rich-text editors.  Normalise only
    # those punctuation code points here at the adapter boundary; this does
    # not translate arbitrary non-English prose or weaken the controlled
    # mapping for Chinese genre labels.
    compact = _normalize_provider_english_punctuation(
        " ".join(str(value).split())
    )
    heuristic_anchor_marker = " / User style anchors:"
    heuristic_base_styles: list[str] = []
    if heuristic_anchor_marker in compact:
        heuristic_base, _separator, anchor_labels = compact.partition(
            heuristic_anchor_marker
        )
        if _is_english_style(heuristic_base):
            heuristic_base_styles = _english_prompt_fragments(heuristic_base) or [
                heuristic_base[:180]
            ]
        compact = anchor_labels.strip()
    if _is_english_style(compact):
        return _unique_strings(
            [*heuristic_base_styles, *(_english_prompt_fragments(compact) or [compact[:180]])],
            limit=3,
        )
    mappings: tuple[tuple[tuple[str, ...], str], ...] = (
        (("另类摇滚",), "alternative rock with dynamic guitar-driven contrast"),
        (("独立摇滚",), "indie rock with an original band identity"),
        (("摇滚",), "rock songwriting with guitar-driven momentum"),
        (("朋克",), "punk rock with urgent rhythmic drive"),
        (("金属",), "metal with controlled heavy-guitar intensity"),
        (("流行",), "accessible pop songwriting contour"),
        (("民谣", "民歌"), "folk songwriting with an organic acoustic character"),
        (("古风", "国风"), "Chinese gufeng-inspired melodic language"),
        (("说唱", "饶舌", "嘻哈"), "hip-hop songwriting with clear rhythmic flow"),
        (("爵士",), "jazz harmony with expressive rhythmic interplay"),
        (("蓝调",), "blues phrasing with expressive harmonic tension"),
        (("放克",), "funk groove with syncopated rhythmic precision"),
        (("灵魂",), "soul songwriting with expressive vocal phrasing"),
        (("电子", "电音"), "electronic music with a coherent synthesized identity"),
        (("氛围", "环境音乐"), "ambient music with spacious evolving texture"),
        (("古典",), "classical composition with deliberate thematic development"),
        (("管弦",), "orchestral writing with clear thematic development"),
        (("电影配乐", "影视配乐", "原声配乐"), "cinematic score with narrative development"),
        (("乡村",), "country songwriting with an organic band character"),
        (("雷鬼",), "reggae groove with relaxed offbeat articulation"),
    )
    matches = [
        style
        for tokens, style in mappings
        if any(token in compact for token in tokens)
    ]
    return _unique_strings([*heuristic_base_styles, *matches], limit=3)


def _intent_negative_styles(intent: MusicGenerationIntent) -> list[str]:
    base = [
        "artist identity imitation",
        "copyrighted melody quotation",
        "generic stock-music climax",
        "constant maximal loudness",
        "muddy frequency masking",
        "flat unchanging section energy",
    ]
    if intent.vocal.decision == "required":
        base.extend(["robotic diction", "hard pitch correction", "unintelligible lead vocals"])
    else:
        base.extend(["lead vocals", "spoken voice", "choir vocals"])
    translated = _controlled_english_styles((*intent.prohibited, *intent.sound.avoid))
    return _unique_strings([*base, *translated], limit=10)


def _controlled_requirement_styles(value: str) -> list[str]:
    if _is_english_style(value):
        return _english_prompt_fragments(value)[:2]
    mappings: tuple[tuple[tuple[str, ...], str], ...] = (
        (("Reviewed sung lyrics must be 中文",), "natural Mandarin prosody with Chinese lyrics"),
        (("Reviewed sung lyrics must be 英文",), "natural English prosody with English lyrics"),
        (("Reviewed sung lyrics must be 中英文",), "intentional Mandarin and English code-switching with clear diction"),
        (("original male lead vocal",), "original male lead vocal"),
        (("original female lead vocal",), "original female lead vocal"),
        (("alternating male and female lead vocals",), "alternating male and female lead vocals"),
        (("演唱歌词语言是：中文",), "natural Mandarin prosody with Chinese lyrics"),
        (("演唱歌词语言是：英文",), "natural English prosody with English lyrics"),
        (("演唱歌词语言是：中英文",), "intentional Mandarin and English code-switching with clear diction"),
        (("男声主唱",), "original male lead vocal"),
        (("女声主唱",), "original female lead vocal"),
        (("男女对唱",), "alternating male and female lead vocals"),
        (("服务", "目标"), "honor the stated creative and delivery purpose"),
        (("孤独", "情绪锚点"), "keep loneliness as the primary emotional anchor"),
        (("未来", "情绪锚点"), "keep a restrained sense of futurity as an emotional anchor"),
        (("宏大", "空间"), "preserve a wide sense of scale without generic bombast"),
        (("希望", "迟到"), "let subtle hope arrive late without a bright motivational turn"),
        (("克制",), "preserve restraint instead of maximizing density or loudness"),
        (("余韵",), "leave a coherent unresolved afterimage"),
        (("不复制", "不模仿", "原创"), "preserve an original non-imitative musical identity"),
    )
    return _unique_strings(
        [style for tokens, style in mappings if all(token in value for token in tokens)],
        limit=3,
    )


_STYLE_ANCHOR_STYLES: tuple[tuple[str, str], ...] = (
    ("华语叙事流行", "Mandarin narrative pop with conversational verses and a concise memorable chorus hook"),
    ("都市 R&B", "intimate urban R&B with syncopated drums, elastic bass, colored harmony, and vocal breathing space"),
    ("独立民谣", "intimate indie folk with concrete storytelling, restrained acoustic texture, and gradual entrances"),
    ("乐队摇滚", "band-driven rock with propulsive drums and bass, guitar density contrast, retreat, then release"),
    ("爵士灵感", "jazz-informed harmony with elastic swing or offbeat phrasing and purposeful response lines"),
    ("国风意象", "contemporary production with a restrained pentatonic motif and one purposeful traditional timbre"),
    ("嘻哈律动", "hip-hop groove with a clear low-end center, rhythmic space for flow, and a concise returning motif"),
    ("灵魂 / Neo-Soul", "warm neo-soul with functional color harmony, behind-the-beat pocket, and intimate vocal responses"),
    ("电子氛围", "atmospheric electronic production shaped by depth, filtering, spectral motion, and one clear motif"),
    ("舞曲脉冲", "dance pulse with a stable groove, expectation built through breaks or filtering, and audible release"),
    ("Lo-fi 卧室感", "close warm lo-fi bedroom production with softened drums, subtle grain, and clear musical content"),
    ("电影叙事", "cinematic narrative development with a returning motif, scene-like transitions, and controlled space"),
    ("游戏氛围", "layerable game-music atmosphere with a loopable motif, state changes, and a non-final ending"),
    ("纯器乐留白", "instrumental composition with a repeatable motif, expressive timbre layers, and structural breathing space"),
    ("原声质感", "natural acoustic production with close performance detail and clear instrument entrances and exits"),
    ("复古合成器", "focused vintage synthesizer palette with a stable bass or arpeggio pulse and progressive filtering"),
    ("管弦张力", "orchestral tension built through register and texture expansion, with a purposeful retreat before release"),
    ("极简制作", "minimal production with few core instruments, precise focus, and structural negative space"),
    ("克制叙述", "restrained close narration with low-density verses, meaningful pauses, and delayed emotional release"),
    ("渐进推进", "progressive development where each return adds one audible layer, register, harmony, or groove change"),
    ("明亮上扬", "bright upward melodic motion, open harmony, and a singable short hook without motivational cliches"),
    ("暗色张力", "dark low-register tension with suspended harmony, unstable rhythmic space, and delayed resolution"),
    ("爆发释放", "clear suppression, retreat, then release through simultaneous rhythmic, harmonic, or register change"),
    # Historical/open API clients used these short labels before the current
    # catalogue existed. Keep them translatable without treating arbitrary
    # free-form labels as safe provider instructions.
    ("摇滚民谣", "folk-rock songwriting with organic acoustic detail and a propulsive live-band release"),
    ("流行", "accessible pop songwriting with a clear melodic center and purposeful section contrast"),
    ("抒情", "lyrical melodic writing with emotional restraint, phrasing space, and a controlled release"),
)


def _controlled_style_anchor_style(value: str) -> str:
    """Translate a catalogue cue without letting arbitrary labels reach Eleven."""

    return next(
        (style for label, style in _STYLE_ANCHOR_STYLES if label in value),
        "",
    )


def _emitted_brief_requirement_styles(
    intent: MusicGenerationIntent,
) -> list[tuple[str, str]]:
    emitted: list[tuple[str, str]] = []
    for requirement in intent.requirements:
        if requirement.enforcement_surface != "provider_creative":
            continue
        translated = (
            _controlled_requirement_styles(requirement.statement)
            if requirement.id in {"lyrics-language", "vocal-preference"}
            else [style]
            if requirement.id.startswith("style-tag-")
            and (style := _controlled_style_anchor_style(requirement.statement))
            else
            ["ground lyrics and hook in concrete everyday scene details; avoid generic abstract romance"]
            if requirement.id == "skill-lyric-reality-v1"
            else ["repeat and vary the core hook; create a sparse contrast then a later energy release"]
            if requirement.id == "skill-hook-dynamic-v1"
            else _controlled_requirement_styles(requirement.statement)
            if requirement.id.startswith("brief-non-negotiable-")
            else []
        )
        if translated:
            emitted.append((requirement.id, translated[0]))
        if len(emitted) == 5:
            break
    return emitted


def _controlled_revision_style(directive_id: str) -> str:
    return {
        "dynamic-section-contrast": (
            "increase section-to-section energy and density contrast using entrances, exits, and silence"
        ),
        "harmonic-turn": (
            "create one clearly audible harmonic or modal turn while preserving the surrounding arrangement"
        ),
        "vocal-dramatic-arc": (
            "shape a clear vocal arc through register, breath, articulation, and dynamics without rewriting lyrics"
        ),
        "rhythmic-articulation": (
            "vary rhythmic accents, syncopation, and note articulation while preserving harmony and section order"
        ),
        "critic-refinement": (
            "apply the frozen critic refinement while preserving approved strengths and the revised section plan"
        ),
    }.get(directive_id, "")


def _eleven_revision_coverage(
    intent: MusicGenerationIntent,
) -> list[IntentProjectionCoverage]:
    result: list[IntentProjectionCoverage] = []
    for directive in intent.revision_directives:
        style = _controlled_revision_style(directive.id)
        result.append(
            coverage_item(
                intent_path=f"revision_directives[{directive.id}]",
                value=directive.model_dump(mode="json"),
                criticality="MUST",
                status="COMPILED" if style else "UNSUPPORTED",
                provider_paths=("composition_plan.chunks[0].positive_styles",)
                if style
                else (),
                reason=(
                    "Selected revision experiment is emitted as a controlled provider instruction"
                    if style
                    else "No controlled provider mapping exists for this revision directive"
                ),
            )
        )
    return result


def _eleven_requirement_coverage(
    intent: MusicGenerationIntent,
) -> list[IntentProjectionCoverage]:
    result: list[IntentProjectionCoverage] = []
    emitted_styles = dict(_emitted_brief_requirement_styles(intent))
    for requirement in intent.requirements:
        if requirement.enforcement_surface != "provider_creative":
            continue
        path = f"requirements[{requirement.id}]"
        if requirement.id == "duration-delivery":
            status: Literal["DIRECT", "COMPILED", "APPROXIMATE", "UNSUPPORTED"] = "DIRECT"
            provider_paths = ("composition_plan.chunks[*].duration_ms",)
            reason = "Exact authorized duration is distributed across all intent sections"
        elif requirement.id in {"vocal-decision", "creation-mode"}:
            status = "COMPILED"
            provider_paths = (
                "composition_plan.chunks[*].text",
                "composition_plan.chunks[*].positive_styles",
                "composition_plan.chunks[*].negative_styles",
            )
            reason = "The section plan and vocal/instrumental controls enforce this decision"
        elif requirement.id == "intent-fact":
            status = "COMPILED"
            provider_paths = ("composition_plan.chunks[0].positive_styles",)
            reason = "The frozen English creative summary and music identity carry the delivery intent"
        elif requirement.id in {"lyrics-language", "vocal-preference"}:
            translated = [emitted_styles[requirement.id]] if requirement.id in emitted_styles else []
            status = (
                "COMPILED"
                if translated and requirement.id == "lyrics-language"
                else "APPROXIMATE"
                if translated
                else "UNSUPPORTED"
            )
            provider_paths = (
                ("composition_plan.chunks[*].positive_styles",)
                if translated
                else ()
            )
            reason = (
                "The user-selected language is passed as composition-plan style guidance and reviewed lyric text."
                if translated and requirement.id == "lyrics-language"
                else "The user-selected lead-vocal target is passed as composition-plan style guidance; the ordinary API has no fixed singer-identity field."
                if translated
                else "The user-selected language or lead-vocal target could not be represented in the current composition plan."
            )
        else:
            translated = [emitted_styles[requirement.id]] if requirement.id in emitted_styles else []
            status = "COMPILED" if translated else "UNSUPPORTED"
            provider_paths = (
                ("composition_plan.chunks[0].positive_styles",)
                if translated
                else ()
            )
            reason = (
                "Requirement is emitted through a controlled English requirement style"
                if translated
                else "No explicit provider field was emitted for this non-standard requirement"
            )
        result.append(
            coverage_item(
                intent_path=path,
                value=requirement.model_dump(mode="json"),
                criticality=requirement.criticality,
                status=status,
                provider_paths=provider_paths,
                reason=reason,
            )
        )
    return result


def _eleven_optional_coverage(
    intent: MusicGenerationIntent,
) -> list[IntentProjectionCoverage]:
    result = [
        coverage_item(
            intent_path="vocal",
            value=intent.vocal,
            criticality="SHOULD",
            status="COMPILED",
            provider_paths=("composition_plan.chunks[*].positive_styles",),
            reason="Vocal character and section delivery use controlled English style terms",
        ),
        coverage_item(
            intent_path="sound",
            value=intent.sound,
            criticality="SHOULD",
            status="APPROXIMATE",
            provider_paths=("composition_plan.chunks[*].positive_styles",),
            reason="The provider exposes style controls rather than a full mix automation graph",
        ),
    ]
    return result


def build_local_quote(
    *,
    duration_ms: int,
    max_cost_usd: Decimal | float | str,
    now: datetime | None = None,
) -> LocalGenerationQuote:
    _validate_duration(duration_ms)
    created_at = _utc_now(now)
    maximum = _money_decimal(max_cost_usd)
    if maximum <= 0 or maximum > MAX_LOCAL_COST_USD:
        raise GenerationPreflightError(
            f"Maximum cost must be greater than 0 and no more than ${MAX_LOCAL_COST_USD}",
            code="COST_CAP_INVALID",
        )
    estimate = (
        ELEVEN_MUSIC_RATE_USD_PER_MINUTE * Decimal(duration_ms) / Decimal(60_000)
    ).quantize(Decimal("0.000001"), rounding=ROUND_CEILING)
    if maximum < estimate:
        raise GenerationPreflightError(
            f"Maximum cost ${maximum} is below the local estimate ${estimate}",
            code="COST_CAP_BELOW_ESTIMATE",
        )
    return LocalGenerationQuote(
        rate_usd_per_minute=ELEVEN_MUSIC_RATE_USD_PER_MINUTE,
        pricing_observed_at=ELEVEN_MUSIC_PRICING_OBSERVED_AT,
        pricing_source_url=ELEVEN_MUSIC_PRICING_SOURCE_URL,
        estimated_cost_usd=estimate,
        max_cost_usd=maximum,
        created_at=created_at,
        expires_at=created_at + QUOTE_TTL,
    )


def canonical_json_bytes(value: Mapping[str, Any]) -> bytes:
    try:
        rendered = json.dumps(
            value,
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        )
    except (TypeError, ValueError) as exc:
        raise GenerationPreflightError(
            "Generation payload is not canonical JSON",
            code="PAYLOAD_NOT_CANONICAL_JSON",
        ) from exc
    return rendered.encode("utf-8")


def canonical_sha256(value: Mapping[str, Any]) -> str:
    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()


def _compile_instrumental_payload(*, prompt_en: str, duration_ms: int) -> dict[str, object]:
    prompt = prompt_en.strip()
    if not prompt:
        raise GenerationPreflightError(
            "Instrumental generation requires a non-empty prompt",
            code="PROMPT_REQUIRED",
        )
    if len(prompt) > MAX_PROMPT_CHARACTERS:
        raise GenerationPreflightError(
            f"Instrumental prompt exceeds {MAX_PROMPT_CHARACTERS} characters",
            code="PROMPT_TOO_LONG",
        )
    return {
        "prompt": prompt,
        "music_length_ms": duration_ms,
        "model_id": ELEVEN_MUSIC_MODEL_ID,
        "force_instrumental": True,
        "sign_with_c2pa": True,
        "store_for_inpainting": False,
    }


def _compile_vocal_payload(
    *,
    song_plan: SongPlan,
    duration_ms: int,
    generation_package: GenerationPackage,
    music_dna: MusicDNA | None,
    vocal_design: VocalDesign | None,
    source_vocal_direction: str | None,
    arrangement: Sequence[ArrangementSection] | None,
    is_preview: bool,
) -> tuple[dict[str, object], str]:
    source_blocks = tuple(
        _LyricBlock(
            name=_clean_section_name(section.name),
            lines=tuple(line.strip() for line in section.lyrics if line.strip()),
            vocal_delivery=section.vocal_delivery.strip(),
        )
        for section in song_plan.sections
        if section.section_type == "vocal"
    )
    if not source_blocks or any(
        not block.lines or not provider_lyric_lines(block.lines)
        for block in source_blocks
    ):
        raise GenerationPreflightError(
            "Every vocal section must contain lyrics",
            code="INCOMPLETE_LYRICS",
        )
    if len(source_blocks) > MAX_COMPOSITION_CHUNKS:
        raise GenerationPreflightError(
            f"SongPlan exceeds {MAX_COMPOSITION_CHUNKS} lyric sections",
            code="TOO_MANY_LYRIC_SECTIONS",
        )

    arrangement_sections = tuple(arrangement or ())
    if is_preview:
        selected_blocks = _select_preview_blocks(source_blocks, duration_ms)
        preview_durations = _preview_chunk_durations(
            selected_blocks,
            duration_ms=duration_ms,
            arrangement=arrangement_sections,
        )
        materials = [
            _ChunkMaterial(
                name=block.name,
                blocks=(block,),
                duration_ms=chunk_duration,
            )
            for block, chunk_duration in zip(
                selected_blocks, preview_durations, strict=True
            )
        ]
        lyric_hash_mode = "representative_preview"
    elif arrangement_sections:
        materials = _arranged_chunk_materials(
            source_blocks,
            arrangement=arrangement_sections,
            duration_ms=duration_ms,
        )
        selected_blocks = source_blocks
        lyric_hash_mode = "complete_song"
    else:
        groups = _fit_blocks_to_duration(source_blocks, duration_ms)
        durations = _even_chunk_durations(duration_ms, len(groups))
        materials = [
            _ChunkMaterial(
                name=" + ".join(block.name for block in group),
                blocks=tuple(group),
                duration_ms=chunk_duration,
            )
            for group, chunk_duration in zip(groups, durations, strict=True)
        ]
        selected_blocks = source_blocks
        lyric_hash_mode = "complete_song"

    negative_styles = _negative_styles(
        generation_package.negative_guidance,
        vocal_design=vocal_design,
        song_plan=song_plan,
    )
    chunks: list[dict[str, object]] = []
    for index, material in enumerate(materials):
        chunk_styles = _chunk_positive_styles(
            index=index,
            total=len(materials),
            blocks=material.blocks,
            generation_package=generation_package,
            music_dna=music_dna,
            vocal_design=vocal_design,
            source_vocal_direction=source_vocal_direction,
        )
        text = "\n\n".join(_render_lyric_block(block) for block in material.blocks)
        role_instruction = provider_vocal_role_instruction(
            line for block in material.blocks for line in block.lines
        )
        if role_instruction:
            chunk_styles.append(role_instruction)
        if not text:
            text = _render_lyric_block(
                _LyricBlock(
                    name=material.name,
                    lines=(),
                    vocal_delivery="",
                )
            )
        chunks.append(
            {
                "text": text,
                "duration_ms": material.duration_ms,
                "positive_styles": chunk_styles,
                "negative_styles": negative_styles,
                "context_adherence": "high",
            }
        )

    emitted_blocks = [
        block
        for material in materials
        for block in material.blocks
    ]
    emitted_lines = [line for block in emitted_blocks for line in block.lines]
    selected_lines = [line for block in selected_blocks for line in block.lines]
    if emitted_lines != selected_lines:
        raise GenerationPreflightError(
            "Composition plan did not preserve the selected lyric sequence",
            code="LYRIC_PRESERVATION_FAILED",
        )
    _validate_chunks(chunks, expected_total_ms=duration_ms)
    lyrics_sha256 = hashlib.sha256(
        canonical_json_bytes(
            {
                "mode": lyric_hash_mode,
                "sections": [
                    {
                        "name": block.name,
                        "lyrics": list(block.lines),
                        "vocal_delivery": block.vocal_delivery,
                    }
                    for block in selected_blocks
                ]
            }
        )
    ).hexdigest()
    return (
        {
            "composition_plan": {"chunks": chunks},
            "model_id": ELEVEN_MUSIC_MODEL_ID,
            "sign_with_c2pa": True,
            "store_for_inpainting": False,
        },
        lyrics_sha256,
    )


def _select_preview_blocks(
    source_blocks: Sequence[_LyricBlock],
    duration_ms: int,
) -> tuple[_LyricBlock, ...]:
    """Choose a deterministic, representative excerpt instead of crushing a song.

    A Music v2 chunk cannot be shorter than three seconds.  At six seconds and
    above we prefer a Verse + Chorus pair; for a smaller smoke test the first
    Chorus is the most useful single-section identity check.
    """

    chorus_indexes = [
        index
        for index, block in enumerate(source_blocks)
        if _section_role(block.name) in {"chorus", "final_chorus"}
    ]
    verse_indexes = [
        index
        for index, block in enumerate(source_blocks)
        if _section_role(block.name) == "verse"
    ]
    if duration_ms < 2 * MIN_CHUNK_DURATION_MS:
        selected_index = (
            chorus_indexes[0]
            if chorus_indexes
            else verse_indexes[0]
            if verse_indexes
            else 0
        )
        return (source_blocks[selected_index],)

    if verse_indexes and chorus_indexes:
        forward_pairs = [
            (verse_index, chorus_index)
            for verse_index in verse_indexes
            for chorus_index in chorus_indexes
            if verse_index < chorus_index
        ]
        candidate_pairs = forward_pairs or [
            (verse_index, chorus_index)
            for verse_index in verse_indexes
            for chorus_index in chorus_indexes
        ]
        verse_index, chorus_index = min(
            candidate_pairs,
            key=lambda pair: (
                pair[1] - pair[0] if pair[1] > pair[0] else abs(pair[1] - pair[0]) + len(source_blocks),
                pair[0],
                pair[1],
            ),
        )
        indexes = sorted({verse_index, chorus_index})
    elif len(source_blocks) >= 2:
        anchor = chorus_indexes[0] if chorus_indexes else 0
        neighbour = anchor - 1 if anchor > 0 else anchor + 1
        indexes = sorted({anchor, neighbour})
    else:
        indexes = [0]
    return tuple(source_blocks[index] for index in indexes)


def _preview_chunk_durations(
    blocks: Sequence[_LyricBlock],
    *,
    duration_ms: int,
    arrangement: Sequence[ArrangementSection],
) -> list[int]:
    weights: list[int] = []
    for block in blocks:
        matched = _find_arrangement_section(block.name, arrangement)
        weights.append(
            (matched.end_seconds - matched.start_seconds) * 1_000
            if matched is not None
            else 1
        )
    return _proportional_chunk_durations(
        duration_ms,
        weights,
        context="representative preview",
    )


def _arranged_chunk_materials(
    source_blocks: Sequence[_LyricBlock],
    *,
    arrangement: Sequence[ArrangementSection],
    duration_ms: int,
) -> list[_ChunkMaterial]:
    if len(arrangement) > MAX_COMPOSITION_CHUNKS:
        raise GenerationPreflightError(
            f"Arrangement exceeds {MAX_COMPOSITION_CHUNKS} provider chunks",
            code="TOO_MANY_ARRANGEMENT_SECTIONS",
        )

    groups: list[list[_LyricBlock]] = [[] for _ in arrangement]
    vocal_indexes = [
        index
        for index, section in enumerate(arrangement)
        if _section_role(section.name) not in {"intro", "outro"}
    ]
    if not vocal_indexes:
        vocal_indexes = list(range(len(arrangement)))

    previous_index = -1
    for block in source_blocks:
        candidates = [
            index
            for index, section in enumerate(arrangement)
            if index > previous_index
            and _sections_match(block.name, section.name)
        ]
        if candidates:
            destination = candidates[0]
        else:
            later_vocal_indexes = [
                index for index in vocal_indexes if index > previous_index
            ]
            destination = (
                later_vocal_indexes[0]
                if later_vocal_indexes
                else vocal_indexes[-1]
            )
        groups[destination].append(block)
        previous_index = destination

    source_durations = [
        (section.end_seconds - section.start_seconds) * 1_000
        for section in arrangement
    ]
    if any(duration <= 0 for duration in source_durations):
        raise GenerationPreflightError(
            "Arrangement sections must have positive duration",
            code="ARRANGEMENT_DURATION_INVALID",
        )
    durations = (
        source_durations
        if sum(source_durations) == duration_ms
        else _proportional_chunk_durations(
            duration_ms,
            source_durations,
            context="arrangement",
        )
    )
    return [
        _ChunkMaterial(
            name=_clean_section_name(section.name),
            blocks=tuple(group),
            duration_ms=chunk_duration,
        )
        for section, group, chunk_duration in zip(
            arrangement, groups, durations, strict=True
        )
    ]


def _proportional_chunk_durations(
    total_ms: int,
    weights: Sequence[int],
    *,
    context: str,
) -> list[int]:
    if not weights or any(weight <= 0 for weight in weights):
        raise GenerationPreflightError(
            f"{context.capitalize()} has invalid duration weights",
            code="CHUNK_DURATION_UNREPRESENTABLE",
        )
    if (
        total_ms < len(weights) * MIN_CHUNK_DURATION_MS
        or total_ms > len(weights) * MAX_CHUNK_DURATION_MS
    ):
        raise GenerationPreflightError(
            f"Requested duration cannot represent the {context} with valid chunks",
            code="CHUNK_DURATION_UNREPRESENTABLE",
        )

    weight_total = sum(weights)
    raw = [total_ms * weight / weight_total for weight in weights]
    durations = [math.floor(value) for value in raw]
    for index in sorted(
        range(len(weights)),
        key=lambda item: (raw[item] - durations[item], -item),
        reverse=True,
    )[: total_ms - sum(durations)]:
        durations[index] += 1
    if any(
        not MIN_CHUNK_DURATION_MS <= value <= MAX_CHUNK_DURATION_MS
        for value in durations
    ):
        raise GenerationPreflightError(
            f"The {context} contains a section outside Music v2 chunk limits",
            code="CHUNK_DURATION_UNREPRESENTABLE",
        )
    return durations


def _find_arrangement_section(
    name: str,
    arrangement: Sequence[ArrangementSection],
) -> ArrangementSection | None:
    exact = [
        section
        for section in arrangement
        if _normalize_section_key(section.name) == _normalize_section_key(name)
    ]
    if exact:
        return exact[0]
    role = _section_role(name)
    if role == "other":
        return None
    return next(
        (section for section in arrangement if _section_role(section.name) == role),
        None,
    )


def _sections_match(song_name: str, arrangement_name: str) -> bool:
    if _normalize_section_key(song_name) == _normalize_section_key(arrangement_name):
        return True
    song_role = _section_role(song_name)
    arrangement_role = _section_role(arrangement_name)
    return song_role != "other" and song_role == arrangement_role


def _normalize_section_key(value: str) -> str:
    return re.sub(r"[^a-z0-9\u4e00-\u9fff]+", "", value.casefold())


def _section_role(value: str) -> str:
    normalized = _normalize_section_key(value)
    if any(token in normalized for token in ("finalchorus", "lastchorus", "最终副歌", "尾副歌")):
        return "final_chorus"
    if any(token in normalized for token in ("prechorus", "预副歌", "前副歌")):
        return "pre_chorus"
    if any(token in normalized for token in ("chorus", "refrain", "副歌")):
        return "chorus"
    if any(token in normalized for token in ("verse", "主歌")):
        return "verse"
    if any(token in normalized for token in ("bridge", "middle8", "桥段", "桥")):
        return "bridge"
    if any(token in normalized for token in ("intro", "opening", "前奏", "开场")):
        return "intro"
    if any(token in normalized for token in ("outro", "ending", "尾奏", "结尾")):
        return "outro"
    return "other"


def _fit_blocks_to_duration(
    source_blocks: Sequence[_LyricBlock], duration_ms: int
) -> list[list[_LyricBlock]]:
    minimum_chunks = math.ceil(duration_ms / MAX_CHUNK_DURATION_MS)
    maximum_chunks = min(MAX_COMPOSITION_CHUNKS, duration_ms // MIN_CHUNK_DURATION_MS)
    target_chunks = min(max(len(source_blocks), minimum_chunks), maximum_chunks)

    if len(source_blocks) > target_chunks:
        quotient, remainder = divmod(len(source_blocks), target_chunks)
        groups: list[list[_LyricBlock]] = []
        cursor = 0
        for group_index in range(target_chunks):
            size = quotient + (1 if group_index < remainder else 0)
            groups.append(list(source_blocks[cursor : cursor + size]))
            cursor += size
        return groups

    working = list(source_blocks)
    while len(working) < target_chunks:
        candidate_index = max(range(len(working)), key=lambda index: len(working[index].lines))
        candidate = working[candidate_index]
        if len(candidate.lines) <= 1:
            break
        midpoint = (len(candidate.lines) + 1) // 2
        first = _LyricBlock(
            candidate.name,
            candidate.lines[:midpoint],
            candidate.vocal_delivery,
        )
        second = _LyricBlock(
            f"{candidate.name} continuation",
            candidate.lines[midpoint:],
            candidate.vocal_delivery,
        )
        working[candidate_index : candidate_index + 1] = [first, second]

    extension_number = 1
    while len(working) < target_chunks:
        working.append(
            _LyricBlock(
                f"Instrumental Extension {extension_number}",
                (),
                "",
            )
        )
        extension_number += 1
    return [[block] for block in working]


def _even_chunk_durations(total_ms: int, chunk_count: int) -> list[int]:
    quotient, remainder = divmod(total_ms, chunk_count)
    durations = [quotient + (1 if index < remainder else 0) for index in range(chunk_count)]
    if any(not MIN_CHUNK_DURATION_MS <= value <= MAX_CHUNK_DURATION_MS for value in durations):
        raise GenerationPreflightError(
            "Requested duration cannot be represented by valid Music v2 chunks",
            code="CHUNK_DURATION_UNREPRESENTABLE",
        )
    return durations


def _chunk_positive_styles(
    *,
    index: int,
    total: int,
    blocks: Sequence[_LyricBlock],
    generation_package: GenerationPackage,
    music_dna: MusicDNA | None,
    vocal_design: VocalDesign | None,
    source_vocal_direction: str | None,
) -> list[str]:
    section_delivery: list[str] = []
    for block in blocks:
        section_delivery.extend(_controlled_delivery_styles(block.vocal_delivery))

    pronunciation = _controlled_pronunciation_styles(
        vocal_design.pronunciation_notes if vocal_design is not None else ()
    )
    harmony = _controlled_harmony_styles(
        vocal_design.harmony_strategy if vocal_design is not None else ""
    )

    musical_identity: list[str] = []
    if music_dna is not None:
        musical_identity.extend(
            item
            for item in (
                music_dna.genre,
                f"{music_dna.bpm} BPM",
                music_dna.key_mode,
                music_dna.instrumentation[0] if music_dna.instrumentation else "",
                music_dna.texture[0] if music_dna.texture else "",
            )
            if _is_english_style(item)
        )

    voice_identity: list[str] = []
    if vocal_design is not None:
        voice_identity.extend(_controlled_delivery_styles(vocal_design.character))
        voice_identity.extend(_controlled_delivery_styles(vocal_design.delivery))
    user_direction = _controlled_delivery_styles(source_vocal_direction or "")

    phase_style = _phase_style(index, total)
    if index == 0:
        candidates = [
            *section_delivery[:3],
            *user_direction[:2],
            *pronunciation[:1],
            *harmony[:1],
            *musical_identity[:3],
            *voice_identity[:1],
            "natural human phrasing with audible breath",
            "original non-imitative vocal identity",
            phase_style,
            *_english_prompt_fragments(generation_package.prompt_en)[:1],
        ]
        styles = _unique_strings(
            (item for item in candidates if _is_english_style(item)),
            limit=10,
        )
        fallback = [
            "cohesive original song identity",
            "clear melodic phrasing",
            "natural dynamic development",
            "centered intelligible lead vocal",
            "restrained expressive delivery",
            "balanced acoustic perspective",
        ]
        styles = _unique_strings([*styles, *fallback], limit=10)
        if len(styles) < 6:
            raise GenerationPreflightError(
                "Could not establish a clear early-chunk style set",
                code="ENGLISH_STYLES_REQUIRED",
            )
        return styles

    candidates = [
        *section_delivery[:3],
        *user_direction[:2],
        musical_identity[0] if musical_identity else "",
        "cohesive continuity with the established song",
        *pronunciation[:1],
        *harmony[:1],
        phase_style,
        "natural human phrasing",
    ]
    return _unique_strings(
        (item for item in candidates if _is_english_style(item)),
        limit=9,
    )


def _negative_styles(
    guidance: Sequence[str],
    *,
    vocal_design: VocalDesign | None,
    song_plan: SongPlan,
) -> list[str]:
    controlled = [
        "robotic diction",
        "hard pitch correction",
        "constant vibrato",
        "metallic sibilance",
        "over-enunciated consonants",
        "abrupt formant shifts",
        "overcompressed lead vocals",
        "perfectly quantized vocal phrasing",
        "artificially widened lead vocal",
        "artist identity imitation",
        "copyrighted melody quotation",
        "unintelligible lead vocals",
        "muddy vocal masking",
        "constant maximal loudness",
    ]
    source_avoid = [
        *guidance,
        *song_plan.avoid,
        *(vocal_design.avoid if vocal_design is not None else ()),
    ]
    supplied: list[str] = []
    for item in source_avoid:
        if _is_english_style(item):
            supplied.extend(_english_prompt_fragments(item))
        else:
            supplied.extend(_controlled_avoid_styles(item))
    return _unique_strings([*controlled, *supplied], limit=18)


def _controlled_delivery_styles(value: str) -> list[str]:
    """Map creative vocal decisions without replacing their section identity."""

    if _is_english_style(value):
        return _english_prompt_fragments(value)[:4]
    mappings = (
        (("近距离", "靠前", "近讲", "贴耳"), "close-miked intimate lead vocal"),
        (("低吟", "低声"), "low-register intimate phrasing"),
        (("气息感", "带气", "气声"), "breathy delivery with audible natural breath"),
        (("咬字轻柔", "轻柔咬字"), "soft-edged natural articulation"),
        (("尾音微颤", "轻微颤音"), "restrained late-onset vibrato at phrase endings"),
        (("音量渐强", "渐强"), "gradual dynamic lift"),
        (("音域缓慢上升", "音域上升"), "gradually rising vocal register"),
        (("迫切", "急切"), "restrained sense of urgency"),
        (("声音舒展", "舒展"), "spacious supported legato phrasing"),
        (("末音延长", "尾音延长"), "naturally sustained phrase-ending vowels"),
        (("耳语",), "close whisper-like delivery without losing diction"),
        (("念白",), "near-spoken intimate phrasing"),
        (("坚定", "笃定"), "grounded confident delivery"),
        (("饱满",), "supported full tone without shouting"),
        (("渐弱",), "natural vocal diminuendo"),
        (("少修饰", "克制", "收着"), "restrained unembellished phrasing"),
        (("句尾", "呼吸"), "audible natural breaths at phrase endings"),
        (("自然语流", "自然语气"), "conversational natural-language phrasing"),
        (("音区打开", "上移", "拉开"), "supported open mixed voice"),
        (("不喊", "不嘶吼"), "supported lift without shouting"),
        (("核心句", "可懂"), "fully intelligible hook delivery"),
        (("节奏放松", "放松节拍"), "relaxed timing with natural push and pull"),
        (("接近独白", "近似独白"), "near-spoken phrasing"),
        (("逐步恢复旋律", "恢复旋律重心"), "gradual return to melodic focus"),
        (("主唱清晰", "语义清晰"), "centered intelligible lead vocal"),
        (("最后一句", "撤去"), "exposed final line with minimal accompaniment"),
        (("紧促咬字", "紧凑咬字"), "urgent compact diction without rushing"),
        (("拉长元音", "延长元音"), "naturally sustained open vowels"),
        (("不确定感", "脆弱"), "subtle vulnerable vocal texture"),
        (("亲密",), "intimate vocal presence"),
        (("清晰",), "clear lyric-forward lead vocal"),
    )
    return _map_controlled_phrases(value, mappings, limit=4)


def _controlled_pronunciation_styles(values: Sequence[str]) -> list[str]:
    result: list[str] = []
    mappings = (
        (("中文", "汉语", "普通话"), "natural Mandarin prosody"),
        (("英文", "英语"), "natural English prosody"),
        (("自然语流", "自然语气"), "conversational language-specific diction"),
        (("核心钩子", "核心句"), "precise but unforced hook pronunciation"),
        (("辅音", "咬字"), "clear soft-edged consonants"),
        (("元音",), "natural open vowels on sustained notes"),
        (("语义清晰", "可懂"), "high lyric intelligibility without over-enunciation"),
    )
    for value in values:
        if _is_english_style(value):
            result.extend(_english_prompt_fragments(value)[:2])
        else:
            result.extend(_map_controlled_phrases(value, mappings, limit=2))
    if values and not result:
        result.append("natural language-specific pronunciation")
    return _unique_strings(result, limit=3)


def _controlled_harmony_styles(value: str) -> list[str]:
    if not value:
        return []
    if _is_english_style(value):
        return _english_prompt_fragments(value)[:3]
    mappings = (
        (("副歌第二遍", "第二遍"), "sparse harmony enters on the repeated chorus"),
        (("三度",), "selective third-above harmony"),
        (("八度",), "occasional octave harmony"),
        (("桥段撤去", "桥段无和声"), "exposed solo lead in the bridge"),
        (("不叠", "单一主唱", "单声部"), "single lead vocal without stacked doubles"),
        (("稀疏", "少量", "克制"), "sparse restrained backing harmonies"),
        (("对唱",), "light call-and-response backing vocals"),
        (("和声",), "supportive harmonies that never mask the lead"),
    )
    mapped = _map_controlled_phrases(value, mappings, limit=3)
    return mapped or ["restrained section-aware backing harmonies"]


def _controlled_avoid_styles(value: str) -> list[str]:
    mappings = (
        (("机器人", "机械咬字", "机械感"), "robotic diction"),
        (("过度修音", "强修音", "音高修正"), "hard pitch correction"),
        (("持续颤音", "过度颤音"), "constant vibrato"),
        (("齿音", "金属感"), "metallic sibilance"),
        (("过度压缩", "重压缩"), "overcompressed lead vocals"),
        (("过度咬字", "播音腔"), "over-enunciated consonants"),
        (("突兀变调", "音色突变", "共振峰"), "abrupt formant shifts"),
        (("过度气声", "全程气声"), "constant breathy vocal texture"),
        (("鼻音", "鼻腔"), "excessive nasal resonance"),
        (("高声嘶吼", "喊唱", "嘶吼"), "shouted lead vocals"),
        (("厚重和声", "堆叠和声"), "synthetic stacked vocal doubles"),
        (("现实歌手", "艺术家模仿", "声线模仿"), "artist identity imitation"),
        (("牺牲歌词可懂度", "歌词不清"), "unintelligible lead vocals"),
        (("全程最大响度", "持续高音"), "constant maximal loudness"),
    )
    return _map_controlled_phrases(value, mappings, limit=3)


def _map_controlled_phrases(
    value: str,
    mappings: Sequence[tuple[Sequence[str], str]],
    *,
    limit: int,
) -> list[str]:
    matches = [
        style
        for tokens, style in mappings
        if any(token in value for token in tokens)
    ]
    return _unique_strings(matches, limit=limit)


def _english_prompt_fragments(prompt: str) -> list[str]:
    fragments = re.split(
        r"[.;\n]+",
        _normalize_provider_english_punctuation(prompt),
    )
    return [
        normalized
        for fragment in fragments
        if (normalized := " ".join(fragment.split()))
        and len(normalized) <= 180
        and _is_english_style(normalized)
    ][:8]


def _is_english_style(value: str) -> bool:
    normalized = " ".join(value.split())
    return bool(normalized and normalized.isascii() and re.search(r"[A-Za-z]", normalized))


def _normalize_provider_english_punctuation(value: str) -> str:
    """Convert harmless rich-text punctuation without translating content."""

    return " ".join(
        str(value)
        .translate(
            str.maketrans(
                {
                    "\u00a0": " ",
                    "\u202f": " ",
                    "\u2010": "-",
                    "\u2011": "-",
                    "\u2012": "-",
                    "\u2013": "-",
                    "\u2014": "-",
                    "\u2212": "-",
                    "\u2018": "'",
                    "\u2019": "'",
                    "\u201c": '"',
                    "\u201d": '"',
                    "\u2026": "...",
                }
            )
        )
        .split()
    )


def _unique_strings(values: Sequence[str] | Any, *, limit: int) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for value in values:
        normalized = " ".join(str(value).split())
        key = normalized.casefold()
        if normalized and key not in seen:
            seen.add(key)
            result.append(normalized)
        if len(result) == limit:
            break
    return result


def _phase_style(index: int, total: int) -> str:
    if total == 1:
        return "complete miniature song arc"
    if index == 0:
        return "confident opening with room to develop"
    if index == total - 1:
        return "resolved ending with a memorable final gesture"
    if index >= (total * 2) // 3:
        return "heightened late-song energy without clipping"
    return "progressive section development with clear continuity"


def _render_lyric_block(block: _LyricBlock) -> str:
    header = f"[{block.name}]"
    lines = provider_lyric_lines(block.lines)
    if not lines:
        return f"{header}\n{{instrumental continuation}}"
    return f"{header}\n" + "\n".join(lines)


def _clean_section_name(value: str) -> str:
    normalized = " ".join(value.replace("[", "(").replace("]", ")").split())
    return normalized or "Section"


def _validate_chunks(chunks: Sequence[Mapping[str, object]], *, expected_total_ms: int) -> None:
    if not 1 <= len(chunks) <= MAX_COMPOSITION_CHUNKS:
        raise GenerationPreflightError(
            "Composition plan chunk count is outside Music v2 limits",
            code="CHUNK_COUNT_INVALID",
        )
    durations = [int(chunk["duration_ms"]) for chunk in chunks]
    if any(not MIN_CHUNK_DURATION_MS <= value <= MAX_CHUNK_DURATION_MS for value in durations):
        raise GenerationPreflightError(
            "Composition plan contains an invalid chunk duration",
            code="CHUNK_DURATION_INVALID",
        )
    if sum(durations) != expected_total_ms:
        raise GenerationPreflightError(
            "Composition plan duration does not match the authorized duration",
            code="CHUNK_TOTAL_MISMATCH",
        )
    for chunk in chunks:
        positive = chunk.get("positive_styles")
        negative = chunk.get("negative_styles")
        if not isinstance(positive, list) or not all(_is_english_style(item) for item in positive):
            raise GenerationPreflightError(
                "Composition plan positive styles must be English",
                code="ENGLISH_STYLES_REQUIRED",
            )
        if not isinstance(negative, list) or not all(_is_english_style(item) for item in negative):
            raise GenerationPreflightError(
                "Composition plan negative styles must be English",
                code="ENGLISH_STYLES_REQUIRED",
            )


def _validate_duration(duration_ms: int) -> None:
    if isinstance(duration_ms, bool) or not isinstance(duration_ms, int):
        raise GenerationPreflightError(
            "Duration must be an integer number of milliseconds",
            code="DURATION_INVALID",
        )
    if not MIN_MUSIC_DURATION_MS <= duration_ms <= MAX_MUSIC_DURATION_MS:
        raise GenerationPreflightError(
            "Duration must be between 3,000 and 600,000 milliseconds",
            code="DURATION_OUT_OF_RANGE",
        )


def _money_decimal(value: Decimal | float | str) -> Decimal:
    try:
        result = Decimal(str(value))
    except (InvalidOperation, ValueError) as exc:
        raise GenerationPreflightError(
            "Maximum cost is not a valid decimal amount",
            code="COST_CAP_INVALID",
        ) from exc
    if not result.is_finite():
        raise GenerationPreflightError(
            "Maximum cost must be finite",
            code="COST_CAP_INVALID",
        )
    return result


def _utc_now(value: datetime | None) -> datetime:
    if value is None:
        return datetime.now(timezone.utc)
    if value.tzinfo is None or value.utcoffset() is None:
        raise GenerationPreflightError(
            "Quote timestamps must be timezone-aware",
            code="QUOTE_TIME_INVALID",
        )
    return value.astimezone(timezone.utc)


__all__ = [
    "ELEVEN_MUSIC_PRICING_OBSERVED_AT",
    "ELEVEN_MUSIC_PRICING_SOURCE_URL",
    "ELEVEN_MUSIC_RATE_USD_PER_MINUTE",
    "ELEVEN_EXECUTABLE_FROZEN_COMPILER_VERSIONS",
    "GenerationPreflight",
    "GenerationPreflightError",
    "GENERATION_COMPILER_VERSION",
    "LEGACY_GENERATION_COMPILER_VERSION",
    "PREVIOUS_GENERATION_COMPILER_VERSION",
    "LocalGenerationQuote",
    "build_generation_preflight",
    "build_local_quote",
    "canonical_json_bytes",
    "canonical_sha256",
    "compile_generation_preflight",
    "compile_generation_preflight_from_intent",
]
