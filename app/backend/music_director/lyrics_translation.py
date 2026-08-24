"""Display-only English-to-Chinese lyric translations.

The translation artifact is intentionally outside DirectionRun outputs and all
music-generation contracts.  This module may call a text model, but it never
calls a music adapter or creates a GenerationJob.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
from datetime import datetime, timezone
from typing import Any, Iterable
from uuid import uuid4

from .agent_engine import OpenAIAgentEngine
from .deepseek_engine import DeepSeekAgentEngine
from .minimax_m3_engine import MiniMaxM3AgentEngine
from .models import (
    LyricTranslationArtifact,
    LyricTranslationDraft,
    LyricTranslationLine,
    SongPlan,
)


PROMPT_VERSION = "lyrics-zh-display-translation-v1"
TRANSLATION_STAGE_NAME = "Lyrics Reading Translation"


class LyricsTranslationError(RuntimeError):
    code = "LYRICS_TRANSLATION_FAILED"


class LyricsTranslationContractError(LyricsTranslationError):
    code = "LYRICS_TRANSLATION_CONTRACT_INVALID"


class LyricsTranslationUnavailableError(LyricsTranslationError):
    code = "LYRICS_TRANSLATION_SERVICE_UNAVAILABLE"


def _canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def song_plan_sha256(song_plan: SongPlan) -> str:
    canonical = _canonical_json(song_plan.model_dump(mode="json", exclude_none=True))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def lyric_source_records(song_plan: SongPlan) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for section_index, section in enumerate(song_plan.sections):
        if section.section_type != "vocal":
            continue
        for line_index, raw_line in enumerate(section.lyrics):
            source_text = raw_line.strip()
            if not source_text:
                continue
            records.append(
                {
                    "id": f"s{section_index:02d}l{line_index:03d}",
                    "section_index": section_index,
                    "line_index": line_index,
                    "section_name": section.name,
                    "section_role": section.role,
                    "source_text": source_text,
                    "source_line_sha256": hashlib.sha256(
                        source_text.encode("utf-8")
                    ).hexdigest(),
                }
            )
    if not records:
        raise LyricsTranslationContractError("当前方案没有可翻译的演唱歌词。")
    return records


def lyrics_source_sha256(records: Iterable[dict[str, Any]]) -> str:
    canonical = _canonical_json(list(records))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def is_english_song_plan(song_plan: SongPlan) -> bool:
    language = song_plan.language.strip().lower().replace("_", " ")
    if any(marker in language for marker in ("bilingual", "中英文", "双语")):
        return False
    return language in {"en", "eng", "english", "英文", "英语"} or "english" in language


def translation_prompt(song_plan: SongPlan, records: list[dict[str, Any]]) -> str:
    source_lines = [
        {
            "id": record["id"],
            "section": record["section_name"],
            "role": record["section_role"],
            "en": record["source_text"],
        }
        for record in records
    ]
    return _canonical_json(
        {
            "task": "translate_frozen_english_song_lyrics_for_chinese_reading",
            "prompt_version": PROMPT_VERSION,
            "song_title": song_plan.working_title,
            "source_language": "en",
            "target_language": "zh-CN",
            "rules": [
                "Return exactly one Chinese reading translation for every supplied id.",
                "Keep the ids and their order unchanged; never merge, split, add, or omit a line.",
                "Translate meaning, point of view, tense, imagery, and emotional restraint faithfully.",
                "Prefer natural concise Simplified Chinese over literal machine phrasing.",
                "Do not add explanations, section headings, romanization, English repeats, or performance instructions.",
                "The Chinese text is display-only and must never be treated as sung lyrics.",
            ],
            "lines": source_lines,
        }
    )


def _translation_instructions() -> str:
    return (
        "You translate frozen English song lyrics into concise natural Simplified Chinese for reading. "
        "Do not rewrite the song, add a story, rhyme, or improve the English. Preserve each input line as "
        "one output line with the identical id and order. The result is display-only: never label Chinese "
        "as singable or provider-facing lyrics. Return only the required JSON object."
    )


def _response_content(result: Any, raw_output: Any) -> str:
    content = getattr(result, "response_content", None)
    if isinstance(content, str) and content:
        return content
    if hasattr(raw_output, "model_dump"):
        return _canonical_json(raw_output.model_dump(mode="json"))
    return _canonical_json(raw_output)


def _usage(result: Any) -> tuple[int, int]:
    source = getattr(getattr(result, "context_wrapper", None), "usage", None)
    return (
        int(getattr(source, "input_tokens", 0) or 0),
        int(getattr(source, "output_tokens", 0) or 0),
    )


async def _run_translation_attempt(
    *,
    engine: MiniMaxM3AgentEngine | DeepSeekAgentEngine,
    prompt: str,
) -> tuple[LyricTranslationDraft, str, str, str, int, int, str]:
    compiled = engine._compile_stage_request(
        TRANSLATION_STAGE_NAME,
        _translation_instructions(),
        LyricTranslationDraft,
        prompt,
    )
    result = await engine._run_compiled_stage(compiled)
    OpenAIAgentEngine._validate_response_state(result)
    raw_output = result.final_output if hasattr(result, "final_output") else result
    if isinstance(raw_output, str):
        raw_output = json.loads(raw_output)
    normalizer = getattr(result, "output_normalizer", None)
    if normalizer is not None:
        raw_output = normalizer(raw_output)
    draft = (
        raw_output
        if isinstance(raw_output, LyricTranslationDraft)
        else LyricTranslationDraft.model_validate(raw_output)
    )
    content = _response_content(result, draft)
    input_tokens, output_tokens = _usage(result)
    return (
        draft,
        compiled.provider,
        compiled.model,
        compiled.request_sha256,
        input_tokens,
        output_tokens,
        hashlib.sha256(content.encode("utf-8")).hexdigest(),
    )


def _build_artifact(
    *,
    project_id: str,
    run_id: str,
    song_plan: SongPlan,
    records: list[dict[str, Any]],
    draft: LyricTranslationDraft,
    provider: str,
    model: str,
    request_sha256: str,
    response_sha256: str,
    input_tokens: int,
    output_tokens: int,
    attempt_count: int,
    fallback_from_provider: str | None,
    created_at: datetime | None = None,
) -> LyricTranslationArtifact:
    expected_ids = [record["id"] for record in records]
    actual_ids = [line.id for line in draft.lines]
    if actual_ids != expected_ids or len(set(actual_ids)) != len(actual_ids):
        raise LyricsTranslationContractError(
            "文字服务没有逐行返回完整歌词；没有保存这次对照。"
        )
    translations = {line.id: line.zh.strip() for line in draft.lines}
    if any(not translations[line_id] for line_id in expected_ids):
        raise LyricsTranslationContractError(
            "文字服务返回了空白译文；没有保存这次对照。"
        )
    lines = [
        LyricTranslationLine(
            **record,
            translated_text=translations[record["id"]],
        )
        for record in records
    ]
    return LyricTranslationArtifact(
        id=str(uuid4()),
        project_id=project_id,
        run_id=run_id,
        song_plan_sha256=song_plan_sha256(song_plan),
        lyrics_source_sha256=lyrics_source_sha256(records),
        lines=lines,
        provider=provider,
        model=model,
        request_sha256=request_sha256,
        response_sha256=response_sha256,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        attempt_count=attempt_count,
        fallback_from_provider=fallback_from_provider,
        created_at=created_at or datetime.now(timezone.utc),
        evidence_boundary=(
            "中文仅是基于冻结英文方案生成的阅读翻译，没有提交给音乐模型，"
            "不证明生成音频逐字演唱了英文原词。"
        ),
    )


def reuse_translation(
    *,
    source: LyricTranslationArtifact,
    project_id: str,
    run_id: str,
    song_plan: SongPlan,
    created_at: datetime | None = None,
) -> LyricTranslationArtifact:
    records = lyric_source_records(song_plan)
    current_sha = lyrics_source_sha256(records)
    if current_sha != source.lyrics_source_sha256:
        raise LyricsTranslationContractError("歌词已经变化，不能沿用旧版中文对照。")
    source_by_id = {line.id: line.translated_text for line in source.lines}
    draft = LyricTranslationDraft(
        lines=[
            {"id": record["id"], "zh": source_by_id[record["id"]]}
            for record in records
        ]
    )
    artifact = _build_artifact(
        project_id=project_id,
        run_id=run_id,
        song_plan=song_plan,
        records=records,
        draft=draft,
        provider=source.provider,
        model=source.model,
        request_sha256=source.request_sha256,
        response_sha256=source.response_sha256,
        input_tokens=0,
        output_tokens=0,
        attempt_count=0,
        fallback_from_provider=None,
        created_at=created_at,
    )
    return artifact.model_copy(
        update={"reused_from_translation_id": source.id},
    )


async def generate_translation(
    *,
    project_id: str,
    run_id: str,
    song_plan: SongPlan,
    primary: MiniMaxM3AgentEngine,
    fallback: DeepSeekAgentEngine,
) -> LyricTranslationArtifact:
    if not is_english_song_plan(song_plan):
        raise LyricsTranslationContractError("只有英文演唱方案需要生成中文对照。")
    records = lyric_source_records(song_plan)
    prompt = translation_prompt(song_plan, records)
    primary_ready = primary.availability() in {"READY", "TEST_RUNNER"}
    fallback_ready = fallback.availability() in {"READY", "TEST_RUNNER"}
    engines: list[MiniMaxM3AgentEngine | DeepSeekAgentEngine] = []
    if primary_ready:
        engines.append(primary)
    if fallback_ready:
        engines.append(fallback)
    if not engines:
        raise LyricsTranslationUnavailableError(
            "中文对照需要 MiniMax-M3 或 DeepSeek 文字服务，请先在设置中连接其中一个。"
        )

    failures: list[Exception] = []
    for attempt_count, engine in enumerate(engines[:2], start=1):
        try:
            (
                draft,
                provider,
                model,
                request_sha256,
                input_tokens,
                output_tokens,
                response_sha256,
            ) = await _run_translation_attempt(engine=engine, prompt=prompt)
            return _build_artifact(
                project_id=project_id,
                run_id=run_id,
                song_plan=song_plan,
                records=records,
                draft=draft,
                provider=provider,
                model=model,
                request_sha256=request_sha256,
                response_sha256=response_sha256,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                attempt_count=attempt_count,
                fallback_from_provider=(
                    "minimax_m3" if attempt_count == 2 and primary_ready else None
                ),
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # bounded fallback; the original exception is never exposed
            failures.append(exc)

    last = failures[-1] if failures else None
    raise LyricsTranslationError(
        "中文对照没有生成成功；英文歌词和已有音乐不受影响，可以稍后重试。"
    ) from last


__all__ = [
    "LyricsTranslationContractError",
    "LyricsTranslationError",
    "LyricsTranslationUnavailableError",
    "PROMPT_VERSION",
    "generate_translation",
    "is_english_song_plan",
    "lyric_source_records",
    "lyrics_source_sha256",
    "reuse_translation",
    "song_plan_sha256",
]
