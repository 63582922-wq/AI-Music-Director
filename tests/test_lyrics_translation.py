from __future__ import annotations

import asyncio
import json
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.backend.music_director.deepseek_engine import DeepSeekAgentEngine
from app.backend.music_director.director import HeuristicMusicEngine
from app.backend.music_director.generation_projection import compile_generation_projection
from app.backend.music_director.lyrics_translation import (
    LyricsTranslationError,
    LyricsTranslationContractError,
    generate_translation,
    lyric_source_records,
    lyrics_source_sha256,
    reuse_translation,
    song_plan_sha256,
)
from app.backend.music_director.minimax_m3_engine import MiniMaxM3AgentEngine
from app.backend.music_director.models import (
    CreateProjectRequest,
    CreativeProject,
    LyricSection,
    LyricTranslationArtifact,
    LyricTranslationDraft,
    SongPlan,
)
from app.backend.music_director.repository import JsonProjectRepository
from app.backend.music_director.service import MusicDirectorService


NOW = datetime(2026, 8, 18, 6, 0, tzinfo=timezone.utc)
PROJECT_ID = "00000000-0000-0000-0000-000000001701"
RUN_ID = "00000000-0000-0000-0000-000000001702"


def _song_plan(*, changed: bool = False) -> SongPlan:
    return SongPlan(
        working_title="Long After You",
        language="English",
        lyrics_origin="agent_original",
        perspective="first person",
        core_hook="I still set one place for you",
        structure=["Verse 1", "Chorus", "Chorus"],
        sections=[
            LyricSection(
                name="Verse 1",
                role="verse",
                section_type="vocal",
                purpose="Set the ordinary scene",
                lyrics=[
                    "Morning light on the empty chair",
                    "I pour two cups before I know",
                ],
                vocal_delivery="close and restrained",
            ),
            LyricSection(
                name="Chorus",
                role="chorus",
                section_type="vocal",
                purpose="State the hook",
                lyrics=[
                    "I still set one place for you",
                    "Long after you let go",
                ],
                vocal_delivery="open but not shouted",
            ),
            LyricSection(
                name="Chorus",
                role="chorus",
                section_type="vocal",
                purpose="Repeat with a changed last line",
                lyrics=[
                    "I still set one place for you",
                    "Long after you let go" if not changed else "Long after the room went cold",
                ],
                vocal_delivery="slightly fuller",
            ),
        ],
        melodic_strategy="A narrow verse opens into a fourth on the hook.",
        lyrical_arc="Habit becomes recognition.",
        writing_notes=["Use concrete domestic details."],
        avoid=["generic forever language"],
    )


def _draft(plan: SongPlan) -> LyricTranslationDraft:
    translated = {
        "Morning light on the empty chair": "晨光落在那把空椅子上",
        "I pour two cups before I know": "回过神来，我已经倒了两杯",
        "I still set one place for you": "我还是会替你留一个位置",
        "Long after you let go": "在你放手很久以后",
        "Long after the room went cold": "在房间冷却很久以后",
    }
    return LyricTranslationDraft(
        lines=[
            {"id": record["id"], "zh": translated[record["source_text"]]}
            for record in lyric_source_records(plan)
        ]
    )


def _success_result(plan: SongPlan):
    draft = _draft(plan)
    content = draft.model_dump_json()
    return SimpleNamespace(
        final_output=draft,
        response_content=content,
        context_wrapper=SimpleNamespace(
            usage=SimpleNamespace(requests=1, input_tokens=120, output_tokens=80)
        ),
        provider_request_id="translation-test",
        finish_reason="stop",
    )


def _project() -> tuple[CreativeProject, object]:
    source = CreateProjectRequest(
        title="Long After You",
        inspiration="An English song about habits that outlive a relationship.",
        creation_mode="vocal_song",
        intent="original English song",
        vocals="vocal",
        lyrics_language="英文",
        target_duration_seconds=180,
    )
    run = HeuristicMusicEngine().direct(
        PROJECT_ID,
        source,
        run_id=RUN_ID,
        source_revision=1,
    )
    run.outputs.song_plan = _song_plan()
    project = CreativeProject(
        id=PROJECT_ID,
        revision=1,
        created_at=NOW,
        updated_at=NOW,
        source=source,
        runs=[run],
        selected_run_id=run.id,
    )
    return project, project.runs[0]


def test_translation_preserves_duplicate_occurrences_and_hashes() -> None:
    plan = _song_plan()
    records = lyric_source_records(plan)

    assert [record["id"] for record in records] == [
        "s00l000",
        "s00l001",
        "s01l000",
        "s01l001",
        "s02l000",
        "s02l001",
    ]
    assert records[2]["source_text"] == records[4]["source_text"]
    assert len(lyrics_source_sha256(records)) == 64
    assert len(song_plan_sha256(plan)) == 64


def test_minimax_failure_falls_back_once_to_deepseek() -> None:
    plan = _song_plan()
    calls: list[str] = []

    async def primary_runner(spec, prompt):
        del spec, prompt
        calls.append("minimax")
        raise RuntimeError("temporary primary failure")

    async def fallback_runner(spec, prompt):
        del spec, prompt
        calls.append("deepseek")
        return _success_result(plan)

    artifact = asyncio.run(
        generate_translation(
            project_id=PROJECT_ID,
            run_id=RUN_ID,
            song_plan=plan,
            primary=MiniMaxM3AgentEngine(runner=primary_runner),
            fallback=DeepSeekAgentEngine(runner=fallback_runner),
        )
    )

    assert calls == ["minimax", "deepseek"]
    assert artifact.provider == "deepseek"
    assert artifact.attempt_count == 2
    assert artifact.fallback_from_provider == "minimax_m3"
    assert artifact.display_only is True
    assert artifact.eligible_for_music_generation is False


def test_wrong_line_order_is_rejected_without_partial_artifact() -> None:
    plan = _song_plan()

    async def wrong_runner(spec, prompt):
        del spec, prompt
        draft = _draft(plan)
        draft.lines[0], draft.lines[1] = draft.lines[1], draft.lines[0]
        return SimpleNamespace(
            final_output=draft,
            response_content=draft.model_dump_json(),
            context_wrapper=SimpleNamespace(usage=SimpleNamespace()),
            finish_reason="stop",
        )

    with pytest.raises(LyricsTranslationError, match="中文对照没有生成成功"):
        asyncio.run(
            generate_translation(
                project_id=PROJECT_ID,
                run_id=RUN_ID,
                song_plan=plan,
                primary=MiniMaxM3AgentEngine(runner=wrong_runner),
                fallback=DeepSeekAgentEngine(runner=wrong_runner),
            )
        )


def test_persisted_artifact_rejects_reordered_positions_even_with_recomputed_hash() -> None:
    plan = _song_plan()

    async def runner(spec, prompt):
        del spec, prompt
        return _success_result(plan)

    artifact = asyncio.run(
        generate_translation(
            project_id=PROJECT_ID,
            run_id=RUN_ID,
            song_plan=plan,
            primary=MiniMaxM3AgentEngine(runner=runner),
            fallback=DeepSeekAgentEngine(runner=runner),
        )
    )
    payload = artifact.model_dump(mode="json")
    payload["lines"] = list(reversed(payload["lines"]))
    payload["lyrics_source_sha256"] = lyrics_source_sha256(
        {
            key: line[key]
            for key in (
                "id",
                "section_index",
                "line_index",
                "section_name",
                "section_role",
                "source_text",
                "source_line_sha256",
            )
        }
        for line in payload["lines"]
    )

    with pytest.raises(ValueError, match="frozen lyric order"):
        LyricTranslationArtifact.model_validate(payload)


def test_service_caches_same_run_and_never_creates_generation_job(tmp_path: Path) -> None:
    calls = 0
    project, run = _project()

    async def runner(spec, prompt):
        nonlocal calls
        del spec, prompt
        calls += 1
        return _success_result(run.outputs.song_plan)

    repository = JsonProjectRepository(tmp_path / "projects")
    repository.save(project)
    service = MusicDirectorService(
        repository,
        minimax_m3_engine=MiniMaxM3AgentEngine(runner=runner),
        deepseek_engine=DeepSeekAgentEngine(runner=runner),
    )
    first = asyncio.run(service.create_lyrics_translation(project.id, run.id))
    second = asyncio.run(service.create_lyrics_translation(project.id, run.id))
    restored = repository.get(project.id)

    assert first.id == second.id
    assert calls == 1
    assert len(restored.lyric_translations) == 1
    assert restored.generation_jobs == []
    assert restored.runs[0].outputs.song_plan == _song_plan()


def test_reuse_rejects_changed_lyrics() -> None:
    plan = _song_plan()

    async def runner(spec, prompt):
        del spec, prompt
        return _success_result(plan)

    source = asyncio.run(
        generate_translation(
            project_id=PROJECT_ID,
            run_id=RUN_ID,
            song_plan=plan,
            primary=MiniMaxM3AgentEngine(runner=runner),
            fallback=DeepSeekAgentEngine(runner=runner),
        )
    )
    with pytest.raises(LyricsTranslationContractError):
        reuse_translation(
            source=source,
            project_id=PROJECT_ID,
            run_id="00000000-0000-0000-0000-000000001703",
            song_plan=_song_plan(changed=True),
        )


def test_reading_translation_never_changes_any_vocal_provider_payload() -> None:
    project, run = _project()

    async def runner(spec, prompt):
        del spec, prompt
        return _success_result(run.outputs.song_plan)

    artifact = asyncio.run(
        generate_translation(
            project_id=project.id,
            run_id=run.id,
            song_plan=run.outputs.song_plan,
            primary=MiniMaxM3AgentEngine(runner=runner),
            fallback=DeepSeekAgentEngine(runner=runner),
        )
    )
    translated_project = project.model_copy(
        update={"lyric_translations": [artifact]},
        deep=True,
    )
    routes = [
        ("eleven_music", {"model_id": "music_v2", "max_cost_usd": "2.00"}),
        ("minimax_music", {"model_id": "music-3.0"}),
        ("mureka_music", {}),
        ("sunoapi_org", {}),
    ]
    for adapter, options in routes:
        before = compile_generation_projection(
            project=project,
            run=run,
            adapter=adapter,
            duration_ms=180_000,
            now=NOW,
            **options,
        )
        after = compile_generation_projection(
            project=translated_project,
            run=translated_project.runs[0],
            adapter=adapter,
            duration_ms=180_000,
            now=NOW,
            **options,
        )
        assert before.projection.payload_sha256 == after.projection.payload_sha256
        assert before.projection.payload == after.projection.payload
        serialized = json.dumps(after.projection.payload, ensure_ascii=False)
        assert "晨光落在那把空椅子上" not in serialized
        assert "在你放手很久以后" not in serialized
