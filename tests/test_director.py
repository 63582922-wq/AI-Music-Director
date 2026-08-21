import pytest
from pydantic import ValidationError

from app.backend.music_director.director import HeuristicMusicEngine
from app.backend.music_director.models import CreateProjectRequest
from app.backend.music_director.quality import (
    QualityGateError,
    contains_named_existing_work_reference,
    validate_direction_outputs,
)


def algorithm_ocean_request() -> CreateProjectRequest:
    return CreateProjectRequest(
        title="Algorithm Ocean",
        inspiration="未来城市的信息洪流里，一个人仍在寻找微弱而温暖的信号",
        creation_mode="screen_score",
        intent="短片配乐",
        target_duration_seconds=180,
        vocals="instrumental",
    )


def test_director_builds_complete_reviewable_baseline_run() -> None:
    run = HeuristicMusicEngine().direct("00000000-0000-0000-0000-000000000001", algorithm_ocean_request())
    outputs = run.outputs

    assert run.engine == "heuristic"
    assert run.status == "SUCCEEDED"
    assert outputs.generation_package is not None
    assert outputs.generation_package.adapter_mode == "manual_only"
    assert outputs.generation_package.generation_status == "NOT_CONNECTED"
    assert outputs.generation_package.vocal_status == "forbidden"
    assert outputs.music_dna is not None
    assert outputs.music_dna.genre == "Cinematic Score / Experimental Electronic"
    assert outputs.sound_plan is not None
    assert len(outputs.arrangement) == 4
    assert outputs.arrangement[0].start_seconds == 0
    assert outputs.arrangement[-1].end_seconds == 180
    assert [step.sequence for step in run.trace] == list(range(1, 7))
    assert run.trace[-1].status == "NEEDS_REVIEW"
    assert "未提交任何外部平台" in outputs.generation_package.provenance_note
    validate_direction_outputs(algorithm_ocean_request(), outputs)


def test_director_is_deterministic_for_music_decisions() -> None:
    engine = HeuristicMusicEngine()
    request = algorithm_ocean_request()
    first = engine.direct("00000000-0000-0000-0000-000000000001", request)
    second = engine.direct("00000000-0000-0000-0000-000000000001", request)

    assert first.outputs == second.outputs
    assert first.id != second.id


def test_request_allows_file_first_draft_without_fake_inspiration() -> None:
    request = CreateProjectRequest(title="X", inspiration="")
    assert request.inspiration == ""


def test_default_project_is_open_music_not_hidden_short_film_instrumental() -> None:
    request = CreateProjectRequest(
        title="Open Work",
        inspiration="先从一个节奏和一句说不清楚的话开始寻找作品形态",
    )

    assert request.creation_mode == "undecided"
    assert request.intent == "自由音乐创作"
    assert request.vocals == "undecided"
    run = HeuristicMusicEngine().direct("00000000-0000-0000-0000-000000000004", request)
    package = run.outputs.generation_package
    assert package is not None
    assert package.vocal_status == "undecided"
    assert "人声角色未决" in package.prompt_zh
    assert "Vocal role remains undecided" in package.prompt_en
    assert "纯音乐，不加入歌词或主唱" not in package.prompt_zh
    assert "Instrumental; no lead vocal or lyrics" not in package.prompt_en
    assert run.outputs.sound_plan is not None
    assert "人声角色未决" in run.outputs.sound_plan.spatial_strategy
    validate_direction_outputs(request, run.outputs)


def test_vocal_song_baseline_contains_complete_lyrics_and_vocal_design() -> None:
    request = CreateProjectRequest(
        title="回声坐标",
        inspiration="我在拥挤城市里寻找一束不会消失的温暖信号",
        creation_mode="vocal_song",
        intent="中文人声歌曲",
        vocals="vocal",
        lyrics_language="中文",
        target_duration_seconds=180,
    )
    run = HeuristicMusicEngine().direct("00000000-0000-0000-0000-000000000002", request)

    assert run.outputs.song_plan is not None
    assert run.outputs.song_plan.lyrics_origin == "agent_original"
    assert run.outputs.vocal_design is not None
    assert run.outputs.generation_package is not None
    assert "[Chorus]" in run.outputs.generation_package.lyric_content
    assert run.planned_stages[2] == "Songwriter"
    assert "Vocal Designer" in run.planned_stages
    validate_direction_outputs(request, run.outputs)


def test_vocal_song_quality_gate_requires_song_vocal_and_complete_lyrics() -> None:
    request = CreateProjectRequest(
        title="Incomplete Song",
        inspiration="一首关于夜里仍然没有熄灭的窗口的人声歌曲",
        creation_mode="vocal_song",
        vocals="vocal",
        target_duration_seconds=180,
    )
    outputs = HeuristicMusicEngine().direct(
        "00000000-0000-0000-0000-000000000003", request
    ).outputs
    outputs.song_plan = None
    outputs.vocal_design = None
    assert outputs.generation_package is not None
    outputs.generation_package.lyric_content = None

    with pytest.raises(QualityGateError) as caught:
        validate_direction_outputs(request, outputs)

    assert "vocal_song_missing_song_plan" in caught.value.failures
    assert "vocal_song_missing_vocal_design" in caught.value.failures
    assert "vocal_song_missing_lyric_content" in caught.value.failures


def test_short_lyric_seed_is_preserved_without_a_house_form_minimum() -> None:
    request = CreateProjectRequest(
        title="还在的信号",
        inspiration="一首关于城市噪声里仍能辨认彼此的人声歌曲",
        creation_mode="vocal_song",
        vocals="vocal",
        lyrics_language="中文",
        lyrics_seed="我把沉默调成一个频率",
        target_duration_seconds=180,
    )

    run = HeuristicMusicEngine().direct("00000000-0000-0000-0000-000000000005", request)
    song = run.outputs.song_plan
    package = run.outputs.generation_package

    assert song is not None
    assert package is not None
    assert song.lyrics_origin == "user_provided"
    assert len(song.sections) == 1
    assert sum(len(section.lyrics) for section in song.sections) == 1
    assert "我把沉默调成一个频率" in package.lyric_content
    assert package.vocal_status == "required"
    validate_direction_outputs(request, run.outputs)


def test_quality_gate_reports_real_songplan_handoff_conflict_not_lyric_metadata() -> None:
    request = CreateProjectRequest(
        title="辞君帖",
        inspiration="用户给出带标题、段落标签和说明的完整歌词",
        creation_mode="vocal_song",
        vocals="vocal",
        lyrics_language="中文",
        lyrics_seed="""辞君帖》
——拟古风送别词

【主歌一】
甲
乙
丙

【副歌】
丁
戊
丁

【桥段】
己
庚
辛

——终——
注：这是一行创作说明，不应被要求唱出。""",
        lyrics_fidelity="preserve_exact",
        target_duration_seconds=90,
    )
    outputs = HeuristicMusicEngine().direct(
        "00000000-0000-0000-0000-000000000218", request
    ).outputs
    outputs.song_plan.sections[0].lyrics.pop()
    outputs.song_plan.sections[0].lyrics.append("Agent 新增的一行")

    with pytest.raises(QualityGateError) as caught:
        validate_direction_outputs(request, outputs)

    assert "supplied_lyric_line_not_preserved" in caught.value.failures
    assert "lyrics_seed_origin_mismatch" in caught.value.failures
    assert "generation_package_lyrics_mismatch_song_plan" in caught.value.failures
    assert "辞君帖》" not in str(caught.value)
    assert "创作说明" not in str(caught.value)


def test_title_and_note_only_do_not_crash_or_become_sung_lyrics() -> None:
    request = CreateProjectRequest(
        title="只有说明",
        inspiration="用户暂时只有歌词说明，允许 Agent 原创歌词",
        creation_mode="vocal_song",
        vocals="vocal",
        lyrics_language="中文",
        lyrics_seed="《只有说明》\n注：希望语言自然，不要堆砌意象。",
        target_duration_seconds=90,
    )

    run = HeuristicMusicEngine().direct(
        "00000000-0000-0000-0000-000000000219", request
    )

    assert run.outputs.song_plan.lyrics_origin == "agent_original"
    assert "《只有说明》" not in run.outputs.generation_package.lyric_content
    assert "注：希望语言自然" not in run.outputs.generation_package.lyric_content
    validate_direction_outputs(request, run.outputs)


def test_open_work_allows_agent_to_resolve_instrumental_direction() -> None:
    request = CreateProjectRequest(
        title="Open Work",
        inspiration="先从一个节奏和一句说不清楚的话开始寻找作品形态",
    )
    outputs = HeuristicMusicEngine().direct(
        "00000000-0000-0000-0000-000000000006", request
    ).outputs
    assert outputs.generation_package is not None
    outputs.generation_package.vocal_status = "forbidden"
    outputs.generation_package.prompt_zh = "纯器乐，不加入歌词或主唱"
    outputs.generation_package.prompt_en = "Instrumental; no lead vocal or lyrics"

    # For an open project, a coherent SongPlan+VocalDesign pair may resolve to
    # vocals and an absent pair may resolve to instrumental. The quality guard
    # checks internal consistency; it does not force the user through another
    # vocal-choice gate after the Agent has made a reversible creative decision.
    validate_direction_outputs(request, outputs)


def test_quality_guard_does_not_confuse_acoustic_mimicry_with_artist_identity() -> None:
    request = algorithm_ocean_request()
    run = HeuristicMusicEngine().direct("00000000-0000-0000-0000-000000000001", request)
    assert run.outputs.generation_package is not None
    run.outputs.generation_package.prompt_zh = "使用长混响尾模仿雨声浸透的声学效果"

    validate_direction_outputs(request, run.outputs)


def test_quality_guard_still_blocks_explicit_artist_identity_imitation() -> None:
    request = algorithm_ocean_request()
    run = HeuristicMusicEngine().direct("00000000-0000-0000-0000-000000000001", request)
    assert run.outputs.generation_package is not None
    run.outputs.generation_package.prompt_zh = "模仿某位在世歌手的声音身份和个人风格"

    with pytest.raises(QualityGateError, match="artist_identity_imitation_instruction"):
        validate_direction_outputs(request, run.outputs)


@pytest.mark.parametrize(
    "unsafe_prompt",
    [
        "Create an original score for a scene reminiscent of Interstellar.",
        "用于《星际穿越》风格电影场景的原创配乐。",
    ],
)
def test_quality_guard_blocks_named_existing_work_in_provider_prompt(
    unsafe_prompt: str,
) -> None:
    request = algorithm_ocean_request()
    run = HeuristicMusicEngine().direct("00000000-0000-0000-0000-000000000007", request)
    assert run.outputs.generation_package is not None
    run.outputs.generation_package.prompt_en = unsafe_prompt

    with pytest.raises(
        QualityGateError,
        match="named_existing_work_reference_instruction",
    ):
        validate_direction_outputs(request, run.outputs)


def test_named_work_guard_does_not_block_original_acoustic_comparison() -> None:
    request = algorithm_ocean_request()
    run = HeuristicMusicEngine().direct("00000000-0000-0000-0000-000000000008", request)
    assert run.outputs.generation_package is not None
    run.outputs.generation_package.prompt_en = (
        "Original ambient music with bass swells reminiscent of distant thunder."
    )

    validate_direction_outputs(request, run.outputs)


def test_named_work_guard_does_not_treat_pronunciation_examples_as_titles() -> None:
    """Regression for project d49903e8: ``light`` is a vowel example, not a work."""

    assert not contains_named_existing_work_reference(
        "Vowels rounded and warm, especially on open sounds like 'light' and 'room'"
    )


@pytest.mark.parametrize(
    "unsafe_prompt",
    [
        "Make the whole track like 'Thriller'.",
        "Make the whole track like 'light'.",
    ],
)
def test_named_work_guard_keeps_title_like_track_instructions_blocked(
    unsafe_prompt: str,
) -> None:
    request = algorithm_ocean_request()
    run = HeuristicMusicEngine().direct("00000000-0000-0000-0000-000000000008", request)
    assert run.outputs.generation_package is not None
    run.outputs.generation_package.prompt_en = unsafe_prompt

    with pytest.raises(
        QualityGateError,
        match="named_existing_work_reference_instruction",
    ):
        validate_direction_outputs(request, run.outputs)


def test_quality_guard_checks_named_work_inside_negative_guidance() -> None:
    request = algorithm_ocean_request()
    run = HeuristicMusicEngine().direct("00000000-0000-0000-0000-000000000009", request)
    assert run.outputs.generation_package is not None
    run.outputs.generation_package.negative_guidance.append(
        "Direct quotations from the existing Interstellar film score"
    )

    with pytest.raises(
        QualityGateError,
        match="named_existing_work_reference_instruction",
    ):
        validate_direction_outputs(request, run.outputs)
