from __future__ import annotations

import pytest

from app.backend.music_director.agent_engine import OpenAIAgentEngine
from app.backend.music_director.director import HeuristicMusicEngine
from app.backend.music_director.models import CreateProjectRequest, SongPlan
from app.backend.music_director.quality import QualityGateError, validate_direction_outputs


def _vocal_request(*, title: str, inspiration: str, intent: str) -> CreateProjectRequest:
    return CreateProjectRequest(
        title=title,
        inspiration=inspiration,
        creation_mode="vocal_song",
        intent=intent,
        vocals="vocal",
        lyrics_language="中文",
        target_duration_seconds=180,
    )


def _direct_run():
    request = _vocal_request(
        title="一句就懂",
        inspiration="为一个年轻品牌写一首让现场所有人第一次就能跟唱的主题歌曲",
        intent="品牌宣传和活动合唱",
    )
    return request, HeuristicMusicEngine().direct("strategy-direct", request)


def _sync_generation_package_lyrics(run) -> None:
    song = run.outputs.song_plan
    package = run.outputs.generation_package
    assert song is not None
    assert package is not None
    lyric_content = "\n\n".join(
        f"[{section.name}]\n" + "\n".join(section.lyrics)
        for section in song.sections
        if section.section_type == "vocal"
    )
    run.outputs.generation_package = package.model_copy(
        update={"lyric_content": lyric_content}
    )


def test_heuristic_chooses_expression_from_song_function_and_explains_it() -> None:
    request, run = _direct_run()
    song = run.outputs.song_plan

    assert song is not None
    assert song.lyric_expression_strategy is not None
    strategy = song.lyric_expression_strategy
    assert strategy.mode == "direct"
    assert strategy.directness > strategy.imagery_density
    assert all(
        0 <= value <= 1
        for value in (
            strategy.directness,
            strategy.imagery_density,
            strategy.colloquiality,
            strategy.rhyme_priority,
        )
    )
    assert any("MusicDNA=" in reason and "BPM" in reason for reason in strategy.rationale)
    assert any("意图=" in reason for reason in strategy.rationale)
    assert any("段落为" in reason for reason in strategy.rationale)
    assert any("听众功能" in reason for reason in strategy.rationale)
    validate_direction_outputs(request, run.outputs)


@pytest.mark.parametrize(
    ("inspiration", "intent", "expected_mode"),
    [
        ("把梦境写成有留白的诗性意象，让听众自己补全含义", "诗意抒情歌曲", "poetic"),
        ("像朋友坐在对面聊天一样，把一次告白唱成自然口语", "口语化对话歌曲", "conversational"),
        ("讲述一个人离开故乡又在多年后回来的完整故事", "人物叙事民谣", "narrative"),
        ("写一首关系主题的流行歌，第一次能听懂，重听也有细节", "完整流行歌曲", "hybrid"),
    ],
)
def test_heuristic_supports_distinct_expression_modes(
    inspiration: str,
    intent: str,
    expected_mode: str,
) -> None:
    request = _vocal_request(title=expected_mode, inspiration=inspiration, intent=intent)
    song = HeuristicMusicEngine().direct(f"strategy-{expected_mode}", request).outputs.song_plan

    assert song is not None
    assert song.lyric_expression_strategy is not None
    assert song.lyric_expression_strategy.mode == expected_mode


def test_songwriter_instruction_requires_strategy_before_lyrics() -> None:
    instructions = OpenAIAgentEngine._songwriter_instructions("中文")

    for required in (
        "MusicDNA.genre",
        "BPM",
        "emotional conflict",
        "listening/audience function",
        "narrative distance",
        "rationale before drafting",
        "poetic writing is not inherently better",
    ):
        assert required in instructions


def test_old_song_plan_payload_without_strategy_remains_readable() -> None:
    _, run = _direct_run()
    assert run.outputs.song_plan is not None
    old_payload = run.outputs.song_plan.model_dump(exclude={"lyric_expression_strategy"})

    restored = SongPlan.model_validate(old_payload)

    assert restored.lyric_expression_strategy is None


def test_expression_strategy_is_review_guidance_not_a_creative_admission_gate() -> None:
    request, run = _direct_run()
    assert run.outputs.song_plan is not None
    run.outputs.song_plan.lyric_expression_strategy = None

    validate_direction_outputs(request, run.outputs)
    assert run.outputs.critique is not None
    assert any("歌词" in risk and "试唱" in risk for risk in run.outputs.critique.risks)
    assert any("逐句审阅歌词" in action for action in run.outputs.critique.next_actions)

    _, second_run = _direct_run()
    assert second_run.outputs.song_plan is not None
    assert second_run.outputs.song_plan.lyric_expression_strategy is not None
    second_run.outputs.song_plan.lyric_expression_strategy.rationale = []

    validate_direction_outputs(request, second_run.outputs)


@pytest.mark.parametrize(
    "candidate_lines",
    [
        [
            "这是一句为了证明歌词很复杂而塞进太多信息导致歌手无法自然换气也无法准确表达重音的超长句子"
        ]
        * 4,
        ["爱与希望", "梦想和未来", "勇敢与自由", "光芒和奇迹"],
    ],
)
def test_non_exact_aesthetic_risks_remain_review_advice_not_hard_gates(
    candidate_lines: list[str],
) -> None:
    request, run = _direct_run()
    song = run.outputs.song_plan
    assert song is not None
    for section in song.sections:
        if section.section_type == "vocal":
            section.lyrics = candidate_lines.copy()
    _sync_generation_package_lyrics(run)

    # Density and abstractness are subjective songwriting evidence.  The
    # deterministic gate only verifies that the provider handoff still agrees
    # with the Song Plan; the Critic keeps the sing-through review visible.
    validate_direction_outputs(request, run.outputs)
    assert request.lyrics_fidelity == "preserve_meaning"
    assert run.outputs.critique is not None
    assert any("逐句审阅歌词" in action for action in run.outputs.critique.next_actions)


def test_exact_fidelity_keeps_occurrence_aware_line_preservation_as_a_hard_gate() -> None:
    exact_lyrics = """【主歌】
甲在清晨留下旧信
乙把回声收进行囊
乙把回声收进行囊

【副歌】
丙说远方仍有微光"""
    request = _vocal_request(
        title="逐字保留",
        inspiration="用户已经完成歌词，只做编曲与演唱设计",
        intent="完整原创歌曲",
    ).model_copy(
        update={
            "lyrics_seed": exact_lyrics,
            "lyrics_fidelity": "preserve_exact",
        }
    )
    run = HeuristicMusicEngine().direct("strategy-exact", request)
    validate_direction_outputs(request, run.outputs)
    song = run.outputs.song_plan
    assert song is not None
    repeated_line = "乙把回声收进行囊"
    assert sum(
        line == repeated_line
        for section in song.sections
        for line in section.lyrics
    ) == 2

    for section in song.sections:
        if repeated_line in section.lyrics:
            section.lyrics.remove(repeated_line)
            break
    _sync_generation_package_lyrics(run)

    with pytest.raises(QualityGateError) as missing_occurrence:
        validate_direction_outputs(request, run.outputs)
    assert missing_occurrence.value.failures == [
        "supplied_lyric_line_not_preserved"
    ]
