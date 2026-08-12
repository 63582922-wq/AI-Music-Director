from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from app.backend.music_director.director import HeuristicMusicEngine
from app.backend.music_director.generation import compile_generation_preflight
from app.backend.music_director.minimax_generation import compile_minimax_generation_preflight
from app.backend.music_director.models import CreateProjectRequest, LyricSection, SongPlan


FIXTURES = Path(__file__).parent / "fixtures" / "agent_structured_failures.json"


def _vocal_request() -> CreateProjectRequest:
    return CreateProjectRequest(
        title="段落合同",
        inspiration="一首从疏离走向可辨认连接的原创歌曲",
        creation_mode="vocal_song",
        intent="完整歌曲",
        vocals="vocal",
        lyrics_language="中文",
        target_duration_seconds=90,
    )


def test_empty_vocal_fixture_is_rejected_but_explicit_instrumental_intro_is_valid() -> None:
    fixture = json.loads(FIXTURES.read_text(encoding="utf-8"))["empty_lyric_section"]

    with pytest.raises(ValidationError) as caught:
        LyricSection.model_validate(fixture)
    assert "at least one non-empty lyric line" in str(caught.value)

    repaired = LyricSection.model_validate({**fixture, "section_type": "instrumental"})
    assert repaired.role == "intro"
    assert repaired.section_type == "instrumental"
    assert repaired.lyrics == []


def test_eleven_and_minimax_project_the_same_vocal_only_lyric_contract() -> None:
    request = _vocal_request()
    run = HeuristicMusicEngine().direct(
        "00000000-0000-0000-0000-000000000201",
        request,
    )
    package = run.outputs.generation_package
    original = run.outputs.song_plan
    assert package is not None and original is not None

    payload = original.model_dump(mode="json")
    payload["structure"].insert(0, "Intro")
    payload["sections"].insert(
        0,
        {
            "name": "Intro",
            "role": "intro",
            "section_type": "instrumental",
            "purpose": "用纯器乐建立空间",
            "lyrics": [],
            "vocal_delivery": "无主唱",
        },
    )
    song = SongPlan.model_validate(payload)

    eleven = compile_generation_preflight(
        generation_package=package,
        song_plan=song,
        duration_ms=90_000,
        max_cost_usd="0.30",
        music_dna=run.outputs.music_dna,
        vocal_design=run.outputs.vocal_design,
        arrangement=run.outputs.arrangement,
    )
    minimax = compile_minimax_generation_preflight(
        generation_package=package,
        song_plan=song,
        target_duration_ms=90_000,
        vocal_design=run.outputs.vocal_design,
    )

    vocal_lines = [
        line
        for section in song.sections
        if section.section_type == "vocal"
        for line in section.lyrics
    ]
    eleven_text = "\n".join(
        chunk["text"] for chunk in eleven.payload["composition_plan"]["chunks"]
    )
    minimax_text = minimax.payload["lyrics"]
    assert all(line in eleven_text for line in vocal_lines)
    assert all(line in minimax_text for line in vocal_lines)
    assert "[Intro]" not in minimax_text
