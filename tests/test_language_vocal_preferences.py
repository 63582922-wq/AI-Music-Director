"""User-selected lyric-language and vocal-target contracts.

All tests compile local projections only.  They do not read credentials, start
provider tasks, create files, or use the network.
"""

from __future__ import annotations

from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from app.backend.music_director.director import HeuristicMusicEngine
from app.backend.music_director.generation_projection import compile_generation_projection
from app.backend.music_director.models import CreateProjectRequest, CreativeProject
from app.backend.music_director.work_order import build_task_graph, build_work_order


NOW = datetime(2026, 8, 13, tzinfo=timezone.utc)


def _request(**updates: object) -> CreateProjectRequest:
    values: dict[str, object] = {
        "title": "夜班之后",
        "inspiration": "下班后穿过仍亮着灯的便利店，不把遗憾写成夸张的爱情宣言。",
        "creation_mode": "vocal_song",
        "intent": "克制、具体的都市人声作品",
        "target_duration_seconds": 90,
        "vocals": "vocal",
        "lyrics_language": "中英文",
        "vocal_preference": "female_lead",
    }
    values.update(updates)
    return CreateProjectRequest(**values)


def _project_and_run(request: CreateProjectRequest) -> tuple[CreativeProject, object]:
    run = HeuristicMusicEngine().direct("project-language-vocal", request, run_id="run-language-vocal", source_revision=1)
    project = CreativeProject(
        id="project-language-vocal",
        revision=1,
        created_at=NOW,
        updated_at=NOW,
        source=request,
        runs=[run],
        selected_run_id=run.id,
    )
    return project, run


def test_selected_language_and_vocal_target_are_frozen_into_work_order_and_baseline() -> None:
    request = _request()
    order = build_work_order(
        request,
        [],
        source_revision=1,
        engine="heuristic",
        model="deterministic-baseline",
        task_graph=build_task_graph(request, []),
        created_at=NOW,
    )
    constraints = {item.id: item.statement for item in order.hard_constraints}
    assert "中英文" in constraints["lyrics-language"]
    assert "女声主唱" in constraints["vocal-preference"]

    _project, run = _project_and_run(request)
    assert run.outputs.song_plan is not None
    assert run.outputs.song_plan.language == "中英文"
    all_lyrics = "\n".join(
        line for section in run.outputs.song_plan.sections for line in section.lyrics
    )
    assert any("\u4e00" <= char <= "\u9fff" for char in all_lyrics)
    assert any(char.isascii() and char.isalpha() for char in all_lyrics)
    assert run.outputs.vocal_design is not None
    assert "女" in run.outputs.vocal_design.voice_role


@pytest.mark.parametrize("adapter", ["eleven_music", "minimax_music", "mureka_music", "sunoapi_org"])
def test_vocal_capable_provider_previews_keep_language_and_record_voice_target_boundary(adapter: str) -> None:
    project, run = _project_and_run(_request())
    preview = compile_generation_projection(
        project=project,
        run=run,
        adapter=adapter,  # type: ignore[arg-type]
        duration_ms=90_000,
        max_cost_usd="0.30" if adapter == "eleven_music" else None,
        now=NOW,
    )
    coverage = {item.intent_path: item for item in preview.projection.intent_coverage}
    language = coverage["requirements[lyrics-language]"]
    voice = coverage["requirements[vocal-preference]"]
    assert language.status in {"COMPILED", "DIRECT"}
    assert voice.status == "APPROXIMATE"
    assert voice.provider_paths
    assert preview.projection.external_requests == 0
    assert preview.projection.repository_writes == 0


def test_instrumental_route_rejects_a_gender_request_before_any_provider_projection() -> None:
    with pytest.raises(ValidationError, match="instrumental_music cannot request"):
        _request(
            creation_mode="instrumental_music",
            vocals="instrumental",
            vocal_preference="male_lead",
        )
