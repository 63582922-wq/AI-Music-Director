from datetime import datetime, timezone

import pytest

from app.backend.music_director.director import HeuristicMusicEngine
from app.backend.music_director.generation import compile_generation_preflight_from_intent
from app.backend.music_director.generation_projection import (
    compile_input_brief,
    compile_music_generation_intent,
)
from app.backend.music_director.models import (
    CreateProjectRequest,
    CreativeProject,
    WorkOrderPreference,
)
from app.backend.music_director.style_cues import describe_style_cue, resolve_style_cue
from app.backend.music_director.work_order import (
    build_task_graph,
    build_work_order,
    work_order_sha256,
)


NOW = datetime(2026, 8, 16, 8, 0, tzinfo=timezone.utc)


def test_current_and_legacy_style_labels_become_music_mechanisms() -> None:
    assert resolve_style_cue("R&B").label == "都市 R&B"
    assert resolve_style_cue("都市 R&B").label == "都市 R&B"
    assert "切分鼓组" in describe_style_cue("都市 R&B")
    assert "不得把标签本身当作完成的音乐设计" in describe_style_cue("用户自定义线索")


def test_style_cues_reach_the_frozen_work_order_as_explicit_anchors() -> None:
    request = CreateProjectRequest(
        title="测试",
        inspiration="写一首关于下班回家的歌",
        creation_mode="vocal_song",
        target_duration_seconds=180,
        style_tags=["华语叙事流行", "都市 R&B"],
    )

    order = build_work_order(
        request,
        [],
        source_revision=1,
        engine="deepseek",
        model="deepseek-v4-flash",
        task_graph=build_task_graph(request),
    )
    style_anchors = [
        item for item in order.soft_preferences if item.id.startswith("style-tag-")
    ]
    statements = "\n".join(item.statement for item in style_anchors)

    assert "短句 Hook" in statements
    assert "切分鼓组" in statements
    assert "创作锚点" in statements
    assert "软偏好" not in statements
    assert all(item.challengeable is False for item in style_anchors)


@pytest.mark.parametrize(
    ("style_tag", "audible_marker"),
    [
        ("都市 R&B", "切分鼓组"),
        ("原声质感", "自然乐器"),
        ("渐进推进", "层次逐步加深"),
    ],
)
def test_style_anchor_is_a_mandatory_provider_requirement_not_an_approximation(
    style_tag: str,
    audible_marker: str,
) -> None:
    request = CreateProjectRequest(
        title="风格锚点测试",
        inspiration="同一段中性创作描述",
        creation_mode="instrumental_music",
        intent="创作一首原创器乐作品",
        vocals="instrumental",
        target_duration_seconds=60,
        style_tags=[style_tag],
    )
    run = HeuristicMusicEngine().direct(
        "style-anchor-project",
        request,
        run_id=f"style-anchor-run-{style_tag}",
    )
    project = CreativeProject(
        id="style-anchor-project",
        created_at=NOW,
        updated_at=NOW,
        source=request,
        runs=[run],
        selected_run_id=run.id,
    )

    intent = compile_music_generation_intent(
        compile_input_brief(project, run),
        run,
    )
    style_requirements = [
        item for item in intent.requirements if item.id.startswith("style-tag-")
    ]

    assert len(style_requirements) == 1
    requirement = style_requirements[0]
    assert requirement.enforcement_surface == "provider_creative"
    assert requirement.criticality == "MUST"
    assert requirement.approximation_allowed is True
    assert audible_marker in requirement.statement
    assert requirement.statement not in intent.allowed_approximations


def test_historical_style_anchor_and_system_policy_do_not_become_allowed_approximations() -> None:
    request = CreateProjectRequest(
        title="历史锚点兼容测试",
        inspiration="一段需要渐进展开的器乐作品",
        creation_mode="instrumental_music",
        intent="创作一首原创器乐作品",
        vocals="instrumental",
        target_duration_seconds=60,
        style_tags=["渐进推进"],
    )
    run = HeuristicMusicEngine().direct("historical-style-project", request)
    assert run.work_order is not None
    historical_preferences = [
        item.model_copy(update={"challengeable": True})
        if item.id.startswith("style-tag-")
        else item
        for item in run.work_order.soft_preferences
    ]
    system_statement = "系统推测的个人偏好可以被用户纠正。"
    historical_preferences.append(
        WorkOrderPreference(
            id="taste-system-policy",
            statement=system_statement,
            source="system_policy",
            challengeable=True,
        )
    )
    historical_order = run.work_order.model_copy(
        update={"soft_preferences": historical_preferences}
    )
    run = run.model_copy(
        update={
            "work_order": historical_order,
            "work_order_sha256": work_order_sha256(historical_order),
        }
    )
    project = CreativeProject(
        id="historical-style-project",
        created_at=NOW,
        updated_at=NOW,
        source=request,
        runs=[run],
        selected_run_id=run.id,
    )

    intent = compile_music_generation_intent(
        compile_input_brief(project, run),
        run,
    )

    assert any(item.id == "style-tag-1" for item in intent.requirements)
    assert not any("渐进推进" in item for item in intent.allowed_approximations)
    assert system_statement not in intent.allowed_approximations


@pytest.mark.parametrize(
    ("style_tag", "provider_marker"),
    [
        ("乐队摇滚", "band-driven rock"),
        ("独立民谣", "intimate indie folk"),
        ("都市 R&B", "intimate urban R&B"),
    ],
)
def test_eleven_compiles_catalogue_style_anchor_without_projection_loss(
    style_tag: str,
    provider_marker: str,
) -> None:
    request = CreateProjectRequest(
        title="Eleven 风格锚点测试",
        inspiration="同一段中性创作描述",
        creation_mode="instrumental_music",
        intent="创作一首原创器乐作品",
        vocals="instrumental",
        target_duration_seconds=60,
        style_tags=[style_tag],
    )
    run = HeuristicMusicEngine().direct("eleven-style-project", request)
    project = CreativeProject(
        id="eleven-style-project",
        created_at=NOW,
        updated_at=NOW,
        source=request,
        runs=[run],
        selected_run_id=run.id,
    )
    intent = compile_music_generation_intent(compile_input_brief(project, run), run)

    preflight = compile_generation_preflight_from_intent(
        intent=intent,
        duration_ms=60_000,
        max_cost_usd="0.20",
        now=NOW,
    )
    styles = " ".join(
        style
        for chunk in preflight.payload["composition_plan"]["chunks"]
        for style in chunk["positive_styles"]
    )

    assert provider_marker in styles


@pytest.mark.parametrize("style_tag", ["都市 R&B", "原声质感", "渐进推进"])
def test_heuristic_music_dna_changes_deterministically_with_style_anchor(
    style_tag: str,
) -> None:
    common = {
        "title": "确定性风格测试",
        "inspiration": "同一段中性创作描述",
        "creation_mode": "instrumental_music",
        "intent": "创作一首原创器乐作品",
        "vocals": "instrumental",
        "target_duration_seconds": 60,
    }
    baseline = HeuristicMusicEngine().direct(
        "style-difference-project",
        CreateProjectRequest(**common),
    ).outputs.music_dna
    selected = HeuristicMusicEngine().direct(
        "style-difference-project",
        CreateProjectRequest(**common, style_tags=[style_tag]),
    ).outputs.music_dna
    repeated = HeuristicMusicEngine().direct(
        "style-difference-project",
        CreateProjectRequest(**common, style_tags=[style_tag]),
    ).outputs.music_dna

    assert baseline is not None and selected is not None and repeated is not None
    assert selected == repeated
    assert selected.genre != baseline.genre
    assert selected.texture != baseline.texture
    assert selected.dynamic_arc != baseline.dynamic_arc
    assert style_tag in selected.genre
