from __future__ import annotations

import asyncio
import hashlib
from datetime import datetime, timezone
from types import SimpleNamespace

from app.backend.music_director.deepseek_engine import DeepSeekAgentEngine
from app.backend.music_director.director import HeuristicMusicEngine
from app.backend.music_director.models import (
    CreateProjectRequest,
    CreativeSourceAsset,
    MusicDirectionDecision,
    StartRunRequest,
)
from app.backend.music_director.repository import JsonProjectRepository
from app.backend.music_director.service import MusicDirectorService
from app.backend.music_director.work_order import (
    build_agent_budget,
    build_task_graph,
    build_work_order,
    planned_stage_names,
    work_order_sha256,
)


def _vocal_request() -> CreateProjectRequest:
    return CreateProjectRequest(
        title="不是模板歌",
        inspiration="把一次迟到的道别写成能被记住、但不强行煽情的完整歌曲",
        creation_mode="vocal_song",
        intent="纪念与告别",
        keywords=["克制", "余韵"],
        target_duration_seconds=180,
        vocals="vocal",
        lyrics_language="中文",
        lyrics_seed="你不必回头\n我会把灯留在这里",
        vocal_direction="近距离、自然咬字，不喊唱",
        reference_notes="可以挑战常规大副歌，不要照搬任何现有作品",
    )


def _instrumental_request() -> CreateProjectRequest:
    return CreateProjectRequest(
        title="可循环的城市呼吸",
        inspiration="夜间城市系统在低负荷下持续运转",
        creation_mode="game_score",
        intent="游戏安全区循环音乐",
        target_duration_seconds=120,
        vocals="instrumental",
    )


def _text_asset(project_id: str) -> CreativeSourceAsset:
    content = "文章强调等待并不等于停滞，而是一种有方向的留白。"
    digest = hashlib.sha256(content.encode("utf-8")).hexdigest()
    return CreativeSourceAsset(
        id="source-article-1",
        project_id=project_id,
        revision_added=1,
        filename="创作文章.txt",
        relative_path="sources/创作文章.txt",
        sha256=digest,
        media_type="text/plain",
        kind="article",
        creative_use="meaning",
        fidelity="preserve_meaning",
        user_note="保留等待的内核，但音乐形式可以自由",
        size_bytes=len(content.encode("utf-8")),
        analysis_status="READY_TEXT",
        analysis_boundary="Deterministic UTF-8 text extraction; no audio or image semantics.",
        extraction_method="utf8-text-v1",
        extracted_text=content,
        extracted_text_sha256=digest,
        created_at=datetime.now(timezone.utc),
    )


def test_task_graph_explains_selected_and_skipped_roles_with_exact_budget() -> None:
    vocal_graph = build_task_graph(_vocal_request())
    instrumental_graph = build_task_graph(_instrumental_request())

    assert planned_stage_names(vocal_graph) == [
        "Creative Analyst",
        "Music Director",
        "Songwriter",
        "Composer",
        "Vocal Designer",
        "Sound Designer",
        "Prompt Engineer",
        "Critic",
    ]
    assert len(planned_stage_names(instrumental_graph)) == 6
    skipped = {node.key: node for node in instrumental_graph if not node.selected}
    assert skipped["songwriter"].skip_reason
    assert skipped["vocal_designer"].skip_reason
    assert skipped["source_evidence_assembler"].skip_reason

    vocal_budget = build_agent_budget(vocal_graph, engine="deepseek", vocal=True)
    instrumental_budget = build_agent_budget(
        instrumental_graph, engine="deepseek", vocal=False
    )
    assert (vocal_budget.planned_agent_requests, vocal_budget.max_agent_requests) == (8, 9)
    assert (
        instrumental_budget.planned_agent_requests,
        instrumental_budget.max_agent_requests,
    ) == (6, 7)


def test_work_order_separates_hard_soft_open_evidence_and_work_specific_rubric() -> None:
    request = _vocal_request()
    asset = _text_asset("project-1")
    graph = build_task_graph(request, [asset])
    order = build_work_order(
        request,
        [asset],
        source_revision=3,
        engine="deepseek",
        model="deepseek-v4-flash",
        task_graph=graph,
        created_at=datetime(2026, 8, 1, tzinfo=timezone.utc),
    )

    hard_ids = {item.id for item in order.hard_constraints}
    preference_ids = {item.id for item in order.soft_preferences}
    criterion_ids = {item.id for item in order.acceptance_rubric.criteria}
    assert {"duration-delivery", "vocal-decision"} <= hard_ids
    assert "supplied-lyrics" not in hard_ids
    assert {
        "reference-notes",
        "vocal-direction",
        "supplied-lyrics-meaning",
    } <= preference_ids
    assert all(item.challengeable for item in order.soft_preferences)
    assert "曲式与各段落比例" in order.open_creative_variables
    assert "lyrics-completeness" in criterion_ids
    assert "lyrics-meaning-preservation" in criterion_ids
    assert "vocal-singability" in criterion_ids
    assert any(item.confidence == "direct_observation" for item in order.evidence)
    assert any(item.source_sha256 == asset.sha256 for item in order.evidence)
    assert order.provider_boundary.music_generation_authorized is False
    assert order.budget_boundary.max_agent_requests == 9
    assert len(work_order_sha256(order)) == 64


def test_queued_run_freezes_work_order_hash_graph_and_visible_budget(tmp_path) -> None:
    async def unused_runner(agent, prompt):
        raise AssertionError("queue test must not execute the model")

    service = MusicDirectorService(
        JsonProjectRepository(tmp_path / "projects"),
        deepseek_engine=DeepSeekAgentEngine(runner=unused_runner),
    )
    project = service.create_project(_instrumental_request())
    queued = service.create_run(
        project.id,
        StartRunRequest(engine="deepseek", max_total_tokens=90_000),
    )

    assert queued.work_order is not None
    assert queued.work_order_sha256 == work_order_sha256(queued.work_order)
    assert queued.budget_policy == queued.work_order.budget_boundary
    # New Runs use the compact three-capability graph. The final evaluation is
    # advisory, but remains visible in the frozen plan and may use spare budget.
    assert queued.budget_policy.planned_agent_requests == 3
    assert queued.budget_policy.max_agent_requests == 18
    assert queued.budget_policy.max_total_tokens == 90_000
    assert queued.planned_stages == planned_stage_names(queued.task_graph)
    assert all(node.reason for node in queued.task_graph)


def test_ordinary_run_stops_before_submission_when_core_tail_cannot_fit_budget(tmp_path) -> None:
    request = _instrumental_request()
    outputs = HeuristicMusicEngine().direct("baseline", request).outputs

    async def runner(agent, prompt):
        values = {
            "Creative Analyst": outputs.creative_brief,
            "Music Director": MusicDirectionDecision(
                emotion_profile=outputs.emotion_profile,
                music_dna=outputs.music_dna,
            ),
        }
        return SimpleNamespace(
            final_output=values[agent.name],
            context_wrapper=SimpleNamespace(
                usage=SimpleNamespace(requests=1, input_tokens=600, output_tokens=100)
            ),
        )

    service = MusicDirectorService(
        JsonProjectRepository(tmp_path / "projects"),
        deepseek_engine=DeepSeekAgentEngine(runner=runner),
    )
    project = service.create_project(request)
    queued = service.create_run(
        project.id,
        StartRunRequest(engine="deepseek", max_total_tokens=1000),
    )
    failed = asyncio.run(service.execute_run(project.id, queued.id))

    assert failed.status == "FAILED"
    assert failed.usage.requests == 0
    assert failed.usage.total_tokens == 0
    assert failed.stage_attempts == []
    assert failed.error is not None
    assert failed.error.code == "AGENT_TOKEN_BUDGET_INSUFFICIENT"
    assert failed.error.budget_forecast is not None
    assert failed.error.budget_forecast.required_tail_requests == 1
