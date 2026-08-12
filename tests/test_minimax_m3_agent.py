from __future__ import annotations

import asyncio
import io
import json
from pathlib import Path
from types import SimpleNamespace

import httpx
from PIL import Image

from app.backend.music_director.agent_engine import ProviderStageError
from app.backend.music_director.creative_agent_engine import CreativeAgentEngine
from app.backend.music_director.deepseek_engine import DeepSeekAgentEngine
from app.backend.music_director.director import HeuristicMusicEngine
from app.backend.music_director.minimax_m3_engine import (
    MiniMaxM3AgentEngine,
    compile_minimax_m3_stage_request,
)
from app.backend.music_director.models import (
    AnalyzeCreativeSourceRequest,
    ArrangementPlan,
    CreativeStance,
    CreateProjectRequest,
    MusicCompilation,
    MusicDirectionDecision,
    StartRunRequest,
    UnderstandingAndDirection,
)
from app.backend.music_director.repository import JsonProjectRepository
from app.backend.music_director.service import MusicDirectorService


class _Credential:
    def __init__(self, value: str | None) -> None:
        self.value = value

    def get(self) -> str | None:
        return self.value


class _Result:
    def __init__(self, output: object) -> None:
        self.final_output = output
        self.context_wrapper = SimpleNamespace(
            usage=SimpleNamespace(requests=1, input_tokens=20, output_tokens=10)
        )


def _source() -> CreateProjectRequest:
    return CreateProjectRequest(
        title="主备模型验收",
        inspiration="冷色空间里有一条逐渐靠近的暖色信号。",
        creation_mode="instrumental_music",
        vocals="instrumental",
        target_duration_seconds=90,
    )


def _outputs(source: CreateProjectRequest) -> dict[str, object]:
    baseline = HeuristicMusicEngine().direct("fixture-project", source).outputs
    return {
        "Understanding & Direction": UnderstandingAndDirection(
            creative_brief=baseline.creative_brief,
            creative_stance=CreativeStance(
                mode="user_directed",
                observed_evidence=["用户项目描述：冷色空间与暖色信号。"],
                agent_proposal="Agent 提案：把远近信号写成克制的器乐张力。",
                must_preserve=["保留用户给出的冷暖对照。"],
                must_avoid=["不把抽象空间补写成人物关系或事件。"],
            ),
            music_direction=MusicDirectionDecision(
                emotion_profile=baseline.emotion_profile,
                music_dna=baseline.music_dna,
            ),
        ),
        "Music Compiler": MusicCompilation(
            song_plan=baseline.song_plan,
            arrangement=ArrangementPlan(sections=baseline.arrangement),
            vocal_design=baseline.vocal_design,
            sound_plan=baseline.sound_plan,
            generation_package=baseline.generation_package,
        ),
        "Evaluation & Revision": baseline.critique,
    }


def _png_bytes() -> bytes:
    output = io.BytesIO()
    Image.new("RGB", (32, 18), color=(28, 46, 72)).save(output, format="PNG")
    return output.getvalue()


def test_m3_stage_compiler_uses_official_anthropic_shape_without_secret() -> None:
    request = compile_minimax_m3_stage_request(
        name="Understanding & Direction",
        instructions="Return a coherent direction.",
        output_type=UnderstandingAndDirection,
        prompt="一束迟到的暖光",
        model="MiniMax-M3",
        base_url="https://api.minimaxi.com/anthropic",
    )

    assert request.provider == "minimax_m3"
    assert request.model == "MiniMax-M3"
    assert request.provider_payload["messages"] == [
        {"role": "user", "content": "一束迟到的暖光"}
    ]
    assert "creative_brief" in request.provider_payload["system"]
    assert request.provider_payload["stream"] is False
    assert "api-key" not in request.canonical_json.lower()


def test_m3_image_analysis_uses_multimodal_message_and_auditable_result() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        payload = json.loads(request.content)
        assert request.url.path == "/anthropic/v1/messages"
        assert request.headers["x-api-key"] == "minimax-m3-test-key"
        content = payload["messages"][0]["content"]
        assert content[0]["type"] == "image"
        assert content[0]["source"]["type"] == "base64"
        assert content[0]["source"]["media_type"] == "image/png"
        assert content[1]["type"] == "text"
        return httpx.Response(
            200,
            json={
                "id": "m3-image-request",
                "content": [
                    {
                        "type": "text",
                        "text": "可观察事实：深蓝色画面。\n音乐转译：低密度、缓慢展开。\n不确定性：无法判断地点。",
                    }
                ],
                "usage": {"input_tokens": 100, "output_tokens": 30},
                "stop_reason": "end_turn",
            },
        )

    engine = MiniMaxM3AgentEngine(
        credential_store=_Credential("minimax-m3-test-key"),  # type: ignore[arg-type]
        transport=httpx.MockTransport(handler),
    )
    result = asyncio.run(engine.analyze(image_bytes=_png_bytes(), media_type="image/png"))

    assert len(seen) == 1
    assert result.provider == "minimax_m3"
    assert result.capability_id == "minimax-m3-multimodal"
    assert result.endpoint == "/anthropic/v1/messages"
    assert result.trace_id == "m3-image-request"
    assert "低密度" in result.content


def test_service_persists_new_m3_image_evidence_and_keeps_checksum_lineage(
    tmp_path: Path,
) -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "id": "m3-source-ledger",
                "content": [
                    {
                        "type": "text",
                        "text": "可观察事实：蓝色空间。\n音乐转译：缓慢低密度。\n不确定性：无法确认地点。",
                    }
                ],
                "usage": {"input_tokens": 80, "output_tokens": 24},
                "stop_reason": "end_turn",
            },
        )

    engine = MiniMaxM3AgentEngine(
        credential_store=_Credential("minimax-m3-test-key"),  # type: ignore[arg-type]
        transport=httpx.MockTransport(handler),
    )
    service = MusicDirectorService(
        JsonProjectRepository(tmp_path / "projects"),
        minimax_m3_engine=engine,
    )
    project = service.create_project(
        CreateProjectRequest(title="图片来源", inspiration="", intent="从图片自由创作")
    )
    asset = service.add_source_asset(
        project.id,
        filename="source.png",
        content=_png_bytes(),
        media_type="image/png",
        creative_use="visual_world",
        fidelity="open_interpretation",
        user_note=None,
    )
    analyzed = asyncio.run(
        service.analyze_source_asset(
            project.id,
            asset.id,
            AnalyzeCreativeSourceRequest(expected_revision=2),
        )
    )

    assert analyzed.analysis_status == "READY_MULTIMODAL"
    assert analyzed.semantic_analysis is not None
    assert analyzed.semantic_analysis.provider == "minimax_m3"
    assert analyzed.semantic_analysis.source_sha256 == asset.sha256
    assert analyzed.semantic_analysis.content_sha256
    assert analyzed.semantic_analysis.trace_id == "m3-source-ledger"
    restored = service.get_project(project.id).source_assets[0]
    assert restored.semantic_analysis == analyzed.semantic_analysis


def test_creative_agent_fallback_is_stage_scoped_and_preserves_real_provider_receipts(
    tmp_path: Path,
) -> None:
    source = _source()
    values = _outputs(source)
    primary_calls: list[str] = []
    fallback_calls: list[str] = []

    async def primary_runner(agent: object, _prompt: str) -> object:
        name = getattr(agent, "name")
        primary_calls.append(name)
        if name == "Understanding & Direction":
            raise ProviderStageError(
                "primary temporarily unavailable",
                error_code="PROVIDER_HTTP_503",
                retryable=True,
            )
        return _Result(values[name])

    async def fallback_runner(agent: object, _prompt: str) -> _Result:
        name = getattr(agent, "name")
        fallback_calls.append(name)
        return _Result(values[name])

    primary = MiniMaxM3AgentEngine(runner=primary_runner)
    fallback = DeepSeekAgentEngine(runner=fallback_runner)
    routed = CreativeAgentEngine(primary=primary, fallback=fallback)
    service = MusicDirectorService(
        JsonProjectRepository(tmp_path / "projects"),
        deepseek_engine=fallback,
        minimax_m3_engine=primary,
        creative_agent_engine=routed,
    )
    project = service.create_project(source)
    queued = service.create_run(project.id, StartRunRequest(engine="creative_agent"))
    completed = asyncio.run(service.execute_run(project.id, queued.id))

    assert completed.status == "SUCCEEDED"
    assert completed.engine == "creative_agent"
    assert primary_calls == [
        "Understanding & Direction",
        "Music Compiler",
        "Evaluation & Revision",
    ]
    assert fallback_calls == ["Understanding & Direction"]
    assert completed.stage_attempts[0].provider == "minimax_m3"
    assert completed.stage_attempts[0].status == "FAILED"
    assert completed.stage_attempts[1].provider == "deepseek"
    assert completed.stage_attempts[1].attempt_kind == "PROVIDER_FALLBACK"
    assert [attempt.provider for attempt in completed.stage_attempts] == [
        "minimax_m3",
        "deepseek",
        "minimax_m3",
        "minimax_m3",
    ]


def test_creative_agent_uses_deepseek_directly_when_primary_is_not_configured(
    tmp_path: Path,
) -> None:
    source = _source()
    values = _outputs(source)
    calls: list[str] = []

    async def fallback_runner(agent: object, _prompt: str) -> _Result:
        name = getattr(agent, "name")
        calls.append(name)
        return _Result(values[name])

    primary = MiniMaxM3AgentEngine(
        credential_store=_Credential(None),  # type: ignore[arg-type]
    )
    fallback = DeepSeekAgentEngine(runner=fallback_runner)
    routed = CreativeAgentEngine(primary=primary, fallback=fallback)
    service = MusicDirectorService(
        JsonProjectRepository(tmp_path / "projects"),
        deepseek_engine=fallback,
        minimax_m3_engine=primary,
        creative_agent_engine=routed,
    )
    project = service.create_project(source)
    queued = service.create_run(project.id, StartRunRequest(engine="creative_agent"))
    completed = asyncio.run(service.execute_run(project.id, queued.id))

    assert completed.status == "SUCCEEDED"
    assert calls == [
        "Understanding & Direction",
        "Music Compiler",
        "Evaluation & Revision",
    ]
    assert {attempt.provider for attempt in completed.stage_attempts} == {"deepseek"}


def test_content_policy_rejection_does_not_switch_provider_to_evade_policy(
    tmp_path: Path,
) -> None:
    fallback_calls = 0

    async def primary_runner(_agent: object, _prompt: str) -> object:
        raise ProviderStageError(
            "content policy rejection",
            error_code="PROVIDER_RESPONSE_FILTERED",
        )

    async def fallback_runner(_agent: object, _prompt: str) -> object:
        nonlocal fallback_calls
        fallback_calls += 1
        raise AssertionError("content-policy errors must not be routed around")

    primary = MiniMaxM3AgentEngine(runner=primary_runner)
    fallback = DeepSeekAgentEngine(runner=fallback_runner)
    routed = CreativeAgentEngine(primary=primary, fallback=fallback)
    service = MusicDirectorService(
        JsonProjectRepository(tmp_path / "projects"),
        deepseek_engine=fallback,
        minimax_m3_engine=primary,
        creative_agent_engine=routed,
    )
    project = service.create_project(_source())
    queued = service.create_run(project.id, StartRunRequest(engine="creative_agent"))
    completed = asyncio.run(service.execute_run(project.id, queued.id))

    assert completed.status == "FAILED"
    assert fallback_calls == 0
    assert [attempt.provider for attempt in completed.stage_attempts] == ["minimax_m3"]
