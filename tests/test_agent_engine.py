from types import SimpleNamespace
import asyncio
import hashlib
from datetime import datetime, timezone
import json
from pathlib import Path

import pytest

from app.backend.music_director.agent_engine import (
    AgentStageError,
    OpenAIAgentEngine,
    ProviderStageError,
)
from app.backend.music_director.director import HeuristicMusicEngine
from app.backend.music_director.models import (
    ArrangementPlan,
    CreateProjectRequest,
    CreativeSourceAsset,
    CreativeSourceSemanticAnalysis,
    MusicDirectionDecision,
    RunUsage,
)


def request() -> CreateProjectRequest:
    return CreateProjectRequest(
        title="Mural Metro",
        inspiration="佛教壁画、巨大蛋壳空间和地铁在同一个地下文明中相遇",
        creation_mode="screen_score",
        intent="短片器乐配乐",
        target_duration_seconds=120,
        vocals="instrumental",
    )


def fake_outputs():
    run = HeuristicMusicEngine().direct("00000000-0000-0000-0000-000000000020", request())
    return run.outputs


class Result:
    def __init__(self, output):
        self.final_output = output
        self.context_wrapper = SimpleNamespace(
            usage=SimpleNamespace(requests=1, input_tokens=100, output_tokens=50)
        )


def test_openai_agent_engine_runs_structured_specialists_in_order() -> None:
    outputs = fake_outputs()
    calls: list[str] = []

    async def runner(agent, prompt):
        calls.append(agent.name)
        values = {
            "Creative Analyst": outputs.creative_brief,
            "Music Director": MusicDirectionDecision(
                emotion_profile=outputs.emotion_profile,
                music_dna=outputs.music_dna,
            ),
            "Composer": ArrangementPlan(sections=outputs.arrangement),
            "Sound Designer": outputs.sound_plan,
            "Prompt Engineer": outputs.generation_package,
            "Critic": outputs.critique,
        }
        return Result(values[agent.name])

    engine = OpenAIAgentEngine(model="test-model", runner=runner)
    run = asyncio.run(
        engine.direct(
            "00000000-0000-0000-0000-000000000020",
            request(),
            "00000000-0000-0000-0000-000000000021",
        )
    )

    assert calls == [
        "Creative Analyst",
        "Music Director",
        "Composer",
        "Sound Designer",
        "Prompt Engineer",
        "Critic",
    ]
    assert run.status == "SUCCEEDED"
    assert run.engine == "openai"
    assert run.model == "test-model"
    assert run.usage.requests == 6
    assert run.usage.total_tokens == 900
    assert len(run.trace) == 6
    assert len(run.stage_attempts) == 6
    assert all(attempt.status == "SUCCEEDED" for attempt in run.stage_attempts)
    assert all(attempt.usage_completeness == "COMPLETE" for attempt in run.stage_attempts)
    assert all(attempt.response_sha256 for attempt in run.stage_attempts)


def test_agent_failure_is_attributed_to_stage_without_fallback() -> None:
    outputs = fake_outputs()

    async def runner(agent, prompt):
        if agent.name == "Music Director":
            raise RuntimeError("provider exploded")
        return Result(outputs.creative_brief)

    engine = OpenAIAgentEngine(model="test-model", runner=runner)
    with pytest.raises(AgentStageError) as caught:
        asyncio.run(
            engine.direct(
                "00000000-0000-0000-0000-000000000020",
                request(),
                "00000000-0000-0000-0000-000000000022",
            )
        )

    assert caught.value.stage == "music_director"
    assert "provider exploded" in str(caught.value)


def test_invalid_structured_response_uses_one_recorded_repair_then_stops() -> None:
    outputs = fake_outputs()
    snapshots = []

    async def runner(agent, prompt):
        if agent.name == "Creative Analyst":
            return Result(outputs.creative_brief)
        return Result({"unexpected": "field"})

    async def on_stage(snapshot):
        snapshots.append(snapshot)

    engine = OpenAIAgentEngine(model="test-model", runner=runner)
    with pytest.raises(AgentStageError):
        asyncio.run(
            engine.direct(
                "00000000-0000-0000-0000-000000000020",
                request(),
                "00000000-0000-0000-0000-000000000034",
                on_stage=on_stage,
            )
        )

    failed = snapshots[-1]
    assert failed.trace[-1].status == "FAILED"
    assert failed.trace[-1].completed_at is not None
    assert failed.stage_attempts[-1].status == "FAILED"
    assert failed.stage_attempts[-1].usage.requests == 1
    assert failed.stage_attempts[-1].usage_completeness == "COMPLETE"
    assert failed.stage_attempts[-1].response_character_count is not None
    assert failed.stage_attempts[-1].response_sha256 is not None
    assert failed.usage.requests == 3
    assert failed.usage.total_tokens == 450
    attempts = [
        attempt
        for attempt in failed.stage_attempts
        if attempt.stage_key == "music_director"
    ]
    assert [attempt.status for attempt in attempts] == ["FAILED", "FAILED"]
    assert attempts[0].error_code == "STRUCTURED_OUTPUT_SCHEMA_INVALID"
    assert attempts[1].repair_of_attempt_id == attempts[0].id
    assert "pydantic.dev" not in (attempts[0].safe_message or "")
    assert "input_value" not in (attempts[0].safe_message or "")
    second_stage_states = [
        snapshot.stage_attempts[-1].status
        for snapshot in snapshots
        if snapshot.stage_attempts
        and snapshot.stage_attempts[-1].stage_key == "music_director"
    ]
    assert second_stage_states.count("SUBMITTING") == 2
    assert second_stage_states.count("RESPONSE_RECEIVED") == 2
    assert second_stage_states.count("VALIDATING") == 2
    assert second_stage_states.count("FAILED") == 2


def test_structural_repair_succeeds_once_without_rerunning_upstream() -> None:
    outputs = fake_outputs()
    fixture = json.loads(
        (Path(__file__).parent / "fixtures" / "agent_structured_failures.json").read_text(
            encoding="utf-8"
        )
    )
    calls: list[str] = []
    repair_prompt: dict[str, object] = {}

    async def runner(agent, prompt):
        calls.append(agent.name)
        if agent.name == "Creative Analyst" and calls.count(agent.name) == 1:
            return Result(fixture["extra_fields"])
        if agent.name == "Creative Analyst":
            repair_prompt.update(json.loads(prompt))
            return Result(outputs.creative_brief)
        values = {
            "Music Director": MusicDirectionDecision(
                emotion_profile=outputs.emotion_profile,
                music_dna=outputs.music_dna,
            ),
            "Composer": ArrangementPlan(sections=outputs.arrangement),
            "Sound Designer": outputs.sound_plan,
            "Prompt Engineer": outputs.generation_package,
            "Critic": outputs.critique,
        }
        return Result(values[agent.name])

    run = asyncio.run(
        OpenAIAgentEngine(model="test-model", runner=runner).direct(
            "00000000-0000-0000-0000-000000000020",
            request(),
            "00000000-0000-0000-0000-000000000036",
        )
    )

    attempts = [item for item in run.stage_attempts if item.stage_key == "creative_analyst"]
    assert run.status == "SUCCEEDED"
    assert run.usage.requests == 7
    assert calls.count("Creative Analyst") == 2
    assert [item.status for item in attempts] == ["FAILED", "SUCCEEDED"]
    assert attempts[1].repair_of_attempt_id == attempts[0].id
    assert set(repair_prompt) == {
        "task",
        "stage",
        "schema",
        "validation_error",
        "previous_response",
    }
    assert repair_prompt["task"] == "repair_structured_output_only"
    assert "unexpected_internal_notes" in str(repair_prompt["previous_response"])


def test_truncated_finish_reason_fails_without_structural_repair() -> None:
    fixture = json.loads(
        (Path(__file__).parent / "fixtures" / "agent_structured_failures.json").read_text(
            encoding="utf-8"
        )
    )
    snapshots = []
    calls = 0

    async def runner(agent, prompt):
        nonlocal calls
        calls += 1
        result = Result(fixture["truncated_json"])
        result.response_content = fixture["truncated_json"]
        result.finish_reason = "length"
        return result

    async def on_stage(snapshot):
        snapshots.append(snapshot)

    with pytest.raises(AgentStageError):
        asyncio.run(
            OpenAIAgentEngine(model="test-model", runner=runner).direct(
                "00000000-0000-0000-0000-000000000020",
                request(),
                "00000000-0000-0000-0000-000000000037",
                on_stage=on_stage,
            )
        )

    attempt = snapshots[-1].stage_attempts[-1]
    assert calls == 1
    assert attempt.status == "FAILED"
    assert attempt.error_code == "PROVIDER_RESPONSE_TRUNCATED"
    assert attempt.finish_reason == "length"
    assert attempt.repair_of_attempt_id is None


def test_empty_vocal_section_fixture_is_repaired_once_at_songwriter_only() -> None:
    vocal_request = CreateProjectRequest(
        title="歌词段落修复",
        inspiration="一首从疏离走向连接的原创歌曲",
        creation_mode="vocal_song",
        intent="完整歌曲",
        vocals="vocal",
        lyrics_language="中文",
        target_duration_seconds=90,
    )
    outputs = HeuristicMusicEngine().direct(
        "00000000-0000-0000-0000-000000000202", vocal_request
    ).outputs
    fixture = json.loads(
        (Path(__file__).parent / "fixtures" / "agent_structured_failures.json").read_text(
            encoding="utf-8"
        )
    )
    invalid_song = outputs.song_plan.model_dump(mode="json")
    invalid_song["sections"][0] = fixture["empty_lyric_section"]
    calls: list[str] = []

    async def runner(agent, prompt):
        calls.append(agent.name)
        if agent.name == "Songwriter" and calls.count("Songwriter") == 1:
            return Result(invalid_song)
        values = {
            "Creative Analyst": outputs.creative_brief,
            "Music Director": MusicDirectionDecision(
                emotion_profile=outputs.emotion_profile,
                music_dna=outputs.music_dna,
            ),
            "Songwriter": outputs.song_plan,
            "Composer": ArrangementPlan(sections=outputs.arrangement),
            "Vocal Designer": outputs.vocal_design,
            "Sound Designer": outputs.sound_plan,
            "Prompt Engineer": outputs.generation_package,
            "Critic": outputs.critique,
        }
        return Result(values[agent.name])

    run = asyncio.run(
        OpenAIAgentEngine(model="test-model", runner=runner).direct(
            "00000000-0000-0000-0000-000000000202",
            vocal_request,
            "00000000-0000-0000-0000-000000000203",
        )
    )

    songwriter_attempts = [
        item for item in run.stage_attempts if item.stage_key == "songwriter"
    ]
    assert run.status == "SUCCEEDED"
    assert calls.count("Creative Analyst") == 1
    assert calls.count("Music Director") == 1
    assert calls.count("Songwriter") == 2
    assert [item.status for item in songwriter_attempts] == ["FAILED", "SUCCEEDED"]
    assert songwriter_attempts[1].repair_of_attempt_id == songwriter_attempts[0].id
    assert songwriter_attempts[0].error_code == "STRUCTURED_OUTPUT_SCHEMA_INVALID"


def test_complete_user_lyrics_are_repaired_at_songwriter_before_downstream_stages() -> None:
    lyrics_seed = """【主歌】
甲在清晨留下旧信
乙把回声收进行囊
丙沿河岸等一盏灯

【副歌】
丁说远方仍有微光
戊让名字穿过风浪
丁说远方仍有微光

【桥段】
己在夜里认出方向
庚把沉默写成乐章
辛等天亮回到身旁"""
    vocal_request = CreateProjectRequest(
        title="完整歌词合约",
        inspiration="只为用户完整歌词形成音乐方向，不改写歌词",
        creation_mode="vocal_song",
        intent="完整歌曲",
        vocals="vocal",
        lyrics_language="中文",
        lyrics_seed=lyrics_seed,
        lyrics_fidelity="preserve_exact",
        target_duration_seconds=90,
    )
    outputs = HeuristicMusicEngine().direct(
        "00000000-0000-0000-0000-000000000212", vocal_request
    ).outputs
    invalid_song = outputs.song_plan.model_dump(mode="json")
    invalid_song["sections"][0]["lyrics"].pop()
    invalid_song["sections"][0]["lyrics"].append("模型擅自新增的一句")
    calls: list[str] = []
    first_songwriter_prompt: dict[str, object] = {}
    repair_prompt: dict[str, object] = {}

    async def runner(agent, prompt):
        calls.append(agent.name)
        if agent.name == "Songwriter" and calls.count("Songwriter") == 1:
            first_songwriter_prompt.update(json.loads(prompt))
            return Result(invalid_song)
        if agent.name == "Songwriter":
            repair_prompt.update(json.loads(prompt))
        values = {
            "Creative Analyst": outputs.creative_brief,
            "Music Director": MusicDirectionDecision(
                emotion_profile=outputs.emotion_profile,
                music_dna=outputs.music_dna,
            ),
            "Songwriter": outputs.song_plan,
            "Composer": ArrangementPlan(sections=outputs.arrangement),
            "Vocal Designer": outputs.vocal_design,
            "Sound Designer": outputs.sound_plan,
            "Prompt Engineer": outputs.generation_package,
            "Critic": outputs.critique,
        }
        return Result(values[agent.name])

    run = asyncio.run(
        OpenAIAgentEngine(model="test-model", runner=runner).direct(
            "00000000-0000-0000-0000-000000000212",
            vocal_request,
            "00000000-0000-0000-0000-000000000213",
        )
    )

    songwriter_attempts = [
        item for item in run.stage_attempts if item.stage_key == "songwriter"
    ]
    assert run.status == "SUCCEEDED"
    assert run.usage.requests == 9
    assert calls[:4] == ["Creative Analyst", "Music Director", "Songwriter", "Songwriter"]
    assert [item.status for item in songwriter_attempts] == ["FAILED", "SUCCEEDED"]
    assert songwriter_attempts[0].error_code == "STRUCTURED_OUTPUT_DOMAIN_INVALID"
    assert songwriter_attempts[1].repair_of_attempt_id == songwriter_attempts[0].id
    assert repair_prompt["task"] == "repair_stage_contract_only"
    first_contract = first_songwriter_prompt["stage_contract"]
    assert isinstance(first_contract, dict)
    assert first_contract["required_lyric_lines_in_order"][0] == "甲在清晨留下旧信"
    assert first_contract["classified_non_lyrics"]["section_labels"] == [
        "【主歌】",
        "【副歌】",
        "【桥段】",
    ]
    hard_contract = repair_prompt["hard_contract"]
    assert isinstance(hard_contract, dict)
    assert hard_contract["source_line_count"] == 9
    assert hard_contract["required_lyric_lines_in_order"][0] == "甲在清晨留下旧信"
    assert run.trace[3].name == "Songwriter · Contract Repair"


def test_songwriter_contract_stops_after_one_failed_repair_without_composer_call() -> None:
    vocal_request = CreateProjectRequest(
        title="拒绝悄悄漏词",
        inspiration="完整用户歌词必须先通过合约",
        creation_mode="vocal_song",
        intent="完整歌曲",
        vocals="vocal",
        lyrics_language="中文",
        lyrics_seed=(
            "【主歌】\n甲\n乙\n丙\n\n【副歌】\n丁\n戊\n丁\n\n【桥段】\n己\n庚\n辛"
        ),
        lyrics_fidelity="preserve_exact",
        target_duration_seconds=90,
    )
    outputs = HeuristicMusicEngine().direct(
        "00000000-0000-0000-0000-000000000214", vocal_request
    ).outputs
    invalid_song = outputs.song_plan.model_dump(mode="json")
    invalid_song["sections"][-1]["lyrics"].pop()
    calls: list[str] = []
    snapshots = []

    async def runner(agent, prompt):
        calls.append(agent.name)
        if agent.name == "Creative Analyst":
            return Result(outputs.creative_brief)
        if agent.name == "Music Director":
            return Result(
                MusicDirectionDecision(
                    emotion_profile=outputs.emotion_profile,
                    music_dna=outputs.music_dna,
                )
            )
        return Result(invalid_song)

    async def on_stage(snapshot):
        snapshots.append(snapshot)

    with pytest.raises(AgentStageError) as caught:
        asyncio.run(
            OpenAIAgentEngine(model="test-model", runner=runner).direct(
                "00000000-0000-0000-0000-000000000214",
                vocal_request,
                "00000000-0000-0000-0000-000000000215",
                on_stage=on_stage,
            )
        )

    assert caught.value.stage == "songwriter"
    assert calls == ["Creative Analyst", "Music Director", "Songwriter", "Songwriter"]
    attempts = [
        item for item in snapshots[-1].stage_attempts if item.stage_key == "songwriter"
    ]
    assert [item.status for item in attempts] == ["FAILED", "FAILED"]
    assert all(item.error_code == "STRUCTURED_OUTPUT_DOMAIN_INVALID" for item in attempts)
    assert attempts[1].repair_of_attempt_id == attempts[0].id


def test_prompt_engineer_lyrics_are_canonicalized_from_song_plan_before_critic() -> None:
    vocal_request = CreateProjectRequest(
        title="歌词交接一致性",
        inspiration="SongPlan 与交接歌词必须是同一份作品",
        creation_mode="vocal_song",
        intent="完整歌曲",
        vocals="vocal",
        lyrics_language="中文",
        lyrics_seed=(
            "【主歌】\n甲\n乙\n丙\n\n【副歌】\n丁\n戊\n丁\n\n【桥段】\n己\n庚\n辛"
        ),
        target_duration_seconds=90,
    )
    outputs = HeuristicMusicEngine().direct(
        "00000000-0000-0000-0000-000000000216", vocal_request
    ).outputs
    invalid_package = outputs.generation_package.model_copy(
        deep=True,
        update={
            "lyric_content": outputs.generation_package.lyric_content.rsplit("\n", 1)[0]
        },
    )
    calls: list[str] = []
    snapshots = []

    async def runner(agent, prompt):
        calls.append(agent.name)
        values = {
            "Creative Analyst": outputs.creative_brief,
            "Music Director": MusicDirectionDecision(
                emotion_profile=outputs.emotion_profile,
                music_dna=outputs.music_dna,
            ),
            "Songwriter": outputs.song_plan,
            "Composer": ArrangementPlan(sections=outputs.arrangement),
            "Vocal Designer": outputs.vocal_design,
            "Sound Designer": outputs.sound_plan,
            "Prompt Engineer": invalid_package,
            "Critic": outputs.critique,
        }
        return Result(values[agent.name])

    async def on_stage(snapshot):
        snapshots.append(snapshot)

    run = asyncio.run(
        OpenAIAgentEngine(model="test-model", runner=runner).direct(
            "00000000-0000-0000-0000-000000000216",
            vocal_request,
            "00000000-0000-0000-0000-000000000217",
            on_stage=on_stage,
        )
    )

    assert run.status == "SUCCEEDED"
    assert calls.count("Prompt Engineer") == 1
    assert "Critic" in calls
    assert run.outputs.generation_package.lyric_content == (
        outputs.generation_package.lyric_content
    )
    attempts = [
        item for item in snapshots[-1].stage_attempts if item.stage_key == "prompt_engineer"
    ]
    assert [item.status for item in attempts] == ["SUCCEEDED"]


def test_empty_provider_response_is_received_receipt_not_zero_request() -> None:
    snapshots = []

    async def runner(agent, prompt):
        raise ProviderStageError(
            "provider returned empty content",
            response_content=None,
            usage=RunUsage(
                requests=1,
                input_tokens=40,
                output_tokens=0,
                total_tokens=40,
            ),
            usage_completeness="COMPLETE",
            provider_request_id="response-1",
            finish_reason="stop",
        )

    async def on_stage(snapshot):
        snapshots.append(snapshot)

    with pytest.raises(AgentStageError):
        asyncio.run(
            OpenAIAgentEngine(model="test-model", runner=runner).direct(
                "00000000-0000-0000-0000-000000000020",
                request(),
                "00000000-0000-0000-0000-000000000035",
                on_stage=on_stage,
            )
        )

    attempt = snapshots[-1].stage_attempts[-1]
    assert attempt.status == "FAILED"
    assert attempt.response_received_at is not None
    assert attempt.provider_request_id == "response-1"
    assert attempt.finish_reason == "stop"
    assert attempt.usage.requests == 1
    assert attempt.usage.input_tokens == 40
    assert attempt.usage_completeness == "COMPLETE"
    assert attempt.error_code == "PROVIDER_RESPONSE_MISSING"


def test_vocal_song_routes_through_songwriter_and_vocal_designer() -> None:
    vocal_request = CreateProjectRequest(
        title="迟到的信号",
        inspiration="两个人在噪声中一次次错过，但仍能辨认彼此留下的微弱信号",
        creation_mode="vocal_song",
        intent="完整中文人声歌曲",
        vocals="vocal",
        lyrics_language="中文",
        target_duration_seconds=180,
    )
    outputs = HeuristicMusicEngine().direct(
        "00000000-0000-0000-0000-000000000023", vocal_request
    ).outputs
    calls: list[str] = []

    async def runner(agent, prompt):
        calls.append(agent.name)
        values = {
            "Creative Analyst": outputs.creative_brief,
            "Music Director": MusicDirectionDecision(
                emotion_profile=outputs.emotion_profile,
                music_dna=outputs.music_dna,
            ),
            "Songwriter": outputs.song_plan,
            "Composer": ArrangementPlan(sections=outputs.arrangement),
            "Vocal Designer": outputs.vocal_design,
            "Sound Designer": outputs.sound_plan,
            "Prompt Engineer": outputs.generation_package,
            "Critic": outputs.critique,
        }
        return Result(values[agent.name])

    run = asyncio.run(
        OpenAIAgentEngine(model="test-model", runner=runner).direct(
            "00000000-0000-0000-0000-000000000023",
            vocal_request,
            "00000000-0000-0000-0000-000000000024",
        )
    )

    assert calls == [
        "Creative Analyst",
        "Music Director",
        "Songwriter",
        "Composer",
        "Vocal Designer",
        "Sound Designer",
        "Prompt Engineer",
        "Critic",
    ]
    assert run.status == "SUCCEEDED"
    assert run.planned_stages == calls
    assert run.outputs.song_plan is not None
    assert run.outputs.vocal_design is not None
    assert run.outputs.generation_package.lyric_content
    assert run.usage.requests == 8


def test_agent_receives_extracted_source_evidence_without_inventing_image_semantics() -> None:
    outputs = fake_outputs()
    prompts: dict[str, str] = {}
    now = datetime.now(timezone.utc)
    text_asset = CreativeSourceAsset(
        id="00000000-0000-0000-0000-000000000031",
        project_id="00000000-0000-0000-0000-000000000020",
        revision_added=2,
        filename="essay.txt",
        relative_path="project/source/original.txt",
        sha256="a" * 64,
        media_type="text/plain",
        kind="text",
        creative_use="meaning",
        fidelity="open_interpretation",
        size_bytes=40,
        analysis_status="READY_TEXT",
        analysis_boundary="Locally extracted text only.",
        extraction_method="utf8_text_v1",
        extracted_text="旧广播站在风暴中反复收到一个不完整的信号。",
        extracted_text_sha256="b" * 64,
        created_at=now,
    )
    image_asset = CreativeSourceAsset(
        id="00000000-0000-0000-0000-000000000032",
        project_id="00000000-0000-0000-0000-000000000020",
        revision_added=2,
        filename="mood.png",
        relative_path="project/image/original.png",
        sha256="c" * 64,
        media_type="image/png",
        kind="image",
        creative_use="visual_world",
        fidelity="open_interpretation",
        size_bytes=100,
        analysis_status="NEEDS_MULTIMODAL_ANALYSIS",
        analysis_boundary="No visual-semantic model has analyzed the image.",
        extraction_method="physical_image_validation_v1",
        image_width=100,
        image_height=60,
        created_at=now,
    )

    async def runner(agent, prompt):
        prompts[agent.name] = prompt
        values = {
            "Creative Analyst": outputs.creative_brief,
            "Music Director": MusicDirectionDecision(
                emotion_profile=outputs.emotion_profile,
                music_dna=outputs.music_dna,
            ),
            "Composer": ArrangementPlan(sections=outputs.arrangement),
            "Sound Designer": outputs.sound_plan,
            "Prompt Engineer": outputs.generation_package,
            "Critic": outputs.critique,
        }
        return Result(values[agent.name])

    run = asyncio.run(
        OpenAIAgentEngine(model="test-model", runner=runner).direct(
            "00000000-0000-0000-0000-000000000020",
            request(),
            "00000000-0000-0000-0000-000000000033",
            source_assets=[text_asset, image_asset],
        )
    )

    creative_prompt = json.loads(prompts["Creative Analyst"])
    evidence = creative_prompt["creative_source_evidence"]
    work_order = creative_prompt["creative_work_order"]
    assert evidence[0]["extracted_text_excerpt"].startswith("旧广播站")
    assert evidence[1]["analysis_status"] == "NEEDS_MULTIMODAL_ANALYSIS"
    assert evidence[1]["extracted_text_excerpt"] is None
    assert work_order["intent_kernel"]
    assert work_order["hard_constraints"]
    assert any(
        item["confidence"] == "direct_observation" for item in work_order["evidence"]
    )
    assert any(
        "视觉语义" in question for question in work_order["unresolved_questions"]
    )
    assert run.work_order is not None
    assert run.work_order_sha256 is not None
    assert run.source_asset_snapshot == [text_asset, image_asset]


def test_deepseek_prompt_consumes_attributed_minimax_visual_evidence() -> None:
    now = datetime.now(timezone.utc)
    semantic = CreativeSourceSemanticAnalysis(
        provider="minimax_vision",
        capability_id="minimax-token-plan-vlm",
        adapter_version="minimax-vision-v1",
        endpoint="/v1/coding_plan/vlm",
        source_sha256="d" * 64,
        prompt="只描述可观察画面并给出开放音乐转译。",
        content="可观察事实：冷灰界面中有蓝色文字。创作解释：使用克制脉冲；这不是图片规定。",
        content_sha256=hashlib.sha256(
            "可观察事实：冷灰界面中有蓝色文字。创作解释：使用克制脉冲；这不是图片规定。".encode("utf-8")
        ).hexdigest(),
        trace_id="vision-trace",
        analyzed_at=now,
        evidence_boundary="MiniMax model observation, not ground truth or user intent.",
    )
    image_asset = CreativeSourceAsset(
        id="00000000-0000-0000-0000-000000000041",
        project_id="00000000-0000-0000-0000-000000000020",
        revision_added=3,
        filename="interface.png",
        relative_path="project/interface/original.png",
        sha256="d" * 64,
        media_type="image/png",
        kind="image",
        creative_use="visual_world",
        fidelity="open_interpretation",
        size_bytes=200,
        analysis_status="READY_MULTIMODAL",
        analysis_boundary=semantic.evidence_boundary,
        extraction_method="physical_image_validation_v1",
        image_width=120,
        image_height=80,
        semantic_analysis=semantic,
        created_at=now,
    )

    prompt = json.loads(OpenAIAgentEngine._source_prompt(request(), [image_asset]))
    evidence = prompt["creative_source_evidence"][0]
    assert evidence["semantic_analysis_excerpt"].startswith("可观察事实")
    assert evidence["semantic_analysis_provenance"]["provider"] == "minimax_vision"
    assert evidence["semantic_analysis_provenance"]["source_sha256"] == "d" * 64
    assert "New image evidence is distilled once by MiniMax-M3" in prompt["evidence_boundary"]
    assert "historical MiniMax Vision evidence remains labeled" in prompt["evidence_boundary"]
