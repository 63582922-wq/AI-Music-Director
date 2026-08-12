from __future__ import annotations

import subprocess
import sys
import asyncio
import json
from pathlib import Path
from types import SimpleNamespace


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))

from backend.music_director.credentials import MacOSKeychainCredentialStore
from backend.music_director.deepseek_engine import (
    DeepSeekAgentEngine,
    _validate_structured_content,
)
from backend.music_director.director import HeuristicMusicEngine
from backend.music_director import agent_engine as agent_engine_module
from backend.music_director.models import ProviderCredentialRequest
from backend.music_director.models import (
    ArrangementPlan,
    CreativeBrief,
    CreateProjectRequest,
    Critique,
    GenerationPackage,
    MusicDirectionDecision,
    SoundPlan,
)
from backend.music_director.quality import QualityGateError


def test_keychain_write_keeps_secret_out_of_argv(monkeypatch):
    captured: dict[str, object] = {}

    def fake_run(args, **kwargs):
        captured["args"] = args
        captured["input"] = kwargs.get("input")
        return subprocess.CompletedProcess(args, 0, stdout="", stderr="")

    monkeypatch.setattr(MacOSKeychainCredentialStore, "available", lambda _: True)
    monkeypatch.setattr("backend.music_director.credentials.subprocess.run", fake_run)

    store = MacOSKeychainCredentialStore()
    store.set("sk-deepseek-test-only")

    assert "sk-deepseek-test-only" not in " ".join(captured["args"])
    assert captured["input"] == "sk-deepseek-test-only\nsk-deepseek-test-only\n"


def test_deepseek_engine_uses_keychain_and_current_model():
    class FakeStore:
        def get(self):
            return "sk-deepseek-test-only"

    engine = DeepSeekAgentEngine(credential_store=FakeStore())

    assert engine.model == "deepseek-v4-flash"
    assert engine.engine_name == "deepseek"
    assert engine.credentials_available() is True
    assert engine.availability() == "READY"


def test_api_key_is_redacted_by_request_model():
    request = ProviderCredentialRequest(api_key="sk-deepseek-test-only")

    assert "sk-deepseek-test-only" not in repr(request)
    assert request.api_key.get_secret_value() == "sk-deepseek-test-only"


def test_deepseek_v4_structured_request_disables_thinking_and_bounds_output(monkeypatch):
    captured: dict[str, object] = {}

    class FakeCompletions:
        async def create(self, **kwargs):
            captured.update(kwargs)
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(
                            content=(
                                '{"theme":"证据与记忆","narrative":"从秩序到修复",'
                                '"emotional_thesis":"证明也是一种牵挂","keywords":["证据"],'
                                '"non_negotiables":["不模仿艺术家"],"open_questions":[],'
                                '"creative_freedoms":["允许开放转译"],"assumptions_to_challenge":[]}'
                            )
                        )
                    )
                ],
                usage=SimpleNamespace(prompt_tokens=10, completion_tokens=20),
            )

    class FakeAsyncOpenAI:
        def __init__(self, **_kwargs):
            self.chat = SimpleNamespace(completions=FakeCompletions())

    class FakeStore:
        def get(self):
            return "sk-deepseek-test-only"

    monkeypatch.setattr("openai.AsyncOpenAI", FakeAsyncOpenAI)
    engine = DeepSeekAgentEngine(credential_store=FakeStore())
    result = asyncio.run(
        engine._run_stage("Creative Analyst", "Return JSON.", CreativeBrief, "分析这份证据")
    )

    assert json.loads(result.final_output)["theme"] == "证据与记忆"
    assert captured["model"] == "deepseek-v4-flash"
    assert captured["response_format"] == {"type": "json_object"}
    assert captured["max_tokens"] == 8192
    assert captured["extra_body"] == {"thinking": {"type": "disabled"}}
    assert captured["stream"] is False
    system_message = captured["messages"][0]["content"]
    assert "Creative Analyst" in system_message
    assert "Stage-specific example shape" in system_message
    assert '"theme"' in system_message


def test_deepseek_structured_validation_flattens_only_redundant_collection_wrapper():
    payload = {
        "sections": [
            {
                "name": "建立",
                "start_seconds": 0,
                "end_seconds": 30,
                "narrative_function": "建立秩序",
                "energy": 0.2,
                "sound_actions": ["稀疏脉冲"],
            },
            {
                "sections": [
                    {
                        "name": "转折",
                        "start_seconds": 30,
                        "end_seconds": 60,
                        "narrative_function": "暴露记忆张力",
                        "energy": 0.5,
                        "sound_actions": ["暖色和声进入"],
                    }
                ]
            },
        ]
    }

    result = _validate_structured_content(
        json.dumps(payload, ensure_ascii=False),
        ArrangementPlan,
    )

    assert [section.name for section in result.sections] == ["建立", "转折"]


def test_deepseek_director_preserves_provider_provenance():
    async def runner(agent, _prompt):
        payloads = {
            CreativeBrief: {
                "theme": "孤独中的微弱信号",
                "narrative": "由冷到暖但保持克制",
                "emotional_thesis": "希望来自仍可辨认的关系",
                "keywords": ["孤独", "希望"],
                "non_negotiables": ["不做励志高潮"],
                "open_questions": ["结尾是否保持悬置"],
            },
            MusicDirectionDecision: {
                "emotion_profile": {
                    "valence": 0.4,
                    "energy": 0.35,
                    "tension": 0.6,
                    "space": 0.8,
                    "warmth": 0.45,
                    "dominant": ["孤独", "希望"],
                    "central_conflict": "疏离与连接",
                    "rationale": ["来自创作输入"],
                },
                "music_dna": {
                    "genre": "Open-form Contemporary Music",
                    "bpm": 62,
                    "key_mode": "A Dorian",
                    "meter": "4/4",
                    "texture": ["稀疏", "远景"],
                    "instrumentation": ["felt piano", "analog synth"],
                    "dynamic_arc": "接近后克制回落",
                    "mix_perspective": "人声角色未决，保持中心频谱可调整",
                },
            },
            ArrangementPlan: {
                "sections": [
                    {
                        "name": "信号之前",
                        "start_seconds": 0,
                        "end_seconds": 30,
                        "narrative_function": "建立疏离",
                        "energy": 0.25,
                        "sound_actions": ["低频缓慢出现"],
                    },
                    {
                        "name": "迟到的回应",
                        "start_seconds": 30,
                        "end_seconds": 60,
                        "narrative_function": "暴露连接",
                        "energy": 0.45,
                        "sound_actions": ["单一暖色和声出现"],
                    },
                ]
            },
            SoundPlan: {
                "foreground": ["felt piano"],
                "midground": ["analog synth"],
                "background": ["room tone"],
                "spatial_strategy": "人声角色未决，保持中心与中频可调整",
                "dynamic_strategy": "缓慢展开",
                "mix_notes": ["不压缩成墙"],
                "avoid": ["廉价高潮"],
            },
            GenerationPackage: {
                "adapter_mode": "manual_only",
                "generation_status": "NOT_CONNECTED",
                "vocal_status": "undecided",
                "prompt_zh": "人声角色未决；开放曲式当代音乐，进入真实生成前先由用户确认人声范围",
                "prompt_en": "Vocal role remains undecided; open-form contemporary music awaiting human confirmation",
                "negative_guidance": ["no triumph"],
                "structural_notes": ["two sections"],
                "lyric_direction": None,
                "provenance_note": "DeepSeek text direction; no audio generated",
            },
            Critique: {
                "overall_score": 78,
                "dimensions": {"specificity": 80, "consistency": 76},
                "strengths": ["方向明确"],
                "risks": ["暖色信号可能出现过早"],
                "next_actions": ["人工确认结尾"],
                "human_review_questions": ["是否需要保持未解决"],
            },
        }
        output = agent.output_type.model_validate(payloads[agent.output_type])
        usage = SimpleNamespace(requests=1, input_tokens=10, output_tokens=20)
        return SimpleNamespace(final_output=output, context_wrapper=SimpleNamespace(usage=usage))

    engine = DeepSeekAgentEngine(runner=runner)
    request = CreateProjectRequest(
        title="测试方向",
        inspiration="巨大空间里出现一条迟到而微弱的温暖信号",
        target_duration_seconds=60,
    )
    result = asyncio.run(engine.direct("project-id", request, "run-id"))

    assert result.engine == "deepseek"
    assert result.engine_version == "deepseek-chat-completions-v4"
    assert result.model == "deepseek-v4-flash"
    assert result.status == "SUCCEEDED"
    assert result.usage.requests == 6
    assert result.outputs.generation_package is not None
    assert result.outputs.generation_package.vocal_status == "undecided"


def test_quality_guard_findings_preserve_agent_outputs_for_review(monkeypatch):
    request = CreateProjectRequest(
        title="质量审阅",
        inspiration="雨水覆盖空旷城市，一个人缓慢寻找仍然亮着的窗口",
        target_duration_seconds=60,
    )
    baseline = HeuristicMusicEngine().direct("project-id", request).outputs

    async def runner(agent, _prompt):
        outputs = {
            CreativeBrief: baseline.creative_brief,
            MusicDirectionDecision: MusicDirectionDecision(
                emotion_profile=baseline.emotion_profile,
                music_dna=baseline.music_dna,
            ),
            ArrangementPlan: ArrangementPlan(sections=baseline.arrangement),
            SoundPlan: baseline.sound_plan,
            GenerationPackage: baseline.generation_package,
            Critique: baseline.critique,
        }
        usage = SimpleNamespace(requests=1, input_tokens=10, output_tokens=20)
        return SimpleNamespace(
            final_output=outputs[agent.output_type],
            context_wrapper=SimpleNamespace(usage=usage),
        )

    def require_review(_request, _outputs):
        raise QualityGateError(["artist_identity_imitation_instruction"])

    monkeypatch.setattr(agent_engine_module, "validate_direction_outputs", require_review)
    result = asyncio.run(DeepSeekAgentEngine(runner=runner).direct("project-id", request, "run-id"))

    assert result.status == "NEEDS_REVIEW"
    assert result.error is not None
    assert result.error.code == "QUALITY_REVIEW_REQUIRED"
    assert result.outputs.critique is not None
    assert result.usage.requests == 6
