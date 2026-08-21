from __future__ import annotations

import json

from app.backend.music_director.agent_engine import OpenAIAgentEngine
from app.backend.music_director.director import HeuristicMusicEngine
from app.backend.music_director.models import (
    CreateProjectRequest,
    CreativeStance,
    DirectionOutputs,
    MusicDirectionDecision,
    UnderstandingAndDirection,
)


def _request() -> CreateProjectRequest:
    return CreateProjectRequest(
        title="一张未命名的照片",
        inspiration="",
        intent="从一张开放图片中自由创作器乐作品",
        creation_mode="instrumental_music",
        vocals="instrumental",
        target_duration_seconds=90,
    )


def _stance() -> CreativeStance:
    return CreativeStance(
        mode="atmosphere_first",
        observed_evidence=["来源证据：图片中可见的冷暖光线与留白。"],
        agent_proposal="Agent 提案：把冷暖交替与留白发展为非叙事的器乐张力。",
        must_preserve=["保留用户授权的图片作为氛围线索，而非故事脚本。"],
        must_avoid=["不把图片中的人物、关系、地点或未显示事件写成事实。"],
        assumptions=["图片并未证明具体人物关系或剧情。"],
    )


def test_new_understanding_contract_requires_and_persists_creative_stance() -> None:
    baseline = HeuristicMusicEngine().direct("stance-project", _request()).outputs
    direction = UnderstandingAndDirection(
        creative_brief=baseline.creative_brief,
        creative_stance=_stance(),
        music_direction=MusicDirectionDecision(
            emotion_profile=baseline.emotion_profile,
            music_dna=baseline.music_dna,
        ),
    )

    assert "creative_stance" in UnderstandingAndDirection.model_json_schema()["required"]
    outputs = DirectionOutputs()
    OpenAIAgentEngine._assign_output(outputs, direction)

    assert outputs.creative_stance == direction.creative_stance
    assert outputs.creative_stance.mode == "atmosphere_first"
    assert OpenAIAgentEngine._stage_output_present(outputs, "understanding_&_direction")


def test_historical_direction_outputs_without_stance_stay_readable_and_complete() -> None:
    baseline = HeuristicMusicEngine().direct("legacy-project", _request()).outputs
    historical_payload = baseline.model_dump(mode="json")
    historical_payload.pop("creative_stance", None)

    restored = DirectionOutputs.model_validate(historical_payload)

    assert restored.creative_stance is None
    assert OpenAIAgentEngine._stage_output_present(restored, "understanding_&_direction")


def test_source_prompt_makes_open_image_material_an_atmosphere_not_an_unproven_story() -> None:
    payload = json.loads(OpenAIAgentEngine._source_prompt(_request(), []))
    contract = payload["creative_stance_contract"]
    priority = payload["creative_priority_contract"]

    assert "atmosphere_first" in contract["default_for_open_image_material"]
    assert "relationships" in contract["default_for_open_image_material"]
    assert "Agent's proposal" in contract["agent_proposal"]
    assert "explicit user statements" in contract["observed_evidence"]
    assert priority["priority_order"][1] == (
        "current project selected style cues and supplied creative material"
    )
    assert "not a decorative label" in priority["selected_style_cues"]
    assert "fixed instrument" in priority["personal_taste_boundary"]
