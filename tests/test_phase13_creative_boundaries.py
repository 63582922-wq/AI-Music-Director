from __future__ import annotations

import asyncio
import hashlib
import json
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from app.backend.music_director.agent_engine import OpenAIAgentEngine
from app.backend.music_director.director import HeuristicMusicEngine
from app.backend.music_director.duration_policy import build_generation_duration_plan
from app.backend.music_director.generation_contracts import (
    MusicIdentityIntent,
    SectionGenerationIntent,
)
from app.backend.music_director.models import (
    ArrangementPlan,
    ArrangementSection,
    CreativeStance,
    CreateProjectRequest,
    CreativeSourceAsset,
    Critique,
    DirectionOutputs,
    MusicCompilation,
    MusicDirectionDecision,
    RevisionAssessment,
    RevisionSuggestionDisposition,
    TaskGraphNode,
    UnderstandingAndDirection,
)
from app.backend.music_director.quality import (
    QualityGateError,
    contains_named_existing_work_reference,
    exact_lyrics_contract_failures,
    validate_direction_outputs,
)
from app.backend.music_director.lyrics_contract import parse_lyrics_seed
from app.backend.music_director.work_order import (
    build_agent_capability_graph,
    build_task_graph,
    build_work_order,
)


class _Result:
    def __init__(self, output):
        self.final_output = output
        self.context_wrapper = SimpleNamespace(
            usage=SimpleNamespace(requests=1, input_tokens=100, output_tokens=50)
        )


def _instrumental_request(**updates) -> CreateProjectRequest:
    values = {
        "title": "潮汐及时而至",
        "inspiration": "将海岸的缓慢呼吸写成一首非叙事器乐作品",
        "creation_mode": "instrumental_music",
        "intent": "在长时间深度阅读时提供有变化但不抢占注意力的音乐",
        "target_duration_seconds": 180,
        "vocals": "instrumental",
    }
    values.update(updates)
    return CreateProjectRequest(**values)


def _vocal_request(**updates) -> CreateProjectRequest:
    values = {
        "title": "秋潮书",
        "inspiration": "将用户的送别文字发展成原创中文歌曲",
        "creation_mode": "vocal_song",
        "intent": "克制地表达告别与未完成的回望",
        "target_duration_seconds": 180,
        "vocals": "vocal",
        "lyrics_language": "中文",
        "lyrics_seed": "《秋潮书》\n\n潮声到窗前\n你还没有回头\n我把未完的话留给清晨",
    }
    values.update(updates)
    return CreateProjectRequest(**values)


def _compact_outputs(request: CreateProjectRequest):
    outputs = HeuristicMusicEngine().direct("phase13-baseline", request).outputs
    understanding = UnderstandingAndDirection(
        creative_brief=outputs.creative_brief,
        creative_stance=CreativeStance(
            mode="user_directed",
            observed_evidence=["用户项目文字：" + request.inspiration],
            agent_proposal="Agent 提案：以用户指定的用途和氛围发展音乐。",
            must_preserve=["保留用户写明的创作目标。"],
            must_avoid=["不把开放素材或模型观察提升为故事事实。"],
        ),
        music_direction=MusicDirectionDecision(
            emotion_profile=outputs.emotion_profile,
            music_dna=outputs.music_dna,
        ),
    )
    compilation = MusicCompilation(
        song_plan=outputs.song_plan,
        arrangement=ArrangementPlan(sections=outputs.arrangement),
        vocal_design=outputs.vocal_design,
        sound_plan=outputs.sound_plan,
        generation_package=outputs.generation_package,
    )
    return outputs, understanding, compilation


def test_creative_schemas_do_not_impose_house_bpm_section_or_intent_caps() -> None:
    request = _instrumental_request(intent="这是一段需要完整保留的长意图。" * 30)
    plan = ArrangementPlan(
        sections=[
            ArrangementSection(
                name="单一持续场",
                start_seconds=7,
                end_seconds=179,
                narrative_function="通过内部密度变化而非切段发展",
                energy=0.4,
                sound_actions=["局部声部以不同周期进出"],
            )
        ]
    )

    assert len(request.intent) > 120
    assert len(plan.sections) == 1
    assert MusicIdentityIntent(
        genre="extreme tempo study",
        bpm=480,
        key_mode="open",
        meter="free",
    ).bpm == 480
    assert MusicIdentityIntent(
        genre="slow pulse field",
        bpm=12,
        key_mode="open",
        meter="free",
    ).bpm == 12


def test_provider_neutral_duration_plan_preserves_target_without_provider_bounds() -> None:
    request = _instrumental_request(target_duration_seconds=900)
    arrangement = [
        ArrangementSection(
            name="open form",
            start_seconds=12,
            end_seconds=960,
            narrative_function="pickup and open decay",
            energy=0.5,
            sound_actions=["allow silence before and after the central gesture"],
        )
    ]

    plan = build_generation_duration_plan(request, arrangement)

    assert plan.planning_scope == "provider_neutral"
    assert plan.recommended_seconds == 900
    assert plan.arrangement_seconds == 960
    assert plan.preview_seconds == 30
    assert plan.provider is None
    assert plan.model_id is None
    assert plan.minimum_seconds is None
    assert plan.maximum_seconds is None
    assert plan.fits_single_generation is None
    assert plan.provider_auto_duration_supported is None


def test_legacy_provider_duration_snapshot_requires_explicit_revalidation_mode() -> None:
    request = _instrumental_request()
    outputs = HeuristicMusicEngine().direct("legacy-duration", request).outputs
    assert outputs.duration_plan is not None
    outputs.duration_plan = outputs.duration_plan.model_copy(
        update={
            "provider": "eleven_music",
            "model_id": "music_v2",
            "minimum_seconds": 3,
            "maximum_seconds": 600,
            "fits_single_generation": True,
            "provider_auto_duration_supported": False,
            "rationale": ["Frozen historical provider-specific duration snapshot."],
        }
    )

    with pytest.raises(QualityGateError, match="duration_plan_leaks_provider_capability"):
        validate_direction_outputs(request, outputs)

    validate_direction_outputs(
        request,
        outputs,
        allow_legacy_provider_duration_plan=True,
    )

    outputs.duration_plan = build_generation_duration_plan(
        request,
        outputs.arrangement,
    ).model_copy(update={"provider": "hallucinated-provider"})
    with pytest.raises(QualityGateError, match="duration_plan_leaks_provider_capability"):
        validate_direction_outputs(
            request,
            outputs,
            allow_legacy_provider_duration_plan=True,
        )


def test_provider_neutral_section_contract_allows_gap_overlap_and_open_ending() -> None:
    first = SectionGenerationIntent(
        id="a",
        order=0,
        name="pickup",
        role="intro",
        start_ms=5_000,
        end_ms=20_000,
        energy=0.2,
        narrative_function="arrive after initial silence",
        sound_actions=("single gesture",),
    )
    second = SectionGenerationIntent(
        id="b",
        order=1,
        name="overlap",
        role="other",
        start_ms=18_000,
        end_ms=47_000,
        energy=0.5,
        narrative_function="crossfade asynchronously",
        sound_actions=("overlap independent layers",),
    )

    assert first.start_ms > 0
    assert second.start_ms < first.end_ms


@pytest.mark.parametrize(
    ("fidelity", "hard_id", "preference_id"),
    [
        ("preserve_exact", "supplied-lyrics", None),
        ("preserve_meaning", None, "supplied-lyrics-meaning"),
        ("inspiration_only", None, "supplied-lyrics-inspiration"),
    ],
)
def test_lyrics_fidelity_controls_contract_strength(
    fidelity: str,
    hard_id: str | None,
    preference_id: str | None,
) -> None:
    request = _vocal_request(lyrics_fidelity=fidelity)
    graph = build_task_graph(request)
    order = build_work_order(
        request,
        [],
        source_revision=1,
        engine="deepseek",
        model="deepseek-v4-flash",
        task_graph=graph,
    )
    hard_ids = {item.id for item in order.hard_constraints}
    preference_ids = {item.id for item in order.soft_preferences}

    assert ("supplied-lyrics" in hard_ids) is (hard_id is not None)
    if preference_id is not None:
        assert preference_id in preference_ids
    contract = OpenAIAgentEngine._lyrics_contract_payload(request)
    assert contract["lyrics_fidelity"] == fidelity
    assert bool(contract["required_lyric_lines_in_order"]) is (
        fidelity == "preserve_exact"
    )


def test_missing_lyrics_fidelity_is_backward_readable_with_new_default() -> None:
    payload = _vocal_request().model_dump(mode="json")
    payload.pop("lyrics_fidelity")

    restored = CreateProjectRequest.model_validate(payload)

    assert restored.lyrics_fidelity == "preserve_meaning"


def test_exact_fidelity_does_not_require_three_stanzas_or_eight_lines() -> None:
    parsed = parse_lyrics_seed("《一行成歌》\n只唱这一句", project_title="一行成歌")

    assert exact_lyrics_contract_failures(
        parsed,
        ["只唱这一句"],
        actual_origin="user_provided",
    ) == []


def test_user_source_title_provenance_is_allowed_but_imitation_still_blocks() -> None:
    safe = (
        "歌词基于用户提供的《秋潮书》种子，保持原创，避免模仿任何现有艺术家。\n"
        "The composition is inspired by the provided lyrics 'Autumn Tide Letter' "
        "and must remain original."
    )
    assert not contains_named_existing_work_reference(
        safe,
        trusted_source_titles=["秋潮书", "Autumn Tide Letter"],
    )
    assert contains_named_existing_work_reference(
        "模仿《秋潮书》的风格与旋律",
        trusted_source_titles=["秋潮书"],
    )
    assert contains_named_existing_work_reference(
        "参考《银翼杀手》的配乐风格",
        trusted_source_titles=["秋潮书"],
    )


def test_quality_allows_generic_user_lyric_title_provenance_across_projects() -> None:
    request = _vocal_request()
    outputs = HeuristicMusicEngine().direct("title-provenance", request).outputs
    outputs.generation_package.prompt_zh = (
        "原创中文歌曲，歌词基于提供的《秋潮书》，但保持原创。"
    )
    outputs.generation_package.prompt_en = (
        "An original Chinese song based on the provided lyrics 'Autumn Tide Letter'."
    )

    validate_direction_outputs(request, outputs)

    outputs.generation_package.prompt_zh = "仿照《秋潮书》的配乐风格与旋律"
    with pytest.raises(QualityGateError, match="named_existing_work_reference_instruction"):
        validate_direction_outputs(request, outputs)


def test_model_cannot_change_external_generation_state() -> None:
    request = _instrumental_request()
    outputs, understanding, compilation = _compact_outputs(request)
    raw_compilation = compilation.model_dump(mode="json")
    raw_compilation["generation_package"]["adapter_mode"] = "provider_connected"
    raw_compilation["generation_package"]["generation_status"] = "VERIFIED"

    async def runner(agent, _prompt):
        values = {
            "Understanding & Direction": understanding,
            "Music Compiler": raw_compilation,
            "Evaluation & Revision": outputs.critique,
        }
        return _Result(values[agent.name])

    run = asyncio.run(
        OpenAIAgentEngine(model="test-model", runner=runner).direct(
            "phase13-project",
            request,
            "phase13-run-frozen-state",
            task_graph=build_agent_capability_graph(request),
        )
    )

    assert run.status == "SUCCEEDED"
    assert run.outputs.generation_package.adapter_mode == "manual_only"
    assert run.outputs.generation_package.generation_status == "NOT_CONNECTED"


def test_music_compiler_compacts_duplicate_context_with_traceable_provenance() -> None:
    """The M3-facing Compiler receives one compact, complete handoff.

    The source document is intentionally large enough that an accidental copy
    of source evidence is observable in the request-size assertion.  The
    runner is local: no language-model or music Provider call can occur.
    """

    request = _instrumental_request(
        inspiration="把一篇长篇城市散文里的潮湿空气转译为不叙事的器乐作品",
    )
    source_text = "\n".join(
        f"第 {index} 段：雨后的站台、延迟的列车、远处未落下的低频。"
        for index in range(1, 801)
    )
    asset = CreativeSourceAsset(
        id="00000000-0000-0000-0000-000000000091",
        project_id="00000000-0000-0000-0000-000000000090",
        revision_added=1,
        filename="city-notes.txt",
        relative_path="project/source/city-notes.txt",
        sha256=hashlib.sha256(b"city-notes").hexdigest(),
        media_type="text/plain",
        kind="text",
        creative_use="meaning",
        fidelity="open_interpretation",
        size_bytes=len(b"city-notes"),
        analysis_status="READY_TEXT",
        analysis_boundary="Locally extracted text only; no semantic claim beyond the supplied text.",
        extraction_method="utf8_text_v1",
        extracted_text=source_text,
        extracted_text_sha256=hashlib.sha256(source_text.encode("utf-8")).hexdigest(),
        created_at=datetime.now(timezone.utc),
    )
    outputs, understanding, compilation = _compact_outputs(request)
    captured_prompts: dict[str, str] = {}

    async def runner(agent, prompt):
        captured_prompts[agent.name] = prompt
        values = {
            "Understanding & Direction": understanding,
            "Music Compiler": compilation,
            "Evaluation & Revision": outputs.critique,
        }
        return _Result(values[agent.name])

    engine = OpenAIAgentEngine(model="test-model", runner=runner)
    task_graph = build_agent_capability_graph(request, [asset])
    run = asyncio.run(
        engine.direct(
            "00000000-0000-0000-0000-000000000090",
            request,
            "00000000-0000-0000-0000-000000000092",
            source_assets=[asset],
            task_graph=task_graph,
        )
    )

    compiler_prompt = json.loads(captured_prompts["Music Compiler"])
    upstream_outputs = DirectionOutputs(
        creative_brief=understanding.creative_brief,
        creative_stance=understanding.creative_stance,
        emotion_profile=understanding.music_direction.emotion_profile,
        music_dna=understanding.music_direction.music_dna,
    )
    expanded_prompt = OpenAIAgentEngine._context_prompt(
        request,
        upstream_outputs,
        "Compile the complete model-neutral music package in one shared context. "
        "Lyrics, arrangement, vocal direction, sound roles and provider-facing text must agree.",
        [asset],
        run.work_order,
        stage_contract=OpenAIAgentEngine._lyrics_contract_payload(request),
    )

    assert compiler_prompt["context_version"] == "music-compiler-compact-context-v1"
    assert compiler_prompt["user_requirements"] == request.model_dump(mode="json")
    assert compiler_prompt["creative_contract"] == run.creative_contract.model_dump(mode="json")
    assert compiler_prompt["approved_upstream_outputs"] == upstream_outputs.model_dump(
        mode="json",
        exclude_none=True,
    )
    assert "creative_work_order" not in compiler_prompt
    assert "creative_source_evidence" not in compiler_prompt
    assert compiler_prompt["context_provenance"]["omitted_duplicate_context"] == [
        "creative_work_order",
        "creative_source_evidence",
    ]
    assert "creative anchors" in compiler_prompt["context_provenance"]["creative_priority"]
    assert "Do not add piano" in compiler_prompt["context_provenance"]["creative_priority"]
    assert asset.id in compiler_prompt["creative_contract"]["active_source_ids"]
    assert len(captured_prompts["Music Compiler"]) <= int(len(expanded_prompt) * 0.60)

    compiler_attempt = next(
        attempt
        for attempt in run.stage_attempts
        if attempt.stage_key == "music_compiler"
    )
    compiler_instruction = next(
        instructions
        for name, instructions, _output_type, _builder in engine._stage_specs(
            request,
            source_assets=[asset],
            work_order=run.work_order,
            creative_contract=run.creative_contract,
            task_graph=task_graph,
        )
        if name == "Music Compiler"
    )
    expanded_request = engine._compile_stage_request(
        "Music Compiler",
        compiler_instruction,
        MusicCompilation,
        expanded_prompt,
    )
    assert compiler_attempt.request_character_count <= int(
        expanded_request.request_character_count * 0.60
    )


def test_open_vocal_choice_is_resolved_by_agent_before_generation_handoff() -> None:
    request = CreateProjectRequest(
        title="洗脑钩子实验",
        inspiration="做一首适合短视频循环、以旋律和节奏记忆点为核心的原创音乐",
        creation_mode="undecided",
        intent="自由音乐创作",
        target_duration_seconds=60,
        vocals="undecided",
    )
    outputs, understanding, undecided_compilation = _compact_outputs(request)
    corrected_package = undecided_compilation.generation_package.model_copy(
        update={
            "vocal_status": "forbidden",
            "prompt_zh": "原创纯器乐短视频循环音乐，以旋律钩子、节奏切分和段落能量变化建立记忆点，不加入主唱或演唱歌词。",
            "prompt_en": "Original instrumental short-video loop built from a melodic hook, syncopation, and section-level energy contrast; no lead vocal or sung lyrics.",
            "lyric_direction": None,
            "lyric_content": None,
            "provenance_note": "Agent selected an instrumental direction from the open creative brief; no music was generated.",
        }
    )
    corrected_sound = undecided_compilation.sound_plan.model_copy(
        update={
            "spatial_strategy": "纯器乐前景钩子居中，节奏与合成器在侧向展开，不预留主唱位置。"
        }
    )
    corrected_compilation = undecided_compilation.model_copy(
        update={
            "song_plan": None,
            "vocal_design": None,
            "sound_plan": corrected_sound,
            "generation_package": corrected_package,
        }
    )
    compiler_calls = 0
    compiler_instructions: list[str] = []

    async def runner(agent, _prompt):
        nonlocal compiler_calls
        if agent.name == "Music Compiler":
            compiler_calls += 1
            compiler_instructions.append(agent.instructions)
            return _Result(
                undecided_compilation if compiler_calls == 1 else corrected_compilation
            )
        values = {
            "Understanding & Direction": understanding,
            "Evaluation & Revision": outputs.critique,
        }
        return _Result(values[agent.name])

    run = asyncio.run(
        OpenAIAgentEngine(model="test-model", runner=runner).direct(
            "open-vocal-project",
            request,
            "open-vocal-run",
            task_graph=build_agent_capability_graph(request),
        )
    )

    assert run.status == "SUCCEEDED"
    assert compiler_calls == 2
    assert run.outputs.generation_package is not None
    assert run.outputs.generation_package.vocal_status == "forbidden"
    assert run.outputs.generation_package.lyric_content is None
    assert run.outputs.generation_package.lyric_direction is None
    assert run.outputs.song_plan is None
    assert run.outputs.vocal_design is None
    assert "never return vocal_status=undecided" in compiler_instructions[0]
    compiler_attempts = [
        attempt for attempt in run.stage_attempts if attempt.stage_key == "music_compiler"
    ]
    assert [attempt.status for attempt in compiler_attempts] == ["FAILED", "SUCCEEDED"]
    assert compiler_attempts[1].attempt_kind == "CONTRACT_REPAIR"


def test_historical_open_vocal_revision_completes_the_decision_in_isolation() -> None:
    request = CreateProjectRequest(
        title="旧方向的人声决策补全",
        inspiration="把已有的开放音乐方向补全成可交接的纯器乐版本",
        creation_mode="undecided",
        intent="保持原有旋律钩子与节奏身份，只补全未决定的人声状态",
        target_duration_seconds=60,
        vocals="undecided",
    )
    outputs, understanding, historical_compilation = _compact_outputs(request)
    assert historical_compilation.generation_package.vocal_status == "undecided"
    assert outputs.critique is not None
    corrected_package = historical_compilation.generation_package.model_copy(
        update={
            "vocal_status": "forbidden",
            "prompt_zh": "原创纯器乐循环音乐，保留旋律钩子与节奏身份，不加入主唱、演唱歌词或人声占位。",
            "prompt_en": "Original instrumental loop preserving the melodic hook and rhythmic identity, with no lead vocal, sung lyrics, or vocal placeholder.",
            "lyric_direction": None,
            "lyric_content": None,
            "provenance_note": "Historical open-vocal text direction was completed as instrumental; no music was generated.",
        }
    )
    corrected_compilation = historical_compilation.model_copy(
        update={
            "song_plan": None,
            "vocal_design": None,
            "generation_package": corrected_package,
        }
    )
    instruction = "确定为纯器乐，并补全所有人声相关字段；不要改变原有旋律与节奏身份"
    assessment = RevisionAssessment(
        dispositions=[
            RevisionSuggestionDisposition(
                suggestion=instruction,
                source="user_instruction",
                status="addressed",
                rationale="新版文字交接已明确纯器乐并清除歌词和人声设计字段",
                text_evidence=["generation_package.vocal_status=forbidden"],
            )
        ],
        unresolved_items=["真实音频效果仍需生成后试听"],
        summary="只补全了历史方向的人声决策，未生成音乐或声称听感已改善",
    )
    prompts: list[str] = []
    compiler_calls = 0

    async def runner(agent, prompt):
        nonlocal compiler_calls
        prompts.append(prompt)
        if agent.name == "Music Compiler":
            compiler_calls += 1
        values = {
            "Understanding & Direction": understanding,
            "Music Compiler": corrected_compilation,
            "Evaluation & Revision": outputs.critique,
            "Revision Auditor": assessment,
        }
        return _Result(values[agent.name])

    task_graph = [
        *build_agent_capability_graph(request),
        TaskGraphNode(
            key="revision_auditor",
            label="Revision Auditor",
            kind="agent",
            selected=True,
            consumes_agent_request=True,
            reason="Verify the isolated historical vocal-decision completion.",
            depends_on=["evaluation_and_revision"],
        ),
    ]
    revision_context = {
        "context_version": "critic-revision-context-v2",
        "parent_run_id": "historical-open-vocal-run",
        "parent_revision_number": 1,
        "parent_status": "SUCCEEDED",
        "deterministic_quality_failures": ["generation_package_vocal_status_undecided"],
        "baseline_complete_outputs": outputs.model_dump(mode="json", exclude_none=True),
        "critic_focus": {
            "overall_score": outputs.critique.overall_score,
            "strengths_to_preserve": outputs.critique.strengths,
            "risks_to_resolve": outputs.critique.risks,
            "next_actions_to_apply": outputs.critique.next_actions,
            "human_review_questions": outputs.critique.human_review_questions,
        },
        "user_instruction": instruction,
    }

    run = asyncio.run(
        OpenAIAgentEngine(model="test-model", runner=runner).direct(
            "historical-open-vocal-project",
            request,
            "historical-open-vocal-revision",
            revision_context=revision_context,
            task_graph=task_graph,
        )
    )

    assert run.status == "SUCCEEDED"
    assert compiler_calls == 1
    assert run.outputs.generation_package is not None
    assert run.outputs.generation_package.vocal_status == "forbidden"
    assert run.outputs.generation_package.lyric_direction is None
    assert run.outputs.generation_package.lyric_content is None
    assert run.outputs.song_plan is None
    assert run.outputs.vocal_design is None
    assert run.outputs.revision_assessment == assessment
    assert prompts
    assert all('"task_mode": "critic_directed_revision"' in item for item in prompts)


def test_vocal_lyrics_are_rendered_once_from_song_plan_not_recopied_by_model() -> None:
    request = _vocal_request(lyrics_fidelity="preserve_exact")
    outputs, understanding, compilation = _compact_outputs(request)
    assert compilation.song_plan is not None
    partial_package = compilation.generation_package.model_copy(
        update={
            "vocal_status": "undecided",
            "lyric_direction": None,
            "lyric_content": "只复制了一行",
        }
    )
    partial_compilation = compilation.model_copy(
        update={"generation_package": partial_package}
    )
    compiler_calls = 0

    async def runner(agent, _prompt):
        nonlocal compiler_calls
        if agent.name == "Music Compiler":
            compiler_calls += 1
            return _Result(partial_compilation)
        values = {
            "Understanding & Direction": understanding,
            "Evaluation & Revision": outputs.critique,
        }
        return _Result(values[agent.name])

    run = asyncio.run(
        OpenAIAgentEngine(model="test-model", runner=runner).direct(
            "single-source-lyrics-project",
            request,
            "single-source-lyrics-run",
            task_graph=build_agent_capability_graph(request),
        )
    )

    assert run.status == "SUCCEEDED"
    assert compiler_calls == 1
    assert run.outputs.song_plan is not None
    assert run.outputs.generation_package is not None
    assert run.outputs.generation_package.vocal_status == "required"
    planned_lines = tuple(
        line.strip()
        for section in run.outputs.song_plan.sections
        for line in section.lyrics
        if line.strip()
    )
    packaged_lines = parse_lyrics_seed(
        run.outputs.generation_package.lyric_content or "",
        allowed_section_labels=(section.name for section in run.outputs.song_plan.sections),
    ).lyric_lines
    assert packaged_lines == planned_lines
    assert "只复制了一行" not in packaged_lines
    assert run.outputs.generation_package.lyric_direction


def test_critic_failure_is_advisory_and_preserves_creative_outputs() -> None:
    request = _instrumental_request(creation_mode="game_score")
    outputs, understanding, compilation = _compact_outputs(request)

    async def runner(agent, _prompt):
        if agent.name == "Evaluation & Revision":
            raise RuntimeError("review provider temporarily unavailable")
        values = {
            "Understanding & Direction": understanding,
            "Music Compiler": compilation,
        }
        return _Result(values[agent.name])

    run = asyncio.run(
        OpenAIAgentEngine(model="test-model", runner=runner).direct(
            "phase13-game-project",
            request,
            "phase13-game-run",
            task_graph=build_agent_capability_graph(request),
        )
    )

    assert run.status == "SUCCEEDED"
    assert run.outputs.generation_package is not None
    assert run.outputs.critique is None
    review_attempts = [
        item for item in run.stage_attempts if item.stage_key == "evaluation_&_revision"
    ]
    assert len(review_attempts) == 1
    assert review_attempts[0].status == "FAILED"


def test_critic_score_contract_is_explicitly_uncalibrated() -> None:
    critique = Critique(
        overall_score=91,
        dimensions={"text_coherence": 91},
        strengths=["coherent text direction"],
        risks=["requires listening"],
        next_actions=["generate and listen"],
        human_review_questions=["does the audio feel right?"],
    )

    assert critique.score_basis == "UNCALIBRATED_TEXT_SELF_REVIEW"
    assert critique.score_comparability == "NOT_COMPARABLE_ACROSS_RUNS"
    assert critique.audio_evidence_status == "NOT_LISTENED"
    OpenAIAgentEngine._validate_revision_assessment({}, None)
