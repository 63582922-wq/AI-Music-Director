import asyncio
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app.backend.music_director import main
from app.backend.music_director.deepseek_engine import DeepSeekAgentEngine
from app.backend.music_director.minimax_m3_engine import MiniMaxM3AgentEngine
from app.backend.music_director.models import (
    ArrangementPlan,
    CreateProjectRequest,
    CreateRunRevisionRequest,
    Critique,
    CreativeBrief,
    CreativeStance,
    GenerationPackage,
    GenerationTake,
    HookDynamicEvidence,
    MusicCompilation,
    MusicDirectionDecision,
    RevisionAssessment,
    RevisionSuggestionDisposition,
    RunError,
    RunPreflightConfirmation,
    RunRevisionPreflightRequest,
    SelectRunRequest,
    SoundPlan,
    StartRunRequest,
    TakeEvaluation,
    UnderstandingAndDirection,
    CreateUserRevisionRequest,
    UserRevisionPreflightRequest,
)
from app.backend.music_director.quality import contains_named_existing_work_reference
from app.backend.music_director.repository import JsonProjectRepository
from app.backend.music_director.service import InvalidRunStateError, MusicDirectorService
from app.backend.music_director.take_feedback import TakeFeedbackSelection


def _source() -> CreateProjectRequest:
    return CreateProjectRequest(
        title="迟到的信号",
        inspiration="城市噪声退去后，远处一束微弱暖光仍然保持克制",
        creation_mode="screen_score",
        intent="原创叙事音乐",
        vocals="instrumental",
        target_duration_seconds=60,
    )


def _result(output):
    return SimpleNamespace(
        final_output=output,
        context_wrapper=SimpleNamespace(
            usage=SimpleNamespace(requests=1, input_tokens=20, output_tokens=10)
        ),
    )


def _confirmation(preflight) -> RunPreflightConfirmation:
    return RunPreflightConfirmation(
        preflight_id=preflight.preflight_id,
        source_revision=preflight.source_revision,
        compiled_at=preflight.compiled_at,
        work_order_sha256=preflight.work_order_sha256,
    )


def _has_task_mode(prompt: str, expected: str) -> bool:
    """Inspect nested compiled stage JSON without coupling tests to whitespace."""

    def contains(value: object) -> bool:
        if isinstance(value, str):
            try:
                return contains(json.loads(value))
            except json.JSONDecodeError:
                return False
        if isinstance(value, dict):
            return value.get("task_mode") == expected or any(
                contains(item) for item in value.values()
            )
        if isinstance(value, list):
            return any(contains(item) for item in value)
        return False

    return contains(json.loads(prompt))

def _assessment(baseline, instruction: str | None) -> RevisionAssessment:
    dispositions: list[RevisionSuggestionDisposition] = []
    for suggestion in baseline.critique.risks:
        dispositions.append(
            RevisionSuggestionDisposition(
                suggestion=suggestion,
                source="risk",
                status="addressed",
                rationale="优化后的结构与提示词已给出具体文字调整",
                text_evidence=["revised arrangement", "revised generation package"],
            )
        )
    for suggestion in baseline.critique.next_actions:
        dispositions.append(
            RevisionSuggestionDisposition(
                suggestion=suggestion,
                source="next_action",
                status="deferred",
                rationale="此项需要真实试听或人工决定，文本方向不能代替验证",
            )
        )
    if instruction:
        dispositions.append(
            RevisionSuggestionDisposition(
                suggestion=instruction,
                source="user_instruction",
                status="addressed",
                rationale="用户的附加要求已进入新版结构和声音方向",
                text_evidence=["revised music direction"],
            )
        )
    return RevisionAssessment(
        dispositions=dispositions,
        unresolved_items=list(baseline.critique.next_actions),
        summary="文字方向已完成一轮优化；试听类问题继续保留给人工验证",
    )


def _understanding(baseline) -> UnderstandingAndDirection:
    return UnderstandingAndDirection(
        creative_brief=baseline.creative_brief,
        creative_stance=CreativeStance(
            mode="user_directed",
            observed_evidence=["用户项目描述：城市噪声退去后的暖光。"],
            agent_proposal="Agent 提案：以克制的空间推进承接这条线索。",
            must_preserve=["保留用户写明的克制感与原创叙事目标。"],
            must_avoid=["不把模型的创作提案伪装成用户事实。"],
        ),
        music_direction=MusicDirectionDecision(
            emotion_profile=baseline.emotion_profile,
            music_dna=baseline.music_dna,
        ),
    )


def _compilation(
    baseline,
    *,
    generation_package: GenerationPackage | None = None,
) -> MusicCompilation:
    return MusicCompilation(
        song_plan=baseline.song_plan,
        arrangement=ArrangementPlan(sections=baseline.arrangement),
        vocal_design=baseline.vocal_design,
        sound_plan=baseline.sound_plan,
        generation_package=generation_package or baseline.generation_package,
    )


def test_critic_revision_creates_lineage_and_uses_complete_parent_context(
    tmp_path: Path,
) -> None:
    prompts: list[tuple[str, str]] = []
    baseline_holder: dict[str, object] = {}

    async def runner(agent, prompt):
        prompts.append((agent.name, prompt))
        baseline = baseline_holder["outputs"]
        values = {
            UnderstandingAndDirection: _understanding(baseline),
            MusicCompilation: _compilation(baseline),
            CreativeBrief: baseline.creative_brief,
            MusicDirectionDecision: MusicDirectionDecision(
                emotion_profile=baseline.emotion_profile,
                music_dna=baseline.music_dna,
            ),
            ArrangementPlan: ArrangementPlan(sections=baseline.arrangement),
            SoundPlan: baseline.sound_plan,
            GenerationPackage: baseline.generation_package,
            Critique: baseline.critique.model_copy(
                update={
                    "overall_score": min(100, baseline.critique.overall_score + 5),
                    "risks": ["仍需人工听证真实动态"],
                    "next_actions": ["试听后决定是否保留结尾留白"],
                }
            ),
            RevisionAssessment: _assessment(
                baseline,
                "降低过早出现暖色信号的风险，同时保留空间感",
            ),
        }
        return _result(values[agent.output_type])

    service = MusicDirectorService(
        JsonProjectRepository(tmp_path / "projects"),
        deepseek_engine=DeepSeekAgentEngine(runner=runner),
        # Tests must not inherit a locally configured MiniMax key and turn a
        # revision assertion into a real network request.  The creative route
        # uses MiniMax as its primary provider, so inject the same deterministic
        # runner on that provider as well.
        minimax_m3_engine=MiniMaxM3AgentEngine(runner=runner),
    )
    project = service.create_project(_source())
    parent_queued = service.create_run(project.id, StartRunRequest(engine="heuristic"))
    parent = asyncio.run(service.execute_run(project.id, parent_queued.id))
    assert parent.status == "SUCCEEDED"
    baseline_holder["outputs"] = parent.outputs
    service.select_run(
        project.id,
        SelectRunRequest(run_id=parent.id, reason="保留这个方向作为优化基线"),
    )

    queued = service.create_run_revision(
        project.id,
        parent.id,
        CreateRunRevisionRequest(
            instruction="降低过早出现暖色信号的风险，同时保留空间感"
        ),
    )

    assert queued.id != parent.id
    assert queued.status == "QUEUED"
    assert queued.engine == "creative_agent"
    assert queued.run_purpose == "critic_refinement"
    assert queued.parent_run_id == parent.id
    assert queued.revision_number == 2
    assert queued.revision_context_sha256 is not None
    assert service.get_run(parent.id).outputs == parent.outputs

    revised = asyncio.run(service.execute_run(project.id, queued.id))
    restored = service.get_project(project.id)

    assert revised.status == "SUCCEEDED"
    assert revised.parent_run_id == parent.id
    assert revised.revision_number == 2
    assert revised.revision_reason == "降低过早出现暖色信号的风险，同时保留空间感"
    assert len(restored.runs) == 2
    assert restored.generation_jobs == []
    assert restored.takes == []
    assert restored.selected_run_id == revised.id
    assert restored.runs[0].id == parent.id
    assert restored.runs[0].outputs == parent.outputs
    assert revised.outputs.generation_package is not None
    provider_text = "\n".join(
        [
            revised.outputs.generation_package.prompt_zh,
            revised.outputs.generation_package.prompt_en,
        ]
    )
    assert not contains_named_existing_work_reference(provider_text)
    assert revised.outputs.revision_assessment is not None
    assert revised.revision_dispositions
    assert all(
        item.source != "risk" or item.status == "addressed"
        for item in revised.revision_dispositions
    )
    assert revised.revision_unresolved_items == parent.outputs.critique.next_actions
    assert prompts
    assert all(_has_task_mode(prompt, "critic_directed_revision") for _, prompt in prompts)
    assert all(parent.id in prompt for _, prompt in prompts)
    assert all("risks_to_resolve" in prompt for _, prompt in prompts)
    assert all("next_actions_to_apply" in prompt for _, prompt in prompts)

    sibling = service.create_run_revision(
        project.id,
        parent.id,
        CreateRunRevisionRequest(instruction="探索另一个更冷的结尾候选"),
    )
    assert sibling.parent_run_id == parent.id
    assert sibling.revision_number == 3


def test_listening_feedback_revision_works_without_parent_critic(
    tmp_path: Path,
) -> None:
    prompts: list[str] = []
    baseline_holder: dict[str, object] = {}
    instruction_holder: dict[str, str] = {}

    async def runner(agent, prompt):
        prompts.append(prompt)
        baseline = baseline_holder["outputs"]
        instruction = instruction_holder["instruction"]
        values = {
            UnderstandingAndDirection: _understanding(baseline),
            MusicCompilation: _compilation(baseline),
            CreativeBrief: baseline.creative_brief,
            MusicDirectionDecision: MusicDirectionDecision(
                emotion_profile=baseline.emotion_profile,
                music_dna=baseline.music_dna,
            ),
            ArrangementPlan: ArrangementPlan(sections=baseline.arrangement),
            SoundPlan: baseline.sound_plan,
            GenerationPackage: baseline.generation_package,
            Critique: Critique(
                overall_score=80,
                dimensions={"text_direction": 80},
                strengths=["保留原主题与空间感"],
                risks=["真实动态改善仍需试听"],
                next_actions=["生成后对比副歌与主歌能量差"],
                human_review_questions=["新版是否比原版更有起伏？"],
            ),
            RevisionAssessment: RevisionAssessment(
                dispositions=[
                    RevisionSuggestionDisposition(
                        suggestion=instruction,
                        source="user_instruction",
                        status="addressed",
                        rationale="新版文字方案只修改了所选试听实验对应的变量",
                        text_evidence=["revised arrangement", "revised generation package"],
                    )
                ],
                unresolved_items=["真实听感改善必须在下一次音频生成后比较"],
                summary="已完成试听反馈驱动的文字方案修订，未声称音频已经改善",
            ),
        }
        return _result(values[agent.output_type])

    service = MusicDirectorService(
        JsonProjectRepository(tmp_path / "projects"),
        deepseek_engine=DeepSeekAgentEngine(runner=runner),
        minimax_m3_engine=MiniMaxM3AgentEngine(runner=runner),
    )
    project = service.create_project(_source())
    parent_queued = service.create_run(project.id, StartRunRequest(engine="heuristic"))
    parent = asyncio.run(service.execute_run(project.id, parent_queued.id))

    take_id = "take-with-listening-feedback"

    def remove_critic_and_add_evaluated_take(latest):
        for index, candidate in enumerate(latest.runs):
            if candidate.id != parent.id:
                continue
            stripped = candidate.model_copy(
                update={
                    "outputs": candidate.outputs.model_copy(
                        update={"critique": None}
                    )
                }
            )
            latest.runs[index] = stripped
            baseline_holder["outputs"] = stripped.outputs
            break
        latest.takes.append(
            GenerationTake(
                id=take_id,
                project_id=latest.id,
                run_id=parent.id,
                filename="evaluated.mp3",
                relative_path=f"{latest.id}/evaluated.mp3",
                sha256="a" * 64,
                mime_type="audio/mpeg",
                size_bytes=1024,
                duration_seconds=60,
                provider="test fixture",
                imported_at=datetime.now(timezone.utc),
                evaluation=TakeEvaluation(
                    score=3,
                    reason="副歌有记忆点，但整体太平，情绪不够饱满",
                    created_at=datetime.now(timezone.utc),
                ),
            )
        )

    service.repository.mutate(project.id, remove_critic_and_add_evaluated_take)

    with pytest.raises(
        InvalidRunStateError,
        match="Critic optimization requires the parent Critic output",
    ):
        service.preview_run_revision(
            project.id,
            parent.id,
            RunRevisionPreflightRequest(instruction="普通 Critic 优化仍保持严格校验"),
        )

    proposal = service.get_take_feedback_proposal(take_id)
    custom_instruction = (
        "保留副歌旋律与钢琴动机，只把主歌到副歌的能量层次拉开，不改写歌词"
    )
    selection = TakeFeedbackSelection(
        proposal_sha256=proposal.proposal_sha256,
        custom_instruction=custom_instruction,
    )
    preflight = service.preview_take_feedback_revision(take_id, selection)
    assert preflight.run_purpose == "take_feedback_refinement"
    assert "真实试听评价" in preflight.effect_boundary

    queued = service.create_take_feedback_revision(
        take_id,
        selection,
        preflight=_confirmation(preflight),
    )
    assert queued.run_purpose == "take_feedback_refinement"
    assert queued.parent_run_id == parent.id
    assert queued.revision_basis is not None
    assert queued.revision_basis.basis_type == "take_feedback_refinement"
    assert queued.revision_basis.critic_basis is None
    assert (
        queued.revision_basis.take_feedback_basis.selected_experiment.id
        == "custom-user-instruction"
    )
    assert queued.revision_basis.take_feedback_basis.selected_experiment.change == (
        custom_instruction,
    )
    assert queued.revision_basis.take_feedback_basis.selection_sha256 is not None
    assert (
        queued.revision_basis.evidence_boundary
        == "USER_LISTENING_FEEDBACK_PRIMARY_CRITIC_OPTIONAL"
    )
    instruction_holder["instruction"] = queued.revision_instruction or ""

    revised = asyncio.run(service.execute_run(project.id, queued.id))
    persisted = service.get_project(project.id)

    assert revised.status == "SUCCEEDED"
    assert revised.outputs.revision_assessment is not None
    assert persisted.generation_jobs == []
    assert len(persisted.takes) == 1
    assert prompts
    assert all(_has_task_mode(prompt, "listening_feedback_revision") for prompt in prompts)
    assert all('"take_feedback"' in prompt for prompt in prompts)
    assert all('"critic_focus"' not in prompt for prompt in prompts)


def test_listening_feedback_keeps_existing_parent_critic_as_optional_reference(
    tmp_path: Path,
) -> None:
    async def unused_runner(agent, prompt):
        raise AssertionError("creating the text revision must not execute the Agent")

    service = MusicDirectorService(
        JsonProjectRepository(tmp_path / "projects"),
        deepseek_engine=DeepSeekAgentEngine(runner=unused_runner),
        minimax_m3_engine=MiniMaxM3AgentEngine(runner=unused_runner),
    )
    project = service.create_project(_source())
    parent_queued = service.create_run(project.id, StartRunRequest(engine="heuristic"))
    parent = asyncio.run(service.execute_run(project.id, parent_queued.id))

    take_id = "take-with-critic-and-feedback"

    def add_evaluated_take(latest):
        latest.takes.append(
            GenerationTake(
                id=take_id,
                project_id=latest.id,
                run_id=parent.id,
                filename="evaluated.mp3",
                relative_path=f"{latest.id}/evaluated.mp3",
                sha256="b" * 64,
                mime_type="audio/mpeg",
                size_bytes=1024,
                duration_seconds=60,
                provider="test fixture",
                imported_at=datetime.now(timezone.utc),
                evaluation=TakeEvaluation(
                    score=3,
                    reason="主旋律成立，但段落之间的能量变化还不够清楚",
                    created_at=datetime.now(timezone.utc),
                ),
            )
        )

    service.repository.mutate(project.id, add_evaluated_take)
    proposal = service.get_take_feedback_proposal(take_id)
    selection = TakeFeedbackSelection(
        proposal_sha256=proposal.proposal_sha256,
        selected_experiment_ids=(proposal.experiments[0].id,),
    )
    preflight = service.preview_take_feedback_revision(take_id, selection)
    queued = service.create_take_feedback_revision(
        take_id,
        selection,
        preflight=_confirmation(preflight),
    )

    assert queued.revision_basis is not None
    assert queued.revision_basis.basis_type == "take_feedback_refinement"
    assert queued.revision_basis.critic_basis is not None
    assert (
        queued.revision_basis.evidence_boundary
        == "TEXT_CRITIC_AND_USER_LISTENING_FEEDBACK_SEPARATE"
    )


def test_user_plan_revision_runs_without_parent_critic_and_never_generates_music(
    tmp_path: Path,
) -> None:
    """A plan edit is user-owned, even when an older baseline has no Critic."""

    baseline_holder: dict[str, object] = {}
    prompts: list[str] = []

    async def runner(agent, prompt):
        prompts.append(prompt)
        baseline = baseline_holder["outputs"]
        revised_brief = baseline.creative_brief.model_copy(
            update={
                "narrative": baseline.creative_brief.narrative
                + " 中段用一次短暂收束后的推进，让这份留白更有方向。"
            }
        )
        revised_arrangement = [
            baseline.arrangement[0].model_copy(
                update={
                    "energy": min(1.0, baseline.arrangement[0].energy + 0.12),
                    "sound_actions": [
                        *baseline.arrangement[0].sound_actions,
                        "在结尾收束后加入一次短暂推进",
                    ],
                }
            ),
            *baseline.arrangement[1:],
        ]
        values = {
            UnderstandingAndDirection: UnderstandingAndDirection(
                creative_brief=revised_brief,
                creative_stance=CreativeStance(
                    mode="user_directed",
                    observed_evidence=["用户修订指令：中段收束后需要推进。"],
                    agent_proposal="Agent 提案：在保持留白的前提下加入一次短暂推进。",
                    must_preserve=["保留父方案的克制与留白。"],
                    must_avoid=["不把修订提案写成已经听到音频的结论。"],
                ),
                music_direction=MusicDirectionDecision(
                    emotion_profile=baseline.emotion_profile,
                    music_dna=baseline.music_dna,
                ),
            ),
            MusicCompilation: _compilation(baseline).model_copy(
                update={
                    "arrangement": ArrangementPlan(sections=revised_arrangement),
                    "hook_dynamic": HookDynamicEvidence(
                        hook_entry_section="Narrative Turn",
                        hook_return_section="Conflict Field",
                        contrast_section="Afterimage",
                        contrast_mechanism="结尾收束并保留空间后，再用短暂推进形成对比。",
                        release_mechanism="推进段恢复核心动机与中层声部，但继续保持克制。",
                    ),
                }
            ),
            CreativeBrief: baseline.creative_brief,
            MusicDirectionDecision: MusicDirectionDecision(
                emotion_profile=baseline.emotion_profile,
                music_dna=baseline.music_dna,
            ),
            ArrangementPlan: ArrangementPlan(sections=revised_arrangement),
            SoundPlan: baseline.sound_plan,
            GenerationPackage: baseline.generation_package,
            Critique: Critique(
                overall_score=78,
                dimensions={"text_direction": 78},
                strengths=["保留克制的城市空间感"],
                risks=["真实听感仍须由用户试听确认"],
                next_actions=["生成后比较段落推进是否更清晰"],
                human_review_questions=["新版是否更接近用户要的推进感？"],
            ),
            RevisionAssessment: RevisionAssessment(
                dispositions=[
                    RevisionSuggestionDisposition(
                        suggestion="让中段推进更明确，但不要丢掉留白",
                        source="user_instruction",
                        status="addressed",
                        rationale="用户修改已具体写入新版段落与声音方案",
                        text_evidence=["revised arrangement", "revised generation package"],
                    )
                ],
                unresolved_items=["真实听感只能在生成后由用户确认"],
                summary="已按用户修改建立新文字方案，未声称已经听到成品。",
            ),
        }
        return _result(values[agent.output_type])

    service = MusicDirectorService(
        JsonProjectRepository(tmp_path / "projects"),
        deepseek_engine=DeepSeekAgentEngine(runner=runner),
        minimax_m3_engine=MiniMaxM3AgentEngine(runner=runner),
    )
    project = service.create_project(_source())
    parent = asyncio.run(
        service.execute_run(
            project.id,
            service.create_run(project.id, StartRunRequest(engine="heuristic")).id,
        )
    )

    def strip_parent_critic(latest):
        parent_run = next(run for run in latest.runs if run.id == parent.id)
        stripped = parent_run.model_copy(
            update={"outputs": parent_run.outputs.model_copy(update={"critique": None})}
        )
        latest.runs[latest.runs.index(parent_run)] = stripped
        baseline_holder["outputs"] = stripped.outputs

    service.repository.mutate(project.id, strip_parent_critic)
    request = UserRevisionPreflightRequest(
        scope="overall",
        instruction="让中段推进更明确，但不要丢掉留白",
    )
    preflight = service.preview_user_revision(project.id, parent.id, request)
    assert preflight.run_purpose == "user_refinement"
    assert "没有创建新 Run" in preflight.effect_boundary

    queued = service.create_user_revision(
        project.id,
        parent.id,
        CreateUserRevisionRequest(**request.model_dump(), preflight=_confirmation(preflight)),
    )
    assert queued.run_purpose == "user_refinement"
    assert queued.revision_basis is not None
    assert queued.revision_basis.scope == "overall"
    assert queued.revision_basis.selection_sha256

    completed = asyncio.run(service.execute_run(project.id, queued.id))
    stored = service.get_project(project.id)
    assert completed.status == "SUCCEEDED"
    assert stored.generation_jobs == []
    assert stored.takes == []
    assert completed.user_revision_effect is not None
    assert "段落编曲" in completed.user_revision_effect.changed_fields
    assert completed.feedback_interpretation is not None
    assert completed.change_manifest is not None
    assert [delta.target_surface for delta in completed.change_manifest.applied] == [
        "arrangement"
    ]
    assert prompts
    assert all(_has_task_mode(prompt, "user_plan_revision") for prompt in prompts)
    assert all('"critic_focus"' not in prompt for prompt in prompts)


def test_user_lyric_revision_freezes_full_replacement_without_charging_or_critic(
    tmp_path: Path,
) -> None:
    async def unused_runner(_agent, _prompt):
        raise AssertionError("creating a user text plan must not execute the Agent")

    service = MusicDirectorService(
        JsonProjectRepository(tmp_path / "projects"),
        deepseek_engine=DeepSeekAgentEngine(runner=unused_runner),
        minimax_m3_engine=MiniMaxM3AgentEngine(runner=unused_runner),
    )
    project = service.create_project(_source())
    parent = asyncio.run(
        service.execute_run(
            project.id,
            service.create_run(project.id, StartRunRequest(engine="heuristic")).id,
        )
    )
    replacement = "[主歌]\n窗外的灯还亮着\n我把告别说得很轻\n\n[副歌]\n别急着忘记这一程"
    request = UserRevisionPreflightRequest(
        scope="lyrics",
        instruction="改成更克制的第一人称叙事，保留这一版的情绪。",
        replacement_lyrics=replacement,
    )
    preflight = service.preview_user_revision(project.id, parent.id, request)
    queued = service.create_user_revision(
        project.id,
        parent.id,
        CreateUserRevisionRequest(**request.model_dump(), preflight=_confirmation(preflight)),
    )
    assert queued.source_snapshot is not None
    assert queued.source_snapshot.lyrics_seed == replacement
    assert queued.source_snapshot.lyrics_fidelity == "preserve_exact"
    assert queued.source_snapshot.vocals == "vocal"
    assert queued.run_purpose == "user_refinement"
    assert service.get_project(project.id).generation_jobs == []


def test_interrupted_legacy_revision_context_resumes_without_hash_drift(
    tmp_path: Path,
) -> None:
    """An append-only revision created before v0.8.1 keeps its exact prompt context."""

    baseline_holder: dict[str, object] = {}
    prompts: list[str] = []
    instruction = "保留冷感空间，同时让结尾更克制"

    async def runner(agent, prompt):
        prompts.append(prompt)
        baseline = baseline_holder["outputs"]
        values = {
            UnderstandingAndDirection: _understanding(baseline),
            MusicCompilation: _compilation(baseline),
            CreativeBrief: baseline.creative_brief,
            MusicDirectionDecision: MusicDirectionDecision(
                emotion_profile=baseline.emotion_profile,
                music_dna=baseline.music_dna,
            ),
            ArrangementPlan: ArrangementPlan(sections=baseline.arrangement),
            SoundPlan: baseline.sound_plan,
            GenerationPackage: baseline.generation_package,
            Critique: baseline.critique,
            RevisionAssessment: _assessment(baseline, instruction),
        }
        return _result(values[agent.output_type])

    service = MusicDirectorService(
        JsonProjectRepository(tmp_path / "projects"),
        deepseek_engine=DeepSeekAgentEngine(runner=runner),
        minimax_m3_engine=MiniMaxM3AgentEngine(runner=runner),
    )
    project = service.create_project(_source())
    parent_queued = service.create_run(
        project.id,
        StartRunRequest(engine="heuristic"),
    )
    parent = asyncio.run(service.execute_run(project.id, parent_queued.id))
    baseline_holder["outputs"] = parent.outputs
    revision = service.create_run_revision(
        project.id,
        parent.id,
        CreateRunRevisionRequest(instruction=instruction),
    )
    legacy_context = service._build_legacy_revision_context(
        parent,
        user_instruction=instruction,
    )
    legacy_sha256 = service._revision_context_sha256(legacy_context)

    def persist_legacy_interruption(latest):
        current = next(run for run in latest.runs if run.id == revision.id)
        latest.runs[latest.runs.index(current)] = current.model_copy(
            update={
                "status": "INTERRUPTED",
                "current_stage": "interrupted_by_restart",
                "revision_context_sha256": legacy_sha256,
                "error": RunError(
                    code="LOCAL_PROCESS_RESTARTED",
                    stage="composer",
                    message="isolated legacy compatibility fixture",
                    retryable=True,
                ),
            }
        )

    service.repository.mutate(project.id, persist_legacy_interruption)
    recovery = service.get_run_recovery(revision.id)
    assert recovery.category == "resumable_failure"
    assert recovery.primary_action == "resume"
    assert recovery.can_resume is True

    resumed = service.resume_run(project.id, revision.id)
    assert resumed.status == "QUEUED"
    assert resumed.revision_context_sha256 == legacy_sha256
    completed = asyncio.run(service.execute_run(project.id, revision.id))

    assert completed.status == "SUCCEEDED"
    assert completed.revision_context_sha256 == legacy_sha256
    assert prompts
    assert all('"context_version"' not in prompt for prompt in prompts)


def test_revision_parent_drift_is_terminal_before_resume_mutates_anything(
    tmp_path: Path,
) -> None:
    async def runner(_agent, _prompt):
        raise AssertionError("invalid continuation must not call the agent")

    service = MusicDirectorService(
        JsonProjectRepository(tmp_path / "projects"),
        deepseek_engine=DeepSeekAgentEngine(runner=runner),
        minimax_m3_engine=MiniMaxM3AgentEngine(runner=runner),
    )
    project = service.create_project(_source())
    parent_queued = service.create_run(
        project.id,
        StartRunRequest(engine="heuristic"),
    )
    parent = asyncio.run(service.execute_run(project.id, parent_queued.id))
    revision = service.create_run_revision(
        project.id,
        parent.id,
        CreateRunRevisionRequest(),
    )

    def drift_parent(latest):
        parent_run = next(run for run in latest.runs if run.id == parent.id)
        child = next(run for run in latest.runs if run.id == revision.id)
        latest.runs[latest.runs.index(parent_run)] = parent_run.model_copy(
            update={"status": "FAILED"}
        )
        latest.runs[latest.runs.index(child)] = child.model_copy(
            update={
                "status": "INTERRUPTED",
                "current_stage": "interrupted_by_restart",
            }
        )

    service.repository.mutate(project.id, drift_parent)
    project_path = service.repository.root / f"{project.id}.json"
    before = project_path.read_bytes()
    recovery = service.get_run_recovery(revision.id)

    assert recovery.category == "terminal_failure"
    assert recovery.primary_action == "start_new_run"
    assert recovery.can_resume is False
    with pytest.raises(InvalidRunStateError, match="SUCCEEDED parent"):
        service.resume_run(project.id, revision.id)
    assert project_path.read_bytes() == before


def test_critic_revision_rejects_an_unfinished_parent(tmp_path: Path) -> None:
    async def runner(_agent, _prompt):
        raise AssertionError("revision engine must not run during local validation")

    service = MusicDirectorService(
        JsonProjectRepository(tmp_path / "projects"),
        deepseek_engine=DeepSeekAgentEngine(runner=runner),
        minimax_m3_engine=MiniMaxM3AgentEngine(runner=runner),
    )
    project = service.create_project(_source())
    queued_parent = service.create_run(
        project.id,
        StartRunRequest(engine="heuristic"),
    )

    with pytest.raises(InvalidRunStateError, match="SUCCEEDED parent"):
        service.create_run_revision(
            project.id,
            queued_parent.id,
            CreateRunRevisionRequest(),
        )


def test_revision_with_named_work_in_provider_prompt_fails_closed(
    tmp_path: Path,
) -> None:
    baseline_holder: dict[str, object] = {}

    async def runner(agent, _prompt):
        baseline = baseline_holder["outputs"]
        named_work_package = baseline.generation_package.model_copy(
            update={
                "prompt_zh": "参考《银翼杀手》的配乐风格，写成克制的音乐",
                "prompt_en": 'Inspired by "Blade Runner", make a restrained score',
            }
        )
        values = {
            UnderstandingAndDirection: _understanding(baseline),
            MusicCompilation: _compilation(
                baseline,
                generation_package=named_work_package,
            ),
            CreativeBrief: baseline.creative_brief,
            MusicDirectionDecision: MusicDirectionDecision(
                emotion_profile=baseline.emotion_profile,
                music_dna=baseline.music_dna,
            ),
            ArrangementPlan: ArrangementPlan(sections=baseline.arrangement),
            SoundPlan: baseline.sound_plan,
            GenerationPackage: named_work_package,
            Critique: baseline.critique,
            RevisionAssessment: _assessment(baseline, None),
        }
        return _result(values[agent.output_type])

    service = MusicDirectorService(
        JsonProjectRepository(tmp_path / "projects"),
        deepseek_engine=DeepSeekAgentEngine(runner=runner),
        minimax_m3_engine=MiniMaxM3AgentEngine(runner=runner),
    )
    project = service.create_project(_source())
    parent_queued = service.create_run(project.id, StartRunRequest(engine="heuristic"))
    parent = asyncio.run(service.execute_run(project.id, parent_queued.id))
    baseline_holder["outputs"] = parent.outputs
    queued = service.create_run_revision(
        project.id,
        parent.id,
        CreateRunRevisionRequest(),
    )

    failed_review = asyncio.run(service.execute_run(project.id, queued.id))
    restored = service.get_project(project.id)

    assert failed_review.status == "NEEDS_REVIEW"
    assert failed_review.error is not None
    assert failed_review.error.code == "QUALITY_REVIEW_REQUIRED"
    assert "named_existing_work_reference_instruction" in failed_review.error.message
    assert "银翼杀手" in failed_review.outputs.generation_package.prompt_zh
    assert restored.runs[0].outputs == parent.outputs
    assert restored.generation_jobs == []
    assert restored.takes == []


def test_revision_api_returns_a_new_pollable_direction_run(tmp_path: Path) -> None:
    baseline_holder: dict[str, object] = {}
    instruction = "让结尾更克制，并落实 Critic 的下一步建议"

    async def runner(agent, _prompt):
        baseline = baseline_holder["outputs"]
        values = {
            UnderstandingAndDirection: _understanding(baseline),
            MusicCompilation: _compilation(baseline),
            CreativeBrief: baseline.creative_brief,
            MusicDirectionDecision: MusicDirectionDecision(
                emotion_profile=baseline.emotion_profile,
                music_dna=baseline.music_dna,
            ),
            ArrangementPlan: ArrangementPlan(sections=baseline.arrangement),
            SoundPlan: baseline.sound_plan,
            GenerationPackage: baseline.generation_package,
            Critique: baseline.critique,
            RevisionAssessment: _assessment(baseline, instruction),
        }
        return _result(values[agent.output_type])

    original_service = main.service
    main.service = MusicDirectorService(
        JsonProjectRepository(tmp_path / "projects"),
        deepseek_engine=DeepSeekAgentEngine(runner=runner),
        minimax_m3_engine=MiniMaxM3AgentEngine(runner=runner),
    )
    try:
        project = main.service.create_project(_source())
        parent_queued = main.service.create_run(
            project.id, StartRunRequest(engine="heuristic")
        )
        parent = asyncio.run(
            main.service.execute_run(project.id, parent_queued.id)
        )
        baseline_holder["outputs"] = parent.outputs

        with TestClient(main.app) as client:
            preview_response = client.post(
                f"/api/projects/{project.id}/runs/{parent.id}/revisions/preflight",
                json={
                    "engine": "deepseek",
                    "instruction": instruction,
                },
            )
            assert preview_response.status_code == 200
            preview = preview_response.json()
            assert preview["run_purpose"] == "critic_refinement"
            assert preview["parent_run_id"] == parent.id
            response = client.post(
                f"/api/projects/{project.id}/runs/{parent.id}/revisions",
                json={
                    "engine": "deepseek",
                    "instruction": instruction,
                    "preflight": {
                        "preflight_id": preview["preflight_id"],
                        "source_revision": preview["source_revision"],
                        "compiled_at": preview["compiled_at"],
                        "work_order_sha256": preview["work_order_sha256"],
                    },
                },
            )
            assert response.status_code == 202
            queued = response.json()
            assert queued["id"] != parent.id
            assert queued["run_purpose"] == "critic_refinement"
            assert queued["parent_run_id"] == parent.id
            assert queued["revision_number"] == 2
            assert queued["status"] in {"QUEUED", "RUNNING"}

            for _ in range(100):
                current = client.get(f"/api/runs/{queued['id']}").json()
                if current["status"] not in {"QUEUED", "RUNNING"}:
                    break
                time.sleep(0.01)
            assert current["status"] == "SUCCEEDED"
            assert current["parent_run_id"] == parent.id
            assert current["revision_dispositions"]
    finally:
        main.service = original_service
