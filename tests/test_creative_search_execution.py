import asyncio
import json
import time
from pathlib import Path
from types import SimpleNamespace

from app.backend.music_director.deepseek_engine import DeepSeekAgentEngine
from app.backend.music_director.director import HeuristicMusicEngine
from app.backend.music_director.eleven_music_adapter import ElevenMusicAdapter
from app.backend.music_director.minimax_music_adapter import MiniMaxMusicAdapter
from app.backend.music_director.minimax_m3_engine import MiniMaxM3AgentEngine
from app.backend.music_director.models import (
    ArrangementPlan,
    CreateGenerationJobRequest,
    CreateProjectRequest,
    CreateSearchRoundRequest,
    CreativeBrief,
    CreativeStance,
    Critique,
    GenerationPackage,
    MusicCompilation,
    MusicDirectionDecision,
    SelectRunRequest,
    SoundPlan,
    UnderstandingAndDirection,
)
from app.backend.music_director.mureka_music_adapter import MurekaMusicAdapter
from app.backend.music_director.repository import JsonProjectRepository
from app.backend.music_director.service import MusicDirectorService
from app.backend.music_director.stable_audio_adapter import StableAudioAdapter
from app.backend.music_director.sunoapi_adapter import SunoApiAdapter


def _source() -> CreateProjectRequest:
    return CreateProjectRequest(
        title="四向创意搜索",
        inspiration="同一个克制但有内在推进力的主题，需要四个真正不同的完整器乐方向",
        creation_mode="instrumental_music",
        intent="原创器乐作品",
        vocals="instrumental",
        target_duration_seconds=60,
    )


def _role_from_prompt(prompt: str) -> str:
    payload = json.loads(prompt)
    return payload["creative_search_context"]["role"]


def _role_outputs(*, preserve_prompt_projection: bool = True):
    base = HeuristicMusicEngine().direct(
        "00000000-0000-0000-0000-000000000061",
        _source(),
    ).outputs
    settings = {
        "core": {
            "bpm": 82,
            "key_mode": "D minor",
            "meter": "4/4",
            "instrumentation": ["felt piano", "cello", "soft pulse"],
            "texture": ["restrained layers", "warm decay"],
            "mix": "intimate center with a narrow halo",
        },
        "counterfactual": {
            "bpm": 108,
            "key_mode": "F Lydian",
            "meter": "3/4",
            "instrumentation": ["plucked strings", "hand percussion", "bass clarinet"],
            "texture": ["dry attacks", "asymmetric gaps"],
            "mix": "wide dry foreground with abrupt depth cuts",
        },
        "minimal": {
            "bpm": 64,
            "key_mode": "A Dorian",
            "meter": "5/4",
            "instrumentation": ["prepared piano"],
            "texture": ["single-line negative space"],
            "mix": "mono-near field with long silent tails",
        },
        "wildcard": {
            "bpm": 126,
            "key_mode": "C Phrygian",
            "meter": "7/8",
            "instrumentation": ["granular bells", "frame drum", "muted brass", "sub drone"],
            "texture": ["granular swarms", "hard spectral pivots"],
            "mix": "rotating perimeter against a fixed low-frequency center",
        },
    }
    outputs = {}
    for role, values in settings.items():
        music_dna = base.music_dna.model_copy(
            update={
                "bpm": values["bpm"],
                "key_mode": values["key_mode"],
                "meter": values["meter"],
                "instrumentation": values["instrumentation"],
                "texture": values["texture"],
                "mix_perspective": values["mix"],
                "dynamic_arc": f"{role} dynamic mechanism",
            }
        )
        arrangement = [
            section.model_copy(
                update={
                    "name": f"{role}-{index + 1}",
                    "narrative_function": f"{role} structural function {index + 1}",
                    "energy": min(1.0, 0.15 + index * 0.25 + list(settings).index(role) * 0.05),
                    "sound_actions": [f"{role} action {index + 1}"],
                }
            )
            for index, section in enumerate(base.arrangement)
        ]
        sound_plan = base.sound_plan.model_copy(
            update={
                "spatial_strategy": values["mix"],
                "dynamic_strategy": f"{role} production dynamics",
                "mix_notes": [f"preserve the {role} depth mechanism"],
            }
        )
        package = base.generation_package.model_copy(
            update={
                "prompt_zh": f"原创 {role} 器乐方向，结构、节奏、配器和制作均按已批准方案执行。",
                "prompt_en": (
                    f"Original {role} instrumental direction. "
                    f"{values['bpm']} BPM, {values['meter']}, {values['key_mode']}. "
                    f"Instrumentation: {', '.join(values['instrumentation'])}. "
                    f"Texture: {', '.join(values['texture'])}; {values['mix']}. "
                    f"Structure: {', '.join(section.name for section in arrangement)}."
                    if preserve_prompt_projection
                    else f"Original {role} instrumental direction."
                ),
            }
        )
        outputs[role] = base.model_copy(
            update={
                "creative_brief": base.creative_brief.model_copy(
                    update={"emotional_thesis": f"{role} structural thesis"}
                ),
                "music_dna": music_dna,
                "arrangement": arrangement,
                "sound_plan": sound_plan,
                "generation_package": package,
            }
        )
    return outputs


def _result(output, *, input_tokens: int = 20, output_tokens: int = 10):
    return SimpleNamespace(
        final_output=output,
        context_wrapper=SimpleNamespace(
            usage=SimpleNamespace(
                requests=1,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
            )
        ),
    )


def _service(
    tmp_path: Path,
    *,
    fail_once_role: str | None = None,
    preserve_prompt_projection: bool = True,
    usage_input_tokens: int = 20,
    usage_output_tokens: int = 10,
):
    outputs = _role_outputs(preserve_prompt_projection=preserve_prompt_projection)
    failures = {fail_once_role: 1} if fail_once_role else {}

    async def runner(agent, prompt):
        role = _role_from_prompt(prompt)
        if agent.name == "Understanding & Direction" and failures.get(role, 0):
            failures[role] -= 1
            raise RuntimeError(f"controlled {role} failure")
        selected = outputs[role]
        values = {
            UnderstandingAndDirection: UnderstandingAndDirection(
                creative_brief=selected.creative_brief,
                creative_stance=CreativeStance(
                    mode="user_directed",
                    observed_evidence=["用户项目描述：同一主题需要四个不同器乐方向。"],
                    agent_proposal=f"Agent 提案：以 {role} 的结构差异发展该方向。",
                    must_preserve=["保留用户要求的原创器乐与结构差异。"],
                    must_avoid=["不把探索角色当成来源事实或既有作品模仿。"],
                ),
                music_direction=MusicDirectionDecision(
                    emotion_profile=selected.emotion_profile,
                    music_dna=selected.music_dna,
                ),
            ),
            MusicCompilation: MusicCompilation(
                song_plan=selected.song_plan,
                arrangement=ArrangementPlan(sections=selected.arrangement),
                vocal_design=selected.vocal_design,
                sound_plan=selected.sound_plan,
                generation_package=selected.generation_package,
            ),
            CreativeBrief: selected.creative_brief,
            MusicDirectionDecision: MusicDirectionDecision(
                emotion_profile=selected.emotion_profile,
                music_dna=selected.music_dna,
            ),
            ArrangementPlan: ArrangementPlan(sections=selected.arrangement),
            SoundPlan: selected.sound_plan,
            GenerationPackage: selected.generation_package,
            Critique: selected.critique,
        }
        return _result(
            values[agent.output_type],
            input_tokens=usage_input_tokens,
            output_tokens=usage_output_tokens,
        )

    return MusicDirectorService(
        JsonProjectRepository(tmp_path / "projects"),
        deepseek_engine=DeepSeekAgentEngine(model="controlled-test", runner=runner),
        minimax_m3_engine=MiniMaxM3AgentEngine(model="controlled-test", runner=runner),
        # Creative Search only compiles local provider projections.  Supplying
        # in-memory readers keeps this unit suite independent of macOS
        # Keychain and guarantees it cannot prompt for or read a real key.
        eleven_music_adapter=ElevenMusicAdapter(credential_reader=lambda: "test-key"),
        minimax_music_adapter=MiniMaxMusicAdapter(credential_reader=lambda: "test-key"),
        mureka_music_adapter=MurekaMusicAdapter(credential_reader=lambda: "test-key"),
        stable_audio_adapter=StableAudioAdapter(credential_reader=lambda: "test-key"),
        sunoapi_adapter=SunoApiAdapter(credential_reader=lambda: "test-key"),
    )


def test_four_roles_execute_sequentially_and_pass_all_pairwise_audits(
    tmp_path: Path,
) -> None:
    service = _service(tmp_path)
    project = service.create_project(_source())
    search_round = service.create_search_round(project.id, CreateSearchRoundRequest())

    assert search_round.status == "READY"
    assert service.get_project(project.id).runs == []
    completed = asyncio.run(service.execute_search_round(project.id, search_round.id))
    restored = service.get_project(project.id)

    assert completed.status == "COMPLETED"
    assert completed.quality_audit.status == "PASSED"
    assert completed.blind_review_state == "READY"
    assert completed.integration is not None
    assert [item.role for item in completed.integration.candidates] == [
        "core",
        "counterfactual",
        "minimal",
        "wildcard",
    ]
    assert len(completed.integration.unresolved_tensions) == 6
    assert "Do not average" in completed.integration.selection_rule
    assert [item.role for item in completed.role_executions] == [
        "core",
        "counterfactual",
        "minimal",
        "wildcard",
    ]
    assert all(item.status == "SUCCEEDED" for item in completed.role_executions)
    assert len(restored.runs) == 4
    assert [run.search_role for run in restored.runs] == completed.roles_required
    assert all(run.search_round_id == completed.id for run in restored.runs)
    assert len(completed.quality_audit.pairwise) == 6
    assert all(item.passed for item in completed.quality_audit.pairwise)
    assert all(
        len(item.differing_dimensions) >= 3
        for item in completed.quality_audit.pairwise
    )
    assert {item.status for item in completed.quality_audit.provider_projections} == {
        "PROJECTABLE",
        "UNSUPPORTED",
    }
    assert completed.budget_usage.direction_runs_started == 4
    assert completed.budget_usage.agent_requests == 12
    assert completed.budget_usage.total_tokens == 360
    core_run_id = completed.role_executions[0].successful_run_id
    assert core_run_id is not None
    service.select_run(
        project.id,
        SelectRunRequest(run_id=core_run_id, reason="六组两两差异和投影审计均已通过"),
    )
    preflight = service.create_generation_job(
        project.id,
        CreateGenerationJobRequest(
            run_id=core_run_id,
            adapter="eleven_music",
            duration_mode="custom",
            duration_seconds=30,
            max_cost_usd=0.10,
            terms_attested=True,
        ),
    )
    assert preflight.status == "AWAITING_AUTHORIZATION"


def test_partial_failure_preserves_successes_and_resume_appends_a_new_attempt(
    tmp_path: Path,
) -> None:
    service = _service(tmp_path, fail_once_role="wildcard")
    project = service.create_project(_source())
    search_round = service.create_search_round(project.id, CreateSearchRoundRequest())

    partial = asyncio.run(service.execute_search_round(project.id, search_round.id))
    failed_attempt_id = partial.role_executions[-1].attempt_run_ids[-1]

    assert partial.status == "PARTIAL"
    assert [item.status for item in partial.role_executions] == [
        "SUCCEEDED",
        "SUCCEEDED",
        "SUCCEEDED",
        "FAILED",
    ]
    assert service.get_run(failed_attempt_id).status == "FAILED"

    completed = asyncio.run(service.execute_search_round(project.id, search_round.id))
    restored = service.get_project(project.id)
    wildcard = completed.role_executions[-1]

    assert completed.status == "COMPLETED"
    assert wildcard.status == "SUCCEEDED"
    assert len(wildcard.attempt_run_ids) == 2
    assert wildcard.attempt_run_ids[0] == failed_attempt_id
    assert wildcard.successful_run_id == wildcard.attempt_run_ids[1]
    assert len(restored.runs) == 5
    assert service.get_run(failed_attempt_id).status == "FAILED"


def test_budget_pause_preserves_a_successful_direction_for_generation(
    tmp_path: Path,
) -> None:
    service = _service(tmp_path)
    project = service.create_project(_source())
    search_round = service.create_search_round(
        project.id,
        CreateSearchRoundRequest(max_agent_requests=7, max_total_tokens=240_000),
    )

    partial = asyncio.run(service.execute_search_round(project.id, search_round.id))
    core_run_id = partial.role_executions[0].successful_run_id
    assert partial.status == "PARTIAL"
    assert core_run_id is not None
    assert partial.budget_usage.agent_requests == 6
    service.select_run(
        project.id,
        SelectRunRequest(run_id=core_run_id, reason="选择已成功方向，不等待其余探索完成"),
    )

    preflight = service.create_generation_job(
        project.id,
        CreateGenerationJobRequest(
            run_id=core_run_id,
            adapter="eleven_music",
            duration_mode="custom",
            duration_seconds=30,
            max_cost_usd=0.10,
            terms_attested=True,
        ),
    )
    assert preflight.status == "AWAITING_AUTHORIZATION"
    assert partial.quality_audit.status == "NOT_RUN"


def test_request_budget_is_reserved_before_starting_a_role(tmp_path: Path) -> None:
    service = _service(tmp_path)
    project = service.create_project(_source())
    search_round = service.create_search_round(
        project.id,
        CreateSearchRoundRequest(max_agent_requests=4, max_total_tokens=240_000),
    )

    partial = asyncio.run(service.execute_search_round(project.id, search_round.id))

    assert partial.status == "PARTIAL"
    assert partial.budget_usage.agent_requests == 3
    assert partial.budget_usage.direction_runs_started == 1
    assert [item.status for item in partial.role_executions] == [
        "SUCCEEDED",
        "READY",
        "READY",
        "READY",
    ]
    assert len(service.get_project(project.id).runs) == 1


def test_token_budget_stops_within_a_role_before_another_provider_request(
    tmp_path: Path,
) -> None:
    service = _service(
        tmp_path,
        usage_input_tokens=600,
        usage_output_tokens=100,
    )
    project = service.create_project(_source())
    search_round = service.create_search_round(
        project.id,
        CreateSearchRoundRequest(max_agent_requests=32, max_total_tokens=1000),
    )

    partial = asyncio.run(service.execute_search_round(project.id, search_round.id))

    assert partial.status == "PARTIAL"
    assert partial.budget_usage.agent_requests == 2
    assert partial.budget_usage.total_tokens == 1400
    assert partial.role_executions[0].status == "FAILED"
    failed = service.get_run(partial.role_executions[0].attempt_run_ids[-1])
    assert failed.error is not None
    assert "token budget was exceeded" in failed.error.message


def test_search_projection_audit_is_advisory_when_typed_values_are_lost(
    tmp_path: Path,
) -> None:
    service = _service(tmp_path, preserve_prompt_projection=False)
    project = service.create_project(_source())
    search_round = service.create_search_round(project.id, CreateSearchRoundRequest())
    completed = asyncio.run(service.execute_search_round(project.id, search_round.id))
    core_run_id = completed.role_executions[0].successful_run_id

    assert completed.status == "COMPLETED"
    assert completed.quality_audit.status == "PASSED"
    assert core_run_id is not None
    eleven_core = [
        item
        for item in completed.quality_audit.provider_projections
        if item.role == "core" and item.adapter == "eleven_music"
    ]
    assert eleven_core
    assert all(item.status == "UNSUPPORTED" for item in eleven_core)
    service.select_run(
        project.id,
        SelectRunRequest(run_id=core_run_id, reason="保留投影审计证据，但不把搜索评价变成权限关卡"),
    )
    preflight = service.create_generation_job(
        project.id,
        CreateGenerationJobRequest(
            run_id=core_run_id,
            adapter="eleven_music",
            duration_mode="custom",
            duration_seconds=30,
            max_cost_usd=0.10,
            terms_attested=True,
        ),
    )
    assert preflight.status == "AWAITING_AUTHORIZATION"
    assert preflight.projection_contract_status == "FROZEN_INTENT_V2"


def test_restart_marks_running_role_interrupted_and_round_resumable(
    tmp_path: Path,
) -> None:
    service = _service(tmp_path)
    project = service.create_project(_source())
    search_round = service.create_search_round(project.id, CreateSearchRoundRequest())

    project = service.get_project(project.id)
    ready = service._find_search_round(project, search_round.id).model_copy(
        update={"status": "RUNNING"}
    )
    service._replace_search_round(project, ready)
    service.repository.save(project)
    queued = service._queue_search_role_run(project.id, search_round.id, "core")

    recovered = service.recover_interrupted_runs()
    restored = service.get_search_round(search_round.id)

    assert recovered == 2
    assert service.get_run(queued.id).status == "INTERRUPTED"
    assert restored.status == "PARTIAL"
    assert restored.role_executions[0].status == "INTERRUPTED"
    assert restored.completed_at is None


def test_creative_search_api_freezes_then_executes_and_polls(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient
    from app.backend.music_director import main

    original_service = main.service
    main.service = _service(tmp_path)
    try:
        with TestClient(main.app) as client:
            created = client.post(
                "/api/projects",
                json=_source().model_dump(mode="json"),
            )
            assert created.status_code == 201
            project_id = created.json()["id"]

            frozen = client.post(
                f"/api/projects/{project_id}/search-rounds",
                json={"max_agent_requests": 32, "max_total_tokens": 240_000},
            )
            assert frozen.status_code == 201
            assert frozen.json()["status"] == "READY"
            assert client.get(f"/api/projects/{project_id}").json()["runs"] == []

            round_id = frozen.json()["id"]
            started = client.post(f"/api/search-rounds/{round_id}/execute")
            assert started.status_code == 202
            for _ in range(100):
                observed = client.get(f"/api/search-rounds/{round_id}")
                assert observed.status_code == 200
                payload = observed.json()
                if payload["status"] in {"COMPLETED", "FAILED", "PARTIAL", "CANCELLED"}:
                    break
                time.sleep(0.01)
            else:
                raise AssertionError("Creative Search API did not reach a pollable terminal state")

            assert payload["status"] == "COMPLETED"
            assert payload["quality_audit"]["status"] == "PASSED"
            assert client.post(f"/api/search-rounds/{round_id}/resume").status_code == 409
    finally:
        main.service = original_service
        main._search_tasks.clear()
