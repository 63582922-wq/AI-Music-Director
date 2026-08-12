import asyncio
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from threading import Barrier
from types import SimpleNamespace

from app.backend.music_director.agent_engine import OpenAIAgentEngine
from app.backend.music_director.deepseek_engine import DeepSeekAgentEngine
from app.backend.music_director.director import HeuristicMusicEngine
from app.backend.music_director.models import (
    AgentTraceStep,
    ArrangementPlan,
    CreativeStance,
    CreateProjectRequest,
    MusicCompilation,
    MusicDirectionDecision,
    StageAttempt,
    StartRunRequest,
    UnderstandingAndDirection,
)
from app.backend.music_director.repository import JsonProjectRepository
from app.backend.music_director.service import MusicDirectorService, RunConflictError


class Result:
    def __init__(self, output):
        self.final_output = output
        self.context_wrapper = SimpleNamespace(
            usage=SimpleNamespace(requests=1, input_tokens=10, output_tokens=5)
        )


def source() -> CreateProjectRequest:
    return CreateProjectRequest(
        title="Runtime ledger",
        inspiration="一条由近及远的器乐线索，在中段出现反向的空间运动。",
        creation_mode="instrumental_music",
        vocals="instrumental",
        target_duration_seconds=120,
    )


def output_map(request: CreateProjectRequest):
    outputs = HeuristicMusicEngine().direct(
        "00000000-0000-0000-0000-000000000080", request
    ).outputs
    return {
        "Understanding & Direction": UnderstandingAndDirection(
            creative_brief=outputs.creative_brief,
            creative_stance=CreativeStance(
                mode="user_directed",
                observed_evidence=["用户项目描述：由近及远的器乐线索。"],
                agent_proposal="Agent 提案：以反向空间运动形成中段变化。",
                must_preserve=["保留用户指定的器乐用途。"],
                must_avoid=["不把项目描述之外的故事写成事实。"],
            ),
            music_direction=MusicDirectionDecision(
                emotion_profile=outputs.emotion_profile,
                music_dna=outputs.music_dna,
            ),
        ),
        "Music Compiler": MusicCompilation(
            song_plan=outputs.song_plan,
            arrangement=ArrangementPlan(sections=outputs.arrangement),
            vocal_design=outputs.vocal_design,
            sound_plan=outputs.sound_plan,
            generation_package=outputs.generation_package,
        ),
        "Evaluation & Revision": outputs.critique,
    }


def test_first_agent_run_finalizes_after_all_stages_without_a_revision_basis(tmp_path) -> None:
    request = source()
    values = output_map(request)

    async def runner(agent, prompt):
        return Result(values[agent.name])

    service = MusicDirectorService(
        JsonProjectRepository(tmp_path / "projects"),
        deepseek_engine=DeepSeekAgentEngine(runner=runner),
    )
    project = service.create_project(request)
    queued = service.create_run(project.id, StartRunRequest(engine="deepseek"))

    completed = asyncio.run(service.execute_run(project.id, queued.id))

    assert completed.status == "SUCCEEDED"
    assert completed.error is None
    assert completed.current_stage == "human_review"


def test_failed_run_persists_receipt_then_resumes_only_unfinished_stages(tmp_path) -> None:
    request = source()
    values = output_map(request)
    calls: list[str] = []
    compiler_calls = 0

    async def runner(agent, prompt):
        nonlocal compiler_calls
        calls.append(agent.name)
        if agent.name == "Music Compiler":
            compiler_calls += 1
            if compiler_calls <= 2:
                return Result({"unexpected": "field"})
        return Result(values[agent.name])

    repository = JsonProjectRepository(tmp_path / "projects")
    service = MusicDirectorService(
        repository,
        deepseek_engine=DeepSeekAgentEngine(runner=runner),
    )
    project = service.create_project(request)
    queued = service.create_run(project.id, StartRunRequest(engine="deepseek"))

    failed = asyncio.run(service.execute_run(project.id, queued.id))
    persisted_failed = service.get_run(queued.id)

    assert failed.status == "FAILED"
    assert persisted_failed.trace[-1].status == "FAILED"
    assert persisted_failed.trace[-1].completed_at is not None
    assert persisted_failed.stage_attempts[-1].stage_key == "music_compiler"
    assert persisted_failed.stage_attempts[-1].status == "FAILED"
    assert persisted_failed.stage_attempts[-1].usage.requests == 1
    assert persisted_failed.usage.requests == 3
    assert persisted_failed.usage.total_tokens == 45

    resume = service.resume_run(project.id, queued.id)
    assert resume.status == "QUEUED"
    assert resume.resume_count == 1
    assert resume.budget_policy is not None
    assert resume.budget_policy.resume_request_allowance == 2
    assert resume.budget_policy.max_agent_requests == 20
    succeeded = asyncio.run(service.execute_run(project.id, queued.id))

    assert succeeded.status == "SUCCEEDED"
    assert calls.count("Understanding & Direction") == 1
    assert calls.count("Music Compiler") == 3
    assert calls.count("Evaluation & Revision") == 1
    compiler_attempts = [
        attempt
        for attempt in succeeded.stage_attempts
        if attempt.stage_key == "music_compiler"
    ]
    assert [attempt.ordinal for attempt in compiler_attempts] == [1, 2, 3]
    assert [attempt.status for attempt in compiler_attempts] == [
        "FAILED",
        "FAILED",
        "SUCCEEDED",
    ]
    assert compiler_attempts[1].repair_of_attempt_id == compiler_attempts[0].id
    assert succeeded.usage.requests == 5
    assert succeeded.usage.total_tokens == 75


def test_global_agent_admission_allows_only_one_concurrent_run(tmp_path) -> None:
    barrier = Barrier(2)

    async def runner(agent, prompt):
        raise AssertionError("admission test must not execute the Agent")

    repository = JsonProjectRepository(tmp_path / "projects")
    services = [
        MusicDirectorService(
            JsonProjectRepository(repository.root),
            openai_engine=OpenAIAgentEngine(model="test-model", runner=runner),
        )
        for _ in range(2)
    ]
    projects = [services[0].create_project(source()) for _ in range(2)]

    def admit(index: int):
        barrier.wait()
        try:
            return services[index].create_run(
                projects[index].id,
                StartRunRequest(engine="openai", model="test-model"),
            ).status
        except RunConflictError:
            return "CONFLICT"

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(admit, range(2)))

    assert sorted(results) == ["CONFLICT", "QUEUED"]
    active = [
        run
        for project in repository.list()
        for run in project.runs
        if run.engine == "openai" and run.status in {"QUEUED", "RUNNING"}
    ]
    assert len(active) == 1


def test_cancel_and_restart_close_trace_and_attempt_terminals(tmp_path) -> None:
    repository = JsonProjectRepository(tmp_path / "projects")
    service = MusicDirectorService(repository)
    project = service.create_project(source())
    queued = service.create_run(project.id, StartRunRequest(engine="heuristic"))
    now = datetime.now(timezone.utc)

    def make_active(latest):
        run = next(item for item in latest.runs if item.id == queued.id)
        run.status = "RUNNING"
        run.current_stage = "composer"
        run.trace.append(
            AgentTraceStep(
                sequence=1,
                name="Composer",
                stage_key="composer",
                engine="test",
                engine_version="test-v1",
                status="RUNNING",
                input_summary="test",
                output_summary="pending",
                started_at=now,
            )
        )
        run.stage_attempts.append(
            StageAttempt(
                id="00000000-0000-0000-0000-000000000081",
                run_id=run.id,
                stage_key="composer",
                ordinal=1,
                status="SUBMITTING",
                started_at=now,
                provider="test",
            )
        )

    repository.mutate(project.id, make_active)
    cancelled = service.cancel_run(project.id, queued.id)
    assert cancelled.status == "CANCELLED"
    assert cancelled.trace[-1].status == "CANCELLED"
    assert cancelled.stage_attempts[-1].status == "CANCELLED"

    def reactivate(latest):
        run = next(item for item in latest.runs if item.id == queued.id)
        run.status = "RUNNING"
        run.current_stage = "composer"
        run.completed_at = None
        run.trace[-1].status = "RUNNING"
        run.trace[-1].completed_at = None
        run.stage_attempts[-1].status = "SUBMITTING"
        run.stage_attempts[-1].completed_at = None

    repository.mutate(project.id, reactivate)
    assert service.recover_interrupted_runs() == 1
    interrupted = service.get_run(queued.id)
    assert interrupted.status == "INTERRUPTED"
    assert interrupted.trace[-1].status == "INTERRUPTED"
    assert interrupted.stage_attempts[-1].status == "INTERRUPTED"
    assert interrupted.stage_attempts[-1].error_code == "LOCAL_PROCESS_RESTARTED"


def test_restart_does_not_rewrite_projects_without_active_work(tmp_path) -> None:
    repository = JsonProjectRepository(tmp_path / "projects")
    service = MusicDirectorService(
        repository,
        deepseek_engine=DeepSeekAgentEngine(runner=lambda *_: None),
    )
    project = service.create_project(source())
    project_file = repository.root / f"{project.id}.json"
    before = project_file.read_bytes()

    assert service.recover_interrupted_runs() == 0
    assert project_file.read_bytes() == before
