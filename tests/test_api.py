import asyncio
import os
import threading
import time
import wave
from io import BytesIO
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.backend.music_director import main
from app.backend.music_director.generation import GenerationPreflightError
from app.backend.music_director.models import (
    ConfirmGenerationRequest,
    CreateProjectRequest,
    ExecuteGenerationJobRequest,
    GenerationProjectionRequest,
    RunError,
    StartRunRequest,
    UpdateProjectRequest,
)
from app.backend.music_director.repository import JsonProjectRepository
from app.backend.music_director.service import MusicDirectorService


def create_payload() -> dict:
    return {
        "title": "Signal in the Flood",
        "inspiration": "城市信息洪流里仍然存在一个微弱但温暖的信号",
        "creation_mode": "screen_score",
        "intent": "短片配乐",
        "target_duration_seconds": 120,
        "vocals": "instrumental",
    }


def wait_for_run(client: TestClient, run_id: str) -> dict:
    for _ in range(100):
        payload = client.get(f"/api/runs/{run_id}").json()
        if payload["status"] not in {"QUEUED", "RUNNING"}:
            return payload
        time.sleep(0.01)
    raise AssertionError("run did not finish")


def one_second_wav() -> bytes:
    buffer = BytesIO()
    with wave.open(buffer, "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(8000)
        audio.writeframes(b"\x00\x00" * 8000)
    return buffer.getvalue()


def test_health_exposes_truthful_capability_boundaries(monkeypatch) -> None:
    monkeypatch.setattr(
        main.service,
        "registered_media_health_status",
        lambda: "NOT_CHECKED",
    )
    monkeypatch.setattr(
        main.service,
        "list_projects",
        lambda: (_ for _ in ()).throw(AssertionError("health decoded all projects")),
    )
    monkeypatch.setattr(
        main.service,
        "media_health",
        lambda **_: (_ for _ in ()).throw(AssertionError("health ran a media audit")),
    )
    for status_reader in (
        "_deepseek_status",
        "_minimax_m3_status",
        "_eleven_status",
        "_minimax_status",
        "_mureka_status",
        "_stable_audio_status",
        "_sunoapi_status",
    ):
        monkeypatch.setattr(
            main,
            status_reader,
            lambda: (_ for _ in ()).throw(AssertionError("health read a credential")),
        )
    with TestClient(main.app) as client:
        response = client.get("/api/health")

    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "READY"
    assert payload["components"]["domain"] == "READY"
    assert payload["components"]["generation_adapter"].startswith("ELEVEN_MUSIC_")
    assert payload["components"]["heuristic"] == "READY"
    assert payload["components"]["registered_media"] == "NOT_CHECKED"
    assert payload["components"]["registered_media_freshness"] == "NOT_CHECKED"
    assert payload["components"]["agent_runtime"] in {
        "SDK_MISSING",
        "CREDENTIAL_MISSING",
        "CONFIGURED_UNVERIFIED",
        "CHECK_PROVIDER_SETTINGS",
    }

    with TestClient(main.app) as client:
        capabilities = client.get("/api/capabilities").json()
    assert capabilities["agent_output_boundary"] == (
        "MINIMAX_M3_PRIMARY_WITH_DEEPSEEK_STAGE_FALLBACK_AND_ATTRIBUTED_SOURCE_EVIDENCE"
    )
    assert "document_text" in capabilities["input_modalities"]
    assert "image_file_metadata" in capabilities["input_modalities"]
    assert "image_semantics_via_minimax_m3" in capabilities["input_modalities"]
    assert payload["components"]["minimax_m3_primary"] in {
        "CONFIGURED_UNVERIFIED",
        "CREDENTIAL_MISSING",
        "CHECK_PROVIDER_SETTINGS",
    }
    assert payload["components"]["deepseek_fallback"] in {
        "CONFIGURED_UNVERIFIED",
        "CREDENTIAL_MISSING",
        "CHECK_PROVIDER_SETTINGS",
    }
    assert "audio_reference_physical_analysis" in capabilities["input_modalities"]
    assert capabilities["audio_understanding"] == "PHYSICAL_AND_HUMAN_EVIDENCE_ONLY"
    assert capabilities["music_generation"] == (
        "AUTO_ROUTED_ELEVEN_MINIMAX_MUREKA_STABLE_AUDIO_SUNOAPI_ORG"
    )
    assert any(mode["id"] == "vocal_song" for mode in capabilities["modes"])


def test_project_run_selection_and_revision_flow(tmp_path: Path) -> None:
    original_service = main.service
    main.service = MusicDirectorService(JsonProjectRepository(tmp_path / "projects"))
    try:
        with TestClient(main.app) as client:
            response = client.post("/api/projects", json=create_payload())
            assert response.status_code == 201
            created = response.json()
            assert created["status"] == "DRAFT"
            assert created["runs"] == []

            start = client.post(f"/api/projects/{created['id']}/runs", json={"engine": "heuristic"})
            assert start.status_code == 202
            completed = wait_for_run(client, start.json()["id"])
            assert completed["status"] == "SUCCEEDED"
            assert completed["engine"] == "heuristic"
            assert completed["outputs"]["generation_package"]["adapter_mode"] == "manual_only"

            selected = client.put(
                f"/api/projects/{created['id']}/selection",
                json={"run_id": completed["id"], "reason": "克制的动态弧线比持续堆叠更适合画面"},
            )
            assert selected.status_code == 200
            assert selected.json()["selected_run_id"] == completed["id"]
            assert len(selected.json()["taste_evidence"]) == 1

            stale_update = client.patch(
                f"/api/projects/{created['id']}",
                json={"expected_revision": 99, "source": create_payload()},
            )
            assert stale_update.status_code == 409
    finally:
        main.service = original_service


def test_generation_projection_is_read_only_and_job_binds_the_same_payload(
    tmp_path: Path,
) -> None:
    original_service = main.service
    repository = JsonProjectRepository(tmp_path / "projects")
    main.service = MusicDirectorService(repository)
    try:
        with TestClient(main.app) as client:
            created = client.post("/api/projects", json=create_payload()).json()
            started = client.post(
                f"/api/projects/{created['id']}/runs",
                json={"engine": "heuristic"},
            ).json()
            completed = wait_for_run(client, started["id"])
            selected = client.put(
                f"/api/projects/{created['id']}/selection",
                json={
                    "run_id": completed["id"],
                    "reason": "隔离测试选择，用于验证同源编译和零网络预览",
                },
            )
            assert selected.status_code == 200

            project_path = repository.root / f"{created['id']}.json"
            before_preview = project_path.read_bytes()
            projection_request = {
                "run_id": completed["id"],
                "adapter": "eleven_music",
                "model_id": "music_v2",
                "duration_mode": "custom",
                "duration_seconds": 30,
                "max_cost_usd": 0.10,
            }
            preview_response = client.post(
                f"/api/projects/{created['id']}/generation-projection",
                json=projection_request,
            )
            assert preview_response.status_code == 200
            preview = preview_response.json()
            assert project_path.read_bytes() == before_preview
            assert preview["projection"]["projection_mode"] == "EXACT_LOCAL_PREVIEW"
            assert preview["projection"]["external_requests"] == 0
            assert preview["projection"]["repository_writes"] == 0

            create_response = client.post(
                f"/api/projects/{created['id']}/generation-jobs",
                json={
                    **projection_request,
                    "terms_attested": True,
                    "expected_input_brief_sha256": preview["input_brief_sha256"],
                    "expected_intent_sha256": preview["intent_sha256"],
                    "expected_payload_sha256": preview["projection"][
                        "payload_sha256"
                    ],
                },
            )
            assert create_response.status_code == 201
            job = create_response.json()
            assert job["request_payload"] == preview["projection"]["payload"]
            assert job["payload_sha256"] == preview["projection"]["payload_sha256"]
            assert job["input_brief_sha256"] == preview["input_brief_sha256"]
            assert job["intent_sha256"] == preview["intent_sha256"]
            assert job["projection_route"] == preview["projection"]["route"]

            mismatch = client.post(
                f"/api/projects/{created['id']}/generation-jobs",
                json={
                    **projection_request,
                    "terms_attested": True,
                    "expected_input_brief_sha256": preview["input_brief_sha256"],
                    "expected_intent_sha256": preview["intent_sha256"],
                    "expected_payload_sha256": "0" * 64,
                },
            )
            assert mismatch.status_code == 409
            persisted = client.get(f"/api/projects/{created['id']}").json()
            assert len(persisted["generation_jobs"]) == 1
    finally:
        main.service = original_service


def test_autonomous_route_skips_incompatible_preferred_provider_before_job_write(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original_service = main.service
    repository = JsonProjectRepository(tmp_path / "projects")
    service = MusicDirectorService(repository)
    main.service = service
    try:
        monkeypatch.setattr(
            service.eleven_music_adapter,
            "credentials_available",
            lambda: True,
        )
        monkeypatch.setattr(
            service.minimax_music_adapter,
            "credentials_available",
            lambda: True,
        )
        monkeypatch.setattr(
            service.mureka_music_adapter,
            "credentials_available",
            lambda: False,
        )
        monkeypatch.setattr(
            service.stable_audio_adapter,
            "credentials_available",
            lambda: False,
        )
        monkeypatch.setattr(
            service.sunoapi_adapter,
            "credentials_available",
            lambda: False,
        )
        with TestClient(main.app) as client:
            payload = {
                "title": "中文摇滚路由",
                "inspiration": "对失序世界的追问，主歌克制，副歌释放",
                "creation_mode": "vocal_song",
                "intent": "创作一首完整中文人声歌曲",
                "style_tags": ["摇滚"],
                "target_duration_seconds": 90,
                "vocals": "vocal",
                "lyrics_language": "中文",
            }
            created = client.post("/api/projects", json=payload).json()
            started = client.post(
                f"/api/projects/{created['id']}/runs",
                json={"engine": "heuristic"},
            ).json()
            completed = wait_for_run(client, started["id"])
            selected = client.put(
                f"/api/projects/{created['id']}/selection",
                json={"run_id": completed["id"], "reason": "进入生成路由测试"},
            )
            assert selected.status_code == 200

        production_compile = service._compile_generation_projection
        attempted: list[str] = []

        def compile_with_incompatible_preferred(project, run, request):
            attempted.append(request.adapter)
            if request.adapter == "minimax_music":
                raise GenerationPreflightError(
                    "MiniMax cannot project this frozen intent",
                    code="PROJECTION_LOSS_BLOCKED",
                )
            return production_compile(project, run, request)

        monkeypatch.setattr(
            service,
            "_compile_generation_projection",
            compile_with_incompatible_preferred,
        )
        job, decision = service.create_autonomous_generation_job(
            created["id"],
            ConfirmGenerationRequest(
                run_id=completed["id"],
                rights_attested=True,
                authorize=True,
            ),
        )

        assert set(attempted[:2]) == {"minimax_music", "eleven_music"}
        assert job.adapter == "eleven_music"
        assert job.status == "AWAITING_AUTHORIZATION"
        assert decision.adapter == "eleven_music"
        assert decision.version == "generation-route-v2"
        assert any(
            item.adapter == "minimax_music"
            and item.projection_status == "INCOMPATIBLE"
            and item.exclusion_code == "PROJECTION_LOSS_BLOCKED"
            for item in decision.candidate_evidence
        )
        assert "排除 1 条" in decision.reason
        persisted = service.get_project(created["id"])
        assert len(persisted.generation_jobs) == 1
    finally:
        main.service = original_service


def test_autonomous_route_reports_all_local_projection_losses_without_job(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original_service = main.service
    repository = JsonProjectRepository(tmp_path / "projects")
    service = MusicDirectorService(repository)
    main.service = service
    try:
        for adapter in (
            service.eleven_music_adapter,
            service.minimax_music_adapter,
        ):
            monkeypatch.setattr(adapter, "credentials_available", lambda: True)
        monkeypatch.setattr(
            service.mureka_music_adapter,
            "credentials_available",
            lambda: False,
        )
        monkeypatch.setattr(
            service.stable_audio_adapter,
            "credentials_available",
            lambda: False,
        )
        monkeypatch.setattr(
            service.sunoapi_adapter,
            "credentials_available",
            lambda: False,
        )
        with TestClient(main.app) as client:
            payload = {
                "title": "无兼容路线",
                "inspiration": "保留一份无法投影的创作方案用于边界测试",
                "creation_mode": "vocal_song",
                "intent": "完整中文人声歌曲",
                "target_duration_seconds": 90,
                "vocals": "vocal",
                "lyrics_language": "中文",
            }
            created = client.post("/api/projects", json=payload).json()
            started = client.post(
                f"/api/projects/{created['id']}/runs",
                json={"engine": "heuristic"},
            ).json()
            completed = wait_for_run(client, started["id"])
            client.put(
                f"/api/projects/{created['id']}/selection",
                json={"run_id": completed["id"], "reason": "进入失败边界测试"},
            )

            def reject_all_local_projections(project, run, request):
                raise GenerationPreflightError(
                    f"{request.adapter} cannot project this frozen intent",
                    code="PROJECTION_LOSS_BLOCKED",
                )

            monkeypatch.setattr(
                service,
                "_compile_generation_projection",
                reject_all_local_projections,
            )
            response = client.post(
                f"/api/projects/{created['id']}/generation/confirm",
                json={
                    "run_id": completed["id"],
                    "rights_attested": True,
                    "authorize": True,
                },
            )

            assert response.status_code == 422
            assert response.json()["detail"]["code"] == "NO_COMPATIBLE_GENERATION_ROUTE"
            assert "没有提交，也没有扣费" in response.json()["detail"]["reason"]
            assert "这是系统问题，作品无需修改" in response.json()["detail"]["reason"]
            assert "Eleven Music、MiniMax" in response.json()["detail"]["reason"]
            persisted = client.get(f"/api/projects/{created['id']}").json()
            assert persisted["generation_jobs"] == []
    finally:
        main.service = original_service


def test_definite_rejection_allows_new_authorization_but_unknown_submission_blocks_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original_service = main.service
    repository = JsonProjectRepository(tmp_path / "projects")
    service = MusicDirectorService(repository)
    main.service = service
    try:
        monkeypatch.setattr(
            service.eleven_music_adapter,
            "credentials_available",
            lambda: True,
        )
        for adapter in (
            service.minimax_music_adapter,
            service.mureka_music_adapter,
            service.stable_audio_adapter,
            service.sunoapi_adapter,
        ):
            monkeypatch.setattr(adapter, "credentials_available", lambda: False)

        with TestClient(main.app) as client:
            created = client.post(
                "/api/projects",
                json={
                    "title": "生成恢复状态机",
                    "inspiration": "明确拒绝可以修正后重新授权，未知提交必须先对账",
                    "creation_mode": "instrumental_music",
                    "intent": "原创器乐作品",
                    "target_duration_seconds": 60,
                    "vocals": "instrumental",
                },
            ).json()
            started = client.post(
                f"/api/projects/{created['id']}/runs",
                json={"engine": "heuristic"},
            ).json()
            completed = wait_for_run(client, started["id"])
            client.put(
                f"/api/projects/{created['id']}/selection",
                json={"run_id": completed["id"], "reason": "验证生成恢复边界"},
            )

            confirmation = ConfirmGenerationRequest(
                run_id=completed["id"],
                rights_attested=True,
                authorize=True,
            )
            first, _ = service.create_autonomous_generation_job(
                created["id"], confirmation
            )
            first_claimed, claimed_now = service.claim_generation_job(
                first.id,
                ExecuteGenerationJobRequest(
                    authorize=True,
                    expected_request_sha256=first.request_sha256,
                    expected_max_cost_usd=first.quote.max_cost_usd,
                    expected_max_generation_requests=first.quote.max_generation_requests,
                ),
            )
            assert claimed_now is True
            rejected = service._finish_generation_job(
                first_claimed,
                status="REJECTED",
                code="PROVIDER_REQUEST_REJECTED",
                message="provider rejected the request before creating a task",
                ambiguous=False,
            )
            assert rejected.status == "REJECTED"

            # A definite rejection never reuses the first Job or authorization.
            second, _ = service.create_autonomous_generation_job(
                created["id"], confirmation
            )
            assert second.id != first.id
            assert second.status == "AWAITING_AUTHORIZATION"
            assert len(service.get_project(created["id"]).generation_jobs) == 2

            second_claimed, claimed_now = service.claim_generation_job(
                second.id,
                ExecuteGenerationJobRequest(
                    authorize=True,
                    expected_request_sha256=second.request_sha256,
                    expected_max_cost_usd=second.quote.max_cost_usd,
                    expected_max_generation_requests=second.quote.max_generation_requests,
                ),
            )
            assert claimed_now is True
            unknown = service._finish_generation_job(
                second_claimed,
                status="UNKNOWN_SUBMISSION",
                code="AMBIGUOUS_NETWORK_SUBMISSION",
                message="provider result could not be determined",
                ambiguous=True,
            )
            assert unknown.status == "UNKNOWN_SUBMISSION"

            blocked = client.post(
                f"/api/projects/{created['id']}/generation/confirm",
                json={
                    "run_id": completed["id"],
                    "rights_attested": True,
                    "authorize": True,
                },
            )
            assert blocked.status_code == 409
            assert blocked.json()["detail"]["code"] == "UNRESOLVED_UNKNOWN_SUBMISSION"
            assert len(service.get_project(created["id"]).generation_jobs) == 2
    finally:
        main.service = original_service


def test_generation_execution_stays_in_background_while_project_reads_continue(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original_service = main.service
    repository = JsonProjectRepository(tmp_path / "projects")
    service = MusicDirectorService(repository)
    main.service = service
    release_execution = threading.Event()
    execution_started = threading.Event()
    try:
        monkeypatch.setattr(
            service.eleven_music_adapter,
            "credentials_available",
            lambda: True,
        )
        for adapter in (
            service.minimax_music_adapter,
            service.mureka_music_adapter,
            service.stable_audio_adapter,
            service.sunoapi_adapter,
        ):
            monkeypatch.setattr(adapter, "credentials_available", lambda: False)

        async def delayed_execution(job_id: str):
            execution_started.set()
            while not release_execution.is_set():
                await asyncio.sleep(0.01)
            return service.get_generation_job(job_id)

        monkeypatch.setattr(service, "execute_generation_job", delayed_execution)
        with TestClient(main.app) as client:
            created = client.post(
                "/api/projects",
                json={
                    "title": "后台生成可读性",
                    "inspiration": "生成等待期间页面仍能读取最新状态",
                    "creation_mode": "instrumental_music",
                    "intent": "原创器乐作品",
                    "target_duration_seconds": 60,
                    "vocals": "instrumental",
                },
            ).json()
            started = client.post(
                f"/api/projects/{created['id']}/runs",
                json={"engine": "heuristic"},
            ).json()
            completed = wait_for_run(client, started["id"])
            client.put(
                f"/api/projects/{created['id']}/selection",
                json={"run_id": completed["id"], "reason": "验证后台生成不阻塞读取"},
            )

            accepted = client.post(
                f"/api/projects/{created['id']}/generation/confirm",
                json={
                    "run_id": completed["id"],
                    "rights_attested": True,
                    "authorize": True,
                },
            )
            assert accepted.status_code == 202
            assert accepted.json()["status"] == "SUBMITTING"
            assert execution_started.wait(timeout=1)

            read_started = time.monotonic()
            current = client.get(f"/api/projects/{created['id']}")
            read_elapsed = time.monotonic() - read_started
            assert current.status_code == 200
            assert current.json()["generation_jobs"][-1]["status"] == "SUBMITTING"
            assert read_elapsed < 0.5
            release_execution.set()
    finally:
        release_execution.set()
        main.service = original_service


@pytest.mark.parametrize(
    ("configured_adapter", "payload", "expected_adapter"),
    [
        (
            "eleven_music",
            {
                "title": "独立器乐路由",
                "inspiration": "雨后空旷街道里的微光与呼吸",
                "creation_mode": "instrumental_music",
                "intent": "原创器乐作品",
                "target_duration_seconds": 60,
                "vocals": "instrumental",
            },
            "eleven_music",
        ),
        (
            "minimax_music",
            {
                "title": "独立中文人声路由",
                "inspiration": "深夜城市里仍能辨认彼此的信号",
                "creation_mode": "vocal_song",
                "intent": "原创中文人声歌曲",
                "target_duration_seconds": 90,
                "vocals": "vocal",
                "lyrics_language": "中文",
            },
            "minimax_music",
        ),
        (
            "mureka_music",
            {
                "title": "Mureka 中文人声路由",
                "inspiration": "把离别后的克制写成完整中文歌",
                "creation_mode": "vocal_song",
                "intent": "原创中文人声歌曲",
                "style_tags": ["国风"],
                "target_duration_seconds": 90,
                "vocals": "vocal",
                "lyrics_language": "中文",
            },
            "mureka_music",
        ),
        (
            "stable_audio",
            {
                "title": "Stable Audio 配乐路由",
                "inspiration": "留白充足、可承接对白的科幻空间",
                "creation_mode": "screen_score",
                "intent": "原创影视器乐配乐",
                "style_tags": ["电影配乐", "ambient"],
                "target_duration_seconds": 60,
                "vocals": "instrumental",
            },
            "stable_audio",
        ),
        (
            "sunoapi_org",
            {
                "title": "SunoAPI.org 双版本人声路由",
                "inspiration": "雨停以后两个人仍能辨认彼此留下的微弱信号",
                "creation_mode": "vocal_song",
                "intent": "原创中文人声歌曲",
                "target_duration_seconds": 90,
                "vocals": "vocal",
                "lyrics_language": "中文",
            },
            "sunoapi_org",
        ),
    ],
)
def test_autonomous_route_respects_the_available_provider_set_without_writes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    configured_adapter: str,
    payload: dict,
    expected_adapter: str,
) -> None:
    original_service = main.service
    repository = JsonProjectRepository(tmp_path / configured_adapter / "projects")
    service = MusicDirectorService(repository)
    main.service = service
    try:
        adapters = {
            "eleven_music": service.eleven_music_adapter,
            "minimax_music": service.minimax_music_adapter,
            "mureka_music": service.mureka_music_adapter,
            "stable_audio": service.stable_audio_adapter,
            "sunoapi_org": service.sunoapi_adapter,
        }
        for name, adapter in adapters.items():
            monkeypatch.setattr(
                adapter,
                "credentials_available",
                lambda ready=name == configured_adapter: ready,
            )
        with TestClient(main.app) as client:
            created = client.post("/api/projects", json=payload).json()
            started = client.post(
                f"/api/projects/{created['id']}/runs",
                json={"engine": "heuristic"},
            ).json()
            completed = wait_for_run(client, started["id"])
            client.put(
                f"/api/projects/{created['id']}/selection",
                json={"run_id": completed["id"], "reason": "单服务可用性测试"},
            )

        projection_request, decision = service.choose_generation_route(
            created["id"],
            ConfirmGenerationRequest(
                run_id=completed["id"],
                rights_attested=True,
                authorize=True,
            ),
        )

        assert projection_request.adapter == expected_adapter
        assert decision.adapter == expected_adapter
        assert service.get_project(created["id"]).generation_jobs == []
    finally:
        main.service = original_service


def test_legacy_provider_duration_plan_remains_usable_at_projection_boundary(
    tmp_path: Path,
) -> None:
    original_service = main.service
    repository = JsonProjectRepository(tmp_path / "projects")
    service = MusicDirectorService(repository)
    main.service = service
    try:
        with TestClient(main.app) as client:
            created = client.post(
                "/api/projects",
                json={
                    "title": "历史时长计划兼容",
                    "inspiration": "用留白和缓慢推进形成一分钟器乐作品",
                    "creation_mode": "instrumental_music",
                    "intent": "原创器乐作品",
                    "target_duration_seconds": 60,
                    "vocals": "instrumental",
                },
            ).json()
            started = client.post(
                f"/api/projects/{created['id']}/runs",
                json={"engine": "heuristic"},
            ).json()
            completed = wait_for_run(client, started["id"])
            client.put(
                f"/api/projects/{created['id']}/selection",
                json={"run_id": completed["id"], "reason": "历史计划兼容测试"},
            )

        def install_legacy_duration_plan(project):
            run = next(item for item in project.runs if item.id == completed["id"])
            assert run.outputs.duration_plan is not None
            legacy_plan = run.outputs.duration_plan.model_copy(
                update={
                    "provider": "elevenlabs",
                    "model_id": "music_v2",
                    "minimum_seconds": 3,
                    "maximum_seconds": 600,
                    "fits_single_generation": True,
                    "provider_auto_duration_supported": False,
                }
            )
            updated_outputs = run.outputs.model_copy(
                update={"duration_plan": legacy_plan}
            )
            updated_run = run.model_copy(update={"outputs": updated_outputs})
            project.runs = [
                updated_run if item.id == run.id else item
                for item in project.runs
            ]
            return updated_run

        repository.mutate(created["id"], install_legacy_duration_plan)
        preview = service.preview_generation_projection(
            created["id"],
            GenerationProjectionRequest(
                run_id=completed["id"],
                adapter="eleven_music",
                model_id="music_v2",
                duration_mode="agent_recommended",
                duration_seconds=60,
                max_cost_usd=0.20,
            ),
        )

        assert preview.projection.duration_ms == 60_000
        assert preview.projection.external_requests == 0
        assert preview.projection.repository_writes == 0
    finally:
        main.service = original_service


def test_autonomous_route_never_silently_truncates_an_unsupported_duration(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original_service = main.service
    repository = JsonProjectRepository(tmp_path / "projects")
    service = MusicDirectorService(repository)
    main.service = service
    try:
        monkeypatch.setattr(
            service.eleven_music_adapter,
            "credentials_available",
            lambda: True,
        )
        with TestClient(main.app) as client:
            created = client.post(
                "/api/projects",
                json={
                    "title": "长时长边界",
                    "inspiration": "保持完整长篇叙事，不允许静默截短",
                    "creation_mode": "instrumental_music",
                    "intent": "原创长篇器乐作品",
                    "target_duration_seconds": 601,
                    "vocals": "instrumental",
                },
            ).json()
            started = client.post(
                f"/api/projects/{created['id']}/runs",
                json={"engine": "heuristic"},
            ).json()
            completed = wait_for_run(client, started["id"])
            client.put(
                f"/api/projects/{created['id']}/selection",
                json={"run_id": completed["id"], "reason": "验证不截短"},
            )
            response = client.post(
                f"/api/projects/{created['id']}/generation/confirm",
                json={
                    "run_id": completed["id"],
                    "rights_attested": True,
                    "authorize": True,
                },
            )

            assert response.status_code == 422
            detail = response.json()["detail"]
            assert detail["code"] == "NO_COMPATIBLE_GENERATION_DURATION"
            assert "没有提交或扣费" in detail["reason"]
            assert client.get(f"/api/projects/{created['id']}").json()[
                "generation_jobs"
            ] == []
    finally:
        main.service = original_service


def test_agent_run_requires_preflight_then_fails_closed_without_credentials(tmp_path: Path) -> None:
    original_service = main.service
    original_key = os.environ.pop("OPENAI_API_KEY", None)
    main.service = MusicDirectorService(JsonProjectRepository(tmp_path / "projects"))
    try:
        with TestClient(main.app) as client:
            created = client.post("/api/projects", json=create_payload()).json()
            response = client.post(f"/api/projects/{created['id']}/runs", json={"engine": "openai"})
            assert response.status_code == 409
            assert response.json()["detail"]["code"] == "RUN_PREFLIGHT_REQUIRED"
            preflight_response = client.post(
                f"/api/projects/{created['id']}/runs/preflight",
                json={"engine": "openai"},
            )
            assert preflight_response.status_code == 200
            preflight = preflight_response.json()
            assert preflight["execution_available"] is False
            assert preflight["runtime_status"] == "CREDENTIAL_MISSING"
            confirmed = client.post(
                f"/api/projects/{created['id']}/runs",
                json={
                    "engine": "openai",
                    "preflight": {
                        "preflight_id": preflight["preflight_id"],
                        "source_revision": preflight["source_revision"],
                        "compiled_at": preflight["compiled_at"],
                        "work_order_sha256": preflight["work_order_sha256"],
                    },
                },
            )
            assert confirmed.status_code == 503
            assert confirmed.json()["detail"]["code"] == "AGENT_ENGINE_UNAVAILABLE"
            assert client.get(f"/api/projects/{created['id']}").json()["runs"] == []
    finally:
        main.service = original_service
        if original_key is not None:
            os.environ["OPENAI_API_KEY"] = original_key


def test_manual_export_audio_import_and_evidence_loop(tmp_path: Path) -> None:
    original_service = main.service
    main.service = MusicDirectorService(JsonProjectRepository(tmp_path / "projects"))
    try:
        with TestClient(main.app) as client:
            payload = create_payload()
            payload["title"] = "中文导出验收"
            created = client.post("/api/projects", json=payload).json()
            started = client.post(
                f"/api/projects/{created['id']}/runs", json={"engine": "heuristic"}
            ).json()
            completed = wait_for_run(client, started["id"])

            exported = client.get(f"/api/runs/{completed['id']}/export?format=md")
            assert exported.status_code == 200
            assert "manual only" in exported.text.lower()
            assert "未提交任何外部平台" in exported.text
            assert "filename*=UTF-8''" in exported.headers["content-disposition"]

            imported = client.post(
                f"/api/projects/{created['id']}/takes",
                data={"run_id": completed["id"], "provider": "manual-test"},
                files={"file": ("version-a.wav", one_second_wav(), "audio/wav")},
            )
            assert imported.status_code == 201
            take = imported.json()
            assert take["sha256"]
            assert take["duration_seconds"] == 1.0
            assert (tmp_path / "audio" / take["relative_path"]).is_file()

            evaluation = client.post(
                f"/api/takes/{take['id']}/evaluation",
                json={"score": 4, "favorite": True, "reason": "前景触感清晰，结尾保留了必要留白"},
            )
            assert evaluation.status_code == 200
            assert evaluation.json()["evaluation"]["score"] == 4
            project = client.get(f"/api/projects/{created['id']}").json()
            assert project["generation_status"] == "VERIFIED"
            assert project["taste_evidence"][-1]["take_id"] == take["id"]
    finally:
        main.service = original_service


def test_get_rejects_invalid_project_id() -> None:
    with TestClient(main.app) as client:
        response = client.get("/api/projects/not-a-valid-id")
        assert response.status_code == 400


def test_revalidate_repairs_a_legacy_false_positive_without_model_call(tmp_path: Path) -> None:
    original_service = main.service
    main.service = MusicDirectorService(JsonProjectRepository(tmp_path / "projects"))
    try:
        with TestClient(main.app) as client:
            created = client.post("/api/projects", json=create_payload()).json()
            started = client.post(
                f"/api/projects/{created['id']}/runs", json={"engine": "heuristic"}
            ).json()
            completed = wait_for_run(client, started["id"])

            project = main.service.get_project(created["id"])
            run = project.runs[-1]
            assert run.outputs.generation_package is not None
            assert run.outputs.duration_plan is not None
            run.outputs.duration_plan = run.outputs.duration_plan.model_copy(
                update={
                    "provider": "eleven_music",
                    "model_id": "music_v2",
                    "minimum_seconds": 3,
                    "maximum_seconds": 600,
                    "fits_single_generation": True,
                    "provider_auto_duration_supported": False,
                    "rationale": [
                        "Frozen historical provider-specific duration snapshot."
                    ],
                }
            )
            run.outputs.generation_package.prompt_zh = "长混响尾模仿雨声浸透的声学效果"
            run.status = "FAILED"
            run.current_stage = "quality_guard"
            run.error = RunError(
                code="AGENT_STAGE_FAILED",
                stage="quality_guard",
                message="artist_identity_imitation_instruction",
                retryable=False,
            )
            main.service.repository.save(project)

            response = client.post(f"/api/runs/{completed['id']}/revalidate")
            assert response.status_code == 200
            repaired = response.json()
            assert repaired["status"] == "SUCCEEDED"
            assert repaired["current_stage"] == "human_review"
            assert repaired["error"] is None
            assert repaired["usage"]["requests"] == 0
    finally:
        main.service = original_service


def test_health_reports_corrupt_repository_as_degraded(tmp_path: Path) -> None:
    original_service = main.service
    repository = JsonProjectRepository(tmp_path / "projects")
    (repository.root / "corrupt.json").write_text("not-json", encoding="utf-8")
    main.service = MusicDirectorService(repository)
    try:
        with TestClient(main.app) as client:
            response = client.get("/health")
            assert response.status_code == 200
            payload = response.json()
            assert payload["status"] == "DEGRADED"
            assert payload["components"]["repository"] == "FAILED"
            assert payload["components"]["generation_adapter"].startswith("ELEVEN_MUSIC_")
    finally:
        main.service = original_service


def test_explicit_media_audit_updates_repository_integrity_snapshot(tmp_path: Path) -> None:
    original_service = main.service
    repository = JsonProjectRepository(tmp_path / "projects")
    main.service = MusicDirectorService(repository)
    try:
        with TestClient(main.app) as client:
            assert client.get("/api/health").json()["components"]["repository"] == "READY"
            (repository.root / "corrupt.json").write_text("not-json", encoding="utf-8")

            audit = client.get("/api/media-health")
            assert audit.status_code == 500
            health_after_audit = client.get("/api/health").json()

        assert health_after_audit["status"] == "DEGRADED"
        assert health_after_audit["components"]["repository"] == "FAILED"
    finally:
        main.service = original_service


def test_queued_run_uses_its_source_snapshot_after_project_edit(tmp_path: Path) -> None:
    service = MusicDirectorService(JsonProjectRepository(tmp_path / "projects"))
    original = CreateProjectRequest(
        title="Snapshot",
        inspiration="一首六十秒的器乐作品从一个短促节奏逐渐展开",
        creation_mode="instrumental_music",
        intent="器乐作品",
        vocals="instrumental",
        target_duration_seconds=60,
    )
    project = service.create_project(original)
    queued = service.create_run(project.id, StartRunRequest(engine="heuristic"))
    service.update_project(
        project.id,
        UpdateProjectRequest(
            expected_revision=1,
            source=original.model_copy(
                update={"title": "Snapshot Edited", "target_duration_seconds": 120}
            ),
        ),
    )

    completed = asyncio.run(service.execute_run(project.id, queued.id))

    assert completed.source_revision == 1
    assert completed.source_snapshot is not None
    assert completed.source_snapshot.title == "Snapshot"
    assert completed.outputs.arrangement[-1].end_seconds == 60
