"""Offline Mureka v3 paid-output and recovery contracts.

Every transport in this module is ``httpx.MockTransport``.  The tests use a
fixed fake credential, never read the real credential store, and never contact
Mureka.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.backend.music_director import main
from app.backend.music_director.audio_assets import AudioAssetStore
from app.backend.music_director.generation_reconciliation import (
    GenerationReconciliationError,
)
from app.backend.music_director.generation import canonical_sha256
from app.backend.music_director.mureka_music_adapter import (
    MUREKA_COMPILER_VERSION,
    MUREKA_LEGACY_COMPILER_VERSION,
    MUREKA_MAX_MP3_AUDIO_BYTES,
    MUREKA_MAX_PROMPT_CHARACTERS,
    MUREKA_MAX_PROMPT_UTF8_BYTES,
    MurekaMusicAdapter,
    MurekaMusicChoiceAudio,
    MurekaMusicPayloadError,
    MurekaMusicRecoveryRequiredError,
    _mureka_audio_choice,
    _mureka_audio_choices,
    _validate_generation_payload,
    normalize_mureka_duration_ms,
)
from app.backend.music_director.models import (
    AutonomousGenerationPreviewRequest,
    ConfirmGenerationRequest,
    CreateGenerationJobRequest,
    CreateProjectRequest,
    ExecuteGenerationJobRequest,
    GenerationJob,
    SelectRunRequest,
    StartRunRequest,
)
from app.backend.music_director.repository import JsonProjectRepository
from app.backend.music_director.service import (
    GenerationJobConflictError,
    MusicDirectorService,
)


def _fixed_mp3_inspection(_content: bytes) -> dict[str, int | float | str]:
    return {
        "duration_seconds": 10.0,
        "codec": "MP3",
        "sample_rate_hz": 44_100,
        "channels": 2,
        "bitrate_bps": 192_000,
    }


def _create_project_and_run(service: MusicDirectorService) -> tuple[str, str]:
    project = service.create_project(
        CreateProjectRequest(
            title="Mureka v3 offline contract",
            inspiration="用古筝、笛子和克制鼓点完成一首原创器乐作品",
            creation_mode="instrumental_music",
            intent="原创器乐作品",
            vocals="instrumental",
            target_duration_seconds=10,
        )
    )
    run = service.create_run(project.id, StartRunRequest(engine="heuristic"))
    completed = asyncio.run(service.execute_run(project.id, run.id))
    assert completed.status == "SUCCEEDED"
    service.select_run(project.id, SelectRunRequest(run_id=run.id))
    return project.id, run.id


def _create_mureka_job(
    service: MusicDirectorService,
    project_id: str,
    run_id: str,
) -> GenerationJob:
    return service.create_generation_job(
        project_id,
        CreateGenerationJobRequest(
            run_id=run_id,
            adapter="mureka_music",
            model_id="auto",
            duration_seconds=10,
            terms_attested=True,
        ),
    )


def _claim_mureka_job(service: MusicDirectorService, job: GenerationJob) -> GenerationJob:
    claimed, did_claim = service.claim_generation_job(
        job.id,
        ExecuteGenerationJobRequest(
            authorize=True,
            expected_request_sha256=job.request_sha256,
            expected_max_generation_requests=1,
            expected_max_paid_outputs=2,
        ),
    )
    assert did_claim is True
    return claimed


def test_prompt_and_output_count_guards_run_before_credentials_or_transport() -> None:
    _validate_generation_payload(
        {
            "prompt": "a" * MUREKA_MAX_PROMPT_CHARACTERS,
            "lyrics": "歌词" * 10_000,
            "n": 2,
        }
    )
    _validate_generation_payload(
        {"prompt": "声" * (MUREKA_MAX_PROMPT_UTF8_BYTES // 3), "n": 3}
    )
    with pytest.raises(MurekaMusicPayloadError):
        _validate_generation_payload(
            {"prompt": "a" * (MUREKA_MAX_PROMPT_CHARACTERS + 1), "n": 2}
        )
    with pytest.raises(MurekaMusicPayloadError, match="output count"):
        _validate_generation_payload({"prompt": "valid", "n": 4})

    calls = {"credential": 0, "transport": 0}

    def credential_reader() -> str:
        calls["credential"] += 1
        return "offline-only-key"

    async def handler(_request: httpx.Request) -> httpx.Response:
        calls["transport"] += 1
        return httpx.Response(500)

    adapter = MurekaMusicAdapter(
        credential_reader=credential_reader,
        transport=httpx.MockTransport(handler),
        base_url="https://mureka.test",
    )
    with pytest.raises(MurekaMusicPayloadError):
        asyncio.run(adapter.compose({"prompt": "valid", "n": 0}))
    assert calls == {"credential": 0, "transport": 0}


@pytest.mark.parametrize(
    ("raw_duration", "expected_ms"),
    [(149_870, 149_870), (149.87, 149_870), (149_870.0, 149_870)],
)
def test_choice_parser_preserves_ids_indexes_and_duration_units(
    raw_duration: int | float,
    expected_ms: int,
) -> None:
    task = {
        "id": "offline-duration-task",
        "choices": [
            {
                "index": 1,
                "id": "output-b",
                "url": "https://cdn.mureka.test/b.mp3",
                "duration": raw_duration,
            },
            {
                "index": 0,
                "id": "output-a",
                "url": "https://cdn.mureka.test/a.mp3",
                "duration": raw_duration,
            },
        ],
    }
    records = _mureka_audio_choices(task)
    assert [(item.index, item.output_id) for item in records] == [
        (0, "output-a"),
        (1, "output-b"),
    ]
    assert [item.provider_duration_ms for item in records] == [
        expected_ms,
        expected_ms,
    ]
    first_url, first_duration = _mureka_audio_choice(task)
    assert first_url.endswith("/a.mp3")
    assert first_duration == normalize_mureka_duration_ms(raw_duration)


def test_choice_parser_prefers_provider_lossless_asset_urls() -> None:
    task = {
        "id": "offline-lossless-task",
        "choices": [
            {
                "index": 0,
                "id": "lossless-output",
                "url": "https://cdn.mureka.test/output-generic.mp3",
                "mp3_url": "https://cdn.mureka.test/output.mp3",
                "wav_url": "https://cdn.mureka.test/output.wav",
                "flac_url": "https://cdn.mureka.test/output.flac",
                "duration": 10_000,
            }
        ],
    }

    record = _mureka_audio_choices(task)[0]

    assert record.url.endswith("/output.flac")
    assert record.expected_codec == "FLAC"


def test_historical_v3_mp3_job_does_not_upgrade_to_available_wav() -> None:
    assert MUREKA_LEGACY_COMPILER_VERSION == "mureka-music-intent-v3"
    task = {
        "id": "historical-v3-task",
        "choices": [
            {
                "index": 0,
                "id": "historical-output",
                "mp3_url": "https://cdn.mureka.test/historical.mp3",
                "wav_url": "https://cdn.mureka.test/historical.wav",
                "duration": 10_000,
            }
        ],
    }

    record = _mureka_audio_choices(task, preferred_output_format="mp3")[0]

    assert record.url.endswith("/historical.mp3")
    assert record.expected_codec == "MP3"


def test_historical_v3_recovery_downloads_mp3_only_when_wav_is_available() -> None:
    requests: list[tuple[str, str]] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append((request.method, request.url.path))
        if request.url.path == "/v1/instrumental/query/historical-v3-task":
            return httpx.Response(
                200,
                json={
                    "id": "historical-v3-task",
                    "status": "succeeded",
                    "choices": [
                        {
                            "index": index,
                            "id": f"historical-output-{index}",
                            "mp3_url": f"https://cdn.mureka.test/{index}.mp3",
                            "wav_url": f"https://cdn.mureka.test/{index}.wav",
                            "duration": 10_000,
                        }
                        for index in range(2)
                    ],
                },
            )
        if request.url.path in {"/0.mp3", "/1.mp3"}:
            return httpx.Response(
                200,
                content=f"ID3-{request.url.path}".encode(),
                headers={"content-type": "audio/mpeg"},
            )
        raise AssertionError(f"historical recovery must not fetch {request.url.path}")

    adapter = MurekaMusicAdapter(
        credential_reader=lambda: "offline-only-key",
        transport=httpx.MockTransport(handler),
        base_url="https://mureka.test",
        poll_interval_seconds=0,
    )

    result = asyncio.run(
        adapter.recover_task(
            "historical-v3-task",
            vocal_request=False,
            expected_output_count=2,
            preferred_output_format="mp3",
        )
    )

    assert [choice.expected_codec for choice in result.choices] == ["MP3", "MP3"]
    assert requests == [
        ("GET", "/v1/instrumental/query/historical-v3-task"),
        ("GET", "/0.mp3"),
        ("GET", "/1.mp3"),
    ]


def test_paid_outputs_download_sequentially_to_bound_live_body_memory() -> None:
    state = {"active": 0, "peak": 0}

    class ObservedStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            state["active"] += 1
            state["peak"] = max(state["peak"], state["active"])
            try:
                await asyncio.sleep(0)
                yield b"ID3-offline-mureka"
            finally:
                state["active"] -= 1

    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/instrumental/query/bounded-task":
            return httpx.Response(
                200,
                json={
                    "id": "bounded-task",
                    "status": "succeeded",
                    "choices": [
                        {
                            "index": index,
                            "id": f"bounded-output-{index}",
                            "mp3_url": f"https://cdn.mureka.test/{index}.mp3",
                            "duration": 10_000,
                        }
                        for index in range(2)
                    ],
                },
            )
        return httpx.Response(
            200,
            stream=ObservedStream(),
            headers={"content-type": "audio/mpeg"},
        )

    adapter = MurekaMusicAdapter(
        credential_reader=lambda: "offline-only-key",
        transport=httpx.MockTransport(handler),
        base_url="https://mureka.test",
        poll_interval_seconds=0,
    )

    result = asyncio.run(
        adapter.recover_task(
            "bounded-task",
            vocal_request=False,
            expected_output_count=2,
            preferred_output_format="mp3",
        )
    )

    assert len(result.choices) == 2
    assert state == {"active": 0, "peak": 1}


def test_declared_oversized_mp3_is_rejected_before_stream_iteration() -> None:
    state = {"iterated": False}

    class NeverReadStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            state["iterated"] = True
            yield b"must-not-be-read"

    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/instrumental/query/oversized-task":
            return httpx.Response(
                200,
                json={
                    "id": "oversized-task",
                    "status": "succeeded",
                    "choices": [
                        {
                            "index": 0,
                            "id": "oversized-output",
                            "mp3_url": "https://cdn.mureka.test/oversized.mp3",
                            "duration": 600_000,
                        }
                    ],
                },
            )
        return httpx.Response(
            200,
            stream=NeverReadStream(),
            headers={
                "content-type": "audio/mpeg",
                "content-length": str(MUREKA_MAX_MP3_AUDIO_BYTES + 1),
            },
        )

    adapter = MurekaMusicAdapter(
        credential_reader=lambda: "offline-only-key",
        transport=httpx.MockTransport(handler),
        base_url="https://mureka.test",
        poll_interval_seconds=0,
    )

    with pytest.raises(
        MurekaMusicRecoveryRequiredError,
        match="every paid output was not downloaded",
    ):
        asyncio.run(
            adapter.recover_task(
                "oversized-task",
                vocal_request=False,
                expected_output_count=1,
                preferred_output_format="mp3",
            )
        )

    assert state["iterated"] is False


def test_stream_without_content_length_stops_at_incremental_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = {"chunks_yielded": 0}

    class ChunkedStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            for chunk in (b"12345", b"67890"):
                state["chunks_yielded"] += 1
                yield chunk

    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/instrumental/query/chunked-task":
            return httpx.Response(
                200,
                json={
                    "id": "chunked-task",
                    "status": "succeeded",
                    "choices": [
                        {
                            "index": 0,
                            "id": "chunked-output",
                            "mp3_url": "https://cdn.mureka.test/chunked.mp3",
                            "duration": 10_000,
                        }
                    ],
                },
            )
        return httpx.Response(
            200,
            stream=ChunkedStream(),
            headers={"content-type": "audio/mpeg"},
        )

    monkeypatch.setattr(
        "app.backend.music_director.mureka_music_adapter.MUREKA_MAX_MP3_AUDIO_BYTES",
        8,
    )
    adapter = MurekaMusicAdapter(
        credential_reader=lambda: "offline-only-key",
        transport=httpx.MockTransport(handler),
        base_url="https://mureka.test",
        poll_interval_seconds=0,
    )

    with pytest.raises(MurekaMusicRecoveryRequiredError):
        asyncio.run(
            adapter.recover_task(
                "chunked-task",
                vocal_request=False,
                expected_output_count=1,
                preferred_output_format="mp3",
            )
        )

    assert state["chunks_yielded"] == 2


def test_mock_transport_observes_task_before_any_query_and_returns_all_choices() -> None:
    requests: list[tuple[str, str]] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append((request.method, request.url.path))
        if request.method == "POST":
            assert json.loads(request.content)["n"] == 2
            return httpx.Response(200, json={"id": "task-observed", "trace_id": "trace"})
        if request.url.path == "/v1/instrumental/query/task-observed":
            return httpx.Response(
                200,
                json={
                    "id": "task-observed",
                    "status": "succeeded",
                    "choices": [
                        {
                            "index": 1,
                            "id": "output-b",
                            "url": "https://cdn.mureka.test/b.mp3",
                            "duration": 10_000,
                        },
                        {
                            "index": 0,
                            "id": "output-a",
                            "url": "https://cdn.mureka.test/a.mp3",
                            "duration": 10_000,
                        },
                    ],
                },
            )
        if request.url.path == "/a.mp3":
            return httpx.Response(200, content=b"ID3-output-a")
        if request.url.path == "/b.mp3":
            return httpx.Response(200, content=b"ID3-output-b")
        raise AssertionError(f"unexpected offline request {request.method} {request.url}")

    adapter = MurekaMusicAdapter(
        credential_reader=lambda: "offline-only-key",
        transport=httpx.MockTransport(handler),
        base_url="https://mureka.test",
        poll_interval_seconds=0,
    )

    async def observer(task_id: str) -> None:
        assert task_id == "task-observed"
        assert requests == [("POST", "/v1/instrumental/generate")]

    result = asyncio.run(
        adapter.compose(
            {"model": "auto", "prompt": "original instrumental", "n": 2},
            task_observer=observer,
        )
    )
    assert result.task_id == "task-observed"
    assert [(item.index, item.output_id) for item in result.choices] == [
        (0, "output-a"),
        (1, "output-b"),
    ]
    assert requests[1] == ("GET", "/v1/instrumental/query/task-observed")


def test_preview_binds_two_paid_outputs_and_old_or_wrong_authorization_cannot_submit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider_requests: list[str] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        provider_requests.append(request.method)
        return httpx.Response(500)

    adapter = MurekaMusicAdapter(
        credential_reader=lambda: "offline-only-key",
        transport=httpx.MockTransport(handler),
        base_url="https://mureka.test",
    )
    service = MusicDirectorService(
        JsonProjectRepository(tmp_path / "projects"),
        audio_store=AudioAssetStore(tmp_path / "audio"),
        mureka_music_adapter=adapter,
    )
    for other in (
        service.eleven_music_adapter,
        service.minimax_music_adapter,
        service.stable_audio_adapter,
        service.sunoapi_adapter,
    ):
        monkeypatch.setattr(other, "credentials_available", lambda: False)
    project_id, run_id = _create_project_and_run(service)

    preview = service.preview_autonomous_generation(
        project_id,
        AutonomousGenerationPreviewRequest(run_id=run_id),
    )
    assert preview.route_decision.adapter == "mureka_music"
    assert preview.quote.max_paid_outputs == preview.max_paid_outputs == 2
    assert preview.quote.pricing_source_url == "https://platform.mureka.ai/pricing"
    assert preview.external_requests == preview.repository_writes == 0
    assert provider_requests == []

    original_service = main.service
    main.service = service
    try:
        with TestClient(main.app) as client:
            response = client.post(
                f"/api/projects/{project_id}/generation/preview",
                json={"run_id": run_id},
            )
        assert response.status_code == 200
        api_preview = response.json()
        assert api_preview["payload_sha256"] == preview.payload_sha256
        assert api_preview["route_decision"]["decision_sha256"] == (
            preview.route_decision.decision_sha256
        )
        assert api_preview["max_paid_outputs"] == 2
        assert api_preview["external_requests"] == 0
        assert api_preview["repository_writes"] == 0
    finally:
        main.service = original_service
    assert provider_requests == []

    with pytest.raises(GenerationJobConflictError, match="多输出计费"):
        service.create_autonomous_generation_job(
            project_id,
            ConfirmGenerationRequest(
                run_id=run_id,
                rights_attested=True,
                authorize=True,
            ),
        )
    assert service.get_project(project_id).generation_jobs == []

    job, _decision = service.create_autonomous_generation_job(
        project_id,
        ConfirmGenerationRequest(
            run_id=run_id,
            rights_attested=True,
            authorize=True,
            expected_payload_sha256=preview.payload_sha256,
            expected_route_decision_sha256=preview.route_decision.decision_sha256,
            expected_max_paid_outputs=2,
        ),
    )
    assert job.request_payload["n"] == 2
    assert job.quote.max_paid_outputs == 2
    with pytest.raises(GenerationJobConflictError, match="paid-output cap"):
        service.claim_generation_job(
            job.id,
            ExecuteGenerationJobRequest(
                authorize=True,
                expected_request_sha256=job.request_sha256,
                expected_max_generation_requests=1,
                expected_max_paid_outputs=1,
            ),
        )

    legacy_payload = job.model_dump(mode="json")
    legacy_payload["compiler_version"] = "mureka-music-intent-v2"
    legacy_payload["request_payload"].pop("n")
    legacy_payload["payload_sha256"] = canonical_sha256(
        legacy_payload["request_payload"]
    )
    legacy_payload["quote"].pop("max_paid_outputs")
    legacy_payload.pop("provider_output_ids")
    legacy_payload.pop("take_ids")
    legacy_payload.pop("quarantine_paths")
    legacy_job = GenerationJob.model_validate(legacy_payload)
    assert legacy_job.compiler_version == "mureka-music-intent-v2"
    assert legacy_job.take_ids == legacy_job.provider_output_ids == []
    with pytest.raises(GenerationJobConflictError, match="compiler"):
        service._validate_execution_binding(  # noqa: SLF001 - frozen-version gate
            legacy_job,
            ExecuteGenerationJobRequest(
                authorize=True,
                expected_request_sha256=legacy_job.request_sha256,
                expected_max_generation_requests=1,
            ),
        )
    assert provider_requests == []


def test_partial_download_is_retained_and_recovery_is_get_only(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = {"post": 0, "query": 0, "b_download": 0}
    request_methods: list[str] = []
    service_ref: dict[str, object] = {}

    async def handler(request: httpx.Request) -> httpx.Response:
        request_methods.append(request.method)
        if request.url.path == "/v1/account/billing":
            return httpx.Response(200, json={"status": "ok"})
        if request.method == "POST":
            state["post"] += 1
            assert json.loads(request.content)["n"] == 2
            return httpx.Response(200, json={"id": "task-paid-two"})
        if request.url.path == "/v1/instrumental/query/task-paid-two":
            state["query"] += 1
            service = service_ref["service"]
            job_id = service_ref["job_id"]
            assert isinstance(service, MusicDirectorService)
            assert isinstance(job_id, str)
            assert service.get_generation_job(job_id).provider_song_id == "task-paid-two"
            return httpx.Response(
                200,
                json={
                    "id": "task-paid-two",
                    "status": "succeeded",
                    "choices": [
                        {
                            "index": 0,
                            "id": "output-a",
                            "url": "https://cdn.mureka.test/a.mp3",
                            "duration": 10_000,
                        },
                        {
                            "index": 1,
                            "id": "output-b",
                            "url": "https://cdn.mureka.test/b.mp3",
                            "duration": 10_000,
                        },
                    ],
                },
            )
        if request.url.path == "/a.mp3":
            return httpx.Response(200, content=b"ID3-output-a" * 20)
        if request.url.path == "/b.mp3":
            state["b_download"] += 1
            if state["b_download"] == 1:
                return httpx.Response(503)
            return httpx.Response(200, content=b"ID3-output-b" * 20)
        raise AssertionError(f"unexpected offline request {request.method} {request.url}")

    adapter = MurekaMusicAdapter(
        credential_reader=lambda: "offline-only-key",
        transport=httpx.MockTransport(handler),
        base_url="https://mureka.test",
        poll_interval_seconds=0,
    )
    monkeypatch.setattr(AudioAssetStore, "_inspect", staticmethod(_fixed_mp3_inspection))
    monkeypatch.setattr(
        "app.backend.music_director.service.audit_registered_file",
        lambda **_kwargs: SimpleNamespace(status="READY"),
    )
    service = MusicDirectorService(
        JsonProjectRepository(tmp_path / "projects"),
        audio_store=AudioAssetStore(tmp_path / "audio"),
        mureka_music_adapter=adapter,
    )
    project_id, run_id = _create_project_and_run(service)
    job = _create_mureka_job(service, project_id, run_id)
    service_ref.update(service=service, job_id=job.id)
    claimed = _claim_mureka_job(service, job)

    partial = asyncio.run(service.execute_generation_job(claimed.id))
    assert partial.status == "UNKNOWN_SUBMISSION"
    assert partial.provider_song_id == "task-paid-two"
    assert partial.provider_output_ids == ["output-a"]
    assert len(partial.take_ids) == 1
    assert state["post"] == 1
    assert len(service.get_project(project_id).takes) == 1
    reconciliation = service.get_generation_reconciliation(job.id)
    assert reconciliation.provider_lookup_capability == "GET_ONLY_KNOWN_TASK"
    assert "RECOVER_PROVIDER_RESULT" in reconciliation.allowed_actions
    assert "IMPORT_EXISTING_AUDIO" not in reconciliation.allowed_actions

    stale_quarantine = service.audio_store.quarantine(
        project_id,
        f"{job.id}-stale",
        b"ID3-stale-quarantine",
    )
    assert stale_quarantine is not None

    def bind_stale_quarantine(project):
        current = service._find_generation_job(project, job.id)  # noqa: SLF001
        changed = current.model_copy(
            update={
                "quarantine_path": stale_quarantine,
                "quarantine_paths": [stale_quarantine],
            }
        )
        service._replace_generation_job(project, changed)  # noqa: SLF001
        return changed

    service.repository.mutate(project_id, bind_stale_quarantine)
    request_cutoff = len(request_methods)
    recovered = asyncio.run(service.recover_mureka_generation_job(job.id))
    assert recovered.status == "VERIFIED"
    assert recovered.provider_output_ids == ["output-a", "output-b"]
    assert len(recovered.take_ids) == 2
    assert recovered.take_id == recovered.take_ids[0]
    assert recovered.quarantine_path is None
    assert recovered.quarantine_paths == []
    assert state["post"] == 1
    assert request_methods[request_cutoff:]
    assert set(request_methods[request_cutoff:]) == {"GET"}
    assert len(service.get_project(project_id).takes) == 2

    original_service = main.service
    main.service = service
    try:
        with TestClient(main.app) as client:
            payload = {
                "candidate_take_ids": recovered.take_ids,
                "selected_take_id": recovered.take_ids[1],
                "reason": "版本 B 的副歌推进更清楚，同时保留了主歌的克制感。",
            }
            created = client.post(
                f"/api/projects/{project_id}/take-comparisons",
                json=payload,
            )
            assert created.status_code == 201
            evidence = created.json()
            assert evidence["selected_take_id"] == recovered.take_ids[1]
            assert evidence["preferred_over_take_id"] == recovered.take_ids[0]
            assert evidence["preference_boundary"] == "PAIRWISE_CONTEXT_ONLY"

            duplicate = client.post(
                f"/api/projects/{project_id}/take-comparisons",
                json=payload,
            )
            assert duplicate.status_code == 201
            assert duplicate.json()["id"] == evidence["id"]
            assert len(service.get_project(project_id).take_comparisons) == 1

            reversed_pair = client.post(
                f"/api/projects/{project_id}/take-comparisons",
                json={
                    **payload,
                    "candidate_take_ids": list(reversed(recovered.take_ids)),
                },
            )
            assert reversed_pair.status_code == 409
            assert (
                reversed_pair.json()["detail"]["code"]
                == "TAKE_COMPARISON_OUTPUT_SET_MISMATCH"
            )
    finally:
        main.service = original_service


def test_duplicate_output_identity_never_registers_two_takes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter = MurekaMusicAdapter(
        credential_reader=lambda: "offline-only-key",
        transport=httpx.MockTransport(lambda _request: httpx.Response(500)),
        base_url="https://mureka.test",
    )
    monkeypatch.setattr(AudioAssetStore, "_inspect", staticmethod(_fixed_mp3_inspection))
    service = MusicDirectorService(
        JsonProjectRepository(tmp_path / "projects"),
        audio_store=AudioAssetStore(tmp_path / "audio"),
        mureka_music_adapter=adapter,
    )
    project_id, run_id = _create_project_and_run(service)
    claimed = _claim_mureka_job(
        service,
        _create_mureka_job(service, project_id, run_id),
    )
    first = MurekaMusicChoiceAudio(
        audio_bytes=b"ID3-first" * 20,
        output_id="duplicate-output",
        index=0,
        provider_duration_ms=10_000,
        content_type="audio/mpeg",
        source_url="https://cdn.mureka.test/first.mp3",
    )
    conflicting = MurekaMusicChoiceAudio(
        audio_bytes=b"ID3-conflicting" * 20,
        output_id="duplicate-output",
        index=1,
        provider_duration_ms=10_000,
        content_type="audio/mpeg",
        source_url="https://cdn.mureka.test/conflicting.mp3",
    )
    preserved = service._preserve_mureka_choices(  # noqa: SLF001
        claimed,
        task_id="duplicate-task",
        choices=(first, conflicting),
    )
    project = service.get_project(project_id)
    matching = [
        take
        for take in project.takes
        if take.generation_job_id == claimed.id
        and take.provider_job_id == "duplicate-output"
    ]
    assert len(matching) == 1
    assert preserved.provider_output_ids == ("duplicate-output",)
    assert len(preserved.take_ids) == 1
    assert len(preserved.quarantine_paths) == 1


def test_builder_removes_promoted_file_if_take_validation_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter = MurekaMusicAdapter(
        credential_reader=lambda: "offline-only-key",
        transport=httpx.MockTransport(lambda _request: httpx.Response(500)),
        base_url="https://mureka.test",
    )
    monkeypatch.setattr(AudioAssetStore, "_inspect", staticmethod(_fixed_mp3_inspection))
    service = MusicDirectorService(
        JsonProjectRepository(tmp_path / "projects"),
        audio_store=AudioAssetStore(tmp_path / "audio"),
        mureka_music_adapter=adapter,
    )
    project_id, run_id = _create_project_and_run(service)
    job = _create_mureka_job(service, project_id, run_id)
    original_store = service.audio_store.store_generated_provider_audio
    stored_path: dict[str, str] = {}

    def store_with_invalid_metadata(*args, **kwargs):
        metadata = original_store(*args, **kwargs)
        stored_path["relative"] = str(metadata["relative_path"])
        return {**metadata, "size_bytes": 0}

    monkeypatch.setattr(
        service.audio_store,
        "store_generated_provider_audio",
        store_with_invalid_metadata,
    )
    choice = MurekaMusicChoiceAudio(
        audio_bytes=b"ID3-invalid-take" * 20,
        output_id="output-invalid-local-metadata",
        index=0,
        provider_duration_ms=10_000,
        content_type="audio/mpeg",
        source_url="https://cdn.mureka.test/invalid.mp3",
    )
    with pytest.raises(ValidationError):
        service._build_mureka_take(  # noqa: SLF001
            job,
            choice,
            take_id="invalid-take",
        )
    assert stored_path["relative"]
    assert not (service.audio_store.root / stored_path["relative"]).exists()


def test_mureka_v3_single_file_reconciliation_cannot_claim_completion(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter = MurekaMusicAdapter(
        credential_reader=lambda: "offline-only-key",
        transport=httpx.MockTransport(lambda _request: httpx.Response(500)),
        base_url="https://mureka.test",
    )
    monkeypatch.setattr(AudioAssetStore, "_inspect", staticmethod(_fixed_mp3_inspection))
    service = MusicDirectorService(
        JsonProjectRepository(tmp_path / "projects"),
        audio_store=AudioAssetStore(tmp_path / "audio"),
        mureka_music_adapter=adapter,
    )
    project_id, run_id = _create_project_and_run(service)
    job = _create_mureka_job(service, project_id, run_id)
    assert job.compiler_version == MUREKA_COMPILER_VERSION
    with pytest.raises(
        GenerationReconciliationError,
        match="两个计费输出",
    ):
        service.reconcile_generation_job_with_audio(
            job.id,
            filename="one-file.mp3",
            content=b"ID3-one-file" * 20,
        )
    assert service.get_project(project_id).takes == []
