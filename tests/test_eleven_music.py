"""Offline contract tests for the Eleven Music adapter and generation boundary.

Every provider interaction here uses ``httpx.MockTransport``.  These tests
must remain safe to run without an ElevenLabs account or a local credential.
"""

from __future__ import annotations

import asyncio
import json
import shutil
import subprocess
from decimal import Decimal
from pathlib import Path

import httpx
import pytest

from app.backend.music_director.eleven_music_adapter import (
    ELEVEN_MUSIC_MODEL_ID,
    ELEVEN_MUSIC_OUTPUT_FORMAT,
    ElevenMusicAdapter,
    ElevenMusicAmbiguousSubmissionError,
    ElevenMusicRejectedError,
)
from app.backend.music_director.director import HeuristicMusicEngine
from app.backend.music_director.generation import (
    GENERATION_COMPILER_VERSION,
    _LyricBlock,
    _select_preview_blocks,
    build_local_quote,
    canonical_sha256,
    compile_generation_preflight,
)
from app.backend.music_director.models import (
    CreateGenerationJobRequest,
    CreateProjectRequest,
    ExecuteGenerationJobRequest,
    SelectRunRequest,
    StartRunRequest,
)
from app.backend.music_director.repository import JsonProjectRepository
from app.backend.music_director.service import (
    GenerationJobConflictError,
    MusicDirectorService,
)


TEST_API_KEY = "test-only-eleven-key-not-a-secret"


def _instrumental_request() -> CreateProjectRequest:
    return CreateProjectRequest(
        title="Signal Study",
        inspiration="在城市噪声和微弱光线之间，建立一首克制而有空间感的原创器乐作品",
        creation_mode="instrumental_music",
        intent="原创器乐歌曲",
        vocals="instrumental",
        target_duration_seconds=60,
    )


def _vocal_request() -> CreateProjectRequest:
    return CreateProjectRequest(
        title="Still Here",
        inspiration="一首关于城市噪声里仍能辨认彼此留下微弱信号的原创中文人声歌曲",
        creation_mode="vocal_song",
        intent="原创中文人声歌曲",
        vocals="vocal",
        lyrics_language="中文",
        target_duration_seconds=90,
    )


def _selected_service(
    tmp_path: Path,
    *,
    request: CreateProjectRequest,
    adapter: ElevenMusicAdapter,
) -> tuple[MusicDirectorService, str, str]:
    service = MusicDirectorService(
        JsonProjectRepository(tmp_path / "projects"),
        eleven_music_adapter=adapter,
    )
    project = service.create_project(request)
    run = service.create_run(project.id, StartRunRequest(engine="heuristic"))
    completed = asyncio.run(service.execute_run(project.id, run.id))
    assert completed.status == "SUCCEEDED"
    service.select_run(project.id, SelectRunRequest(run_id=run.id))
    return service, project.id, run.id


def _adapter(handler: httpx.AsyncBaseTransport | None = None) -> ElevenMusicAdapter:
    return ElevenMusicAdapter(
        credential_reader=lambda: TEST_API_KEY,
        transport=handler,
        base_url="https://eleven.test",
    )


def _job_execution_request(job) -> ExecuteGenerationJobRequest:
    return ExecuteGenerationJobRequest(
        authorize=True,
        expected_request_sha256=job.request_sha256,
        expected_max_cost_usd=job.quote.max_cost_usd,
    )


def test_thirty_second_quote_is_point_zero_seven_five_usd() -> None:
    quote = build_local_quote(duration_ms=30_000, max_cost_usd="0.10")

    assert quote.rate_usd_per_minute == Decimal("0.15")
    assert quote.estimated_cost_usd == Decimal("0.075000")
    assert float(quote.estimated_cost_usd) == 0.075
    assert quote.max_cost_usd == Decimal("0.10")


def test_full_vocal_plan_preserves_arrangement_durations_and_all_lyrics() -> None:
    run = HeuristicMusicEngine().direct("00000000-0000-0000-0000-000000000101", _vocal_request())
    package = run.outputs.generation_package
    song = run.outputs.song_plan
    assert package is not None and song is not None
    boundaries = [0, 8, 26, 45, 60, 82, 90]
    arrangement = [
        section.model_copy(
            update={
                "start_seconds": boundaries[index],
                "end_seconds": boundaries[index + 1],
            }
        )
        for index, section in enumerate(run.outputs.arrangement)
    ]

    preflight = compile_generation_preflight(
        generation_package=package,
        song_plan=song,
        duration_ms=90_000,
        max_cost_usd="0.30",
        music_dna=run.outputs.music_dna,
        vocal_design=run.outputs.vocal_design,
        arrangement=arrangement,
    )

    assert "prompt" not in preflight.payload
    plan = preflight.payload["composition_plan"]
    assert isinstance(plan, dict)
    chunks = plan["chunks"]
    assert isinstance(chunks, list) and chunks
    assert [chunk["duration_ms"] for chunk in chunks] == [
        8_000,
        18_000,
        19_000,
        15_000,
        22_000,
        8_000,
    ]
    assert sum(chunk["duration_ms"] for chunk in chunks) == 90_000
    assert all(3_000 <= chunk["duration_ms"] <= 120_000 for chunk in chunks)
    assert all(chunk["context_adherence"] == "high" for chunk in chunks)
    emitted = "\n".join(chunk["text"] for chunk in chunks)
    source_lines = [line for section in song.sections for line in section.lyrics]
    assert all(line in emitted for line in source_lines)
    assert preflight.lyrics_sha256 is not None


def test_vocal_preview_selects_nearby_verse_and_chorus_without_crushing_full_song() -> None:
    run = HeuristicMusicEngine().direct("00000000-0000-0000-0000-000000000111", _vocal_request())
    package = run.outputs.generation_package
    song = run.outputs.song_plan
    assert package is not None and song is not None

    preflight = compile_generation_preflight(
        generation_package=package,
        song_plan=song,
        duration_ms=30_000,
        max_cost_usd="0.10",
        music_dna=run.outputs.music_dna,
        vocal_design=run.outputs.vocal_design,
        source_vocal_direction="主歌气息感强、尾音微颤，副歌声音舒展但不要喊唱",
        arrangement=run.outputs.arrangement,
        is_preview=True,
    )

    plan = preflight.payload["composition_plan"]
    assert isinstance(plan, dict)
    chunks = plan["chunks"]
    assert isinstance(chunks, list)
    assert len(chunks) == 2
    assert sum(chunk["duration_ms"] for chunk in chunks) == 30_000
    emitted = "\n".join(chunk["text"] for chunk in chunks)
    verse = next(section for section in song.sections if section.name == "Verse")
    chorus = next(section for section in song.sections if section.name == "Chorus")
    bridge = next(section for section in song.sections if section.name == "Bridge")
    assert all(line in emitted for line in [*verse.lyrics, *chorus.lyrics])
    assert all(line not in emitted for line in bridge.lyrics)
    assert preflight.lyrics_sha256 is not None

    verse_chunk = next(chunk for chunk in chunks if "[Verse]" in chunk["text"])
    assert "close-miked intimate lead vocal" in verse_chunk["positive_styles"]
    assert "breathy delivery with audible natural breath" in verse_chunk["positive_styles"]
    assert "natural Mandarin prosody" in verse_chunk["positive_styles"]
    assert any("harmony" in style for style in verse_chunk["positive_styles"])
    assert {
        "robotic diction",
        "hard pitch correction",
        "constant vibrato",
        "metallic sibilance",
        "overcompressed lead vocals",
    }.issubset(verse_chunk["negative_styles"])
    assert 6 <= len(chunks[0]["positive_styles"]) <= 10
    assert all(len(chunk["positive_styles"]) <= 10 for chunk in chunks)
    assert chunks[0]["positive_styles"] != chunks[1]["positive_styles"]
    assert preflight.payload["store_for_inpainting"] is False


def test_preview_prefers_a_verse_followed_by_a_chorus_in_song_order() -> None:
    blocks = (
        _LyricBlock("Verse 1", ("第一段",), "near"),
        _LyricBlock("Pre-Chorus", ("预副歌",), "build"),
        _LyricBlock("Chorus", ("第一副歌",), "open"),
        _LyricBlock("Verse 2", ("第二段",), "near"),
        _LyricBlock("Pre-Chorus", ("第二预副歌",), "build"),
        _LyricBlock("Chorus", ("第二副歌",), "open"),
    )

    selected = _select_preview_blocks(blocks, 30_000)

    assert [block.name for block in selected] == ["Verse 1", "Chorus"]


def test_instrumental_preflight_uses_prompt_and_forces_instrumental() -> None:
    run = HeuristicMusicEngine().direct(
        "00000000-0000-0000-0000-000000000102", _instrumental_request()
    )
    package = run.outputs.generation_package
    assert package is not None

    preflight = compile_generation_preflight(
        generation_package=package,
        song_plan=None,
        duration_ms=30_000,
        max_cost_usd="0.10",
    )

    assert preflight.payload["model_id"] == ELEVEN_MUSIC_MODEL_ID
    assert preflight.payload["music_length_ms"] == 30_000
    assert preflight.payload["force_instrumental"] is True
    assert isinstance(preflight.payload["prompt"], str)
    assert "composition_plan" not in preflight.payload
    assert preflight.lyrics_sha256 is None


def test_mock_transport_verification_is_sanitized_and_compose_has_expected_headers() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if request.url.path == "/v1/user/subscription":
            return httpx.Response(
                200,
                json={
                    "tier": "creator",
                    "status": "active",
                    "api_key": TEST_API_KEY,
                    "character_count": 999999,
                },
            )
        assert request.url.path == "/v1/music"
        return httpx.Response(
            200,
            content=b"mock-mp3-bytes",
            headers={"content-type": "audio/mpeg", "song-id": "song-test-1"},
        )

    adapter = _adapter(httpx.MockTransport(handler))
    verification = asyncio.run(adapter.verify_subscription())
    result = asyncio.run(
        adapter.compose(
            {
                "prompt": "Original instrumental miniature with a wide, warm ending.",
                "music_length_ms": 3_000,
                "model_id": ELEVEN_MUSIC_MODEL_ID,
                "force_instrumental": True,
                "sign_with_c2pa": True,
                "store_for_inpainting": False,
            }
        )
    )

    assert verification.tier == "creator"
    assert verification.status == "active"
    assert TEST_API_KEY not in repr(verification)
    assert not hasattr(verification, "api_key")
    assert result.song_id == "song-test-1"
    assert result.content_type == "audio/mpeg"
    assert [request.url.path for request in seen] == ["/v1/user/subscription", "/v1/music"]
    music_request = seen[-1]
    assert music_request.url.params["output_format"] == ELEVEN_MUSIC_OUTPUT_FORMAT
    assert music_request.headers["xi-api-key"] == TEST_API_KEY
    assert json.loads(music_request.content)["model_id"] == ELEVEN_MUSIC_MODEL_ID


def test_adapter_classifies_explicit_rejection_and_ambiguous_failures() -> None:
    payload = {
        "prompt": "Original instrumental miniature.",
        "music_length_ms": 3_000,
        "model_id": ELEVEN_MUSIC_MODEL_ID,
        "force_instrumental": True,
        "sign_with_c2pa": True,
        "store_for_inpainting": False,
    }

    rejected = _adapter(
        httpx.MockTransport(
            lambda request: httpx.Response(
                401,
                json={"detail": {"code": "unauthorized", "message": f"bad {TEST_API_KEY}"}},
            )
        )
    )
    with pytest.raises(ElevenMusicRejectedError) as rejection:
        asyncio.run(rejected.compose(payload))
    assert rejection.value.status_code == 401
    assert rejection.value.ambiguous_submission is False
    assert TEST_API_KEY not in str(rejection.value)

    server_error = _adapter(httpx.MockTransport(lambda request: httpx.Response(503)))
    with pytest.raises(ElevenMusicAmbiguousSubmissionError) as unavailable:
        asyncio.run(server_error.compose(payload))
    assert unavailable.value.code == "AMBIGUOUS_PROVIDER_SUBMISSION"
    assert unavailable.value.ambiguous_submission is True

    def timeout_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("offline test timeout", request=request)

    timeout = _adapter(httpx.MockTransport(timeout_handler))
    with pytest.raises(ElevenMusicAmbiguousSubmissionError) as transport_error:
        asyncio.run(timeout.compose(payload))
    assert transport_error.value.code == "AMBIGUOUS_NETWORK_SUBMISSION"
    assert transport_error.value.ambiguous_submission is True


def test_service_preflight_is_zero_cost_and_repeat_claim_is_single_use(tmp_path: Path) -> None:
    calls: list[str] = []

    def must_not_call_provider(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.path)
        raise AssertionError("zero-cost preflight and local claim must not call a provider")

    service, project_id, run_id = _selected_service(
        tmp_path,
        request=_instrumental_request(),
        adapter=_adapter(httpx.MockTransport(must_not_call_provider)),
    )
    job = service.create_generation_job(
        project_id,
        CreateGenerationJobRequest(
            run_id=run_id,
            duration_seconds=30,
            max_cost_usd=0.10,
            terms_attested=True,
        ),
    )

    assert job.status == "AWAITING_AUTHORIZATION"
    assert job.compiler_version == GENERATION_COMPILER_VERSION
    assert job.payload_sha256 == canonical_sha256(job.request_payload)
    assert job.payload_sha256 != job.request_sha256
    assert job.quote.estimated_cost_usd == 0.075
    assert calls == []
    first, first_claimed = service.claim_generation_job(job.id, _job_execution_request(job))
    second, second_claimed = service.claim_generation_job(job.id, _job_execution_request(job))

    assert first_claimed is True
    assert second_claimed is False
    assert first.status == "SUBMITTING"
    assert second.status == "SUBMITTING"
    assert first.authorized_at is not None
    assert first.submitted_at is None
    assert calls == []


def test_service_rejects_tampered_frozen_payload_before_authorization(tmp_path: Path) -> None:
    calls: list[str] = []

    def must_not_call_provider(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.path)
        raise AssertionError("a payload integrity failure must remain local")

    service, project_id, run_id = _selected_service(
        tmp_path,
        request=_instrumental_request(),
        adapter=_adapter(httpx.MockTransport(must_not_call_provider)),
    )
    job = service.create_generation_job(
        project_id,
        CreateGenerationJobRequest(
            run_id=run_id,
            duration_seconds=30,
            max_cost_usd=0.10,
            terms_attested=True,
        ),
    )

    def tamper_payload(project) -> None:
        project.generation_jobs = [
            item.model_copy(
                update={"request_payload": {**item.request_payload, "prompt": "tampered"}}
            )
            if item.id == job.id
            else item
            for item in project.generation_jobs
        ]

    service.repository.mutate(project_id, tamper_payload)
    tampered = service.get_generation_job(job.id)

    with pytest.raises(GenerationJobConflictError, match="integrity check"):
        service.claim_generation_job(tampered.id, _job_execution_request(tampered))

    assert service.get_generation_job(job.id).status == "AWAITING_AUTHORIZATION"
    assert calls == []


def test_service_blocks_named_work_in_exact_provider_payload_before_job_creation(
    tmp_path: Path,
) -> None:
    calls: list[str] = []

    def must_not_call_provider(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.path)
        raise AssertionError("provider must not be called by a rejected local preflight")

    service, project_id, run_id = _selected_service(
        tmp_path,
        request=_instrumental_request(),
        adapter=_adapter(httpx.MockTransport(must_not_call_provider)),
    )

    def inject_named_work(project) -> None:
        selected = next(item for item in project.runs if item.id == run_id)
        assert selected.outputs.generation_package is not None
        selected.outputs.generation_package.prompt_en = (
            "Create a cinematic cue reminiscent of Interstellar."
        )

    service.repository.mutate(project_id, inject_named_work)

    with pytest.raises(GenerationJobConflictError, match="existing film"):
        service.create_generation_job(
            project_id,
            CreateGenerationJobRequest(
                run_id=run_id,
                duration_seconds=30,
                max_cost_usd=0.10,
                terms_attested=True,
            ),
        )

    assert calls == []
    assert service.get_project(project_id).generation_jobs == []


def test_legacy_preflight_is_blocked_after_generation_compiler_upgrade(tmp_path: Path) -> None:
    service, project_id, run_id = _selected_service(
        tmp_path,
        request=_instrumental_request(),
        adapter=_adapter(),
    )
    job = service.create_generation_job(
        project_id,
        CreateGenerationJobRequest(
            run_id=run_id,
            duration_seconds=30,
            max_cost_usd=0.10,
            terms_attested=True,
        ),
    )

    def downgrade_compiler(project):
        project.generation_jobs = [
            item.model_copy(update={"compiler_version": "legacy-unversioned"})
            if item.id == job.id
            else item
            for item in project.generation_jobs
        ]

    service.repository.mutate(project_id, downgrade_compiler)
    legacy_job = service.get_generation_job(job.id)

    with pytest.raises(
        GenerationJobConflictError,
        match="compiler (?:changed|is not an executable frozen version)",
    ):
        service.claim_generation_job(
            legacy_job.id,
            _job_execution_request(legacy_job),
        )


def test_restart_before_paid_submission_is_not_marked_ambiguous(tmp_path: Path) -> None:
    service, project_id, run_id = _selected_service(
        tmp_path,
        request=_instrumental_request(),
        adapter=_adapter(),
    )
    job = service.create_generation_job(
        project_id,
        CreateGenerationJobRequest(
            run_id=run_id,
            duration_seconds=30,
            max_cost_usd=0.10,
            terms_attested=True,
        ),
    )
    claimed, did_claim = service.claim_generation_job(
        job.id, _job_execution_request(job)
    )
    assert did_claim is True
    assert claimed.submitted_at is None

    assert service.recover_interrupted_runs() == 1
    recovered = service.get_generation_job(job.id)
    assert recovered.status == "REJECTED"
    assert recovered.error is not None
    assert recovered.error.code == "INTERRUPTED_BEFORE_PROVIDER_SUBMISSION"
    assert recovered.error.ambiguous_submission is False


def test_service_quarantines_audio_without_song_id_as_unknown_submission(tmp_path: Path) -> None:
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.path)
        if request.url.path == "/v1/user/subscription":
            return httpx.Response(200, json={"tier": "creator", "status": "active"})
        assert request.url.path == "/v1/music"
        return httpx.Response(200, content=b"unverified-provider-audio", headers={"content-type": "audio/mpeg"})

    service, project_id, run_id = _selected_service(
        tmp_path,
        request=_instrumental_request(),
        adapter=_adapter(httpx.MockTransport(handler)),
    )
    job = service.create_generation_job(
        project_id,
        CreateGenerationJobRequest(run_id=run_id, duration_seconds=30, max_cost_usd=0.10, terms_attested=True),
    )
    _, claimed = service.claim_generation_job(job.id, _job_execution_request(job))
    assert claimed is True

    finished = asyncio.run(service.execute_generation_job(job.id))

    assert finished.status == "UNKNOWN_SUBMISSION"
    assert finished.error is not None
    assert finished.error.code == "MISSING_PROVIDER_SONG_ID"
    assert finished.error.ambiguous_submission is True
    assert finished.submitted_at is not None
    assert finished.quarantine_path is not None
    assert (tmp_path / "audio" / finished.quarantine_path).is_file()
    assert calls == ["/v1/user/subscription", "/v1/music"]


def _thirty_second_48k_mp3() -> bytes:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        pytest.skip("ffmpeg is unavailable; cannot perform physical MP3 verification")
    generated = subprocess.run(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=48000",
            "-t",
            "30",
            "-ac",
            "1",
            "-ar",
            "48000",
            "-c:a",
            "libmp3lame",
            "-b:a",
            "192k",
            "-f",
            "mp3",
            "pipe:1",
        ],
        check=False,
        capture_output=True,
    )
    if generated.returncode != 0 or not generated.stdout:
        pytest.skip("ffmpeg could not encode a 48 kHz MP3 in this environment")
    return generated.stdout


def test_verified_provider_audio_becomes_a_physically_validated_take(tmp_path: Path) -> None:
    mp3 = _thirty_second_48k_mp3()
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.path)
        if request.url.path == "/v1/user/subscription":
            return httpx.Response(200, json={"tier": "creator", "status": "active"})
        assert request.url.path == "/v1/music"
        return httpx.Response(
            200,
            content=mp3,
            headers={"content-type": "audio/mpeg", "song-id": "song-physical-test"},
        )

    service, project_id, run_id = _selected_service(
        tmp_path,
        request=_instrumental_request(),
        adapter=_adapter(httpx.MockTransport(handler)),
    )
    job = service.create_generation_job(
        project_id,
        CreateGenerationJobRequest(run_id=run_id, duration_seconds=30, max_cost_usd=0.10, terms_attested=True),
    )
    _, claimed = service.claim_generation_job(job.id, _job_execution_request(job))
    assert claimed is True

    finished = asyncio.run(service.execute_generation_job(job.id))
    project = service.get_project(project_id)

    assert finished.status == "VERIFIED"
    assert finished.provider_song_id == "song-physical-test"
    assert finished.take_id is not None
    take = next(take for take in project.takes if take.id == finished.take_id)
    persisted = tmp_path / "audio" / take.relative_path
    assert persisted.is_file()
    assert persisted.read_bytes() == mp3
    assert take.origin == "generated_api"
    assert take.provider == "Eleven Music"
    assert take.codec == "MP3"
    assert take.sample_rate_hz == 48_000
    assert take.duration_seconds is not None and 29.5 <= take.duration_seconds <= 30.5
    assert take.audio_qc is not None
    assert take.audio_qc.level == "TECHNICAL_ATTENTION"
    assert take.audio_qc.sha256 == take.sha256
    assert take.audio_qc.metrics.integrated_lufs is not None
    assert take.audio_qc.metrics.true_peak_dbtp is not None
    assert take.deterministic_audio_analysis is not None
    assert take.quality_assessment is not None
    assert calls == ["/v1/user/subscription", "/v1/music"]


def test_local_analysis_failure_keeps_verified_audio_and_provider_call_count(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mp3 = _thirty_second_48k_mp3()
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.path)
        if request.url.path == "/v1/user/subscription":
            return httpx.Response(200, json={"tier": "creator", "status": "active"})
        assert request.url.path == "/v1/music"
        return httpx.Response(
            200,
            content=mp3,
            headers={"content-type": "audio/mpeg", "song-id": "song-analysis-failure"},
        )

    service, project_id, run_id = _selected_service(
        tmp_path,
        request=_instrumental_request(),
        adapter=_adapter(httpx.MockTransport(handler)),
    )
    job = service.create_generation_job(
        project_id,
        CreateGenerationJobRequest(
            run_id=run_id,
            duration_seconds=30,
            max_cost_usd=0.10,
            terms_attested=True,
        ),
    )
    _, claimed = service.claim_generation_job(job.id, _job_execution_request(job))
    assert claimed is True

    def unavailable_audio_qc(_path: str):
        raise RuntimeError("offline QC unavailable")

    monkeypatch.setattr(
        "app.backend.music_director.service.analyze_audio_qc",
        unavailable_audio_qc,
    )

    finished = asyncio.run(service.execute_generation_job(job.id))
    persisted_job = service.get_generation_job(job.id)
    project = service.get_project(project_id)

    assert finished.status == "VERIFIED"
    assert persisted_job.status == "VERIFIED"
    assert finished.error is None
    assert finished.take_id is not None
    take = next(item for item in project.takes if item.id == finished.take_id)
    assert (tmp_path / "audio" / take.relative_path).read_bytes() == mp3
    assert take.audio_qc is None
    assert take.deterministic_audio_analysis is not None
    assert take.quality_assessment is not None
    reanalyzed = service.analyze_take_physical(project_id, take.id)
    assert reanalyzed.audio_qc is None
    assert reanalyzed.deterministic_audio_analysis is not None
    assert reanalyzed.quality_assessment is not None
    assert calls == ["/v1/user/subscription", "/v1/music"]
