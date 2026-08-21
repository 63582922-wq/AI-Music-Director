"""Offline contracts for the MiniMax Music Token Plan adapter.

No test in this module may read a real credential or contact MiniMax. Provider
and expiring-asset requests use ``httpx.MockTransport`` exclusively.
"""

from __future__ import annotations

import asyncio
import json
import shutil
import subprocess
from pathlib import Path

import httpx
import pytest

from app.backend.music_director.audio_assets import AudioAssetStore
from app.backend.music_director.director import HeuristicMusicEngine
from app.backend.music_director.generation import GenerationPreflightError
from app.backend.music_director.minimax_generation import (
    MINIMAX_COMPILER_VERSION,
    MINIMAX_DEFAULT_MODEL_ID,
    MINIMAX_OUTPUT_FORMAT,
    _bounded_prompt_component,
    _normalized_lyric_tag,
    compile_minimax_generation_preflight,
)
from app.backend.music_director.minimax_music_adapter import (
    MiniMaxMusicAdapter,
    MiniMaxMusicAmbiguousSubmissionError,
    MiniMaxMusicInvalidResponseError,
    MiniMaxMusicRejectedError,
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


TEST_TOKEN_PLAN_KEY = "test-only-minimax-token-plan-key"


def _instrumental_request() -> CreateProjectRequest:
    return CreateProjectRequest(
        title="Second Provider Study",
        inspiration="以克制的木吉他、低密度打击和微弱环境纹理创作一首原创器乐作品",
        creation_mode="instrumental_music",
        intent="原创器乐作品",
        vocals="instrumental",
        target_duration_seconds=60,
    )


def _vocal_request() -> CreateProjectRequest:
    return CreateProjectRequest(
        title="Window Signal",
        inspiration="一首关于深夜窗边仍然能辨认彼此信号的原创中文人声歌曲",
        creation_mode="vocal_song",
        intent="原创中文人声歌曲",
        vocals="vocal",
        lyrics_language="中文",
        target_duration_seconds=90,
    )


def _direct(request: CreateProjectRequest):
    return HeuristicMusicEngine().direct(
        "00000000-0000-0000-0000-000000000301",
        request,
    )


def _adapter(transport: httpx.AsyncBaseTransport | None = None) -> MiniMaxMusicAdapter:
    return MiniMaxMusicAdapter(
        credential_reader=lambda: TEST_TOKEN_PLAN_KEY,
        transport=transport,
        base_url="https://api.minimaxi.test",
    )


def _selected_service(
    tmp_path: Path,
    *,
    adapter: MiniMaxMusicAdapter,
) -> tuple[MusicDirectorService, str, str]:
    service = MusicDirectorService(
        JsonProjectRepository(tmp_path / "projects"),
        audio_store=AudioAssetStore(tmp_path / "audio"),
        minimax_music_adapter=adapter,
    )
    project = service.create_project(_instrumental_request())
    run = service.create_run(project.id, StartRunRequest(engine="heuristic"))
    completed = asyncio.run(service.execute_run(project.id, run.id))
    assert completed.status == "SUCCEEDED"
    service.select_run(project.id, SelectRunRequest(run_id=run.id))
    return service, project.id, run.id


def _execution_request(job) -> ExecuteGenerationJobRequest:
    return ExecuteGenerationJobRequest(
        authorize=True,
        expected_request_sha256=job.request_sha256,
        expected_max_generation_requests=1,
    )


def test_default_preflight_uses_music_3_and_token_plan_without_usd() -> None:
    run = _direct(_instrumental_request())
    package = run.outputs.generation_package
    assert package is not None

    preflight = compile_minimax_generation_preflight(
        generation_package=package,
        song_plan=None,
        target_duration_ms=60_000,
        music_dna=run.outputs.music_dna,
    )

    assert preflight.external_requests == 0
    assert preflight.payload["model"] == MINIMAX_DEFAULT_MODEL_ID == "music-3.0"
    assert preflight.payload["output_format"] == "url"
    assert preflight.payload["is_instrumental"] is True
    assert preflight.payload["lyrics_optimizer"] is False
    assert preflight.payload["aigc_watermark"] is False
    assert "lyrics" not in preflight.payload
    assert "duration" not in preflight.payload
    assert "duration_seconds" not in preflight.payload
    assert "music_length_ms" not in preflight.payload
    assert "actual duration is provider inferred" in preflight.payload["prompt"]

    quote = preflight.quote.as_model_kwargs()
    assert quote["billing_mode"] == "token_plan_quota"
    assert quote["catalog_value_cny"] == 1.0
    assert quote["estimated_points_if_fallback"] == 143
    assert quote["max_generation_requests"] == 1
    assert quote["rate_usd_per_minute"] is None
    assert quote["estimated_cost_usd"] is None
    assert quote["max_cost_usd"] is None
    assert "No USD estimate" in quote["boundary"]


def test_music_2_6_is_explicit_compatibility_and_cover_is_not_enabled() -> None:
    run = _direct(_instrumental_request())
    package = run.outputs.generation_package
    assert package is not None

    compatible = compile_minimax_generation_preflight(
        generation_package=package,
        song_plan=None,
        target_duration_ms=60_000,
        model_id="music-2.6",
    )
    assert compatible.payload["model"] == "music-2.6"

    with pytest.raises(GenerationPreflightError) as unsupported:
        compile_minimax_generation_preflight(
            generation_package=package,
            song_plan=None,
            target_duration_ms=60_000,
            model_id="music-cover",
        )
    assert unsupported.value.code == "MINIMAX_MODEL_UNSUPPORTED"


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("Pre-Chorus 1", "Pre Chorus"),
        ("Post Chorus", "Post Chorus"),
        ("Instrumental Interlude", "Interlude"),
        ("Guitar Solo", "Solo"),
        ("Build-Up", "Build Up"),
    ],
)
def test_free_form_section_names_compile_to_documented_minimax_tags(
    source: str,
    expected: str,
) -> None:
    assert _normalized_lyric_tag(source) == expected


def test_vocal_preflight_preserves_reviewed_lyrics_without_provider_rewrite() -> None:
    run = _direct(_vocal_request())
    package = run.outputs.generation_package
    song = run.outputs.song_plan
    assert package is not None and song is not None

    preflight = compile_minimax_generation_preflight(
        generation_package=package,
        song_plan=song,
        target_duration_ms=90_000,
        vocal_design=run.outputs.vocal_design,
    )

    assert preflight.vocal_status == "required"
    assert preflight.payload["lyrics_optimizer"] is False
    assert "is_instrumental" not in preflight.payload
    lyrics = preflight.payload["lyrics"]
    assert isinstance(lyrics, str)
    assert preflight.lyrics_sha256 is not None
    for section in song.sections:
        assert all(line in lyrics for line in section.lyrics)
    assert "[Verse]" in lyrics
    assert "[Chorus]" in lyrics


def test_vocal_preflight_moves_speaker_labels_out_of_sung_lyrics() -> None:
    run = _direct(_vocal_request())
    package = run.outputs.generation_package
    song = run.outputs.song_plan
    assert package is not None and song is not None

    labeled_first = song.sections[0].model_copy(
        update={"lyrics": ["男：别回头", "女：我还在这里"]}
    )
    labeled_song = song.model_copy(
        update={"sections": [labeled_first, *song.sections[1:]]}
    )
    labeled_package = package.model_copy(
        update={
            "lyric_content": "\n".join(
                line
                for section in labeled_song.sections
                for line in section.lyrics
            )
        }
    )

    preflight = compile_minimax_generation_preflight(
        generation_package=labeled_package,
        song_plan=labeled_song,
        target_duration_ms=90_000,
        vocal_design=run.outputs.vocal_design,
    )

    lyrics = preflight.payload["lyrics"]
    assert "男：" not in lyrics
    assert "女：" not in lyrics
    assert "别回头" in lyrics
    assert "我还在这里" in lyrics
    assert "alternate male and female lead vocals" in preflight.payload["prompt"]


def test_rich_vocal_direction_compiles_within_minimax_prompt_budget() -> None:
    run = _direct(_vocal_request())
    package = run.outputs.generation_package
    song = run.outputs.song_plan
    music_dna = run.outputs.music_dna
    vocal_design = run.outputs.vocal_design
    assert package is not None and song is not None
    assert music_dna is not None and vocal_design is not None

    rich_package = package.model_copy(
        update={
            "prompt_en": (
                "Original ascent narrative with suppressed verses, widening choruses, "
                "orchestral trap percussion, a near-silent bridge, and a final release. "
            )
            * 30,
            "negative_guidance": [
                "Avoid artist imitation, copyrighted melodies, excessive tuning, and generic triumph."
                for _ in range(8)
            ],
        }
    )
    rich_music_dna = music_dna.model_copy(
        update={
            "dynamic_arc": (
                "Build from sparse pressure to a controlled, original final release while preserving vocal clarity. "
            )
            * 12,
        }
    )
    rich_vocal_design = vocal_design.model_copy(
        update={
            "character": "A resilient original narrator balancing fatigue and resolve. " * 8,
            "delivery": "Clear rhythmic verses, rising half-sung transitions, and an open final chorus. " * 10,
            "harmony_strategy": "Restrained doubles grow into broad but intelligible group responses. " * 8,
        }
    )

    first = compile_minimax_generation_preflight(
        generation_package=rich_package,
        song_plan=song,
        target_duration_ms=180_000,
        music_dna=rich_music_dna,
        vocal_design=rich_vocal_design,
    )
    second = compile_minimax_generation_preflight(
        generation_package=rich_package,
        song_plan=song,
        target_duration_ms=180_000,
        music_dna=rich_music_dna,
        vocal_design=rich_vocal_design,
        now=first.quote.created_at,
    )

    prompt = first.payload["prompt"]
    assert isinstance(prompt, str)
    assert 1_500 < len(prompt) <= 2_000
    assert "Creative direction:" in prompt
    assert "Music DNA:" in prompt
    assert "Sound and arc:" in prompt
    assert "Vocal direction:" in prompt
    assert "Creative duration target: approximately 180 seconds" in prompt
    assert "Avoid:" in prompt
    assert first.payload["lyrics"] == second.payload["lyrics"]
    assert first.request_sha256 == second.request_sha256


def test_minimax_prompt_budget_keeps_complete_units_or_drops_them() -> None:
    source = (
        "Creative direction: First complete sentence. "
        "Second complete sentence. "
        "Third sentence is deliberately too long to fit the remaining budget."
    )

    assert _bounded_prompt_component(source, 70) == (
        "Creative direction: First complete sentence; Second complete sentence…"
    )
    assert _bounded_prompt_component(
        "Supercalifragilisticexpialidocious",
        10,
    ) == ""


def test_minimax_request_schema_rejects_a_usd_cap() -> None:
    with pytest.raises(ValueError, match="does not accept a USD cost cap"):
        CreateGenerationJobRequest(
            run_id="00000000-0000-0000-0000-000000000302",
            adapter="minimax_music",
            duration_seconds=60,
            max_cost_usd=0.10,
            terms_attested=True,
        )


def test_adapter_verifies_subscription_then_submits_once_and_downloads_without_key() -> None:
    seen: list[tuple[str, str, str | None]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(
            (
                request.method,
                request.url.host or "",
                request.headers.get("authorization"),
            )
        )
        if request.url.host == "www.minimaxi.com":
            assert request.url.path == "/v1/token_plan/remains"
            assert request.headers["authorization"] == f"Bearer {TEST_TOKEN_PLAN_KEY}"
            return httpx.Response(200, json={"remaining": "deliberately-not-retained"})
        if request.url.host == "api.minimaxi.test":
            assert request.url.path == "/v1/music_generation"
            assert request.headers["authorization"] == f"Bearer {TEST_TOKEN_PLAN_KEY}"
            payload = json.loads(request.content)
            assert payload["model"] == "music-3.0"
            assert payload["output_format"] == "url"
            return httpx.Response(
                200,
                json={
                    "data": {
                        "audio": "https://assets.example.com/generated.mp3?temporary=1",
                        "status": 2,
                    },
                    "trace_id": "trace-offline-1",
                    "extra_info": {"music_duration": 73_214},
                    "base_resp": {"status_code": 0, "status_msg": "success"},
                },
            )
        assert request.url.host == "assets.example.com"
        assert request.url.path == "/generated.mp3"
        assert "authorization" not in request.headers
        return httpx.Response(
            200,
            content=b"offline-mock-audio",
            headers={"content-type": "audio/mpeg"},
        )

    adapter = _adapter(httpx.MockTransport(handler))
    verification = asyncio.run(adapter.verify_token_plan())
    result = asyncio.run(
        adapter.compose(
            {
                "model": "music-3.0",
                "prompt": "Original restrained instrumental with warm acoustic detail.",
                "stream": False,
                "output_format": "url",
                "audio_setting": {
                    "sample_rate": 44_100,
                    "bitrate": 256_000,
                    "format": "mp3",
                },
                "lyrics_optimizer": False,
                "aigc_watermark": False,
                "is_instrumental": True,
            }
        )
    )

    assert TEST_TOKEN_PLAN_KEY not in repr(verification)
    assert result.trace_id == "trace-offline-1"
    assert result.provider_duration_ms == 73_214
    assert result.audio_bytes == b"offline-mock-audio"
    assert [item[:2] for item in seen] == [
        ("GET", "www.minimaxi.com"),
        ("POST", "api.minimaxi.test"),
        ("GET", "assets.example.com"),
    ]


def test_adapter_classifies_rejection_ambiguity_and_unsafe_asset_url() -> None:
    payload = {
        "model": "music-3.0",
        "prompt": "Original instrumental miniature.",
        "stream": False,
        "output_format": "url",
        "audio_setting": {
            "sample_rate": 44_100,
            "bitrate": 256_000,
            "format": "mp3",
        },
        "lyrics_optimizer": False,
        "aigc_watermark": False,
        "is_instrumental": True,
    }

    rejected = _adapter(
        httpx.MockTransport(
            lambda request: httpx.Response(
                401,
                json={
                    "base_resp": {
                        "status_code": 1004,
                        "status_msg": f"bad token {TEST_TOKEN_PLAN_KEY}",
                    }
                },
            )
        )
    )
    with pytest.raises(MiniMaxMusicRejectedError) as rejection:
        asyncio.run(rejected.compose(payload))
    assert rejection.value.ambiguous_submission is False
    assert TEST_TOKEN_PLAN_KEY not in str(rejection.value)

    unavailable = _adapter(
        httpx.MockTransport(lambda request: httpx.Response(503))
    )
    with pytest.raises(MiniMaxMusicAmbiguousSubmissionError) as ambiguous:
        asyncio.run(unavailable.compose(payload))
    assert ambiguous.value.ambiguous_submission is True

    unsafe = _adapter(
        httpx.MockTransport(
            lambda request: httpx.Response(
                200,
                json={
                    "data": {"audio": "http://127.0.0.1/private.mp3"},
                    "trace_id": "trace-unsafe",
                    "base_resp": {"status_code": 0},
                },
            )
        )
    )
    with pytest.raises(MiniMaxMusicInvalidResponseError) as invalid:
        asyncio.run(unsafe.compose(payload))
    assert invalid.value.code == "UNSAFE_ASSET_URL"


def test_local_preflight_and_authorization_cap_make_no_provider_request(
    tmp_path: Path,
) -> None:
    calls: list[str] = []

    def must_not_call_provider(request: httpx.Request) -> httpx.Response:
        calls.append(str(request.url))
        raise AssertionError("preflight and local claim must not call MiniMax")

    service, project_id, run_id = _selected_service(
        tmp_path,
        adapter=_adapter(httpx.MockTransport(must_not_call_provider)),
    )
    job = service.create_generation_job(
        project_id,
        CreateGenerationJobRequest(
            run_id=run_id,
            adapter="minimax_music",
            model_id="music-3.0",
            duration_mode="custom",
            duration_seconds=60,
            terms_attested=True,
        ),
    )

    assert calls == []
    assert job.status == "AWAITING_AUTHORIZATION"
    assert job.adapter == "minimax_music"
    assert job.provider == "minimax"
    assert job.model_id == "music-3.0"
    assert job.output_format == MINIMAX_OUTPUT_FORMAT
    assert job.compiler_version == MINIMAX_COMPILER_VERSION
    assert job.duration_contract == "provider_inferred_target"
    assert job.quote.billing_mode == "token_plan_quota"
    assert job.quote.max_generation_requests == 1
    assert job.quote.estimated_cost_usd is None
    assert job.quote.max_cost_usd is None

    with pytest.raises(GenerationJobConflictError, match="request cap"):
        service.claim_generation_job(
            job.id,
            ExecuteGenerationJobRequest(
                authorize=True,
                expected_request_sha256=job.request_sha256,
            ),
        )

    claimed, did_claim = service.claim_generation_job(
        job.id,
        _execution_request(job),
    )
    repeated, did_repeat = service.claim_generation_job(
        job.id,
        _execution_request(job),
    )
    assert did_claim is True
    assert did_repeat is False
    assert claimed.status == repeated.status == "SUBMITTING"
    assert calls == []


def _three_second_44k_mp3() -> bytes:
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
            "sine=frequency=330:sample_rate=44100",
            "-t",
            "3",
            "-ac",
            "2",
            "-ar",
            "44100",
            "-c:a",
            "libmp3lame",
            "-b:a",
            "256k",
            "-f",
            "mp3",
            "pipe:1",
        ],
        check=False,
        capture_output=True,
    )
    if generated.returncode != 0 or not generated.stdout:
        pytest.skip("ffmpeg could not encode a 44.1 kHz MP3 in this environment")
    return generated.stdout


def test_verified_minimax_url_becomes_a_physical_take_without_exact_duration_claim(
    tmp_path: Path,
) -> None:
    mp3 = _three_second_44k_mp3()

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "www.minimaxi.com":
            return httpx.Response(200, json={"ok": True})
        if request.url.host == "api.minimaxi.test":
            return httpx.Response(
                200,
                json={
                    "data": {"audio": "https://assets.example.com/physical.mp3"},
                    "trace_id": "trace-physical-minimax",
                    "extra_info": {"music_duration": 3_030},
                    "base_resp": {"status_code": 0, "status_msg": "success"},
                },
            )
        assert request.url.host == "assets.example.com"
        assert "authorization" not in request.headers
        return httpx.Response(
            200,
            content=mp3,
            headers={"content-type": "audio/mpeg"},
        )

    service, project_id, run_id = _selected_service(
        tmp_path,
        adapter=_adapter(httpx.MockTransport(handler)),
    )
    job = service.create_generation_job(
        project_id,
        CreateGenerationJobRequest(
            run_id=run_id,
            adapter="minimax_music",
            duration_mode="custom",
            duration_seconds=3,
            terms_attested=True,
        ),
    )
    _, claimed = service.claim_generation_job(job.id, _execution_request(job))
    assert claimed is True

    finished = asyncio.run(service.execute_generation_job(job.id))
    project = service.get_project(project_id)

    assert finished.status == "VERIFIED"
    assert finished.provider_song_id == "trace-physical-minimax"
    assert finished.provider_reported_duration_ms == 3_030
    assert finished.take_id is not None
    take = next(item for item in project.takes if item.id == finished.take_id)
    persisted = tmp_path / "audio" / take.relative_path
    assert persisted.is_file()
    assert persisted.read_bytes() == mp3
    assert take.provider == "MiniMax Music"
    assert take.adapter == "minimax_music"
    assert take.model_id == "music-3.0"
    assert take.provider_reported_duration_ms == 3_030
    assert take.codec == "MP3"
    assert take.sample_rate_hz == 44_100
    assert take.duration_seconds is not None and 2.5 <= take.duration_seconds <= 3.5
