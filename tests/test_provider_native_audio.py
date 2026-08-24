"""Offline contracts for preserving Provider-original audio formats.

No test in this module reads credentials or contacts a real Provider.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from pathlib import Path

import httpx
import pytest

from app.backend.music_director.audio_assets import AudioAssetError, AudioAssetStore
from app.backend.music_director.director import HeuristicMusicEngine
from app.backend.music_director.generation_projection import compile_generation_projection
from app.backend.music_director.models import CreateProjectRequest, CreativeProject
from app.backend.music_director.stable_audio_adapter import (
    STABLE_AUDIO_MODEL_ID,
    STABLE_AUDIO_OUTPUT_FORMAT,
    StableAudioAdapter,
)


def _inspection(codec: str) -> dict[str, int | float | str]:
    return {
        "duration_seconds": 10.0,
        "codec": codec,
        "sample_rate_hz": 44_100,
        "channels": 2,
        "bitrate_bps": 1_411_200 if codec == "WAV" else 320_000,
    }


@pytest.mark.parametrize(
    ("codec", "content_type", "suffix", "canonical_mime"),
    [
        ("MP3", "audio/mpeg", ".mp3", "audio/mpeg"),
        ("WAV", "audio/x-wav", ".wav", "audio/wav"),
        ("FLAC", "audio/flac", ".flac", "audio/flac"),
    ],
)
def test_provider_original_bytes_keep_physical_codec_extension_and_checksum(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    codec: str,
    content_type: str,
    suffix: str,
    canonical_mime: str,
) -> None:
    content = f"offline-{codec}-provider-original".encode()
    monkeypatch.setattr(
        AudioAssetStore,
        "_inspect",
        staticmethod(lambda _content: _inspection(codec)),
    )
    store = AudioAssetStore(tmp_path / "audio")

    metadata = store.store_generated_provider_audio(
        "project-a",
        f"take-{codec.lower()}",
        content,
        provider_slug="offline-provider",
        expected_codecs=(codec,),
        expected_sample_rate_hz=44_100,
        expected_duration_seconds=10,
        declared_content_type=content_type,
    )

    persisted = store.root / metadata["relative_path"]
    assert persisted.suffix == suffix
    assert persisted.read_bytes() == content
    assert metadata["codec"] == codec
    assert metadata["mime_type"] == canonical_mime


def test_provider_header_codec_mismatch_is_not_promoted(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        AudioAssetStore,
        "_inspect",
        staticmethod(lambda _content: _inspection("WAV")),
    )
    store = AudioAssetStore(tmp_path / "audio")

    with pytest.raises(AudioAssetError, match="Content-Type"):
        store.store_generated_provider_audio(
            "project-a",
            "take-mismatch",
            b"offline-wav",
            provider_slug="offline-provider",
            expected_codecs=("WAV",),
            expected_sample_rate_hz=44_100,
            expected_duration_seconds=10,
            declared_content_type="audio/mpeg",
        )

    assert not list((tmp_path / "audio" / "project-a").glob("*"))


@pytest.mark.parametrize(
    "content_type",
    [
        "application/octet-stream",
        "binary/octet-stream",
        "application/download",
        "application/x-download",
    ],
)
def test_generic_download_mime_relies_on_physical_codec_validation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    content_type: str,
) -> None:
    content = b"offline-wav-from-generic-download"
    monkeypatch.setattr(
        AudioAssetStore,
        "_inspect",
        staticmethod(lambda _content: _inspection("WAV")),
    )
    store = AudioAssetStore(tmp_path / "audio")

    metadata = store.store_generated_provider_audio(
        "project-a",
        "take-generic-wav",
        content,
        provider_slug="offline-provider",
        expected_codecs=("WAV",),
        expected_sample_rate_hz=44_100,
        expected_duration_seconds=10,
        declared_content_type=content_type,
    )

    assert metadata["codec"] == "WAV"
    assert metadata["mime_type"] == "audio/wav"
    assert (store.root / metadata["relative_path"]).read_bytes() == content


def test_non_mp3_quarantine_preserves_extension_and_remains_locally_readable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    content = b"offline-wav-quarantine"
    monkeypatch.setattr(
        AudioAssetStore,
        "_inspect",
        staticmethod(lambda _content: _inspection("WAV")),
    )
    store = AudioAssetStore(tmp_path / "audio")

    relative_path = store.quarantine("project-a", "job-a", content)

    assert relative_path == "_quarantine/project-a/job-a.wav"
    assert store.read_quarantined("project-a", "job-a", relative_path) == content


def test_stable_audio_requests_and_returns_wav_with_mock_transport() -> None:
    requests: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.method == "POST":
            assert request.url.path == "/v2beta/audio/stable-audio/text-to-audio"
            assert b'name="output_format"' in request.content
            assert b"\r\n\r\nwav\r\n" in request.content
            return httpx.Response(202, json={"id": "offline-stable-job"})
        assert request.url.path == "/v2beta/audio/results/offline-stable-job"
        return httpx.Response(
            200,
            content=b"offline-provider-wav-bytes",
            headers={"content-type": "audio/wav"},
        )

    adapter = StableAudioAdapter(
        credential_reader=lambda: "offline-test-key",
        transport=httpx.MockTransport(handler),
        base_url="https://stability.test",
        poll_interval_seconds=0,
    )

    result = asyncio.run(
        adapter.compose(
            {
                "prompt": "original instrumental texture",
                "duration": 10,
                "model": STABLE_AUDIO_MODEL_ID,
                "output_format": STABLE_AUDIO_OUTPUT_FORMAT,
            }
        )
    )

    assert STABLE_AUDIO_OUTPUT_FORMAT == "wav"
    assert result.audio_bytes == b"offline-provider-wav-bytes"
    assert result.content_type == "audio/wav"
    assert [request.method for request in requests] == ["POST", "GET"]


def test_long_routes_fall_back_to_mp3_before_any_paid_submission() -> None:
    now = datetime(2026, 8, 14, tzinfo=timezone.utc)
    request = CreateProjectRequest(
        title="Long offline instrumental",
        inspiration="原创长篇器乐作品，缓慢展开并保留动态层次",
        creation_mode="instrumental_music",
        intent="原创器乐作品",
        vocals="instrumental",
        target_duration_seconds=380,
    )
    run = HeuristicMusicEngine().direct(
        "00000000-0000-0000-0000-000000000901",
        request,
        run_id="00000000-0000-0000-0000-000000000902",
    )
    project = CreativeProject(
        id="00000000-0000-0000-0000-000000000901",
        revision=1,
        created_at=now,
        updated_at=now,
        source=request,
        runs=[run],
        selected_run_id=run.id,
    )

    mureka = compile_generation_projection(
        project=project,
        run=run,
        adapter="mureka_music",
        duration_ms=380_000,
        now=now,
    ).projection
    stable = compile_generation_projection(
        project=project,
        run=run,
        adapter="stable_audio",
        duration_ms=380_000,
        now=now,
    ).projection

    assert mureka.output_format == "mp3"
    assert stable.output_format == "mp3"
    assert stable.payload["output_format"] == "mp3"
    assert mureka.external_requests == 0
    assert stable.external_requests == 0
