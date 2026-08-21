import hashlib
import math
import shutil
import struct
import subprocess
import wave
from pathlib import Path

import pytest

from app.backend.music_director.audio_qc import (
    AudioQcConfig,
    AudioQcLevel,
    AudioQcSafetyError,
    AudioQcSeverity,
    AudioTechnicalMetrics,
    analyze_audio_qc,
    classify_audio_qc,
)


def _complete_metrics(**changes: object) -> AudioTechnicalMetrics:
    values: dict[str, object] = {
        "codec": "pcm_s16le",
        "container": "wav",
        "duration_seconds": 2.0,
        "sample_rate_hz": 44_100,
        "bit_depth": 16,
        "bitrate_bps": 1_411_200,
        "channels": 2,
        "channel_layout": "stereo",
        "integrated_lufs": -16.0,
        "loudness_range_lu": 4.0,
        "true_peak_dbtp": -2.0,
        "sample_peak_dbfs": -2.1,
        "decoded_sample_count": 176_400,
        "clipped_sample_count": 0,
        "clipped_sample_fraction": 0.0,
        "leading_silence_seconds": 0.0,
        "trailing_silence_seconds": 0.0,
        "spectral_rolloff_hz_p50": 8_000.0,
        "spectral_rolloff_hz_p95": 16_000.0,
        "spectral_bandwidth_proxy_hz": 16_000.0,
    }
    values.update(changes)
    return AudioTechnicalMetrics(**values)  # type: ignore[arg-type]


@pytest.mark.parametrize("bitrate", [128_000, 192_000])
def test_low_bitrate_mp3_is_never_a_release_candidate(bitrate: int) -> None:
    metrics = _complete_metrics(
        codec="mp3",
        container="mp3",
        bit_depth=None,
        bitrate_bps=bitrate,
    )

    level, issues = classify_audio_qc(metrics)

    assert level == AudioQcLevel.TECHNICAL_ATTENTION
    assert any(issue.code == "LOSSY_SOURCE_NOT_RELEASE_MASTER" for issue in issues)
    assert any(issue.code == "MP3_BITRATE_BELOW_RELEASE_FLOOR" for issue in issues)


def test_320k_mp3_is_still_not_a_release_master_candidate() -> None:
    metrics = _complete_metrics(
        codec="mp3",
        container="mp3",
        bit_depth=None,
        bitrate_bps=320_000,
    )

    level, issues = classify_audio_qc(metrics)

    assert level == AudioQcLevel.TECHNICAL_ATTENTION
    assert any(issue.code == "LOSSY_SOURCE_NOT_RELEASE_MASTER" for issue in issues)
    assert not any(issue.code == "MP3_BITRATE_BELOW_RELEASE_FLOOR" for issue in issues)


def test_true_peak_above_minus_one_requires_attention() -> None:
    metrics = _complete_metrics(true_peak_dbtp=-0.9)

    level, issues = classify_audio_qc(metrics)

    assert level == AudioQcLevel.TECHNICAL_ATTENTION
    issue = next(item for item in issues if item.code == "TRUE_PEAK_HEADROOM_LOW")
    assert issue.severity == AudioQcSeverity.ATTENTION
    assert issue.observed == -0.9
    assert issue.threshold == -1.0


def test_lossless_signal_with_headroom_can_only_be_a_release_candidate_not_aesthetic_pass() -> None:
    level, issues = classify_audio_qc(_complete_metrics())

    assert level == AudioQcLevel.RELEASE_CANDIDATE
    assert not any(issue.severity == AudioQcSeverity.ATTENTION for issue in issues)


def test_sample_clipping_blocks_release_candidate() -> None:
    metrics = _complete_metrics(
        sample_peak_dbfs=0.0,
        clipped_sample_count=16,
        clipped_sample_fraction=16 / 176_400,
    )

    level, issues = classify_audio_qc(metrics)

    assert level == AudioQcLevel.TECHNICAL_ATTENTION
    assert any(issue.code == "SAMPLE_CLIPPING_DETECTED" for issue in issues)


def test_incomplete_analysis_stays_file_intact() -> None:
    metrics = _complete_metrics(integrated_lufs=None, true_peak_dbtp=None)

    level, _ = classify_audio_qc(metrics)

    assert level == AudioQcLevel.FILE_INTACT


def test_file_size_limit_fails_before_any_media_process(tmp_path: Path) -> None:
    source = tmp_path / "too-large.bin"
    source.write_bytes(b"x" * 65)

    with pytest.raises(AudioQcSafetyError) as captured:
        analyze_audio_qc(source, config=AudioQcConfig(max_file_bytes=64))

    assert captured.value.code == "FILE_SIZE_LIMIT_EXCEEDED"


def _stereo_wave(
    path: Path,
    *,
    amplitude: float = 0.45,
    duration_seconds: float = 1.5,
    sample_rate: int = 44_100,
) -> bytes:
    frame_count = round(duration_seconds * sample_rate)
    frames = bytearray()
    for index in range(frame_count):
        value = round(32_767 * amplitude * math.sin(2 * math.pi * 997 * index / sample_rate))
        frames.extend(struct.pack("<hh", value, value))
    with wave.open(str(path), "wb") as target:
        target.setnchannels(2)
        target.setsampwidth(2)
        target.setframerate(sample_rate)
        target.writeframes(frames)
    return path.read_bytes()


def _ffmpeg() -> str | None:
    return shutil.which("ffmpeg") or (
        str(Path.home() / "bin" / "ffmpeg")
        if (Path.home() / "bin" / "ffmpeg").is_file()
        else None
    )


@pytest.mark.skipif(_ffmpeg() is None, reason="local ffmpeg unavailable")
def test_real_offline_wav_analysis_returns_structured_release_evidence(tmp_path: Path) -> None:
    source = tmp_path / "clean.wav"
    original = _stereo_wave(source)

    result = analyze_audio_qc(
        source,
        config=AudioQcConfig(ffmpeg_path=_ffmpeg(), command_timeout_seconds=20),
    )

    assert result.level == AudioQcLevel.RELEASE_CANDIDATE
    assert result.sha256 == hashlib.sha256(original).hexdigest()
    assert result.metrics.codec == "pcm_s16le"
    assert result.metrics.sample_rate_hz == 44_100
    assert result.metrics.bit_depth == 16
    assert result.metrics.channels == 2
    assert result.metrics.integrated_lufs is not None
    assert result.metrics.loudness_range_lu is not None
    assert result.metrics.true_peak_dbtp is not None
    assert result.metrics.true_peak_dbtp <= -1.0
    assert result.metrics.clipped_sample_count == 0
    assert result.metrics.leading_silence_seconds == 0.0
    assert result.metrics.trailing_silence_seconds == 0.0
    assert result.metrics.spectral_bandwidth_proxy_hz is not None
    assert result.metrics.spectral_bandwidth_method == "p95_of_framewise_85pct_energy_rolloff"
    assert result.analysis_errors == ()
    assert result.to_dict()["level"] == "RELEASE_CANDIDATE"


@pytest.mark.parametrize(
    ("bitrate", "expected_bitrate"),
    [("128k", 128_000), ("192k", 192_000), ("320k", 320_000)],
)
@pytest.mark.skipif(_ffmpeg() is None, reason="local ffmpeg unavailable")
def test_real_offline_mp3_analysis_enforces_lossy_release_floor(
    tmp_path: Path,
    bitrate: str,
    expected_bitrate: int,
) -> None:
    ffmpeg = _ffmpeg()
    assert ffmpeg is not None
    wave_path = tmp_path / "source.wav"
    mp3_path = tmp_path / f"encoded-{bitrate}.mp3"
    _stereo_wave(wave_path)
    encoded = subprocess.run(
        [
            ffmpeg,
            "-v",
            "error",
            "-nostdin",
            "-i",
            str(wave_path),
            "-c:a",
            "libmp3lame",
            "-b:a",
            bitrate,
            str(mp3_path),
        ],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=20,
        check=False,
    )
    assert encoded.returncode == 0, encoded.stderr.decode("utf-8", errors="replace")

    result = analyze_audio_qc(
        mp3_path,
        config=AudioQcConfig(ffmpeg_path=ffmpeg, command_timeout_seconds=20),
    )

    assert result.metrics.codec == "mp3"
    assert result.metrics.bitrate_bps == expected_bitrate
    assert result.level == AudioQcLevel.TECHNICAL_ATTENTION
    assert any(issue.code == "LOSSY_SOURCE_NOT_RELEASE_MASTER" for issue in result.issues)
    if expected_bitrate < 320_000:
        assert any(issue.code == "MP3_BITRATE_BELOW_RELEASE_FLOOR" for issue in result.issues)
    else:
        assert not any(
            issue.code == "MP3_BITRATE_BELOW_RELEASE_FLOOR" for issue in result.issues
        )


def test_narrow_rolloff_is_information_not_an_aesthetic_or_release_failure() -> None:
    metrics = _complete_metrics(
        spectral_rolloff_hz_p50=1_000.0,
        spectral_rolloff_hz_p95=1_500.0,
        spectral_bandwidth_proxy_hz=1_500.0,
    )

    level, issues = classify_audio_qc(metrics)

    assert level == AudioQcLevel.RELEASE_CANDIDATE
    issue = next(item for item in issues if item.code == "NARROW_SPECTRAL_BANDWIDTH_CANDIDATE")
    assert issue.severity == AudioQcSeverity.INFO
