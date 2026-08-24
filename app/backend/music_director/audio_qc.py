"""Offline, evidence-bound technical quality control for audio assets.

This module deliberately has no dependency on projects, Takes, providers, or
network clients.  It reads one regular local file, invokes local ffmpeg/ffprobe
processes with bounded resources, and returns physical signal evidence only.
It does not score composition, performance, emotion, or commercial rights.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import selectors
import shutil
import stat
import subprocess
import sys
import time
from array import array
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


QC_VERSION = "audio-qc-v2"
DEFAULT_MAX_FILE_BYTES = 100 * 1024 * 1024
DEFAULT_MAX_DURATION_SECONDS = 900.0
DEFAULT_MAX_DECODED_BYTES = 512 * 1024 * 1024
DEFAULT_COMMAND_TIMEOUT_SECONDS = 60.0
MP3_RELEASE_BITRATE_FLOOR_BPS = 320_000
RELEASE_SAMPLE_RATE_FLOOR_HZ = 44_100
RELEASE_TRUE_PEAK_CEILING_DBTP = -1.0


class AudioQcLevel(str, Enum):
    FILE_INTACT = "FILE_INTACT"
    TECHNICAL_ATTENTION = "TECHNICAL_ATTENTION"
    RELEASE_CANDIDATE = "RELEASE_CANDIDATE"


class AudioQcSeverity(str, Enum):
    INFO = "INFO"
    ATTENTION = "ATTENTION"


class AudioQcError(RuntimeError):
    """Base error for files that cannot be safely inspected."""

    def __init__(self, message: str, *, code: str) -> None:
        super().__init__(message)
        self.code = code


class AudioQcSafetyError(AudioQcError):
    """The file or requested analysis exceeds a local safety boundary."""


class AudioQcToolUnavailableError(AudioQcError):
    """No usable local ffmpeg executable is available."""


class AudioQcToolError(AudioQcError):
    """A bounded local analyzer invocation failed or timed out."""


@dataclass(frozen=True)
class AudioQcConfig:
    ffmpeg_path: str | None = None
    ffprobe_path: str | None = None
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES
    max_duration_seconds: float = DEFAULT_MAX_DURATION_SECONDS
    max_decoded_bytes: int = DEFAULT_MAX_DECODED_BYTES
    command_timeout_seconds: float = DEFAULT_COMMAND_TIMEOUT_SECONDS
    silence_threshold_db: float = -60.0
    silence_minimum_seconds: float = 0.1
    excessive_edge_silence_seconds: float = 3.0
    unusual_loudness_low_lufs: float = -24.0
    unusual_loudness_high_lufs: float = -5.0

    def __post_init__(self) -> None:
        if self.max_file_bytes <= 0:
            raise ValueError("max_file_bytes must be positive")
        if self.max_duration_seconds <= 0:
            raise ValueError("max_duration_seconds must be positive")
        if self.max_decoded_bytes <= 0:
            raise ValueError("max_decoded_bytes must be positive")
        if self.command_timeout_seconds <= 0:
            raise ValueError("command_timeout_seconds must be positive")
        if self.silence_minimum_seconds <= 0:
            raise ValueError("silence_minimum_seconds must be positive")


@dataclass(frozen=True)
class AudioQcIssue:
    code: str
    severity: AudioQcSeverity
    message: str
    observed: float | int | str | None = None
    threshold: float | int | str | None = None


@dataclass(frozen=True)
class AudioTechnicalMetrics:
    codec: str
    container: str | None
    duration_seconds: float
    sample_rate_hz: int
    bit_depth: int | None
    bitrate_bps: int | None
    channels: int
    channel_layout: str | None
    integrated_lufs: float | None
    loudness_range_lu: float | None
    true_peak_dbtp: float | None
    sample_peak_dbfs: float | None
    decoded_sample_count: int | None
    clipped_sample_count: int | None
    clipped_sample_fraction: float | None
    leading_silence_seconds: float | None
    trailing_silence_seconds: float | None
    spectral_rolloff_hz_p50: float | None
    spectral_rolloff_hz_p95: float | None
    spectral_bandwidth_proxy_hz: float | None
    spectral_bandwidth_method: str = "p95_of_framewise_85pct_energy_rolloff"

    @property
    def analysis_complete(self) -> bool:
        required = (
            self.integrated_lufs,
            self.loudness_range_lu,
            self.true_peak_dbtp,
            self.sample_peak_dbfs,
            self.decoded_sample_count,
            self.clipped_sample_count,
            self.clipped_sample_fraction,
            self.leading_silence_seconds,
            self.trailing_silence_seconds,
            self.spectral_rolloff_hz_p50,
            self.spectral_rolloff_hz_p95,
            self.spectral_bandwidth_proxy_hz,
        )
        return all(value is not None for value in required)


@dataclass(frozen=True)
class AudioQcResult:
    version: str
    level: AudioQcLevel
    file_name: str
    file_size_bytes: int
    sha256: str
    metrics: AudioTechnicalMetrics
    issues: tuple[AudioQcIssue, ...]
    analyzed_at: datetime
    analysis_errors: tuple[str, ...] = field(default_factory=tuple)
    evidence_boundary: str = (
        "Local ffmpeg/ffprobe evidence describes the stored signal only. "
        "It cannot prove musical quality, emotional impact, vocal naturalness, "
        "originality, rights, or platform acceptance. Spectral bandwidth is a "
        "framewise energy-rolloff proxy, not a proven codec cutoff."
    )

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["level"] = self.level.value
        payload["analyzed_at"] = self.analyzed_at.isoformat()
        payload["issues"] = [
            {
                **asdict(issue),
                "severity": issue.severity.value,
            }
            for issue in self.issues
        ]
        return payload


@dataclass(frozen=True)
class _ProbeEvidence:
    codec: str
    container: str | None
    duration_seconds: float
    sample_rate_hz: int
    bit_depth: int | None
    bitrate_bps: int | None
    channels: int
    channel_layout: str | None


@dataclass(frozen=True)
class _SignalEvidence:
    integrated_lufs: float
    loudness_range_lu: float
    true_peak_dbtp: float
    leading_silence_seconds: float
    trailing_silence_seconds: float
    spectral_rolloff_hz_p50: float
    spectral_rolloff_hz_p95: float


@dataclass(frozen=True)
class _SampleEvidence:
    sample_peak_dbfs: float
    decoded_sample_count: int
    clipped_sample_count: int
    clipped_sample_fraction: float


def analyze_audio_qc(
    path: Path | str,
    *,
    config: AudioQcConfig | None = None,
    analyzed_at: datetime | None = None,
) -> AudioQcResult:
    """Analyze one local regular audio file without modifying it.

    ffmpeg is restricted to the ``file`` and ``pipe`` protocols.  Provider
    credentials, URLs, project state, and network transports are never read.
    """

    settings = config or AudioQcConfig()
    source, file_size = _validated_source(path, max_file_bytes=settings.max_file_bytes)
    ffmpeg = _resolve_ffmpeg(settings.ffmpeg_path)
    ffprobe = _resolve_ffprobe(settings.ffprobe_path)
    digest = _sha256_file(source)
    probe = _probe_audio(source, ffmpeg=ffmpeg, ffprobe=ffprobe, config=settings)
    if probe.duration_seconds > settings.max_duration_seconds:
        raise AudioQcSafetyError(
            "audio duration exceeds the offline QC safety limit",
            code="DURATION_LIMIT_EXCEEDED",
        )

    signal: _SignalEvidence | None = None
    samples: _SampleEvidence | None = None
    errors: list[str] = []
    try:
        signal = _measure_signal(source, ffmpeg=ffmpeg, probe=probe, config=settings)
    except AudioQcToolError as exc:
        errors.append(f"{exc.code}: {exc}")
    try:
        samples = _measure_samples(source, ffmpeg=ffmpeg, probe=probe, config=settings)
    except AudioQcToolError as exc:
        errors.append(f"{exc.code}: {exc}")

    metrics = AudioTechnicalMetrics(
        codec=probe.codec,
        container=probe.container,
        duration_seconds=probe.duration_seconds,
        sample_rate_hz=probe.sample_rate_hz,
        bit_depth=probe.bit_depth,
        bitrate_bps=probe.bitrate_bps,
        channels=probe.channels,
        channel_layout=probe.channel_layout,
        integrated_lufs=signal.integrated_lufs if signal else None,
        loudness_range_lu=signal.loudness_range_lu if signal else None,
        true_peak_dbtp=signal.true_peak_dbtp if signal else None,
        sample_peak_dbfs=samples.sample_peak_dbfs if samples else None,
        decoded_sample_count=samples.decoded_sample_count if samples else None,
        clipped_sample_count=samples.clipped_sample_count if samples else None,
        clipped_sample_fraction=samples.clipped_sample_fraction if samples else None,
        leading_silence_seconds=signal.leading_silence_seconds if signal else None,
        trailing_silence_seconds=signal.trailing_silence_seconds if signal else None,
        spectral_rolloff_hz_p50=signal.spectral_rolloff_hz_p50 if signal else None,
        spectral_rolloff_hz_p95=signal.spectral_rolloff_hz_p95 if signal else None,
        spectral_bandwidth_proxy_hz=(
            min(probe.sample_rate_hz / 2, signal.spectral_rolloff_hz_p95)
            if signal
            else None
        ),
    )
    level, issues = classify_audio_qc(metrics, config=settings)
    if errors or not metrics.analysis_complete:
        level = AudioQcLevel.FILE_INTACT
        issues = (
            *issues,
            AudioQcIssue(
                code="ANALYSIS_INCOMPLETE",
                severity=AudioQcSeverity.ATTENTION,
                message=(
                    "The file is readable and checksum-bound, but complete technical "
                    "release evidence is unavailable."
                ),
            ),
        )
    return AudioQcResult(
        version=QC_VERSION,
        level=level,
        file_name=source.name,
        file_size_bytes=file_size,
        sha256=digest,
        metrics=metrics,
        issues=issues,
        analyzed_at=analyzed_at or datetime.now(timezone.utc),
        analysis_errors=tuple(errors),
    )


def classify_audio_qc(
    metrics: AudioTechnicalMetrics,
    *,
    config: AudioQcConfig | None = None,
) -> tuple[AudioQcLevel, tuple[AudioQcIssue, ...]]:
    """Classify physical delivery evidence without making an aesthetic score."""

    settings = config or AudioQcConfig()
    issues: list[AudioQcIssue] = []
    codec = _normalized_codec(metrics.codec)

    if metrics.sample_rate_hz < RELEASE_SAMPLE_RATE_FLOOR_HZ:
        issues.append(
            AudioQcIssue(
                code="SAMPLE_RATE_BELOW_RELEASE_FLOOR",
                severity=AudioQcSeverity.ATTENTION,
                message="Sample rate is below the 44.1 kHz release-candidate floor.",
                observed=metrics.sample_rate_hz,
                threshold=RELEASE_SAMPLE_RATE_FLOOR_HZ,
            )
        )

    source_can_be_release_candidate = False
    if codec == "mp3":
        issues.append(
            AudioQcIssue(
                code="LOSSY_SOURCE_NOT_RELEASE_MASTER",
                severity=AudioQcSeverity.ATTENTION,
                message=(
                    "MP3 is a lossy listening or review source. Even at 320 kbps, "
                    "Audio QC does not call it a release-master candidate."
                ),
                observed=metrics.bitrate_bps,
                threshold="lossless PCM/WAV/FLAC source required",
            )
        )
        if metrics.bitrate_bps is None or metrics.bitrate_bps < MP3_RELEASE_BITRATE_FLOOR_BPS:
            issues.append(
                AudioQcIssue(
                    code="MP3_BITRATE_BELOW_RELEASE_FLOOR",
                    severity=AudioQcSeverity.ATTENTION,
                    message=(
                        "Lossy MP3 is below 320 kbps and remains suitable for creative "
                        "review, not an honest release candidate."
                    ),
                    observed=metrics.bitrate_bps,
                    threshold=MP3_RELEASE_BITRATE_FLOOR_BPS,
                )
            )
    elif _is_lossless_codec(codec):
        if metrics.bit_depth is None:
            issues.append(
                AudioQcIssue(
                    code="LOSSLESS_BIT_DEPTH_UNKNOWN",
                    severity=AudioQcSeverity.ATTENTION,
                    message="Lossless source bit depth is unknown, so release fitness is unproven.",
                )
            )
        elif metrics.bit_depth < 16:
            issues.append(
                AudioQcIssue(
                    code="BIT_DEPTH_BELOW_RELEASE_FLOOR",
                    severity=AudioQcSeverity.ATTENTION,
                    message="Lossless source bit depth is below 16-bit.",
                    observed=metrics.bit_depth,
                    threshold=16,
                )
            )
        else:
            source_can_be_release_candidate = True
    else:
        issues.append(
            AudioQcIssue(
                code="CODEC_RELEASE_RULE_UNDEFINED",
                severity=AudioQcSeverity.ATTENTION,
                message="This codec has no verified release-candidate rule in Audio QC v2.",
                observed=metrics.codec,
            )
        )

    if (
        metrics.true_peak_dbtp is not None
        and metrics.true_peak_dbtp > RELEASE_TRUE_PEAK_CEILING_DBTP
    ):
        issues.append(
            AudioQcIssue(
                code="TRUE_PEAK_HEADROOM_LOW",
                severity=AudioQcSeverity.ATTENTION,
                message="True Peak exceeds -1 dBTP and needs technical attention.",
                observed=metrics.true_peak_dbtp,
                threshold=RELEASE_TRUE_PEAK_CEILING_DBTP,
            )
        )

    if metrics.clipped_sample_count is not None and metrics.clipped_sample_count > 0:
        issues.append(
            AudioQcIssue(
                code="SAMPLE_CLIPPING_DETECTED",
                severity=AudioQcSeverity.ATTENTION,
                message="Decoded samples reached or exceeded the full-scale clipping threshold.",
                observed=metrics.clipped_sample_count,
                threshold=0,
            )
        )

    if metrics.integrated_lufs is not None and (
        metrics.integrated_lufs < settings.unusual_loudness_low_lufs
        or metrics.integrated_lufs > settings.unusual_loudness_high_lufs
    ):
        issues.append(
            AudioQcIssue(
                code="INTEGRATED_LOUDNESS_UNUSUAL",
                severity=AudioQcSeverity.ATTENTION,
                message=(
                    "Integrated loudness is unusual and should be reviewed for this work; "
                    "Audio QC does not impose a universal -14 LUFS target."
                ),
                observed=metrics.integrated_lufs,
                threshold=(
                    f"{settings.unusual_loudness_low_lufs:g}.."
                    f"{settings.unusual_loudness_high_lufs:g} LUFS"
                ),
            )
        )

    for code, label, observed in (
        ("LEADING_SILENCE_LONG", "Leading silence", metrics.leading_silence_seconds),
        ("TRAILING_SILENCE_LONG", "Trailing silence", metrics.trailing_silence_seconds),
    ):
        if observed is not None and observed > settings.excessive_edge_silence_seconds:
            issues.append(
                AudioQcIssue(
                    code=code,
                    severity=AudioQcSeverity.ATTENTION,
                    message=f"{label} exceeds the local review threshold.",
                    observed=observed,
                    threshold=settings.excessive_edge_silence_seconds,
                )
            )

    bandwidth = metrics.spectral_bandwidth_proxy_hz
    if bandwidth is not None and bandwidth < min(8_000.0, metrics.sample_rate_hz / 4):
        issues.append(
            AudioQcIssue(
                code="NARROW_SPECTRAL_BANDWIDTH_CANDIDATE",
                severity=AudioQcSeverity.INFO,
                message=(
                    "Framewise energy rolloff suggests a narrow spectrum. This may be an "
                    "intentional arrangement and is not a codec-cutoff finding."
                ),
                observed=round(bandwidth, 1),
            )
        )

    if not metrics.analysis_complete:
        return AudioQcLevel.FILE_INTACT, tuple(issues)
    attention = any(issue.severity == AudioQcSeverity.ATTENTION for issue in issues)
    if source_can_be_release_candidate and not attention:
        return AudioQcLevel.RELEASE_CANDIDATE, tuple(issues)
    return AudioQcLevel.TECHNICAL_ATTENTION, tuple(issues)


def _validated_source(path: Path | str, *, max_file_bytes: int) -> tuple[Path, int]:
    try:
        source = Path(path).expanduser().resolve(strict=True)
        metadata = source.stat()
    except (FileNotFoundError, OSError, RuntimeError) as exc:
        raise AudioQcSafetyError("audio source is unavailable", code="SOURCE_UNAVAILABLE") from exc
    if not stat.S_ISREG(metadata.st_mode):
        raise AudioQcSafetyError(
            "audio source must be a regular local file",
            code="SOURCE_NOT_REGULAR_FILE",
        )
    if metadata.st_size <= 0:
        raise AudioQcSafetyError("audio source is empty", code="SOURCE_EMPTY")
    if metadata.st_size > max_file_bytes:
        raise AudioQcSafetyError(
            "audio source exceeds the offline QC file-size limit",
            code="FILE_SIZE_LIMIT_EXCEEDED",
        )
    return source, metadata.st_size


def _resolve_ffmpeg(explicit: str | None) -> str:
    executable = _resolve_executable(
        explicit,
        "ffmpeg",
        (
            Path.home() / "bin" / "ffmpeg",
            Path("/opt/homebrew/bin/ffmpeg"),
            Path("/usr/local/bin/ffmpeg"),
        ),
    )
    if executable is None:
        raise AudioQcToolUnavailableError(
            "local ffmpeg executable is unavailable",
            code="FFMPEG_UNAVAILABLE",
        )
    return executable


def _resolve_ffprobe(explicit: str | None) -> str | None:
    return _resolve_executable(
        explicit,
        "ffprobe",
        (
            Path.home() / "bin" / "ffprobe",
            Path("/opt/homebrew/bin/ffprobe"),
            Path("/usr/local/bin/ffprobe"),
        ),
    )


def _resolve_executable(
    explicit: str | None,
    command: str,
    candidates: Sequence[Path],
) -> str | None:
    if explicit:
        if os.sep in explicit:
            candidate = Path(explicit).expanduser()
            return str(candidate.resolve()) if candidate.is_file() and os.access(candidate, os.X_OK) else None
        return shutil.which(explicit)
    discovered = shutil.which(command)
    if discovered:
        return discovered
    for candidate in candidates:
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate.resolve())
    return None


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _probe_audio(
    path: Path,
    *,
    ffmpeg: str,
    ffprobe: str | None,
    config: AudioQcConfig,
) -> _ProbeEvidence:
    if ffprobe:
        try:
            return _probe_with_ffprobe(path, ffprobe=ffprobe, config=config)
        except AudioQcToolError:
            pass
    return _probe_with_ffmpeg(path, ffmpeg=ffmpeg, config=config)


def _probe_with_ffprobe(
    path: Path,
    *,
    ffprobe: str,
    config: AudioQcConfig,
) -> _ProbeEvidence:
    completed = _run_capture(
        [
            ffprobe,
            "-v",
            "error",
            "-protocol_whitelist",
            "file,pipe",
            "-select_streams",
            "a:0",
            "-show_entries",
            (
                "format=format_name,duration,bit_rate:"
                "stream=codec_name,sample_rate,channels,channel_layout,"
                "bits_per_sample,bits_per_raw_sample,bit_rate,sample_fmt"
            ),
            "-of",
            "json",
            str(path),
        ],
        timeout=config.command_timeout_seconds,
    )
    try:
        payload = json.loads(completed.stdout)
        streams = payload.get("streams")
        stream = streams[0] if isinstance(streams, list) and streams else None
        container = payload.get("format")
        if not isinstance(stream, Mapping) or not isinstance(container, Mapping):
            raise ValueError("missing audio stream")
        codec = _required_text(stream.get("codec_name"))
        duration = _positive_float(container.get("duration"))
        sample_rate = _positive_int(stream.get("sample_rate"))
        channels = _positive_int(stream.get("channels"))
        bit_depth = _first_positive_int(
            stream.get("bits_per_raw_sample"),
            stream.get("bits_per_sample"),
        ) or _codec_bit_depth(codec, stream.get("sample_fmt"))
        bitrate = _first_positive_int(stream.get("bit_rate"), container.get("bit_rate"))
        if bitrate is None and _is_pcm_codec(codec) and bit_depth:
            bitrate = sample_rate * channels * bit_depth
        return _ProbeEvidence(
            codec=codec,
            container=_optional_text(container.get("format_name")),
            duration_seconds=duration,
            sample_rate_hz=sample_rate,
            bit_depth=bit_depth,
            bitrate_bps=bitrate,
            channels=channels,
            channel_layout=_optional_text(stream.get("channel_layout")),
        )
    except (TypeError, ValueError, KeyError, IndexError) as exc:
        raise AudioQcToolError(
            "ffprobe returned incomplete audio metadata",
            code="FFPROBE_INVALID_OUTPUT",
        ) from exc


def _probe_with_ffmpeg(
    path: Path,
    *,
    ffmpeg: str,
    config: AudioQcConfig,
) -> _ProbeEvidence:
    completed = _run_capture(
        [
            ffmpeg,
            "-hide_banner",
            "-nostdin",
            "-protocol_whitelist",
            "file,pipe",
            "-i",
            str(path),
            "-map",
            "0:a:0",
            "-c",
            "copy",
            "-f",
            "null",
            "-",
        ],
        timeout=config.command_timeout_seconds,
    )
    output = completed.stderr
    duration_match = re.search(
        r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?).*?bitrate:\s*(\d+)\s*kb/s",
        output,
        flags=re.DOTALL,
    )
    input_match = re.search(r"Input #0,\s*([^,]+),\s*from", output)
    stream_line = next((line for line in output.splitlines() if "Audio:" in line), None)
    if duration_match is None or stream_line is None:
        raise AudioQcToolError(
            "ffmpeg could not read complete audio metadata",
            code="FFMPEG_PROBE_INVALID_OUTPUT",
        )
    audio_text = stream_line.split("Audio:", 1)[1]
    parts = [item.strip() for item in audio_text.split(",")]
    if len(parts) < 3:
        raise AudioQcToolError(
            "ffmpeg audio stream metadata is incomplete",
            code="FFMPEG_PROBE_INVALID_OUTPUT",
        )
    codec = _normalized_codec(parts[0].split(" ", 1)[0])
    sample_rate_match = re.search(r"(\d+)\s*Hz", parts[1])
    if sample_rate_match is None:
        raise AudioQcToolError(
            "ffmpeg did not report an audio sample rate",
            code="FFMPEG_PROBE_INVALID_OUTPUT",
        )
    sample_rate = int(sample_rate_match.group(1))
    layout = parts[2]
    channels = _channels_from_layout(layout)
    if channels is None:
        raise AudioQcToolError(
            "ffmpeg did not report a supported channel layout",
            code="FFMPEG_PROBE_INVALID_OUTPUT",
        )
    hours, minutes, seconds = duration_match.group(1, 2, 3)
    duration = int(hours) * 3600 + int(minutes) * 60 + float(seconds)
    stream_bitrate_match = re.search(r"(\d+)\s*kb/s", audio_text)
    bitrate = int(
        stream_bitrate_match.group(1)
        if stream_bitrate_match is not None
        else duration_match.group(4)
    ) * 1000
    sample_format = next((item for item in parts[3:] if re.fullmatch(r"[suf]\d+(?:p)?", item)), None)
    bit_depth = _codec_bit_depth(codec, sample_format)
    if _is_pcm_codec(codec) and bit_depth:
        bitrate = sample_rate * channels * bit_depth
    return _ProbeEvidence(
        codec=codec,
        container=input_match.group(1).strip() if input_match else None,
        duration_seconds=duration,
        sample_rate_hz=sample_rate,
        bit_depth=bit_depth,
        bitrate_bps=bitrate,
        channels=channels,
        channel_layout=layout,
    )


def _measure_signal(
    path: Path,
    *,
    ffmpeg: str,
    probe: _ProbeEvidence,
    config: AudioQcConfig,
) -> _SignalEvidence:
    filter_chain = (
        "aspectralstats=win_size=4096:overlap=0.5:measure=rolloff,"
        "ametadata=print:key=lavfi.aspectralstats.1.rolloff:file=-,"
        "ebur128=peak=true:framelog=quiet,"
        f"silencedetect=noise={config.silence_threshold_db:g}dB:"
        f"d={config.silence_minimum_seconds:g}"
    )
    completed = _run_capture(
        [
            ffmpeg,
            "-hide_banner",
            "-nostats",
            "-nostdin",
            "-protocol_whitelist",
            "file,pipe",
            "-i",
            str(path),
            "-map",
            "0:a:0",
            "-af",
            filter_chain,
            "-f",
            "null",
            "-",
        ],
        timeout=config.command_timeout_seconds,
    )
    log = completed.stderr
    integrated_matches = re.findall(
        r"Integrated loudness:\s*\n\s*I:\s*(-?\d+(?:\.\d+)?)\s*LUFS",
        log,
    )
    lra_matches = re.findall(
        r"Loudness range:\s*\n\s*LRA:\s*(-?\d+(?:\.\d+)?)\s*LU",
        log,
    )
    peak_matches = re.findall(
        r"True peak:\s*\n\s*Peak:\s*(-?\d+(?:\.\d+)?)\s*dBFS",
        log,
    )
    rolloff_values = [
        value
        for raw in re.findall(r"lavfi\.aspectralstats\.1\.rolloff=([^\s]+)", completed.stdout)
        if (value := _finite_float(raw)) is not None and value >= 0
    ]
    if not integrated_matches or not lra_matches or not peak_matches or not rolloff_values:
        raise AudioQcToolError(
            "ffmpeg did not return complete loudness and spectral evidence",
            code="SIGNAL_ANALYSIS_INCOMPLETE",
        )
    leading, trailing = _edge_silence(log, duration_seconds=probe.duration_seconds)
    return _SignalEvidence(
        integrated_lufs=float(integrated_matches[-1]),
        loudness_range_lu=float(lra_matches[-1]),
        true_peak_dbtp=float(peak_matches[-1]),
        leading_silence_seconds=leading,
        trailing_silence_seconds=trailing,
        spectral_rolloff_hz_p50=round(_percentile(rolloff_values, 0.50), 1),
        spectral_rolloff_hz_p95=round(_percentile(rolloff_values, 0.95), 1),
    )


def _measure_samples(
    path: Path,
    *,
    ffmpeg: str,
    probe: _ProbeEvidence,
    config: AudioQcConfig,
) -> _SampleEvidence:
    expected_decoded_bytes = math.ceil(
        probe.duration_seconds * probe.sample_rate_hz * probe.channels * 4
    )
    if expected_decoded_bytes > config.max_decoded_bytes:
        raise AudioQcSafetyError(
            "decoded PCM would exceed the offline QC memory/CPU boundary",
            code="DECODED_AUDIO_LIMIT_EXCEEDED",
        )
    command = [
        ffmpeg,
        "-v",
        "error",
        "-nostdin",
        "-protocol_whitelist",
        "file,pipe",
        "-i",
        str(path),
        "-map",
        "0:a:0",
        "-vn",
        "-sn",
        "-dn",
        "-acodec",
        "pcm_f32le",
        "-f",
        "f32le",
        "pipe:1",
    ]
    process = subprocess.Popen(
        command,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    assert process.stdout is not None
    descriptor = process.stdout.fileno()
    os.set_blocking(descriptor, False)
    selector = selectors.DefaultSelector()
    selector.register(descriptor, selectors.EVENT_READ)
    deadline = time.monotonic() + config.command_timeout_seconds
    carry = b""
    decoded_bytes = 0
    sample_count = 0
    clipped_count = 0
    peak = 0.0
    clip_threshold = _sample_clip_threshold(probe.bit_depth, probe.codec)
    try:
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise AudioQcToolError(
                    "ffmpeg sample scan timed out",
                    code="TOOL_TIMEOUT",
                )
            events = selector.select(timeout=min(0.25, remaining))
            if not events:
                if process.poll() is not None:
                    break
                continue
            chunk = os.read(descriptor, 256 * 1024)
            if not chunk:
                break
            decoded_bytes += len(chunk)
            if decoded_bytes > config.max_decoded_bytes:
                raise AudioQcSafetyError(
                    "decoded PCM exceeded the offline QC byte limit",
                    code="DECODED_AUDIO_LIMIT_EXCEEDED",
                )
            data = carry + chunk
            usable = len(data) - (len(data) % 4)
            carry = data[usable:]
            values = array("f")
            values.frombytes(data[:usable])
            if sys.byteorder != "little":
                values.byteswap()
            for value in values:
                if not math.isfinite(value):
                    continue
                absolute = abs(value)
                sample_count += 1
                peak = max(peak, absolute)
                if absolute >= clip_threshold:
                    clipped_count += 1
        return_code = process.wait(timeout=max(0.01, deadline - time.monotonic()))
        if return_code != 0 or sample_count <= 0:
            raise AudioQcToolError(
                "ffmpeg sample scan failed",
                code="SAMPLE_SCAN_FAILED",
            )
    except (subprocess.TimeoutExpired, OSError) as exc:
        raise AudioQcToolError(
            "ffmpeg sample scan failed or timed out",
            code="TOOL_TIMEOUT" if isinstance(exc, subprocess.TimeoutExpired) else "SAMPLE_SCAN_FAILED",
        ) from exc
    finally:
        selector.close()
        if process.poll() is None:
            process.kill()
            process.wait()
        process.stdout.close()
    return _SampleEvidence(
        sample_peak_dbfs=round(20 * math.log10(max(peak, 1e-12)), 3),
        decoded_sample_count=sample_count,
        clipped_sample_count=clipped_count,
        clipped_sample_fraction=clipped_count / sample_count,
    )


def _run_capture(command: Sequence[str], *, timeout: float) -> subprocess.CompletedProcess[str]:
    try:
        completed = subprocess.run(
            list(command),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise AudioQcToolError(
            "local audio analyzer timed out",
            code="TOOL_TIMEOUT",
        ) from exc
    except OSError as exc:
        raise AudioQcToolError(
            "local audio analyzer could not start",
            code="TOOL_START_FAILED",
        ) from exc
    if completed.returncode != 0:
        detail = _safe_tool_detail(completed.stderr)
        raise AudioQcToolError(
            f"local audio analyzer failed{': ' + detail if detail else ''}",
            code="TOOL_FAILED",
        )
    return completed


def _edge_silence(log: str, *, duration_seconds: float) -> tuple[float, float]:
    starts = [float(value) for value in re.findall(r"silence_start:\s*(-?\d+(?:\.\d+)?)", log)]
    ends = [float(value) for value in re.findall(r"silence_end:\s*(-?\d+(?:\.\d+)?)", log)]
    leading = 0.0
    trailing = 0.0
    if starts and ends and starts[0] <= 0.02:
        leading = max(0.0, min(duration_seconds, ends[0]))
    if starts and ends and ends[-1] >= duration_seconds - 0.05:
        trailing = max(0.0, duration_seconds - starts[min(len(starts), len(ends)) - 1])
    return round(leading, 3), round(trailing, 3)


def _sample_clip_threshold(bit_depth: int | None, codec: str) -> float:
    if bit_depth and _is_lossless_codec(_normalized_codec(codec)) and bit_depth <= 32:
        return 1.0 - (1.0 / (2 ** max(1, bit_depth - 1)))
    return 1.0


def _channels_from_layout(layout: str) -> int | None:
    normalized = layout.casefold()
    known = {"mono": 1, "stereo": 2, "2.1": 3, "3.0": 3, "4.0": 4, "5.1": 6, "7.1": 8}
    if normalized in known:
        return known[normalized]
    match = re.search(r"(\d+)\s*channels?", normalized)
    return int(match.group(1)) if match else None


def _codec_bit_depth(codec: str, sample_format: object) -> int | None:
    normalized = _normalized_codec(codec)
    match = re.search(r"pcm_[suf](\d+)", normalized)
    if match:
        return int(match.group(1))
    if normalized in {"flac", "alac"} and isinstance(sample_format, str):
        format_match = re.match(r"[suf](\d+)", sample_format)
        if format_match:
            return int(format_match.group(1))
    return None


def _is_pcm_codec(codec: str) -> bool:
    return _normalized_codec(codec).startswith("pcm_")


def _is_lossless_codec(codec: str) -> bool:
    normalized = _normalized_codec(codec)
    return normalized.startswith("pcm_") or normalized in {"flac", "alac", "wavpack"}


def _normalized_codec(value: str) -> str:
    return value.strip().casefold().split(" ", 1)[0]


def _percentile(values: Iterable[float], fraction: float) -> float:
    ordered = sorted(values)
    if not ordered:
        raise ValueError("percentile requires at least one value")
    position = (len(ordered) - 1) * min(1.0, max(0.0, fraction))
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def _required_text(value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("required text is missing")
    return value.strip()


def _optional_text(value: object) -> str | None:
    return value.strip() if isinstance(value, str) and value.strip() else None


def _positive_float(value: object) -> float:
    numeric = float(value)
    if not math.isfinite(numeric) or numeric <= 0:
        raise ValueError("positive number is required")
    return numeric


def _positive_int(value: object) -> int:
    numeric = int(value)
    if numeric <= 0:
        raise ValueError("positive integer is required")
    return numeric


def _first_positive_int(*values: object) -> int | None:
    for value in values:
        try:
            numeric = int(value)
        except (TypeError, ValueError):
            continue
        if numeric > 0:
            return numeric
    return None


def _finite_float(value: object) -> float | None:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    return numeric if math.isfinite(numeric) else None


def _safe_tool_detail(value: str) -> str:
    lines = [line.strip() for line in value.splitlines() if line.strip()]
    return " ".join(lines[-2:])[:500]


__all__ = [
    "AudioQcConfig",
    "AudioQcError",
    "AudioQcIssue",
    "AudioQcLevel",
    "AudioQcResult",
    "AudioQcSafetyError",
    "AudioQcSeverity",
    "AudioQcToolError",
    "AudioQcToolUnavailableError",
    "AudioTechnicalMetrics",
    "MP3_RELEASE_BITRATE_FLOOR_BPS",
    "QC_VERSION",
    "RELEASE_SAMPLE_RATE_FLOOR_HZ",
    "RELEASE_TRUE_PEAK_CEILING_DBTP",
    "analyze_audio_qc",
    "classify_audio_qc",
]
