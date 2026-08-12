"""Physical storage and deterministic analysis for reference audio sources.

Reference audio is deliberately stored outside the generated Take namespace.
This module measures files and PCM features; it never claims semantic listening,
song recognition, authorship, or permission beyond the user's explicit contract.
"""

from __future__ import annotations

import hashlib
import math
import os
import re
import shutil
import subprocess
import sys
from array import array
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from uuid import uuid4

from .models import (
    AudioMetricEstimate,
    AudioSectionBoundaryCandidate,
    AudioSourceRightsBasis,
    CreativeSourceAsset,
    DeterministicAudioAnalysis,
)


MAX_REFERENCE_AUDIO_BYTES = 100 * 1024 * 1024
MAX_REFERENCE_AUDIO_SECONDS = 900.0
MAX_REFERENCE_AUDIO_ASSETS = 3
DECODE_SAMPLE_RATE_HZ = 8_000
WAVEFORM_BUCKETS = 120
ALLOWED_REFERENCE_AUDIO_EXTENSIONS = {".mp3", ".wav", ".m4a", ".flac", ".ogg"}


class ReferenceAudioError(ValueError):
    pass


class ReferenceAudioUnavailableError(ReferenceAudioError):
    pass


class ReferenceAudioStore:
    ID_PATTERN = re.compile(r"^[0-9a-f-]{36}$")

    def __init__(self, root: Path | str, *, ffmpeg_binary: str | None = None):
        self.root = Path(root).expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.ffmpeg_binary = ffmpeg_binary or self._resolve_ffmpeg_binary()

    @staticmethod
    def _resolve_ffmpeg_binary() -> str | None:
        """Find ffmpeg even when a macOS LaunchAgent has a minimal PATH."""
        candidates = [
            os.environ.get("AMD_FFMPEG_PATH"),
            shutil.which("ffmpeg"),
            str(Path.home() / "bin" / "ffmpeg"),
            "/opt/homebrew/bin/ffmpeg",
            "/usr/local/bin/ffmpeg",
        ]
        for candidate in candidates:
            if candidate:
                path = Path(candidate).expanduser()
                if path.is_file() and os.access(path, os.X_OK):
                    return str(path)
        return None

    @staticmethod
    def sha256(content: bytes) -> str:
        return hashlib.sha256(content).hexdigest()

    def store(
        self,
        *,
        project_id: str,
        revision_added: int,
        filename: str,
        content: bytes,
        rights_basis: AudioSourceRightsBasis,
        borrow_intent: str,
        avoid_intent: str | None,
        user_note: str | None,
    ) -> CreativeSourceAsset:
        self._validate_id(project_id)
        if not content:
            raise ReferenceAudioError("reference audio is empty")
        if len(content) > MAX_REFERENCE_AUDIO_BYTES:
            raise ReferenceAudioError("reference audio exceeds the 100 MB local limit")
        normalized_borrow = " ".join(borrow_intent.split())
        if len(normalized_borrow) < 3:
            raise ReferenceAudioError("describe what may be borrowed from the reference audio")
        normalized_avoid = " ".join((avoid_intent or "").split()) or None

        safe_filename = self._safe_filename(filename)
        suffix = Path(safe_filename).suffix.lower()
        if suffix not in ALLOWED_REFERENCE_AUDIO_EXTENSIONS:
            raise ReferenceAudioError("unsupported reference audio; use MP3, WAV, M4A, FLAC, or OGG")
        inspection = self._inspect(content)
        expected_codec = {
            ".mp3": "MP3",
            ".wav": "WAV",
            ".m4a": "M4A",
            ".flac": "FLAC",
            ".ogg": "OGG",
        }[suffix]
        if inspection["codec"] != expected_codec:
            raise ReferenceAudioError("reference audio extension does not match its decoded container")
        duration = float(inspection["duration_seconds"])
        if duration < 1:
            raise ReferenceAudioError("reference audio must be at least 1 second")
        if duration > MAX_REFERENCE_AUDIO_SECONDS:
            raise ReferenceAudioError("reference audio exceeds the 15 minute analysis limit")

        analysis = self.analyze_content(content)
        asset_id = str(uuid4())
        relative_path = f"_audio/{project_id}/{asset_id}/original{suffix}"
        destination = self._safe_path(relative_path)
        destination.parent.mkdir(parents=True, exist_ok=False)
        temporary = destination.parent / f".{destination.name}.{uuid4().hex}.part"
        checksum = self.sha256(content)
        try:
            with temporary.open("wb") as handle:
                handle.write(content)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, destination)
            persisted = destination.read_bytes()
            if len(persisted) != len(content) or self.sha256(persisted) != checksum:
                raise ReferenceAudioError("reference audio failed checksum verification after persistence")
        except Exception:
            temporary.unlink(missing_ok=True)
            self.remove(relative_path)
            raise

        return CreativeSourceAsset(
            id=asset_id,
            project_id=project_id,
            revision_added=revision_added,
            filename=safe_filename,
            relative_path=relative_path,
            sha256=checksum,
            media_type={
                "MP3": "audio/mpeg",
                "WAV": "audio/wav",
                "M4A": "audio/mp4",
                "FLAC": "audio/flac",
                "OGG": "audio/ogg",
            }[expected_codec],
            kind="audio",
            creative_use="sonic_reference",
            fidelity="open_interpretation",
            user_note=user_note,
            size_bytes=len(content),
            analysis_status="READY_AUDIO_PHYSICAL",
            analysis_boundary=(
                "本地确定性容器与 PCM 物理分析；未执行歌曲识别、语义听评、翻唱、声音克隆或艺术家模仿。"
            ),
            audio_rights_basis=rights_basis,
            audio_borrow_intent=normalized_borrow,
            audio_avoid_intent=normalized_avoid,
            duration_seconds=round(duration, 3),
            codec=expected_codec,
            sample_rate_hz=inspection["sample_rate_hz"],
            channels=inspection["channels"],
            bitrate_bps=inspection["bitrate_bps"],
            deterministic_audio_analysis=analysis,
            created_at=datetime.now(timezone.utc),
        )

    def read_verified(self, asset: CreativeSourceAsset) -> bytes:
        if asset.kind != "audio":
            raise ReferenceAudioUnavailableError("creative source is not registered reference audio")
        path = self._safe_path(asset.relative_path)
        if not path.is_file():
            raise ReferenceAudioUnavailableError("reference audio file is missing")
        content = path.read_bytes()
        if len(content) != asset.size_bytes or self.sha256(content) != asset.sha256:
            raise ReferenceAudioUnavailableError("reference audio no longer matches its record")
        return content

    def analyze_content(self, content: bytes) -> DeterministicAudioAnalysis:
        """Decode exact bytes and return physical PCM evidence without semantics."""

        return self._analyze_pcm(self._decode_pcm(content))

    def remove(self, relative_path: str) -> None:
        try:
            path = self._safe_path(relative_path)
        except ReferenceAudioError:
            return
        path.unlink(missing_ok=True)
        for parent in (path.parent, path.parent.parent, path.parent.parent.parent):
            if parent == self.root or not parent.exists():
                continue
            try:
                parent.rmdir()
            except OSError:
                break

    @staticmethod
    def _inspect(content: bytes) -> dict[str, object]:
        try:
            from mutagen import File

            parsed = File(BytesIO(content))
            info = getattr(parsed, "info", None)
            duration = getattr(info, "length", None)
            sample_rate = getattr(info, "sample_rate", None)
            channels = getattr(info, "channels", None)
            if parsed is None or not duration or duration <= 0 or not sample_rate or not channels:
                raise ReferenceAudioError("file could not be validated as readable reference audio")
            class_name = type(parsed).__name__.upper()
            if class_name == "MP3":
                codec = "MP3"
            elif class_name == "WAVE":
                codec = "WAV"
            elif class_name == "MP4":
                codec = "M4A"
            elif class_name == "FLAC":
                codec = "FLAC"
            elif class_name.startswith("OGG"):
                codec = "OGG"
            else:
                raise ReferenceAudioError("reference audio codec is not supported")
            return {
                "duration_seconds": float(duration),
                "codec": codec,
                "sample_rate_hz": int(sample_rate),
                "channels": int(channels),
                "bitrate_bps": int(getattr(info, "bitrate", 0)) or None,
            }
        except ReferenceAudioError:
            raise
        except Exception as exc:
            raise ReferenceAudioError("file could not be validated as readable reference audio") from exc

    def _decode_pcm(self, content: bytes) -> array[float]:
        if not self.ffmpeg_binary:
            raise ReferenceAudioError("local ffmpeg audio analyzer is unavailable")
        try:
            result = subprocess.run(
                [
                    self.ffmpeg_binary,
                    "-v",
                    "error",
                    "-nostdin",
                    "-i",
                    "pipe:0",
                    "-vn",
                    "-ac",
                    "1",
                    "-ar",
                    str(DECODE_SAMPLE_RATE_HZ),
                    "-f",
                    "f32le",
                    "pipe:1",
                ],
                input=content,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=False,
                timeout=60,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise ReferenceAudioError("reference audio could not be decoded by the local analyzer") from exc
        if result.returncode != 0 or not result.stdout:
            raise ReferenceAudioError("reference audio could not be decoded by the local analyzer")
        pcm = array("f")
        pcm.frombytes(result.stdout)
        if sys.byteorder != "little":
            pcm.byteswap()
        if not pcm:
            raise ReferenceAudioError("reference audio decoded to an empty signal")
        return pcm

    @staticmethod
    def _estimate_bpm(pcm: array[float]) -> AudioMetricEstimate | None:
        """Estimate tempo from onset energy using an inter-onset interval histogram.

        Deterministic, dependency-free, and never presented as an observed fact:
        it returns a versioned estimate with confidence and a stated algorithm so
        the caller (and the user) can decide how much to trust it. Onset-based
        detection distinguishes a real 60 BPM beat from a 180 BPM one, which
        plain autocorrelation cannot.
        """
        hop = DECODE_SAMPLE_RATE_HZ // 20  # 50 ms hop -> 20 frames/sec
        if len(pcm) < hop * 80:  # need at least ~4 s of audio
            return None
        frame_count = len(pcm) // hop
        frames = [0.0] * frame_count
        for index in range(frame_count):
            start = index * hop
            end = min(start + hop, len(pcm))
            total = 0.0
            count = 0
            for sample_index in range(start, end):
                sample = float(pcm[sample_index])
                if math.isfinite(sample):
                    total += sample * sample
                    count += 1
            frames[index] = math.sqrt(total / count) if count else 0.0

        peak_frame = max(frames) or 1e-9
        norm = [value / peak_frame for value in frames]

        # Delta-spike rule first: it compares adjacent normalized energy
        # differences, so sustained loud music does not flood the histogram.
        onset_frames: list[int] = []
        for index in range(1, len(norm)):
            if norm[index] - norm[index - 1] > 0.15 and norm[index] > 0.2:
                onset_frames.append(index)

        # If the delta rule found too few onsets (e.g. very quiet passages),
        # fall back to a relative-rise rule on the raw energy frames.
        if len(onset_frames) < 6:
            relative_onsets: list[int] = []
            for index in range(1, len(frames)):
                prev_energy = frames[index - 1]
                cur_energy = frames[index]
                if cur_energy > 0.10 and cur_energy > prev_energy * 1.6:
                    relative_onsets.append(index)
            if len(relative_onsets) > len(onset_frames):
                onset_frames = relative_onsets

        # lag = (60 / bpm) * 20  ->  bpm 240 => lag 5, bpm 50 => lag 24
        min_lag = 5
        max_lag = 24
        interval_hist: dict[int, int] = {}
        for index in range(1, len(onset_frames)):
            gap = onset_frames[index] - onset_frames[index - 1]
            if min_lag <= gap <= max_lag:
                interval_hist[gap] = interval_hist.get(gap, 0) + 1

        if interval_hist:
            best_gap = max(interval_hist, key=interval_hist.get)
            best_count = interval_hist[best_gap]
            total_onsets = len(onset_frames)
            if total_onsets >= 6 and best_count >= max(2, total_onsets // 4):
                bpm = 1200.0 / best_gap
                if 40.0 <= bpm <= 260.0:
                    confidence = round(
                        max(0.0, min(1.0, best_count / max(total_onsets, 1))), 3
                    )
                    return AudioMetricEstimate(
                        value=round(bpm, 1),
                        unit="bpm",
                        algorithm="onset-interval-histogram",
                        algorithm_version="1.0.0",
                        confidence=confidence,
                    )

        # Fallback: autocorrelation on the normalized, mean-centered envelope.
        mean = sum(norm) / len(norm)
        centered = [value - mean for value in norm]
        scores: list[float] = []
        for lag in range(max_lag + 1):
            if lag == 0:
                scores.append(0.0)
                continue
            score = 0.0
            pairs = 0
            for index in range(lag, len(centered)):
                score += centered[index] * centered[index - lag]
                pairs += 1
            scores.append(score / pairs if pairs else 0.0)

        candidates: list[tuple[float, float]] = []  # (lag_float, score)
        for lag in range(min_lag, max_lag + 1):
            prev_score = scores[lag - 1]
            cur_score = scores[lag]
            next_score = scores[lag + 1] if lag + 1 < len(scores) else cur_score
            if cur_score >= prev_score and cur_score >= next_score and cur_score > 0:
                denom = prev_score - 2 * cur_score + next_score
                if abs(denom) > 1e-12:
                    offset = 0.5 * (prev_score - next_score) / denom
                    offset = max(-0.5, min(0.5, offset))
                    lag_float = lag + offset
                else:
                    lag_float = float(lag)
                candidates.append((lag_float, cur_score))

        if not candidates:
            return None
        candidates.sort(key=lambda item: item[1], reverse=True)

        # Resolve tempo ambiguity: prefer the fastest plausible candidate when a
        # slower candidate is an integer multiple (2x/3x) of a faster one and the
        # faster one also scores well (>= 80% of the best peak).
        best_score = candidates[0][1]
        chosen_lag, chosen_score = candidates[0]
        for lag_float, score in sorted(candidates, key=lambda item: item[0]):
            if score < best_score * 0.8:
                continue
            ratio = chosen_lag / lag_float
            if 1.7 <= ratio <= 2.3 or 2.7 <= ratio <= 3.3:
                chosen_lag = lag_float
                chosen_score = score

        if chosen_lag <= 0:
            return None
        bpm = 1200.0 / chosen_lag
        if not (40.0 <= bpm <= 260.0):
            return None
        confidence = round(max(0.0, min(1.0, chosen_score)), 3)
        return AudioMetricEstimate(
            value=round(bpm, 1),
            unit="bpm",
            algorithm="rms-envelope-autocorrelation",
            algorithm_version="2.0.0",
            confidence=confidence,
        )

    @staticmethod
    def _analyze_pcm(pcm: array[float]) -> DeterministicAudioAnalysis:
        silence_threshold = 10 ** (-50 / 20)
        window_size = DECODE_SAMPLE_RATE_HZ * 2
        bucket_size = max(1, math.ceil(len(pcm) / WAVEFORM_BUCKETS))
        envelope = [0.0] * min(WAVEFORM_BUCKETS, math.ceil(len(pcm) / bucket_size))
        window_count = math.ceil(len(pcm) / window_size)
        window_sums = [0.0] * window_count
        window_samples = [0] * window_count
        peak = 0.0
        square_sum = 0.0
        finite_count = 0
        silent_count = 0
        clipping_count = 0
        for index, raw_sample in enumerate(pcm):
            sample = float(raw_sample)
            if not math.isfinite(sample):
                continue
            magnitude = abs(sample)
            peak = max(peak, magnitude)
            square = sample * sample
            square_sum += square
            finite_count += 1
            silent_count += magnitude <= silence_threshold
            clipping_count += magnitude >= 0.999
            bucket_index = min(index // bucket_size, len(envelope) - 1)
            envelope[bucket_index] = max(envelope[bucket_index], magnitude)
            window_index = index // window_size
            window_sums[window_index] += square
            window_samples[window_index] += 1
        if not finite_count:
            raise ReferenceAudioError("reference audio contains no finite PCM samples")
        rms = math.sqrt(square_sum / finite_count)
        silence_fraction = silent_count / finite_count
        clipping_fraction = clipping_count / finite_count
        envelope = [round(value, 6) for value in envelope]
        window_rms = [
            math.sqrt(total / count)
            for total, count in zip(window_sums, window_samples, strict=True)
            if count >= DECODE_SAMPLE_RATE_HZ
        ]
        boundaries: list[AudioSectionBoundaryCandidate] = []
        for index in range(1, len(window_rms)):
            before = max(window_rms[index - 1], 1e-9)
            after = max(window_rms[index], 1e-9)
            change_db = abs(20 * math.log10(after / before))
            if change_db >= 5:
                boundaries.append(
                    AudioSectionBoundaryCandidate(
                        position_ms=index * 2000,
                        confidence=round(min(0.85, 0.35 + change_db / 30), 3),
                        algorithm="two-second-rms-change-candidate",
                        algorithm_version="1.0.0",
                    )
                )

        peak_dbfs = 20 * math.log10(max(peak, 1e-8))
        rms_dbfs = 20 * math.log10(max(rms, 1e-8))
        bpm_estimate = ReferenceAudioStore._estimate_bpm(pcm)
        if bpm_estimate is not None:
            bpm_boundary = (
                f"BPM 估计 {bpm_estimate.value}（{bpm_estimate.algorithm} "
                f"v{bpm_estimate.algorithm_version}，置信 {bpm_estimate.confidence}）；"
                "是包络 onset 的确定性估计，不是听音结论。"
            )
        else:
            bpm_boundary = "音频过短或信号不适合 onset 检测，未估计 BPM。"
        return DeterministicAudioAnalysis(
            decoded_sample_rate_hz=DECODE_SAMPLE_RATE_HZ,
            waveform_peak_envelope=envelope,
            peak_dbfs=round(max(-160.0, min(24.0, peak_dbfs)), 3),
            rms_dbfs=round(max(-160.0, min(24.0, rms_dbfs)), 3),
            silence_fraction=round(silence_fraction, 6),
            clipping_fraction=round(clipping_fraction, 6),
            crest_factor_db=round(max(0.0, min(180.0, peak_dbfs - rms_dbfs)), 3),
            bpm_estimate=bpm_estimate,
            section_boundary_candidates=boundaries[:24],
            analyzed_at=datetime.now(timezone.utc),
            evidence_boundary=(
                "ffmpeg 单声道 8 kHz PCM 的确定性物理特征；段落仅为两秒 RMS 跳变候选；"
                + bpm_boundary
                + "未估计调性，未执行语义听评。"
            ),
        )

    def _safe_path(self, relative_path: str) -> Path:
        relative = Path(relative_path)
        if relative.is_absolute() or ".." in relative.parts:
            raise ReferenceAudioError("reference audio path is invalid")
        resolved = (self.root / relative).resolve()
        if self.root not in resolved.parents:
            raise ReferenceAudioError("reference audio path escaped the storage root")
        return resolved

    @classmethod
    def _validate_id(cls, value: str) -> None:
        if not cls.ID_PATTERN.fullmatch(value):
            raise ReferenceAudioError("reference audio lineage id is invalid")

    @staticmethod
    def _safe_filename(filename: str) -> str:
        normalized = Path(filename or "reference-audio.bin").name.replace("\r", "").replace("\n", "").strip()
        return (normalized or "reference-audio.bin")[:240]


__all__ = [
    "MAX_REFERENCE_AUDIO_ASSETS",
    "MAX_REFERENCE_AUDIO_BYTES",
    "ReferenceAudioError",
    "ReferenceAudioStore",
    "ReferenceAudioUnavailableError",
]
