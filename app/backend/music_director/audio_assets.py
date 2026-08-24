from __future__ import annotations

import hashlib
import mimetypes
import os
from io import BytesIO
from pathlib import Path
from typing import BinaryIO
from uuid import uuid4


MAX_AUDIO_BYTES = 100 * 1024 * 1024
ALLOWED_EXTENSIONS = {".mp3", ".wav", ".m4a", ".aac", ".flac", ".ogg"}
PROVIDER_AUDIO_FORMATS = {
    "MP3": {
        "suffix": ".mp3",
        "mime_type": "audio/mpeg",
        "declared_mime_types": {"audio/mpeg", "audio/mp3"},
    },
    "WAV": {
        "suffix": ".wav",
        "mime_type": "audio/wav",
        "declared_mime_types": {
            "audio/wav",
            "audio/wave",
            "audio/x-wav",
            "audio/vnd.wave",
        },
    },
    "FLAC": {
        "suffix": ".flac",
        "mime_type": "audio/flac",
        "declared_mime_types": {"audio/flac", "audio/x-flac"},
    },
}
GENERIC_BINARY_MIME_TYPES = {
    "application/octet-stream",
    "binary/octet-stream",
    "application/download",
    "application/x-download",
}


class AudioAssetError(ValueError):
    pass


class AudioAssetUnavailableError(AudioAssetError):
    """A registered asset cannot be opened safely from the verified asset root."""


class AudioAssetStore:
    def __init__(self, root: Path | str):
        self.root = Path(root).expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def store(self, project_id: str, take_id: str, filename: str, content: bytes) -> dict:
        if not content:
            raise AudioAssetError("audio file is empty")
        if len(content) > MAX_AUDIO_BYTES:
            raise AudioAssetError("audio file exceeds 100 MB")
        safe_name = Path(filename).name
        suffix = Path(safe_name).suffix.lower()
        if suffix not in ALLOWED_EXTENSIONS:
            raise AudioAssetError("unsupported audio extension")

        inspection = self._inspect(content)
        if inspection is None:
            raise AudioAssetError("file could not be validated as readable audio")
        return self._store_verified(
            project_id,
            take_id,
            safe_name,
            content,
            suffix=suffix,
            inspection=inspection,
            mime_type=mimetypes.guess_type(safe_name)[0] or "application/octet-stream",
        )

    def store_generated_mp3(
        self,
        project_id: str,
        take_id: str,
        content: bytes,
        *,
        expected_duration_seconds: float,
        declared_content_type: str | None = None,
    ) -> dict:
        """Persist an Eleven Music response only after codec and duration checks pass."""

        return self.store_generated_provider_audio(
            project_id,
            take_id,
            content,
            provider_slug="eleven-music",
            expected_codecs=("MP3",),
            expected_sample_rate_hz=48_000,
            expected_duration_seconds=expected_duration_seconds,
            declared_content_type=declared_content_type,
        )

    def store_generated_minimax_mp3(
        self,
        project_id: str,
        take_id: str,
        content: bytes,
        *,
        declared_content_type: str | None = None,
    ) -> dict:
        """Persist MiniMax output after MP3/44.1 kHz and disk round-trip checks.

        The documented MiniMax request has no exact duration parameter, so the
        creative target must not be used as a physical-duration rejection gate.
        """

        return self.store_generated_provider_audio(
            project_id,
            take_id,
            content,
            provider_slug="minimax-music",
            expected_codecs=("MP3",),
            expected_sample_rate_hz=44_100,
            expected_duration_seconds=None,
            declared_content_type=declared_content_type,
        )

    def store_generated_provider_mp3(
        self,
        project_id: str,
        take_id: str,
        content: bytes,
        *,
        provider_slug: str,
        expected_sample_rate_hz: int | None,
        expected_duration_seconds: float | None,
        declared_content_type: str | None = None,
    ) -> dict:
        """Persist a declared MP3 route without inventing undocumented constraints."""

        return self.store_generated_provider_audio(
            project_id,
            take_id,
            content,
            provider_slug=provider_slug,
            expected_codecs=("MP3",),
            expected_sample_rate_hz=expected_sample_rate_hz,
            expected_duration_seconds=expected_duration_seconds,
            declared_content_type=declared_content_type,
        )

    def store_generated_provider_audio(
        self,
        project_id: str,
        take_id: str,
        content: bytes,
        *,
        provider_slug: str,
        expected_codecs: tuple[str, ...] = ("MP3", "WAV", "FLAC"),
        expected_sample_rate_hz: int | None,
        expected_duration_seconds: float | None,
        declared_content_type: str | None = None,
    ) -> dict:
        """Persist original Provider bytes after codec, header, and duration checks.

        The destination extension and MIME type are derived from the inspected
        bytes, never from a remote filename or untrusted response header.  This
        preserves Provider MP3/WAV/FLAC originals without local transcoding.
        """

        if not content:
            raise AudioAssetError("generated audio response is empty")
        if len(content) > MAX_AUDIO_BYTES:
            raise AudioAssetError("generated audio exceeds 100 MB")
        inspection = self._inspect(content)
        if inspection is None:
            raise AudioAssetError("generated response is not readable audio")
        codec = str(inspection["codec"]).upper()
        format_contract = PROVIDER_AUDIO_FORMATS.get(codec)
        if format_contract is None:
            raise AudioAssetError(
                "generated response must be Provider-original MP3, WAV, or FLAC"
            )
        normalized_expected = tuple(
            dict.fromkeys(str(value).strip().upper() for value in expected_codecs)
        )
        if not normalized_expected or any(
            value not in PROVIDER_AUDIO_FORMATS for value in normalized_expected
        ):
            raise AudioAssetError("generated audio codec contract is invalid")
        if codec not in normalized_expected:
            expected_label = ", ".join(normalized_expected)
            raise AudioAssetError(
                f"generated response codec is {codec}, expected {expected_label}"
            )
        normalized_content_type = (
            declared_content_type.split(";", 1)[0].strip().lower()
            if declared_content_type
            else ""
        )
        # Some Provider CDNs deliberately serve signed downloads with a generic
        # binary MIME type.  Accept those generic declarations because the
        # physical codec is still inspected below; continue rejecting a
        # contradictory audio MIME such as audio/mpeg for physical WAV bytes.
        if (
            normalized_content_type
            and normalized_content_type not in GENERIC_BINARY_MIME_TYPES
        ):
            allowed_mime_types = format_contract["declared_mime_types"]
            if normalized_content_type not in allowed_mime_types:
                raise AudioAssetError(
                    "generated response Content-Type does not match its physical codec"
                )
        if (
            expected_sample_rate_hz is not None
            and inspection["sample_rate_hz"] != expected_sample_rate_hz
        ):
            raise AudioAssetError(
                f"generated audio sample rate is not {expected_sample_rate_hz / 1000:g} kHz"
            )
        if expected_duration_seconds is not None:
            tolerance = max(3.0, expected_duration_seconds * 0.15)
            if abs(inspection["duration_seconds"] - expected_duration_seconds) > tolerance:
                raise AudioAssetError(
                    "generated audio duration is outside the authorized tolerance"
                )
        suffix = str(format_contract["suffix"])
        mime_type = str(format_contract["mime_type"])
        return self._store_verified(
            project_id,
            take_id,
            f"{provider_slug}-{take_id}{suffix}",
            content,
            suffix=suffix,
            inspection=inspection,
            mime_type=mime_type,
        )

    def quarantine(self, project_id: str, job_id: str, content: bytes) -> str | None:
        """Retain ambiguous provider bytes outside the verified take namespace."""

        if not content or len(content) > MAX_AUDIO_BYTES:
            return None
        quarantine_dir = (self.root / "_quarantine" / project_id).resolve()
        if self.root not in quarantine_dir.parents:
            return None
        quarantine_dir.mkdir(parents=True, exist_ok=True)
        inspection = self._inspect(content)
        format_contract = (
            PROVIDER_AUDIO_FORMATS.get(str(inspection["codec"]).upper())
            if inspection is not None
            else None
        )
        suffix = str(format_contract["suffix"]) if format_contract else ".bin"
        destination = quarantine_dir / f"{job_id}{suffix}"
        temporary = quarantine_dir / f".{job_id}.{uuid4().hex}.part"
        try:
            with temporary.open("wb") as handle:
                handle.write(content)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, destination)
        finally:
            if temporary.exists():
                temporary.unlink()
        return destination.relative_to(self.root).as_posix()

    def read_quarantined(
        self,
        project_id: str,
        job_id: str,
        relative_path: str,
    ) -> bytes:
        """Read only the exact quarantine file registered to one persisted Job."""

        if Path(project_id).name != project_id or Path(job_id).name != job_id:
            raise AudioAssetUnavailableError("quarantined audio asset is unavailable")
        relative = Path(relative_path)
        expected_parent = Path("_quarantine") / project_id
        expected_names = {
            f"{job_id}.mp3",
            f"{job_id}.wav",
            f"{job_id}.flac",
            f"{job_id}.bin",
        }
        if (
            relative.is_absolute()
            or ".." in relative.parts
            or relative.parent != expected_parent
            or relative.name not in expected_names
        ):
            raise AudioAssetUnavailableError("quarantined audio asset is unavailable")
        try:
            resolved = (self.root / relative).resolve(strict=True)
        except (FileNotFoundError, OSError, RuntimeError) as exc:
            raise AudioAssetUnavailableError(
                "quarantined audio asset is unavailable"
            ) from exc
        if self.root not in resolved.parents or not resolved.is_file():
            raise AudioAssetUnavailableError("quarantined audio asset is unavailable")
        try:
            with resolved.open("rb") as handle:
                actual_size = os.fstat(handle.fileno()).st_size
                if actual_size <= 0 or actual_size > MAX_AUDIO_BYTES:
                    raise AudioAssetUnavailableError(
                        "quarantined audio asset is unavailable"
                    )
                content = handle.read(MAX_AUDIO_BYTES + 1)
        except AudioAssetUnavailableError:
            raise
        except OSError as exc:
            raise AudioAssetUnavailableError(
                "quarantined audio asset is unavailable"
            ) from exc
        if len(content) != actual_size:
            raise AudioAssetUnavailableError("quarantined audio asset is unavailable")
        return content

    def remove(self, relative_path: str) -> None:
        path = (self.root / relative_path).resolve()
        if self.root not in path.parents:
            return
        if path.is_file():
            path.unlink()
        for parent in (path.parent, path.parent.parent):
            if parent == self.root or self.root not in parent.parents or not parent.exists():
                continue
            try:
                parent.rmdir()
            except OSError:
                break

    def open_registered(
        self,
        relative_path: str,
        *,
        expected_size_bytes: int,
    ) -> tuple[BinaryIO, int]:
        """Open a registered take without permitting arbitrary filesystem access."""

        relative = Path(relative_path)
        if (
            relative.is_absolute()
            or not relative.parts
            or ".." in relative.parts
            or relative.parts[0] == "_quarantine"
        ):
            raise AudioAssetUnavailableError("registered audio asset is unavailable")

        try:
            resolved = (self.root / relative).resolve(strict=True)
        except (FileNotFoundError, OSError, RuntimeError) as exc:
            raise AudioAssetUnavailableError("registered audio asset is unavailable") from exc
        if self.root not in resolved.parents or not resolved.is_file():
            raise AudioAssetUnavailableError("registered audio asset is unavailable")
        resolved_relative = resolved.relative_to(self.root)
        if resolved_relative.parts[0].casefold() == "_quarantine":
            raise AudioAssetUnavailableError("registered audio asset is unavailable")

        try:
            handle = resolved.open("rb")
            actual_size = os.fstat(handle.fileno()).st_size
        except OSError as exc:
            raise AudioAssetUnavailableError("registered audio asset is unavailable") from exc
        if actual_size != expected_size_bytes or actual_size <= 0 or actual_size > MAX_AUDIO_BYTES:
            handle.close()
            raise AudioAssetUnavailableError("registered audio asset is unavailable")
        return handle, actual_size

    @staticmethod
    def _inspect(content: bytes) -> dict | None:
        try:
            from mutagen import File

            parsed = File(BytesIO(content))
            info = getattr(parsed, "info", None)
            length = getattr(info, "length", None)
            if length is None or length <= 0:
                return None
            codec_name = type(parsed).__name__.upper()
            codec = {
                "MP3": "MP3",
                "WAVE": "WAV",
                "FLAC": "FLAC",
                "MP4": "M4A",
            }.get(codec_name, "OGG" if codec_name.startswith("OGG") else codec_name)
            return {
                "duration_seconds": float(length),
                "codec": codec,
                "sample_rate_hz": getattr(info, "sample_rate", None),
                "channels": getattr(info, "channels", None),
                "bitrate_bps": getattr(info, "bitrate", None),
            }
        except Exception:
            return None

    def _store_verified(
        self,
        project_id: str,
        take_id: str,
        filename: str,
        content: bytes,
        *,
        suffix: str,
        inspection: dict,
        mime_type: str,
    ) -> dict:
        project_dir = (self.root / project_id).resolve()
        if project_dir.parent != self.root:
            raise AudioAssetError("invalid project asset path")
        project_dir.mkdir(parents=True, exist_ok=True)
        destination = project_dir / f"{take_id}{suffix}"
        temporary = project_dir / f".{take_id}.{uuid4().hex}.part"
        expected_checksum = hashlib.sha256(content).hexdigest()
        try:
            with temporary.open("wb") as handle:
                handle.write(content)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, destination)
        finally:
            if temporary.exists():
                temporary.unlink()

        persisted = destination.read_bytes()
        persisted_inspection = self._inspect(persisted)
        if (
            hashlib.sha256(persisted).hexdigest() != expected_checksum
            or persisted_inspection is None
        ):
            destination.unlink(missing_ok=True)
            raise AudioAssetError("physical audio verification failed after persistence")

        return {
            "filename": filename,
            "relative_path": destination.relative_to(self.root).as_posix(),
            "sha256": expected_checksum,
            "mime_type": mime_type,
            "size_bytes": len(persisted),
            "duration_seconds": round(persisted_inspection["duration_seconds"], 3),
            "codec": persisted_inspection["codec"],
            "sample_rate_hz": persisted_inspection["sample_rate_hz"],
            "channels": persisted_inspection["channels"],
            "bitrate_bps": persisted_inspection["bitrate_bps"],
        }
