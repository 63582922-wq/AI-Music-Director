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
    ) -> dict:
        """Persist an Eleven Music response only after codec and duration checks pass."""

        return self._store_provider_generated_mp3(
            project_id,
            take_id,
            content,
            provider_slug="eleven-music",
            expected_sample_rate_hz=48_000,
            expected_duration_seconds=expected_duration_seconds,
        )

    def store_generated_minimax_mp3(
        self,
        project_id: str,
        take_id: str,
        content: bytes,
    ) -> dict:
        """Persist MiniMax output after MP3/44.1 kHz and disk round-trip checks.

        The documented MiniMax request has no exact duration parameter, so the
        creative target must not be used as a physical-duration rejection gate.
        """

        return self._store_provider_generated_mp3(
            project_id,
            take_id,
            content,
            provider_slug="minimax-music",
            expected_sample_rate_hz=44_100,
            expected_duration_seconds=None,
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
    ) -> dict:
        """Persist a declared MP3 route without inventing undocumented constraints."""

        return self._store_provider_generated_mp3(
            project_id,
            take_id,
            content,
            provider_slug=provider_slug,
            expected_sample_rate_hz=expected_sample_rate_hz,
            expected_duration_seconds=expected_duration_seconds,
        )

    def _store_provider_generated_mp3(
        self,
        project_id: str,
        take_id: str,
        content: bytes,
        *,
        provider_slug: str,
        expected_sample_rate_hz: int | None,
        expected_duration_seconds: float | None,
    ) -> dict:
        if not content:
            raise AudioAssetError("generated audio response is empty")
        if len(content) > MAX_AUDIO_BYTES:
            raise AudioAssetError("generated audio exceeds 100 MB")
        inspection = self._inspect(content)
        if inspection is None or inspection["codec"] != "MP3":
            raise AudioAssetError("generated response is not a readable MP3")
        if (
            expected_sample_rate_hz is not None
            and inspection["sample_rate_hz"] != expected_sample_rate_hz
        ):
            raise AudioAssetError(
                f"generated MP3 sample rate is not {expected_sample_rate_hz / 1000:g} kHz"
            )
        if expected_duration_seconds is not None:
            tolerance = max(3.0, expected_duration_seconds * 0.15)
            if abs(inspection["duration_seconds"] - expected_duration_seconds) > tolerance:
                raise AudioAssetError(
                    "generated MP3 duration is outside the authorized tolerance"
                )
        return self._store_verified(
            project_id,
            take_id,
            f"{provider_slug}-{take_id}.mp3",
            content,
            suffix=".mp3",
            inspection=inspection,
            mime_type="audio/mpeg",
        )

    def quarantine(self, project_id: str, job_id: str, content: bytes) -> str | None:
        """Retain ambiguous provider bytes outside the verified take namespace."""

        if not content or len(content) > MAX_AUDIO_BYTES:
            return None
        quarantine_dir = (self.root / "_quarantine" / project_id).resolve()
        if self.root not in quarantine_dir.parents:
            return None
        quarantine_dir.mkdir(parents=True, exist_ok=True)
        destination = quarantine_dir / f"{job_id}.mp3"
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
        expected = Path("_quarantine") / project_id / f"{job_id}.mp3"
        relative = Path(relative_path)
        if (
            relative.is_absolute()
            or ".." in relative.parts
            or relative.parts != expected.parts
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
            codec = "MP3" if codec_name == "MP3" else codec_name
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
