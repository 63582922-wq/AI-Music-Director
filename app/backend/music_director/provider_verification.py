from __future__ import annotations

import hashlib
import hmac
import json
import os
import tempfile
import threading
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Mapping


PROVIDER_VERIFICATION_SCHEMA_VERSION = 1
DEFAULT_PROVIDER_VERIFICATION_TTL = timedelta(hours=24)
SUPPORTED_PROVIDER_IDS = frozenset(
    {
        "eleven_music",
        "minimax_music",
        "mureka_music",
        "stable_audio",
        "sunoapi_org",
    }
)


@dataclass(frozen=True)
class ProviderVerificationEvidence:
    """One bounded, non-secret observation from a read-only provider endpoint."""

    provider: str
    credential_fingerprint: str
    verified_at: datetime
    expires_at: datetime
    boundary: str
    subscription_tier: str | None = None
    status: str | None = None
    available_credits: int | None = None

    @property
    def tier(self) -> str | None:
        """Compatibility with ElevenMusicSubscriptionVerification."""

        return self.subscription_tier


Clock = Callable[[], datetime]


class ProviderVerificationEvidenceStore:
    """Persist sanitized verification evidence without persisting credentials.

    The credential fingerprint is deliberately provider-scoped and one-way.  A
    record is only returned when it matches the currently configured credential
    and remains inside its TTL. Loading evidence never contacts a provider.
    """

    def __init__(
        self,
        path: Path,
        *,
        ttl: timedelta = DEFAULT_PROVIDER_VERIFICATION_TTL,
        clock: Clock | None = None,
    ) -> None:
        if ttl <= timedelta(0):
            raise ValueError("provider verification TTL must be positive")
        self.path = path
        self.ttl = ttl
        self._clock = clock or (lambda: datetime.now(timezone.utc))
        self._lock = threading.RLock()

    @staticmethod
    def credential_fingerprint(provider: str, credential: str) -> str:
        if provider not in SUPPORTED_PROVIDER_IDS:
            raise ValueError("unsupported provider verification id")
        normalized = credential.strip()
        if not normalized:
            raise ValueError("credential cannot be empty")
        digest = hashlib.sha256(
            b"ai-music-director/provider-verification/v1\0"
            + provider.encode("utf-8")
            + b"\0"
            + normalized.encode("utf-8")
        ).hexdigest()
        return f"sha256:{digest}"

    def load(
        self,
        provider: str,
        credential: str | None,
    ) -> ProviderVerificationEvidence | None:
        if provider not in SUPPORTED_PROVIDER_IDS or not credential or not credential.strip():
            return None
        expected_fingerprint = self.credential_fingerprint(provider, credential)
        with self._lock:
            payload = self._read_payload()
            records = payload.get("providers")
            if not isinstance(records, Mapping):
                return None
            raw = records.get(provider)
            evidence = self._parse_record(provider, raw)
            if evidence is None:
                return None
            if not hmac.compare_digest(
                evidence.credential_fingerprint,
                expected_fingerprint,
            ):
                return None
            now = self._aware_utc(self._clock())
            if evidence.verified_at > now + timedelta(minutes=5):
                return None
            if evidence.expires_at <= now:
                return None
            return evidence

    def save_success(
        self,
        provider: str,
        credential: str,
        verification: object,
    ) -> ProviderVerificationEvidence:
        verified_at = self._aware_utc(getattr(verification, "verified_at"))
        now = self._aware_utc(self._clock())
        # Provider timestamps are expected to be generated locally. A wildly
        # future value must not create an effectively unbounded green status.
        if verified_at > now + timedelta(minutes=5):
            raise ValueError("provider verification timestamp is in the future")
        boundary = getattr(verification, "boundary", None)
        if not isinstance(boundary, str) or not boundary.strip():
            raise ValueError("provider verification boundary is missing")
        evidence = ProviderVerificationEvidence(
            provider=provider,
            credential_fingerprint=self.credential_fingerprint(provider, credential),
            verified_at=verified_at,
            expires_at=verified_at + self.ttl,
            boundary=boundary.strip()[:2000],
            subscription_tier=self._optional_text(getattr(verification, "tier", None)),
            status=self._optional_text(getattr(verification, "status", None)),
            available_credits=self._optional_credits(
                getattr(verification, "available_credits", None)
            ),
        )
        with self._lock:
            payload = self._read_payload()
            records = payload.get("providers")
            sanitized_records = dict(records) if isinstance(records, Mapping) else {}
            sanitized_records[provider] = self._serialize_record(evidence)
            self._write_payload(
                {
                    "schema_version": PROVIDER_VERIFICATION_SCHEMA_VERSION,
                    "providers": sanitized_records,
                }
            )
        return evidence

    def delete(self, provider: str) -> None:
        if provider not in SUPPORTED_PROVIDER_IDS:
            return
        with self._lock:
            payload = self._read_payload()
            records = payload.get("providers")
            if not isinstance(records, Mapping) or provider not in records:
                return
            sanitized_records = dict(records)
            sanitized_records.pop(provider, None)
            self._write_payload(
                {
                    "schema_version": PROVIDER_VERIFICATION_SCHEMA_VERSION,
                    "providers": sanitized_records,
                }
            )

    def _read_payload(self) -> dict[str, Any]:
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except (FileNotFoundError, OSError, UnicodeError, json.JSONDecodeError):
            return {
                "schema_version": PROVIDER_VERIFICATION_SCHEMA_VERSION,
                "providers": {},
            }
        if not isinstance(raw, dict):
            return {
                "schema_version": PROVIDER_VERIFICATION_SCHEMA_VERSION,
                "providers": {},
            }
        if raw.get("schema_version") != PROVIDER_VERIFICATION_SCHEMA_VERSION:
            return {
                "schema_version": PROVIDER_VERIFICATION_SCHEMA_VERSION,
                "providers": {},
            }
        return raw

    def _write_payload(self, payload: Mapping[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        serialized = json.dumps(
            payload,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        ) + "\n"
        fd, temporary_path = tempfile.mkstemp(
            dir=self.path.parent,
            prefix=f".{self.path.name}.",
            suffix=".tmp",
        )
        try:
            os.fchmod(fd, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                fd = -1
                handle.write(serialized)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary_path, self.path)
            os.chmod(self.path, 0o600)
        finally:
            if fd >= 0:
                os.close(fd)
            try:
                os.unlink(temporary_path)
            except FileNotFoundError:
                pass

    @classmethod
    def _parse_record(
        cls,
        provider: str,
        raw: object,
    ) -> ProviderVerificationEvidence | None:
        if not isinstance(raw, Mapping):
            return None
        try:
            stored_provider = raw.get("provider")
            fingerprint = raw.get("credential_fingerprint")
            boundary = raw.get("boundary")
            if (
                stored_provider != provider
                or not isinstance(fingerprint, str)
                or not fingerprint.startswith("sha256:")
                or len(fingerprint) != 71
                or not isinstance(boundary, str)
                or not boundary.strip()
            ):
                return None
            verified_at = cls._parse_datetime(raw.get("verified_at"))
            expires_at = cls._parse_datetime(raw.get("expires_at"))
            if expires_at <= verified_at:
                return None
            return ProviderVerificationEvidence(
                provider=provider,
                credential_fingerprint=fingerprint,
                verified_at=verified_at,
                expires_at=expires_at,
                boundary=boundary.strip()[:2000],
                subscription_tier=cls._optional_text(raw.get("subscription_tier")),
                status=cls._optional_text(raw.get("status")),
                # A credit balance becomes stale as soon as another task is
                # billed. The live verify response may return it, but restart
                # recovery must never present it as a current balance.
                available_credits=None,
            )
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _serialize_record(evidence: ProviderVerificationEvidence) -> dict[str, Any]:
        return {
            "provider": evidence.provider,
            "credential_fingerprint": evidence.credential_fingerprint,
            "verified_at": evidence.verified_at.isoformat(),
            "expires_at": evidence.expires_at.isoformat(),
            "boundary": evidence.boundary,
            "subscription_tier": evidence.subscription_tier,
            "status": evidence.status,
        }

    @staticmethod
    def _parse_datetime(value: object) -> datetime:
        if not isinstance(value, str):
            raise ValueError("missing datetime")
        return ProviderVerificationEvidenceStore._aware_utc(
            datetime.fromisoformat(value.replace("Z", "+00:00"))
        )

    @staticmethod
    def _aware_utc(value: datetime) -> datetime:
        if not isinstance(value, datetime) or value.tzinfo is None:
            raise ValueError("verification datetime must be timezone-aware")
        return value.astimezone(timezone.utc)

    @staticmethod
    def _optional_text(value: object) -> str | None:
        if not isinstance(value, str) or not value.strip():
            return None
        return value.strip()[:500]

    @staticmethod
    def _optional_credits(value: object) -> int | None:
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError("provider credits must be a non-negative integer")
        return value
