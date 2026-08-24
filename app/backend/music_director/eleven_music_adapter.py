from __future__ import annotations

import os
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

import httpx

from .credentials import MacOSKeychainCredentialStore


ELEVEN_MUSIC_BASE_URL = "https://api.elevenlabs.io"
ELEVEN_MUSIC_MODEL_ID = "music_v2"
ELEVEN_MUSIC_OUTPUT_FORMAT = "mp3_48000_320"
ELEVEN_MUSIC_COMPATIBLE_OUTPUT_FORMATS = {
    "mp3_48000_192",
    "mp3_48000_320",
}
ELEVEN_MUSIC_KEYCHAIN_SERVICE = "com.cft.ai-music-director.eleven-music-api-key"
ELEVEN_MUSIC_ENVIRONMENT_VARIABLE = "ELEVENLABS_API_KEY"
MAX_MUSIC_RESPONSE_BYTES = 100 * 1024 * 1024


class ElevenMusicError(RuntimeError):
    """Base error with a stable, log-safe classification for the service layer."""

    def __init__(
        self,
        message: str,
        *,
        code: str,
        status_code: int | None = None,
        ambiguous_submission: bool = False,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.status_code = status_code
        self.ambiguous_submission = ambiguous_submission


class ElevenMusicCredentialMissingError(ElevenMusicError):
    def __init__(self) -> None:
        super().__init__(
            "Eleven Music API credential is not configured",
            code="CREDENTIAL_MISSING",
        )


class ElevenMusicRejectedError(ElevenMusicError):
    """A 4xx response: the provider explicitly rejected this request."""

    def __init__(self, message: str, *, code: str, status_code: int) -> None:
        super().__init__(
            message,
            code=code,
            status_code=status_code,
            ambiguous_submission=False,
        )


class ElevenMusicVerificationError(ElevenMusicError):
    """Subscription verification failed; this endpoint cannot incur music cost."""

    def __init__(self, message: str, *, code: str, status_code: int | None = None) -> None:
        super().__init__(
            message,
            code=code,
            status_code=status_code,
            ambiguous_submission=False,
        )


class ElevenMusicAmbiguousSubmissionError(ElevenMusicError):
    """The paid request may have reached the provider; callers must not auto-retry."""

    def __init__(self, message: str, *, code: str, status_code: int | None = None) -> None:
        super().__init__(
            message,
            code=code,
            status_code=status_code,
            ambiguous_submission=True,
        )


class ElevenMusicInvalidResponseError(ElevenMusicError):
    """The provider returned 2xx, but the body was not a usable audio response."""

    def __init__(self, message: str) -> None:
        super().__init__(
            message,
            code="INVALID_AUDIO_RESPONSE",
            ambiguous_submission=False,
        )


@dataclass(frozen=True)
class ElevenMusicSubscriptionVerification:
    """Deliberately minimal view of /v1/user/subscription.

    Character counts, invoices, and other account details are intentionally not
    propagated. A successful response proves credential/subscription endpoint
    access only; it does not prove Music entitlement or commercial-use rights.
    """

    tier: str | None
    status: str | None
    verified_at: datetime
    boundary: str = (
        "GET /v1/user/subscription succeeded; Music generation entitlement, "
        "remaining quota, pricing, and licensing were not exercised or proven"
    )


@dataclass(frozen=True)
class ElevenMusicAudioResult:
    audio_bytes: bytes
    song_id: str | None
    content_type: str
    received_at: datetime


CredentialReader = Callable[[], str | None]


class ElevenMusicAdapter:
    """Thin async REST adapter for Eleven Music v2.

    It performs exactly one HTTP request per method call. In particular, a
    compose timeout or 5xx is surfaced as ambiguous and is never retried here.
    The adapter only reads credentials; persistence belongs to the settings
    boundary and macOS Keychain store.
    """

    def __init__(
        self,
        *,
        credential_store: MacOSKeychainCredentialStore | None = None,
        credential_reader: CredentialReader | None = None,
        base_url: str | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        verification_timeout_seconds: float = 15.0,
        compose_timeout_seconds: float = 900.0,
    ) -> None:
        self._credential_store = credential_store or MacOSKeychainCredentialStore(
            service=ELEVEN_MUSIC_KEYCHAIN_SERVICE
        )
        self._credential_reader = credential_reader
        self.base_url = (base_url or ELEVEN_MUSIC_BASE_URL).rstrip("/")
        self._transport = transport
        self._verification_timeout_seconds = verification_timeout_seconds
        self._compose_timeout_seconds = compose_timeout_seconds

    def api_key(self) -> str | None:
        if self._credential_reader is not None:
            secret = self._credential_reader()
        else:
            secret = self._credential_store.get()
            if not secret:
                secret = os.environ.get(ELEVEN_MUSIC_ENVIRONMENT_VARIABLE)
        if not secret:
            return None
        normalized = secret.strip()
        return normalized or None

    def credentials_available(self) -> bool:
        return bool(self.api_key())

    @property
    def credential_store(self) -> MacOSKeychainCredentialStore:
        return self._credential_store

    async def verify_subscription(self) -> ElevenMusicSubscriptionVerification:
        """Make one read-only credential check and return a sanitized result."""

        api_key = self._required_api_key()
        try:
            async with self._client(api_key, self._verification_timeout_seconds) as client:
                response = await client.get("/v1/user/subscription")
        except (httpx.RequestError, TimeoutError, OSError) as exc:
            raise ElevenMusicVerificationError(
                "ElevenLabs subscription verification could not reach the provider",
                code="VERIFICATION_NETWORK_ERROR",
            ) from exc

        if 400 <= response.status_code < 500:
            code, message = _safe_provider_error(response, api_key)
            raise ElevenMusicRejectedError(
                message,
                code=code,
                status_code=response.status_code,
            )
        if response.status_code >= 500:
            raise ElevenMusicVerificationError(
                "ElevenLabs subscription verification is temporarily unavailable",
                code="VERIFICATION_PROVIDER_ERROR",
                status_code=response.status_code,
            )
        if not 200 <= response.status_code < 300:
            raise ElevenMusicVerificationError(
                "ElevenLabs subscription verification returned an unexpected status",
                code="VERIFICATION_UNEXPECTED_STATUS",
                status_code=response.status_code,
            )

        try:
            payload = response.json()
        except ValueError as exc:
            raise ElevenMusicVerificationError(
                "ElevenLabs subscription verification returned invalid JSON",
                code="VERIFICATION_INVALID_RESPONSE",
                status_code=response.status_code,
            ) from exc
        if not isinstance(payload, Mapping):
            raise ElevenMusicVerificationError(
                "ElevenLabs subscription verification returned an invalid object",
                code="VERIFICATION_INVALID_RESPONSE",
                status_code=response.status_code,
            )

        # Explicit allow-list: never retain or return arbitrary account fields.
        tier = payload.get("tier") if isinstance(payload.get("tier"), str) else None
        status = payload.get("status") if isinstance(payload.get("status"), str) else None
        return ElevenMusicSubscriptionVerification(
            tier=tier,
            status=status,
            verified_at=datetime.now(timezone.utc),
        )

    async def compose(
        self,
        payload: Mapping[str, Any],
        *,
        output_format: str | None = None,
    ) -> ElevenMusicAudioResult:
        """Submit one paid compose request and return the raw response artifacts."""

        _validate_compose_payload(payload)
        requested_output_format = output_format or ELEVEN_MUSIC_OUTPUT_FORMAT
        if requested_output_format not in ELEVEN_MUSIC_COMPATIBLE_OUTPUT_FORMATS:
            raise ValueError("unsupported Eleven Music output format")
        api_key = self._required_api_key()
        try:
            async with self._client(api_key, self._compose_timeout_seconds) as client:
                response = await client.post(
                    "/v1/music",
                    params={"output_format": requested_output_format},
                    json=dict(payload),
                )
        except (httpx.RequestError, TimeoutError, OSError) as exc:
            raise ElevenMusicAmbiguousSubmissionError(
                "Eleven Music request lost transport certainty; do not retry automatically",
                code="AMBIGUOUS_NETWORK_SUBMISSION",
            ) from exc

        if 400 <= response.status_code < 500:
            code, message = _safe_provider_error(response, api_key)
            raise ElevenMusicRejectedError(
                message,
                code=code,
                status_code=response.status_code,
            )
        if response.status_code >= 500:
            raise ElevenMusicAmbiguousSubmissionError(
                "Eleven Music returned a server error after submission; do not retry automatically",
                code="AMBIGUOUS_PROVIDER_SUBMISSION",
                status_code=response.status_code,
            )
        if not 200 <= response.status_code < 300:
            raise ElevenMusicAmbiguousSubmissionError(
                "Eleven Music returned an unexpected submission status; do not retry automatically",
                code="AMBIGUOUS_SUBMISSION_STATUS",
                status_code=response.status_code,
            )

        content_type = response.headers.get("content-type", "").split(";", 1)[0].strip().lower()
        if not response.content:
            raise ElevenMusicInvalidResponseError("Eleven Music returned an empty audio response")
        if len(response.content) > MAX_MUSIC_RESPONSE_BYTES:
            raise ElevenMusicInvalidResponseError(
                "Eleven Music returned audio larger than the local 100 MB safety limit"
            )
        if not (content_type.startswith("audio/") or content_type == "application/octet-stream"):
            raise ElevenMusicInvalidResponseError(
                f"Eleven Music returned a non-audio content type: {content_type or 'missing'}"
            )
        song_id = response.headers.get("song-id")
        return ElevenMusicAudioResult(
            audio_bytes=bytes(response.content),
            song_id=song_id.strip() if song_id and song_id.strip() else None,
            content_type=content_type,
            received_at=datetime.now(timezone.utc),
        )

    def _required_api_key(self) -> str:
        api_key = self.api_key()
        if not api_key:
            raise ElevenMusicCredentialMissingError()
        return api_key

    def _client(self, api_key: str, timeout_seconds: float) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            base_url=self.base_url,
            headers={
                "xi-api-key": api_key,
                "accept": "audio/mpeg, application/json",
                "content-type": "application/json",
                "user-agent": "AI-Music-Director/0.4",
            },
            timeout=httpx.Timeout(timeout_seconds),
            transport=self._transport,
            follow_redirects=False,
            trust_env=False,
        )


def _validate_compose_payload(payload: Mapping[str, Any]) -> None:
    if payload.get("model_id") != ELEVEN_MUSIC_MODEL_ID:
        raise ValueError("Eleven Music adapter only accepts model_id=music_v2")
    if payload.get("sign_with_c2pa") is not True:
        raise ValueError("Eleven Music requests must enable C2PA signing")
    if payload.get("store_for_inpainting") is not False:
        raise ValueError("Eleven Music requests must disable provider-side inpainting storage")
    has_prompt = isinstance(payload.get("prompt"), str) and bool(str(payload["prompt"]).strip())
    has_plan = isinstance(payload.get("composition_plan"), Mapping)
    if has_prompt == has_plan:
        raise ValueError("compose payload must contain exactly one of prompt or composition_plan")


def _safe_provider_error(response: httpx.Response, api_key: str) -> tuple[str, str]:
    """Extract only provider code/message fields and redact the active secret."""

    provider_code: object = None
    provider_message: object = None
    try:
        payload = response.json()
    except ValueError:
        payload = None
    if isinstance(payload, Mapping):
        detail = payload.get("detail")
        if isinstance(detail, Mapping):
            provider_code = detail.get("status") or detail.get("code")
            provider_message = detail.get("message")
        elif isinstance(detail, str):
            provider_message = detail
        provider_code = provider_code or payload.get("code") or payload.get("status")
        provider_message = provider_message or payload.get("message")

    code_text = str(provider_code or f"HTTP_{response.status_code}").upper()
    code_text = re.sub(r"[^A-Z0-9_]+", "_", code_text).strip("_")[:80]
    if not code_text:
        code_text = f"HTTP_{response.status_code}"
    message_text = str(provider_message or "ElevenLabs explicitly rejected the request")
    if api_key:
        message_text = message_text.replace(api_key, "[REDACTED]")
    message_text = " ".join(message_text.split())[:500]
    return f"ELEVEN_{code_text}", message_text


__all__ = [
    "ELEVEN_MUSIC_BASE_URL",
    "ELEVEN_MUSIC_ENVIRONMENT_VARIABLE",
    "ELEVEN_MUSIC_COMPATIBLE_OUTPUT_FORMATS",
    "ELEVEN_MUSIC_KEYCHAIN_SERVICE",
    "ELEVEN_MUSIC_MODEL_ID",
    "ELEVEN_MUSIC_OUTPUT_FORMAT",
    "ElevenMusicAdapter",
    "ElevenMusicAmbiguousSubmissionError",
    "ElevenMusicAudioResult",
    "ElevenMusicCredentialMissingError",
    "ElevenMusicError",
    "ElevenMusicInvalidResponseError",
    "ElevenMusicRejectedError",
    "ElevenMusicSubscriptionVerification",
    "ElevenMusicVerificationError",
]
