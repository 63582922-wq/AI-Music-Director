from __future__ import annotations

import asyncio
import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

import httpx

from .credentials import MacOSKeychainCredentialStore


STABILITY_BASE_URL = "https://api.stability.ai"
STABLE_AUDIO_MODEL_ID = "stable-audio-3"
STABLE_AUDIO_OUTPUT_FORMAT = "wav"
STABLE_AUDIO_WAV_SAFE_DURATION_MS = 360_000
STABLE_AUDIO_LEGACY_COMPILER_VERSION = "stable-audio-intent-v1"
STABLE_AUDIO_COMPILER_VERSION = "stable-audio-intent-v2"
STABILITY_KEYCHAIN_SERVICE = "com.cft.ai-music-director.stability-api-key"
STABILITY_ENVIRONMENT_VARIABLE = "STABILITY_API_KEY"
STABLE_AUDIO_CREDITS_PER_GENERATION = 26
MAX_STABLE_AUDIO_BYTES = 100 * 1024 * 1024


class StableAudioError(RuntimeError):
    def __init__(
        self,
        message: str,
        *,
        code: str,
        status_code: int | None = None,
        ambiguous_submission: bool = False,
        trace_id: str | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.status_code = status_code
        self.ambiguous_submission = ambiguous_submission
        self.trace_id = trace_id


class StableAudioCredentialMissingError(StableAudioError):
    def __init__(self) -> None:
        super().__init__("Stability API credential is not configured", code="CREDENTIAL_MISSING")


class StableAudioRejectedError(StableAudioError):
    pass


class StableAudioVerificationError(StableAudioError):
    pass


class StableAudioAmbiguousSubmissionError(StableAudioError):
    def __init__(self, message: str, *, trace_id: str | None = None) -> None:
        super().__init__(
            message,
            code="AMBIGUOUS_NETWORK_SUBMISSION",
            ambiguous_submission=True,
            trace_id=trace_id,
        )


class StableAudioInvalidResponseError(StableAudioError):
    pass


@dataclass(frozen=True)
class StableAudioBalanceVerification:
    status: str
    verified_at: datetime
    boundary: str = (
        "GET /v1/user/balance succeeded. This proves API-key access and a readable "
        "credit account only; it does not generate audio or reserve 26 credits."
    )


@dataclass(frozen=True)
class StableAudioResult:
    audio_bytes: bytes
    generation_id: str
    content_type: str
    received_at: datetime


CredentialReader = Callable[[], str | None]


class StableAudioAdapter:
    """Official Stable Audio 3.0 asynchronous text-to-audio adapter."""

    def __init__(
        self,
        *,
        credential_store: MacOSKeychainCredentialStore | None = None,
        credential_reader: CredentialReader | None = None,
        base_url: str | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        verification_timeout_seconds: float = 15.0,
        request_timeout_seconds: float = 60.0,
        result_timeout_seconds: float = 900.0,
        poll_interval_seconds: float = 10.0,
    ) -> None:
        self._credential_store = credential_store or MacOSKeychainCredentialStore(
            service=STABILITY_KEYCHAIN_SERVICE
        )
        self._credential_reader = credential_reader
        self.base_url = (base_url or STABILITY_BASE_URL).rstrip("/")
        self._transport = transport
        self._verification_timeout_seconds = verification_timeout_seconds
        self._request_timeout_seconds = request_timeout_seconds
        self._result_timeout_seconds = result_timeout_seconds
        self._poll_interval_seconds = poll_interval_seconds

    @property
    def credential_store(self) -> MacOSKeychainCredentialStore:
        return self._credential_store

    def api_key(self) -> str | None:
        secret = (
            self._credential_reader()
            if self._credential_reader is not None
            else self._credential_store.get() or os.environ.get(STABILITY_ENVIRONMENT_VARIABLE)
        )
        return secret.strip() if secret and secret.strip() else None

    def credentials_available(self) -> bool:
        return bool(self.api_key())

    async def verify_balance(self) -> StableAudioBalanceVerification:
        api_key = self._required_api_key()
        try:
            async with self._client(api_key, self._verification_timeout_seconds) as client:
                response = await client.get("/v1/user/balance")
        except (httpx.RequestError, TimeoutError, OSError) as exc:
            raise StableAudioVerificationError(
                "Stability balance verification could not reach the provider",
                code="VERIFICATION_NETWORK_ERROR",
            ) from exc
        if 400 <= response.status_code < 500:
            code, message = _safe_stability_error(response, api_key, "VERIFICATION_REJECTED")
            raise StableAudioRejectedError(message, code=code, status_code=response.status_code)
        if not 200 <= response.status_code < 300:
            raise StableAudioVerificationError(
                "Stability balance verification is temporarily unavailable",
                code="VERIFICATION_PROVIDER_ERROR",
                status_code=response.status_code,
            )
        try:
            payload = response.json()
        except ValueError as exc:
            raise StableAudioVerificationError(
                "Stability balance verification returned invalid JSON",
                code="VERIFICATION_INVALID_RESPONSE",
            ) from exc
        if not isinstance(payload, Mapping) or not isinstance(payload.get("credits"), (int, float)):
            raise StableAudioVerificationError(
                "Stability balance verification returned an invalid object",
                code="VERIFICATION_INVALID_RESPONSE",
            )
        return StableAudioBalanceVerification(
            status="credit_balance_accessible",
            verified_at=datetime.now(timezone.utc),
        )

    async def compose(self, payload: Mapping[str, Any]) -> StableAudioResult:
        api_key = self._required_api_key()
        data = {key: str(value) for key, value in payload.items()}
        try:
            async with self._client(api_key, self._request_timeout_seconds, audio=True) as client:
                response = await client.post(
                    "/v2beta/audio/stable-audio/text-to-audio",
                    files={"none": (None, "")},
                    data=data,
                )
        except (httpx.RequestError, TimeoutError, OSError) as exc:
            raise StableAudioAmbiguousSubmissionError(
                "Stable Audio submission may have reached the provider; it was not retried"
            ) from exc
        if 400 <= response.status_code < 500:
            code, message = _safe_stability_error(response, api_key, "STABLE_AUDIO_REJECTED")
            raise StableAudioRejectedError(message, code=code, status_code=response.status_code)
        if response.status_code >= 500:
            raise StableAudioAmbiguousSubmissionError(
                "Stable Audio returned a server error after generation submission"
            )
        if response.status_code != 202:
            raise StableAudioAmbiguousSubmissionError(
                "Stable Audio returned an unexpected submission status"
            )
        try:
            submitted = response.json()
        except ValueError as exc:
            raise StableAudioAmbiguousSubmissionError(
                "Stable Audio accepted the request without a readable generation ID"
            ) from exc
        generation_id = str(submitted.get("id") or "") if isinstance(submitted, Mapping) else ""
        if not generation_id:
            raise StableAudioAmbiguousSubmissionError(
                "Stable Audio accepted the request without a recoverable generation ID"
            )
        requested_output_format = str(
            payload.get("output_format") or STABLE_AUDIO_OUTPUT_FORMAT
        ).strip().lower()
        audio, content_type = await self._wait_for_result(
            api_key,
            generation_id,
            requested_output_format=requested_output_format,
        )
        return StableAudioResult(
            audio_bytes=audio,
            generation_id=generation_id,
            content_type=content_type,
            received_at=datetime.now(timezone.utc),
        )

    async def _wait_for_result(
        self,
        api_key: str,
        generation_id: str,
        *,
        requested_output_format: str,
    ) -> tuple[bytes, str]:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self._result_timeout_seconds
        while loop.time() < deadline:
            try:
                async with self._client(api_key, self._request_timeout_seconds, audio=True) as client:
                    response = await client.get(f"/v2beta/audio/results/{generation_id}")
            except (httpx.RequestError, TimeoutError, OSError) as exc:
                raise StableAudioAmbiguousSubmissionError(
                    "Stable Audio generation exists but its result could not be read",
                    trace_id=generation_id,
                ) from exc
            if response.status_code == 202:
                await asyncio.sleep(self._poll_interval_seconds)
                continue
            if response.status_code == 200:
                audio = response.content
                if not audio or len(audio) > MAX_STABLE_AUDIO_BYTES:
                    raise StableAudioInvalidResponseError(
                        "Stable Audio returned an empty or oversized result",
                        code="INVALID_AUDIO_RESPONSE",
                        trace_id=generation_id,
                    )
                fallback_content_type = (
                    "audio/wav"
                    if requested_output_format == "wav"
                    else "audio/mpeg"
                )
                return audio, response.headers.get(
                    "content-type", fallback_content_type
                )
            if 400 <= response.status_code < 500:
                code, message = _safe_stability_error(response, api_key, "STABLE_AUDIO_RESULT_REJECTED")
                raise StableAudioError(
                    message,
                    code=code,
                    status_code=response.status_code,
                    trace_id=generation_id,
                )
            raise StableAudioAmbiguousSubmissionError(
                "Stable Audio generation exists but the result endpoint is unavailable",
                trace_id=generation_id,
            )
        raise StableAudioAmbiguousSubmissionError(
            "Stable Audio generation did not finish within the local polling window",
            trace_id=generation_id,
        )

    def _required_api_key(self) -> str:
        api_key = self.api_key()
        if not api_key:
            raise StableAudioCredentialMissingError()
        return api_key

    def _client(self, api_key: str, timeout: float, *, audio: bool = False) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            base_url=self.base_url,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Accept": "audio/*" if audio else "application/json",
                "Stability-Client-ID": "ai-music-director",
            },
            transport=self._transport,
            timeout=timeout,
            follow_redirects=True,
        )


def _safe_stability_error(
    response: httpx.Response,
    api_key: str,
    fallback_code: str,
) -> tuple[str, str]:
    code = fallback_code
    message = "Stability rejected the request"
    try:
        payload = response.json()
    except ValueError:
        payload = None
    if isinstance(payload, Mapping):
        if isinstance(payload.get("name"), str):
            code = payload["name"][:120]
        if isinstance(payload.get("message"), str):
            message = payload["message"][:500]
        elif isinstance(payload.get("errors"), list):
            message = "; ".join(str(item) for item in payload["errors"][:4])[:500]
    return code, message.replace(api_key, "[redacted]")


__all__ = [
    "STABILITY_BASE_URL",
    "STABILITY_KEYCHAIN_SERVICE",
    "STABLE_AUDIO_COMPILER_VERSION",
    "STABLE_AUDIO_LEGACY_COMPILER_VERSION",
    "STABLE_AUDIO_CREDITS_PER_GENERATION",
    "STABLE_AUDIO_MODEL_ID",
    "STABLE_AUDIO_OUTPUT_FORMAT",
    "STABLE_AUDIO_WAV_SAFE_DURATION_MS",
    "StableAudioAdapter",
    "StableAudioAmbiguousSubmissionError",
    "StableAudioCredentialMissingError",
    "StableAudioError",
    "StableAudioInvalidResponseError",
    "StableAudioRejectedError",
    "StableAudioVerificationError",
]
