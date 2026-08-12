from __future__ import annotations

import ipaddress
import os
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any
from urllib.parse import urlsplit

import httpx

from .credentials import MacOSKeychainCredentialStore
from .minimax_generation import (
    MINIMAX_COMPATIBLE_MODEL_IDS,
    MINIMAX_OUTPUT_FORMAT,
)


MINIMAX_MUSIC_BASE_URL = "https://api.minimaxi.com"
MINIMAX_MUSIC_ENDPOINT = "/v1/music_generation"
MINIMAX_MUSIC_KEYCHAIN_SERVICE = (
    "com.cft.ai-music-director.minimax-token-plan-subscription-key"
)
MINIMAX_MUSIC_ENVIRONMENT_VARIABLE = "MINIMAX_TOKEN_PLAN_API_KEY"
MINIMAX_TOKEN_PLAN_REMAINS_URL = "https://www.minimaxi.com/v1/token_plan/remains"
MAX_MUSIC_RESPONSE_BYTES = 100 * 1024 * 1024


class MiniMaxMusicError(RuntimeError):
    """Base error with a stable, credential-safe service classification."""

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


class MiniMaxMusicCredentialMissingError(MiniMaxMusicError):
    def __init__(self) -> None:
        super().__init__(
            "MiniMax Token Plan Subscription Key is not configured",
            code="CREDENTIAL_MISSING",
        )


class MiniMaxMusicRejectedError(MiniMaxMusicError):
    def __init__(
        self,
        message: str,
        *,
        code: str,
        status_code: int | None = None,
        trace_id: str | None = None,
    ) -> None:
        super().__init__(
            message,
            code=code,
            status_code=status_code,
            ambiguous_submission=False,
            trace_id=trace_id,
        )


class MiniMaxMusicAmbiguousSubmissionError(MiniMaxMusicError):
    """The paid/quota request may have landed; callers must never auto-retry."""

    def __init__(self, message: str, *, code: str, status_code: int | None = None) -> None:
        super().__init__(
            message,
            code=code,
            status_code=status_code,
            ambiguous_submission=True,
        )


class MiniMaxMusicVerificationError(MiniMaxMusicError):
    """A read-only Subscription Key check failed before music submission."""

    def __init__(self, message: str, *, code: str, status_code: int | None = None) -> None:
        super().__init__(message, code=code, status_code=status_code)


class MiniMaxMusicInvalidResponseError(MiniMaxMusicError):
    def __init__(
        self,
        message: str,
        *,
        code: str = "INVALID_MUSIC_RESPONSE",
        trace_id: str | None = None,
    ) -> None:
        super().__init__(message, code=code, trace_id=trace_id)


class MiniMaxMusicAssetDownloadError(MiniMaxMusicInvalidResponseError):
    """Generation returned a result URL but the expiring asset was not acquired."""

    def __init__(self, message: str, *, code: str, trace_id: str | None = None) -> None:
        super().__init__(message, code=code, trace_id=trace_id)


@dataclass(frozen=True)
class MiniMaxMusicAudioResult:
    audio_bytes: bytes
    trace_id: str | None
    provider_duration_ms: int | None
    content_type: str
    received_at: datetime
    source_url_downloaded: bool = True


@dataclass(frozen=True)
class MiniMaxTokenPlanVerification:
    verified_at: datetime
    boundary: str = (
        "GET /v1/token_plan/remains accepted the Subscription Key. The response "
        "body was deliberately not retained; Music entitlement, remaining usable "
        "generation allowance, points fallback, output quality, and licensing were "
        "not exercised or proven."
    )


CredentialReader = Callable[[], str | None]


class MiniMaxMusicAdapter:
    """Token Plan adapter for MiniMax Music 3.0/2.6.

    `compose` sends exactly one generation POST and never retries it. The URL
    returned by that synchronous response is downloaded immediately because
    provider asset URLs expire. The bearer credential is deliberately excluded
    from the asset-download client so it cannot leak to a storage host.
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
        download_timeout_seconds: float = 300.0,
    ) -> None:
        self._credential_store = credential_store or MacOSKeychainCredentialStore(
            service=MINIMAX_MUSIC_KEYCHAIN_SERVICE
        )
        self._credential_reader = credential_reader
        self.base_url = (base_url or MINIMAX_MUSIC_BASE_URL).rstrip("/")
        self._transport = transport
        self._verification_timeout_seconds = verification_timeout_seconds
        self._compose_timeout_seconds = compose_timeout_seconds
        self._download_timeout_seconds = download_timeout_seconds

    def api_key(self) -> str | None:
        if self._credential_reader is not None:
            secret = self._credential_reader()
        else:
            secret = self._credential_store.get()
            if not secret:
                secret = os.environ.get(MINIMAX_MUSIC_ENVIRONMENT_VARIABLE)
        if not secret:
            return None
        normalized = secret.strip()
        return normalized or None

    def credentials_available(self) -> bool:
        return bool(self.api_key())

    @property
    def credential_store(self) -> MacOSKeychainCredentialStore:
        return self._credential_store

    async def verify_token_plan(self) -> MiniMaxTokenPlanVerification:
        """Perform one read-only key check without retaining account data."""

        api_key = self._required_api_key()
        try:
            async with httpx.AsyncClient(
                headers={
                    "authorization": f"Bearer {api_key}",
                    "accept": "application/json",
                    "user-agent": "AI-Music-Director/0.6",
                },
                timeout=httpx.Timeout(self._verification_timeout_seconds),
                transport=self._transport,
                follow_redirects=False,
                # Provider calls must not inherit a desktop proxy that can
                # break TLS or leak credential-bearing traffic to an
                # unreviewed intermediary.
                trust_env=False,
            ) as client:
                response = await client.get(MINIMAX_TOKEN_PLAN_REMAINS_URL)
        except (httpx.RequestError, TimeoutError, OSError) as exc:
            raise MiniMaxMusicVerificationError(
                "MiniMax Token Plan verification could not reach the provider",
                code="VERIFICATION_NETWORK_ERROR",
            ) from exc
        if 400 <= response.status_code < 500:
            code, message, trace_id = _safe_provider_error(response, api_key)
            raise MiniMaxMusicRejectedError(
                message,
                code=code,
                status_code=response.status_code,
                trace_id=trace_id,
            )
        if response.status_code >= 500:
            raise MiniMaxMusicVerificationError(
                "MiniMax Token Plan verification is temporarily unavailable",
                code="VERIFICATION_PROVIDER_ERROR",
                status_code=response.status_code,
            )
        if not 200 <= response.status_code < 300:
            raise MiniMaxMusicVerificationError(
                "MiniMax Token Plan verification returned an unexpected status",
                code="VERIFICATION_UNEXPECTED_STATUS",
                status_code=response.status_code,
            )

        try:
            body = response.json()
        except ValueError as exc:
            raise MiniMaxMusicVerificationError(
                "MiniMax Token Plan verification returned invalid JSON",
                code="VERIFICATION_INVALID_RESPONSE",
                status_code=response.status_code,
            ) from exc
        if not isinstance(body, Mapping):
            raise MiniMaxMusicVerificationError(
                "MiniMax Token Plan verification returned an invalid object",
                code="VERIFICATION_INVALID_RESPONSE",
                status_code=response.status_code,
            )
        base_resp = body.get("base_resp")
        if isinstance(base_resp, Mapping):
            provider_status = base_resp.get("status_code")
            if provider_status not in {None, 0, "0"}:
                code, message, trace_id = _safe_provider_error(response, api_key)
                raise MiniMaxMusicRejectedError(
                    message,
                    code=code,
                    status_code=response.status_code,
                    trace_id=trace_id,
                )
        return MiniMaxTokenPlanVerification(verified_at=datetime.now(timezone.utc))

    async def compose(self, payload: Mapping[str, Any]) -> MiniMaxMusicAudioResult:
        _validate_compose_payload(payload)
        api_key = self._required_api_key()
        try:
            async with self._submission_client(api_key) as client:
                response = await client.post(MINIMAX_MUSIC_ENDPOINT, json=dict(payload))
        except (httpx.RequestError, TimeoutError, OSError) as exc:
            raise MiniMaxMusicAmbiguousSubmissionError(
                "MiniMax Music request lost transport certainty; do not retry automatically",
                code="AMBIGUOUS_NETWORK_SUBMISSION",
            ) from exc

        if 400 <= response.status_code < 500:
            code, message, trace_id = _safe_provider_error(response, api_key)
            raise MiniMaxMusicRejectedError(
                message,
                code=code,
                status_code=response.status_code,
                trace_id=trace_id,
            )
        if response.status_code >= 500:
            raise MiniMaxMusicAmbiguousSubmissionError(
                "MiniMax Music returned a server error after submission; do not retry automatically",
                code="AMBIGUOUS_PROVIDER_SUBMISSION",
                status_code=response.status_code,
            )
        if not 200 <= response.status_code < 300:
            raise MiniMaxMusicAmbiguousSubmissionError(
                "MiniMax Music returned an unexpected submission status; do not retry automatically",
                code="AMBIGUOUS_SUBMISSION_STATUS",
                status_code=response.status_code,
            )

        try:
            body = response.json()
        except ValueError as exc:
            raise MiniMaxMusicInvalidResponseError(
                "MiniMax Music returned invalid JSON after submission"
            ) from exc
        if not isinstance(body, Mapping):
            raise MiniMaxMusicInvalidResponseError(
                "MiniMax Music returned an invalid response object after submission"
            )

        trace_id = _normalized_identifier(body.get("trace_id"))
        base_resp = body.get("base_resp")
        if isinstance(base_resp, Mapping):
            provider_status = base_resp.get("status_code")
            if provider_status not in {None, 0, "0"}:
                code, message, response_trace = _safe_provider_error(response, api_key)
                raise MiniMaxMusicRejectedError(
                    message,
                    code=code,
                    status_code=response.status_code,
                    trace_id=trace_id or response_trace,
                )

        data = body.get("data")
        audio_value = data.get("audio") if isinstance(data, Mapping) else None
        data_status = data.get("status") if isinstance(data, Mapping) else None
        if data_status in {1, "1"}:
            raise MiniMaxMusicInvalidResponseError(
                "MiniMax Music reported that composition is still in progress; "
                "the submitted job is terminal locally and must not be auto-retried",
                code="PROVIDER_AUDIO_NOT_READY",
                trace_id=trace_id,
            )
        if not isinstance(audio_value, str) or not audio_value.strip():
            raise MiniMaxMusicInvalidResponseError(
                "MiniMax Music did not return an audio URL",
                trace_id=trace_id,
            )
        audio_url = audio_value.strip()
        _validate_asset_url(audio_url)
        extra_info = body.get("extra_info")
        provider_duration_ms = (
            _positive_int(extra_info.get("music_duration"))
            if isinstance(extra_info, Mapping)
            else None
        )
        audio_bytes, content_type = await self._download_asset(audio_url, trace_id=trace_id)
        return MiniMaxMusicAudioResult(
            audio_bytes=audio_bytes,
            trace_id=trace_id,
            provider_duration_ms=provider_duration_ms,
            content_type=content_type,
            received_at=datetime.now(timezone.utc),
        )

    async def _download_asset(
        self,
        audio_url: str,
        *,
        trace_id: str | None,
    ) -> tuple[bytes, str]:
        try:
            async with self._download_client() as client:
                async with client.stream("GET", audio_url) as response:
                    if not 200 <= response.status_code < 300:
                        raise MiniMaxMusicAssetDownloadError(
                            "MiniMax Music asset URL could not be downloaded",
                            code="ASSET_DOWNLOAD_HTTP_ERROR",
                            trace_id=trace_id,
                        )
                    content_type = (
                        response.headers.get("content-type", "")
                        .split(";", 1)[0]
                        .strip()
                        .lower()
                    )
                    if not (
                        content_type.startswith("audio/")
                        or content_type == "application/octet-stream"
                    ):
                        raise MiniMaxMusicAssetDownloadError(
                            "MiniMax Music asset URL returned a non-audio content type",
                            code="ASSET_DOWNLOAD_NOT_AUDIO",
                            trace_id=trace_id,
                        )
                    chunks: list[bytes] = []
                    size = 0
                    async for chunk in response.aiter_bytes():
                        size += len(chunk)
                        if size > MAX_MUSIC_RESPONSE_BYTES:
                            raise MiniMaxMusicAssetDownloadError(
                                "MiniMax Music audio exceeds the local 100 MB safety limit",
                                code="ASSET_DOWNLOAD_TOO_LARGE",
                                trace_id=trace_id,
                            )
                        chunks.append(chunk)
        except MiniMaxMusicAssetDownloadError:
            raise
        except (httpx.RequestError, TimeoutError, OSError) as exc:
            raise MiniMaxMusicAssetDownloadError(
                "MiniMax Music returned an asset URL, but local download failed; "
                "do not submit another generation automatically",
                code="ASSET_DOWNLOAD_NETWORK_ERROR",
                trace_id=trace_id,
            ) from exc
        audio_bytes = b"".join(chunks)
        if not audio_bytes:
            raise MiniMaxMusicAssetDownloadError(
                "MiniMax Music asset URL returned an empty response",
                code="ASSET_DOWNLOAD_EMPTY",
                trace_id=trace_id,
            )
        return audio_bytes, content_type

    def _required_api_key(self) -> str:
        api_key = self.api_key()
        if not api_key:
            raise MiniMaxMusicCredentialMissingError()
        return api_key

    def _submission_client(self, api_key: str) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            base_url=self.base_url,
            headers={
                "authorization": f"Bearer {api_key}",
                "accept": "application/json",
                "content-type": "application/json",
                "user-agent": "AI-Music-Director/0.6",
            },
            timeout=httpx.Timeout(self._compose_timeout_seconds),
            transport=self._transport,
            follow_redirects=False,
            trust_env=False,
        )

    def _download_client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            headers={
                "accept": "audio/mpeg, application/octet-stream",
                "user-agent": "AI-Music-Director/0.6",
            },
            timeout=httpx.Timeout(self._download_timeout_seconds),
            transport=self._transport,
            follow_redirects=False,
            trust_env=False,
        )


def _validate_compose_payload(payload: Mapping[str, Any]) -> None:
    if payload.get("model") not in MINIMAX_COMPATIBLE_MODEL_IDS:
        raise ValueError("MiniMax Music adapter accepts music-3.0 or music-2.6")
    prompt = payload.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 2_000:
        raise ValueError("MiniMax Music prompt must contain 1 to 2000 characters")
    if payload.get("stream") is not False:
        raise ValueError("MiniMax Music adapter requires a synchronous response")
    if payload.get("output_format") != "url":
        raise ValueError("MiniMax Music adapter requires output_format=url")
    if payload.get("lyrics_optimizer") is not False:
        raise ValueError("MiniMax Music adapter disables provider-side lyric rewriting")
    if payload.get("aigc_watermark") is not False:
        raise ValueError("MiniMax Music adapter requires an explicit watermark setting")
    audio_setting = payload.get("audio_setting")
    if not isinstance(audio_setting, Mapping) or dict(audio_setting) != {
        "sample_rate": 44_100,
        "bitrate": 256_000,
        "format": "mp3",
    }:
        raise ValueError(f"MiniMax Music adapter requires {MINIMAX_OUTPUT_FORMAT}")
    instrumental = payload.get("is_instrumental") is True
    lyrics = payload.get("lyrics")
    has_lyrics = isinstance(lyrics, str) and bool(lyrics.strip())
    if instrumental == has_lyrics:
        raise ValueError("MiniMax Music request must select lyrics or instrumental mode")
    if has_lyrics and len(lyrics) > 3_500:
        raise ValueError("MiniMax Music lyrics exceed 3500 characters")


def _validate_asset_url(value: str) -> None:
    if any(ord(character) < 32 for character in value):
        raise MiniMaxMusicInvalidResponseError(
            "MiniMax Music returned an unsafe audio URL",
            code="UNSAFE_ASSET_URL",
        )
    parsed = urlsplit(value)
    if parsed.scheme.lower() != "https" or not parsed.hostname:
        raise MiniMaxMusicInvalidResponseError(
            "MiniMax Music returned an unsafe audio URL",
            code="UNSAFE_ASSET_URL",
        )
    try:
        port = parsed.port
    except ValueError as exc:
        raise MiniMaxMusicInvalidResponseError(
            "MiniMax Music returned an unsafe audio URL",
            code="UNSAFE_ASSET_URL",
        ) from exc
    if parsed.username or parsed.password or port not in {None, 443}:
        raise MiniMaxMusicInvalidResponseError(
            "MiniMax Music returned an unsafe audio URL",
            code="UNSAFE_ASSET_URL",
        )
    host = parsed.hostname.casefold().rstrip(".")
    if host in {"localhost", "localhost.localdomain"} or host.endswith(
        (".local", ".internal", ".localhost")
    ):
        raise MiniMaxMusicInvalidResponseError(
            "MiniMax Music returned an unsafe audio URL",
            code="UNSAFE_ASSET_URL",
        )
    try:
        address = ipaddress.ip_address(host.strip("[]"))
    except ValueError:
        return
    if not address.is_global:
        raise MiniMaxMusicInvalidResponseError(
            "MiniMax Music returned an unsafe audio URL",
            code="UNSAFE_ASSET_URL",
        )


def _safe_provider_error(
    response: httpx.Response,
    api_key: str,
) -> tuple[str, str, str | None]:
    provider_code: object = None
    provider_message: object = None
    trace_id: str | None = None
    try:
        payload = response.json()
    except ValueError:
        payload = None
    if isinstance(payload, Mapping):
        trace_id = _normalized_identifier(payload.get("trace_id"))
        base_resp = payload.get("base_resp")
        if isinstance(base_resp, Mapping):
            provider_code = base_resp.get("status_code")
            provider_message = base_resp.get("status_msg")
        provider_code = provider_code or payload.get("code") or payload.get("status_code")
        provider_message = provider_message or payload.get("message")

    code_text = str(provider_code or f"HTTP_{response.status_code}").upper()
    code_text = re.sub(r"[^A-Z0-9_]+", "_", code_text).strip("_")[:80]
    if not code_text:
        code_text = f"HTTP_{response.status_code}"
    message = str(provider_message or "MiniMax explicitly rejected the request")
    if api_key:
        message = message.replace(api_key, "[REDACTED]")
    return f"MINIMAX_{code_text}", " ".join(message.split())[:500], trace_id


def _normalized_identifier(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    normalized = value.strip()
    return normalized[:240] if normalized else None


def _positive_int(value: object) -> int | None:
    if isinstance(value, bool):
        return None
    try:
        parsed = int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError, OverflowError):
        return None
    return parsed if 0 < parsed <= 3_600_000 else None


__all__ = [
    "MINIMAX_MUSIC_BASE_URL",
    "MINIMAX_MUSIC_ENDPOINT",
    "MINIMAX_MUSIC_ENVIRONMENT_VARIABLE",
    "MINIMAX_MUSIC_KEYCHAIN_SERVICE",
    "MINIMAX_TOKEN_PLAN_REMAINS_URL",
    "MiniMaxMusicAdapter",
    "MiniMaxMusicAmbiguousSubmissionError",
    "MiniMaxMusicAssetDownloadError",
    "MiniMaxMusicAudioResult",
    "MiniMaxMusicCredentialMissingError",
    "MiniMaxMusicError",
    "MiniMaxMusicInvalidResponseError",
    "MiniMaxMusicRejectedError",
    "MiniMaxMusicVerificationError",
    "MiniMaxTokenPlanVerification",
]
