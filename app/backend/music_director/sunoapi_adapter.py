from __future__ import annotations

import asyncio
import hashlib
import ipaddress
import inspect
import json
import math
import os
import socket
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Awaitable
from urllib.parse import urljoin, urlsplit, urlunsplit

import httpx

from .credentials import MacOSKeychainCredentialStore


# SunoAPI.org is an independent third-party service.  It is deliberately not
# named ``suno`` in persistence or user-visible provider evidence, because this
# integration is not an official Suno API.
SUNOAPI_BASE_URL = "https://api.sunoapi.org"
SUNOAPI_GENERATE_ENDPOINT = "/api/v1/generate"
SUNOAPI_RECORD_ENDPOINT = "/api/v1/generate/record-info"
SUNOAPI_CREDIT_ENDPOINT = "/api/v1/generate/credit"
SUNOAPI_TIMESTAMPED_LYRICS_ENDPOINT = "/api/v1/generate/get-timestamped-lyrics"
SUNOAPI_KEYCHAIN_SERVICE = "com.cft.ai-music-director.sunoapi-org-api-key"
SUNOAPI_ENVIRONMENT_VARIABLE = "SUNOAPI_ORG_API_KEY"
SUNOAPI_OUTPUT_FORMAT = "mp3"
SUNOAPI_LEGACY_COMPILER_VERSION = "sunoapi-org-intent-v1"
SUNOAPI_COMPILER_VERSION = "sunoapi-org-intent-v2"
SUNOAPI_MODEL_IDS = frozenset(
    {"V4", "V4_5", "V4_5PLUS", "V4_5ALL", "V5", "V5_5"}
)
# New ordinary projections use the newest model documented by SunoAPI.org.
# Older model identifiers stay accepted here because an already-authorized,
# frozen Job must remain executable and recoverable without being rewritten.
SUNOAPI_DEFAULT_MODEL_ID = "V5_5"

# The provider schema marks callBackUrl required even though it documents
# record-info polling as an alternative.  A local desktop app has no safe,
# public callback receiver.  This sentinel stays on the same authenticated
# provider origin; callback delivery is never treated as evidence and polling
# is the only completion truth.  Arbitrary callback hosts are rejected locally.
SUNOAPI_POLLING_CALLBACK_URL = (
    "https://api.sunoapi.org/api/v1/generate/record-info"
)

MAX_SUNOAPI_AUDIO_BYTES = 100 * 1024 * 1024
_PENDING_STATUSES = frozenset({"PENDING", "TEXT_SUCCESS", "FIRST_SUCCESS"})
_FAILED_STATUSES = frozenset(
    {
        "CREATE_TASK_FAILED",
        "GENERATE_AUDIO_FAILED",
        "SENSITIVE_WORD_ERROR",
    }
)
_TRANSIENT_PROVIDER_CODES = frozenset({405, 430, 455, 500})


class SunoApiError(RuntimeError):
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


class SunoApiCredentialMissingError(SunoApiError):
    def __init__(self) -> None:
        super().__init__(
            "SunoAPI.org API credential is not configured",
            code="CREDENTIAL_MISSING",
        )


class SunoApiPayloadError(SunoApiError):
    """The local payload is invalid and no provider request was attempted."""


class SunoApiVerificationError(SunoApiError):
    pass


class SunoApiRejectedError(SunoApiError):
    pass


class SunoApiProviderTerminalError(SunoApiRejectedError):
    """The known provider task reached a documented, definitive failure state."""

    def __init__(
        self,
        message: str,
        *,
        provider_status: str,
        code: str,
        task_id: str,
    ) -> None:
        super().__init__(message, code=code, trace_id=task_id)
        self.provider_status = provider_status


class SunoApiAmbiguousSubmissionError(SunoApiError):
    def __init__(
        self,
        message: str,
        *,
        code: str = "AMBIGUOUS_NETWORK_SUBMISSION",
        status_code: int | None = None,
        trace_id: str | None = None,
    ) -> None:
        super().__init__(
            message,
            code=code,
            status_code=status_code,
            ambiguous_submission=True,
            trace_id=trace_id,
        )


class SunoApiInvalidResponseError(SunoApiError):
    pass


class SunoApiAssetDownloadError(SunoApiInvalidResponseError):
    def __init__(
        self,
        message: str,
        *,
        code: str,
        status_code: int | None = None,
        trace_id: str | None = None,
        retry_after_seconds: float | None = None,
    ) -> None:
        super().__init__(
            message,
            code=code,
            status_code=status_code,
            trace_id=trace_id,
        )
        self.retry_after_seconds = retry_after_seconds


class SunoApiLyricsEvidenceError(SunoApiError):
    """A read-only lyrics-evidence query failed; no music was submitted."""


@dataclass(frozen=True)
class SunoApiCreditVerification:
    available_credits: int
    verified_at: datetime
    status: str = "credit_endpoint_accessible"
    boundary: str = (
        "GET /api/v1/generate/credit succeeded and returned the recorded credit "
        "balance. This is a read-only account observation; it does not submit "
        "music, reserve credits, prove a future charge, or establish output quality."
    )


@dataclass(frozen=True)
class SunoApiTrackAudio:
    audio_bytes: bytes
    song_id: str
    provider_duration_ms: int | None
    content_type: str
    source_url: str
    provider_prompt: str | None = None
    provider_tags: str | None = None


@dataclass(frozen=True)
class SunoApiRecordedTrack:
    song_id: str
    provider_prompt: str | None
    provider_tags: str | None


@dataclass(frozen=True)
class SunoApiTimestampedLyricSegment:
    text: str
    start_seconds: float
    end_seconds: float
    alignment_succeeded: bool


@dataclass(frozen=True)
class SunoApiTimestampedLyrics:
    task_id: str
    audio_id: str
    segments: tuple[SunoApiTimestampedLyricSegment, ...]
    provider_alignment_value: float | None
    response_sha256: str
    received_at: datetime
    boundary: str = (
        "SunoAPI.org returned timestamped lyric alignment for an existing task and "
        "audio ID. This read-only evidence does not prove pronunciation, pitch, "
        "emotion, voice identity, musical quality, or creator acceptance."
    )


class SunoApiRecoveryRequiredError(SunoApiAmbiguousSubmissionError):
    """A paid task exists but the complete two-file local result is unresolved."""

    def __init__(
        self,
        message: str,
        *,
        code: str,
        task_id: str,
        partial_tracks: tuple[SunoApiTrackAudio, ...] = (),
    ) -> None:
        super().__init__(message, code=code, trace_id=task_id)
        self.partial_tracks = partial_tracks


@dataclass(frozen=True)
class SunoApiGenerationResult:
    task_id: str
    tracks: tuple[SunoApiTrackAudio, SunoApiTrackAudio]
    provider_status: str
    received_at: datetime
    callback_delivery_used: bool = False
    retention_boundary: str = (
        "SunoAPI.org documentation says generated files are retained for 15 days; "
        "both paid outputs were downloaded immediately and must remain separate takes."
    )


CredentialReader = Callable[[], str | None]
TaskObserver = Callable[[str], Awaitable[None] | None]
HostResolver = Callable[[str], tuple[str, ...]]


class SunoApiAdapter:
    """Third-party SunoAPI.org generation adapter with polling-only completion.

    A generation submission is sent once.  Safe GET polling and asset downloads
    may be retried, but the paid POST is never retried after transport ambiguity.
    The provider promises exactly two songs for one request, so the adapter will
    not silently select a preferred result or discard the second paid output.
    """

    def __init__(
        self,
        *,
        credential_store: MacOSKeychainCredentialStore | None = None,
        credential_reader: CredentialReader | None = None,
        base_url: str | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        verification_timeout_seconds: float = 15.0,
        submission_timeout_seconds: float = 60.0,
        result_timeout_seconds: float = 900.0,
        download_timeout_seconds: float = 300.0,
        poll_interval_seconds: float = 5.0,
        max_poll_read_failures: int = 3,
        max_asset_download_attempts: int = 30,
        asset_ready_timeout_seconds: float = 300.0,
        host_resolver: HostResolver | None = None,
    ) -> None:
        self._credential_store = credential_store or MacOSKeychainCredentialStore(
            service=SUNOAPI_KEYCHAIN_SERVICE
        )
        self._credential_reader = credential_reader
        self.base_url = (base_url or SUNOAPI_BASE_URL).rstrip("/")
        self._transport = transport
        self._verification_timeout_seconds = verification_timeout_seconds
        self._submission_timeout_seconds = submission_timeout_seconds
        self._result_timeout_seconds = result_timeout_seconds
        self._download_timeout_seconds = download_timeout_seconds
        self._poll_interval_seconds = poll_interval_seconds
        self._max_poll_read_failures = max(1, max_poll_read_failures)
        self._max_asset_download_attempts = max(1, max_asset_download_attempts)
        self._asset_ready_timeout_seconds = max(1.0, asset_ready_timeout_seconds)
        self._host_resolver = host_resolver or _resolve_host_addresses

    @property
    def credential_store(self) -> MacOSKeychainCredentialStore:
        return self._credential_store

    def api_key(self) -> str | None:
        secret = (
            self._credential_reader()
            if self._credential_reader is not None
            else self._credential_store.get()
            or os.environ.get(SUNOAPI_ENVIRONMENT_VARIABLE)
        )
        return secret.strip() if secret and secret.strip() else None

    def credentials_available(self) -> bool:
        return bool(self.api_key())

    async def verify_credits(self) -> SunoApiCreditVerification:
        api_key = self._required_api_key()
        try:
            async with self._provider_client(
                api_key, self._verification_timeout_seconds
            ) as client:
                response = await client.get(SUNOAPI_CREDIT_ENDPOINT)
        except (httpx.RequestError, TimeoutError, OSError) as exc:
            raise SunoApiVerificationError(
                "SunoAPI.org credit verification could not reach the provider",
                code="VERIFICATION_NETWORK_ERROR",
            ) from exc
        payload = self._verified_provider_envelope(
            response,
            api_key=api_key,
            verification=True,
        )
        raw_credits = payload.get("data")
        if isinstance(raw_credits, bool):
            credits = None
        elif isinstance(raw_credits, int) and raw_credits >= 0:
            credits = raw_credits
        elif (
            isinstance(raw_credits, float)
            and math.isfinite(raw_credits)
            and raw_credits >= 0
            and raw_credits.is_integer()
        ):
            # The public schema says integer, while the live endpoint can emit
            # whole-credit balances as JSON floats (for example 1000.0).
            credits = int(raw_credits)
        else:
            credits = None
        if credits is None:
            raise SunoApiVerificationError(
                "SunoAPI.org credit verification returned an invalid balance",
                code="VERIFICATION_INVALID_RESPONSE",
                status_code=response.status_code,
            )
        return SunoApiCreditVerification(
            available_credits=credits,
            verified_at=datetime.now(timezone.utc),
        )

    async def compose(
        self,
        payload: Mapping[str, Any],
        *,
        task_observer: TaskObserver | None = None,
    ) -> SunoApiGenerationResult:
        _validate_generation_payload(payload)
        api_key = self._required_api_key()
        try:
            async with self._provider_client(
                api_key, self._submission_timeout_seconds
            ) as client:
                response = await client.post(
                    SUNOAPI_GENERATE_ENDPOINT,
                    json=dict(payload),
                )
        except (httpx.RequestError, TimeoutError, OSError) as exc:
            raise SunoApiAmbiguousSubmissionError(
                "SunoAPI.org submission lost transport certainty; the paid request was not retried"
            ) from exc

        if response.status_code >= 500:
            raise SunoApiAmbiguousSubmissionError(
                "SunoAPI.org returned a server error after submission; the paid request was not retried",
                code="AMBIGUOUS_PROVIDER_SUBMISSION",
                status_code=response.status_code,
            )
        envelope = self._verified_provider_envelope(
            response,
            api_key=api_key,
            verification=False,
        )
        data = envelope.get("data")
        task_id = (
            _optional_string(data.get("taskId"))
            if isinstance(data, Mapping)
            else None
        )
        if not task_id:
            raise SunoApiAmbiguousSubmissionError(
                "SunoAPI.org accepted the submission without a recoverable task ID",
                code="MISSING_PROVIDER_TASK_ID",
            )

        if task_observer is not None:
            try:
                observation = task_observer(task_id)
                if inspect.isawaitable(observation):
                    await observation
            except Exception as exc:
                raise SunoApiRecoveryRequiredError(
                    "SunoAPI.org task was created but its task ID could not be persisted locally; reconcile the original task before any new request",
                    code="LOCAL_TASK_ID_PERSISTENCE_FAILED",
                    task_id=task_id,
                ) from exc

        return await self._resolve_existing_task(api_key, task_id)

    async def recover_task(self, task_id: str) -> SunoApiGenerationResult:
        """Recover one known provider task using GET polling/downloads only."""

        normalized = task_id.strip()
        if not normalized or len(normalized) > 240:
            raise SunoApiPayloadError(
                "SunoAPI.org recovery requires the persisted provider task ID",
                code="RECOVERY_TASK_ID_INVALID",
            )
        api_key = self._required_api_key()
        return await self._resolve_existing_task(api_key, normalized)

    async def get_recorded_tracks(self, task_id: str) -> tuple[SunoApiRecordedTrack, ...]:
        """Read provider-recorded prompts for one existing task; never generate."""

        normalized = _validated_evidence_identity(task_id, label="task ID")
        api_key = self._required_api_key()
        record = await self._wait_for_record(api_key, normalized)
        tracks = _extract_two_track_records(record, task_id=normalized)
        task_prompt = _task_prompt_from_record(record)
        return tuple(
            SunoApiRecordedTrack(
                song_id=_required_string(track.get("id"), "song ID", normalized),
                provider_prompt=_optional_string(track.get("prompt")) or task_prompt,
                provider_tags=_optional_string(track.get("tags")),
            )
            for track in tracks
        )

    async def get_timestamped_lyrics(
        self,
        task_id: str,
        audio_id: str,
    ) -> SunoApiTimestampedLyrics:
        """Fetch timestamped lyrics for an existing output without generating music."""

        normalized_task = _validated_evidence_identity(task_id, label="task ID")
        normalized_audio = _validated_evidence_identity(audio_id, label="audio ID")
        api_key = self._required_api_key()
        try:
            async with self._provider_client(
                api_key,
                self._verification_timeout_seconds,
            ) as client:
                response = await client.post(
                    SUNOAPI_TIMESTAMPED_LYRICS_ENDPOINT,
                    json={"taskId": normalized_task, "audioId": normalized_audio},
                )
        except (httpx.RequestError, TimeoutError, OSError) as exc:
            raise SunoApiLyricsEvidenceError(
                "SunoAPI.org timestamped lyrics could not be read; no music request was sent",
                code="LYRICS_EVIDENCE_NETWORK_ERROR",
            ) from exc

        try:
            envelope = _response_envelope(response, api_key)
        except SunoApiInvalidResponseError as exc:
            raise SunoApiLyricsEvidenceError(
                "SunoAPI.org timestamped lyrics returned unreadable evidence",
                code="LYRICS_EVIDENCE_INVALID_RESPONSE",
                status_code=response.status_code,
            ) from exc
        provider_code = _provider_code(envelope)
        if not 200 <= response.status_code < 300 or provider_code != 200:
            code, _message = _safe_provider_error(
                envelope,
                api_key=api_key,
                fallback="LYRICS_EVIDENCE_REJECTED",
            )
            raise SunoApiLyricsEvidenceError(
                "SunoAPI.org timestamped lyrics query was rejected; no music request was sent",
                code=code,
                status_code=response.status_code,
            )
        data = envelope.get("data")
        if not isinstance(data, Mapping):
            raise SunoApiLyricsEvidenceError(
                "SunoAPI.org timestamped lyrics omitted its evidence object",
                code="LYRICS_EVIDENCE_INVALID_RESPONSE",
                status_code=response.status_code,
            )
        raw_segments = data.get("alignedWords")
        if not isinstance(raw_segments, list) or not 1 <= len(raw_segments) <= 2000:
            raise SunoApiLyricsEvidenceError(
                "SunoAPI.org timestamped lyrics omitted a bounded sung-text sequence",
                code="LYRICS_EVIDENCE_INVALID_RESPONSE",
                status_code=response.status_code,
            )
        segments: list[SunoApiTimestampedLyricSegment] = []
        for raw in raw_segments:
            if not isinstance(raw, Mapping):
                raise SunoApiLyricsEvidenceError(
                    "SunoAPI.org timestamped lyrics contained an invalid segment",
                    code="LYRICS_EVIDENCE_INVALID_RESPONSE",
                    status_code=response.status_code,
                )
            text = _optional_string(raw.get("word"))
            start_seconds = _finite_nonnegative_number(raw.get("startS"))
            end_seconds = _finite_nonnegative_number(raw.get("endS"))
            succeeded = raw.get("success")
            if (
                text is None
                or len(text) > 500
                or start_seconds is None
                or end_seconds is None
                or end_seconds < start_seconds
                or not isinstance(succeeded, bool)
            ):
                raise SunoApiLyricsEvidenceError(
                    "SunoAPI.org timestamped lyrics contained an invalid segment",
                    code="LYRICS_EVIDENCE_INVALID_RESPONSE",
                    status_code=response.status_code,
                )
            segments.append(
                SunoApiTimestampedLyricSegment(
                    text=text,
                    start_seconds=start_seconds,
                    end_seconds=end_seconds,
                    alignment_succeeded=succeeded,
                )
            )
        alignment_value = _finite_number(data.get("hootCer"))
        evidence_payload = {
            "task_id": normalized_task,
            "audio_id": normalized_audio,
            "segments": [
                {
                    "text": item.text,
                    "start_seconds": item.start_seconds,
                    "end_seconds": item.end_seconds,
                    "alignment_succeeded": item.alignment_succeeded,
                }
                for item in segments
            ],
            "provider_alignment_value": alignment_value,
        }
        response_sha256 = hashlib.sha256(
            json.dumps(
                evidence_payload,
                ensure_ascii=False,
                allow_nan=False,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()
        return SunoApiTimestampedLyrics(
            task_id=normalized_task,
            audio_id=normalized_audio,
            segments=tuple(segments),
            provider_alignment_value=alignment_value,
            response_sha256=response_sha256,
            received_at=datetime.now(timezone.utc),
        )

    async def _resolve_existing_task(
        self,
        api_key: str,
        task_id: str,
    ) -> SunoApiGenerationResult:
        record = await self._wait_for_record(api_key, task_id)
        status = str(record.get("status") or "").upper()
        try:
            tracks = _extract_two_track_records(record, task_id=task_id)
        except SunoApiInvalidResponseError as exc:
            raise SunoApiRecoveryRequiredError(
                "SunoAPI.org task exists but polling did not prove two distinct paid outputs; reconcile the original task before any new request",
                code=exc.code,
                task_id=task_id,
            ) from exc
        task_prompt = _task_prompt_from_record(record)
        download_results = await asyncio.gather(
            *(
                self._download_track(
                    track,
                    task_id=task_id,
                    fallback_prompt=task_prompt,
                )
                for track in tracks
            ),
            return_exceptions=True,
        )
        successful = tuple(
            result for result in download_results if isinstance(result, SunoApiTrackAudio)
        )
        if len(successful) != 2:
            raise SunoApiRecoveryRequiredError(
                "SunoAPI.org task completed but the complete paid output pair was not secured locally; recovered bytes were preserved and the original task requires reconciliation",
                code="PAID_OUTPUT_PAIR_DOWNLOAD_INCOMPLETE",
                task_id=task_id,
                partial_tracks=successful,
            )
        return SunoApiGenerationResult(
            task_id=task_id,
            tracks=(successful[0], successful[1]),
            provider_status=status,
            received_at=datetime.now(timezone.utc),
        )

    async def _wait_for_record(
        self,
        api_key: str,
        task_id: str,
    ) -> Mapping[str, Any]:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self._result_timeout_seconds
        read_failures = 0
        while loop.time() < deadline:
            try:
                async with self._provider_client(
                    api_key, self._submission_timeout_seconds
                ) as client:
                    response = await client.get(
                        SUNOAPI_RECORD_ENDPOINT,
                        params={"taskId": task_id},
                    )
            except (httpx.RequestError, TimeoutError, OSError) as exc:
                read_failures += 1
                if read_failures >= self._max_poll_read_failures:
                    raise SunoApiAmbiguousSubmissionError(
                        "SunoAPI.org task exists but its completion state could not be read",
                        code="TASK_POLLING_UNAVAILABLE",
                        trace_id=task_id,
                    ) from exc
                await self._poll_delay(read_failures)
                continue

            if response.status_code >= 500:
                read_failures += 1
                if read_failures >= self._max_poll_read_failures:
                    raise SunoApiAmbiguousSubmissionError(
                        "SunoAPI.org task exists but its completion query remained unavailable",
                        code="TASK_POLLING_PROVIDER_ERROR",
                        status_code=response.status_code,
                        trace_id=task_id,
                    )
                await self._poll_delay(read_failures)
                continue
            try:
                envelope = _response_envelope(response, api_key)
            except SunoApiInvalidResponseError as exc:
                raise SunoApiAmbiguousSubmissionError(
                    "SunoAPI.org task query returned unreadable state",
                    code="TASK_POLLING_INVALID_RESPONSE",
                    status_code=response.status_code,
                    trace_id=task_id,
                ) from exc
            provider_code = _provider_code(envelope)
            if provider_code != 200:
                if provider_code in _TRANSIENT_PROVIDER_CODES:
                    read_failures += 1
                    if read_failures < self._max_poll_read_failures:
                        await self._poll_delay(read_failures)
                        continue
                code, message = _safe_provider_error(
                    envelope,
                    api_key=api_key,
                    fallback="TASK_POLLING_REJECTED",
                )
                raise SunoApiAmbiguousSubmissionError(
                    message,
                    code=code,
                    status_code=response.status_code,
                    trace_id=task_id,
                )
            if not 200 <= response.status_code < 300:
                raise SunoApiAmbiguousSubmissionError(
                    "SunoAPI.org task query returned an unexpected HTTP status",
                    code="TASK_POLLING_UNEXPECTED_STATUS",
                    status_code=response.status_code,
                    trace_id=task_id,
                )
            data = envelope.get("data")
            if not isinstance(data, Mapping):
                raise SunoApiAmbiguousSubmissionError(
                    "SunoAPI.org task query omitted its task record",
                    code="TASK_POLLING_INVALID_RESPONSE",
                    trace_id=task_id,
                )
            observed_task_id = _optional_string(data.get("taskId"))
            if observed_task_id and observed_task_id != task_id:
                raise SunoApiAmbiguousSubmissionError(
                    "SunoAPI.org task query returned another task identity",
                    code="TASK_ID_MISMATCH",
                    trace_id=task_id,
                )
            read_failures = 0
            status = str(data.get("status") or "").upper()
            if status in _PENDING_STATUSES:
                await self._poll_delay(1)
                continue
            if status == "SUCCESS":
                return data
            if status == "CALLBACK_EXCEPTION":
                # Callback delivery is intentionally unused.  The polled record
                # itself may still prove both tracks completed successfully.
                try:
                    _extract_two_track_records(data, task_id=task_id)
                except SunoApiInvalidResponseError as exc:
                    raise SunoApiAmbiguousSubmissionError(
                        "SunoAPI.org callback delivery failed and polling did not prove both paid outputs; reconcile the original task before any new request",
                        code="CALLBACK_EXCEPTION_OUTPUTS_UNRESOLVED",
                        trace_id=task_id,
                    ) from exc
                return data
            if status in _FAILED_STATUSES:
                error_code = _optional_string(data.get("errorCode")) or status
                error_message = (
                    _optional_string(data.get("errorMessage"))
                    or f"SunoAPI.org generation ended with status {status}"
                )
                raise SunoApiProviderTerminalError(
                    error_message[:500],
                    provider_status=status,
                    code=error_code[:120],
                    task_id=task_id,
                )
            raise SunoApiAmbiguousSubmissionError(
                "SunoAPI.org returned an undocumented task status",
                code="UNKNOWN_PROVIDER_TASK_STATUS",
                trace_id=task_id,
            )
        raise SunoApiAmbiguousSubmissionError(
            "SunoAPI.org task did not finish within the local polling window",
            code="TASK_POLLING_TIMEOUT",
            trace_id=task_id,
        )

    async def _download_track(
        self,
        record: Mapping[str, Any],
        *,
        task_id: str,
        fallback_prompt: str | None = None,
    ) -> SunoApiTrackAudio:
        song_id = _required_string(record.get("id"), "provider song ID", task_id)
        source_url = _required_string(record.get("audioUrl"), "audio URL", task_id)
        _validate_public_https_url(source_url)
        last_error: Exception | None = None
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self._asset_ready_timeout_seconds
        for attempt in range(1, self._max_asset_download_attempts + 1):
            try:
                content, content_type, final_url = await self._download_once(source_url)
                duration = record.get("duration")
                duration_ms = (
                    int(float(duration) * 1000)
                    if isinstance(duration, (int, float))
                    and not isinstance(duration, bool)
                    and duration > 0
                    else None
                )
                return SunoApiTrackAudio(
                    audio_bytes=content,
                    song_id=song_id,
                    provider_duration_ms=duration_ms,
                    content_type=content_type,
                    source_url=_redacted_asset_reference(final_url),
                    provider_prompt=(
                        _optional_string(record.get("prompt")) or fallback_prompt
                    ),
                    provider_tags=_optional_string(record.get("tags")),
                )
            except (httpx.RequestError, TimeoutError, OSError, SunoApiAssetDownloadError) as exc:
                last_error = exc
                remaining = deadline - loop.time()
                if attempt < self._max_asset_download_attempts and remaining > 0:
                    retry_after = getattr(exc, "retry_after_seconds", None)
                    delay = (
                        retry_after
                        if isinstance(retry_after, (int, float)) and retry_after >= 0
                        else self._poll_interval_seconds * min(max(attempt, 1), 4)
                    )
                    if delay > 0:
                        await asyncio.sleep(min(float(delay), remaining, 30.0))
                    continue
                break
        raise SunoApiAssetDownloadError(
            "SunoAPI.org task succeeded but one paid audio asset could not be downloaded",
            code="ASSET_DOWNLOAD_FAILED",
            trace_id=task_id,
        ) from last_error

    async def _download_once(self, source_url: str) -> tuple[bytes, str, str]:
        current_url = source_url
        for _ in range(4):
            _validate_public_https_url(current_url)
            await self._assert_public_dns(current_url)
            async with httpx.AsyncClient(
                transport=self._transport,
                timeout=httpx.Timeout(self._download_timeout_seconds),
                follow_redirects=False,
                trust_env=False,
                headers={"Accept": "audio/*,application/octet-stream"},
            ) as client:
                async with client.stream("GET", current_url) as response:
                    if response.status_code in {301, 302, 303, 307, 308}:
                        location = response.headers.get("location")
                        if not location:
                            raise SunoApiAssetDownloadError(
                                "SunoAPI.org audio redirect omitted its destination",
                                code="ASSET_REDIRECT_INVALID",
                            )
                        current_url = urljoin(current_url, location)
                        continue
                    if not 200 <= response.status_code < 300:
                        retry_after = _retry_after_seconds(
                            response.headers.get("retry-after")
                        )
                        raise SunoApiAssetDownloadError(
                            "SunoAPI.org audio asset download was rejected",
                            code="ASSET_DOWNLOAD_HTTP_ERROR",
                            status_code=response.status_code,
                            retry_after_seconds=retry_after,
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
                        raise SunoApiAssetDownloadError(
                            "SunoAPI.org audio URL returned a non-audio content type",
                            code="ASSET_DOWNLOAD_NOT_AUDIO",
                        )
                    chunks: list[bytes] = []
                    size = 0
                    async for chunk in response.aiter_bytes():
                        size += len(chunk)
                        if size > MAX_SUNOAPI_AUDIO_BYTES:
                            raise SunoApiAssetDownloadError(
                                "SunoAPI.org audio asset exceeds the local 100 MB limit",
                                code="ASSET_DOWNLOAD_TOO_LARGE",
                            )
                        chunks.append(chunk)
                    content = b"".join(chunks)
                    if not content:
                        raise SunoApiAssetDownloadError(
                            "SunoAPI.org audio asset is empty",
                            code="ASSET_DOWNLOAD_EMPTY",
                        )
                    return content, content_type, current_url
        raise SunoApiAssetDownloadError(
            "SunoAPI.org audio asset exceeded the redirect limit",
            code="ASSET_REDIRECT_LIMIT",
        )

    async def _assert_public_dns(self, value: str) -> None:
        hostname = urlsplit(value).hostname
        assert hostname is not None
        try:
            addresses = await asyncio.to_thread(self._host_resolver, hostname)
        except (OSError, socket.gaierror) as exc:
            raise SunoApiAssetDownloadError(
                "SunoAPI.org audio asset host could not be resolved safely",
                code="ASSET_HOST_RESOLUTION_FAILED",
            ) from exc
        if not addresses:
            raise SunoApiAssetDownloadError(
                "SunoAPI.org audio asset host did not resolve",
                code="ASSET_HOST_RESOLUTION_FAILED",
            )
        for value in addresses:
            try:
                address = ipaddress.ip_address(value)
            except ValueError as exc:
                raise SunoApiAssetDownloadError(
                    "SunoAPI.org audio asset host returned an invalid address",
                    code="ASSET_URL_UNSAFE",
                ) from exc
            if not address.is_global:
                raise SunoApiAssetDownloadError(
                    "SunoAPI.org audio asset host resolves to a non-public address",
                    code="ASSET_URL_UNSAFE",
                )

    async def _poll_delay(self, attempt: int) -> None:
        delay = self._poll_interval_seconds * min(max(attempt, 1), 4)
        if delay > 0:
            await asyncio.sleep(delay)

    def _required_api_key(self) -> str:
        api_key = self.api_key()
        if not api_key:
            raise SunoApiCredentialMissingError()
        return api_key

    def _provider_client(self, api_key: str, timeout: float) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            base_url=self.base_url,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Accept": "application/json",
                "User-Agent": "AI-Music-Director/0.7",
            },
            transport=self._transport,
            timeout=httpx.Timeout(timeout),
            follow_redirects=False,
            trust_env=False,
        )

    @staticmethod
    def _verified_provider_envelope(
        response: httpx.Response,
        *,
        api_key: str,
        verification: bool,
    ) -> Mapping[str, Any]:
        try:
            envelope = _response_envelope(response, api_key)
        except SunoApiInvalidResponseError as exc:
            error_type = SunoApiVerificationError if verification else SunoApiAmbiguousSubmissionError
            raise error_type(
                "SunoAPI.org returned invalid JSON",
                code=(
                    "VERIFICATION_INVALID_RESPONSE"
                    if verification
                    else "AMBIGUOUS_SUBMISSION_RESPONSE"
                ),
                status_code=response.status_code,
            ) from exc
        provider_code = _provider_code(envelope)
        if provider_code != 200 or not 200 <= response.status_code < 300:
            code, message = _safe_provider_error(
                envelope,
                api_key=api_key,
                fallback=("VERIFICATION_REJECTED" if verification else "SUNOAPI_REQUEST_REJECTED"),
            )
            error_type = SunoApiVerificationError if verification else SunoApiRejectedError
            raise error_type(
                message,
                code=code,
                status_code=response.status_code,
            )
        return envelope


def _validate_generation_payload(payload: Mapping[str, Any]) -> None:
    custom_mode = payload.get("customMode")
    instrumental = payload.get("instrumental")
    model = payload.get("model")
    callback_url = payload.get("callBackUrl")
    if custom_mode is not True:
        raise SunoApiPayloadError(
            "SunoAPI.org generation requires reviewed Custom Mode",
            code="CUSTOM_MODE_REQUIRED",
        )
    if not isinstance(instrumental, bool):
        raise SunoApiPayloadError(
            "SunoAPI.org generation requires an explicit vocal decision",
            code="INSTRUMENTAL_DECISION_REQUIRED",
        )
    if model not in SUNOAPI_MODEL_IDS:
        raise SunoApiPayloadError(
            "SunoAPI.org model is not supported by this compiler",
            code="MODEL_UNSUPPORTED",
        )
    if callback_url != SUNOAPI_POLLING_CALLBACK_URL:
        raise SunoApiPayloadError(
            "SunoAPI.org callback must stay on the audited provider-owned polling sentinel",
            code="UNSAFE_CALLBACK_URL",
        )
    style = payload.get("style")
    title = payload.get("title")
    style_limit = 200 if model == "V4" else 1000
    title_limit = 80 if model in {"V4", "V4_5ALL"} else 100
    if not isinstance(style, str) or not style.strip() or len(style) > style_limit:
        raise SunoApiPayloadError(
            "SunoAPI.org style is missing or exceeds the selected model limit",
            code="STYLE_INVALID",
        )
    if not isinstance(title, str) or not title.strip() or len(title) > title_limit:
        raise SunoApiPayloadError(
            "SunoAPI.org title is missing or exceeds the selected model limit",
            code="TITLE_INVALID",
        )
    prompt = payload.get("prompt")
    prompt_limit = 3000 if model == "V4" else 5000
    if instrumental:
        if prompt not in {None, ""}:
            raise SunoApiPayloadError(
                "Instrumental Custom Mode must not send lyric text",
                code="INSTRUMENTAL_LYRICS_CONFLICT",
            )
    elif not isinstance(prompt, str) or not prompt.strip() or len(prompt) > prompt_limit:
        raise SunoApiPayloadError(
            "SunoAPI.org reviewed lyrics are missing or exceed the selected model limit",
            code="LYRICS_INVALID",
        )
    duration = payload.get("duration")
    if duration is not None and (
        model != "V5_5"
        or isinstance(duration, bool)
        or not isinstance(duration, int)
        or not 10 <= duration <= 360
    ):
        raise SunoApiPayloadError(
            "SunoAPI.org exact duration is only supported by V5_5 from 10 to 360 seconds",
            code="DURATION_INVALID",
        )


def _extract_two_track_records(
    record: Mapping[str, Any],
    *,
    task_id: str,
) -> tuple[Mapping[str, Any], Mapping[str, Any]]:
    response = record.get("response")
    data = response.get("sunoData") if isinstance(response, Mapping) else None
    if not isinstance(data, list) or len(data) != 2 or not all(
        isinstance(item, Mapping) for item in data
    ):
        raise SunoApiInvalidResponseError(
            "SunoAPI.org did not expose both paid song outputs; no output was silently discarded",
            code="PAID_OUTPUT_PAIR_INCOMPLETE",
            trace_id=task_id,
        )
    first, second = data
    first_id = _required_string(first.get("id"), "first song ID", task_id)
    second_id = _required_string(second.get("id"), "second song ID", task_id)
    if first_id == second_id:
        raise SunoApiInvalidResponseError(
            "SunoAPI.org returned duplicate song identities for the paid output pair",
            code="PAID_OUTPUT_PAIR_DUPLICATED",
            trace_id=task_id,
        )
    for item in (first, second):
        _required_string(item.get("audioUrl"), "audio URL", task_id)
    return first, second


def _response_envelope(response: httpx.Response, api_key: str) -> Mapping[str, Any]:
    try:
        payload = response.json()
    except ValueError as exc:
        raise SunoApiInvalidResponseError(
            "SunoAPI.org returned invalid JSON",
            code="INVALID_PROVIDER_RESPONSE",
        ) from exc
    if not isinstance(payload, Mapping):
        raise SunoApiInvalidResponseError(
            "SunoAPI.org returned an invalid response object",
            code="INVALID_PROVIDER_RESPONSE",
        )
    # Ensure no credential can be reflected into an exception later.
    if api_key and api_key in str(payload):
        raise SunoApiInvalidResponseError(
            "SunoAPI.org reflected sensitive request data",
            code="SENSITIVE_RESPONSE_REJECTED",
        )
    return payload


def _provider_code(payload: Mapping[str, Any]) -> int | None:
    value = payload.get("code")
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str) and value.isdigit():
        return int(value)
    return None


def _safe_provider_error(
    payload: Mapping[str, Any],
    *,
    api_key: str,
    fallback: str,
) -> tuple[str, str]:
    provider_code = _provider_code(payload)
    code = {
        400: "INVALID_PARAMETERS",
        401: "CREDENTIAL_REJECTED",
        404: "PROVIDER_ROUTE_NOT_FOUND",
        405: "PROVIDER_RATE_LIMITED",
        413: "PROVIDER_PROMPT_TOO_LONG",
        429: "INSUFFICIENT_CREDITS",
        430: "PROVIDER_FREQUENCY_LIMIT",
        455: "PROVIDER_MAINTENANCE",
        500: "PROVIDER_SERVER_ERROR",
    }.get(provider_code, fallback)
    message_value = payload.get("msg")
    message = (
        message_value[:500]
        if isinstance(message_value, str) and message_value.strip()
        else "SunoAPI.org rejected the request"
    )
    return code, message.replace(api_key, "[redacted]")


def _validate_public_https_url(value: str) -> None:
    parsed = urlsplit(value)
    if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password:
        raise SunoApiAssetDownloadError(
            "SunoAPI.org audio asset URL is not a safe HTTPS URL",
            code="ASSET_URL_UNSAFE",
        )
    if parsed.port not in {None, 443}:
        raise SunoApiAssetDownloadError(
            "SunoAPI.org audio asset URL uses an unexpected port",
            code="ASSET_URL_UNSAFE",
        )
    hostname = parsed.hostname.casefold()
    if hostname in {"localhost", "localhost.localdomain"} or hostname.endswith(".local"):
        raise SunoApiAssetDownloadError(
            "SunoAPI.org audio asset URL targets a local host",
            code="ASSET_URL_UNSAFE",
        )
    try:
        address = ipaddress.ip_address(hostname)
    except ValueError:
        return
    if not address.is_global:
        raise SunoApiAssetDownloadError(
            "SunoAPI.org audio asset URL targets a non-public address",
            code="ASSET_URL_UNSAFE",
        )


def _resolve_host_addresses(hostname: str) -> tuple[str, ...]:
    return tuple(
        dict.fromkeys(
            item[4][0]
            for item in socket.getaddrinfo(
                hostname,
                443,
                type=socket.SOCK_STREAM,
            )
        )
    )


def _redacted_asset_reference(value: str) -> str:
    parsed = urlsplit(value)
    return urlunsplit((parsed.scheme, parsed.netloc, parsed.path, "", ""))


def _retry_after_seconds(value: str | None) -> float | None:
    if value is None:
        return None
    try:
        parsed = float(value.strip())
    except ValueError:
        return None
    return parsed if 0 <= parsed <= 300 else None


def _required_string(value: object, label: str, task_id: str) -> str:
    normalized = _optional_string(value)
    if not normalized:
        raise SunoApiInvalidResponseError(
            f"SunoAPI.org omitted the {label}",
            code="INVALID_AUDIO_RESPONSE",
            trace_id=task_id,
        )
    return normalized


def _optional_string(value: object) -> str | None:
    return value.strip() if isinstance(value, str) and value.strip() else None


def _task_prompt_from_record(record: Mapping[str, Any]) -> str | None:
    """Read the provider's task-level prompt without persisting its raw envelope."""

    param = record.get("param")
    if isinstance(param, str):
        try:
            decoded = json.loads(param)
        except (TypeError, ValueError, json.JSONDecodeError):
            return None
        param = decoded
    if not isinstance(param, Mapping):
        return None
    return _optional_string(param.get("prompt"))


def _validated_evidence_identity(value: str, *, label: str) -> str:
    normalized = value.strip()
    if not normalized or len(normalized) > 240:
        raise SunoApiLyricsEvidenceError(
            f"SunoAPI.org lyrics evidence requires a valid {label}",
            code="LYRICS_EVIDENCE_IDENTITY_INVALID",
        )
    return normalized


def _finite_number(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _finite_nonnegative_number(value: object) -> float | None:
    number = _finite_number(value)
    return number if number is not None and number >= 0 else None


__all__ = [
    "SUNOAPI_BASE_URL",
    "SUNOAPI_COMPILER_VERSION",
    "SUNOAPI_CREDIT_ENDPOINT",
    "SUNOAPI_TIMESTAMPED_LYRICS_ENDPOINT",
    "SUNOAPI_DEFAULT_MODEL_ID",
    "SUNOAPI_ENVIRONMENT_VARIABLE",
    "SUNOAPI_GENERATE_ENDPOINT",
    "SUNOAPI_KEYCHAIN_SERVICE",
    "SUNOAPI_LEGACY_COMPILER_VERSION",
    "SUNOAPI_MODEL_IDS",
    "SUNOAPI_OUTPUT_FORMAT",
    "SUNOAPI_POLLING_CALLBACK_URL",
    "SUNOAPI_RECORD_ENDPOINT",
    "SunoApiAdapter",
    "SunoApiAmbiguousSubmissionError",
    "SunoApiAssetDownloadError",
    "SunoApiCredentialMissingError",
    "SunoApiCreditVerification",
    "SunoApiError",
    "SunoApiGenerationResult",
    "SunoApiInvalidResponseError",
    "SunoApiLyricsEvidenceError",
    "SunoApiPayloadError",
    "SunoApiRejectedError",
    "SunoApiRecoveryRequiredError",
    "SunoApiTrackAudio",
    "SunoApiRecordedTrack",
    "SunoApiTimestampedLyricSegment",
    "SunoApiTimestampedLyrics",
    "SunoApiVerificationError",
]
