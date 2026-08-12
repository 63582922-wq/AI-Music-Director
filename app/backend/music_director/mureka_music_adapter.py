from __future__ import annotations

import asyncio
import inspect
import os
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from typing import Any

import httpx

from .credentials import MacOSKeychainCredentialStore


MUREKA_BASE_URL = "https://api.mureka.ai"
MUREKA_MODEL_ID = "auto"
MUREKA_OUTPUT_FORMAT = "mp3"
MUREKA_COMPILER_VERSION = "mureka-music-intent-v3"
MUREKA_KEYCHAIN_SERVICE = "com.cft.ai-music-director.mureka-api-key"
MUREKA_ENVIRONMENT_VARIABLE = "MUREKA_API_KEY"
MUREKA_MAX_PROMPT_CHARACTERS = 1024
# Mureka's rejection message describes a character limit, while its public
# schema does not currently state how non-ASCII text is counted.  Keeping the
# UTF-8 representation inside the same envelope is deliberately conservative:
# it prevents a paid Chinese prompt from crossing a byte-counting gateway even
# if the provider and Python disagree about the meaning of "character".
MUREKA_MAX_PROMPT_UTF8_BYTES = 1024
MAX_MUREKA_AUDIO_BYTES = 100 * 1024 * 1024
MUREKA_DURATION_NORMALIZATION_RULE = "mureka-duration-ms-v2"
MUREKA_PAID_OUTPUTS_PER_TASK = 2
MUREKA_MAX_OUTPUTS_PER_TASK = 3


class MurekaMusicError(RuntimeError):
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


class MurekaMusicCredentialMissingError(MurekaMusicError):
    def __init__(self) -> None:
        super().__init__("Mureka API credential is not configured", code="CREDENTIAL_MISSING")


class MurekaMusicRejectedError(MurekaMusicError):
    def __init__(self, message: str, *, code: str, status_code: int) -> None:
        super().__init__(message, code=code, status_code=status_code)


class MurekaMusicPayloadError(MurekaMusicError):
    """A locally invalid request that has definitely not reached Mureka."""

    pass


class MurekaMusicVerificationError(MurekaMusicError):
    pass


class MurekaMusicAmbiguousSubmissionError(MurekaMusicError):
    def __init__(self, message: str, *, trace_id: str | None = None) -> None:
        super().__init__(
            message,
            code="AMBIGUOUS_NETWORK_SUBMISSION",
            ambiguous_submission=True,
            trace_id=trace_id,
        )


class MurekaMusicInvalidResponseError(MurekaMusicError):
    pass


class MurekaMusicAssetDownloadError(MurekaMusicError):
    pass


class MurekaMusicRecoveryRequiredError(MurekaMusicAmbiguousSubmissionError):
    """A paid task exists but every billed output is not yet secured locally."""

    def __init__(
        self,
        message: str,
        *,
        code: str,
        task_id: str,
        partial_choices: tuple["MurekaMusicChoiceAudio", ...] = (),
    ) -> None:
        super().__init__(message, trace_id=task_id)
        self.code = code
        self.partial_choices = partial_choices


@dataclass(frozen=True)
class MurekaBillingVerification:
    status: str
    verified_at: datetime
    boundary: str = (
        "GET /v1/account/billing succeeded. This proves API-key access to the billing "
        "endpoint only; it does not generate music or prove the price of a future task."
    )


@dataclass(frozen=True)
class MurekaMusicChoiceAudio:
    audio_bytes: bytes
    output_id: str
    index: int
    provider_duration_ms: int | None
    content_type: str
    source_url: str


@dataclass(frozen=True)
class MurekaMusicAudioResult:
    task_id: str
    trace_id: str | None
    choices: tuple[MurekaMusicChoiceAudio, ...]
    provider_status: str
    received_at: datetime


CredentialReader = Callable[[], str | None]
TaskObserver = Callable[[str], Awaitable[None] | None]


@dataclass(frozen=True)
class _MurekaMusicChoiceRecord:
    output_id: str
    index: int
    url: str
    provider_duration_ms: int | None


class MurekaMusicAdapter:
    """Official Mureka async song/instrumental adapter with bounded polling."""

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
        poll_interval_seconds: float = 5.0,
    ) -> None:
        self._credential_store = credential_store or MacOSKeychainCredentialStore(
            service=MUREKA_KEYCHAIN_SERVICE
        )
        self._credential_reader = credential_reader
        self.base_url = (base_url or MUREKA_BASE_URL).rstrip("/")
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
            else self._credential_store.get() or os.environ.get(MUREKA_ENVIRONMENT_VARIABLE)
        )
        return secret.strip() if secret and secret.strip() else None

    def credentials_available(self) -> bool:
        return bool(self.api_key())

    async def verify_billing(self) -> MurekaBillingVerification:
        api_key = self._required_api_key()
        try:
            async with self._client(api_key, self._verification_timeout_seconds) as client:
                response = await client.get("/v1/account/billing")
        except (httpx.RequestError, TimeoutError, OSError) as exc:
            raise MurekaMusicVerificationError(
                "Mureka billing verification could not reach the provider",
                code="VERIFICATION_NETWORK_ERROR",
            ) from exc
        self._raise_for_verification_status(response, api_key)
        try:
            payload = response.json()
        except ValueError as exc:
            raise MurekaMusicVerificationError(
                "Mureka billing verification returned invalid JSON",
                code="VERIFICATION_INVALID_RESPONSE",
                status_code=response.status_code,
            ) from exc
        if not isinstance(payload, Mapping):
            raise MurekaMusicVerificationError(
                "Mureka billing verification returned an invalid object",
                code="VERIFICATION_INVALID_RESPONSE",
                status_code=response.status_code,
            )
        return MurekaBillingVerification(
            status="billing_endpoint_accessible",
            verified_at=datetime.now(timezone.utc),
        )

    async def compose(
        self,
        payload: Mapping[str, Any],
        *,
        task_observer: TaskObserver | None = None,
    ) -> MurekaMusicAudioResult:
        _validate_generation_payload(payload)
        api_key = self._required_api_key()
        vocal_request = bool(payload.get("lyrics"))
        endpoint = "/v1/song/generate" if vocal_request else "/v1/instrumental/generate"
        try:
            async with self._client(api_key, self._request_timeout_seconds) as client:
                response = await client.post(endpoint, json=dict(payload))
        except (httpx.RequestError, TimeoutError, OSError) as exc:
            raise MurekaMusicAmbiguousSubmissionError(
                "Mureka generation submission may have reached the provider; it was not retried"
            ) from exc
        if 400 <= response.status_code < 500:
            code, message = _safe_provider_error(response, api_key, "MUREKA_REQUEST_REJECTED")
            raise MurekaMusicRejectedError(message, code=code, status_code=response.status_code)
        if response.status_code >= 500:
            raise MurekaMusicAmbiguousSubmissionError(
                "Mureka returned a server error after generation submission"
            )
        try:
            submitted = response.json()
        except ValueError as exc:
            raise MurekaMusicAmbiguousSubmissionError(
                "Mureka accepted the request but returned an unreadable task response"
            ) from exc
        if not isinstance(submitted, Mapping) or not str(submitted.get("id") or "").strip():
            raise MurekaMusicAmbiguousSubmissionError(
                "Mureka accepted the request without a recoverable task ID"
            )
        task_id = str(submitted["id"])
        trace_id = _optional_string(submitted.get("trace_id"))
        if task_observer is not None:
            try:
                observation = task_observer(task_id)
                if inspect.isawaitable(observation):
                    await observation
            except Exception as exc:
                raise MurekaMusicRecoveryRequiredError(
                    "Mureka created a paid task but its task ID could not be persisted locally; recover the original task before any new request",
                    code="LOCAL_TASK_ID_PERSISTENCE_FAILED",
                    task_id=task_id,
                ) from exc
        return await self._resolve_existing_task(
            api_key,
            task_id,
            trace_id=trace_id,
            vocal_request=vocal_request,
            expected_output_count=_mureka_expected_output_count(payload),
        )

    async def recover_task(
        self,
        task_id: str,
        *,
        vocal_request: bool,
        expected_output_count: int | None,
    ) -> MurekaMusicAudioResult:
        """Recover one known Mureka task using query/download GET requests only."""

        normalized = task_id.strip()
        if not normalized or len(normalized) > 240:
            raise MurekaMusicPayloadError(
                "Mureka recovery requires a persisted provider task ID",
                code="RECOVERY_TASK_ID_INVALID",
            )
        if expected_output_count is not None and not (
            1 <= expected_output_count <= MUREKA_MAX_OUTPUTS_PER_TASK
        ):
            raise MurekaMusicPayloadError(
                "Mureka recovery output count is outside the documented boundary",
                code="RECOVERY_OUTPUT_COUNT_INVALID",
            )
        return await self._resolve_existing_task(
            self._required_api_key(),
            normalized,
            trace_id=None,
            vocal_request=vocal_request,
            expected_output_count=expected_output_count,
        )

    async def _resolve_existing_task(
        self,
        api_key: str,
        task_id: str,
        *,
        trace_id: str | None,
        vocal_request: bool,
        expected_output_count: int | None,
    ) -> MurekaMusicAudioResult:
        task = await self._wait_for_task(
            api_key,
            task_id,
            trace_id,
            query_prefix="/v1/song/query" if vocal_request else "/v1/instrumental/query",
        )
        try:
            records = _mureka_audio_choices(task)
        except MurekaMusicInvalidResponseError as exc:
            raise MurekaMusicRecoveryRequiredError(
                "Mureka task succeeded but its paid output manifest is incomplete; recover the original task before any new request",
                code=exc.code,
                task_id=task_id,
            ) from exc
        downloads = await asyncio.gather(
            *(self._download_choice(record, task_id=task_id) for record in records),
            return_exceptions=True,
        )
        successful = tuple(
            sorted(
                (
                    result
                    for result in downloads
                    if isinstance(result, MurekaMusicChoiceAudio)
                ),
                key=lambda choice: choice.index,
            )
        )
        if len(successful) != len(records):
            raise MurekaMusicRecoveryRequiredError(
                "Mureka task completed but every paid output was not downloaded; recovered bytes were preserved and the original task remains recoverable",
                code="PAID_OUTPUT_SET_DOWNLOAD_INCOMPLETE",
                task_id=task_id,
                partial_choices=successful,
            )
        if expected_output_count is not None and len(successful) != expected_output_count:
            raise MurekaMusicRecoveryRequiredError(
                "Mureka returned a paid output count that does not match the frozen authorization; all available bytes were preserved for review",
                code="PAID_OUTPUT_COUNT_MISMATCH",
                task_id=task_id,
                partial_choices=successful,
            )
        return MurekaMusicAudioResult(
            task_id=task_id,
            trace_id=_optional_string(task.get("trace_id")) or trace_id,
            choices=successful,
            provider_status=str(task.get("status") or "succeeded").lower(),
            received_at=datetime.now(timezone.utc),
        )

    async def _download_choice(
        self,
        record: _MurekaMusicChoiceRecord,
        *,
        task_id: str,
    ) -> MurekaMusicChoiceAudio:
        try:
            async with httpx.AsyncClient(
                transport=self._transport,
                timeout=self._request_timeout_seconds,
                follow_redirects=True,
            ) as client:
                audio_response = await client.get(record.url)
        except (httpx.RequestError, TimeoutError, OSError) as exc:
            raise MurekaMusicAssetDownloadError(
                "Mureka task succeeded but one paid audio asset could not be downloaded",
                code="ASSET_DOWNLOAD_NETWORK_ERROR",
                trace_id=task_id,
            ) from exc
        if not 200 <= audio_response.status_code < 300:
            raise MurekaMusicAssetDownloadError(
                "Mureka task succeeded but one paid audio asset download was rejected",
                code="ASSET_DOWNLOAD_FAILED",
                status_code=audio_response.status_code,
                trace_id=task_id,
            )
        audio = audio_response.content
        if not audio or len(audio) > MAX_MUREKA_AUDIO_BYTES:
            raise MurekaMusicAssetDownloadError(
                "Mureka returned an empty or oversized paid audio asset",
                code="INVALID_AUDIO_RESPONSE",
                trace_id=task_id,
            )
        return MurekaMusicChoiceAudio(
            audio_bytes=audio,
            output_id=record.output_id,
            index=record.index,
            provider_duration_ms=record.provider_duration_ms,
            content_type=audio_response.headers.get("content-type", "audio/mpeg"),
            source_url=str(audio_response.url),
        )

    async def _wait_for_task(
        self,
        api_key: str,
        task_id: str,
        trace_id: str | None,
        *,
        query_prefix: str,
    ) -> Mapping[str, Any]:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self._result_timeout_seconds
        while loop.time() < deadline:
            try:
                async with self._client(api_key, self._request_timeout_seconds) as client:
                    response = await client.get(f"{query_prefix}/{task_id}")
            except (httpx.RequestError, TimeoutError, OSError) as exc:
                raise MurekaMusicAmbiguousSubmissionError(
                    "Mureka task exists but its completion state could not be read",
                    trace_id=task_id,
                ) from exc
            if 400 <= response.status_code < 500:
                code, message = _safe_provider_error(response, api_key, "MUREKA_QUERY_REJECTED")
                raise MurekaMusicError(
                    message,
                    code=code,
                    status_code=response.status_code,
                    trace_id=task_id,
                )
            if response.status_code >= 500:
                raise MurekaMusicAmbiguousSubmissionError(
                    "Mureka task exists but the provider query is temporarily unavailable",
                    trace_id=task_id,
                )
            try:
                task = response.json()
            except ValueError as exc:
                raise MurekaMusicAmbiguousSubmissionError(
                    "Mureka task query returned invalid JSON",
                    trace_id=task_id,
                ) from exc
            if not isinstance(task, Mapping):
                raise MurekaMusicAmbiguousSubmissionError(
                    "Mureka task query returned an invalid object",
                    trace_id=task_id,
                )
            status = str(task.get("status") or "").lower()
            if status == "succeeded":
                return task
            if status in {"failed", "timeouted", "cancelled"}:
                raise MurekaMusicInvalidResponseError(
                    f"Mureka generation ended with status {status}",
                    code="PROVIDER_TASK_FAILED",
                    trace_id=task_id,
                )
            await asyncio.sleep(self._poll_interval_seconds)
        raise MurekaMusicAmbiguousSubmissionError(
            "Mureka task did not finish within the local polling window",
            trace_id=task_id,
        )

    def _required_api_key(self) -> str:
        api_key = self.api_key()
        if not api_key:
            raise MurekaMusicCredentialMissingError()
        return api_key

    def _client(self, api_key: str, timeout: float) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            base_url=self.base_url,
            headers={"Authorization": f"Bearer {api_key}", "Accept": "application/json"},
            transport=self._transport,
            timeout=timeout,
            follow_redirects=True,
        )

    @staticmethod
    def _raise_for_verification_status(response: httpx.Response, api_key: str) -> None:
        if 400 <= response.status_code < 500:
            code, message = _safe_provider_error(response, api_key, "VERIFICATION_REJECTED")
            raise MurekaMusicRejectedError(message, code=code, status_code=response.status_code)
        if not 200 <= response.status_code < 300:
            raise MurekaMusicVerificationError(
                "Mureka billing verification is temporarily unavailable",
                code="VERIFICATION_PROVIDER_ERROR",
                status_code=response.status_code,
            )


def _mureka_audio_choices(
    task: Mapping[str, Any],
) -> tuple[_MurekaMusicChoiceRecord, ...]:
    choices = task.get("choices")
    if (
        not isinstance(choices, list)
        or not choices
        or len(choices) > MUREKA_MAX_OUTPUTS_PER_TASK
    ):
        raise MurekaMusicInvalidResponseError(
            "Mureka succeeded without a bounded paid output manifest",
            code="INVALID_AUDIO_RESPONSE",
            trace_id=_optional_string(task.get("id")),
        )
    records: list[_MurekaMusicChoiceRecord] = []
    seen_ids: set[str] = set()
    seen_indexes: set[int] = set()
    for position, choice in enumerate(choices):
        if not isinstance(choice, Mapping):
            raise MurekaMusicInvalidResponseError(
                "Mureka returned a non-object paid output",
                code="INVALID_AUDIO_RESPONSE",
                trace_id=_optional_string(task.get("id")),
            )
        output_id = _optional_string(choice.get("id"))
        index = choice.get("index", position)
        if (
            output_id is None
            or output_id in seen_ids
            or isinstance(index, bool)
            or not isinstance(index, int)
            or index < 0
            or index in seen_indexes
        ):
            raise MurekaMusicInvalidResponseError(
                "Mureka returned duplicate or invalid paid output identities",
                code="INVALID_AUDIO_RESPONSE",
                trace_id=_optional_string(task.get("id")),
            )
        url = next(
            (
                value.strip()
                for key in ("url", "mp3_url", "wav_url", "flac_url")
                if isinstance((value := choice.get(key)), str) and value.strip()
            ),
            None,
        )
        if not url:
            raise MurekaMusicInvalidResponseError(
                "Mureka succeeded without a downloadable URL for every paid output",
                code="INVALID_AUDIO_RESPONSE",
                trace_id=_optional_string(task.get("id")),
            )
        seen_ids.add(output_id)
        seen_indexes.add(index)
        records.append(
            _MurekaMusicChoiceRecord(
                output_id=output_id,
                index=index,
                url=url,
                provider_duration_ms=normalize_mureka_duration_ms(
                    choice.get("duration")
                ),
            )
        )
    return tuple(sorted(records, key=lambda record: record.index))


def _mureka_audio_choice(task: Mapping[str, Any]) -> tuple[str, int | None]:
    """Backward-compatible first-choice view for legacy offline callers only."""

    first = _mureka_audio_choices(task)[0]
    return first.url, first.provider_duration_ms


def _mureka_expected_output_count(payload: Mapping[str, Any]) -> int | None:
    value = payload.get("n")
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def normalize_mureka_duration_ms(value: object) -> int | None:
    """Normalize Mureka ``SongChoice.duration`` without magnitude guessing.

    Mureka's current OpenAPI contract defines the integer field as milliseconds,
    so integral numeric values are preserved exactly.  Some older fixtures and
    persisted test data represented seconds as a fractional JSON number; that
    compatibility shape is converted with decimal half-up rounding.  Whole
    numbers are never reinterpreted as seconds based on their size.
    """

    if isinstance(value, bool) or not isinstance(value, (int, float, Decimal)):
        return None
    try:
        numeric = Decimal(str(value))
    except (InvalidOperation, ValueError):
        return None
    if not numeric.is_finite() or numeric <= 0:
        return None

    if numeric == numeric.to_integral_value():
        normalized = numeric
    else:
        normalized = numeric * 1_000
    rounded = normalized.quantize(Decimal("1"), rounding=ROUND_HALF_UP)
    return int(rounded) if rounded > 0 else None


def _validate_generation_payload(payload: Mapping[str, Any]) -> None:
    """Fail locally before credentials, transport, or a billable submission.

    The pure compiler is the normal source of payloads, but this adapter guard
    also protects restored/legacy jobs and direct callers.  Lyrics intentionally
    have their own provider field and are not charged against the prompt budget.
    """

    prompt = payload.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        raise MurekaMusicPayloadError(
            "Mureka generation requires a non-empty local prompt",
            code="MUREKA_PROMPT_REQUIRED",
        )
    character_count = len(prompt)
    utf8_byte_count = len(prompt.encode("utf-8"))
    if (
        character_count > MUREKA_MAX_PROMPT_CHARACTERS
        or utf8_byte_count > MUREKA_MAX_PROMPT_UTF8_BYTES
    ):
        raise MurekaMusicPayloadError(
            (
                "Mureka prompt exceeds the local submission boundary "
                f"({character_count} characters / {utf8_byte_count} UTF-8 bytes)"
            ),
            code="MUREKA_PROMPT_LIMIT_EXCEEDED",
        )
    output_count = payload.get("n")
    if output_count is not None and (
        isinstance(output_count, bool)
        or not isinstance(output_count, int)
        or not 1 <= output_count <= MUREKA_MAX_OUTPUTS_PER_TASK
    ):
        raise MurekaMusicPayloadError(
            "Mureka paid output count must be an integer from 1 to 3",
            code="MUREKA_OUTPUT_COUNT_INVALID",
        )


def _safe_provider_error(
    response: httpx.Response,
    api_key: str,
    fallback_code: str,
) -> tuple[str, str]:
    code = fallback_code
    message = "Mureka rejected the request"
    try:
        payload = response.json()
    except ValueError:
        payload = None
    if isinstance(payload, Mapping):
        error = payload.get("error")
        if isinstance(error, Mapping):
            if isinstance(error.get("code"), str):
                code = error["code"][:120]
            if isinstance(error.get("message"), str):
                message = error["message"][:500]
    return code, message.replace(api_key, "[redacted]")


def _optional_string(value: object) -> str | None:
    return value.strip() if isinstance(value, str) and value.strip() else None


__all__ = [
    "MUREKA_BASE_URL",
    "MUREKA_COMPILER_VERSION",
    "MUREKA_MAX_PROMPT_CHARACTERS",
    "MUREKA_MAX_PROMPT_UTF8_BYTES",
    "MUREKA_DURATION_NORMALIZATION_RULE",
    "MUREKA_MODEL_ID",
    "MUREKA_OUTPUT_FORMAT",
    "MUREKA_PAID_OUTPUTS_PER_TASK",
    "MurekaBillingVerification",
    "MurekaMusicAdapter",
    "MurekaMusicAmbiguousSubmissionError",
    "MurekaMusicAssetDownloadError",
    "MurekaMusicCredentialMissingError",
    "MurekaMusicError",
    "MurekaMusicChoiceAudio",
    "MurekaMusicAudioResult",
    "MurekaMusicInvalidResponseError",
    "MurekaMusicPayloadError",
    "MurekaMusicRejectedError",
    "MurekaMusicRecoveryRequiredError",
    "MurekaMusicVerificationError",
    "normalize_mureka_duration_ms",
]
