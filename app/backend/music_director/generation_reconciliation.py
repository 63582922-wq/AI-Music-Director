"""Pure reconciliation contracts for ambiguous paid music submissions.

``UNKNOWN_SUBMISSION`` means a provider request may already have generated an
asset or consumed quota.  It is therefore never a retry state.  This module
freezes the locally known job facts, exposes honest manual actions, and builds
append-only reconciliation records.  It performs no provider query, credential
read, repository write, file write, or generation request.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import Any, Literal, TypeAlias

from pydantic import BaseModel, ConfigDict, Field, model_validator
from pydantic_core import to_jsonable_python

ReconciliationAction = Literal[
    "OPEN_PROVIDER_CONSOLE",
    "INSPECT_QUARANTINED_FILE",
    "BIND_PROVIDER_TASK_ID",
    "RECOVER_PROVIDER_RESULT",
    "IMPORT_EXISTING_AUDIO",
    "CONFIRM_NO_PROVIDER_RESULT",
]
ReconciliationForbiddenAction = Literal[
    "AUTOMATIC_PROVIDER_QUERY",
    "AUTOMATIC_RETRY",
    "REUSE_ORIGINAL_AUTHORIZATION",
    "CLAIM_NO_CHARGE",
]
ReconciliationResolution = Literal[
    "MANUAL_AUDIO_IMPORT",
    "PROVIDER_RESULT_NOT_FOUND",
]


class GenerationReconciliationError(ValueError):
    """Stable domain failure that the service/API layer can map without guessing."""

    def __init__(self, message: str, *, code: str) -> None:
        super().__init__(message)
        self.code = code


class _FrozenContract(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        str_strip_whitespace=True,
    )


ModelPayload: TypeAlias = BaseModel | Mapping[str, Any]


class _JobErrorFacts(BaseModel):
    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)

    code: str
    message: str
    ambiguous_submission: bool = False


class _JobFacts(BaseModel):
    """Only facts reconciliation may consume; newer Job fields remain hash-bound."""

    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)

    id: str
    project_id: str
    run_id: str
    source_revision: int = Field(ge=1)
    adapter: Literal["eleven_music", "minimax_music", "mureka_music", "stable_audio", "sunoapi_org"]
    provider: Literal["elevenlabs", "minimax", "mureka", "stability", "sunoapi_org"]
    model_id: Literal["music_v2", "music-3.0", "music-2.6", "auto", "stable-audio-3", "V4", "V4_5", "V4_5PLUS", "V4_5ALL", "V5", "V5_5"]
    output_format: Literal[
        "mp3_48000_192",
        "mp3_48000_320",
        "mp3_44100_256",
        "mp3",
        "wav",
        "provider_original",
    ]
    request_payload: dict[str, object]
    payload_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    request_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    local_idempotency_key_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    status: str
    provider_song_id: str | None = None
    quarantine_path: str | None = None
    error: _JobErrorFacts | None = None
    submitted_at: datetime | None = None
    completed_at: datetime | None = None


class _TakeFacts(BaseModel):
    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)

    id: str
    sha256: str
    generation_job_id: str | None = None
    provider_job_id: str | None = None


def _model_payload(value: ModelPayload, *, code: str) -> dict[str, Any]:
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if isinstance(value, Mapping):
        return dict(to_jsonable_python(value))
    raise GenerationReconciliationError(
        "domain input must be a Pydantic model or mapping",
        code=code,
    )


def _canonical_sha256(value: Mapping[str, Any]) -> str:
    encoded = json.dumps(
        to_jsonable_python(value),
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _is_aware(value: datetime) -> bool:
    return value.tzinfo is not None and value.utcoffset() is not None


def _job_lineage_payload(job: _JobFacts) -> dict[str, object]:
    return {
        "generation_job_id": job.id,
        "project_id": job.project_id,
        "run_id": job.run_id,
        "source_revision": job.source_revision,
        "adapter": job.adapter,
        "provider": job.provider,
        "model_id": job.model_id,
        "output_format": job.output_format,
        "request_sha256": job.request_sha256,
        "payload_sha256": job.payload_sha256,
        "local_idempotency_key_hash": job.local_idempotency_key_hash,
    }


def _expected_actions(
    quarantine_path: str | None,
    *,
    adapter: str,
    provider_result_id: str | None,
) -> tuple[ReconciliationAction, ...]:
    actions: list[ReconciliationAction] = ["OPEN_PROVIDER_CONSOLE"]
    if quarantine_path is not None:
        actions.append("INSPECT_QUARANTINED_FILE")
    if adapter in {"mureka_music", "sunoapi_org"}:
        # These routes promise multiple paid outputs.  A generic
        # one-file import cannot prove or preserve that pair and must never
        # promote the Job to VERIFIED.  When the task ID is known, recovery is
        # GET-only through the original provider task.
        if provider_result_id is not None:
            actions.append("RECOVER_PROVIDER_RESULT")
        elif adapter == "sunoapi_org":
            actions.append("BIND_PROVIDER_TASK_ID")
    else:
        actions.append("IMPORT_EXISTING_AUDIO")
    actions.append("CONFIRM_NO_PROVIDER_RESULT")
    return tuple(actions)


class UnknownSubmissionErrorSnapshot(_FrozenContract):
    code: str = Field(min_length=1, max_length=240)
    message: str = Field(min_length=1, max_length=2000)
    ambiguous_submission: Literal[True] = True
    error_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def error_hash_is_consistent(self) -> "UnknownSubmissionErrorSnapshot":
        expected = _canonical_sha256(
            self.model_dump(mode="json", exclude={"error_sha256"})
        )
        if self.error_sha256 != expected:
            raise ValueError("error_sha256 does not match the frozen UNKNOWN error")
        return self


class UnknownSubmissionReconciliation(_FrozenContract):
    """Read-only, deterministic recovery view derived from one frozen Job."""

    version: Literal["unknown-submission-reconciliation-v1"] = (
        "unknown-submission-reconciliation-v1"
    )
    contract_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    unknown_job_snapshot_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    job_lineage_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    generation_job_id: str = Field(min_length=1, max_length=120)
    project_id: str = Field(min_length=1, max_length=120)
    run_id: str = Field(min_length=1, max_length=120)
    source_revision: int = Field(ge=1)
    adapter: Literal["eleven_music", "minimax_music", "mureka_music", "stable_audio", "sunoapi_org"]
    provider: Literal["elevenlabs", "minimax", "mureka", "stability", "sunoapi_org"]
    model_id: Literal["music_v2", "music-3.0", "music-2.6", "auto", "stable-audio-3", "V4", "V4_5", "V4_5PLUS", "V4_5ALL", "V5", "V5_5"]
    output_format: Literal[
        "mp3_48000_192",
        "mp3_48000_320",
        "mp3_44100_256",
        "mp3",
        "wav",
        "provider_original",
    ]
    request_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    payload_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    local_idempotency_key_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    submitted_at: datetime
    unknown_completed_at: datetime | None = None
    provider_result_id: str | None = Field(default=None, min_length=1, max_length=500)
    quarantine_path: str | None = Field(default=None, min_length=1, max_length=2000)
    original_unknown_error: UnknownSubmissionErrorSnapshot
    provider_lookup_capability: Literal[
        "NOT_INTEGRATED",
        "USER_TASK_ID_REQUIRED",
        "GET_ONLY_KNOWN_TASK",
    ] = "NOT_INTEGRATED"
    provider_lookup_external_requests: Literal[0] = 0
    provider_console_review_required: Literal[True] = True
    provider_result_reference_available: bool
    quarantined_file_available: bool
    allowed_actions: tuple[ReconciliationAction, ...]
    forbidden_actions: tuple[ReconciliationForbiddenAction, ...] = (
        "AUTOMATIC_PROVIDER_QUERY",
        "AUTOMATIC_RETRY",
        "REUSE_ORIGINAL_AUTHORIZATION",
        "CLAIM_NO_CHARGE",
    )
    blind_retry_allowed: Literal[False] = False
    automatic_retry_requests: Literal[0] = 0
    new_generation_requires_new_job: Literal[True] = True
    new_generation_requires_new_authorization: Literal[True] = True
    credential_reads: Literal[0] = 0
    repository_writes: Literal[0] = 0
    external_requests: Literal[0] = 0
    effect_boundary: str = Field(min_length=3, max_length=1200)

    @model_validator(mode="after")
    def contract_is_self_consistent(self) -> "UnknownSubmissionReconciliation":
        lineage_payload = {
            "generation_job_id": self.generation_job_id,
            "project_id": self.project_id,
            "run_id": self.run_id,
            "source_revision": self.source_revision,
            "adapter": self.adapter,
            "provider": self.provider,
            "model_id": self.model_id,
            "output_format": self.output_format,
            "request_sha256": self.request_sha256,
            "payload_sha256": self.payload_sha256,
            "local_idempotency_key_hash": self.local_idempotency_key_hash,
        }
        if self.job_lineage_sha256 != _canonical_sha256(lineage_payload):
            raise ValueError("job_lineage_sha256 does not match frozen job lineage")
        if self.provider_result_reference_available != bool(self.provider_result_id):
            raise ValueError("provider result reference availability is inconsistent")
        if self.quarantined_file_available != bool(self.quarantine_path):
            raise ValueError("quarantined file availability is inconsistent")
        if self.allowed_actions != _expected_actions(
            self.quarantine_path,
            adapter=self.adapter,
            provider_result_id=self.provider_result_id,
        ):
            raise ValueError("allowed reconciliation actions do not match local evidence")
        if self.forbidden_actions != (
            "AUTOMATIC_PROVIDER_QUERY",
            "AUTOMATIC_RETRY",
            "REUSE_ORIGINAL_AUTHORIZATION",
            "CLAIM_NO_CHARGE",
        ):
            raise ValueError("UNKNOWN submission forbidden actions cannot be weakened")
        if not _is_aware(self.submitted_at):
            raise ValueError("submitted_at must be timezone-aware")
        if self.unknown_completed_at is not None:
            if not _is_aware(self.unknown_completed_at):
                raise ValueError("unknown_completed_at must be timezone-aware")
            if self.unknown_completed_at < self.submitted_at:
                raise ValueError("UNKNOWN completion cannot precede provider submission")
        expected = _canonical_sha256(
            self.model_dump(mode="json", exclude={"contract_sha256"})
        )
        if self.contract_sha256 != expected:
            raise ValueError("contract_sha256 does not match reconciliation contract")
        return self


class GenerationReconciliationRecord(_FrozenContract):
    """Append-only resolution fact; it never erases the original UNKNOWN error."""

    version: Literal["generation-reconciliation-record-v1"] = (
        "generation-reconciliation-record-v1"
    )
    record_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    contract_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    unknown_job_snapshot_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    job_lineage_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    generation_job_id: str = Field(min_length=1, max_length=120)
    project_id: str = Field(min_length=1, max_length=120)
    run_id: str = Field(min_length=1, max_length=120)
    source_revision: int = Field(ge=1)
    adapter: Literal["eleven_music", "minimax_music", "mureka_music", "stable_audio", "sunoapi_org"]
    provider: Literal["elevenlabs", "minimax", "mureka", "stability", "sunoapi_org"]
    model_id: Literal["music_v2", "music-3.0", "music-2.6", "auto", "stable-audio-3", "V4", "V4_5", "V4_5PLUS", "V4_5ALL", "V5", "V5_5"]
    output_format: Literal[
        "mp3_48000_192",
        "mp3_48000_320",
        "mp3_44100_256",
        "mp3",
        "wav",
        "provider_original",
    ]
    request_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    payload_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    local_idempotency_key_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    provider_result_id: str | None = Field(default=None, min_length=1, max_length=500)
    original_unknown_error: UnknownSubmissionErrorSnapshot
    resolution: ReconciliationResolution
    resolved_at: datetime
    take_id: str | None = Field(default=None, max_length=120)
    filename: str | None = Field(default=None, max_length=500)
    file_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    file_size_bytes: int | None = Field(default=None, ge=1)
    physical_file_verification: Literal["AUDIO_ASSET_STORE_VERIFIED"] | None = None
    user_confirmed_no_result: bool | None = None
    confirmation_method: Literal["PROVIDER_CONSOLE"] | None = None
    take_origin: Literal["manual_reconciliation"] | None = None
    blind_retry_allowed: Literal[False] = False
    automatic_retry_requests: Literal[0] = 0
    original_authorization_reusable: Literal[False] = False
    new_generation_requires_new_job: Literal[True] = True
    new_generation_requires_new_authorization: Literal[True] = True
    credential_reads: Literal[0] = 0
    repository_writes: Literal[0] = 0
    external_requests: Literal[0] = 0
    evidence_boundary: str = Field(min_length=3, max_length=1200)

    @model_validator(mode="after")
    def resolution_shape_and_hash_are_consistent(self) -> "GenerationReconciliationRecord":
        if not _is_aware(self.resolved_at):
            raise ValueError("resolved_at must be timezone-aware")
        manual_fields = (
            self.take_id,
            self.filename,
            self.file_sha256,
            self.file_size_bytes,
            self.physical_file_verification,
            self.take_origin,
        )
        if self.resolution == "MANUAL_AUDIO_IMPORT":
            if any(value is None for value in manual_fields):
                raise ValueError("manual reconciliation requires complete physical Take evidence")
            if self.user_confirmed_no_result is not None or self.confirmation_method is not None:
                raise ValueError("manual import cannot also claim no provider result")
        else:
            if any(value is not None for value in manual_fields):
                raise ValueError("no-result confirmation cannot contain Take/file evidence")
            if self.user_confirmed_no_result is not True:
                raise ValueError("no-result resolution requires explicit user confirmation")
            if self.confirmation_method != "PROVIDER_CONSOLE":
                raise ValueError("no-result resolution requires Provider console confirmation")
        expected = _canonical_sha256(
            self.model_dump(mode="json", exclude={"record_sha256"})
        )
        if self.record_sha256 != expected:
            raise ValueError("record_sha256 does not match reconciliation record")
        return self


def _strict_unknown_job(job: ModelPayload) -> _JobFacts:
    try:
        current = _JobFacts.model_validate(
            _model_payload(job, code="RECONCILIATION_JOB_INVALID")
        )
    except ValueError as exc:
        raise GenerationReconciliationError(
            "generation job failed strict validation",
            code="RECONCILIATION_JOB_INVALID",
        ) from exc
    if current.status != "UNKNOWN_SUBMISSION":
        raise GenerationReconciliationError(
            "only UNKNOWN_SUBMISSION jobs can enter reconciliation",
            code="RECONCILIATION_REQUIRES_UNKNOWN_SUBMISSION",
        )
    if current.error is None or not current.error.ambiguous_submission:
        raise GenerationReconciliationError(
            "UNKNOWN_SUBMISSION must preserve an ambiguous original error",
            code="RECONCILIATION_UNKNOWN_ERROR_MISSING",
        )
    if current.submitted_at is None:
        raise GenerationReconciliationError(
            "UNKNOWN_SUBMISSION is missing its provider submission timestamp",
            code="RECONCILIATION_SUBMISSION_FACT_MISSING",
        )
    expected_provider = {
        "eleven_music": "elevenlabs",
        "minimax_music": "minimax",
        "mureka_music": "mureka",
        "stable_audio": "stability",
        "sunoapi_org": "sunoapi_org",
    }[current.adapter]
    if current.provider != expected_provider:
        raise GenerationReconciliationError(
            "generation adapter/provider lineage is inconsistent",
            code="RECONCILIATION_PROVIDER_LINEAGE_MISMATCH",
        )
    allowed_models = {
        "eleven_music": {"music_v2"},
        "minimax_music": {"music-3.0", "music-2.6"},
        "mureka_music": {"auto"},
        "stable_audio": {"stable-audio-3"},
        "sunoapi_org": {"V4", "V4_5", "V4_5PLUS", "V4_5ALL", "V5", "V5_5"},
    }[current.adapter]
    if current.model_id not in allowed_models:
        raise GenerationReconciliationError(
            "generation adapter/model lineage is inconsistent",
            code="RECONCILIATION_MODEL_LINEAGE_MISMATCH",
        )
    if _canonical_sha256(current.request_payload) != current.payload_sha256:
        raise GenerationReconciliationError(
            "frozen provider payload hash does not match the job",
            code="RECONCILIATION_PAYLOAD_HASH_MISMATCH",
        )
    return current


def _error_snapshot(job: _JobFacts) -> UnknownSubmissionErrorSnapshot:
    assert job.error is not None
    payload: dict[str, object] = {
        "code": job.error.code,
        "message": job.error.message,
        "ambiguous_submission": True,
    }
    payload["error_sha256"] = _canonical_sha256(payload)
    return UnknownSubmissionErrorSnapshot.model_validate(payload)


def build_unknown_submission_reconciliation(
    job: ModelPayload,
) -> UnknownSubmissionReconciliation:
    """Build a deterministic, zero-call reconciliation view from frozen Job facts."""

    current = _strict_unknown_job(job)
    lineage = _job_lineage_payload(current)
    payload: dict[str, Any] = {
        "version": "unknown-submission-reconciliation-v1",
        "unknown_job_snapshot_sha256": _canonical_sha256(
            _model_payload(job, code="RECONCILIATION_JOB_INVALID")
        ),
        "job_lineage_sha256": _canonical_sha256(lineage),
        **lineage,
        "submitted_at": current.submitted_at,
        "unknown_completed_at": current.completed_at,
        "provider_result_id": current.provider_song_id,
        "quarantine_path": current.quarantine_path,
        "original_unknown_error": _error_snapshot(current).model_dump(mode="json"),
        "provider_lookup_capability": (
            "GET_ONLY_KNOWN_TASK"
            if current.adapter in {"mureka_music", "sunoapi_org"}
            and current.provider_song_id
            else "USER_TASK_ID_REQUIRED"
            if current.adapter == "sunoapi_org"
            else "NOT_INTEGRATED"
        ),
        "provider_lookup_external_requests": 0,
        "provider_console_review_required": True,
        "provider_result_reference_available": bool(current.provider_song_id),
        "quarantined_file_available": bool(current.quarantine_path),
        "allowed_actions": _expected_actions(
            current.quarantine_path,
            adapter=current.adapter,
            provider_result_id=current.provider_song_id,
        ),
        "forbidden_actions": (
            "AUTOMATIC_PROVIDER_QUERY",
            "AUTOMATIC_RETRY",
            "REUSE_ORIGINAL_AUTHORIZATION",
            "CLAIM_NO_CHARGE",
        ),
        "blind_retry_allowed": False,
        "automatic_retry_requests": 0,
        "new_generation_requires_new_job": True,
        "new_generation_requires_new_authorization": True,
        "credential_reads": 0,
        "repository_writes": 0,
        "external_requests": 0,
        "effect_boundary": (
            "只读本地对账合同：Mureka 只允许通过已经持久化的原任务号执行 GET 查单与下载；"
            "不声明未扣费，不重提原请求，也不允许用单个文件冒充两个计费输出。"
            if current.adapter == "mureka_music"
            else
            "只读本地对账合同：SunoAPI.org 只允许补录已经存在的平台任务号，"
            "再通过原任务执行 GET 查单与下载；不声明未扣费，不重提原请求，"
            "也不允许用单个文件冒充两个付费输出。"
            if current.adapter == "sunoapi_org"
            else "只读本地对账合同：未接入 Provider 查单，不声明未扣费，不重提原请求；"
            "仅允许控制台核对、导入已有音频或确认未发现结果。"
        ),
    }
    payload["contract_sha256"] = _canonical_sha256(payload)
    return UnknownSubmissionReconciliation.model_validate(payload)


def assert_unknown_submission_reconciliation_integrity(
    reconciliation: UnknownSubmissionReconciliation,
    *,
    current_job: ModelPayload | None = None,
) -> None:
    """Revalidate the contract and optionally bind it to the current UNKNOWN Job."""

    try:
        frozen = UnknownSubmissionReconciliation.model_validate(
            reconciliation.model_dump(mode="json")
        )
    except ValueError as exc:
        raise GenerationReconciliationError(
            "reconciliation contract failed integrity validation",
            code="RECONCILIATION_CONTRACT_TAMPERED",
        ) from exc
    if current_job is None:
        return
    expected = build_unknown_submission_reconciliation(current_job)
    if frozen != expected:
        raise GenerationReconciliationError(
            "generation job changed after reconciliation was frozen",
            code="RECONCILIATION_JOB_SNAPSHOT_STALE",
        )


def assert_reconciliation_repository_context(
    reconciliation: UnknownSubmissionReconciliation,
    *,
    repository_project_id: str,
    resolved_run_id: str,
) -> None:
    """Validate service-resolved aggregate lineage; these are never API inputs."""

    assert_unknown_submission_reconciliation_integrity(reconciliation)
    if repository_project_id != reconciliation.project_id:
        raise GenerationReconciliationError(
            "generation job is registered under a different project",
            code="RECONCILIATION_PROJECT_LINEAGE_MISMATCH",
        )
    if resolved_run_id != reconciliation.run_id:
        raise GenerationReconciliationError(
            "generation job points to a different direction run",
            code="RECONCILIATION_RUN_LINEAGE_MISMATCH",
        )


def reject_unknown_submission_blind_retry(job: ModelPayload) -> None:
    """Hard guard for every claim/execute route that could submit a provider request."""

    payload = _model_payload(job, code="RECONCILIATION_JOB_INVALID")
    if payload.get("status") == "UNKNOWN_SUBMISSION":
        raise GenerationReconciliationError(
            "UNKNOWN_SUBMISSION cannot be retried; reconcile it or create a new authorized job",
            code="UNKNOWN_SUBMISSION_BLIND_RETRY_FORBIDDEN",
        )


def _validate_record_set(
    records: Sequence[GenerationReconciliationRecord],
) -> tuple[GenerationReconciliationRecord, ...]:
    validated: list[GenerationReconciliationRecord] = []
    for record in records:
        try:
            validated.append(
                GenerationReconciliationRecord.model_validate(
                    record.model_dump(mode="json")
                )
            )
        except ValueError as exc:
            raise GenerationReconciliationError(
                "existing reconciliation record failed integrity validation",
                code="RECONCILIATION_EXISTING_RECORD_TAMPERED",
            ) from exc
    return tuple(validated)


def _base_record_payload(
    reconciliation: UnknownSubmissionReconciliation,
) -> dict[str, Any]:
    return {
        "version": "generation-reconciliation-record-v1",
        "contract_sha256": reconciliation.contract_sha256,
        "unknown_job_snapshot_sha256": reconciliation.unknown_job_snapshot_sha256,
        "job_lineage_sha256": reconciliation.job_lineage_sha256,
        "generation_job_id": reconciliation.generation_job_id,
        "project_id": reconciliation.project_id,
        "run_id": reconciliation.run_id,
        "source_revision": reconciliation.source_revision,
        "adapter": reconciliation.adapter,
        "provider": reconciliation.provider,
        "model_id": reconciliation.model_id,
        "output_format": reconciliation.output_format,
        "request_sha256": reconciliation.request_sha256,
        "payload_sha256": reconciliation.payload_sha256,
        "local_idempotency_key_hash": reconciliation.local_idempotency_key_hash,
        "provider_result_id": reconciliation.provider_result_id,
        "original_unknown_error": reconciliation.original_unknown_error.model_dump(
            mode="json"
        ),
        "blind_retry_allowed": False,
        "automatic_retry_requests": 0,
        "original_authorization_reusable": False,
        "new_generation_requires_new_job": True,
        "new_generation_requires_new_authorization": True,
        "credential_reads": 0,
        "repository_writes": 0,
        "external_requests": 0,
    }


def _validate_resolution_time(
    reconciliation: UnknownSubmissionReconciliation,
    resolved_at: datetime,
) -> None:
    if not _is_aware(resolved_at):
        raise GenerationReconciliationError(
            "reconciliation timestamp must be timezone-aware",
            code="RECONCILIATION_TIMESTAMP_INVALID",
        )
    if resolved_at < reconciliation.submitted_at:
        raise GenerationReconciliationError(
            "reconciliation cannot precede the provider submission",
            code="RECONCILIATION_TIMESTAMP_PRECEDES_SUBMISSION",
        )


def build_manual_reconciliation_record(
    *,
    reconciliation: UnknownSubmissionReconciliation,
    current_job: ModelPayload,
    repository_project_id: str,
    resolved_run_id: str,
    take_id: str,
    filename: str,
    content: bytes,
    stored_sha256: str,
    stored_size_bytes: int,
    physical_audio_verified: bool,
    existing_takes: Sequence[ModelPayload],
    existing_records: Sequence[GenerationReconciliationRecord] = (),
    resolved_at: datetime,
) -> GenerationReconciliationRecord:
    """Validate one physical import and freeze its append-only reconciliation fact.

    The service must call ``AudioAssetStore`` first and pass its measured hash and
    size with ``physical_audio_verified=True``.  This pure function recomputes the
    bytes hash, checks aggregate lineage and duplicates, and derives every
    provider/request field from the frozen Job contract.
    """

    assert_unknown_submission_reconciliation_integrity(
        reconciliation,
        current_job=current_job,
    )
    assert_reconciliation_repository_context(
        reconciliation,
        repository_project_id=repository_project_id,
        resolved_run_id=resolved_run_id,
    )
    _validate_resolution_time(reconciliation, resolved_at)
    if not take_id.strip():
        raise GenerationReconciliationError(
            "reconciled take id cannot be empty",
            code="RECONCILIATION_TAKE_ID_REQUIRED",
        )
    if not filename.strip():
        raise GenerationReconciliationError(
            "reconciled filename cannot be empty",
            code="RECONCILIATION_FILENAME_REQUIRED",
        )
    if not content:
        raise GenerationReconciliationError(
            "reconciliation requires a non-empty audio file",
            code="RECONCILIATION_FILE_EMPTY",
        )
    if physical_audio_verified is not True:
        raise GenerationReconciliationError(
            "audio must pass AudioAssetStore physical validation before reconciliation",
            code="RECONCILIATION_PHYSICAL_AUDIO_NOT_VERIFIED",
        )
    content_sha256 = hashlib.sha256(content).hexdigest()
    if stored_sha256 != content_sha256:
        raise GenerationReconciliationError(
            "stored audio hash does not match uploaded bytes",
            code="RECONCILIATION_FILE_HASH_MISMATCH",
        )
    if stored_size_bytes != len(content):
        raise GenerationReconciliationError(
            "stored audio size does not match uploaded bytes",
            code="RECONCILIATION_FILE_SIZE_MISMATCH",
        )

    for raw_take in existing_takes:
        try:
            take = _TakeFacts.model_validate(
                _model_payload(raw_take, code="RECONCILIATION_EXISTING_TAKE_INVALID")
            )
        except ValueError as exc:
            raise GenerationReconciliationError(
                "existing Take failed lineage validation",
                code="RECONCILIATION_EXISTING_TAKE_INVALID",
            ) from exc
        if take.id == take_id:
            raise GenerationReconciliationError(
                "reconciled take id already exists",
                code="RECONCILIATION_TAKE_ID_DUPLICATE",
            )
        if take.sha256 == content_sha256:
            raise GenerationReconciliationError(
                "this physical audio file is already attached",
                code="RECONCILIATION_FILE_DUPLICATE",
            )
        if take.generation_job_id == reconciliation.generation_job_id:
            raise GenerationReconciliationError(
                "this generation job is already bound to a Take",
                code="RECONCILIATION_JOB_ALREADY_HAS_TAKE",
            )
        if (
            reconciliation.provider_result_id is not None
            and take.provider_job_id == reconciliation.provider_result_id
        ):
            raise GenerationReconciliationError(
                "this Provider result is already bound to a Take",
                code="RECONCILIATION_PROVIDER_RESULT_DUPLICATE",
            )

    records = _validate_record_set(existing_records)
    for record in records:
        if record.generation_job_id == reconciliation.generation_job_id:
            raise GenerationReconciliationError(
                "this UNKNOWN submission already has a reconciliation record",
                code="RECONCILIATION_JOB_ALREADY_RESOLVED",
            )
        if record.file_sha256 == content_sha256:
            raise GenerationReconciliationError(
                "this physical file already appears in reconciliation history",
                code="RECONCILIATION_FILE_DUPLICATE",
            )

    payload = {
        **_base_record_payload(reconciliation),
        "resolution": "MANUAL_AUDIO_IMPORT",
        "resolved_at": resolved_at,
        "take_id": take_id,
        "filename": filename,
        "file_sha256": content_sha256,
        "file_size_bytes": len(content),
        "physical_file_verification": "AUDIO_ASSET_STORE_VERIFIED",
        "user_confirmed_no_result": None,
        "confirmation_method": None,
        "take_origin": "manual_reconciliation",
        "evidence_boundary": (
            "用户导入的物理音频已由 AudioAssetStore 校验并绑定原 UNKNOWN Job；"
            "该事实不证明 Provider 是否曾返回响应，也不抹除原始错误。"
        ),
    }
    payload["record_sha256"] = _canonical_sha256(payload)
    return GenerationReconciliationRecord.model_validate(payload)


def build_no_result_reconciliation_record(
    *,
    reconciliation: UnknownSubmissionReconciliation,
    current_job: ModelPayload,
    repository_project_id: str,
    resolved_run_id: str,
    user_confirmed_no_result: bool,
    existing_records: Sequence[GenerationReconciliationRecord] = (),
    resolved_at: datetime,
) -> GenerationReconciliationRecord:
    """Freeze a user's Provider-console finding without reviving authorization."""

    assert_unknown_submission_reconciliation_integrity(
        reconciliation,
        current_job=current_job,
    )
    assert_reconciliation_repository_context(
        reconciliation,
        repository_project_id=repository_project_id,
        resolved_run_id=resolved_run_id,
    )
    _validate_resolution_time(reconciliation, resolved_at)
    if user_confirmed_no_result is not True:
        raise GenerationReconciliationError(
            "no-result resolution requires explicit Provider-console confirmation",
            code="RECONCILIATION_NO_RESULT_CONFIRMATION_REQUIRED",
        )
    records = _validate_record_set(existing_records)
    if any(
        record.generation_job_id == reconciliation.generation_job_id
        for record in records
    ):
        raise GenerationReconciliationError(
            "this UNKNOWN submission already has a reconciliation record",
            code="RECONCILIATION_JOB_ALREADY_RESOLVED",
        )
    payload = {
        **_base_record_payload(reconciliation),
        "resolution": "PROVIDER_RESULT_NOT_FOUND",
        "resolved_at": resolved_at,
        "take_id": None,
        "filename": None,
        "file_sha256": None,
        "file_size_bytes": None,
        "physical_file_verification": None,
        "user_confirmed_no_result": True,
        "confirmation_method": "PROVIDER_CONSOLE",
        "take_origin": None,
        "evidence_boundary": (
            "仅记录用户在 Provider 控制台未发现结果；不声明未扣费。"
            "若再次生成，必须创建新 Job 并重新授权。"
        ),
    }
    payload["record_sha256"] = _canonical_sha256(payload)
    return GenerationReconciliationRecord.model_validate(payload)


def assert_generation_reconciliation_record_integrity(
    record: GenerationReconciliationRecord,
) -> None:
    try:
        GenerationReconciliationRecord.model_validate(record.model_dump(mode="json"))
    except ValueError as exc:
        raise GenerationReconciliationError(
            "generation reconciliation record failed integrity validation",
            code="RECONCILIATION_RECORD_TAMPERED",
        ) from exc


def manual_reconciliation_take_fields(
    record: GenerationReconciliationRecord,
) -> dict[str, object]:
    """Return the only legal Job-derived fields for the reconciled Take."""

    assert_generation_reconciliation_record_integrity(record)
    if record.resolution != "MANUAL_AUDIO_IMPORT":
        raise GenerationReconciliationError(
            "a no-result record cannot create a Take",
            code="RECONCILIATION_RECORD_HAS_NO_TAKE",
        )
    return {
        "id": record.take_id,
        "project_id": record.project_id,
        "run_id": record.run_id,
        "filename": record.filename,
        "sha256": record.file_sha256,
        "size_bytes": record.file_size_bytes,
        "provider": record.provider,
        "provider_job_id": record.provider_result_id,
        "origin": "manual_reconciliation",
        "generation_job_id": record.generation_job_id,
        "adapter": record.adapter,
        "model_id": record.model_id,
        "output_format": record.output_format,
        "request_sha256": record.request_sha256,
    }


def assert_manual_reconciliation_take_lineage(
    record: GenerationReconciliationRecord,
    take: ModelPayload,
) -> None:
    """Validate the persisted Take after the service's atomic attach mutation."""

    actual = _model_payload(
        take,
        code="RECONCILIATION_TAKE_LINEAGE_MISMATCH",
    )
    expected = manual_reconciliation_take_fields(record)
    mismatched = [
        key for key, value in expected.items() if actual.get(key) != value
    ]
    if mismatched:
        raise GenerationReconciliationError(
            "reconciled Take lineage does not match: " + ", ".join(mismatched),
            code="RECONCILIATION_TAKE_LINEAGE_MISMATCH",
        )


__all__ = [
    "GenerationReconciliationError",
    "GenerationReconciliationRecord",
    "ReconciliationAction",
    "ReconciliationForbiddenAction",
    "ReconciliationResolution",
    "UnknownSubmissionErrorSnapshot",
    "UnknownSubmissionReconciliation",
    "assert_generation_reconciliation_record_integrity",
    "assert_manual_reconciliation_take_lineage",
    "assert_reconciliation_repository_context",
    "assert_unknown_submission_reconciliation_integrity",
    "build_manual_reconciliation_record",
    "build_no_result_reconciliation_record",
    "build_unknown_submission_reconciliation",
    "manual_reconciliation_take_fields",
    "reject_unknown_submission_blind_retry",
]
