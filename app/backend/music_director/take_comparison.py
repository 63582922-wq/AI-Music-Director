"""Auditable, context-local preference evidence for two physical Takes.

This module performs no repository writes, model calls, credential reads, or
music generation.  It records only what the user actually chose after being
shown two immutable audio files; it does not infer why either version is
objectively better and it does not turn one comparison into a global taste
profile.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from datetime import datetime, timedelta, timezone
from typing import Any, Literal, TypeAlias

from pydantic import BaseModel, ConfigDict, Field, model_validator
from pydantic_core import to_jsonable_python


ModelPayload: TypeAlias = BaseModel | Mapping[str, Any]


class TakeComparisonContractError(ValueError):
    """Stable validation failure for the pairwise listening contract."""

    def __init__(self, message: str, *, code: str) -> None:
        super().__init__(message)
        self.code = code


class _FrozenStrictModel(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        str_strip_whitespace=True,
    )


class CreateTakeComparisonRequest(_FrozenStrictModel):
    """One explicit preference between exactly two Takes shown together."""

    candidate_take_ids: tuple[str, ...] = Field(min_length=2, max_length=2)
    selected_take_id: str = Field(min_length=1, max_length=120)
    reason: str = Field(min_length=3, max_length=2000)

    @model_validator(mode="after")
    def candidates_are_distinct_and_selection_is_in_pair(
        self,
    ) -> "CreateTakeComparisonRequest":
        if len(set(self.candidate_take_ids)) != 2:
            raise ValueError("pairwise comparison requires two distinct Takes")
        if self.selected_take_id not in self.candidate_take_ids:
            raise ValueError("selected Take must belong to the compared pair")
        return self


class TakeComparisonCandidateSnapshot(_FrozenStrictModel):
    take_id: str = Field(min_length=1, max_length=120)
    run_id: str = Field(min_length=1, max_length=120)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    provider: str = Field(min_length=1, max_length=120)
    generation_job_id: str | None = Field(default=None, max_length=120)
    adapter: str | None = Field(default=None, max_length=120)
    model_id: str | None = Field(default=None, max_length=120)


def _canonical_sha256(value: Mapping[str, Any]) -> str:
    encoded = json.dumps(
        to_jsonable_python(value),
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _selection_payload(value: "TakeComparisonEvidence") -> dict[str, Any]:
    return {
        "version": value.version,
        "project_id": value.project_id,
        "run_id": value.run_id,
        "candidates": [
            candidate.model_dump(mode="json") for candidate in value.candidates
        ],
        "selected_take_id": value.selected_take_id,
        "preferred_over_take_id": value.preferred_over_take_id,
        "reason": value.reason,
        "source": value.source,
        "preference_boundary": value.preference_boundary,
    }


class TakeComparisonEvidence(_FrozenStrictModel):
    """A user's pairwise choice, bounded to this pair and listening context."""

    version: Literal["take-comparison-v1"] = "take-comparison-v1"
    id: str = Field(min_length=1, max_length=120)
    project_id: str = Field(min_length=1, max_length=120)
    run_id: str = Field(min_length=1, max_length=120)
    candidates: tuple[TakeComparisonCandidateSnapshot, ...] = Field(
        min_length=2,
        max_length=2,
    )
    selected_take_id: str = Field(min_length=1, max_length=120)
    preferred_over_take_id: str = Field(min_length=1, max_length=120)
    reason: str = Field(min_length=3, max_length=2000)
    source: Literal["user_pairwise"] = "user_pairwise"
    preference_boundary: Literal["PAIRWISE_CONTEXT_ONLY"] = "PAIRWISE_CONTEXT_ONLY"
    # Stable semantic idempotency key. Event identity and time are deliberately
    # excluded; record_sha256 below protects the complete persisted record.
    selection_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    created_at: datetime
    record_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def lineage_and_hash_are_consistent(self) -> "TakeComparisonEvidence":
        ids = tuple(candidate.take_id for candidate in self.candidates)
        if len(set(ids)) != 2:
            raise ValueError("comparison candidates must be distinct")
        if len({candidate.sha256 for candidate in self.candidates}) != 2:
            raise ValueError("comparison candidates must be different physical audio")
        if any(candidate.run_id != self.run_id for candidate in self.candidates):
            raise ValueError("comparison candidates must belong to the frozen run")
        generation_job_ids = {
            candidate.generation_job_id for candidate in self.candidates
        }
        if None in generation_job_ids or len(generation_job_ids) != 1:
            raise ValueError(
                "comparison candidates must belong to one identified generation task"
            )
        if self.selected_take_id not in ids:
            raise ValueError("selected Take must belong to the comparison")
        expected_other = ids[1] if ids[0] == self.selected_take_id else ids[0]
        if self.preferred_over_take_id != expected_other:
            raise ValueError("preferred-over Take must be the other candidate")
        if (
            self.created_at.tzinfo is None
            or self.created_at.utcoffset() is None
            or self.created_at.utcoffset() != timedelta(0)
        ):
            raise ValueError("comparison timestamp must be normalized to UTC")
        if self.selection_sha256 != _canonical_sha256(_selection_payload(self)):
            raise ValueError("selection_sha256 does not match the pairwise evidence")
        expected_record_hash = _canonical_sha256(
            self.model_dump(mode="json", exclude={"record_sha256"})
        )
        if self.record_sha256 != expected_record_hash:
            raise ValueError("record_sha256 does not match the persisted evidence")
        return self


class _TakeFacts(BaseModel):
    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)

    id: str
    project_id: str
    run_id: str
    sha256: str
    provider: str
    generation_job_id: str | None = None
    adapter: str | None = None
    model_id: str | None = None


def _take_facts(value: ModelPayload) -> _TakeFacts:
    if isinstance(value, BaseModel):
        payload = value.model_dump(mode="json")
    elif isinstance(value, Mapping):
        payload = dict(to_jsonable_python(value))
    else:
        raise TakeComparisonContractError(
            "comparison candidate must be a Take model or mapping",
            code="TAKE_COMPARISON_CANDIDATE_INVALID",
        )
    try:
        return _TakeFacts.model_validate(payload)
    except ValueError as exc:
        raise TakeComparisonContractError(
            "comparison candidate failed validation",
            code="TAKE_COMPARISON_CANDIDATE_INVALID",
        ) from exc


def build_take_comparison_evidence(
    *,
    evidence_id: str,
    project_id: str,
    request: CreateTakeComparisonRequest,
    candidate_takes: Sequence[ModelPayload],
    created_at: datetime,
) -> TakeComparisonEvidence:
    """Freeze one exact pairwise choice without performing any I/O."""

    if len(candidate_takes) != 2:
        raise TakeComparisonContractError(
            "pairwise comparison requires exactly two Takes",
            code="TAKE_COMPARISON_PAIR_REQUIRED",
        )
    facts = tuple(_take_facts(take) for take in candidate_takes)
    if tuple(item.id for item in facts) != request.candidate_take_ids:
        raise TakeComparisonContractError(
            "comparison candidates do not match the requested order",
            code="TAKE_COMPARISON_CANDIDATE_MISMATCH",
        )
    if any(item.project_id != project_id for item in facts):
        raise TakeComparisonContractError(
            "comparison candidate belongs to another project",
            code="TAKE_COMPARISON_PROJECT_MISMATCH",
        )
    run_ids = {item.run_id for item in facts}
    if len(run_ids) != 1:
        raise TakeComparisonContractError(
            "comparison candidates must belong to the same creative run",
            code="TAKE_COMPARISON_RUN_MISMATCH",
        )
    generation_job_ids = {item.generation_job_id for item in facts}
    if None in generation_job_ids or len(generation_job_ids) != 1:
        raise TakeComparisonContractError(
            "comparison candidates must belong to one identified generation task",
            code="TAKE_COMPARISON_JOB_MISMATCH",
        )
    if len({item.sha256 for item in facts}) != 2:
        raise TakeComparisonContractError(
            "pairwise comparison requires two different physical audio files",
            code="TAKE_COMPARISON_AUDIO_DUPLICATE",
        )
    try:
        snapshots = tuple(
            TakeComparisonCandidateSnapshot(
                take_id=item.id,
                run_id=item.run_id,
                sha256=item.sha256,
                provider=item.provider,
                generation_job_id=item.generation_job_id,
                adapter=item.adapter,
                model_id=item.model_id,
            )
            for item in facts
        )
    except ValueError as exc:
        raise TakeComparisonContractError(
            "comparison candidate snapshot failed validation",
            code="TAKE_COMPARISON_CANDIDATE_INVALID",
        ) from exc
    other_take_id = next(
        item.id for item in facts if item.id != request.selected_take_id
    )
    if created_at.tzinfo is None or created_at.utcoffset() is None:
        raise TakeComparisonContractError(
            "comparison timestamp must include a timezone",
            code="TAKE_COMPARISON_TIME_INVALID",
        )
    normalized_created_at = created_at.astimezone(timezone.utc)
    payload: dict[str, Any] = {
        "version": "take-comparison-v1",
        "id": evidence_id,
        "project_id": project_id,
        "run_id": facts[0].run_id,
        "candidates": [item.model_dump(mode="json") for item in snapshots],
        "selected_take_id": request.selected_take_id,
        "preferred_over_take_id": other_take_id,
        "reason": request.reason,
        "source": "user_pairwise",
        "preference_boundary": "PAIRWISE_CONTEXT_ONLY",
        "created_at": normalized_created_at,
    }
    payload["selection_sha256"] = _canonical_sha256(
        {
            key: value
            for key, value in payload.items()
            if key not in {"id", "created_at"}
        }
    )
    payload["record_sha256"] = _canonical_sha256(payload)
    try:
        return TakeComparisonEvidence.model_validate(payload)
    except ValueError as exc:
        raise TakeComparisonContractError(
            "pairwise evidence failed final integrity validation",
            code="TAKE_COMPARISON_EVIDENCE_INVALID",
        ) from exc


__all__ = [
    "CreateTakeComparisonRequest",
    "TakeComparisonCandidateSnapshot",
    "TakeComparisonContractError",
    "TakeComparisonEvidence",
    "build_take_comparison_evidence",
]
