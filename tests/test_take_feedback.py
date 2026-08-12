from __future__ import annotations

import hashlib
import json
from typing import Any

import pytest
from pydantic import ValidationError

from app.backend.music_director.take_feedback import (
    TakeFeedbackJointRevisionBasis,
    TakeFeedbackRevisionBasis,
    TakeFeedbackSelection,
    build_take_feedback_proposal,
    combine_take_feedback_revision_basis,
    select_take_feedback_experiment,
)


def _canonical_sha256(payload: dict[str, Any]) -> str:
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _evaluated_take() -> dict[str, Any]:
    return {
        "id": "take-1",
        "project_id": "project-1",
        "run_id": "run-1",
        "sha256": "a" * 64,
        "evaluation": {
            "score": 3,
            "favorite": False,
            "reason": "副歌有记忆点，但整体太平，情绪不够饱满",
            "created_at": "2026-08-10T00:00:00Z",
        },
    }


def _proposal(take: dict[str, Any]):
    return build_take_feedback_proposal(
        take=take,
        expected_project_id="project-1",
        expected_run_id="run-1",
        vocal_status="required",
    )


def test_legacy_fixed_selection_payload_remains_accepted_and_serializes_unchanged() -> None:
    take = _evaluated_take()
    proposal = _proposal(take)
    legacy_payload = {
        "proposal_sha256": proposal.proposal_sha256,
        "selected_experiment_ids": [proposal.experiments[0].id],
    }

    selection = TakeFeedbackSelection.model_validate(legacy_payload)

    assert selection.custom_instruction is None
    assert selection.model_dump(mode="json") == legacy_payload
    basis = select_take_feedback_experiment(
        proposal,
        selection,
        current_take=take,
    )
    assert basis.selected_experiment == proposal.experiments[0]
    assert basis.selection_sha256 is not None


def test_selection_requires_exactly_one_fixed_or_custom_path() -> None:
    proposal_hash = "f" * 64

    with pytest.raises(ValidationError, match="exactly one fixed feedback experiment"):
        TakeFeedbackSelection(proposal_sha256=proposal_hash)
    with pytest.raises(ValidationError, match="exactly one fixed feedback experiment"):
        TakeFeedbackSelection(
            proposal_sha256=proposal_hash,
            selected_experiment_ids=("dynamic-section-contrast",),
            custom_instruction="只改变副歌进入时的能量落差",
        )
    with pytest.raises(ValidationError):
        TakeFeedbackSelection(
            proposal_sha256=proposal_hash,
            selected_experiment_ids=("dynamic-section-contrast", "harmonic-turn"),
        )
    with pytest.raises(ValidationError):
        TakeFeedbackSelection(
            proposal_sha256=proposal_hash,
            custom_instruction="太短",
        )


def test_custom_instruction_compiles_deterministically_and_hashes_the_exact_text() -> None:
    take = _evaluated_take()
    proposal = _proposal(take)
    instruction = "保留副歌旋律与钢琴动机。\n只把主歌到副歌的能量层次拉开，不改写歌词。"
    selection = TakeFeedbackSelection(
        proposal_sha256=proposal.proposal_sha256,
        custom_instruction=instruction,
    )

    first = select_take_feedback_experiment(
        proposal,
        selection,
        current_take=take,
    )
    second = select_take_feedback_experiment(
        proposal,
        selection,
        current_take=take,
    )

    experiment = first.selected_experiment
    assert first == second
    assert experiment.id == "custom-user-instruction"
    assert experiment.title == "自定义实验 · 按你的原话修改"
    assert experiment.difference_dimension == "custom_user_instruction"
    assert experiment.change == (instruction,)
    assert any("保留父版本其余创作决定" in item for item in experiment.preserve)
    assert "待验证" in experiment.hypothesis
    assert "未验证" in experiment.listening_question
    assert first.selection_sha256 == _canonical_sha256(
        {
            "proposal_sha256": proposal.proposal_sha256,
            "selected_experiment_ids": [],
            "custom_instruction": instruction,
        }
    )

    changed = select_take_feedback_experiment(
        proposal,
        TakeFeedbackSelection(
            proposal_sha256=proposal.proposal_sha256,
            custom_instruction=instruction + "只改这一处。",
        ),
        current_take=take,
    )
    assert changed.selected_experiment.id == experiment.id
    assert changed.selected_experiment.title == experiment.title
    assert changed.selection_sha256 != first.selection_sha256
    assert changed.revision_basis_sha256 != first.revision_basis_sha256

    tampered_payload = first.model_dump(mode="json")
    tampered_payload["selected_experiment"]["change"] = [instruction + "偷偷增加改动"]
    with pytest.raises(ValidationError, match="selection_sha256"):
        TakeFeedbackRevisionBasis.model_validate(tampered_payload)


def test_historical_basis_without_selection_hash_loads_and_keeps_its_hash_shape() -> None:
    take = _evaluated_take()
    proposal = _proposal(take)
    current = select_take_feedback_experiment(
        proposal,
        TakeFeedbackSelection(
            proposal_sha256=proposal.proposal_sha256,
            selected_experiment_ids=(proposal.experiments[0].id,),
        ),
        current_take=take,
    )
    legacy_payload = current.model_dump(mode="json")
    legacy_payload.pop("selection_sha256")
    legacy_payload.pop("revision_basis_sha256")
    legacy_payload["revision_basis_sha256"] = _canonical_sha256(legacy_payload)

    restored = TakeFeedbackRevisionBasis.model_validate(legacy_payload)

    assert restored.selection_sha256 is None
    assert restored.model_dump(mode="json") == legacy_payload
    combined = combine_take_feedback_revision_basis(
        critic_basis=None,
        take_feedback_basis=restored,
    )
    serialized_joint = combined.model_dump(mode="json")
    assert "selection_sha256" not in serialized_joint["take_feedback_basis"]
    assert (
        TakeFeedbackJointRevisionBasis.model_validate(serialized_joint)
        == combined
    )
