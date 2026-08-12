"""Deterministic listening-feedback contracts for one evaluated physical Take.

This module deliberately performs no repository writes, credential reads, model
calls, or music generation.  It turns one frozen user evaluation into mutually
exclusive hypotheses.  A hypothesis remains unverified even after the user
selects it; selection only authorizes one controlled variable for a later text
revision preflight.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from datetime import datetime
from typing import Any, Literal, TypeAlias

from pydantic import BaseModel, ConfigDict, Field, model_validator
from pydantic_core import to_jsonable_python


FeedbackExperimentDimension = Literal[
    "dynamic_section_contrast",
    "harmonic_turn",
    "vocal_dramatic_arc",
    "rhythmic_articulation",
    "custom_user_instruction",
]
UnresolvedCauseDimension = Literal[
    "melody",
    "harmony",
    "arrangement",
    "vocal",
    "production",
]
VocalDecision = Literal["required", "forbidden", "undecided"]
ModelPayload: TypeAlias = BaseModel | Mapping[str, Any]


class TakeFeedbackContractError(ValueError):
    """Stable, side-effect-free validation failure for the feedback contract."""

    def __init__(self, message: str, *, code: str) -> None:
        super().__init__(message)
        self.code = code


class _FrozenStrictModel(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        str_strip_whitespace=True,
    )


class TakeFeedbackEvaluationSnapshot(_FrozenStrictModel):
    score: int = Field(ge=1, le=5)
    favorite: bool = False
    reason: str = Field(min_length=3, max_length=2000)
    created_at: datetime


class CriticRevisionBasisSnapshot(_FrozenStrictModel):
    parent_overall_score: int = Field(ge=0, le=100)
    strengths_to_preserve: tuple[str, ...]
    risks_to_resolve: tuple[str, ...]
    next_actions_to_apply: tuple[str, ...]
    user_instruction: str | None = None


class _TakeFacts(BaseModel):
    """Only facts feedback may consume; the full Take still remains hash-bound."""

    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)

    id: str
    project_id: str
    run_id: str
    sha256: str
    evaluation: TakeFeedbackEvaluationSnapshot | None = None


def _model_payload(value: ModelPayload, *, code: str) -> dict[str, Any]:
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if isinstance(value, Mapping):
        return dict(to_jsonable_python(value))
    raise TakeFeedbackContractError(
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


def _is_sha256(value: str) -> bool:
    return len(value) == 64 and all(character in "0123456789abcdef" for character in value)


class TakeFeedbackExperiment(_FrozenStrictModel):
    """One controlled next-version experiment; alternatives must not be merged."""

    id: str = Field(pattern=r"^[a-z0-9]+(?:-[a-z0-9]+)*$", max_length=80)
    title: str = Field(min_length=3, max_length=120)
    mutual_exclusion_group: Literal["next_version_controlled_variable"] = (
        "next_version_controlled_variable"
    )
    difference_dimension: FeedbackExperimentDimension
    hypothesis: str = Field(min_length=3, max_length=600)
    preserve: tuple[str, ...] = Field(min_length=1, max_length=8)
    change: tuple[str, ...] = Field(min_length=1, max_length=8)
    listening_question: str = Field(min_length=3, max_length=400)
    evidence_status: Literal["UNVERIFIED_HYPOTHESIS"] = "UNVERIFIED_HYPOTHESIS"
    causal_claim_confirmed: Literal[False] = False


class TakeFeedbackProposal(_FrozenStrictModel):
    """Zero-call proposal frozen to one evaluated, physical Take snapshot."""

    version: Literal["take-feedback-proposal-v1"] = "take-feedback-proposal-v1"
    proposal_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    project_id: str = Field(min_length=1, max_length=120)
    run_id: str = Field(min_length=1, max_length=120)
    take_id: str = Field(min_length=1, max_length=120)
    take_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    take_snapshot_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    evaluation: TakeFeedbackEvaluationSnapshot
    evaluation_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    source_binding_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    vocal_status: VocalDecision
    confirmed_user_observation: str = Field(min_length=3, max_length=2000)
    attribution_boundary: Literal["USER_OBSERVATION_ONLY"] = "USER_OBSERVATION_ONLY"
    unresolved_cause_dimensions: tuple[UnresolvedCauseDimension, ...] = Field(
        min_length=4,
        max_length=5,
    )
    experiments: tuple[TakeFeedbackExperiment, ...] = Field(min_length=2, max_length=3)
    selection_rule: Literal["EXACTLY_ONE_EXPERIMENT_REQUIRED"] = (
        "EXACTLY_ONE_EXPERIMENT_REQUIRED"
    )
    effect_boundary: str = Field(min_length=3, max_length=1200)
    credential_reads: Literal[0] = 0
    repository_writes: Literal[0] = 0
    external_requests: Literal[0] = 0
    music_generation_authorized: Literal[False] = False

    @model_validator(mode="after")
    def hashes_and_experiments_are_consistent(self) -> "TakeFeedbackProposal":
        expected_evaluation_hash = _canonical_sha256(
            self.evaluation.model_dump(mode="json")
        )
        if self.evaluation_sha256 != expected_evaluation_hash:
            raise ValueError("evaluation_sha256 does not match the frozen evaluation")

        expected_binding_hash = _canonical_sha256(
            {
                "project_id": self.project_id,
                "run_id": self.run_id,
                "take_id": self.take_id,
                "take_sha256": self.take_sha256,
                "take_snapshot_sha256": self.take_snapshot_sha256,
                "evaluation_sha256": self.evaluation_sha256,
            }
        )
        if self.source_binding_sha256 != expected_binding_hash:
            raise ValueError("source_binding_sha256 does not match project/run/take")

        if self.confirmed_user_observation != self.evaluation.reason:
            raise ValueError("confirmed observation must be the user's exact evaluation reason")
        expected_cause_dimensions: tuple[UnresolvedCauseDimension, ...] = (
            ("melody", "harmony", "arrangement", "production")
            if self.vocal_status == "forbidden"
            else ("melody", "harmony", "arrangement", "vocal", "production")
        )
        if self.unresolved_cause_dimensions != expected_cause_dimensions:
            raise ValueError("unresolved cause dimensions must remain explicit and complete")

        experiment_ids = [experiment.id for experiment in self.experiments]
        dimensions = [experiment.difference_dimension for experiment in self.experiments]
        if len(experiment_ids) != len(set(experiment_ids)):
            raise ValueError("feedback experiment ids must be unique")
        if len(dimensions) != len(set(dimensions)):
            raise ValueError("feedback experiments must test different dimensions")
        if any("待验证" not in experiment.hypothesis for experiment in self.experiments):
            raise ValueError("every causal hypothesis must be labelled as unverified")
        if any(experiment.causal_claim_confirmed for experiment in self.experiments):
            raise ValueError("a feedback proposal cannot confirm a causal attribution")

        expected_proposal_hash = _canonical_sha256(
            self.model_dump(mode="json", exclude={"proposal_sha256"})
        )
        if self.proposal_sha256 != expected_proposal_hash:
            raise ValueError("proposal_sha256 does not match the proposal contract")
        return self


class TakeFeedbackSelection(_FrozenStrictModel):
    """A user must select exactly one controlled experiment for one revision."""

    proposal_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    selected_experiment_ids: tuple[str, ...] = Field(default_factory=tuple, max_length=1)
    custom_instruction: str | None = Field(
        default=None,
        min_length=3,
        max_length=2000,
        exclude_if=lambda value: value is None,
    )

    @model_validator(mode="after")
    def exactly_one_revision_path_is_selected(self) -> "TakeFeedbackSelection":
        fixed_selected = len(self.selected_experiment_ids) == 1
        custom_selected = self.custom_instruction is not None
        if fixed_selected == custom_selected:
            raise ValueError(
                "select exactly one fixed feedback experiment or provide one custom instruction"
            )
        return self


class TakeFeedbackRevisionBasis(_FrozenStrictModel):
    """Frozen listening lineage for one, and only one, controlled experiment."""

    basis_type: Literal["take_feedback_selection"] = "take_feedback_selection"
    revision_basis_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    project_id: str
    parent_run_id: str
    take_id: str
    take_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    take_snapshot_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    evaluation_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    source_binding_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    proposal_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    selection_sha256: str | None = Field(
        default=None,
        pattern=r"^[0-9a-f]{64}$",
        exclude_if=lambda value: value is None,
    )
    confirmed_user_observation: str = Field(min_length=3, max_length=2000)
    selected_experiment: TakeFeedbackExperiment
    attribution_boundary: Literal["USER_OBSERVATION_PLUS_UNVERIFIED_HYPOTHESIS"] = (
        "USER_OBSERVATION_PLUS_UNVERIFIED_HYPOTHESIS"
    )
    music_generation_authorized: Literal[False] = False
    credential_reads: Literal[0] = 0
    repository_writes: Literal[0] = 0
    external_requests: Literal[0] = 0

    @model_validator(mode="after")
    def revision_basis_hash_is_consistent(self) -> "TakeFeedbackRevisionBasis":
        if self.selected_experiment.evidence_status != "UNVERIFIED_HYPOTHESIS":
            raise ValueError("selected experiment must remain an unverified hypothesis")
        basis_payload = self.model_dump(
            mode="json",
            exclude={"revision_basis_sha256"},
        )
        if self.selection_sha256 is None:
            # Persisted v1 bases predate selection_sha256. Excluding the absent
            # field preserves their exact append-only hash during load/resume.
            basis_payload.pop("selection_sha256", None)
        else:
            custom_instruction = (
                self.selected_experiment.change[0]
                if self.selected_experiment.id == _CUSTOM_EXPERIMENT_ID
                else None
            )
            expected_selection_hash = _selection_sha256(
                proposal_sha256=self.proposal_sha256,
                selected_experiment_ids=(
                    ()
                    if custom_instruction is not None
                    else (self.selected_experiment.id,)
                ),
                custom_instruction=custom_instruction,
            )
            if self.selection_sha256 != expected_selection_hash:
                raise ValueError("selection_sha256 does not match the frozen selection")
        expected = _canonical_sha256(basis_payload)
        if self.revision_basis_sha256 != expected:
            raise ValueError("revision_basis_sha256 does not match the frozen basis")
        return self


class TakeFeedbackJointRevisionBasis(_FrozenStrictModel):
    """Freezes listening evidence while keeping any text Critic evidence separate."""

    basis_type: Literal["take_feedback_refinement"] = "take_feedback_refinement"
    joint_basis_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    critic_basis: CriticRevisionBasisSnapshot | None = None
    take_feedback_basis: TakeFeedbackRevisionBasis
    execution_instruction: str = Field(min_length=3, max_length=5000)
    evidence_boundary: Literal[
        "TEXT_CRITIC_AND_USER_LISTENING_FEEDBACK_SEPARATE",
        "USER_LISTENING_FEEDBACK_PRIMARY_CRITIC_OPTIONAL",
    ] = "USER_LISTENING_FEEDBACK_PRIMARY_CRITIC_OPTIONAL"
    controlled_variable_rule: Literal[
        "ONLY_SELECTED_FEEDBACK_EXPERIMENT_MAY_CHANGE"
    ] = "ONLY_SELECTED_FEEDBACK_EXPERIMENT_MAY_CHANGE"
    music_generation_authorized: Literal[False] = False
    credential_reads: Literal[0] = 0
    repository_writes: Literal[0] = 0
    external_requests: Literal[0] = 0

    @model_validator(mode="after")
    def joint_basis_hash_is_consistent(self) -> "TakeFeedbackJointRevisionBasis":
        expected_instruction = selected_experiment_instruction(self.take_feedback_basis)
        if self.execution_instruction != expected_instruction:
            raise ValueError("joint basis instruction does not match the selected experiment")
        joint_payload = self.model_dump(
            mode="json",
            exclude={"joint_basis_sha256"},
        )
        if self.take_feedback_basis.selection_sha256 is None:
            # Keep the historical joint hash stable when its nested v1 basis did
            # not yet carry a selection hash.
            nested = joint_payload.get("take_feedback_basis")
            if isinstance(nested, dict):
                nested.pop("selection_sha256", None)
        expected = _canonical_sha256(joint_payload)
        if self.joint_basis_sha256 != expected:
            raise ValueError("joint_basis_sha256 does not match the frozen joint basis")
        return self


# DirectionRun.revision_basis can migrate to this union without weakening the
# existing Critic branch.  The new branch has a distinct basis_type and carries
# the listening evidence separately from Critic's text-only assessment.
RevisionBasis: TypeAlias = CriticRevisionBasisSnapshot | TakeFeedbackJointRevisionBasis


_DEFAULT_PRESERVE = (
    "保留当前作品的核心主题、叙事意图与权利边界",
    "保留用户未明确指出需要改变的歌词或主旋律材料",
)
_CUSTOM_EXPERIMENT_ID = "custom-user-instruction"
_CUSTOM_EXPERIMENT_TITLE = "自定义实验 · 按你的原话修改"


def _selection_sha256(
    *,
    proposal_sha256: str,
    selected_experiment_ids: tuple[str, ...],
    custom_instruction: str | None,
) -> str:
    return _canonical_sha256(
        {
            "proposal_sha256": proposal_sha256,
            "selected_experiment_ids": list(selected_experiment_ids),
            "custom_instruction": custom_instruction,
        }
    )


def _custom_experiment(instruction: str) -> TakeFeedbackExperiment:
    """Compile free text into one deterministic, still-unverified experiment."""

    return TakeFeedbackExperiment(
        id=_CUSTOM_EXPERIMENT_ID,
        title=_CUSTOM_EXPERIMENT_TITLE,
        difference_dimension="custom_user_instruction",
        hypothesis=(
            "待验证：只按用户原话改变这一项，是否会让下一版更接近用户想要的听感。"
        ),
        preserve=(
            *_DEFAULT_PRESERVE,
            "除用户原话明确要求改变的部分外，保留父版本其余创作决定",
        ),
        change=(instruction,),
        listening_question=(
            "尚未验证：下一版实际试听时，用户原话要求的变化是否成立，且其余部分是否保持稳定？"
        ),
    )


def _experiments(vocal_status: VocalDecision) -> tuple[TakeFeedbackExperiment, ...]:
    experiments = [
        TakeFeedbackExperiment(
            id="dynamic-section-contrast",
            title="实验 A · 拉开段落能量差",
            difference_dimension="dynamic_section_contrast",
            hypothesis="待验证：用户报告的整体听感问题是否与段落能量、密度或进退场对比不足有关。",
            preserve=_DEFAULT_PRESERVE,
            change=(
                "只调整主歌、副歌、桥段之间的能量与密度反差",
                "用进退场和留白建立清楚的段落转折",
            ),
            listening_question="下一版里，段落进入与退出是否让情绪弧线更清楚？",
        ),
        TakeFeedbackExperiment(
            id="harmonic-turn",
            title="实验 B · 增加一次和声转折",
            difference_dimension="harmonic_turn",
            hypothesis="待验证：用户报告的整体听感问题是否与关键段落缺少可感知的和声或调式转折有关。",
            preserve=_DEFAULT_PRESERVE,
            change=(
                "只在一个关键段落设计和声、低音走向或调式色彩转折",
                "其余段落结构与配器密度保持当前基线",
            ),
            listening_question="下一版的关键转折是否更有情绪方向，而不是只变得更复杂？",
        ),
    ]
    if vocal_status == "required":
        experiments.append(
            TakeFeedbackExperiment(
                id="vocal-dramatic-arc",
                title="实验 C · 重做演唱戏剧弧线",
                difference_dimension="vocal_dramatic_arc",
                hypothesis="待验证：用户报告的整体听感问题是否与演唱力度、音区或咬字层次没有形成戏剧弧线有关。",
                preserve=_DEFAULT_PRESERVE,
                change=(
                    "只调整演唱的力度、音区、气息与咬字层次",
                    "不主动改写歌词含义与核心配器身份",
                ),
                listening_question="下一版的人声是否从克制到释放形成清楚层次，同时仍像同一首歌？",
            )
        )
    else:
        experiments.append(
            TakeFeedbackExperiment(
                id="rhythmic-articulation",
                title="实验 C · 改变节奏触感",
                difference_dimension="rhythmic_articulation",
                hypothesis="待验证：用户报告的整体听感问题是否与节奏重音、切分或音符起落缺少层次有关。",
                preserve=_DEFAULT_PRESERVE,
                change=(
                    "只调整节奏重音、切分与发音长短的对比",
                    "保持当前和声骨架和段落次序",
                ),
                listening_question="下一版是否更有推进与呼吸，而没有改变作品的核心身份？",
            )
        )
    return tuple(experiments)


def build_take_feedback_proposal(
    *,
    take: ModelPayload,
    expected_project_id: str,
    expected_run_id: str,
    vocal_status: VocalDecision = "undecided",
) -> TakeFeedbackProposal:
    """Derive one deterministic proposal from an evaluated Take without I/O."""

    try:
        take_payload = _model_payload(take, code="TAKE_FEEDBACK_TAKE_INVALID")
        take_copy = _TakeFacts.model_validate(take_payload)
    except ValueError as exc:
        raise TakeFeedbackContractError(
            "take failed strict validation",
            code="TAKE_FEEDBACK_TAKE_INVALID",
        ) from exc
    if take_copy.project_id != expected_project_id:
        raise TakeFeedbackContractError(
            "take belongs to a different project",
            code="TAKE_FEEDBACK_PROJECT_LINEAGE_MISMATCH",
        )
    if take_copy.run_id != expected_run_id:
        raise TakeFeedbackContractError(
            "take belongs to a different run",
            code="TAKE_FEEDBACK_RUN_LINEAGE_MISMATCH",
        )
    if take_copy.evaluation is None:
        raise TakeFeedbackContractError(
            "take must have a frozen user evaluation before proposing experiments",
            code="TAKE_FEEDBACK_EVALUATION_REQUIRED",
        )
    if not _is_sha256(take_copy.sha256):
        raise TakeFeedbackContractError(
            "take audio hash is not a canonical sha256",
            code="TAKE_FEEDBACK_AUDIO_HASH_INVALID",
        )

    take_snapshot_hash = _canonical_sha256(take_payload)
    evaluation_copy = TakeFeedbackEvaluationSnapshot.model_validate(
        take_copy.evaluation.model_dump(mode="json")
    )
    evaluation_hash = _canonical_sha256(evaluation_copy.model_dump(mode="json"))
    binding_hash = _canonical_sha256(
        {
            "project_id": take_copy.project_id,
            "run_id": take_copy.run_id,
            "take_id": take_copy.id,
            "take_sha256": take_copy.sha256,
            "take_snapshot_sha256": take_snapshot_hash,
            "evaluation_sha256": evaluation_hash,
        }
    )
    payload: dict[str, Any] = {
        "version": "take-feedback-proposal-v1",
        "project_id": take_copy.project_id,
        "run_id": take_copy.run_id,
        "take_id": take_copy.id,
        "take_sha256": take_copy.sha256,
        "take_snapshot_sha256": take_snapshot_hash,
        "evaluation": evaluation_copy.model_dump(mode="json"),
        "evaluation_sha256": evaluation_hash,
        "source_binding_sha256": binding_hash,
        "vocal_status": vocal_status,
        "confirmed_user_observation": evaluation_copy.reason,
        "attribution_boundary": "USER_OBSERVATION_ONLY",
        "unresolved_cause_dimensions": (
            ("melody", "harmony", "arrangement", "production")
            if vocal_status == "forbidden"
            else ("melody", "harmony", "arrangement", "vocal", "production")
        ),
        "experiments": [
            experiment.model_dump(mode="json") for experiment in _experiments(vocal_status)
        ],
        "selection_rule": "EXACTLY_ONE_EXPERIMENT_REQUIRED",
        "effect_boundary": (
            "零调用创作反馈提案：只冻结用户评价与待验证实验；不创建 Run，"
            "不读取凭据，不调用文字 Agent 或音乐 Provider。"
        ),
        "credential_reads": 0,
        "repository_writes": 0,
        "external_requests": 0,
        "music_generation_authorized": False,
    }
    payload["proposal_sha256"] = _canonical_sha256(payload)
    return TakeFeedbackProposal.model_validate(payload)


def assert_take_feedback_proposal_integrity(proposal: TakeFeedbackProposal) -> None:
    """Revalidate model-copy or deserialized proposals before selection."""

    try:
        TakeFeedbackProposal.model_validate(proposal.model_dump(mode="json"))
    except ValueError as exc:
        raise TakeFeedbackContractError(
            "take feedback proposal failed integrity validation",
            code="TAKE_FEEDBACK_PROPOSAL_TAMPERED",
        ) from exc


def assert_take_feedback_proposal_matches_take(
    proposal: TakeFeedbackProposal,
    take: ModelPayload,
) -> None:
    """Reject a proposal if the persisted Take or its evaluation has changed."""

    assert_take_feedback_proposal_integrity(proposal)
    try:
        current_payload = _model_payload(take, code="TAKE_FEEDBACK_TAKE_INVALID")
        current = _TakeFacts.model_validate(current_payload)
    except ValueError as exc:
        raise TakeFeedbackContractError(
            "take failed strict validation",
            code="TAKE_FEEDBACK_TAKE_INVALID",
        ) from exc
    if (
        current.id != proposal.take_id
        or current.project_id != proposal.project_id
        or current.run_id != proposal.run_id
        or current.sha256 != proposal.take_sha256
        or current.evaluation is None
        or _canonical_sha256(current_payload)
        != proposal.take_snapshot_sha256
        or _canonical_sha256(current.evaluation.model_dump(mode="json"))
        != proposal.evaluation_sha256
    ):
        raise TakeFeedbackContractError(
            "take or evaluation changed after the feedback proposal was frozen",
            code="TAKE_FEEDBACK_SOURCE_STALE",
        )


def select_take_feedback_experiment(
    proposal: TakeFeedbackProposal,
    selection: TakeFeedbackSelection,
    *,
    current_take: ModelPayload,
) -> TakeFeedbackRevisionBasis:
    """Freeze exactly one experiment into lineage; still performs no I/O."""

    assert_take_feedback_proposal_matches_take(proposal, current_take)
    if selection.proposal_sha256 != proposal.proposal_sha256:
        raise TakeFeedbackContractError(
            "selection is bound to a different feedback proposal",
            code="TAKE_FEEDBACK_PROPOSAL_HASH_MISMATCH",
        )
    if selection.custom_instruction is not None:
        selected = _custom_experiment(selection.custom_instruction)
    else:
        selected_id = selection.selected_experiment_ids[0]
        selected = next(
            (experiment for experiment in proposal.experiments if experiment.id == selected_id),
            None,
        )
        if selected is None:
            raise TakeFeedbackContractError(
                "selected feedback experiment does not exist in the frozen proposal",
                code="TAKE_FEEDBACK_EXPERIMENT_NOT_FOUND",
            )

    selection_hash = _selection_sha256(
        proposal_sha256=selection.proposal_sha256,
        selected_experiment_ids=selection.selected_experiment_ids,
        custom_instruction=selection.custom_instruction,
    )

    payload: dict[str, Any] = {
        "basis_type": "take_feedback_selection",
        "project_id": proposal.project_id,
        "parent_run_id": proposal.run_id,
        "take_id": proposal.take_id,
        "take_sha256": proposal.take_sha256,
        "take_snapshot_sha256": proposal.take_snapshot_sha256,
        "evaluation_sha256": proposal.evaluation_sha256,
        "source_binding_sha256": proposal.source_binding_sha256,
        "proposal_sha256": proposal.proposal_sha256,
        "selection_sha256": selection_hash,
        "confirmed_user_observation": proposal.confirmed_user_observation,
        "selected_experiment": selected.model_dump(mode="json"),
        "attribution_boundary": "USER_OBSERVATION_PLUS_UNVERIFIED_HYPOTHESIS",
        "music_generation_authorized": False,
        "credential_reads": 0,
        "repository_writes": 0,
        "external_requests": 0,
    }
    payload["revision_basis_sha256"] = _canonical_sha256(payload)
    return TakeFeedbackRevisionBasis.model_validate(payload)


def assert_take_feedback_revision_basis_integrity(
    basis: TakeFeedbackRevisionBasis,
) -> None:
    try:
        TakeFeedbackRevisionBasis.model_validate(basis.model_dump(mode="json"))
    except ValueError as exc:
        raise TakeFeedbackContractError(
            "take feedback revision basis failed integrity validation",
            code="TAKE_FEEDBACK_REVISION_BASIS_TAMPERED",
        ) from exc


def selected_experiment_instruction(basis: TakeFeedbackRevisionBasis) -> str:
    """Compile one bounded instruction for the existing revision preflight hook."""

    assert_take_feedback_revision_basis_integrity(basis)
    preserve = "；".join(basis.selected_experiment.preserve)
    change = "；".join(basis.selected_experiment.change)
    return (
        f"用户确认的听感仅为：{basis.confirmed_user_observation}。"
        f"原因仍未确定，本次只验证假设：{basis.selected_experiment.hypothesis}"
        f"明确保留：{preserve}。本次只改变：{change}。"
        "不得同时应用提案中未选择的实验，也不得把该假设写成已证实原因。"
        f"完成后用这个问题复核：{basis.selected_experiment.listening_question}"
    )


def combine_take_feedback_revision_basis(
    *,
    critic_basis: ModelPayload | None,
    take_feedback_basis: TakeFeedbackRevisionBasis,
) -> TakeFeedbackJointRevisionBasis:
    """Create a listening basis without inventing missing Critic evidence."""

    assert_take_feedback_revision_basis_integrity(take_feedback_basis)
    critic_copy: CriticRevisionBasisSnapshot | None = None
    if critic_basis is not None:
        try:
            critic_copy = CriticRevisionBasisSnapshot.model_validate(
                _model_payload(
                    critic_basis,
                    code="TAKE_FEEDBACK_CRITIC_BASIS_INVALID",
                )
            )
        except ValueError as exc:
            raise TakeFeedbackContractError(
                "critic basis failed strict validation",
                code="TAKE_FEEDBACK_CRITIC_BASIS_INVALID",
            ) from exc
    evidence_boundary = (
        "TEXT_CRITIC_AND_USER_LISTENING_FEEDBACK_SEPARATE"
        if critic_copy is not None
        else "USER_LISTENING_FEEDBACK_PRIMARY_CRITIC_OPTIONAL"
    )
    take_feedback_payload = take_feedback_basis.model_dump(mode="json")
    # Old persisted v1 bases omit selection_sha256 entirely. Preserve that
    # representation when a caller combines a restored historical basis.
    if take_feedback_basis.selection_sha256 is None:
        take_feedback_payload.pop("selection_sha256", None)
    payload: dict[str, Any] = {
        "basis_type": "take_feedback_refinement",
        "critic_basis": (
            critic_copy.model_dump(mode="json")
            if critic_copy is not None
            else None
        ),
        "take_feedback_basis": take_feedback_payload,
        "execution_instruction": selected_experiment_instruction(take_feedback_basis),
        "evidence_boundary": evidence_boundary,
        "controlled_variable_rule": "ONLY_SELECTED_FEEDBACK_EXPERIMENT_MAY_CHANGE",
        "music_generation_authorized": False,
        "credential_reads": 0,
        "repository_writes": 0,
        "external_requests": 0,
    }
    payload["joint_basis_sha256"] = _canonical_sha256(payload)
    return TakeFeedbackJointRevisionBasis.model_validate(payload)


def assert_take_feedback_joint_basis_integrity(
    basis: TakeFeedbackJointRevisionBasis,
) -> None:
    try:
        TakeFeedbackJointRevisionBasis.model_validate(basis.model_dump(mode="json"))
    except ValueError as exc:
        raise TakeFeedbackContractError(
            "joint take feedback basis failed integrity validation",
            code="TAKE_FEEDBACK_JOINT_BASIS_TAMPERED",
        ) from exc


__all__ = [
    "FeedbackExperimentDimension",
    "CriticRevisionBasisSnapshot",
    "RevisionBasis",
    "TakeFeedbackContractError",
    "TakeFeedbackEvaluationSnapshot",
    "TakeFeedbackExperiment",
    "TakeFeedbackJointRevisionBasis",
    "TakeFeedbackProposal",
    "TakeFeedbackRevisionBasis",
    "TakeFeedbackSelection",
    "UnresolvedCauseDimension",
    "assert_take_feedback_joint_basis_integrity",
    "assert_take_feedback_proposal_integrity",
    "assert_take_feedback_proposal_matches_take",
    "assert_take_feedback_revision_basis_integrity",
    "build_take_feedback_proposal",
    "combine_take_feedback_revision_basis",
    "select_take_feedback_experiment",
    "selected_experiment_instruction",
]
