from __future__ import annotations

import asyncio
import inspect
import importlib.util
import hashlib
import json
import math
import os
import re
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

from pydantic import ValidationError

from .duration_policy import build_generation_duration_plan
from .lyrics_contract import parse_lyrics_seed
from .creative_skill_packs import skill_pack_prompt
from .models import (
    AgentTraceStep,
    AgentRunBudgetPolicy,
    AgentRunBudgetPolicyV2,
    ArrangementPlan,
    CreativeContract,
    CreativeBrief,
    CreativeWorkOrder,
    CreativeWorkOrderV2,
    CreateProjectRequest,
    CreativeSourceAsset,
    CreativeSkillPackDirective,
    Critique,
    DirectionOutputs,
    DirectionRun,
    GenerationPackage,
    MusicCompilation,
    MusicDirectionDecision,
    RunError,
    RunUsage,
    RevisionAssessment,
    SongPlan,
    SoundPlan,
    StageAttempt,
    StageBudgetForecast,
    StageFailureCapsule,
    TaskGraphNode,
    UnderstandingAndDirection,
    VocalDesign,
)
from .quality import (
    QualityGateError,
    exact_lyrics_contract_failures,
    validate_direction_outputs,
)
from .source_assets import creative_source_context
from .work_order import (
    STRUCTURAL_REPAIRS_PER_STAGE,
    TRANSIENT_RETRIES_PER_STAGE,
    build_agent_capability_graph,
    build_task_graph,
    build_creative_contract,
    build_work_order,
    creative_contract_sha256,
    planned_stage_names,
    work_order_sha256,
)


DEFAULT_MODEL = "gpt-5.6-terra"
ENGINE_VERSION = "openai-agents-v2"
ADVISORY_STAGE_NAMES = {
    "Critic",
    "Evaluation & Revision",
    "Revision Auditor",
}
STAGE_REQUEST_COMPILER_VERSION = "openai-agent-stage-request-v1"
DEFAULT_STRUCTURED_OUTPUT_RESERVE = 8_192
TOKEN_ESTIMATOR_VERSION = "utf8-bytes-ceil-div-3-v1"
FAILURE_RESPONSE_EXCERPT_LIMIT = 24_000
TRANSIENT_RETRY_BASE_BACKOFF_MS = 500
TRANSIENT_RETRY_MAX_BACKOFF_MS = 4_000


class AgentEngineUnavailableError(RuntimeError):
    pass


class AgentStageError(RuntimeError):
    def __init__(
        self,
        stage: str,
        message: str,
        *,
        retryable: bool = False,
        error_code: str = "AGENT_STAGE_FAILED",
        budget_forecast: StageBudgetForecast | None = None,
        error_class: str | None = None,
        failure_capsule: StageFailureCapsule | None = None,
    ):
        self.stage = stage
        self.retryable = retryable
        self.error_code = error_code
        self.budget_forecast = budget_forecast
        self.error_class = error_class
        self.failure_capsule = failure_capsule
        super().__init__(message)


class ProviderStageError(RuntimeError):
    """A provider response/error that still carries a persistable request receipt."""

    def __init__(
        self,
        message: str,
        *,
        response_content: str | None = None,
        usage: RunUsage | None = None,
        usage_completeness: str = "PROVIDER_OMITTED",
        provider_request_id: str | None = None,
        finish_reason: str | None = None,
        retryable: bool = False,
        error_code: str | None = None,
    ):
        self.response_content = response_content
        self.usage = usage or RunUsage(requests=1)
        self.usage_completeness = usage_completeness
        self.provider_request_id = provider_request_id
        self.finish_reason = finish_reason
        self.retryable = retryable
        self.error_code = error_code
        super().__init__(message)


class StageResponseError(RuntimeError):
    """A classified response-state failure after its provider receipt was persisted."""

    def __init__(self, message: str, *, error_code: str, retryable: bool = False):
        self.error_code = error_code
        self.retryable = retryable
        super().__init__(message)


class StructuredOutputValidationError(RuntimeError):
    """A new Agent output that is structurally valid but violates its stage contract."""


StageCallback = Callable[[DirectionRun], Awaitable[None] | None]
RunnerCallable = Callable[[Any, str], Awaitable[Any]]


@dataclass(frozen=True)
class CompiledStageRequest:
    """Secret-free canonical request shared by admission and submission."""

    compiler_version: str
    stage_name: str
    instructions: str
    prompt: str
    provider: str
    model: str
    output_type: type[Any]
    provider_payload: dict[str, Any]
    canonical_json: str
    request_sha256: str
    prompt_sha256: str
    request_character_count: int
    estimated_input_tokens: int
    reserved_output_tokens: int


class OpenAIAgentEngine:
    """Structured specialist agents under deterministic application orchestration."""

    engine_name = "openai"
    engine_version = ENGINE_VERSION
    trace_engine = "openai-agents-sdk"

    def __init__(
        self,
        model: str | None = None,
        *,
        reasoning_effort: str | None = None,
        runner: RunnerCallable | None = None,
    ):
        self.model = model or os.environ.get("AMD_AGENT_MODEL", DEFAULT_MODEL)
        self.reasoning_effort = reasoning_effort or os.environ.get("AMD_REASONING_EFFORT", "low")
        self._runner = runner

    @staticmethod
    def sdk_installed() -> bool:
        return importlib.util.find_spec("agents") is not None

    @staticmethod
    def credentials_available() -> bool:
        return bool(os.environ.get("OPENAI_API_KEY"))

    def availability(self) -> str:
        if self._runner is not None:
            return "TEST_RUNNER"
        if not self.sdk_installed():
            return "SDK_MISSING"
        if not self.credentials_available():
            return "CREDENTIAL_MISSING"
        return "READY"

    def with_model(self, model: str) -> "OpenAIAgentEngine":
        return OpenAIAgentEngine(
            model=model,
            reasoning_effort=self.reasoning_effort,
            runner=self._runner,
        )

    @staticmethod
    def uses_vocals(request: CreateProjectRequest) -> bool:
        return bool(
            request.creation_mode == "vocal_song"
            or request.vocals == "vocal"
            or request.lyrics_seed
            or request.vocal_direction
            or request.vocal_preference != "agent_decides"
        )

    @classmethod
    def vocal_status(cls, request: CreateProjectRequest) -> str:
        if request.creation_mode == "instrumental_music" or request.vocals == "instrumental":
            return "forbidden"
        if cls.uses_vocals(request):
            return "required"
        return "undecided"

    @classmethod
    def planned_stages(cls, request: CreateProjectRequest) -> list[str]:
        return planned_stage_names(build_agent_capability_graph(request))

    @classmethod
    def planned_revision_stages(cls, request: CreateProjectRequest) -> list[str]:
        return [*cls.planned_stages(request), "Revision Auditor"]

    def continuation_forecast(
        self,
        request: CreateProjectRequest,
        run: DirectionRun,
        *,
        revision_context: dict[str, Any] | None = None,
        budget_policy: AgentRunBudgetPolicy | AgentRunBudgetPolicyV2 | None = None,
    ) -> StageBudgetForecast | None:
        """Forecast the first unfinished stage and its required tail without submitting.

        Resume admission must use the same compiled request and conservative tail
        reservation as execution.  This is intentionally read-only: no runner,
        credential, or repository access occurs here.
        """
        frozen_sources = list(run.source_asset_snapshot or [])
        work_order = run.work_order
        task_graph = list(run.task_graph)
        stage_specs = self._stage_specs(
            request,
            revision_context=revision_context,
            source_assets=frozen_sources,
            work_order=work_order,
            creative_contract=run.creative_contract,
            task_graph=task_graph,
            skill_packs=run.creative_skill_packs,
        )
        selected_stages = planned_stage_names(task_graph)
        actual_stages = [name for name, _, _, _ in stage_specs]
        if selected_stages != actual_stages:
            raise ValueError("task graph and executable stage graph do not match")
        forecast_run = run
        if budget_policy is not None:
            forecast_run = run.model_copy(update={"budget_policy": budget_policy})
        for index, (name, instructions, output_type, input_builder) in enumerate(stage_specs):
            stage_key = name.lower().replace(" ", "_")
            if any(
                attempt.stage_key == stage_key and attempt.status == "SUCCEEDED"
                for attempt in run.stage_attempts
            ) and self._stage_output_present(run.outputs, stage_key):
                continue
            compiled = self._compile_stage_request_for_attempt(
                name,
                instructions,
                output_type,
                input_builder(run.outputs),
                run=forecast_run,
                stage_key=stage_key,
            )
            return self._forecast_stage_submission(
                forecast_run,
                stage_key=stage_key,
                current_request=compiled,
                remaining_specs=stage_specs[index + 1 :],
            )
        return None

    def _stage_specs(
        self,
        request: CreateProjectRequest,
        revision_context: dict[str, Any] | None = None,
        search_context: dict[str, Any] | None = None,
        source_assets: list[CreativeSourceAsset] | None = None,
        work_order: CreativeWorkOrder | CreativeWorkOrderV2 | None = None,
        creative_contract: CreativeContract | None = None,
        task_graph: list[TaskGraphNode] | None = None,
        skill_packs: list[CreativeSkillPackDirective] | None = None,
    ) -> list[tuple[str, str, type[Any], Callable[[DirectionOutputs], str]]]:
        frozen_sources = source_assets or []
        selected_labels = set(planned_stage_names(task_graph or []))
        compact_pipeline = not selected_labels or "Understanding & Direction" in selected_labels
        pack_rule = skill_pack_prompt(skill_packs or [])
        if compact_pipeline:
            compilation_instructions = [
                self._composer_instructions(
                    request.creation_mode,
                    request.target_duration_seconds,
                ),
                self._sound_instructions(
                    request.creation_mode,
                    self.vocal_status(request),
                ),
                self._prompt_instructions(
                    request.creation_mode,
                    self.vocal_status(request),
                ),
            ]
            if self.vocal_status(request) != "forbidden":
                compilation_instructions[0:0] = [
                    self._songwriter_instructions(request.lyrics_language),
                    self._vocal_instructions(request.vocal_preference),
                ]
            specs: list[
                tuple[str, str, type[Any], Callable[[DirectionOutputs], str]]
            ] = [
                (
                    "Understanding & Direction",
                    (
                        self._creative_instructions(request.creation_mode)
                        + "\n\n"
                        + self._music_direction_instructions(request.creation_mode)
                        + "\n\nReturn one coherent object containing creative_brief, creative_stance, and music_direction. "
                        "Resolve both from the same evidence and Creative Contract; do not simulate a dialogue "
                        "between specialist personas."
                    ),
                    UnderstandingAndDirection,
                    lambda outputs: self._source_prompt(
                        request,
                        frozen_sources,
                        work_order,
                    ),
                ),
                (
                    "Music Compiler",
                    "\n\n".join(compilation_instructions)
                    + "\n\nReturn one coherent object containing song_plan when vocals are required, "
                    "arrangement, vocal_design when vocals are required, sound_plan, and generation_package. "
                    "If an active capability pack requests lyric_reality or hook_dynamic, return that named evidence object too. "
                    "When the user left vocals open, autonomously choose required or forbidden from the creative "
                    "thesis and make song_plan, vocal_design, lyric fields, arrangement actions, sound_plan, and "
                    "provider prompts agree with that final choice; never return vocal_status=undecided. "
                    "Do not prefix lyric lines with singer labels such as 男:, 女:, male:, or female:; express "
                    "voice assignment only in vocal_design and section vocal_delivery metadata."
                    + (f"\n\n{pack_rule}" if pack_rule else ""),
                    MusicCompilation,
                    lambda outputs: self._music_compiler_context_prompt(
                        request,
                        outputs,
                        (
                            "Compile the complete model-neutral music package in one shared context. "
                            "Lyrics, arrangement, vocal direction, sound roles and provider-facing text must agree."
                        ),
                        creative_contract,
                        stage_contract=self._lyrics_contract_payload(request),
                    ),
                ),
                (
                    "Evaluation & Revision",
                    self._critic_instructions(request.creation_mode),
                    Critique,
                    lambda outputs: self._context_prompt(
                        request,
                        outputs,
                        (
                            "Critique the complete text proposal, identify the highest-leverage next variable, "
                            "and never claim to have heard or generated audio."
                        ),
                        frozen_sources,
                        work_order,
                    ),
                ),
            ]
        else:
            # Historical Runs retain their frozen eight-stage graph so resume
            # never mutates an already-authorized work order or its hashes.
            specs = [
                (
                    "Creative Analyst",
                    self._creative_instructions(request.creation_mode),
                    CreativeBrief,
                    lambda outputs: self._source_prompt(request, frozen_sources, work_order),
                ),
                (
                    "Music Director",
                    self._music_direction_instructions(request.creation_mode),
                    MusicDirectionDecision,
                    lambda outputs: self._context_prompt(
                        request,
                        outputs,
                        "Decide the emotion profile and Music DNA for this creation mode.",
                        frozen_sources,
                        work_order,
                    ),
                ),
            ]
            if self.uses_vocals(request):
                specs.append(
                    (
                        "Songwriter",
                        self._songwriter_instructions(request.lyrics_language),
                        SongPlan,
                        lambda outputs: self._context_prompt(
                            request,
                            outputs,
                            "Create an original, singable song and lyric plan with complete section lyrics.",
                            frozen_sources,
                            work_order,
                            stage_contract=self._lyrics_contract_payload(request),
                        ),
                    )
                )
            specs.append(
                (
                    "Composer",
                    self._composer_instructions(
                        request.creation_mode,
                        request.target_duration_seconds,
                    ),
                    ArrangementPlan,
                    lambda outputs: self._context_prompt(
                        request,
                        outputs,
                        "Create a continuous musical form covering the full requested duration.",
                        frozen_sources,
                        work_order,
                    ),
                )
            )
            if self.uses_vocals(request):
                specs.append(
                    (
                        "Vocal Designer",
                        self._vocal_instructions(request.vocal_preference),
                        VocalDesign,
                        lambda outputs: self._context_prompt(
                            request,
                            outputs,
                            "Design the vocal performance without imitating a real person's identity.",
                            frozen_sources,
                            work_order,
                        ),
                    )
                )
            specs.extend(
                [
                    (
                        "Sound Designer",
                        self._sound_instructions(
                            request.creation_mode,
                            self.vocal_status(request),
                        ),
                        SoundPlan,
                        lambda outputs: self._context_prompt(
                            request,
                            outputs,
                            "Design foreground, midground and background sound roles for the selected mode.",
                            frozen_sources,
                            work_order,
                        ),
                    ),
                    (
                        "Prompt Engineer",
                        self._prompt_instructions(
                            request.creation_mode,
                            self.vocal_status(request),
                        ),
                        GenerationPackage,
                        lambda outputs: self._context_prompt(
                            request,
                            outputs,
                            "Compile a manual-only bilingual generation package, including lyrics when required.",
                            frozen_sources,
                            work_order,
                        ),
                    ),
                    (
                        "Critic",
                        self._critic_instructions(request.creation_mode),
                        Critique,
                        lambda outputs: self._context_prompt(
                            request,
                            outputs,
                            "Critique the text proposal without claiming to have heard or generated audio.",
                            frozen_sources,
                            work_order,
                        ),
                    ),
                ]
            )
        if revision_context is None:
            if search_context is None:
                return specs
            search_rule = (
                "This run is one arm of a bounded creative search. Follow the frozen role contract "
                "in creative_search_context at every stage. Produce a complete viable direction, not "
                "commentary about alternatives. Structural differences must be embodied in arrangement, "
                "harmony, rhythm, instrumentation, vocal persona, or production decisions. Do not change "
                "the user's source facts, claim audio was heard, or submit anything to a music provider."
            )
            return [
                (
                    name,
                    f"{instructions}\n\n{search_rule}",
                    output_type,
                    lambda outputs, builder=input_builder, stage=name: self._search_prompt(
                        builder(outputs), search_context, stage
                    ),
                )
                for name, instructions, output_type, input_builder in specs
            ]

        if search_context is not None:
            raise ValueError("revision_context and search_context are mutually exclusive")

        listening_feedback_revision = isinstance(
            revision_context.get("take_feedback"),
            dict,
        )
        user_plan_revision = isinstance(
            revision_context.get("user_plan_refinement"),
            dict,
        )
        user_revision_contract = revision_context.get("user_plan_refinement")
        user_local_lyric_edit = (
            isinstance(user_revision_contract, dict)
            and user_revision_contract.get("scope") == "lyrics"
            and bool(user_revision_contract.get("lyrics_edit_template"))
        )
        user_requested_lyric_rewrite = (
            isinstance(user_revision_contract, dict)
            and user_revision_contract.get("scope") == "lyrics"
            and not user_revision_contract.get("replacement_lyrics")
            and not user_local_lyric_edit
        )
        specs.append(
            (
                "Revision Auditor",
                (
                    "Audit only the revised text direction. For the frozen user listening instruction, "
                    "and for each original Critic risk or next action only when Critic evidence is present, "
                    "return exactly one disposition using the suggestion text verbatim. Mark addressed "
                    "only when concrete evidence is present in the revised outputs; otherwise defer it. "
                    "Reject only with a specific incompatibility reason. Never turn the selected listening "
                    "hypothesis into a confirmed cause or treat text changes as proof of audio quality."
                    if listening_feedback_revision
                    else (
                        "Audit only the revised text direction against the frozen user plan-change "
                        "instruction. Return one disposition for that instruction, and use Critic only as "
                        "optional reference when critic_reference exists. Mark addressed only when concrete "
                        "text evidence is present; otherwise defer it. Never claim text changes prove audio "
                        "quality or real-world listening results."
                        if user_plan_revision
                        else
                    "Audit only the revised text direction. For every original Critic risk, next action, "
                    "and optional user instruction, return exactly one disposition using the suggestion "
                    "text verbatim. Mark addressed only when concrete evidence is present in the revised "
                    "outputs; otherwise defer it. Reject only with a specific incompatibility reason. "
                    "Never treat text changes as proof of audio quality or real-world listening results."
                    )
                ),
                RevisionAssessment,
                lambda outputs: self._context_prompt(
                    request,
                    outputs,
                    "Audit how the optimized text direction handled every frozen revision suggestion.",
                    frozen_sources,
                    work_order,
                ),
            )
        )

        revision_rule = (
            (
                "This is a listening-feedback-directed revision, not a fresh generic draft. Return a "
                "complete replacement for your stage while preserving every frozen baseline decision outside "
                "the one selected experiment. Treat the user's listening observation as fact and the proposed "
                "cause as unverified. Use Critic evidence only when critic_focus exists. Treat named artists "
                "and existing works only as internal analysis evidence: translate them into original musical "
                "attributes and never emit their names or imitation instructions in provider-facing fields. "
                "Do not claim that the revised text has already improved the audio."
            )
            if listening_feedback_revision
            else (
                (
                    "This is a user-directed plan revision, not a fresh generic draft. Return a complete "
                    "replacement for your stage while preserving the frozen baseline outside the requested "
                    "scope. Treat the user_plan_refinement as the primary change contract. If it contains "
                    "replacement_lyrics, preserve those lines exactly in order and do not sing labels or notes. "
                    + (
                        "If it contains lyrics_edit_template, treat each standalone quoted line such as "
                        "‘这段歌词改成英文’ as an instruction slot, never as sung text. Compare the template "
                        "with the frozen baseline: the lines omitted around that slot are the local material to "
                        "rewrite. Preserve every unquoted lyric line, section, and order exactly; replace only "
                        "the quoted slots with one or more singable lines that satisfy the quoted instruction. "
                        "Never emit quotation marks, edit instructions, or section labels as lyrics. "
                        if user_local_lyric_edit
                        else ""
                    )
                    + (
                        "This is an Agent-authored lyric rewrite: the Music Compiler MUST replace material "
                        "sung lyric lines in song_plan rather than copying the baseline lyrics verbatim. "
                        "Use the user's requested reality, actions, places, and spoken detail as the source "
                        "of the rewrite; retain only the unaffected musical identity. At least one vocal line "
                        "must be concretely different, otherwise the requested change has not been fulfilled. "
                        if user_requested_lyric_rewrite
                        else ""
                    )
                    + "Use Critic only as optional text reference. Do not claim to have heard generated audio."
                )
                if user_plan_revision
                else
                "This is a Critic-directed revision, not a fresh generic draft. Return a complete replacement "
                "for your stage while preserving strong, compatible baseline decisions. Explicitly resolve the "
                "listed critic risks and next actions. Treat named artists and existing works only as internal "
                "analysis evidence: translate them into original musical attributes and never emit their names "
                "or imitation instructions in provider-facing fields. Do not claim to have heard generated audio."
            )
        )
        revised_specs: list[
            tuple[str, str, type[Any], Callable[[DirectionOutputs], str]]
        ] = []
        for name, instructions, output_type, input_builder in specs:
            revised_specs.append(
                (
                    name,
                    f"{instructions}\n\n{revision_rule}",
                    output_type,
                    lambda outputs, builder=input_builder, stage=name: self._revision_prompt(
                        builder(outputs), revision_context, stage
                    ),
                )
            )
        return revised_specs

    async def direct(
        self,
        project_id: str,
        request: CreateProjectRequest,
        run_id: str,
        source_revision: int = 1,
        *,
        on_stage: StageCallback | None = None,
        revision_context: dict[str, Any] | None = None,
        search_context: dict[str, Any] | None = None,
        source_assets: list[CreativeSourceAsset] | None = None,
        resume_run: DirectionRun | None = None,
        task_graph: list[TaskGraphNode] | None = None,
        work_order: CreativeWorkOrder | CreativeWorkOrderV2 | None = None,
        work_order_hash: str | None = None,
        budget_policy: AgentRunBudgetPolicy | AgentRunBudgetPolicyV2 | None = None,
        skill_packs: list[CreativeSkillPackDirective] | None = None,
    ) -> DirectionRun:
        if self._runner is None and self.availability() not in {"READY", "TEST_RUNNER"}:
            raise AgentEngineUnavailableError(self.availability())

        frozen_sources = list(source_assets or [])
        if resume_run is not None:
            task_graph = task_graph or list(resume_run.task_graph)
            work_order = work_order or resume_run.work_order
            work_order_hash = work_order_hash or resume_run.work_order_sha256
            budget_policy = budget_policy or resume_run.budget_policy
        task_graph = task_graph or build_task_graph(request, frozen_sources)
        if work_order is None:
            work_order = build_work_order(
                request,
                frozen_sources,
                source_revision=source_revision,
                engine=self.engine_name,  # type: ignore[arg-type]
                model=self.model,
                task_graph=task_graph,
                contract_version="v2",
            )
        computed_work_order_hash = work_order_sha256(work_order)
        if work_order_hash is not None and work_order_hash != computed_work_order_hash:
            raise ValueError("creative work order checksum does not match its frozen payload")
        work_order_hash = computed_work_order_hash
        creative_contract = build_creative_contract(request, frozen_sources, work_order)
        creative_contract_hash = creative_contract_sha256(creative_contract)
        budget_policy = budget_policy or work_order.budget_boundary
        if budget_policy != work_order.budget_boundary:
            raise ValueError("run budget does not match its creative work order")

        stage_specs = self._stage_specs(
            request,
            revision_context=revision_context,
            search_context=search_context,
            source_assets=frozen_sources,
            work_order=work_order,
            creative_contract=creative_contract,
            task_graph=task_graph,
            skill_packs=(
                skill_packs
                if skill_packs is not None
                else (resume_run.creative_skill_packs if resume_run is not None else None)
            ),
        )
        selected_stages = planned_stage_names(task_graph)
        actual_stages = [name for name, _, _, _ in stage_specs]
        if selected_stages != actual_stages:
            raise ValueError("task graph and executable stage graph do not match")
        now = datetime.now(timezone.utc)
        started = time.perf_counter()
        if resume_run is None:
            run = DirectionRun(
                id=run_id,
                project_id=project_id,
                source_revision=source_revision,
                engine=self.engine_name,
                engine_version=self.engine_version,
                model=self.model,
                status="RUNNING",
                current_stage="creative_analyst",
                planned_stages=actual_stages,
                task_graph=task_graph,
                work_order=work_order,
                work_order_sha256=work_order_hash,
                creative_contract=creative_contract,
                creative_contract_sha256=creative_contract_hash,
                budget_policy=budget_policy,
                source_snapshot=request.model_copy(deep=True),
                source_asset_snapshot=[
                    asset.model_copy(deep=True) for asset in (source_assets or [])
                ],
                created_at=now,
                started_at=now,
            )
        else:
            if resume_run.id != run_id or resume_run.project_id != project_id:
                raise ValueError("resume run identity does not match execution")
            run = resume_run.model_copy(
                deep=True,
                update={
                    "status": "RUNNING",
                    "current_stage": "resuming",
                    "completed_at": None,
                    "error": None,
                    "planned_stages": actual_stages,
                    "task_graph": task_graph,
                    "work_order": work_order,
                    "work_order_sha256": work_order_hash,
                    "creative_contract": creative_contract,
                    "creative_contract_sha256": creative_contract_hash,
                    "budget_policy": budget_policy,
                },
            )
            self._recalculate_usage(run)
        await self._notify(on_stage, run)

        for stage_index, (name, instructions, output_type, input_builder) in enumerate(
            stage_specs
        ):
            stage_key = name.lower().replace(" ", "_")
            advisory_stage = name in ADVISORY_STAGE_NAMES
            if any(
                attempt.stage_key == stage_key and attempt.status == "SUCCEEDED"
                for attempt in run.stage_attempts
            ) and self._stage_output_present(run.outputs, stage_key):
                continue

            run.current_stage = stage_key
            base_stage_prompt = input_builder(run.outputs)
            base_stage_instructions = instructions
            attempt_prompt = base_stage_prompt
            attempt_instructions = base_stage_instructions
            attempt_kind = "PLANNED"
            initiated_by = "INITIAL"
            predecessor_attempt_id: str | None = None
            repair_of_attempt_id: str | None = None
            backoff_ms: int | None = None
            recovery_contract_sha256: str | None = None

            latest_failed = self._latest_unsuccessful_attempt(run, stage_key)
            if resume_run is not None and latest_failed is not None:
                predecessor_attempt_id = latest_failed.id
                if latest_failed.failure_capsule is not None:
                    recovery_contract = self._recovery_contract(
                        stage_name=name,
                        stage_key=stage_key,
                        base_prompt=attempt_prompt,
                        failed_attempt=latest_failed,
                    )
                    attempt_prompt = self._reflective_recovery_prompt(recovery_contract)
                    attempt_instructions = self._reflective_recovery_instructions(name)
                    attempt_kind = "REFLECTIVE_RECOVERY"
                    initiated_by = "USER_RESUME"
                    recovery_contract_sha256 = self._canonical_sha256(recovery_contract)
                else:
                    initiated_by = (
                        "PROCESS_RECOVERY"
                        if latest_failed.status == "INTERRUPTED"
                        or latest_failed.error_code == "LOCAL_PROCESS_RESTARTED"
                        else "USER_RESUME"
                    )

            while True:
                compiled_request = self._compile_stage_request_for_attempt(
                    name,
                    attempt_instructions,
                    output_type,
                    attempt_prompt,
                    run=run,
                    stage_key=stage_key,
                )
                forecast = self._forecast_stage_submission(
                    run,
                    stage_key=stage_key,
                    current_request=compiled_request,
                    remaining_specs=stage_specs[stage_index + 1 :],
                )
                if isinstance(run.budget_policy, AgentRunBudgetPolicyV2):
                    if not forecast.feasible:
                        if advisory_stage:
                            completed_at = datetime.now(timezone.utc)
                            run.trace.append(
                                AgentTraceStep(
                                    sequence=len(run.trace) + 1,
                                    name=name,
                                    stage_key=stage_key,
                                    engine=self.trace_engine,
                                    engine_version=self.engine_version,
                                    status="SKIPPED",
                                    input_summary=self._input_summary(request, run.outputs),
                                    output_summary=(
                                        "advisory text review skipped because the frozen "
                                        f"budget cannot reserve it: {forecast.reason_code}"
                                    ),
                                    started_at=completed_at,
                                    completed_at=completed_at,
                                )
                            )
                            await self._notify(on_stage, run)
                            break
                        error_code = self._budget_error_code(forecast.reason_code)
                        message = self._budget_error_message(forecast)
                        run.error = RunError(
                            code=error_code,
                            stage=stage_key,
                            message=message,
                            retryable=False,
                            budget_forecast=forecast,
                        )
                        await self._notify(on_stage, run)
                        raise AgentStageError(
                            stage_key,
                            message,
                            retryable=False,
                            error_code=error_code,
                            budget_forecast=forecast,
                        )
                else:
                    # Historical v1 budgets retain their frozen admission semantics.
                    try:
                        self._assert_budget_allows_submission(run, stage_key)
                    except AgentStageError as exc:
                        if not advisory_stage:
                            raise
                        completed_at = datetime.now(timezone.utc)
                        run.trace.append(
                            AgentTraceStep(
                                sequence=len(run.trace) + 1,
                                name=name,
                                stage_key=stage_key,
                                engine=self.trace_engine,
                                engine_version=self.engine_version,
                                status="SKIPPED",
                                input_summary=self._input_summary(request, run.outputs),
                                output_summary=f"advisory text review skipped: {exc}",
                                started_at=completed_at,
                                completed_at=completed_at,
                            )
                        )
                        await self._notify(on_stage, run)
                        break
                stage_started = datetime.now(timezone.utc)
                attempt_label = self._attempt_label(attempt_kind)
                trace = AgentTraceStep(
                    sequence=len(run.trace) + 1,
                    name=name if attempt_label is None else f"{name} · {attempt_label}",
                    stage_key=stage_key,
                    engine=self.trace_engine,
                    engine_version=self.engine_version,
                    status="RUNNING",
                    input_summary=(
                        self._input_summary(request, run.outputs)
                        if predecessor_attempt_id is None
                        else f"{attempt_kind.lower()}_of={predecessor_attempt_id}"
                    ),
                    output_summary="pending",
                    started_at=stage_started,
                )
                trace_index = len(run.trace)
                run.trace.append(trace)
                attempt = StageAttempt(
                    id=str(uuid4()),
                    run_id=run.id,
                    stage_key=stage_key,
                    ordinal=sum(
                        existing.stage_key == stage_key for existing in run.stage_attempts
                    )
                    + 1,
                    status="SUBMITTING",
                    started_at=stage_started,
                    provider=compiled_request.provider,
                    model=compiled_request.model,
                    attempt_kind=attempt_kind,
                    initiated_by=initiated_by,
                    predecessor_attempt_id=predecessor_attempt_id,
                    request_sha256=compiled_request.request_sha256,
                    request_prompt_sha256=compiled_request.prompt_sha256,
                    request_character_count=compiled_request.request_character_count,
                    budget_forecast=(
                        forecast
                        if isinstance(run.budget_policy, AgentRunBudgetPolicyV2)
                        else None
                    ),
                    budget_charge_requests=(
                        1 if isinstance(run.budget_policy, AgentRunBudgetPolicyV2) else 0
                    ),
                    budget_charge_tokens=(
                        forecast.current_request_reservation
                        if isinstance(run.budget_policy, AgentRunBudgetPolicyV2)
                        else 0
                    ),
                    budget_charge_basis=(
                        "RESERVED"
                        if isinstance(run.budget_policy, AgentRunBudgetPolicyV2)
                        else "LEGACY"
                    ),
                    backoff_ms=backoff_ms,
                    recovery_contract_sha256=recovery_contract_sha256,
                    repair_of_attempt_id=repair_of_attempt_id,
                )
                attempt_index = len(run.stage_attempts)
                run.stage_attempts.append(attempt)
                await self._notify(on_stage, run)
                result: Any | None = None
                try:
                    result = await self._run_compiled_stage(compiled_request)
                    receipt = self._receipt_from_result(result)
                    charge = self._budget_charge_from_receipt(
                        receipt,
                        fallback_tokens=forecast.current_request_reservation,
                        enabled=isinstance(run.budget_policy, AgentRunBudgetPolicyV2),
                    )
                    run.stage_attempts[attempt_index] = attempt.model_copy(
                        update={
                            "status": "RESPONSE_RECEIVED",
                            "response_received_at": datetime.now(timezone.utc),
                            **receipt,
                            **charge,
                        }
                    )
                    self._recalculate_usage(run)
                    await self._notify(on_stage, run)
                    self._validate_budget_after_receipt(run)
                    self._validate_response_state(result)
                    run.stage_attempts[attempt_index] = run.stage_attempts[
                        attempt_index
                    ].model_copy(update={"status": "VALIDATING"})
                    await self._notify(on_stage, run)
                    output = result.final_output if hasattr(result, "final_output") else result
                    if isinstance(output, str):
                        output = json.loads(output)
                    normalizer = getattr(result, "output_normalizer", None)
                    if normalizer is not None:
                        output = normalizer(output)
                    output = self._freeze_external_generation_boundary(output)
                    if not isinstance(output, output_type):
                        output = output_type.model_validate(output)
                    output = self._freeze_external_generation_boundary(output)
                    output = self._normalize_generation_handoff(output, run.outputs)
                    self._validate_stage_output(output, request, run.outputs)
                    self._assign_output(run.outputs, output)
                    completed_at = datetime.now(timezone.utc)
                    run.stage_attempts[attempt_index] = run.stage_attempts[
                        attempt_index
                    ].model_copy(update={"status": "SUCCEEDED", "completed_at": completed_at})
                    run.trace[trace_index] = trace.model_copy(
                        update={
                            "status": "NEEDS_REVIEW" if advisory_stage else "SUCCEEDED",
                            "output_summary": self._output_summary(output),
                            "completed_at": completed_at,
                        }
                    )
                    self._recalculate_usage(run)
                    await self._notify(on_stage, run)
                    break
                except Exception as exc:
                    completed_at = datetime.now(timezone.utc)
                    current_attempt = run.stage_attempts[attempt_index]
                    if isinstance(exc, ProviderStageError):
                        receipt = self._receipt_from_provider_error(exc)
                        charge = self._budget_charge_from_receipt(
                            receipt,
                            fallback_tokens=forecast.current_request_reservation,
                            enabled=isinstance(run.budget_policy, AgentRunBudgetPolicyV2),
                        )
                        current_attempt = current_attempt.model_copy(
                            update={
                                "response_received_at": completed_at,
                                **receipt,
                                **charge,
                            }
                        )
                    elif current_attempt.status == "SUBMITTING":
                        current_attempt = current_attempt.model_copy(
                            update={
                                "usage": RunUsage(requests=1),
                                "usage_completeness": "SUBMISSION_UNCONFIRMED",
                            }
                        )
                    retryable = (
                        exc.retryable
                        if isinstance(exc, (ProviderStageError, StageResponseError))
                        else self._is_retryable(exc)
                    )
                    safe_message = self._safe_error(exc)
                    error_code = self._attempt_error_code(exc)
                    response_content = (
                        exc.response_content
                        if isinstance(exc, ProviderStageError)
                        else self._response_content_from_result(result)
                    )
                    failure_capsule = self._build_failure_capsule(
                        exc,
                        error_code=error_code,
                        safe_message=safe_message,
                        response_content=response_content,
                        stage_name=name,
                        request=request,
                        prior_outputs=run.outputs,
                    )
                    run.stage_attempts[attempt_index] = current_attempt.model_copy(
                        update={
                            "status": "FAILED",
                            "completed_at": completed_at,
                            "error_code": error_code,
                            "error_class": exc.__class__.__name__,
                            "retryable": retryable,
                            "safe_message": safe_message,
                            "failure_capsule": failure_capsule,
                        }
                    )
                    run.trace[trace_index] = trace.model_copy(
                        update={
                            "status": "FAILED",
                            "output_summary": exc.__class__.__name__,
                            "completed_at": completed_at,
                        }
                    )
                    self._recalculate_usage(run)
                    await self._notify(on_stage, run)

                    # Text review is useful evidence, but it is never an
                    # admission gate for an otherwise complete creative
                    # direction. Preserve the failed receipt and continue
                    # without spending a repair/retry request on this layer.
                    if advisory_stage:
                        break

                    failed_attempt = run.stage_attempts[attempt_index]
                    no_progress = self._recovery_made_no_progress(run, failed_attempt)
                    if not no_progress and self._can_use_provider_fallback(
                        run,
                        stage_key=stage_key,
                        failed_attempt=failed_attempt,
                        exc=exc,
                    ):
                        predecessor_attempt_id = attempt.id
                        repair_of_attempt_id = None
                        attempt_kind = "PROVIDER_FALLBACK"
                        initiated_by = "AUTOMATIC"
                        backoff_ms = None
                        recovery_contract_sha256 = self._canonical_sha256(
                            self._capsule_contract(failure_capsule)
                        )
                        attempt_prompt = self._compact_json_prompt(attempt_prompt)
                        attempt_instructions = base_stage_instructions
                        continue
                    if not no_progress and self._can_use_structural_repair(
                        run,
                        stage_key=stage_key,
                        exc=exc,
                        response_content=response_content,
                    ):
                        repair_of_attempt_id = attempt.id
                        contract_repair = isinstance(exc, StructuredOutputValidationError)
                        predecessor_attempt_id = attempt.id
                        attempt_kind = (
                            "CONTRACT_REPAIR" if contract_repair else "STRUCTURAL_REPAIR"
                        )
                        initiated_by = "AUTOMATIC"
                        backoff_ms = None
                        attempt_instructions = self._repair_instructions(
                            name,
                            contract_repair=contract_repair,
                        )
                        failure_contract = self._capsule_contract(failure_capsule)
                        recovery_contract_sha256 = self._canonical_sha256(failure_contract)
                        attempt_prompt = self._repair_prompt(
                            name,
                            output_type,
                            self._failure_contract_summary(failure_capsule),
                            failure_capsule.response_excerpt or "",
                            hard_contract=(
                                self._stage_repair_contract(name, request, run.outputs)
                                if contract_repair
                                else None
                            ),
                        )
                        continue
                    if not no_progress and self._can_use_transient_retry(
                        run,
                        stage_key=stage_key,
                        retryable=retryable,
                    ):
                        predecessor_attempt_id = attempt.id
                        repair_of_attempt_id = None
                        attempt_kind = "TRANSIENT_RETRY"
                        initiated_by = "AUTOMATIC"
                        transient_retry_number = 1 + sum(
                            existing.attempt_kind == "TRANSIENT_RETRY"
                            for existing in self._current_recovery_episode_attempts(
                                run, stage_key
                            )
                        )
                        backoff_ms = min(
                            TRANSIENT_RETRY_BASE_BACKOFF_MS
                            * (2 ** (transient_retry_number - 1)),
                            TRANSIENT_RETRY_MAX_BACKOFF_MS,
                        )
                        recovery_contract_sha256 = self._canonical_sha256(
                            self._capsule_contract(failure_capsule)
                        )
                        # Keep all creative evidence, but stop carrying pretty-
                        # printed/nested copies of the same JSON. This is
                        # lossless context compaction, not a user-content limit.
                        attempt_prompt = self._compact_json_prompt(attempt_prompt)
                        attempt_instructions = self._adaptive_transient_instructions(
                            name,
                            base_stage_instructions,
                            retry_number=transient_retry_number,
                        )
                        await asyncio.sleep(backoff_ms / 1000)
                        continue
                    raise AgentStageError(
                        stage_key,
                        safe_message,
                        retryable=retryable,
                        error_code=error_code,
                        error_class=exc.__class__.__name__,
                        failure_capsule=failure_capsule,
                    ) from exc

        run.outputs.duration_plan = build_generation_duration_plan(
            request,
            run.outputs.arrangement,
        )

        try:
            validate_direction_outputs(request, run.outputs)
            if revision_context is not None:
                self._validate_revision_assessment(
                    revision_context,
                    run.outputs.revision_assessment,
                )
        except QualityGateError as exc:
            completed = datetime.now(timezone.utc)
            run.status = "NEEDS_REVIEW"
            run.current_stage = "quality_guard"
            run.error = RunError(
                code="QUALITY_REVIEW_REQUIRED",
                stage="quality_guard",
                message=str(exc),
                retryable=False,
            )
            run.completed_at = completed
            run.usage.latency_ms = round((time.perf_counter() - started) * 1000)
            await self._notify(on_stage, run)
            return run

        completed = datetime.now(timezone.utc)
        run.status = "SUCCEEDED"
        run.current_stage = "human_review"
        run.completed_at = completed
        run.usage.latency_ms = round((time.perf_counter() - started) * 1000)
        await self._notify(on_stage, run)
        return run

    def _compile_stage_request(
        self,
        name: str,
        instructions: str,
        output_type: type[Any],
        prompt: str,
    ) -> CompiledStageRequest:
        provider_payload = {
            "model": self.model,
            "instructions": instructions,
            "input": prompt,
            "output_schema": output_type.model_json_schema(),
            "reasoning_effort": self.reasoning_effort,
            "verbosity": "low",
            "max_turns": 1,
        }
        canonical_payload = {
            "compiler_version": STAGE_REQUEST_COMPILER_VERSION,
            "engine": self.engine_name,
            "engine_version": self.engine_version,
            "provider_payload": provider_payload,
        }
        canonical_json = self._canonical_json(canonical_payload)
        return CompiledStageRequest(
            compiler_version=STAGE_REQUEST_COMPILER_VERSION,
            stage_name=name,
            instructions=instructions,
            prompt=prompt,
            provider=self.engine_name,
            model=self.model,
            output_type=output_type,
            provider_payload=provider_payload,
            canonical_json=canonical_json,
            request_sha256=hashlib.sha256(canonical_json.encode("utf-8")).hexdigest(),
            prompt_sha256=hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
            request_character_count=len(canonical_json),
            estimated_input_tokens=self._estimate_input_tokens(canonical_json),
            reserved_output_tokens=DEFAULT_STRUCTURED_OUTPUT_RESERVE,
        )

    def _compile_stage_request_for_attempt(
        self,
        name: str,
        instructions: str,
        output_type: type[Any],
        prompt: str,
        *,
        run: DirectionRun,
        stage_key: str,
    ) -> CompiledStageRequest:
        """Compile one provider request for the current persisted attempt.

        Single-provider engines use their normal compiler. A routing engine may
        select a fallback from the prior attempt receipts without changing the
        frozen creative prompt or repeating already-completed stages.
        """

        del run, stage_key
        return self._compile_stage_request(name, instructions, output_type, prompt)

    def _can_use_provider_fallback(
        self,
        run: DirectionRun,
        *,
        stage_key: str,
        failed_attempt: StageAttempt,
        exc: Exception,
    ) -> bool:
        del run, stage_key, failed_attempt, exc
        return False

    async def _run_stage(
        self,
        name: str,
        instructions: str,
        output_type: type[Any],
        prompt: str,
    ) -> Any:
        """Compatibility entry point; execution uses the same compiled request as admission."""

        return await self._run_compiled_stage(
            self._compile_stage_request(name, instructions, output_type, prompt)
        )

    async def _run_compiled_stage(self, compiled: CompiledStageRequest) -> Any:
        if self._runner is not None:
            return await self._runner(
                _AgentSpec(
                    compiled.stage_name,
                    compiled.instructions,
                    compiled.output_type,
                    compiled.model,
                ),
                compiled.prompt,
            )

        from agents import Agent, ModelSettings, Runner
        from agents.models.openai_responses import OpenAIResponsesModel
        from openai import AsyncOpenAI

        settings: Any = None
        try:
            from openai.types.shared import Reasoning

            settings = ModelSettings(reasoning=Reasoning(effort=self.reasoning_effort), verbosity="low")
        except (ImportError, TypeError, ValueError):
            settings = ModelSettings()
        agent = Agent(
            name=compiled.stage_name,
            instructions=compiled.instructions,
            model=OpenAIResponsesModel(
                model=compiled.model,
                openai_client=AsyncOpenAI(max_retries=0),
            ),
            output_type=compiled.output_type,
            model_settings=settings,
        )
        return await Runner.run(agent, input=compiled.prompt, max_turns=1)

    @staticmethod
    async def _notify(callback: StageCallback | None, run: DirectionRun) -> None:
        if callback is None:
            return
        result = callback(run.model_copy(deep=True))
        if inspect.isawaitable(result):
            await result

    @staticmethod
    def _assign_output(outputs: DirectionOutputs, output: Any) -> None:
        if isinstance(output, UnderstandingAndDirection):
            outputs.creative_brief = output.creative_brief
            outputs.creative_stance = output.creative_stance
            outputs.emotion_profile = output.music_direction.emotion_profile
            outputs.music_dna = output.music_direction.music_dna
        elif isinstance(output, MusicCompilation):
            outputs.song_plan = output.song_plan
            outputs.arrangement = output.arrangement.sections
            outputs.vocal_design = output.vocal_design
            outputs.sound_plan = output.sound_plan
            outputs.generation_package = output.generation_package
            outputs.lyric_reality = output.lyric_reality
            outputs.hook_dynamic = output.hook_dynamic
        elif isinstance(output, CreativeBrief):
            outputs.creative_brief = output
        elif isinstance(output, MusicDirectionDecision):
            outputs.emotion_profile = output.emotion_profile
            outputs.music_dna = output.music_dna
        elif isinstance(output, SongPlan):
            outputs.song_plan = output
        elif isinstance(output, ArrangementPlan):
            outputs.arrangement = output.sections
        elif isinstance(output, VocalDesign):
            outputs.vocal_design = output
        elif isinstance(output, SoundPlan):
            outputs.sound_plan = output
        elif isinstance(output, GenerationPackage):
            outputs.generation_package = output
        elif isinstance(output, Critique):
            outputs.critique = output
        elif isinstance(output, RevisionAssessment):
            outputs.revision_assessment = output
        else:
            raise TypeError(f"Unsupported structured output: {type(output).__name__}")

    @staticmethod
    def _freeze_external_generation_boundary(output: Any) -> Any:
        """Make external state a local fact before model schema validation.

        Models may propose creative provider material, but they cannot assert
        connection, submission, import or verification state. The application
        overwrites those fields both in raw dictionaries and model instances so
        a hallucinated external state cannot become a repair loop or quality gate.
        """

        frozen = {
            "adapter_mode": "manual_only",
            "generation_status": "NOT_CONNECTED",
        }
        if isinstance(output, GenerationPackage):
            return output.model_copy(update=frozen)
        if isinstance(output, MusicCompilation):
            return output.model_copy(
                update={
                    "generation_package": output.generation_package.model_copy(
                        update=frozen
                    )
                }
            )
        if not isinstance(output, dict):
            return output
        projected = dict(output)
        nested = projected.get("generation_package")
        if isinstance(nested, dict):
            projected["generation_package"] = {**nested, **frozen}
        elif "adapter_mode" in projected or "generation_status" in projected:
            projected.update(frozen)
        return projected

    @staticmethod
    def _render_song_plan_lyrics(song_plan: SongPlan) -> str:
        """Render one canonical lyric handoff from the reviewed SongPlan.

        SongPlan is the single source of truth.  Asking a language model to copy
        the same lyrics into GenerationPackage creates a second, failure-prone
        representation without adding any creative information.
        """

        blocks: list[str] = []
        for section in song_plan.sections:
            lines = [line.strip() for line in section.lyrics if line.strip()]
            if lines:
                blocks.append(f"[{section.name}]\n" + "\n".join(lines))
        return "\n\n".join(blocks)

    @staticmethod
    def _default_lyric_direction(song_plan: SongPlan, vocal_design: VocalDesign) -> str:
        return (
            f"{song_plan.language}；{song_plan.perspective}；"
            f"核心钩子“{song_plan.core_hook}”；{vocal_design.delivery}"
        )

    @staticmethod
    def _normalize_generation_handoff(
        output: Any,
        prior_outputs: DirectionOutputs,
    ) -> Any:
        """Derive duplicated delivery fields from the Agent's creative decision.

        Presence of a complete SongPlan and VocalDesign is the vocal decision;
        their absence together is an instrumental decision when the model left
        the status open.  Provider lyric text is then rendered deterministically
        from SongPlan instead of being re-authored or recopied by the model.
        """

        if isinstance(output, MusicCompilation):
            song_plan = output.song_plan
            vocal_design = output.vocal_design
            package = output.generation_package
            if song_plan is not None and vocal_design is not None:
                package = package.model_copy(
                    update={
                        "vocal_status": "required",
                        "lyric_content": OpenAIAgentEngine._render_song_plan_lyrics(
                            song_plan
                        ),
                        "lyric_direction": (
                            package.lyric_direction.strip()
                            if package.lyric_direction and package.lyric_direction.strip()
                            else OpenAIAgentEngine._default_lyric_direction(
                                song_plan, vocal_design
                            )
                        ),
                    }
                )
            elif (
                song_plan is None
                and vocal_design is None
                and package.vocal_status == "forbidden"
            ):
                package = package.model_copy(
                    update={
                        "vocal_status": "forbidden",
                        "lyric_direction": None,
                        "lyric_content": None,
                    }
                )
            return output.model_copy(update={"generation_package": package})

        if isinstance(output, GenerationPackage):
            song_plan = prior_outputs.song_plan
            vocal_design = prior_outputs.vocal_design
            if song_plan is not None and vocal_design is not None:
                return output.model_copy(
                    update={
                        "vocal_status": "required",
                        "lyric_content": OpenAIAgentEngine._render_song_plan_lyrics(
                            song_plan
                        ),
                        "lyric_direction": (
                            output.lyric_direction.strip()
                            if output.lyric_direction and output.lyric_direction.strip()
                            else OpenAIAgentEngine._default_lyric_direction(
                                song_plan, vocal_design
                            )
                        ),
                    }
                )
            if (
                song_plan is None
                and vocal_design is None
                and output.vocal_status == "forbidden"
            ):
                return output.model_copy(
                    update={
                        "vocal_status": "forbidden",
                        "lyric_direction": None,
                        "lyric_content": None,
                    }
                )
        return output

    @staticmethod
    def _add_usage(usage: RunUsage, result: Any) -> None:
        source = getattr(getattr(result, "context_wrapper", None), "usage", None)
        if source is None:
            return
        usage.requests += int(getattr(source, "requests", 1) or 0)
        usage.input_tokens += int(getattr(source, "input_tokens", 0) or 0)
        usage.output_tokens += int(getattr(source, "output_tokens", 0) or 0)
        usage.total_tokens = usage.input_tokens + usage.output_tokens

    @classmethod
    def _receipt_from_result(cls, result: Any) -> dict[str, Any]:
        source = getattr(getattr(result, "context_wrapper", None), "usage", None)
        usage = cls._usage_from_source(source, default_requests=1)
        content = getattr(result, "response_content", None)
        if content is None:
            content = cls._serializable_response_content(
                result.final_output if hasattr(result, "final_output") else result
            )
        return {
            "provider_request_id": getattr(result, "provider_request_id", None),
            "finish_reason": getattr(result, "finish_reason", None),
            "response_character_count": len(content) if content is not None else None,
            "response_sha256": hashlib.sha256(content.encode("utf-8")).hexdigest()
            if content is not None
            else None,
            "usage": usage,
            "usage_completeness": "COMPLETE" if source is not None else "PROVIDER_OMITTED",
        }

    @classmethod
    def _receipt_from_provider_error(cls, exc: ProviderStageError) -> dict[str, Any]:
        content = exc.response_content
        return {
            "provider_request_id": exc.provider_request_id,
            "finish_reason": exc.finish_reason,
            "response_character_count": len(content) if content is not None else None,
            "response_sha256": hashlib.sha256(content.encode("utf-8")).hexdigest()
            if content is not None
            else None,
            "usage": exc.usage,
            "usage_completeness": exc.usage_completeness,
        }

    @staticmethod
    def _budget_charge_from_receipt(
        receipt: dict[str, Any],
        *,
        fallback_tokens: int,
        enabled: bool,
    ) -> dict[str, Any]:
        if not enabled:
            return {}
        usage = receipt["usage"]
        completeness = receipt["usage_completeness"]
        if completeness == "COMPLETE":
            return {
                "budget_charge_requests": max(1, usage.requests),
                "budget_charge_tokens": usage.total_tokens,
                "budget_charge_basis": "OBSERVED",
            }
        return {
            "budget_charge_requests": max(1, usage.requests),
            "budget_charge_tokens": fallback_tokens,
            "budget_charge_basis": "RESERVED",
        }

    @classmethod
    def _response_content_from_result(cls, result: Any | None) -> str | None:
        if result is None:
            return None
        content = getattr(result, "response_content", None)
        if content is not None:
            return content
        return cls._serializable_response_content(
            result.final_output if hasattr(result, "final_output") else result
        )

    def _forecast_stage_submission(
        self,
        run: DirectionRun,
        *,
        stage_key: str,
        current_request: CompiledStageRequest,
        remaining_specs: list[
            tuple[str, str, type[Any], Callable[[DirectionOutputs], str]]
        ],
    ) -> StageBudgetForecast:
        policy = run.budget_policy
        committed_requests, committed_tokens = self._committed_budget_usage(run)
        required_tail_input_tokens = 0
        required_tail_output_tokens = 0
        required_tail_requests = 0
        for tail_name, tail_instructions, tail_output_type, tail_builder in remaining_specs:
            if tail_name in ADVISORY_STAGE_NAMES:
                # Advisory review may consume spare budget, but a creative
                # stage must never be denied because the tail cannot reserve a
                # Critic/Auditor call.
                continue
            tail_stage_key = tail_name.lower().replace(" ", "_")
            if any(
                attempt.stage_key == tail_stage_key and attempt.status == "SUCCEEDED"
                for attempt in run.stage_attempts
            ) and self._stage_output_present(run.outputs, tail_stage_key):
                continue
            try:
                tail_prompt = tail_builder(run.outputs)
            except Exception:
                # The tail is a lower-bound reservation. It must remain deterministic
                # even if a future prompt builder needs an output not produced yet.
                tail_prompt = json.dumps(
                    {"stage": tail_name, "task": "minimum_required_tail_reserve"},
                    ensure_ascii=False,
                    sort_keys=True,
                )
            tail_request = self._compile_stage_request_for_attempt(
                tail_name,
                tail_instructions,
                tail_output_type,
                tail_prompt,
                run=run,
                stage_key=tail_stage_key,
            )
            required_tail_input_tokens += tail_request.estimated_input_tokens
            required_tail_output_tokens += tail_request.reserved_output_tokens
            required_tail_requests += 1
        request_budget_limit = (
            policy.max_agent_requests if policy is not None else committed_requests + 1
        )
        token_budget_limit = (
            policy.max_total_tokens
            if policy is not None
            else committed_tokens + current_request.estimated_input_tokens + current_request.reserved_output_tokens
        )
        remaining_requests_before = max(0, request_budget_limit - committed_requests)
        remaining_tokens_before = max(0, token_budget_limit - committed_tokens)
        total_required_requests = 1 + required_tail_requests
        total_required_tokens = (
            current_request.estimated_input_tokens
            + current_request.reserved_output_tokens
            + required_tail_input_tokens
            + required_tail_output_tokens
        )
        if committed_requests >= request_budget_limit:
            reason = "REQUEST_BUDGET_EXHAUSTED"
        elif remaining_requests_before < total_required_requests:
            reason = "REQUEST_TAIL_BUDGET_INSUFFICIENT"
        elif committed_tokens >= token_budget_limit:
            reason = "TOKEN_BUDGET_EXHAUSTED"
        elif remaining_tokens_before < total_required_tokens:
            reason = "TOKEN_BUDGET_INSUFFICIENT"
        else:
            reason = "READY"
        return StageBudgetForecast(
            estimator_version=TOKEN_ESTIMATOR_VERSION,
            stage_key=stage_key,
            estimated_input_tokens=current_request.estimated_input_tokens,
            reserved_output_tokens=current_request.reserved_output_tokens,
            required_tail_input_tokens=required_tail_input_tokens,
            required_tail_output_tokens=required_tail_output_tokens,
            required_tail_requests=required_tail_requests,
            committed_tokens_before=committed_tokens,
            committed_requests_before=committed_requests,
            token_budget_limit=token_budget_limit,
            request_budget_limit=request_budget_limit,
            remaining_tokens_before=remaining_tokens_before,
            remaining_requests_before=remaining_requests_before,
            total_required_tokens=total_required_tokens,
            total_required_requests=total_required_requests,
            feasible=reason == "READY",
            reason_code=reason,  # type: ignore[arg-type]
        )

    @staticmethod
    def _validate_response_state(result: Any) -> None:
        finish_reason = getattr(result, "finish_reason", None)
        if finish_reason == "length":
            raise StageResponseError(
                "Provider response was truncated before structured output completed",
                error_code="PROVIDER_RESPONSE_TRUNCATED",
            )
        if finish_reason == "content_filter":
            raise StageResponseError(
                "Provider response was blocked by content filtering",
                error_code="PROVIDER_RESPONSE_FILTERED",
            )
        if finish_reason in {"insufficient_system_resource", "resource_exhausted"}:
            raise StageResponseError(
                "Provider could not complete the response because resources were unavailable",
                error_code="PROVIDER_RESOURCE_UNAVAILABLE",
                retryable=True,
            )
        content = OpenAIAgentEngine._response_content_from_result(result)
        if content is not None and not content.strip():
            raise StageResponseError(
                "Provider returned an empty structured response",
                error_code="PROVIDER_RESPONSE_EMPTY",
            )

    @staticmethod
    def _assert_budget_allows_submission(run: DirectionRun, stage_key: str) -> None:
        policy = run.budget_policy
        if policy is None:
            return
        if run.usage.requests >= policy.max_agent_requests:
            raise AgentStageError(
                stage_key,
                "Agent request budget exhausted before the next stage submission",
                retryable=False,
            )
        if run.usage.total_tokens >= policy.max_total_tokens:
            raise AgentStageError(
                stage_key,
                "Agent token budget exhausted before the next stage submission",
                retryable=False,
            )

    @staticmethod
    def _validate_budget_after_receipt(run: DirectionRun) -> None:
        policy = run.budget_policy
        if policy is None:
            return
        committed_requests, committed_tokens = OpenAIAgentEngine._committed_budget_usage(run)
        if committed_requests > policy.max_agent_requests:
            raise StageResponseError(
                "Agent request budget was exceeded by a provider receipt",
                error_code="AGENT_REQUEST_BUDGET_EXCEEDED",
            )
        if committed_tokens > policy.max_total_tokens:
            raise StageResponseError(
                "Agent token budget was exceeded by a provider receipt",
                error_code="AGENT_TOKEN_BUDGET_EXCEEDED",
            )

    @staticmethod
    def _usage_from_source(source: Any, *, default_requests: int) -> RunUsage:
        if source is None:
            return RunUsage(requests=default_requests)
        input_tokens = int(getattr(source, "input_tokens", 0) or 0)
        output_tokens = int(getattr(source, "output_tokens", 0) or 0)
        return RunUsage(
            requests=int(getattr(source, "requests", default_requests) or 0),
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=input_tokens + output_tokens,
        )

    @staticmethod
    def _serializable_response_content(value: Any) -> str | None:
        if isinstance(value, str):
            return value
        if hasattr(value, "model_dump_json"):
            return value.model_dump_json()
        try:
            return json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _recalculate_usage(run: DirectionRun) -> None:
        run.usage = RunUsage(
            requests=run.legacy_usage.requests
            + sum(attempt.usage.requests for attempt in run.stage_attempts),
            input_tokens=run.legacy_usage.input_tokens
            + sum(attempt.usage.input_tokens for attempt in run.stage_attempts),
            output_tokens=run.legacy_usage.output_tokens
            + sum(attempt.usage.output_tokens for attempt in run.stage_attempts),
            total_tokens=run.legacy_usage.total_tokens
            + sum(attempt.usage.total_tokens for attempt in run.stage_attempts),
            latency_ms=run.usage.latency_ms,
            estimated_cost_usd=run.usage.estimated_cost_usd,
        )

    @staticmethod
    def _committed_budget_usage(run: DirectionRun) -> tuple[int, int]:
        requests = run.legacy_usage.requests
        tokens = run.legacy_usage.total_tokens
        for attempt in run.stage_attempts:
            if attempt.budget_charge_basis == "LEGACY":
                requests += attempt.usage.requests
                tokens += attempt.usage.total_tokens
            else:
                requests += attempt.budget_charge_requests
                tokens += attempt.budget_charge_tokens
        return requests, tokens

    @staticmethod
    def _canonical_json(value: Any) -> str:
        return json.dumps(
            value,
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        )

    @classmethod
    def _canonical_sha256(cls, value: Any) -> str:
        return hashlib.sha256(cls._canonical_json(value).encode("utf-8")).hexdigest()

    @staticmethod
    def _estimate_input_tokens(canonical_request: str) -> int:
        # UTF-8 bytes / 3 is intentionally conservative for mixed Chinese/English
        # prompts while remaining deterministic without a provider tokenizer.
        return max(1, math.ceil(len(canonical_request.encode("utf-8")) / 3))

    @staticmethod
    def _budget_error_code(reason_code: str) -> str:
        return {
            "REQUEST_BUDGET_EXHAUSTED": "AGENT_REQUEST_BUDGET_EXHAUSTED",
            "REQUEST_TAIL_BUDGET_INSUFFICIENT": "AGENT_REQUEST_TAIL_BUDGET_INSUFFICIENT",
            "TOKEN_BUDGET_EXHAUSTED": "AGENT_TOKEN_BUDGET_EXHAUSTED",
            "TOKEN_BUDGET_INSUFFICIENT": "AGENT_TOKEN_BUDGET_INSUFFICIENT",
            "SEARCH_PARENT_BUDGET_INSUFFICIENT": "SEARCH_PARENT_BUDGET_INSUFFICIENT",
        }.get(reason_code, "AGENT_BUDGET_INSUFFICIENT")

    @staticmethod
    def _budget_error_message(forecast: StageBudgetForecast) -> str:
        return (
            f"Stage {forecast.stage_key} was not submitted: {forecast.reason_code}; "
            f"remaining requests={forecast.remaining_requests_before}, "
            f"required requests={forecast.total_required_requests}, "
            f"remaining tokens={forecast.remaining_tokens_before}, "
            f"required tokens={forecast.total_required_tokens}."
        )[:500]

    @staticmethod
    def _attempt_error_code(exc: Exception) -> str:
        if isinstance(exc, StageResponseError):
            return exc.error_code
        if isinstance(exc, ProviderStageError):
            if exc.error_code:
                return exc.error_code
            if exc.response_content is None:
                return "PROVIDER_RESPONSE_MISSING"
            return "PROVIDER_RESPONSE_INVALID"
        if isinstance(exc, json.JSONDecodeError):
            return "STRUCTURED_OUTPUT_JSON_INVALID"
        if isinstance(exc, ValidationError):
            return "STRUCTURED_OUTPUT_SCHEMA_INVALID"
        if isinstance(exc, StructuredOutputValidationError):
            return "STRUCTURED_OUTPUT_DOMAIN_INVALID"
        if OpenAIAgentEngine._is_transport_exception(exc):
            return "PROVIDER_TRANSPORT_ERROR"
        return "STAGE_EXECUTION_ERROR"

    @staticmethod
    def _is_structural_error(exc: Exception) -> bool:
        return isinstance(
            exc,
            (json.JSONDecodeError, ValidationError, StructuredOutputValidationError),
        )

    @staticmethod
    def _attempt_label(attempt_kind: str) -> str | None:
        return {
            "PROVIDER_FALLBACK": "Provider Fallback",
            "STRUCTURAL_REPAIR": "Structure Repair",
            "CONTRACT_REPAIR": "Contract Repair",
            "TRANSIENT_RETRY": "Transient Retry",
            "REFLECTIVE_RECOVERY": "Reflective Recovery",
        }.get(attempt_kind)

    @staticmethod
    def _latest_unsuccessful_attempt(
        run: DirectionRun,
        stage_key: str,
    ) -> StageAttempt | None:
        return next(
            (
                attempt
                for attempt in reversed(run.stage_attempts)
                if attempt.stage_key == stage_key
                and attempt.status in {"FAILED", "INTERRUPTED"}
            ),
            None,
        )

    @classmethod
    def _build_failure_capsule(
        cls,
        exc: Exception,
        *,
        error_code: str,
        safe_message: str,
        response_content: str | None,
        stage_name: str,
        request: CreateProjectRequest,
        prior_outputs: DirectionOutputs,
    ) -> StageFailureCapsule:
        excerpt = (
            response_content[:FAILURE_RESPONSE_EXCERPT_LIMIT]
            if response_content is not None
            else None
        )
        response_sha256 = (
            hashlib.sha256(response_content.encode("utf-8")).hexdigest()
            if response_content is not None
            else None
        )
        issue_codes = cls._validation_issue_codes(exc)
        required_correction: str | None = None
        if isinstance(exc, StructuredOutputValidationError):
            required_correction = cls._canonical_json(
                cls._stage_repair_contract(stage_name, request, prior_outputs)
            )[:2000]
        elif isinstance(exc, (json.JSONDecodeError, ValidationError)):
            required_correction = (
                "Return one valid JSON object satisfying the frozen stage schema; "
                "preserve all substantive creative decisions from the retained response."
            )
        # Some SDKs wrap transport failures in a generic runner exception. The
        # sanitized message is still reliable evidence (for example,
        # "Request timed out."), so classification must not depend only on the
        # wrapper class name.
        failure_class = cls._failure_class(exc, error_code, safe_message=safe_message)
        recovery_strategy, next_action = cls._recovery_plan(
            failure_class,
            retryable=isinstance(exc, (ProviderStageError, StageResponseError))
            and exc.retryable,
            error_code=error_code,
        )
        fingerprint_payload = {
            "failure_class": failure_class,
            "error_code": error_code,
            "response_sha256": response_sha256,
            "validation_issue_codes": issue_codes,
            "safe_summary": safe_message,
        }
        return StageFailureCapsule(
            failure_class=failure_class,  # type: ignore[arg-type]
            error_code=error_code,
            safe_summary=safe_message or exc.__class__.__name__,
            response_sha256=response_sha256,
            response_excerpt=excerpt,
            response_excerpt_truncated=(
                response_content is not None
                and len(response_content) > FAILURE_RESPONSE_EXCERPT_LIMIT
            ),
            validation_issue_codes=issue_codes,
            required_correction=required_correction,
            failure_fingerprint_sha256=cls._canonical_sha256(fingerprint_payload),
            recovery_strategy=recovery_strategy,
            next_action=next_action,
        )

    @staticmethod
    def _recovery_plan(
        failure_class: str,
        *,
        retryable: bool,
        error_code: str,
    ) -> tuple[str, str]:
        """Choose a bounded next strategy from evidence, never from luck."""

        if failure_class == "STRUCTURE":
            return (
                "LOCAL_STRUCTURE_REPAIR_BOUNDED",
                "Agent 会在当前阶段定向修复结构；只有连续重复且没有进展时才停止",
            )
        if failure_class == "CONTRACT":
            return (
                "DIRECTED_CONTRACT_REPAIR_BOUNDED",
                "Agent 会按真正的硬边界定向修复；连续无进展时保留证据并停止",
            )
        if failure_class == "TRANSIENT_PROVIDER":
            return (
                "ADAPTIVE_TRANSIENT_RETRY_BOUNDED",
                "Agent 会在当前阶段压缩上下文并分级退避重试；连续连接失败才转为异常",
            )
        if failure_class == "BUDGET":
            return (
                "STOP_BUDGET_BOUNDARY",
                "预算预测已阻断，不能继续消耗请求；应缩小任务或建立新的预算边界",
            )
        if failure_class == "TRUNCATED_RESPONSE":
            return (
                "STOP_TRUNCATED_RESPONSE",
                "响应被截断；需要缩小上下文或调整输出合同后再建立新策略",
            )
        if failure_class == "CONTENT_POLICY":
            return (
                "STOP_CONTENT_POLICY",
                "Provider 内容策略拒绝；需要改写触发内容，不能原样重试",
            )
        if failure_class == "TERMINAL_PROVIDER":
            return (
                "STOP_PROVIDER_ERROR",
                "Provider 已明确拒绝；核对配置或创建新方向，不复用原请求",
            )
        return (
            "STOP_UNKNOWN_FAILURE",
            "失败原因不足以安全自动修复；保留证据并要求人工决定下一策略",
        )

    @staticmethod
    def _failure_class(
        exc: Exception,
        error_code: str,
        *,
        safe_message: str = "",
    ) -> str:
        if isinstance(exc, StructuredOutputValidationError):
            return "CONTRACT"
        if isinstance(exc, (json.JSONDecodeError, ValidationError)):
            return "STRUCTURE"
        if error_code == "PROVIDER_RESPONSE_TRUNCATED":
            return "TRUNCATED_RESPONSE"
        if error_code == "PROVIDER_RESPONSE_FILTERED":
            return "CONTENT_POLICY"
        if "BUDGET" in error_code:
            return "BUDGET"
        if isinstance(exc, (ProviderStageError, StageResponseError)) and exc.retryable:
            return "TRANSIENT_PROVIDER"
        if OpenAIAgentEngine._is_transport_exception(exc) or any(
            marker in safe_message.lower()
            for marker in (
                "timeout",
                "timed out",
                "connection",
                "network",
                "temporarily unavailable",
                "service unavailable",
            )
        ):
            return "TRANSIENT_PROVIDER"
        if error_code.startswith("PROVIDER_"):
            return "TERMINAL_PROVIDER"
        return "UNKNOWN"

    @staticmethod
    def _validation_issue_codes(exc: Exception) -> list[str]:
        if isinstance(exc, ValidationError):
            codes: list[str] = []
            for error in exc.errors(include_url=False, include_input=False)[:16]:
                location = ".".join(str(part) for part in error.get("loc", ())) or "output"
                codes.append(f"{error.get('type', 'invalid')}:{location}"[:160])
            return codes
        if isinstance(exc, json.JSONDecodeError):
            return ["json_invalid"]
        if isinstance(exc, StructuredOutputValidationError):
            return ["stage_contract_invalid"]
        if isinstance(exc, (ProviderStageError, StageResponseError)):
            code = getattr(exc, "error_code", None)
            return [code.lower()] if code else []
        return []

    @classmethod
    def _capsule_contract(cls, capsule: StageFailureCapsule) -> dict[str, Any]:
        return {
            "version": capsule.version,
            "failure_class": capsule.failure_class,
            "error_code": capsule.error_code,
            "safe_summary": capsule.safe_summary,
            "response_sha256": capsule.response_sha256,
            "validation_issue_codes": capsule.validation_issue_codes,
            "required_correction": capsule.required_correction,
            "failure_fingerprint_sha256": capsule.failure_fingerprint_sha256,
            "recovery_strategy": capsule.recovery_strategy,
            "next_action": capsule.next_action,
        }

    @classmethod
    def _failure_contract_summary(cls, capsule: StageFailureCapsule) -> str:
        return cls._canonical_json(cls._capsule_contract(capsule))[:2000]

    @classmethod
    def _recovery_contract(
        cls,
        *,
        stage_name: str,
        stage_key: str,
        base_prompt: str,
        failed_attempt: StageAttempt,
    ) -> dict[str, Any]:
        capsule = failed_attempt.failure_capsule
        if capsule is None:
            raise ValueError("reflective recovery requires a persisted failure capsule")
        return {
            "version": "stage-reflective-recovery-v1",
            "task": "continue_failed_stage_with_directed_correction",
            "stage": stage_name,
            "stage_key": stage_key,
            "predecessor_attempt_id": failed_attempt.id,
            "predecessor_request_sha256": failed_attempt.request_sha256,
            "failure_contract": cls._capsule_contract(capsule),
            "failed_response_excerpt": capsule.response_excerpt,
            "base_stage_prompt": base_prompt,
            "required_outcome": (
                "Produce one complete corrected stage result. Preserve valid prior decisions, "
                "apply only the declared correction, and do not merely resample the original prompt."
            ),
        }

    @classmethod
    def _reflective_recovery_prompt(cls, recovery_contract: dict[str, Any]) -> str:
        return cls._canonical_json(recovery_contract)

    @staticmethod
    def _reflective_recovery_instructions(stage_name: str) -> str:
        return (
            f"You are the {stage_name} reflective recovery step. Use the persisted failure contract "
            "and retained response excerpt to correct the failed result. Preserve valid prior creative "
            "decisions, make a directed change, and return exactly one JSON object satisfying the "
            "original stage schema. Do not mention recovery or use Markdown."
        )

    @staticmethod
    def _adaptive_transient_instructions(
        stage_name: str,
        original: str,
        *,
        retry_number: int,
    ) -> str:
        return (
            f"{original}\n\n"
            f"This is adaptive provider recovery attempt {retry_number} for {stage_name}. The creative "
            "brief is unchanged; the transport strategy and serialized context have been compacted. "
            "Return only one complete JSON object satisfying the frozen schema. Do not mention recovery."
        )

    @classmethod
    def _compact_json_prompt(cls, prompt: str) -> str:
        """Losslessly compact nested JSON prompts without truncating creative material."""

        try:
            value = json.loads(prompt)
        except (TypeError, ValueError, json.JSONDecodeError):
            return prompt

        def compact_nested(item: Any, key: str | None = None) -> Any:
            if isinstance(item, dict):
                return {
                    child_key: compact_nested(child_value, child_key)
                    for child_key, child_value in item.items()
                }
            if isinstance(item, list):
                return [compact_nested(child) for child in item]
            if key == "base_stage_prompt" and isinstance(item, str):
                try:
                    return compact_nested(json.loads(item))
                except (TypeError, ValueError, json.JSONDecodeError):
                    return item
            return item

        return cls._canonical_json(compact_nested(value))

    @staticmethod
    def _recovery_made_no_progress(
        run: DirectionRun,
        failed_attempt: StageAttempt,
    ) -> bool:
        if failed_attempt.attempt_kind not in {
            "STRUCTURAL_REPAIR",
            "CONTRACT_REPAIR",
            "REFLECTIVE_RECOVERY",
        }:
            return False
        predecessor = next(
            (
                attempt
                for attempt in run.stage_attempts
                if attempt.id == failed_attempt.predecessor_attempt_id
            ),
            None,
        )
        return bool(
            predecessor is not None
            and predecessor.error_code == failed_attempt.error_code
            and predecessor.response_sha256 is not None
            and predecessor.response_sha256 == failed_attempt.response_sha256
        )

    @staticmethod
    def _automatic_recoveries_used(run: DirectionRun) -> int:
        return sum(
            attempt.initiated_by == "AUTOMATIC" for attempt in run.stage_attempts
        )

    @staticmethod
    def _current_recovery_episode_attempts(
        run: DirectionRun,
        stage_key: str,
    ) -> list[StageAttempt]:
        """Return automatic attempts belonging to the current bounded episode.

        A user resume or process recovery is a deliberate new episode after new
        evidence or a runtime intervention. It receives a fresh per-stage retry
        window, while the run-wide request/token budget and automatic recovery
        allowance remain cumulative and continue to cap total consumption.
        """

        stage_attempts = [
            attempt for attempt in run.stage_attempts if attempt.stage_key == stage_key
        ]
        last_anchor = -1
        for index, attempt in enumerate(stage_attempts):
            if attempt.initiated_by != "AUTOMATIC":
                last_anchor = index
        return stage_attempts[last_anchor + 1 :]

    @classmethod
    def _can_use_structural_repair(
        cls,
        run: DirectionRun,
        *,
        stage_key: str,
        exc: Exception,
        response_content: str | None,
    ) -> bool:
        if response_content is None or not cls._is_structural_error(exc):
            return False
        policy = run.budget_policy
        if isinstance(policy, AgentRunBudgetPolicyV2):
            if cls._automatic_recoveries_used(run) >= policy.automatic_recovery_allowance:
                return False
            structural_attempts = [
                attempt
                for attempt in run.stage_attempts
                if attempt.attempt_kind in {"STRUCTURAL_REPAIR", "CONTRACT_REPAIR"}
            ]
            if len(structural_attempts) >= policy.structural_repair_allowance:
                return False
            stage_structural_attempts = sum(
                attempt.attempt_kind in {"STRUCTURAL_REPAIR", "CONTRACT_REPAIR"}
                for attempt in cls._current_recovery_episode_attempts(run, stage_key)
            )
            return stage_structural_attempts < STRUCTURAL_REPAIRS_PER_STAGE
        return not any(
            attempt.repair_of_attempt_id is not None for attempt in run.stage_attempts
        )

    @classmethod
    def _can_use_transient_retry(
        cls,
        run: DirectionRun,
        *,
        stage_key: str,
        retryable: bool,
    ) -> bool:
        policy = run.budget_policy
        if (
            not retryable
            or not isinstance(policy, AgentRunBudgetPolicyV2)
            or run.search_round_id is not None
        ):
            return False
        if cls._automatic_recoveries_used(run) >= policy.automatic_recovery_allowance:
            return False
        transient_attempts = [
            attempt
            for attempt in run.stage_attempts
            if attempt.attempt_kind == "TRANSIENT_RETRY"
        ]
        if len(transient_attempts) >= policy.transient_retry_allowance:
            return False
        stage_transient_attempts = sum(
            attempt.attempt_kind == "TRANSIENT_RETRY"
            for attempt in cls._current_recovery_episode_attempts(run, stage_key)
        )
        return stage_transient_attempts < TRANSIENT_RETRIES_PER_STAGE

    @staticmethod
    def _validate_stage_output(
        output: Any,
        request: CreateProjectRequest,
        prior_outputs: DirectionOutputs,
    ) -> None:
        if isinstance(output, MusicCompilation):
            has_song_plan = output.song_plan is not None
            has_vocal_design = output.vocal_design is not None
            explicit_vocal = (
                request.creation_mode == "vocal_song" or request.vocals == "vocal"
            )
            explicit_instrumental = (
                request.creation_mode == "instrumental_music"
                or request.vocals == "instrumental"
            )
            if has_song_plan != has_vocal_design:
                raise StructuredOutputValidationError(
                    "Music Compiler must provide song_plan and vocal_design together"
                )
            package_vocal_status = output.generation_package.vocal_status
            if package_vocal_status == "undecided":
                raise StructuredOutputValidationError(
                    "Music Compiler must autonomously resolve vocal_status to required or forbidden "
                    "when the user leaves vocals open"
                )
            if has_song_plan and package_vocal_status != "required":
                raise StructuredOutputValidationError(
                    "Music Compiler with song_plan and vocal_design must set vocal_status=required"
                )
            if not has_song_plan and package_vocal_status != "forbidden":
                raise StructuredOutputValidationError(
                    "Music Compiler without song_plan and vocal_design must set vocal_status=forbidden"
                )
            if package_vocal_status == "forbidden" and (
                output.generation_package.lyric_direction
                or output.generation_package.lyric_content
            ):
                raise StructuredOutputValidationError(
                    "Instrumental Music Compiler output must omit lyric_direction and lyric_content"
                )
            if explicit_vocal and not has_song_plan:
                raise StructuredOutputValidationError(
                    "Music Compiler requires song_plan and vocal_design for a vocal project"
                )
            if explicit_instrumental and has_song_plan:
                raise StructuredOutputValidationError(
                    "Music Compiler cannot invent song_plan or vocal_design for an instrumental project"
                )
            if output.song_plan is not None:
                OpenAIAgentEngine._validate_stage_output(
                    output.song_plan,
                    request,
                    prior_outputs,
                )
                package_context = prior_outputs.model_copy(
                    deep=True,
                    update={"song_plan": output.song_plan},
                )
                OpenAIAgentEngine._validate_stage_output(
                    output.generation_package,
                    request,
                    package_context,
                )
            return

        if isinstance(output, SongPlan):
            vocal_sections = [
                section for section in output.sections if section.section_type == "vocal"
            ]
            sung_lines = [
                line.strip()
                for section in vocal_sections
                for line in section.lyrics
                if line.strip()
            ]
            if request.lyrics_seed and request.lyrics_fidelity == "preserve_exact":
                parsed_seed = parse_lyrics_seed(
                    request.lyrics_seed,
                    project_title=request.title,
                )
                failures = exact_lyrics_contract_failures(
                    parsed_seed,
                    sung_lines,
                    actual_origin=output.lyrics_origin,
                )
                if failures:
                    raise StructuredOutputValidationError(
                        "Songwriter supplied-lyrics contract failed: "
                        f"{','.join(failures)}; expected_lines={len(parsed_seed.lyric_lines)}; "
                        f"actual_lines={len(sung_lines)}"
                    )
            return

        if isinstance(output, GenerationPackage) and prior_outputs.song_plan is not None:
            planned_lines = tuple(
                line.strip()
                for section in prior_outputs.song_plan.sections
                if section.section_type == "vocal"
                for line in section.lyrics
                if line.strip()
            )
            packaged_lines = parse_lyrics_seed(
                output.lyric_content or "",
                allowed_section_labels=(
                    section.name for section in prior_outputs.song_plan.sections
                ),
            ).lyric_lines
            failures: list[str] = []
            if packaged_lines != planned_lines:
                failures.append("generation_package_lyrics_mismatch_song_plan")
            if request.lyrics_seed and request.lyrics_fidelity == "preserve_exact":
                parsed_seed = parse_lyrics_seed(
                    request.lyrics_seed,
                    project_title=request.title,
                )
                failures.extend(
                    failure
                    for failure in exact_lyrics_contract_failures(
                        parsed_seed,
                        packaged_lines,
                        actual_origin=prior_outputs.song_plan.lyrics_origin,
                    )
                    if failure not in failures
                )
            if failures:
                raise StructuredOutputValidationError(
                    "Prompt Engineer lyric handoff contract failed: "
                    f"{','.join(failures)}; planned_lines={len(planned_lines)}; "
                    f"packaged_lines={len(packaged_lines)}"
                )

    @staticmethod
    def _stage_repair_contract(
        stage_name: str,
        request: CreateProjectRequest,
        prior_outputs: DirectionOutputs,
    ) -> dict[str, Any]:
        if (
            stage_name in {"Songwriter", "Music Compiler"}
            and request.lyrics_seed
            and request.lyrics_fidelity == "preserve_exact"
        ):
            contract = OpenAIAgentEngine._lyrics_contract_payload(request)
            contract["rule"] = (
                "Preserve every required user line verbatim, in order, and at least its supplied duplicate count. "
                "Original additions are allowed; set lyrics_origin=mixed whenever any sung line is added."
            )
            return contract
        if stage_name == "Prompt Engineer" and prior_outputs.song_plan is not None:
            planned_lines = [
                line.strip()
                for section in prior_outputs.song_plan.sections
                if section.section_type == "vocal"
                for line in section.lyrics
                if line.strip()
            ]
            return {
                "required_lyric_lines_in_order": planned_lines,
                "rule": (
                    "Copy the approved SongPlan sung lines exactly in order and with identical duplicate counts. "
                    "Section labels may be added, but sung lines may not be added, removed, merged, split, "
                    "paraphrased, or reordered."
                ),
            }
        return {
            "rule": "Correct only the reported stage-contract violation and preserve all other valid decisions."
        }

    @staticmethod
    def _repair_instructions(stage_name: str, *, contract_repair: bool = False) -> str:
        if contract_repair:
            return (
                f"You are the {stage_name} stage-contract repair step. Correct only the declared validation failure "
                "in the prior response and obey the supplied hard_contract exactly. Preserve every other valid "
                "creative decision. Do not re-run upstream analysis, mention the repair process, or use Markdown. "
                "Return exactly one JSON object satisfying the schema."
            )
        return (
            f"You are the {stage_name} structure repair step. Repair only the JSON structure of the prior "
            "response so it satisfies the supplied schema. Preserve the prior response's substantive creative "
            "decisions. Do not add a new direction, re-run upstream analysis, mention the repair process, or use "
            "Markdown. Return exactly one JSON object."
        )

    @staticmethod
    def _repair_prompt(
        stage_name: str,
        output_type: type[Any],
        validation_error: str,
        previous_response: str,
        *,
        hard_contract: dict[str, Any] | None = None,
    ) -> str:
        payload: dict[str, Any] = {
            "task": (
                "repair_stage_contract_only"
                if hard_contract is not None
                else "repair_structured_output_only"
            ),
            "stage": stage_name,
            "schema": output_type.model_json_schema(),
            "validation_error": validation_error,
            "previous_response": previous_response[:24_000],
        }
        if hard_contract is not None:
            payload["hard_contract"] = hard_contract
        return json.dumps(payload, ensure_ascii=False, sort_keys=True)

    @staticmethod
    def _stage_output_present(outputs: DirectionOutputs, stage_key: str) -> bool:
        checks = {
            "understanding_&_direction": (
                outputs.creative_brief is not None
                and outputs.emotion_profile is not None
                and outputs.music_dna is not None
            ),
            "music_compiler": (
                bool(outputs.arrangement)
                and outputs.sound_plan is not None
                and outputs.generation_package is not None
            ),
            "evaluation_&_revision": outputs.critique is not None,
            "creative_analyst": outputs.creative_brief is not None,
            "music_director": (
                outputs.emotion_profile is not None and outputs.music_dna is not None
            ),
            "songwriter": outputs.song_plan is not None,
            "composer": bool(outputs.arrangement),
            "vocal_designer": outputs.vocal_design is not None,
            "sound_designer": outputs.sound_plan is not None,
            "prompt_engineer": outputs.generation_package is not None,
            "critic": outputs.critique is not None,
            "revision_auditor": outputs.revision_assessment is not None,
        }
        return checks.get(stage_key, False)

    @staticmethod
    def _source_prompt(
        request: CreateProjectRequest,
        source_assets: list[CreativeSourceAsset],
        work_order: CreativeWorkOrder | CreativeWorkOrderV2 | None = None,
    ) -> str:
        return json.dumps(
            {
                "task": (
                    "Analyze the project and its observed creative-source evidence. Preserve the intent kernel "
                    "while leaving broad creative space. A source marked open_interpretation is a spark, not a "
                    "constraint. Never claim image semantics when analysis_status says multimodal analysis is needed. "
                    "When MiniMax visual evidence is present, attribute it to the recorded MiniMax capability and treat it as fallible model "
                    "observation—not ground truth, user intent, rights clearance, or a command to imitate the image."
                ),
                "source": request.model_dump(mode="json"),
                "creative_work_order": (
                    work_order.model_dump(mode="json") if work_order is not None else None
                ),
                "creative_source_evidence": creative_source_context(source_assets),
                "evidence_boundary": (
                    "Creative stages consume attributed source evidence. New image evidence is distilled once by "
                    "MiniMax-M3 from the exact checksummed image; historical MiniMax Vision evidence remains labeled "
                    "with its original capability. Image dimensions alone are not image understanding, and neither "
                    "visual model output nor file metadata is ground truth."
                ),
                "creative_stance_contract": {
                    "purpose": (
                        "Separate attributable source observations from the Agent's proposed creative reading."
                    ),
                    "observed_evidence": (
                        "Use only explicit user statements or recorded source evidence; identify the origin in each item."
                    ),
                    "agent_proposal": (
                        "May make a creative leap, but label it as the Agent's proposal rather than a source fact."
                    ),
                    "default_for_open_image_material": (
                        "When only an open image/material is available and the user supplied no story facts, use "
                        "mode=atmosphere_first. Do not turn people, relationships, identities, places, or unseen "
                        "events into facts."
                    ),
                },
                "creative_priority_contract": {
                    "priority_order": [
                        "current project hard constraints and explicit user facts",
                        "current project selected style cues and supplied creative material",
                        "compatible cross-project listening preferences",
                        "system exploration suggestions",
                    ],
                    "selected_style_cues": (
                        "Every selected style cue is a current-project creative anchor, not a decorative label. "
                        "Translate each cue into audible choices in music_dna such as groove, harmonic language, "
                        "instrument roles, texture, dynamic behavior, or an explicit avoidance."
                    ),
                    "conflict_policy": (
                        "Creation mode, rights, supplied lyrics, and explicit current-project instructions prevail. "
                        "When a style cue conflicts with one of them, adapt the cue to a compatible audible mechanism; "
                        "do not silently ignore it or replace it with a generic house style."
                    ),
                    "personal_taste_boundary": (
                        "Cross-project taste evidence may refine a compatible decision only. It must not introduce a "
                        "fixed instrument, Hook, chorus, bridge, or dynamic template merely because it worked in another project."
                    ),
                },
            },
            ensure_ascii=False,
            indent=2,
        )

    @staticmethod
    def _context_prompt(
        request: CreateProjectRequest,
        outputs: DirectionOutputs,
        task: str,
        source_assets: list[CreativeSourceAsset] | None = None,
        work_order: CreativeWorkOrder | CreativeWorkOrderV2 | None = None,
        *,
        stage_contract: dict[str, Any] | None = None,
    ) -> str:
        payload: dict[str, Any] = {
            "task": task,
            "source": request.model_dump(mode="json"),
            "creative_work_order": (
                work_order.model_dump(mode="json") if work_order is not None else None
            ),
            "creative_source_evidence": creative_source_context(source_assets or []),
            "approved_upstream_outputs": outputs.model_dump(mode="json", exclude_none=True),
        }
        if stage_contract is not None:
            payload["stage_contract"] = stage_contract
        return json.dumps(payload, ensure_ascii=False, indent=2)

    @staticmethod
    def _music_compiler_context_prompt(
        request: CreateProjectRequest,
        outputs: DirectionOutputs,
        task: str,
        creative_contract: CreativeContract | None,
        *,
        stage_contract: dict[str, Any] | None = None,
    ) -> str:
        """Build the one compact handoff for the new Music Compiler stage.

        ``Understanding & Direction`` is the only stage that needs the raw
        source-evidence packet and the full Work Order. Repeating both here is
        not a stronger creative contract: it is a bulky, competing copy of
        material the upstream stage has already distilled. The Compiler still
        receives every original user field, the frozen compact contract, and
        all approved upstream decisions.

        Historical eight-stage Runs deliberately continue to use
        ``_context_prompt``. Their persisted Work Order, stage graph, and
        request behavior remain readable and hash-compatible.
        """

        payload: dict[str, Any] = {
            "context_version": "music-compiler-compact-context-v1",
            "task": task,
            "user_requirements": request.model_dump(mode="json"),
            "creative_contract": (
                creative_contract.model_dump(mode="json")
                if creative_contract is not None
                else None
            ),
            "approved_upstream_outputs": outputs.model_dump(
                mode="json",
                exclude_none=True,
            ),
            "context_provenance": {
                "user_requirements": (
                    "Original project request. Treat its explicit constraints and supplied lyrics as authoritative."
                ),
                "creative_contract": (
                    "Frozen compact handoff distilled from the Work Order; it carries the relevant constraints, "
                    "preferences, open variables, quality targets, active-source IDs, and evidence references."
                    if creative_contract is not None
                    else "No compact contract was available; do not invent missing source facts."
                ),
                "approved_upstream_outputs": (
                    "The completed Understanding & Direction result. Preserve its valid creative decisions unless "
                    "the original user requirements explicitly require otherwise."
                ),
                "creative_priority": (
                    "Selected style cues in user_requirements are current-project creative anchors and outrank "
                    "cross-project taste preferences or system suggestions. Preserve their audible groove, harmonic, "
                    "instrumental, textural, dynamic, or avoidance mechanisms throughout arrangement and sound design. "
                    "Do not add piano, a Hook, a chorus/bridge form, or a standard rise-and-release arc solely from memory."
                ),
                "omitted_duplicate_context": [
                    "creative_work_order",
                    "creative_source_evidence",
                ],
                "evidence_boundary": (
                    "Raw source evidence was already consumed by Understanding & Direction and remains persisted "
                    "for audit. Do not reconstruct source facts beyond the user requirements, compact contract, and "
                    "approved upstream outputs; model observations are not user facts."
                ),
            },
        }
        if stage_contract is not None:
            payload["stage_contract"] = stage_contract
        return json.dumps(payload, ensure_ascii=False, indent=2)

    @staticmethod
    def _lyrics_contract_payload(request: CreateProjectRequest) -> dict[str, Any]:
        if not request.lyrics_seed:
            return {
                "lyrics_fidelity": request.lyrics_fidelity,
                "source_sha256": None,
                "required_lyric_lines_in_order": [],
                "source_stanzas": [],
                "classified_non_lyrics": {},
                "origin_policy": "No supplied lyric lines: create original lyrics and set agent_original.",
            }
        parsed = parse_lyrics_seed(request.lyrics_seed, project_title=request.title)
        if request.lyrics_fidelity == "preserve_meaning":
            return {
                "lyrics_fidelity": "preserve_meaning",
                "source_sha256": parsed.raw_sha256_source,
                "required_lyric_lines_in_order": [],
                "source_stanzas_for_interpretation": [
                    {"name": stanza.name, "lines": list(stanza.lines)}
                    for stanza in parsed.stanzas
                ],
                "classified_non_lyrics": {
                    "titles": list(parsed.title_lines),
                    "section_labels": list(parsed.section_labels),
                    "separators": list(parsed.separator_lines),
                    "notes": list(parsed.note_lines),
                    "context": list(parsed.context_lines),
                },
                "origin_policy": (
                    "Preserve the source's semantic core and narrative facts, but rewrite freely for "
                    "singability, melody, rhythm and form. No verbatim-line contract applies. Set mixed "
                    "when source lines remain in the sung text; otherwise set agent_original."
                ),
            }
        if request.lyrics_fidelity == "inspiration_only":
            return {
                "lyrics_fidelity": "inspiration_only",
                "source_sha256": parsed.raw_sha256_source,
                "required_lyric_lines_in_order": [],
                "source_stanzas_for_inspiration": [
                    {"name": stanza.name, "lines": list(stanza.lines)}
                    for stanza in parsed.stanzas
                ],
                "classified_non_lyrics": {
                    "titles": list(parsed.title_lines),
                    "section_labels": list(parsed.section_labels),
                    "separators": list(parsed.separator_lines),
                    "notes": list(parsed.note_lines),
                    "context": list(parsed.context_lines),
                },
                "origin_policy": (
                    "Use the source only as a creative spark. Narrative, perspective, imagery, diction "
                    "and form may be transformed. No verbatim-line or semantic-preservation contract "
                    "applies; use agent_original unless actual supplied sung lines remain."
                ),
            }
        return {
            "lyrics_fidelity": "preserve_exact",
            "source_sha256": parsed.raw_sha256_source,
            "required_lyric_lines_in_order": list(parsed.lyric_lines),
            "source_stanzas": [
                {"name": stanza.name, "lines": list(stanza.lines)}
                for stanza in parsed.stanzas
            ],
            "classified_non_lyrics": {
                "titles": list(parsed.title_lines),
                "section_labels": list(parsed.section_labels),
                "separators": list(parsed.separator_lines),
                "notes": list(parsed.note_lines),
                "context": list(parsed.context_lines),
            },
            "source_line_count": len(parsed.lyric_lines),
            "origin_policy": (
                "No supplied lyric lines were identified: create original lyrics and set agent_original."
                if not parsed.lyric_lines
                else "Preserve every required line in order and at least its supplied duplicate count. "
                "If no new sung lines are added, set user_provided; if any original lines are added, set mixed. "
                "Do not infer that more sections or lines are required from a house song form."
            ),
        }

    @staticmethod
    def _revision_prompt(
        base_prompt: str,
        revision_context: dict[str, Any],
        stage_name: str,
    ) -> str:
        task_mode = (
            "listening_feedback_revision"
            if isinstance(revision_context.get("take_feedback"), dict)
            else (
                "user_plan_revision"
                if isinstance(revision_context.get("user_plan_refinement"), dict)
                else "critic_directed_revision"
            )
        )
        return json.dumps(
            {
                "task_mode": task_mode,
                "stage": stage_name,
                "base_stage_prompt": base_prompt,
                "revision_context": OpenAIAgentEngine._revision_context_for_stage(
                    revision_context,
                    stage_name,
                ),
                "required_outcome": (
                    "Produce a complete optimized replacement, not comments about how one might revise it."
                ),
            },
            ensure_ascii=False,
            indent=2,
        )

    @staticmethod
    def _revision_context_for_stage(
        revision_context: dict[str, Any],
        stage_name: str,
    ) -> dict[str, Any]:
        """Project frozen revision memory to the evidence each stage needs.

        The complete context remains persisted and hashed by the service. This
        projection avoids resending every parent output to every language-model stage.
        """

        projected = {
            key: value
            for key, value in revision_context.items()
            if key
            in {
                "context_version",
                "version",
                "parent_run_id",
                "parent_revision_number",
                "parent_status",
                "user_instruction",
                "critic_focus",
                "critic_reference",
                "deterministic_quality_failures",
                "take_feedback",
                "user_plan_refinement",
            }
        }
        baseline_key = (
            "baseline_complete_outputs"
            if "baseline_complete_outputs" in revision_context
            else "baseline_outputs"
        )
        baseline = revision_context.get(baseline_key)
        if not isinstance(baseline, dict):
            return projected
        if stage_name == "Understanding & Direction":
            keys = {"creative_brief", "creative_stance", "emotion_profile", "music_dna"}
        elif stage_name == "Music Compiler":
            keys = {
                "song_plan",
                "arrangement",
                "vocal_design",
                "sound_plan",
                "generation_package",
            }
        else:
            keys = {"critique", "revision_assessment"}
        projected[baseline_key] = {
            key: value for key, value in baseline.items() if key in keys
        }
        return projected

    @staticmethod
    def _search_prompt(
        base_prompt: str,
        search_context: dict[str, Any],
        stage_name: str,
    ) -> str:
        return json.dumps(
            {
                "task_mode": "bounded_creative_search",
                "stage": stage_name,
                "base_stage_prompt": base_prompt,
                "creative_search_context": search_context,
                "required_outcome": (
                    "Return one complete direction that embodies this role's structural contract."
                ),
            },
            ensure_ascii=False,
            indent=2,
        )

    @staticmethod
    def _creative_instructions(creation_mode: str) -> str:
        return (
            f"You are a Creative Analyst for a {creation_mode} music project. Convert the user's words into a "
            "concrete creative thesis, expressive function, a minimal intent kernel, creative freedoms, assumptions "
            "worth challenging, and open questions. Do not turn every uploaded source detail into a constraint. "
            "Only explicit user facts, rights boundaries, and fixed delivery uses belong in non_negotiables. The source may be "
            "a feeling, story, lyric idea, listening use, or production problem—not necessarily imagery. Do not name "
            "or imitate artists. Distinguish extracted text, user notes, image metadata, your proposals, and unresolved "
            "questions. Never infer image subject or mood from its filename or dimensions. If the creation mode or "
            "vocal role is not specified by the user, treat it as an open creative variable rather than a request for "
            "human approval. Evaluate the work's purpose and recommend the choice that best serves it; the Music "
            "Compiler must resolve that choice before a generation package can be complete. For the combined "
            "Understanding & Direction output, return creative_stance: observed_evidence must be traceable to an "
            "explicit user statement or recorded source evidence and name that origin; agent_proposal may invent a "
            "creative reading but must clearly remain the Agent's proposal. Include must_preserve, must_avoid, and "
            "assumptions. When only an open image/material exists and the user did not provide story facts, choose "
            "mode=atmosphere_first. Never promote a person, relationship, identity, location, or unseen event from "
            "an image/model observation into a user fact."
        )

    @staticmethod
    def _music_direction_instructions(creation_mode: str) -> str:
        return (
            f"You are the Music Director for creation_mode={creation_mode}. Turn the approved brief into bounded "
            "emotion axes and specific Music DNA. Every choice must serve the work's declared listening function, "
            "form, and emotional conflict. Avoid defaulting to ambient, cinematic language, or a four-act score arc "
            "unless the source actually supports those choices."
        )

    @staticmethod
    def _composer_instructions(creation_mode: str, duration: int) -> str:
        mode_rule = {
            "vocal_song": "Use a singable song form and align sections with the approved Songwriter output.",
            "screen_score": "Use cue logic and synchronization language only where the user's source supplies picture context.",
            "game_score": "Design loop-safe or state-aware musical sections and state where transitions can occur.",
            "functional_music": "Prioritize sustained use, low fatigue, continuity, and the declared functional goal.",
            "remix_arrangement": "Plan transformation from text notes only; never claim to have analyzed unheard reference audio.",
            "experimental_sound": "Let material, gesture, density, and silence drive the form instead of forcing verse/chorus.",
            "instrumental_music": "Choose a musically justified form; do not default to screen-cue language.",
            "undecided": "Choose the musical form that best serves the approved thesis; do not defer the choice merely because the user left the field open.",
        }.get(creation_mode, "Choose a musically justified form.")
        return (
            f"You are the Composer. Treat {duration} seconds as the delivery target, not a provider-shaped stopwatch. "
            "Choose as many or as few musically justified sections as the work needs. Pickup, silence, overlap, "
            "asynchronous layers, through-composition and an intentionally open ending are allowed when they serve "
            "the creative thesis; timestamps must still describe each proposed event clearly. Describe audible "
            "compositional and arrangement actions, not vague moods. "
            "For the whole form, make the musical mechanics explicit: tonal centre/mode and harmonic motion, "
            "groove or subdivision, recurring motif, register, density, instrumentation entrances/exits, and a "
            "deliberate energy peak and release. Encode section-specific changes in narrative_function and "
            "sound_actions; a list of adjectives is not an arrangement. For a vocal song, align every section to "
            "the SongPlan's lyric function and breathable phrasing. "
            f"{mode_rule}"
        )

    @staticmethod
    def _songwriter_instructions(language: str) -> str:
        return (
            f"You are an original Songwriter. Before drafting, choose and return a lyric_expression_strategy. Decide "
            "between poetic, conversational, direct, narrative, and hybrid by reading the authoritative creation_mode, "
            "the approved MusicDNA.genre and BPM, the approved emotional conflict, the user's intent and declared "
            "listening/audience function, the appropriate narrative distance, and the role of each planned song section. "
            "Write the rationale before drafting lyrics. Do not default to literary or image-heavy writing merely because "
            "it sounds artistic; poetic writing is not inherently better than plain speech or direct expression. "
            "Calibrate directness, imagery_density, colloquiality, and rhyme_priority from 0 to 1, give a non-empty "
            "evidence-based rationale, and state how the hook should communicate. Then make the vocabulary, sentence "
            f"shape, imagery, rhyme, and hook follow that decision. Draft complete, singable lyrics in {language}. "
            "If the project fixes 中文, 英文, or 中英文, obey it exactly; 中英文 must use intentional language switches rather than accidental mixed diction. "
            "including a clear hook, section order, section purpose, vocal delivery, melodic strategy, lyrical arc, and "
            "avoid-list. Keep lines breathable at the selected BPM and vary density by section instead of packing prose "
            "into every bar. Every section must explicitly set role and section_type. Verse, pre-chorus, chorus, and bridge "
            "are vocal sections and require lyrics. Intro, interlude, solo, instrumental break, and an appropriate outro may "
            "set section_type=instrumental and then may use an empty lyrics list. Do not force a fixed number of sections "
            "or sung lines; completeness follows the work's musical form. The frozen Work Order deterministically separates "
            "actual sung lines from titles, section labels, separators, and author notes. Obey stage_contract.lyrics_fidelity: "
            "preserve_exact requires every identified sung line verbatim and in order; preserve_meaning allows musical rewriting "
            "while keeping the semantic core and narrative facts; inspiration_only permits original transformation. Set "
            "lyrics_origin from actual sung-line provenance rather than from the mere presence of source material. "
            "Do not copy existing songs, imitate a named artist, or leave placeholder lyrics. "
            "The melodic_strategy must name contour, register, phrase length, rhythmic/syllabic density, and how "
            "the hook changes from verse to chorus; vocal_delivery must state attack, breath, emphasis, and where "
            "space is left for the melody. Treat lyrics as performable musical material, not prose placed in sections."
        )

    @staticmethod
    def _vocal_instructions(preference: str = "agent_decides") -> str:
        preference_rule = {
            "male_lead": "The user chose a male lead-vocal target. Design an original male lead character without naming, cloning, or imitating any real singer.",
            "female_lead": "The user chose a female lead-vocal target. Design an original female lead character without naming, cloning, or imitating any real singer.",
            "duet": "The user chose a male/female duet target. Design conversational alternation and convergence as performance metadata, never as sung 男/女 labels.",
        }.get(preference, "The user left lead-vocal identity open; choose only what serves the work.")
        return (
            "You are a Vocal Designer. Specify role, character, vocal range, delivery, harmony, processing, pronunciation, "
            "and avoid-list in performance terms. Map register, breath, attack, sustained-note strategy, consonant "
            "density, and harmony entry/exit to the song's section energy. If source lyrics contain 男/女 or "
            "Male/Female line labels, treat them as performance metadata and never as sung words. Do not identify, "
            f"clone, or imitate a real singer's voice. {preference_rule} This is a "
            "text performance plan, not generated singing and not evidence that audio was heard."
        )

    @staticmethod
    def _sound_instructions(creation_mode: str, vocal_status: str) -> str:
        space_rule = {
            "required": "Preserve intelligibility and spectral space for the planned lead vocal.",
            "forbidden": "Do not invent a vocal role for this explicitly instrumental work.",
            "undecided": "Decide whether vocals materially improve the work. If yes, preserve intelligibility and spectral space for the complete planned vocal; if no, commit to an instrumental mix with no sung role. Do not return an unresolved vocal state.",
        }[vocal_status]
        if creation_mode == "screen_score":
            space_rule += " Preserve room for dialogue only if dialogue is part of the supplied brief."
        return (
            "You are a Sound Designer. Assign distinct foreground, midground, and background roles, spatial strategy, "
            "dynamic strategy, mix notes, and avoid-list. Tie each layer to section entrances, exits, density, "
            "transients, low-end ownership, and the planned peak/release so the arrangement can create contrast. "
            f"{space_rule} Never claim to have heard an audio reference."
        )

    @staticmethod
    def _prompt_instructions(creation_mode: str, vocal_status: str) -> str:
        lyric_rule = {
            "required": "Set vocal_status=required and summarize performance intent in lyric_direction. SongPlan is the single lyric source of truth; set lyric_content=null because the application renders the reviewed SongPlan lyrics deterministically for provider delivery.",
            "forbidden": "Set vocal_status=forbidden and lyric_direction/lyric_content to null; this work is explicitly instrumental, so do not introduce vocals or lyrics.",
            "undecided": "The user delegated the creative choice: choose a vocal work by returning a complete song_plan and vocal_design, or choose an instrumental work by omitting both. Never ask the user to decide. Set lyric_content=null because the application renders reviewed SongPlan lyrics deterministically; do not duplicate them in the generation package.",
        }[vocal_status]
        return (
            f"You compile a bilingual manual generation package for creation_mode={creation_mode}. adapter_mode must be "
            "manual_only and "
            "generation_status must be NOT_CONNECTED. Never claim submission or audio creation. Do not imitate living artists. "
            "Do not include the names of existing films, television shows, games, franchises, songs, albums, or other "
            "protected works in provider-facing prompts. Translate any user reference into original musical attributes "
            "and make the result explicitly original and non-imitative. Preserve musical mechanics (tempo, mode, "
            "groove, contour, dynamics, arrangement actions, and vocal delivery) when compacting the provider prompt. "
            "Role labels belong in lyric_direction/performance instructions, never in lyric_content sent as sung text. "
            + lyric_rule
        )

    @staticmethod
    def _critic_instructions(creation_mode: str) -> str:
        return (
            f"You are an Evidence Critic for creation_mode={creation_mode}. Audit the frozen Creative Work Order, "
            "work-specific acceptance rubric, factual and rights constraints, internal consistency, differentiation, and "
            "provider projection. Do not impose a house style, penalize novelty merely for being unfamiliar, or average away "
            "creative tension. For songs, review lyric and vocal-plan coherence, melodic contour, phrase density, "
            "harmonic/tonal logic, section contrast, dynamic peak/release, and whether arrangement actions are audible "
            "rather than decorative prose; for other modes, use their declared function. "
            "Separate what the structured text proves from criteria that still require physical audio, audio review, or human "
            "judgment. overall_score and dimension scores are uncalibrated within-run text-review signals only: they are not "
            "music-quality measurements, are not expected to rise after optimization, and must never be compared or ranked "
            "across runs. You have not heard audio; set score_basis=UNCALIBRATED_TEXT_SELF_REVIEW, "
            "score_comparability=NOT_COMPARABLE_ACROSS_RUNS and audio_evidence_status=NOT_LISTENED. Never claim sonic "
            "quality, vocal quality, source-audio analysis, or generation success."
        )

    @staticmethod
    def _input_summary(request: CreateProjectRequest, outputs: DirectionOutputs) -> str:
        populated = [name for name, value in outputs.model_dump().items() if value]
        return f"project={request.title}; upstream={','.join(populated) or 'source_only'}"

    @staticmethod
    def _output_summary(output: Any) -> str:
        if isinstance(output, CreativeBrief):
            return output.theme[:160]
        if isinstance(output, MusicDirectionDecision):
            return f"{output.music_dna.genre}; {output.music_dna.bpm} BPM"
        if isinstance(output, SongPlan):
            return f"{output.working_title}; {len(output.sections)} lyric sections"
        if isinstance(output, ArrangementPlan):
            return f"{len(output.sections)} contiguous sections"
        if isinstance(output, VocalDesign):
            return f"{output.voice_role}; {output.delivery[:120]}"
        if isinstance(output, SoundPlan):
            return output.spatial_strategy[:160]
        if isinstance(output, GenerationPackage):
            return f"{output.adapter_mode}/{output.generation_status}"
        if isinstance(output, Critique):
            return f"review_score={output.overall_score}"
        if isinstance(output, RevisionAssessment):
            addressed = sum(
                item.status == "addressed" for item in output.dispositions
            )
            return f"revision_dispositions={len(output.dispositions)}; addressed={addressed}"
        return output.__class__.__name__

    @staticmethod
    def _validate_revision_assessment(
        revision_context: dict[str, Any],
        assessment: RevisionAssessment | None,
    ) -> None:
        """Keep the Auditor advisory instead of turning prose into a gate.

        The structured schema already preserves every disposition and its
        evidence. Exact string coverage is not a delivery invariant: models
        can faithfully summarize an earlier suggestion without reproducing it
        byte-for-byte, and unresolved-item labels are presentation metadata.
        Those differences stay visible for review but must not discard an
        otherwise complete creative direction.
        """

        if assessment is None:
            # Revision Auditor is an advisory evidence layer. A missing review
            # never invalidates the already-preserved revised direction.
            return
        focus = revision_context.get("critic_focus")
        take_feedback = revision_context.get("take_feedback")
        user_plan_refinement = revision_context.get("user_plan_refinement")
        if (
            not isinstance(focus, dict)
            and not isinstance(take_feedback, dict)
            and not isinstance(user_plan_refinement, dict)
        ):
            raise QualityGateError(["revision_context_invalid"])

    @staticmethod
    def _safe_error(exc: Exception) -> str:
        if isinstance(exc, ValidationError):
            issues = []
            for error in exc.errors(include_url=False, include_input=False)[:8]:
                location = ".".join(str(part) for part in error.get("loc", ())) or "output"
                issues.append(f"{location}: {error.get('msg', 'invalid value')}")
            return ("Structured output schema mismatch: " + "; ".join(issues))[:500]
        if isinstance(exc, json.JSONDecodeError):
            return (
                f"Invalid JSON at line {exc.lineno}, column {exc.colno}: {exc.msg}"
            )[:500]
        message = str(exc).strip() or exc.__class__.__name__
        message = re.sub(r"https?://errors\.pydantic\.dev/\S+", "", message)
        message = re.sub(r"\s*\[input_value=.*?input_type=.*?\]", "", message, flags=re.DOTALL)
        message = " ".join(message.split())
        return message[:500]

    @staticmethod
    def _is_transport_exception(exc: Exception) -> bool:
        """Recognize SDK transport failures without importing a provider SDK.

        The OpenAI-compatible clients expose timeout/connection errors with
        names such as ``APITimeoutError`` and ``APIConnectionError``.  Those
        classes are not guaranteed to inherit Python's ``TimeoutError`` or
        ``ConnectionError`` (and importing the optional SDK here would make
        the local test/runtime path brittle), so classification must use the
        stable semantic marker in the exception name/message as a fallback.
        """
        if isinstance(exc, (TimeoutError, ConnectionError)):
            return True
        name = exc.__class__.__name__.lower()
        message = str(exc).lower()
        return any(
            marker in name or marker in message
            for marker in (
                "timeout",
                "connection",
                "network",
                "temporarily unavailable",
                "service unavailable",
            )
        )

    @staticmethod
    def _is_retryable(exc: Exception) -> bool:
        status_code = getattr(exc, "status_code", None)
        if status_code in {408, 409, 429, 500, 502, 503, 504}:
            return True
        if OpenAIAgentEngine._is_transport_exception(exc):
            return True
        name = exc.__class__.__name__.lower()
        message = str(exc).lower()
        return any(
            marker in name or marker in message
            for marker in ("timeout", "connection", "ratelimit", "temporarily unavailable")
        )


class _AgentSpec:
    """Tiny test-facing stand-in for the SDK Agent object."""

    def __init__(self, name: str, instructions: str, output_type: type[Any], model: str):
        self.name = name
        self.instructions = instructions
        self.output_type = output_type
        self.model = model
