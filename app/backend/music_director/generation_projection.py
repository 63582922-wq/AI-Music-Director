"""Provider-neutral music intent and exact local provider projection.

This module is deliberately pure.  It accepts an already-frozen project/run
snapshot, delegates provider request construction to the production
preflight compilers, and returns immutable audit contracts.  It does not read
credentials, write repository state, create a GenerationJob, or use a network.

``payload_sha256`` is only the SHA-256 of ``payload_bytes``.  It is not the
``GenerationJob.request_sha256`` authorization binding, which also binds
project/run identity, billing, compiler, duration, and route metadata.
"""

from __future__ import annotations

import hashlib
import re
from copy import deepcopy
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .eleven_music_adapter import ELEVEN_MUSIC_MODEL_ID, ELEVEN_MUSIC_OUTPUT_FORMAT
from .generation_contracts import (
    GenerationLyricSection,
    GenerationLyricsContract,
    GenerationRequirement,
    GenerationRevisionDirective,
    IntentProjectionCoverage,
    MusicGenerationIntent,
    MusicIdentityIntent,
    ProjectionLossReport,
    SectionGenerationIntent,
    SoundGenerationIntent,
    VocalGenerationIntent,
    coverage_item,
    projection_loss_report,
    section_role,
)
from .generation import (
    GENERATION_COMPILER_VERSION,
    GenerationPreflightError,
    canonical_json_bytes,
    canonical_sha256,
    compile_generation_preflight_from_intent,
)
from .minimax_generation import (
    MINIMAX_COMPILER_VERSION,
    MINIMAX_DEFAULT_MODEL_ID,
    MINIMAX_OUTPUT_FORMAT,
    compile_minimax_generation_preflight_from_intent,
)
from .mureka_music_adapter import (
    MUREKA_COMPILER_VERSION,
    MUREKA_MAX_PROMPT_CHARACTERS,
    MUREKA_MAX_PROMPT_UTF8_BYTES,
    MUREKA_MODEL_ID,
    MUREKA_OUTPUT_FORMAT,
)
from .stable_audio_adapter import (
    STABLE_AUDIO_COMPILER_VERSION,
    STABLE_AUDIO_CREDITS_PER_GENERATION,
    STABLE_AUDIO_MODEL_ID,
    STABLE_AUDIO_OUTPUT_FORMAT,
)
from .sunoapi_adapter import (
    SUNOAPI_COMPILER_VERSION,
    SUNOAPI_OUTPUT_FORMAT,
)
from .sunoapi_generation import (
    SUNOAPI_PRICING_SOURCE_URL,
    compile_sunoapi_generation_preflight_from_intent,
)
from .models import (
    CreativeProject,
    CreativeSourceAnalysisStatus,
    CreativeSourceFidelity,
    CreativeSourceKind,
    CreativeSourceUse,
    DirectionRun,
    GenerationDurationMode,
    SongPlan,
)
from .revision_source import has_authorized_source_lineage
from .creative_skill_packs import validate_skill_pack_outputs


ProjectionAdapter = Literal[
    "eleven_music",
    "minimax_music",
    "mureka_music",
    "stable_audio",
    "sunoapi_org",
]
ProjectionTransform = Literal["direct", "compiled", "approximate", "unsupported"]
ProjectionRoute = Literal[
    "eleven_music.simple_prompt",
    "eleven_music.composition_plan",
    "minimax_music.text_lyrics",
    "mureka_music.text_lyrics",
    "mureka_music.instrumental",
    "stable_audio.text_to_audio",
    "sunoapi_org.custom_vocal",
    "sunoapi_org.custom_instrumental",
]

# Public compatibility alias.  New code should use the v2 name from
# ``generation_contracts``; keeping this import surface avoids breaking local
# clients while removing the old incomplete v1 shape.
LyricsIntentContract = GenerationLyricsContract


class _ProjectionModel(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        str_strip_whitespace=True,
    )


class InputSourceEvidence(_ProjectionModel):
    """One frozen creative source and the evidence available to the run.

    Original source bytes are never part of a text-to-music payload compiled
    by this module.  The run may consume a traceable extraction or analysis,
    but the provider receives only the reviewed DirectionRun projection.
    """

    asset_id: str
    asset_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    kind: CreativeSourceKind
    semantic_role: CreativeSourceUse
    fidelity: CreativeSourceFidelity
    active: bool
    analysis_status: CreativeSourceAnalysisStatus
    analysis_boundary: str
    extraction_method: str | None = None
    extracted_text_sha256: str | None = Field(
        default=None,
        pattern=r"^[0-9a-f]{64}$",
    )
    semantic_analysis_sha256: str | None = Field(
        default=None,
        pattern=r"^[0-9a-f]{64}$",
    )
    deterministic_audio_analysis_sha256: str | None = Field(
        default=None,
        pattern=r"^[0-9a-f]{64}$",
    )
    provider_transfer: Literal["NOT_TRANSFERRED"] = "NOT_TRANSFERRED"


class InputBrief(_ProjectionModel):
    version: Literal["music-input-brief-v1"] = "music-input-brief-v1"
    project_id: str
    run_id: str
    source_revision: int = Field(ge=1)
    source_snapshot_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    title: str
    user_inspiration: str
    delivery_context: str
    creation_mode: str
    target_duration_ms: int = Field(ge=3_000, le=1_800_000)
    requested_vocals: str
    lyrics_language: str
    lyrics_seed_sha256: str | None = Field(
        default=None,
        pattern=r"^[0-9a-f]{64}$",
    )
    source_vocal_direction: str | None = None
    reference_notes: str | None = None
    sources: tuple[InputSourceEvidence, ...] = ()
    provider_input_boundary: Literal[
        "DISTILLED_DIRECTION_ONLY_NO_SOURCE_BYTES"
    ] = "DISTILLED_DIRECTION_ONLY_NO_SOURCE_BYTES"


class ProviderFieldLineage(_ProjectionModel):
    provider_path: str
    source_paths: tuple[str, ...]
    transform: ProjectionTransform
    compiler_version: str
    note: str


class ProviderBillingBoundary(_ProjectionModel):
    billing_mode: Literal["metered_usd", "token_plan_quota", "provider_quota"]
    rate_usd_per_minute: float | None = None
    pricing_observed_at: datetime
    pricing_source_url: str
    expires_at: datetime
    estimated_cost_usd: float | None = None
    max_cost_usd: float | None = None
    catalog_value_cny: float | None = None
    estimated_points_if_fallback: int | None = None
    max_generation_requests: int | None = None
    max_paid_outputs: int | None = None
    estimated_provider_credits: float | None = None
    provider_credit_unit: str | None = None
    quota_statement: str | None = None
    boundary: str

    @model_validator(mode="after")
    def billing_fields_do_not_cross_routes(self) -> "ProviderBillingBoundary":
        if self.billing_mode == "metered_usd":
            if any(
                value is None
                for value in (
                    self.rate_usd_per_minute,
                    self.estimated_cost_usd,
                    self.max_cost_usd,
                )
            ):
                raise ValueError("metered billing requires rate, estimate, and maximum")
            if any(
                value is not None
                for value in (
                    self.catalog_value_cny,
                    self.estimated_points_if_fallback,
                    self.max_generation_requests,
                    self.max_paid_outputs,
                    self.quota_statement,
                    self.estimated_provider_credits,
                    self.provider_credit_unit,
                )
            ):
                raise ValueError("metered billing cannot contain quota fields")
        elif self.billing_mode == "token_plan_quota":
            if any(
                value is not None
                for value in (
                    self.rate_usd_per_minute,
                    self.estimated_cost_usd,
                    self.max_cost_usd,
                )
            ):
                raise ValueError("Token Plan billing cannot contain USD fields")
            if any(
                value is None
                for value in (
                    self.catalog_value_cny,
                    self.estimated_points_if_fallback,
                    self.max_generation_requests,
                    self.quota_statement,
                )
            ):
                raise ValueError("Token Plan billing requires quota boundary fields")
            if self.estimated_provider_credits is not None or self.provider_credit_unit is not None:
                raise ValueError("Token Plan billing cannot contain provider-credit fields")
            if self.max_paid_outputs is not None:
                raise ValueError("Token Plan billing cannot contain paid-output fields")
        else:
            if any(
                value is not None
                for value in (
                    self.rate_usd_per_minute,
                    self.estimated_cost_usd,
                    self.max_cost_usd,
                    self.catalog_value_cny,
                    self.estimated_points_if_fallback,
                )
            ):
                raise ValueError("provider quota billing cannot contain USD or Token Plan fields")
            if self.max_generation_requests != 1 or self.quota_statement is None:
                raise ValueError("provider quota billing requires one request and a quota statement")
            if (self.estimated_provider_credits is None) != (self.provider_credit_unit is None):
                raise ValueError("provider credit estimate and unit must be present together")
        return self

    def as_generation_quote_kwargs(self) -> dict[str, object]:
        """Return the exact field set accepted by the existing GenerationQuote."""

        return self.model_dump(mode="python")


class ProviderProjection(_ProjectionModel):
    version: Literal["provider-projection-v1"] = "provider-projection-v1"
    projection_mode: Literal["EXACT_LOCAL_PREVIEW"] = "EXACT_LOCAL_PREVIEW"
    route: ProjectionRoute
    adapter: ProjectionAdapter
    provider: Literal["elevenlabs", "minimax", "mureka", "stability", "sunoapi_org"]
    model_id: str
    output_format: str
    compiler_version: str
    duration_mode: GenerationDurationMode
    duration_ms: int = Field(ge=3_000, le=600_000)
    duration_contract: Literal["exact_requested", "provider_inferred_target"]
    input_brief_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    intent_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    payload: dict[str, Any]
    payload_bytes: bytes
    payload_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    authorization_request_sha256: None = None
    hash_boundary: Literal[
        "PAYLOAD_ONLY_NOT_GENERATION_JOB_AUTHORIZATION_BINDING"
    ] = "PAYLOAD_ONLY_NOT_GENERATION_JOB_AUTHORIZATION_BINDING"
    lyrics_sha256: str | None = Field(
        default=None,
        pattern=r"^[0-9a-f]{64}$",
    )
    billing: ProviderBillingBoundary
    field_lineage: tuple[ProviderFieldLineage, ...]
    intent_coverage: tuple[IntentProjectionCoverage, ...]
    projection_loss: ProjectionLossReport
    credential_reads: Literal[0] = 0
    repository_writes: Literal[0] = 0
    external_requests: Literal[0] = 0

    @model_validator(mode="after")
    def payload_hash_and_lineage_match(self) -> "ProviderProjection":
        observed_bytes = canonical_json_bytes(self.payload)
        if self.payload_bytes != observed_bytes:
            raise ValueError("payload_bytes are not the canonical bytes of payload")
        observed_hash = hashlib.sha256(observed_bytes).hexdigest()
        if self.payload_sha256 != observed_hash:
            raise ValueError("payload_sha256 does not match payload_bytes")
        covered = {
            item.provider_path.split(".", 1)[0].split("[", 1)[0]
            for item in self.field_lineage
        }
        missing = sorted(set(self.payload) - covered)
        if missing:
            raise ValueError(
                "provider field lineage does not cover top-level fields: "
                + ", ".join(missing)
            )
        if not self.intent_coverage:
            raise ValueError("provider projection requires compiler-produced intent coverage")
        if not self.projection_loss.passed:
            raise ValueError("provider projection cannot contain blocking intent loss")
        return self


class GenerationProjectionPreview(_ProjectionModel):
    version: Literal["generation-projection-preview-v1"] = (
        "generation-projection-preview-v1"
    )
    input_brief: InputBrief
    input_brief_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    intent: MusicGenerationIntent
    intent_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    projection: ProviderProjection

    @model_validator(mode="after")
    def contract_hashes_match(self) -> "GenerationProjectionPreview":
        input_hash = _model_sha256(self.input_brief)
        intent_hash = _model_sha256(self.intent)
        if self.input_brief_sha256 != input_hash:
            raise ValueError("input_brief_sha256 does not match InputBrief")
        if self.intent_sha256 != intent_hash:
            raise ValueError("intent_sha256 does not match MusicGenerationIntent")
        if self.intent.input_brief_sha256 != input_hash:
            raise ValueError("MusicGenerationIntent is bound to another InputBrief")
        if self.projection.input_brief_sha256 != input_hash:
            raise ValueError("ProviderProjection is bound to another InputBrief")
        if self.projection.intent_sha256 != intent_hash:
            raise ValueError("ProviderProjection is bound to another intent")
        return self


def compile_input_brief(
    project: CreativeProject,
    run: DirectionRun,
) -> InputBrief:
    """Compile the run's frozen source snapshot into a traceable InputBrief."""

    source = _validate_frozen_project_run(project, run)
    source_evidence: list[InputSourceEvidence] = []
    for asset in run.source_asset_snapshot:
        semantic_hash = (
            asset.semantic_analysis.content_sha256
            if asset.semantic_analysis is not None
            else None
        )
        audio_hash = (
            canonical_sha256(
                asset.deterministic_audio_analysis.model_dump(mode="json")
            )
            if asset.deterministic_audio_analysis is not None
            else None
        )
        source_evidence.append(
            InputSourceEvidence(
                asset_id=asset.id,
                asset_sha256=asset.sha256,
                kind=asset.kind,
                semantic_role=asset.creative_use,
                fidelity=asset.fidelity,
                active=asset.active,
                analysis_status=asset.analysis_status,
                analysis_boundary=asset.analysis_boundary,
                extraction_method=asset.extraction_method,
                extracted_text_sha256=asset.extracted_text_sha256,
                semantic_analysis_sha256=semantic_hash,
                deterministic_audio_analysis_sha256=audio_hash,
            )
        )

    return InputBrief(
        project_id=project.id,
        run_id=run.id,
        source_revision=run.source_revision,
        source_snapshot_sha256=canonical_sha256(source.model_dump(mode="json")),
        title=source.title,
        user_inspiration=source.inspiration,
        delivery_context=source.intent,
        creation_mode=source.creation_mode,
        target_duration_ms=source.target_duration_seconds * 1_000,
        requested_vocals=source.vocals,
        lyrics_language=source.lyrics_language,
        lyrics_seed_sha256=(
            hashlib.sha256(source.lyrics_seed.encode("utf-8")).hexdigest()
            if source.lyrics_seed
            else None
        ),
        source_vocal_direction=source.vocal_direction,
        reference_notes=source.reference_notes,
        sources=tuple(source_evidence),
    )


def compile_music_generation_intent(
    input_brief: InputBrief,
    run: DirectionRun,
) -> MusicGenerationIntent:
    """Compile reviewed direction outputs into a provider-neutral intent."""

    outputs = run.outputs
    validate_skill_pack_outputs(run.creative_skill_packs, outputs)
    package = outputs.generation_package
    if package is None:
        _raise_projection_error(
            "Succeeded direction is missing its generation package",
            code="GENERATION_PACKAGE_REQUIRED",
        )
    song_plan = outputs.song_plan
    _validate_vocal_and_lyrics_contract(package.vocal_status, song_plan)
    if not outputs.arrangement:
        _raise_projection_error(
            "Provider intent requires a complete arrangement",
            code="ARRANGEMENT_REQUIRED",
        )
    if outputs.music_dna is None:
        _raise_projection_error(
            "Provider intent requires a complete MusicDNA",
            code="MUSIC_DNA_REQUIRED",
        )
    if outputs.sound_plan is None:
        _raise_projection_error(
            "Provider intent requires a complete SoundPlan",
            code="SOUND_PLAN_REQUIRED",
        )
    if package.vocal_status == "required" and outputs.vocal_design is None:
        _raise_projection_error(
            "Vocal provider intent requires a complete VocalDesign",
            code="VOCAL_DESIGN_REQUIRED",
        )

    lyric_sections: tuple[GenerationLyricSection, ...] = ()
    if song_plan is not None:
        lyric_sections = tuple(
            GenerationLyricSection(
                id=f"lyric-{index + 1:02d}",
                order=index,
                name=section.name,
                role=section_role(section.name, section.role),
                section_type=section.section_type,
                purpose=section.purpose,
                lyrics=tuple(line.strip() for line in section.lyrics if line.strip()),
                vocal_delivery=section.vocal_delivery,
            )
            for index, section in enumerate(song_plan.sections)
        )
        lyrics_contract = GenerationLyricsContract(
            decision="reviewed_song_plan",
            language=song_plan.language,
            origin=song_plan.lyrics_origin,
            song_plan_sha256=canonical_sha256(song_plan.model_dump(mode="json")),
            source_lyrics_sha256=input_brief.lyrics_seed_sha256,
            sections=lyric_sections,
            preservation_boundary=(
                "Reviewed SongPlan sections and lines are frozen in this intent; "
                "provider-side lyric rewriting remains disabled"
            ),
        )
    else:
        lyrics_contract = GenerationLyricsContract(
            decision="none",
            source_lyrics_sha256=input_brief.lyrics_seed_sha256,
            preservation_boundary="Instrumental intent carries no lyric payload",
        )

    links = _link_lyrics_to_arrangement(lyric_sections, outputs.arrangement)
    sections = tuple(
        SectionGenerationIntent(
            id=f"section-{index + 1:02d}",
            order=index,
            name=section.name,
            role=section_role(section.name),
            start_ms=section.start_seconds * 1_000,
            end_ms=section.end_seconds * 1_000,
            energy=section.energy,
            narrative_function=section.narrative_function,
            sound_actions=tuple(section.sound_actions),
            lyric_section_ids=links[index],
            vocal_delivery="; ".join(
                lyric.vocal_delivery
                for lyric in lyric_sections
                if lyric.id in links[index] and lyric.vocal_delivery
            ),
        )
        for index, section in enumerate(outputs.arrangement)
    )

    work_order = run.work_order
    requirements: list[GenerationRequirement] = []
    if work_order is not None:
        for constraint in work_order.hard_constraints:
            if constraint.category in {"rights", "safety", "budget"}:
                surface = "local_policy"
            elif constraint.id.startswith("source-fidelity-"):
                surface = "post_generation_evidence"
            else:
                surface = "provider_creative"
            requirements.append(
                GenerationRequirement(
                    id=constraint.id,
                    statement=constraint.statement,
                    source_refs=(f"run.work_order.hard_constraints[{constraint.id}]",),
                    enforcement_surface=surface,
                    criticality="MUST",
                    approximation_allowed=constraint.id == "duration-delivery",
                )
            )
    else:
        requirements.extend(
            (
                GenerationRequirement(
                    id="intent-fact",
                    statement=input_brief.delivery_context,
                    source_refs=("input_brief.delivery_context",),
                    enforcement_surface="provider_creative",
                    criticality="MUST",
                ),
                GenerationRequirement(
                    id="duration-delivery",
                    statement=f"Target duration is {input_brief.target_duration_ms} ms",
                    source_refs=("input_brief.target_duration_ms",),
                    enforcement_surface="provider_creative",
                    criticality="MUST",
                    approximation_allowed=True,
                ),
                GenerationRequirement(
                    id="vocal-decision",
                    statement=f"Vocal decision is {package.vocal_status}",
                    source_refs=("run.outputs.generation_package.vocal_status",),
                    enforcement_surface="provider_creative",
                    criticality="MUST",
                ),
            )
        )

    brief = outputs.creative_brief
    if brief is not None:
        requirements.extend(
            GenerationRequirement(
                id=f"brief-non-negotiable-{index + 1}",
                statement=statement,
                source_refs=(f"run.outputs.creative_brief.non_negotiables[{index}]",),
                enforcement_surface="provider_creative",
                criticality="SHOULD",
                approximation_allowed=True,
            )
            for index, statement in enumerate(brief.non_negotiables)
        )

    # Capability packs are frozen at Run admission, not invented by a provider
    # compiler.  Their requirements therefore participate in the same
    # projection-loss contract as every other MUST creative commitment.
    requirements.extend(
        GenerationRequirement(
            id=pack.provider_requirement_id,
            statement=pack.provider_statement,
            source_refs=tuple(pack.source_refs),
            enforcement_surface="provider_creative",
            criticality=pack.criticality,
            approximation_allowed=pack.approximation_allowed,
        )
        for pack in run.creative_skill_packs
    )

    vocal_design = outputs.vocal_design
    if package.vocal_status == "required":
        assert vocal_design is not None
        vocal = VocalGenerationIntent(
            decision="required",
            voice_role=vocal_design.voice_role,
            character=vocal_design.character,
            vocal_range=vocal_design.vocal_range,
            delivery=vocal_design.delivery,
            harmony_strategy=vocal_design.harmony_strategy,
            processing=tuple(vocal_design.processing),
            pronunciation_notes=tuple(vocal_design.pronunciation_notes),
            avoid=tuple(vocal_design.avoid),
            source_direction=input_brief.source_vocal_direction or "",
        )
    else:
        vocal = VocalGenerationIntent(
            decision="forbidden",
            source_direction=input_brief.source_vocal_direction or "",
        )

    music_dna = outputs.music_dna
    sound_plan = outputs.sound_plan
    assert music_dna is not None and sound_plan is not None
    emotion = outputs.emotion_profile
    evidence_refs = _stable_unique(
        [
            "project.source",
            "run.outputs.generation_package",
            "run.outputs.music_dna",
            "run.outputs.arrangement",
            "run.outputs.sound_plan",
            *(("run.outputs.song_plan",) if song_plan is not None else ()),
            *(
                f"run.source_asset_snapshot[{source.asset_id}]"
                for source in input_brief.sources
                if source.active
            ),
            *(
                f"run.work_order.evidence[{item.id}]"
                for item in (work_order.evidence if work_order else ())
            ),
        ]
    )
    revision_directives = _compile_revision_directives(run)
    return MusicGenerationIntent(
        project_id=input_brief.project_id,
        run_id=input_brief.run_id,
        source_revision=input_brief.source_revision,
        input_brief_sha256=_model_sha256(input_brief),
        delivery_target=(
            f"{input_brief.delivery_context}; {input_brief.creation_mode}; "
            f"{input_brief.target_duration_ms // 1000}s target"
        ),
        target_duration_ms=input_brief.target_duration_ms,
        creative_goal=(
            brief.emotional_thesis
            if brief is not None
            else package.prompt_zh or package.prompt_en
        ),
        creative_summary_zh=package.prompt_zh,
        creative_summary_en=package.prompt_en,
        requirements=tuple(requirements),
        vocal=vocal,
        lyrics=lyrics_contract,
        identity=MusicIdentityIntent(
            genre=music_dna.genre,
            bpm=music_dna.bpm,
            key_mode=music_dna.key_mode,
            meter=music_dna.meter,
            texture=tuple(music_dna.texture),
            instrumentation=tuple(music_dna.instrumentation),
            dynamic_arc=music_dna.dynamic_arc,
            mix_perspective=music_dna.mix_perspective,
        ),
        sections=sections,
        sound=SoundGenerationIntent(
            foreground=tuple(sound_plan.foreground),
            midground=tuple(sound_plan.midground),
            background=tuple(sound_plan.background),
            spatial_strategy=sound_plan.spatial_strategy,
            dynamic_strategy=sound_plan.dynamic_strategy,
            mix_notes=tuple(sound_plan.mix_notes),
            avoid=tuple(sound_plan.avoid),
        ),
        emotional_causality=_stable_unique(
            [
                *((emotion.rationale if emotion else ())),
                *((emotion.central_conflict,) if emotion else ()),
            ]
        ),
        allowed_approximations=_stable_unique(
            [
                *((brief.creative_freedoms if brief else ())),
                *(
                    preference.statement
                    for preference in (work_order.soft_preferences if work_order else ())
                    if preference.challengeable
                ),
            ]
        ),
        prohibited=_stable_unique(
            [
                *package.negative_guidance,
                *((song_plan.avoid if song_plan else ())),
                *((vocal_design.avoid if vocal_design else ())),
                *sound_plan.avoid,
            ]
        ),
        open_variables=_stable_unique(
            [
                *((work_order.open_creative_variables if work_order else ())),
                *((brief.creative_freedoms if brief else ())),
            ]
        ),
        unresolved_decisions=_stable_unique(
            [
                *((work_order.unresolved_questions if work_order else ())),
                *((brief.open_questions if brief else ())),
            ]
        ),
        evidence_refs=evidence_refs,
        revision_directives=revision_directives,
    )


def _link_lyrics_to_arrangement(
    lyrics: tuple[GenerationLyricSection, ...],
    arrangement: Sequence[Any],
) -> dict[int, tuple[str, ...]]:
    links: dict[int, list[str]] = {index: [] for index in range(len(arrangement))}
    previous = -1
    for lyric in lyrics:
        exact = [
            index
            for index, section in enumerate(arrangement)
            if index > previous
            and "".join(character for character in section.name.casefold() if character.isalnum())
            == "".join(character for character in lyric.name.casefold() if character.isalnum())
        ]
        same_role = [
            index
            for index, section in enumerate(arrangement)
            if index > previous and section_role(section.name) == lyric.role
        ]
        candidates = exact or same_role or list(range(previous + 1, len(arrangement)))
        if not candidates:
            candidates = [len(arrangement) - 1]
        destination = candidates[0]
        links[destination].append(lyric.id)
        previous = destination
    return {index: tuple(value) for index, value in links.items()}


def _compile_revision_directives(
    run: DirectionRun,
) -> tuple[GenerationRevisionDirective, ...]:
    basis = run.revision_basis
    if basis is None:
        return ()
    if getattr(basis, "basis_type", None) == "take_feedback_refinement":
        feedback = basis.take_feedback_basis
        experiment = feedback.selected_experiment
        return (
            GenerationRevisionDirective(
                id=experiment.id,
                evidence_refs=(
                    f"take[{feedback.take_id}]",
                    f"take_evaluation[{feedback.evaluation_sha256}]",
                    f"revision_basis[{feedback.revision_basis_sha256}]",
                ),
                problem_statement=feedback.confirmed_user_observation,
                preserve=tuple(experiment.preserve),
                change=tuple(experiment.change),
                unconfirmed_hypotheses=(experiment.hypothesis,),
            ),
        )

    risks = tuple(getattr(basis, "risks_to_resolve", ()))
    changes = tuple(getattr(basis, "next_actions_to_apply", ()))
    preserve = tuple(getattr(basis, "strengths_to_preserve", ()))
    user_instruction = getattr(basis, "user_instruction", None)
    if not (risks or changes or preserve or user_instruction):
        return ()
    problem = "; ".join((*risks, *((user_instruction,) if user_instruction else ())))
    return (
        GenerationRevisionDirective(
            id="critic-refinement",
            evidence_refs=(f"parent_run[{run.parent_run_id}]",),
            problem_statement=(problem or "Apply the frozen Critic revision basis")[:2000],
            preserve=preserve[:16],
            change=changes[:16],
        ),
    )


def compile_generation_projection(
    *,
    project: CreativeProject,
    run: DirectionRun,
    adapter: ProjectionAdapter,
    duration_ms: int,
    duration_mode: GenerationDurationMode = "custom",
    model_id: str | None = None,
    max_cost_usd: Decimal | float | str | None = None,
    now: datetime | None = None,
) -> GenerationProjectionPreview:
    """Build InputBrief, intent, and an exact local provider payload preview.

    The returned payload is compiled by the same provider-specific pure
    compiler currently used by GenerationJob preflight.  This function itself
    has no external effects and does not compute an authorization binding hash.
    """

    input_brief = compile_input_brief(project, run)
    intent = compile_music_generation_intent(input_brief, run)
    input_hash = _model_sha256(input_brief)
    intent_hash = _model_sha256(intent)

    if adapter == "eleven_music":
        if model_id not in {None, ELEVEN_MUSIC_MODEL_ID}:
            _raise_projection_error(
                "Eleven Music projection only supports music_v2",
                code="ELEVEN_MODEL_UNSUPPORTED",
            )
        if max_cost_usd is None:
            _raise_projection_error(
                "Eleven Music projection requires an explicit USD cost cap",
                code="COST_CAP_REQUIRED",
            )
        preflight = compile_generation_preflight_from_intent(
            intent=intent,
            duration_ms=duration_ms,
            max_cost_usd=max_cost_usd,
            is_preview=duration_mode == "validation_preview",
            now=now,
        )
        payload = deepcopy(preflight.payload)
        compiler_version = GENERATION_COMPILER_VERSION
        route: ProjectionRoute = "eleven_music.composition_plan"
        projection = _provider_projection(
            route=route,
            adapter="eleven_music",
            provider="elevenlabs",
            model_id=ELEVEN_MUSIC_MODEL_ID,
            output_format=ELEVEN_MUSIC_OUTPUT_FORMAT,
            compiler_version=compiler_version,
            duration_mode=duration_mode,
            duration_ms=preflight.duration_ms,
            duration_contract="exact_requested",
            input_hash=input_hash,
            intent_hash=intent_hash,
            payload=payload,
            compiler_payload_hash=preflight.request_sha256,
            lyrics_sha256=preflight.lyrics_sha256,
            billing=ProviderBillingBoundary(
                billing_mode="metered_usd",
                rate_usd_per_minute=float(preflight.quote.rate_usd_per_minute),
                pricing_observed_at=preflight.quote.pricing_observed_at,
                pricing_source_url=preflight.quote.pricing_source_url,
                expires_at=preflight.quote.expires_at,
                estimated_cost_usd=float(preflight.quote.estimated_cost_usd),
                max_cost_usd=float(preflight.quote.max_cost_usd),
                boundary=preflight.quote.boundary,
            ),
            field_lineage=_eleven_lineage(route, compiler_version),
            intent_coverage=preflight.intent_coverage,
            projection_loss=preflight.projection_loss,
        )
    elif adapter == "minimax_music":
        if max_cost_usd is not None:
            _raise_projection_error(
                "MiniMax Token Plan projection does not accept a USD cost cap",
                code="MINIMAX_USD_CAP_UNSUPPORTED",
            )
        if duration_mode == "validation_preview":
            _raise_projection_error(
                "MiniMax has no exact validation-preview duration contract",
                code="MINIMAX_PREVIEW_DURATION_UNSUPPORTED",
            )
        selected_model = model_id or MINIMAX_DEFAULT_MODEL_ID
        preflight = compile_minimax_generation_preflight_from_intent(
            intent=intent,
            target_duration_ms=duration_ms,
            model_id=selected_model,
            now=now,
        )
        payload = deepcopy(preflight.payload)
        compiler_version = MINIMAX_COMPILER_VERSION
        route = "minimax_music.text_lyrics"
        projection = _provider_projection(
            route=route,
            adapter="minimax_music",
            provider="minimax",
            model_id=selected_model,
            output_format=MINIMAX_OUTPUT_FORMAT,
            compiler_version=compiler_version,
            duration_mode=duration_mode,
            duration_ms=preflight.target_duration_ms,
            duration_contract="provider_inferred_target",
            input_hash=input_hash,
            intent_hash=intent_hash,
            payload=payload,
            compiler_payload_hash=preflight.request_sha256,
            lyrics_sha256=preflight.lyrics_sha256,
            billing=ProviderBillingBoundary(
                billing_mode="token_plan_quota",
                pricing_observed_at=preflight.quote.pricing_observed_at,
                pricing_source_url=preflight.quote.pricing_source_url,
                expires_at=preflight.quote.expires_at,
                catalog_value_cny=preflight.quote.catalog_value_cny,
                estimated_points_if_fallback=(
                    preflight.quote.estimated_points_if_fallback
                ),
                max_generation_requests=preflight.quote.max_generation_requests,
                quota_statement=preflight.quote.quota_statement,
                boundary=preflight.quote.boundary,
            ),
            field_lineage=_minimax_lineage(compiler_version),
            intent_coverage=preflight.intent_coverage,
            projection_loss=preflight.projection_loss,
        )
    elif adapter == "mureka_music":
        if max_cost_usd is not None:
            _raise_projection_error(
                "Mureka projection uses one provider task, not a local USD cap",
                code="MUREKA_USD_CAP_UNSUPPORTED",
            )
        selected_model = model_id or MUREKA_MODEL_ID
        if selected_model != MUREKA_MODEL_ID:
            _raise_projection_error(
                "Mureka projection currently uses the provider auto model selector",
                code="MUREKA_MODEL_UNSUPPORTED",
            )
        compiler_version = MUREKA_COMPILER_VERSION
        prompt_compilation = _compile_mureka_provider_prompt(intent)
        prompt = prompt_compilation.prompt
        # Mureka bills by generated output rather than by HTTP request.  Freeze
        # the current two-candidate product contract instead of relying on the
        # provider's mutable default (currently two, with up to three allowed).
        payload: dict[str, Any] = {
            "model": selected_model,
            "prompt": prompt,
            "n": 2,
        }
        route = "mureka_music.instrumental"
        lyrics_sha256 = None
        if intent.vocal_decision == "required":
            lyrics = _render_reviewed_lyrics(intent)
            payload["lyrics"] = lyrics
            lyrics_sha256 = hashlib.sha256(lyrics.encode("utf-8")).hexdigest()
            route = "mureka_music.text_lyrics"
        coverage = _additional_provider_coverage(
            intent,
            prompt_path="prompt",
            lyrics_path="lyrics" if intent.vocal_decision == "required" else None,
            duration_status="APPROXIMATE",
            mureka_compilation=prompt_compilation,
        )
        now_value = now or datetime.now(timezone.utc)
        projection = _provider_projection(
            route=route,
            adapter="mureka_music",
            provider="mureka",
            model_id=selected_model,
            output_format=MUREKA_OUTPUT_FORMAT,
            compiler_version=compiler_version,
            duration_mode=duration_mode,
            duration_ms=duration_ms,
            duration_contract="provider_inferred_target",
            input_hash=input_hash,
            intent_hash=intent_hash,
            payload=payload,
            compiler_payload_hash=canonical_sha256(payload),
            lyrics_sha256=lyrics_sha256,
            billing=ProviderBillingBoundary(
                billing_mode="provider_quota",
                pricing_observed_at=now_value,
                pricing_source_url="https://platform.mureka.ai/pricing",
                expires_at=now_value + timedelta(minutes=15),
                max_generation_requests=1,
                max_paid_outputs=2,
                quota_statement=(
                    "Authorize one Mureka song or instrumental task with exactly two paid "
                    "outputs. Account-specific credits and billing are determined by the "
                    "Mureka account at submission time."
                ),
                boundary=(
                    "This local preflight freezes n=2 and authorizes at most one request producing "
                    "two billed candidates. It does not claim a fixed currency or credit price; "
                    "the Mureka billing page remains the source of truth."
                ),
            ),
            field_lineage=_additional_provider_lineage(
                payload,
                compiler_version=compiler_version,
                prompt_path="prompt",
                prompt_note=(
                    "Mureka-local deterministic semantic projection. The provider-neutral "
                    "intent remains intact; prompt is bounded to 1024 Python characters and "
                    "1024 UTF-8 bytes, while reviewed lyrics remain a separate field."
                ),
            ),
            intent_coverage=coverage,
            projection_loss=projection_loss_report(intent, coverage),
        )
    elif adapter == "sunoapi_org":
        if max_cost_usd is not None:
            _raise_projection_error(
                "SunoAPI.org uses account credits, not a local USD cap",
                code="SUNOAPI_USD_CAP_UNSUPPORTED",
            )
        preflight = compile_sunoapi_generation_preflight_from_intent(
            intent=intent,
            title=input_brief.title,
            creation_mode=input_brief.creation_mode,
            model_id=model_id,
            now=now,
        )
        payload = deepcopy(preflight.payload)
        route = (
            "sunoapi_org.custom_vocal"
            if intent.vocal_decision == "required"
            else "sunoapi_org.custom_instrumental"
        )
        projection = _provider_projection(
            route=route,
            adapter="sunoapi_org",
            provider="sunoapi_org",
            model_id=preflight.model_id,
            output_format=SUNOAPI_OUTPUT_FORMAT,
            compiler_version=SUNOAPI_COMPILER_VERSION,
            duration_mode=duration_mode,
            duration_ms=preflight.target_duration_ms,
            duration_contract=preflight.duration_contract,
            input_hash=input_hash,
            intent_hash=intent_hash,
            payload=payload,
            compiler_payload_hash=preflight.request_sha256,
            lyrics_sha256=preflight.lyrics_sha256,
            billing=ProviderBillingBoundary(
                billing_mode="provider_quota",
                pricing_observed_at=preflight.created_at,
                pricing_source_url=SUNOAPI_PRICING_SOURCE_URL,
                expires_at=preflight.expires_at,
                max_generation_requests=1,
                max_paid_outputs=2,
                quota_statement=(
                    "Authorize exactly one SunoAPI.org generation request. The documented "
                    "request returns exactly two songs; both paid outputs are retained as "
                    "separate takes. Account credits are authoritative at submission time."
                ),
                boundary=(
                    "Third-party SunoAPI.org credit billing is account-specific and no fixed "
                    "credit or currency charge is inferred. Generated provider files are "
                    "documented as retained for 15 days, so both outputs are downloaded now. "
                    "This desktop integration uses provider task polling as completion truth; "
                    "acceptance of its provider-owned callback sentinel has not yet been proven "
                    "by a real SunoAPI.org submission. An uncertain submission is reconciled "
                    "through the original task and is never submitted again automatically."
                ),
            ),
            field_lineage=_sunoapi_lineage(payload),
            intent_coverage=preflight.intent_coverage,
            projection_loss=preflight.projection_loss,
        )
    elif adapter == "stable_audio":
        if intent.vocal_decision != "forbidden":
            _raise_projection_error(
                "Stable Audio is an instrumental route and cannot receive reviewed vocal lyrics",
                code="STABLE_AUDIO_VOCAL_UNSUPPORTED",
            )
        if max_cost_usd is not None:
            _raise_projection_error(
                "Stable Audio projection uses a credit unit, not a local USD cap",
                code="STABLE_AUDIO_USD_CAP_UNSUPPORTED",
            )
        if duration_ms > 380_000:
            _raise_projection_error(
                "Stable Audio 3.0 supports at most 380 seconds in this route",
                code="STABLE_AUDIO_DURATION_UNSUPPORTED",
            )
        selected_model = model_id or STABLE_AUDIO_MODEL_ID
        if selected_model != STABLE_AUDIO_MODEL_ID:
            _raise_projection_error(
                "Stable Audio projection only supports stable-audio-3",
                code="STABLE_AUDIO_MODEL_UNSUPPORTED",
            )
        compiler_version = STABLE_AUDIO_COMPILER_VERSION
        payload = {
            "prompt": _compile_additional_provider_prompt(intent, max_characters=8000),
            "duration": max(1, min(380, round(duration_ms / 1000))),
            "model": selected_model,
            "output_format": STABLE_AUDIO_OUTPUT_FORMAT,
        }
        coverage = _additional_provider_coverage(
            intent,
            prompt_path="prompt",
            duration_status="DIRECT",
        )
        now_value = now or datetime.now(timezone.utc)
        projection = _provider_projection(
            route="stable_audio.text_to_audio",
            adapter="stable_audio",
            provider="stability",
            model_id=selected_model,
            output_format=STABLE_AUDIO_OUTPUT_FORMAT,
            compiler_version=compiler_version,
            duration_mode=duration_mode,
            duration_ms=payload["duration"] * 1000,
            duration_contract="exact_requested",
            input_hash=input_hash,
            intent_hash=intent_hash,
            payload=payload,
            compiler_payload_hash=canonical_sha256(payload),
            lyrics_sha256=None,
            billing=ProviderBillingBoundary(
                billing_mode="provider_quota",
                pricing_observed_at=now_value,
                pricing_source_url="https://platform.stability.ai/docs/api-reference",
                expires_at=now_value + timedelta(minutes=15),
                max_generation_requests=1,
                estimated_provider_credits=STABLE_AUDIO_CREDITS_PER_GENERATION,
                provider_credit_unit="Stability credits",
                quota_statement="Authorize one Stable Audio 3.0 generation for 26 Stability credits.",
                boundary=(
                    "Official documentation states 26 credits per successful generation and no "
                    "charge for failed generations; the provider account balance is authoritative."
                ),
            ),
            field_lineage=_additional_provider_lineage(
                payload,
                compiler_version=compiler_version,
                prompt_path="prompt",
            ),
            intent_coverage=coverage,
            projection_loss=projection_loss_report(intent, coverage),
        )
    else:
        _raise_projection_error(
            f"Unsupported projection adapter: {adapter}",
            code="PROJECTION_ADAPTER_UNSUPPORTED",
        )

    return GenerationProjectionPreview(
        input_brief=input_brief,
        input_brief_sha256=input_hash,
        intent=intent,
        intent_sha256=intent_hash,
        projection=projection,
    )


compile_generation_projection_preview = compile_generation_projection


def _provider_projection(
    *,
    route: ProjectionRoute,
    adapter: ProjectionAdapter,
    provider: Literal["elevenlabs", "minimax", "mureka", "stability", "sunoapi_org"],
    model_id: str,
    output_format: str,
    compiler_version: str,
    duration_mode: GenerationDurationMode,
    duration_ms: int,
    duration_contract: Literal["exact_requested", "provider_inferred_target"],
    input_hash: str,
    intent_hash: str,
    payload: dict[str, Any],
    compiler_payload_hash: str,
    lyrics_sha256: str | None,
    billing: ProviderBillingBoundary,
    field_lineage: tuple[ProviderFieldLineage, ...],
    intent_coverage: tuple[IntentProjectionCoverage, ...],
    projection_loss: ProjectionLossReport | None,
) -> ProviderProjection:
    payload_bytes = canonical_json_bytes(payload)
    payload_hash = hashlib.sha256(payload_bytes).hexdigest()
    # Existing provider preflights name this value request_sha256, but it is
    # currently the payload-only hash.  A GenerationJob request_sha256 is a
    # different authorization binding computed by the service layer.
    if compiler_payload_hash != payload_hash:
        _raise_projection_error(
            "Provider compiler payload hash changed during projection",
            code="PROVIDER_PAYLOAD_HASH_MISMATCH",
        )
    if projection_loss is None:
        _raise_projection_error(
            "Provider compiler omitted its projection loss report",
            code="PROJECTION_COVERAGE_REQUIRED",
        )
    if not projection_loss.passed:
        _raise_projection_error(
            "Provider projection contains blocking intent loss",
            code="PROJECTION_LOSS_BLOCKED",
        )
    return ProviderProjection(
        route=route,
        adapter=adapter,
        provider=provider,
        model_id=model_id,
        output_format=output_format,
        compiler_version=compiler_version,
        duration_mode=duration_mode,
        duration_ms=duration_ms,
        duration_contract=duration_contract,
        input_brief_sha256=input_hash,
        intent_sha256=intent_hash,
        payload=payload,
        payload_bytes=payload_bytes,
        payload_sha256=payload_hash,
        lyrics_sha256=lyrics_sha256,
        billing=billing,
        field_lineage=field_lineage,
        intent_coverage=intent_coverage,
        projection_loss=projection_loss,
    )


def _validate_frozen_project_run(project: CreativeProject, run: DirectionRun):
    if run.project_id != project.id:
        _raise_projection_error(
            "Direction run belongs to another project",
            code="PROJECT_RUN_LINEAGE_MISMATCH",
        )
    frozen_run = next(
        (candidate for candidate in project.runs if candidate.id == run.id),
        None,
    )
    if frozen_run is None:
        _raise_projection_error(
            "Direction run is not present in the frozen project",
            code="RUN_NOT_IN_PROJECT",
        )
    if frozen_run != run:
        _raise_projection_error(
            "Direction run differs from the frozen project snapshot",
            code="RUN_SNAPSHOT_MISMATCH",
        )
    if run.status != "SUCCEEDED":
        _raise_projection_error(
            "Provider projection requires a succeeded direction run",
            code="DIRECTION_NOT_SUCCEEDED",
        )
    if run.source_revision != project.revision:
        _raise_projection_error(
            "Direction run is stale relative to the frozen project revision",
            code="STALE_DIRECTION",
        )
    if run.source_snapshot is None:
        _raise_projection_error(
            "Direction run has no frozen source snapshot",
            code="SOURCE_SNAPSHOT_REQUIRED",
        )
    source = run.source_snapshot
    if not has_authorized_source_lineage(project, run):
        _raise_projection_error(
            "Frozen direction source does not have authorized project lineage",
            code="SOURCE_SNAPSHOT_MISMATCH",
        )
    if any(asset.project_id != project.id for asset in run.source_asset_snapshot):
        _raise_projection_error(
            "Frozen source asset belongs to another project",
            code="SOURCE_ASSET_LINEAGE_MISMATCH",
        )
    return source


def _validate_vocal_and_lyrics_contract(
    vocal_status: str,
    song_plan: SongPlan | None,
) -> None:
    if vocal_status == "undecided":
        _raise_projection_error(
            "Vocal status must be decided before provider projection",
            code="VOCAL_DECISION_REQUIRED",
        )
    if vocal_status == "required":
        if song_plan is None:
            _raise_projection_error(
                "A vocal provider projection requires the complete SongPlan",
                code="SONG_PLAN_REQUIRED",
            )
        vocal_sections = [
            section
            for section in song_plan.sections
            if section.section_type == "vocal"
        ]
        if not vocal_sections or any(
            not any(line.strip() for line in section.lyrics)
            for section in vocal_sections
        ):
            _raise_projection_error(
                "Every vocal section must contain reviewed lyrics",
                code="INCOMPLETE_LYRICS",
            )
    elif song_plan is not None:
        _raise_projection_error(
            "An instrumental provider projection cannot include a SongPlan",
            code="INSTRUMENTAL_SONG_PLAN_CONFLICT",
        )


def _eleven_lineage(
    route: ProjectionRoute,
    compiler_version: str,
) -> tuple[ProviderFieldLineage, ...]:
    common = (
        ProviderFieldLineage(
            provider_path="model_id",
            source_paths=("projection_request.model_id",),
            transform="direct",
            compiler_version=compiler_version,
            note="Explicit supported model; no provider fallback",
        ),
        ProviderFieldLineage(
            provider_path="sign_with_c2pa",
            source_paths=("system_policy.provenance",),
            transform="direct",
            compiler_version=compiler_version,
            note="Local provenance policy",
        ),
        ProviderFieldLineage(
            provider_path="store_for_inpainting",
            source_paths=("system_policy.no_inpainting_storage",),
            transform="direct",
            compiler_version=compiler_version,
            note="Inpainting storage is not authorized by this route",
        ),
    )
    if route == "eleven_music.simple_prompt":
        return (
            *common,
            ProviderFieldLineage(
                provider_path="prompt",
                source_paths=("intent.creative_summary_en", "intent.creative_goal"),
                transform="compiled",
                compiler_version=compiler_version,
                note="Production Eleven simple-prompt compiler output",
            ),
            ProviderFieldLineage(
                provider_path="music_length_ms",
                source_paths=("projection_request.duration_ms",),
                transform="direct",
                compiler_version=compiler_version,
                note="Exact requested total duration",
            ),
            ProviderFieldLineage(
                provider_path="force_instrumental",
                source_paths=("intent.vocal_decision",),
                transform="compiled",
                compiler_version=compiler_version,
                note="Instrumental contract compiled fail-closed",
            ),
        )
    return (
        *common,
        ProviderFieldLineage(
            provider_path="composition_plan.chunks[*].text",
            source_paths=("intent.lyrics.sections", "intent.sections"),
            transform="compiled",
            compiler_version=compiler_version,
            note="Reviewed SongPlan lyrics rendered by the production compiler",
        ),
        ProviderFieldLineage(
            provider_path="composition_plan.chunks[*].duration_ms",
            source_paths=(
                "projection_request.duration_ms",
                "intent.sections",
            ),
            transform="compiled",
            compiler_version=compiler_version,
            note="Exact total duration distributed across valid provider chunks",
        ),
        ProviderFieldLineage(
            provider_path="composition_plan.chunks[*].positive_styles",
            source_paths=(
                "intent.identity",
                "intent.sections",
                "intent.vocal",
                "intent.sound",
            ),
            transform="compiled",
            compiler_version=compiler_version,
            note="Section-specific style controls from frozen direction outputs",
        ),
        ProviderFieldLineage(
            provider_path="composition_plan.chunks[*].negative_styles",
            source_paths=(
                "intent.prohibited",
                "intent.vocal.avoid",
                "intent.sound.avoid",
            ),
            transform="compiled",
            compiler_version=compiler_version,
            note="High-value avoid controls compiled for each chunk",
        ),
        ProviderFieldLineage(
            provider_path="composition_plan.chunks[*].context_adherence",
            source_paths=("system_policy.lyric_preservation",),
            transform="direct",
            compiler_version=compiler_version,
            note="Reviewed lyrics use the high-adherence route",
        ),
    )


def _minimax_lineage(
    compiler_version: str,
) -> tuple[ProviderFieldLineage, ...]:
    return (
        ProviderFieldLineage(
            provider_path="model",
            source_paths=("projection_request.model_id",),
            transform="direct",
            compiler_version=compiler_version,
            note="Explicit supported MiniMax model; no fallback",
        ),
        ProviderFieldLineage(
            provider_path="prompt",
            source_paths=(
                "intent.creative_summary_en",
                "intent.identity",
                "intent.sections",
                "intent.vocal",
                "intent.sound",
                "projection_request.duration_ms",
            ),
            transform="compiled",
            compiler_version=compiler_version,
            note="Production MiniMax prompt compiler output; duration is a target",
        ),
        ProviderFieldLineage(
            provider_path="lyrics",
            source_paths=("intent.lyrics.sections",),
            transform="compiled",
            compiler_version=compiler_version,
            note="Present only for a reviewed vocal SongPlan",
        ),
        ProviderFieldLineage(
            provider_path="is_instrumental",
            source_paths=("intent.vocal_decision",),
            transform="compiled",
            compiler_version=compiler_version,
            note="Present only for a fail-closed instrumental decision",
        ),
        ProviderFieldLineage(
            provider_path="lyrics_optimizer",
            source_paths=("intent.lyrics_contract.provider_rewrite_allowed",),
            transform="direct",
            compiler_version=compiler_version,
            note="Provider-side lyric rewriting remains disabled",
        ),
        ProviderFieldLineage(
            provider_path="stream",
            source_paths=("system_policy.single_verified_artifact",),
            transform="direct",
            compiler_version=compiler_version,
            note="Non-streaming response contract",
        ),
        ProviderFieldLineage(
            provider_path="output_format",
            source_paths=("system_policy.download_url_response",),
            transform="direct",
            compiler_version=compiler_version,
            note="Provider URL response mode",
        ),
        ProviderFieldLineage(
            provider_path="audio_setting",
            source_paths=("system_policy.audio_delivery_format",),
            transform="direct",
            compiler_version=compiler_version,
            note="Fixed local delivery format policy",
        ),
        ProviderFieldLineage(
            provider_path="aigc_watermark",
            source_paths=("system_policy.provider_watermark_setting",),
            transform="direct",
            compiler_version=compiler_version,
            note="Current production adapter setting",
        ),
    )


@dataclass(frozen=True)
class _MurekaCoverageDecision:
    status: Literal["DIRECT", "COMPILED", "APPROXIMATE", "UNSUPPORTED"]
    budget_outcome: Literal[
        "not_applicable",
        "kept",
        "compressed",
        "dropped",
    ]
    reason: str


@dataclass(frozen=True)
class _MurekaPromptCompilation:
    prompt: str
    coverage: dict[str, _MurekaCoverageDecision]


def _compile_mureka_provider_prompt(
    intent: MusicGenerationIntent,
) -> _MurekaPromptCompilation:
    """Project a rich intent into Mureka's small provider-local prompt.

    This is intentionally *not* an upstream creative constraint.  The full
    ``MusicGenerationIntent`` and reviewed lyrics remain frozen and unchanged;
    only the Mureka request projection is compressed.  Mandatory facts either
    survive with auditable coverage or the route fails locally so autonomous
    routing can select another provider.
    """

    coverage: dict[str, _MurekaCoverageDecision] = {}
    identity = intent.identity

    genre, genre_compressed = _bounded_mureka_text(
        identity.genre,
        max_characters=48,
        max_utf8_bytes=48,
    )
    instruments_source = ",".join(identity.instrumentation)
    instruments, instruments_compressed = _bounded_mureka_text(
        instruments_source,
        max_characters=96,
        max_utf8_bytes=96,
    )
    key_mode, _ = _bounded_mureka_text(
        identity.key_mode,
        max_characters=24,
        max_utf8_bytes=24,
    )
    meter, _ = _bounded_mureka_text(
        identity.meter,
        max_characters=12,
        max_utf8_bytes=12,
    )
    style_line = (
        f"Style:{genre};{identity.bpm}bpm;{key_mode};{meter};inst:{instruments}"
    )
    coverage["identity.genre"] = _MurekaCoverageDecision(
        status="APPROXIMATE" if genre_compressed else "COMPILED",
        budget_outcome="compressed" if genre_compressed else "kept",
        reason=(
            "Genre was shortened inside the Mureka-only prompt budget."
            if genre_compressed
            else "Genre is present in the bounded Mureka style line."
        ),
    )
    coverage["identity.instrumentation"] = _MurekaCoverageDecision(
        status="APPROXIMATE" if instruments_compressed else "COMPILED",
        budget_outcome="compressed" if instruments_compressed else "kept",
        reason=(
            "Instrumentation was shortened inside the Mureka-only prompt budget."
            if instruments_compressed
            else "Instrumentation is present in the bounded Mureka style line."
        ),
    )

    mode = "vocal" if intent.vocal_decision == "required" else "instrumental"
    language = (
        f";language:{intent.lyrics.language}"
        if intent.vocal_decision == "required" and intent.lyrics.language
        else ""
    )
    mode_line = (
        f"Mode:{mode};duration~{max(1, round(intent.target_duration_ms / 1000))}s"
        f"{language}"
    )
    coverage["target_duration_ms"] = _MurekaCoverageDecision(
        status="APPROXIMATE",
        budget_outcome="kept",
        reason=(
            "The exact creative target is present, but Mureka still infers final duration."
        ),
    )

    provider_requirements = [
        requirement
        for requirement in intent.requirements
        if requirement.enforcement_surface == "provider_creative"
    ]
    mandatory_requirement_lines: list[str] = []
    optional_requirements: list[GenerationRequirement] = []
    for requirement in provider_requirements:
        path = f"requirements[{requirement.id}]"
        if requirement.criticality != "MUST":
            optional_requirements.append(requirement)
            continue
        statement = _compact_mureka_text(requirement.statement)
        if requirement.approximation_allowed:
            rendered, compressed = _bounded_mureka_text(
                statement,
                max_characters=72,
                max_utf8_bytes=72,
            )
            mandatory_requirement_lines.append(f"Must~:{rendered}")
            coverage[path] = _MurekaCoverageDecision(
                status="APPROXIMATE",
                budget_outcome="compressed" if compressed else "kept",
                reason=(
                    "Approximation was explicitly allowed and is represented in the bounded prompt."
                ),
            )
        else:
            # A non-approximable MUST is never clipped merely to make a provider
            # route pass.  If this exact text cannot fit, Mureka is incompatible
            # with this intent and projection fails before authorization.
            mandatory_requirement_lines.append(f"Must:{statement}")
            coverage[path] = _MurekaCoverageDecision(
                status="COMPILED",
                budget_outcome="kept",
                reason="Non-approximable provider requirement is present without clipping.",
            )

    fixed_without_form = [mode_line, style_line, *mandatory_requirement_lines]
    fixed_characters, fixed_bytes = _mureka_prompt_usage(fixed_without_form)
    form_character_budget = MUREKA_MAX_PROMPT_CHARACTERS - fixed_characters - 1
    form_byte_budget = MUREKA_MAX_PROMPT_UTF8_BYTES - fixed_bytes - 1
    form_budget = min(380, form_character_budget, form_byte_budget)
    if form_budget < 16:
        _raise_projection_error(
            "Mureka cannot preserve the mandatory intent inside its prompt boundary",
            code="MUREKA_PROMPT_BUDGET_EXCEEDED",
        )
    form_line, section_decisions = _compile_mureka_form_line(
        intent.sections,
        max_characters=form_budget,
        max_utf8_bytes=form_budget,
    )
    coverage.update(section_decisions)

    mandatory_lines = [mode_line, style_line, form_line, *mandatory_requirement_lines]
    if not _mureka_prompt_fits("\n".join(mandatory_lines)):
        _raise_projection_error(
            "Mureka cannot preserve the mandatory intent inside its prompt boundary",
            code="MUREKA_PROMPT_BUDGET_EXCEEDED",
        )

    optional_lines: list[str] = []

    def add_optional_line(
        label: str,
        value: str,
        *,
        preferred_bytes: int,
        minimum_content_bytes: int,
    ) -> tuple[bool, bool]:
        compact = _compact_mureka_text(value)
        if not compact:
            return False, False
        current = "\n".join([*mandatory_lines, *optional_lines])
        remaining_characters = MUREKA_MAX_PROMPT_CHARACTERS - len(current) - 1
        remaining_bytes = (
            MUREKA_MAX_PROMPT_UTF8_BYTES - len(current.encode("utf-8")) - 1
        )
        label_characters = len(label)
        label_bytes = len(label.encode("utf-8"))
        content_character_budget = min(
            preferred_bytes,
            remaining_characters - label_characters,
        )
        content_byte_budget = min(
            preferred_bytes,
            remaining_bytes - label_bytes,
        )
        if content_byte_budget < minimum_content_bytes or content_character_budget < 1:
            return False, False
        rendered, compressed = _bounded_mureka_text(
            compact,
            max_characters=content_character_budget,
            max_utf8_bytes=content_byte_budget,
        )
        if len(rendered.encode("utf-8")) < minimum_content_bytes:
            return False, False
        optional_lines.append(label + rendered)
        return True, compressed

    summary = intent.creative_summary_en or intent.creative_summary_zh or intent.creative_goal
    add_optional_line("Goal:", summary, preferred_bytes=160, minimum_content_bytes=24)

    if intent.vocal_decision == "required":
        add_optional_line(
            "Vocal:",
            "; ".join(
                value
                for value in (
                    intent.vocal.voice_role,
                    intent.vocal.character,
                    intent.vocal.delivery,
                    intent.vocal.harmony_strategy,
                )
                if value
            ),
            preferred_bytes=120,
            minimum_content_bytes=16,
        )

    add_optional_line(
        "Sound:",
        "; ".join(
            value
            for value in (
                ",".join(intent.sound.foreground),
                intent.sound.dynamic_strategy,
                intent.sound.spatial_strategy,
            )
            if value
        ),
        preferred_bytes=96,
        minimum_content_bytes=16,
    )
    add_optional_line(
        "Avoid:",
        "; ".join((*intent.prohibited, *intent.vocal.avoid, *intent.sound.avoid)),
        preferred_bytes=72,
        minimum_content_bytes=12,
    )

    for requirement in optional_requirements:
        path = f"requirements[{requirement.id}]"
        added, compressed = add_optional_line(
            "Req~:",
            requirement.statement,
            preferred_bytes=72,
            minimum_content_bytes=12,
        )
        if added:
            coverage[path] = _MurekaCoverageDecision(
                status=(
                    "APPROXIMATE"
                    if requirement.approximation_allowed or compressed
                    else "COMPILED"
                ),
                budget_outcome="compressed" if compressed else "kept",
                reason=(
                    "Optional provider requirement is represented within the "
                    "remaining Mureka budget."
                ),
            )
        else:
            coverage[path] = _MurekaCoverageDecision(
                status="UNSUPPORTED",
                budget_outcome="dropped",
                reason=(
                    "Optional provider requirement did not fit after mandatory musical semantics."
                ),
            )

    # Goal is placed first for the provider even though mandatory facts were
    # packed first to reserve their space.
    goal_lines = [line for line in optional_lines if line.startswith("Goal:")]
    remaining_optional = [line for line in optional_lines if not line.startswith("Goal:")]
    prompt = "\n".join([*goal_lines, *mandatory_lines, *remaining_optional]).strip()
    if not prompt or not _mureka_prompt_fits(prompt):
        raise AssertionError("Mureka semantic prompt compiler exceeded its hard boundary")
    return _MurekaPromptCompilation(prompt=prompt, coverage=coverage)


def _compile_mureka_form_line(
    sections: Sequence[SectionGenerationIntent],
    *,
    max_characters: int,
    max_utf8_bytes: int,
) -> tuple[str, dict[str, _MurekaCoverageDecision]]:
    header = "Form:"
    separator = "|"
    separator_bytes = len(separator.encode("utf-8")) * max(0, len(sections) - 1)
    available_bytes = max_utf8_bytes - len(header.encode("utf-8")) - separator_bytes
    available_characters = max_characters - len(header) - max(0, len(sections) - 1)
    if not sections or min(available_bytes, available_characters) < len(sections) * 4:
        _raise_projection_error(
            "Mureka cannot represent every section inside its prompt boundary",
            code="MUREKA_PROMPT_BUDGET_EXCEEDED",
        )

    decisions: dict[str, _MurekaCoverageDecision] = {}
    entries: list[str] = []
    for index, section in enumerate(sections):
        remaining_sections = len(sections) - index
        used_entry_bytes = sum(len(item.encode("utf-8")) for item in entries)
        used_entry_characters = sum(len(item) for item in entries)
        byte_share = max(
            4,
            (available_bytes - used_entry_bytes) // remaining_sections,
        )
        character_share = max(
            4,
            (available_characters - used_entry_characters) // remaining_sections,
        )
        name, _ = _bounded_mureka_text(
            section.name,
            max_characters=max(1, min(10, character_share // 3)),
            max_utf8_bytes=max(1, min(18, byte_share // 3)),
        )
        prefix = f"{index + 1}{name}e{round(section.energy * 10):g}:"
        action_budget_characters = character_share - len(prefix)
        action_budget_bytes = byte_share - len(prefix.encode("utf-8"))
        if action_budget_characters < 1 or action_budget_bytes < 1:
            _raise_projection_error(
                "Mureka cannot represent every section inside its prompt boundary",
                code="MUREKA_PROMPT_BUDGET_EXCEEDED",
            )
        action_phrases = [
            re.split(r"[，,；;。]", _compact_mureka_text(action), maxsplit=1)[0]
            for action in section.sound_actions
            if _compact_mureka_text(action)
        ]
        actions, actions_compressed = _bounded_mureka_text(
            "/".join(action_phrases),
            max_characters=action_budget_characters,
            max_utf8_bytes=action_budget_bytes,
        )
        if not actions:
            _raise_projection_error(
                "Mureka cannot represent every section action inside its prompt boundary",
                code="MUREKA_PROMPT_BUDGET_EXCEEDED",
            )
        entries.append(prefix + actions)
        energy_path = f"sections[{section.id}].energy"
        actions_path = f"sections[{section.id}].sound_actions"
        decisions[energy_path] = _MurekaCoverageDecision(
            status="COMPILED",
            budget_outcome="kept",
            reason="Section order and exact energy value are present in the Mureka form sketch.",
        )
        decisions[actions_path] = _MurekaCoverageDecision(
            status="APPROXIMATE",
            budget_outcome="compressed",
            reason=(
                "Section actions are an explicitly compressed per-section sketch, "
                "not a full mapping."
                if actions_compressed or len(action_phrases) > 1
                else "Section action is represented as a compact per-section sketch."
            ),
        )

    line = header + separator.join(entries)
    if len(line) > max_characters or len(line.encode("utf-8")) > max_utf8_bytes:
        raise AssertionError("Mureka form compiler exceeded its assigned budget")
    return line, decisions


def _compact_mureka_text(value: str) -> str:
    return " ".join(str(value).split()).strip(" ,;:\n")


def _bounded_mureka_text(
    value: str,
    *,
    max_characters: int,
    max_utf8_bytes: int,
) -> tuple[str, bool]:
    compact = _compact_mureka_text(value)
    if len(compact) <= max_characters and len(compact.encode("utf-8")) <= max_utf8_bytes:
        return compact, False
    if max_characters <= 0 or max_utf8_bytes <= 0:
        return "", bool(compact)
    marker = "~"
    if max_characters == 1 or max_utf8_bytes == 1:
        marker = ""
    character_budget = max_characters - len(marker)
    byte_budget = max_utf8_bytes - len(marker.encode("utf-8"))
    if character_budget <= 0 or byte_budget <= 0:
        return marker[:max_characters], True

    head_character_budget = max(1, (character_budget * 2) // 3)
    head_byte_budget = max(1, (byte_budget * 2) // 3)
    raw_head = _mureka_utf8_prefix(
        compact,
        max_characters=head_character_budget,
        max_utf8_bytes=head_byte_budget,
    )
    head = raw_head.rstrip(" ,;:")
    if " " in compact and " " in head:
        word_head = head.rsplit(" ", 1)[0].rstrip(" ,;:")
        if len(word_head) >= max(1, len(head) // 2):
            head = word_head
    tail_source = compact[len(raw_head) :]
    raw_tail = _mureka_utf8_suffix(
        tail_source,
        max_characters=character_budget - len(head),
        max_utf8_bytes=byte_budget - len(head.encode("utf-8")),
    )
    tail = raw_tail.lstrip(" ,;:")
    tail_offset = len(tail_source) - len(raw_tail)
    if (
        " " in compact
        and tail_offset > 0
        and tail_source[tail_offset - 1] != " "
        and " " in tail
    ):
        tail = tail.split(" ", 1)[1].lstrip(" ,;:")
    rendered = (head + marker + tail).strip(" ,;:")
    # A defensive prefix fallback handles unusual punctuation/whitespace cases
    # where trimming altered the split point.
    if len(rendered) > max_characters or len(rendered.encode("utf-8")) > max_utf8_bytes:
        rendered = _mureka_utf8_prefix(
            compact,
            max_characters=max_characters,
            max_utf8_bytes=max_utf8_bytes,
        ).rstrip(" ,;:")
    return rendered, True


def _mureka_utf8_prefix(
    value: str,
    *,
    max_characters: int,
    max_utf8_bytes: int,
) -> str:
    characters: list[str] = []
    byte_count = 0
    for character in value:
        encoded = character.encode("utf-8")
        if len(characters) >= max_characters or byte_count + len(encoded) > max_utf8_bytes:
            break
        characters.append(character)
        byte_count += len(encoded)
    return "".join(characters)


def _mureka_utf8_suffix(
    value: str,
    *,
    max_characters: int,
    max_utf8_bytes: int,
) -> str:
    characters: list[str] = []
    byte_count = 0
    for character in reversed(value):
        encoded = character.encode("utf-8")
        if len(characters) >= max_characters or byte_count + len(encoded) > max_utf8_bytes:
            break
        characters.append(character)
        byte_count += len(encoded)
    return "".join(reversed(characters))


def _mureka_prompt_usage(lines: Sequence[str]) -> tuple[int, int]:
    prompt = "\n".join(lines)
    return len(prompt), len(prompt.encode("utf-8"))


def _mureka_prompt_fits(prompt: str) -> bool:
    return (
        len(prompt) <= MUREKA_MAX_PROMPT_CHARACTERS
        and len(prompt.encode("utf-8")) <= MUREKA_MAX_PROMPT_UTF8_BYTES
    )


def _compile_additional_provider_prompt(
    intent: MusicGenerationIntent,
    *,
    max_characters: int,
) -> str:
    identity = intent.identity
    section_lines = [
        (
            f"{section.name} {section.start_ms // 1000}-{section.end_ms // 1000}s; "
            f"energy {section.energy:.2f}; {section.narrative_function}; "
            f"actions: {', '.join(section.sound_actions)}"
        )
        for section in intent.sections
    ]
    parts = [
        intent.creative_summary_en or intent.creative_summary_zh or intent.creative_goal,
        (
            f"Identity: {identity.genre}; {identity.bpm} BPM; {identity.key_mode}; "
            f"{identity.meter}; instrumentation: {', '.join(identity.instrumentation)}; "
            f"texture: {', '.join(identity.texture)}; dynamic arc: {identity.dynamic_arc}."
        ),
        "Structure: " + " | ".join(section_lines),
        (
            "Sound: foreground " + ", ".join(intent.sound.foreground)
            + "; midground " + ", ".join(intent.sound.midground)
            + "; background " + ", ".join(intent.sound.background)
            + f"; spatial {intent.sound.spatial_strategy}; dynamics {intent.sound.dynamic_strategy}."
        ),
    ]
    if intent.vocal_decision == "required":
        parts.append(
            "Vocal direction: "
            + "; ".join(
                value
                for value in (
                    intent.vocal.voice_role,
                    intent.vocal.character,
                    intent.vocal.vocal_range,
                    intent.vocal.delivery,
                    intent.vocal.harmony_strategy,
                )
                if value
            )
        )
    if intent.prohibited:
        parts.append("Avoid: " + "; ".join(intent.prohibited))
    prompt = "\n".join(part.strip() for part in parts if part and part.strip())
    if len(prompt) <= max_characters:
        return prompt
    clipped = prompt[: max_characters - 1].rsplit(" ", 1)[0].rstrip(" ,;:")
    return clipped + "."


_SINGER_LABEL = re.compile(
    r"^\s*(?:男|女|合|男声|女声|合唱|独唱|旁白|主唱|和声)\s*[：:]\s*",
    flags=re.IGNORECASE,
)


def _render_reviewed_lyrics(intent: MusicGenerationIntent) -> str:
    blocks: list[str] = []
    for section in intent.lyrics.sections:
        role = section.role.replace("_", " ").title() or section.name
        lines = [
            cleaned
            for line in section.lyrics
            if (cleaned := _SINGER_LABEL.sub("", line).strip())
        ]
        if lines:
            blocks.append(f"[{role}]\n" + "\n".join(lines))
    rendered = "\n\n".join(blocks).strip()
    if not rendered:
        _raise_projection_error(
            "Mureka vocal projection requires reviewed lyric lines",
            code="INCOMPLETE_LYRICS",
        )
    return rendered


def _additional_provider_coverage(
    intent: MusicGenerationIntent,
    *,
    prompt_path: str,
    lyrics_path: str | None = None,
    duration_status: Literal["DIRECT", "APPROXIMATE"] = "APPROXIMATE",
    mureka_compilation: _MurekaPromptCompilation | None = None,
) -> tuple[IntentProjectionCoverage, ...]:
    decisions = mureka_compilation.coverage if mureka_compilation else {}

    def decision_for(
        path: str,
        *,
        default_status: Literal["DIRECT", "COMPILED", "APPROXIMATE", "UNSUPPORTED"],
        default_reason: str,
    ) -> _MurekaCoverageDecision:
        return decisions.get(
            path,
            _MurekaCoverageDecision(
                status=default_status,
                budget_outcome="not_applicable",
                reason=default_reason,
            ),
        )

    genre_decision = decision_for(
        "identity.genre",
        default_status="COMPILED",
        default_reason="Genre is compiled into the provider prompt.",
    )
    instrumentation_decision = decision_for(
        "identity.instrumentation",
        default_status="COMPILED",
        default_reason="Instrumentation is compiled into the provider prompt.",
    )
    duration_decision = decision_for(
        "target_duration_ms",
        default_status=duration_status,
        default_reason=(
            "Duration is sent as a provider field."
            if duration_status == "DIRECT"
            else "Duration is a structural target inside the provider prompt."
        ),
    )
    coverage: list[IntentProjectionCoverage] = [
        coverage_item(
            intent_path="identity.genre",
            value=intent.identity.genre,
            criticality="MUST",
            status=genre_decision.status,
            provider_paths=(prompt_path,),
            reason=genre_decision.reason,
            budget_outcome=genre_decision.budget_outcome,
        ),
        coverage_item(
            intent_path="identity.instrumentation",
            value=intent.identity.instrumentation,
            criticality="MUST",
            status=instrumentation_decision.status,
            provider_paths=(prompt_path,),
            reason=instrumentation_decision.reason,
            budget_outcome=instrumentation_decision.budget_outcome,
        ),
        coverage_item(
            intent_path="target_duration_ms",
            value=intent.target_duration_ms,
            criticality="SHOULD",
            status=duration_decision.status,
            provider_paths=(("duration",) if duration_status == "DIRECT" else (prompt_path,)),
            reason=duration_decision.reason,
            budget_outcome=duration_decision.budget_outcome,
        ),
        coverage_item(
            intent_path="vocal.decision",
            value=intent.vocal.decision,
            criticality="MUST",
            status="COMPILED",
            provider_paths=((lyrics_path,) if lyrics_path else (prompt_path,)),
            reason="Vocal mode is compiled into the selected route and provider material.",
        ),
    ]
    if intent.vocal_decision == "required":
        assert lyrics_path is not None
        coverage.append(
            coverage_item(
                intent_path="lyrics.sections",
                value=[
                    section.model_dump(mode="json")
                    for section in intent.lyrics.sections
                ],
                criticality="MUST",
                status="DIRECT",
                provider_paths=(lyrics_path,),
                reason="Reviewed lyric lines are sent separately after singer-label sanitization.",
            )
        )
    for requirement in intent.requirements:
        if (
            mureka_compilation is not None
            and requirement.enforcement_surface != "provider_creative"
        ):
            # Local safety/provenance requirements are enforced outside the
            # provider prompt and must not be misreported as Mureka coverage.
            continue
        path = f"requirements[{requirement.id}]"
        requirement_decision = decision_for(
            path,
            default_status=(
                "APPROXIMATE"
                if requirement.approximation_allowed
                else "COMPILED"
            ),
            default_reason="Frozen requirement is represented in the compiled creative prompt.",
        )
        coverage.append(
            coverage_item(
                intent_path=path,
                value=requirement,
                criticality=requirement.criticality,
                status=requirement_decision.status,
                provider_paths=(
                    ()
                    if requirement_decision.status == "UNSUPPORTED"
                    else (prompt_path,)
                ),
                reason=requirement_decision.reason,
                budget_outcome=requirement_decision.budget_outcome,
            )
        )
    for section in intent.sections:
        energy_path = f"sections[{section.id}].energy"
        actions_path = f"sections[{section.id}].sound_actions"
        energy_decision = decision_for(
            energy_path,
            default_status="COMPILED",
            default_reason="Section energy is explicitly preserved in the prompt timeline.",
        )
        actions_decision = decision_for(
            actions_path,
            default_status="COMPILED",
            default_reason="Section sound actions are explicitly preserved in the prompt timeline.",
        )
        coverage.extend(
            (
                coverage_item(
                    intent_path=energy_path,
                    value=section.energy,
                    criticality="MUST",
                    status=energy_decision.status,
                    provider_paths=(prompt_path,),
                    reason=energy_decision.reason,
                    budget_outcome=energy_decision.budget_outcome,
                ),
                coverage_item(
                    intent_path=actions_path,
                    value=section.sound_actions,
                    criticality="MUST",
                    status=actions_decision.status,
                    provider_paths=(prompt_path,),
                    reason=actions_decision.reason,
                    budget_outcome=actions_decision.budget_outcome,
                ),
            )
        )
    return tuple(coverage)


def _additional_provider_lineage(
    payload: dict[str, Any],
    *,
    compiler_version: str,
    prompt_path: str,
    prompt_note: str | None = None,
) -> tuple[ProviderFieldLineage, ...]:
    source_map: dict[str, tuple[str, ...]] = {
        prompt_path: (
            "intent.creative_summary",
            "intent.identity",
            "intent.sections",
            "intent.sound",
            "intent.vocal",
            "intent.prohibited",
        ),
        "lyrics": ("intent.lyrics.sections",),
        "model": ("route.model_id",),
        "n": ("system_policy.paid_output_count",),
        "duration": ("projection_request.duration_ms",),
        "output_format": ("system_policy.audio_delivery_format",),
    }
    return tuple(
        ProviderFieldLineage(
            provider_path=key,
            source_paths=source_map.get(key, ("provider_policy",)),
            transform=(
                "direct"
                if key in {"model", "n", "duration", "output_format"}
                else "compiled"
            ),
            compiler_version=compiler_version,
            note=(
                prompt_note
                if key == prompt_path and prompt_note is not None
                else "Compiled by the autonomous provider projection."
            ),
        )
        for key in payload
    )


def _sunoapi_lineage(payload: dict[str, Any]) -> tuple[ProviderFieldLineage, ...]:
    sources: dict[str, tuple[str, ...]] = {
        "customMode": ("system_policy.reviewed_lyrics_only",),
        "instrumental": ("intent.vocal.decision",),
        "model": (
            "input_brief.creation_mode",
            "intent.target_duration_ms",
            "intent.identity",
        ),
        "callBackUrl": ("system_policy.local_polling_only",),
        "style": (
            "intent.identity",
            "intent.sections",
            "intent.sound",
            "intent.vocal",
            "intent.requirements",
            "intent.revision_directives",
        ),
        "title": ("input_brief.title",),
        "prompt": ("intent.lyrics.sections",),
        "negativeTags": ("intent.prohibited",),
    }
    notes = {
        "customMode": "Custom Mode prevents provider-side lyric invention.",
        "model": "The Agent selects a documented model from frozen creative intent; the creator does not choose provider mechanics.",
        "callBackUrl": (
            "Required-schema sentinel remains on the same provider origin. Callback delivery is ignored; authenticated record-info polling is the only completion truth."
        ),
        "prompt": "In vocal Custom Mode this field contains strict reviewed lyrics after speaker-label sanitization.",
    }
    return tuple(
        ProviderFieldLineage(
            provider_path=key,
            source_paths=sources[key],
            transform=("direct" if key in {"instrumental", "prompt"} else "compiled"),
            compiler_version=SUNOAPI_COMPILER_VERSION,
            note=notes.get(
                key,
                "Deterministically compiled by the SunoAPI.org provider projection.",
            ),
        )
        for key in payload
    )


def _model_sha256(model: BaseModel) -> str:
    return canonical_sha256(model.model_dump(mode="json"))


def _stable_unique(values: Iterable[object]) -> tuple[str, ...]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        normalized = str(value).strip()
        if normalized and normalized not in seen:
            seen.add(normalized)
            result.append(normalized)
    return tuple(result)


def _raise_projection_error(message: str, *, code: str) -> None:
    raise GenerationPreflightError(message, code=code)


__all__ = [
    "GenerationProjectionPreview",
    "InputBrief",
    "InputSourceEvidence",
    "LyricsIntentContract",
    "MusicGenerationIntent",
    "ProviderBillingBoundary",
    "ProviderFieldLineage",
    "ProviderProjection",
    "compile_generation_projection",
    "compile_generation_projection_preview",
    "compile_input_brief",
    "compile_music_generation_intent",
]
