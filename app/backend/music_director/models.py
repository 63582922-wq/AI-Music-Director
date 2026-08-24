from __future__ import annotations

import hashlib
import json
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator, model_validator

from .generation_reconciliation import GenerationReconciliationRecord
from .lyrics_contract import lyric_edit_directives
from .take_comparison import TakeComparisonEvidence
from .take_feedback import TakeFeedbackJointRevisionBasis, TakeFeedbackSelection


ProjectStatus = Literal["DRAFT", "READY_FOR_REVIEW", "APPROVED_FOR_GENERATION", "ARCHIVED"]
RunEngine = Literal["heuristic", "openai", "deepseek", "minimax_m3", "creative_agent"]
RunPurpose = Literal[
    "direction",
    "critic_refinement",
    "take_feedback_refinement",
    "user_refinement",
]
UserRevisionScope = Literal["lyrics", "arrangement", "overall"]
UserRevisionTargetSurface = Literal[
    "creative_direction",
    "lyrics",
    "composition",
    "arrangement",
    "vocal_design",
    "sound_design",
    "generation_handoff",
]
CreationMode = Literal[
    "undecided",
    "vocal_song",
    "instrumental_music",
    "screen_score",
    "game_score",
    "functional_music",
    "remix_arrangement",
    "experimental_sound",
]
VocalMode = Literal["instrumental", "vocal", "undecided"]
VocalPreference = Literal[
    "agent_decides",
    "male_lead",
    "female_lead",
    "duet",
]
VocalDecision = Literal["required", "forbidden", "undecided"]
LyricsFidelity = Literal[
    "preserve_exact",
    "preserve_meaning",
    "inspiration_only",
]
RunStatus = Literal[
    "QUEUED",
    "RUNNING",
    "NEEDS_REVIEW",
    "SUCCEEDED",
    "FAILED",
    "INTERRUPTED",
    "CANCELLED",
]
RunRecoveryCategory = Literal[
    "active",
    "completed_unselected",
    "ready_to_generate",
    "ready_to_listen",
    "quality_review",
    "review_required",
    "resumable_failure",
    "terminal_failure",
    "cancelled",
]
RunRecoveryAction = Literal[
    "wait",
    "select_run",
    "generate",
    "listen",
    "create_corrective_revision",
    "resume",
    "start_new_run",
]
StepStatus = Literal[
    "QUEUED",
    "RUNNING",
    "SUCCEEDED",
    "FAILED",
    "SKIPPED",
    "NEEDS_REVIEW",
    "INTERRUPTED",
    "CANCELLED",
]
StageAttemptStatus = Literal[
    "QUEUED",
    "SUBMITTING",
    "RESPONSE_RECEIVED",
    "VALIDATING",
    "SUCCEEDED",
    "FAILED",
    "INTERRUPTED",
    "CANCELLED",
]
UsageCompleteness = Literal[
    "COMPLETE",
    "PROVIDER_OMITTED",
    "SUBMISSION_UNCONFIRMED",
    "LEGACY_INCOMPLETE",
]
AttemptKind = Literal[
    "PLANNED",
    "PROVIDER_FALLBACK",
    "STRUCTURAL_REPAIR",
    "CONTRACT_REPAIR",
    "TRANSIENT_RETRY",
    "REFLECTIVE_RECOVERY",
    "LEGACY",
]
AttemptInitiator = Literal[
    "INITIAL",
    "AUTOMATIC",
    "USER_RESUME",
    "PROCESS_RECOVERY",
    "LEGACY",
]
AttemptFailureClass = Literal[
    "STRUCTURE",
    "CONTRACT",
    "TRANSIENT_PROVIDER",
    "TRUNCATED_RESPONSE",
    "CONTENT_POLICY",
    "BUDGET",
    "TERMINAL_PROVIDER",
    "UNKNOWN",
]
BudgetChargeBasis = Literal["OBSERVED", "RESERVED", "LEGACY"]
BudgetForecastReason = Literal[
    "READY",
    "REQUEST_BUDGET_EXHAUSTED",
    "REQUEST_TAIL_BUDGET_INSUFFICIENT",
    "TOKEN_BUDGET_EXHAUSTED",
    "TOKEN_BUDGET_INSUFFICIENT",
    "SEARCH_PARENT_BUDGET_INSUFFICIENT",
]
GenerationStatus = Literal[
    "NOT_CONNECTED",
    "MANUAL_PACKAGE_READY",
    "IMPORTED",
    "VERIFIED",
    "BLOCKED",
    "FAILED",
]
GenerationJobStatus = Literal[
    "AWAITING_AUTHORIZATION",
    "SUBMITTING",
    "VERIFIED",
    "VERIFICATION_FAILED",
    "REJECTED",
    "UNKNOWN_SUBMISSION",
    "RECONCILED_NO_RESULT",
    "VALIDATION_FAILED",
]
GenerationDurationMode = Literal["agent_recommended", "validation_preview", "custom"]
GenerationSelectionMode = Literal[
    "agent_recommended",
    "selected_provider",
    "selected_providers",
    "compare_all_compatible",
]
SearchRole = Literal["core", "counterfactual", "minimal", "wildcard"]
DifferenceDimension = Literal[
    "arrangement",
    "harmony",
    "rhythm",
    "instrumentation",
    "vocal_persona",
    "production",
]
SearchRoundStatus = Literal[
    "DRAFT",
    "READY",
    "RUNNING",
    "PARTIAL",
    "COMPLETED",
    "FAILED",
    "CANCELLED",
]
BlindReviewState = Literal["NOT_STARTED", "READY", "IN_PROGRESS", "COMPLETED"]
SearchRoleRunStatus = Literal[
    "READY",
    "RUNNING",
    "SUCCEEDED",
    "FAILED",
    "INTERRUPTED",
    "CANCELLED",
]
SearchAuditStatus = Literal["NOT_RUN", "PASSED", "FAILED"]
ProjectionStatus = Literal["PROJECTABLE", "UNSUPPORTED"]
AudioEvidenceSource = Literal["manual", "deterministic_analysis", "model_analysis"]
AudioEvidenceCategory = Literal[
    "observation",
    "issue",
    "strength",
    "question",
    "transition",
    "lyrics",
    "vocal",
    "arrangement",
    "mix",
    "other",
]
AudioEvidenceVerdict = Literal["confirmed", "dismissed", "preserve", "fix"]
AcceptanceCriterionStatus = Literal["PASS", "FAIL", "NEEDS_REVIEW", "NOT_APPLICABLE"]
TakeAcceptanceStatus = Literal["BLOCKED", "NEEDS_REVIEW", "REJECTED", "ACCEPTED"]
TakeUserVerdict = Literal["PENDING", "ACCEPT", "REJECT"]
CreativeSourceKind = Literal["text", "article", "document", "image", "audio"]
CreativeSourceUse = Literal[
    "spark",
    "meaning",
    "visual_world",
    "sonic_reference",
    "structure",
    "lyrics_material",
    "reference_facts",
]
CreativeSourceFidelity = Literal[
    "open_interpretation",
    "preserve_meaning",
    "quote_or_fact",
]
CreativeSourceAnalysisStatus = Literal[
    "READY_TEXT",
    "NEEDS_MULTIMODAL_ANALYSIS",
    "READY_MULTIMODAL",
    "READY_AUDIO_PHYSICAL",
    "FAILED",
]
AudioSourceRightsBasis = Literal[
    "owned_or_created",
    "licensed",
    "public_domain",
    "authorized_reference_only",
]

SEARCH_ROLES: tuple[SearchRole, ...] = (
    "core",
    "counterfactual",
    "minimal",
    "wildcard",
)


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class CreateProjectRequest(StrictModel):
    title: str = Field(min_length=1, max_length=120)
    # Creative material is not a form field to be squeezed into an arbitrary
    # character cap.  The local app stores the full source and the Agent
    # compiler decides how to carry it through the model's physical context.
    inspiration: str = ""
    creation_mode: CreationMode = "undecided"
    intent: str = Field(default="自由音乐创作", min_length=1)
    keywords: list[str] = Field(default_factory=list, max_length=12)
    style_tags: list[str] = Field(default_factory=list, max_length=12)
    # A creative target is provider-neutral.  Adapters decide whether a given
    # service can deliver it in one request; the project contract only needs a
    # positive duration.
    target_duration_seconds: int = Field(default=180, ge=1)
    vocals: VocalMode = "undecided"
    # These are expressed as stable product choices for new work. Historical
    # snapshots remain readable because their free-form strings are preserved.
    lyrics_language: str = Field(default="由 Agent 决定", min_length=1, max_length=40)
    lyrics_seed: str | None = None
    # New projects default to semantic preservation. Historical snapshots that
    # omit this field remain readable and retain their frozen work orders/runs.
    lyrics_fidelity: LyricsFidelity = "preserve_meaning"
    vocal_direction: str | None = None
    vocal_preference: VocalPreference = "agent_decides"
    # Provider-scoped saved voice. The actual provider identity is resolved
    # from the voice library; it is never accepted from the browser.
    voice_profile_id: str | None = Field(default=None, max_length=120)
    reference_notes: str | None = None

    @field_validator("keywords")
    @classmethod
    def normalize_keywords(cls, value: list[str]) -> list[str]:
        unique: list[str] = []
        for keyword in value:
            normalized = keyword.strip()
            if normalized and normalized not in unique:
                unique.append(normalized)
        return unique

    @field_validator("style_tags")
    @classmethod
    def normalize_style_tags(cls, value: list[str]) -> list[str]:
        unique: list[str] = []
        for tag in value:
            normalized = tag.strip()
            if normalized and normalized not in unique:
                unique.append(normalized)
        return unique

    @model_validator(mode="after")
    def creation_mode_and_vocals_are_compatible(self) -> "CreateProjectRequest":
        if self.creation_mode == "vocal_song" and self.vocals == "instrumental":
            raise ValueError("vocal_song cannot be marked instrumental")
        if self.creation_mode == "instrumental_music" and self.vocals == "vocal":
            raise ValueError("instrumental_music cannot be marked vocal")
        if (
            self.creation_mode == "instrumental_music"
            and self.vocal_preference != "agent_decides"
        ):
            raise ValueError("instrumental_music cannot request a lead-vocal preference")
        if self.vocals == "instrumental" and self.vocal_preference != "agent_decides":
            raise ValueError("instrumental work cannot request a lead-vocal preference")
        return self


class UpdateProjectRequest(StrictModel):
    expected_revision: int = Field(ge=1)
    source: CreateProjectRequest


class RunPreflightRequest(StrictModel):
    engine: RunEngine = "heuristic"
    model: str | None = Field(default=None, max_length=120)
    max_total_tokens: int | None = Field(default=None, ge=1000, le=2_000_000)

    @model_validator(mode="after")
    def model_only_for_agent(self) -> "RunPreflightRequest":
        if self.engine == "heuristic" and (self.model or self.max_total_tokens is not None):
            raise ValueError("model and token budget can only be set for an agent engine")
        return self


class RunPreflightConfirmation(StrictModel):
    preflight_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    source_revision: int = Field(ge=1)
    compiled_at: datetime
    work_order_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")

    @field_validator("compiled_at")
    @classmethod
    def compiled_at_has_timezone(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("compiled_at must include a timezone")
        return value


class StartRunRequest(RunPreflightRequest):
    preflight: RunPreflightConfirmation | None = None

    @model_validator(mode="after")
    def preflight_only_for_agent(self) -> "StartRunRequest":
        if self.engine == "heuristic" and self.preflight is not None:
            raise ValueError("heuristic runs do not accept an Agent preflight")
        return self


class RunRevisionPreflightRequest(StrictModel):
    engine: Literal["creative_agent", "deepseek"] = "creative_agent"
    instruction: str | None = Field(default=None, min_length=3)
    model: str | None = Field(default=None, min_length=1, max_length=120)
    max_total_tokens: int | None = Field(default=None, ge=1000, le=2_000_000)


class CreateRunRevisionRequest(RunRevisionPreflightRequest):
    preflight: RunPreflightConfirmation | None = None


class UserRevisionPreflightRequest(StrictModel):
    """A user-led text-plan change. It deliberately does not depend on Critic."""

    engine: Literal["creative_agent", "deepseek"] = "creative_agent"
    scope: UserRevisionScope
    instruction: str = Field(min_length=3, max_length=5_000)
    section_names: list[str] = Field(default_factory=list, max_length=12)
    replacement_lyrics: str | None = Field(default=None, min_length=3, max_length=30_000)
    lyrics_edit_template: str | None = Field(default=None, min_length=3, max_length=30_000)
    model: str | None = Field(default=None, min_length=1, max_length=120)
    max_total_tokens: int | None = Field(default=None, ge=1000, le=2_000_000)

    @field_validator("instruction")
    @classmethod
    def normalized_instruction(cls, value: str) -> str:
        normalized = value.strip()
        if len(normalized) < 3:
            raise ValueError("plan revision instruction must contain at least 3 non-space characters")
        return normalized

    @field_validator("replacement_lyrics")
    @classmethod
    def normalized_replacement_lyrics(cls, value: str | None) -> str | None:
        if value is None:
            return None
        normalized = value.strip()
        if len(normalized) < 3:
            raise ValueError("replacement_lyrics must contain at least 3 non-space characters")
        return normalized

    @field_validator("lyrics_edit_template")
    @classmethod
    def normalized_lyrics_edit_template(cls, value: str | None) -> str | None:
        if value is None:
            return None
        normalized = value.strip()
        if len(normalized) < 3:
            raise ValueError("lyrics_edit_template must contain at least 3 non-space characters")
        lyric_edit_directives(normalized)
        return normalized

    @field_validator("section_names")
    @classmethod
    def unique_section_names(cls, value: list[str]) -> list[str]:
        normalized: list[str] = []
        for item in value:
            name = item.strip()
            if name and name not in normalized:
                normalized.append(name)
        return normalized

    @model_validator(mode="after")
    def scope_matches_optional_detail(self) -> "UserRevisionPreflightRequest":
        if self.scope == "arrangement" and not self.section_names:
            raise ValueError("arrangement refinement requires at least one section name")
        if self.scope != "arrangement" and self.section_names:
            raise ValueError("section_names are only valid for arrangement refinement")
        if self.scope != "lyrics" and self.replacement_lyrics is not None:
            raise ValueError("replacement_lyrics are only valid for lyrics refinement")
        if self.scope != "lyrics" and self.lyrics_edit_template is not None:
            raise ValueError("lyrics_edit_template is only valid for lyrics refinement")
        if self.replacement_lyrics is not None and self.lyrics_edit_template is not None:
            raise ValueError("replacement_lyrics and lyrics_edit_template are mutually exclusive")
        return self


class CreateUserRevisionRequest(UserRevisionPreflightRequest):
    preflight: RunPreflightConfirmation | None = None


class TakeFeedbackRevisionPreflightRequest(StrictModel):
    selection: TakeFeedbackSelection
    model: str | None = Field(default=None, min_length=1, max_length=120)
    max_total_tokens: int | None = Field(default=None, ge=1000, le=2_000_000)


class CreateTakeFeedbackRevisionRequest(TakeFeedbackRevisionPreflightRequest):
    preflight: RunPreflightConfirmation | None = None


class ConfirmGenerationNoResultRequest(StrictModel):
    user_confirmed_no_result: Literal[True]


class BindSunoApiTaskIdRequest(StrictModel):
    """User-supplied identity of an already-submitted SunoAPI.org task.

    This value is only a recovery anchor.  Accepting it never authorizes or
    performs another music-generation request.
    """

    task_id: str = Field(
        min_length=8,
        max_length=200,
        pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]{6,198}[A-Za-z0-9]$",
    )


class CreateSearchRoundRequest(StrictModel):
    """A bounded text-agent search request; it cannot authorize music generation."""

    engine: Literal["creative_agent", "deepseek"] = "creative_agent"
    model: str | None = Field(default=None, min_length=1, max_length=120)
    max_agent_requests: int = Field(default=36, ge=4, le=64)
    max_total_tokens: int = Field(default=240_000, ge=1000, le=2_000_000)


class ProviderCredentialRequest(StrictModel):
    api_key: SecretStr

    @model_validator(mode="after")
    def validate_secret(self) -> "ProviderCredentialRequest":
        value = self.api_key.get_secret_value().strip()
        if len(value) < 12 or len(value) > 512:
            raise ValueError("API key length is invalid")
        if any(character.isspace() for character in value):
            raise ValueError("API key must not contain whitespace")
        return self


class ProviderStatus(StrictModel):
    provider: Literal[
        "minimax_m3",
        "deepseek",
        "eleven_music",
        "minimax_music",
        "mureka_music",
        "stable_audio",
        "sunoapi_org",
    ]
    configured: bool
    runtime_status: str
    model: str
    base_url: str
    storage: Literal["macos_keychain", "render_environment"] = "macos_keychain"
    last_verified_at: datetime | None = None
    subscription_tier: str | None = None
    subscription_status: str | None = None
    available_credits: int | None = Field(default=None, ge=0)
    verification_boundary: str | None = None


class ProviderVerification(StrictModel):
    provider: Literal[
        "eleven_music",
        "minimax_music",
        "mureka_music",
        "stable_audio",
        "sunoapi_org",
    ] = "eleven_music"
    runtime_status: Literal["CREDENTIAL_VERIFIED"] = "CREDENTIAL_VERIFIED"
    subscription_tier: str | None = None
    subscription_status: str | None = None
    available_credits: int | None = Field(default=None, ge=0)
    verified_at: datetime
    boundary: str


class SelectRunRequest(StrictModel):
    run_id: str
    reason: str | None = Field(default=None, max_length=1000)


class CreativeSourceSemanticAnalysis(StrictModel):
    """Versioned MiniMax visual evidence bound to one immutable source file.

    Historical Token Plan VLM evidence remains readable. New evidence is
    produced by the same MiniMax-M3 model used as the creative Agent primary.
    """

    provider: Literal["minimax_vision", "minimax_m3"] = "minimax_m3"
    capability_id: Literal[
        "minimax-token-plan-vlm",
        "minimax-m3-multimodal",
    ] = "minimax-m3-multimodal"
    adapter_version: Literal[
        "minimax-vision-v1",
        "minimax-m3-source-v1",
    ] = "minimax-m3-source-v1"
    endpoint: Literal[
        "/v1/coding_plan/vlm",
        "/anthropic/v1/messages",
    ] = "/anthropic/v1/messages"
    source_sha256: str = Field(min_length=64, max_length=64)
    prompt: str = Field(min_length=1, max_length=4000)
    content: str = Field(min_length=1, max_length=50_000)
    content_sha256: str = Field(min_length=64, max_length=64)
    trace_id: str | None = Field(default=None, max_length=200)
    analyzed_at: datetime
    evidence_boundary: str = Field(min_length=3, max_length=1200)

    @model_validator(mode="after")
    def content_checksum_matches_evidence(self) -> "CreativeSourceSemanticAnalysis":
        observed = hashlib.sha256(self.content.encode("utf-8")).hexdigest()
        if self.content_sha256 != observed:
            raise ValueError("semantic analysis content checksum does not match evidence")
        return self


class AudioMetricEstimate(StrictModel):
    """A versioned estimate that must never be presented as an observed fact."""

    value: float
    unit: str = Field(min_length=1, max_length=24)
    algorithm: str = Field(min_length=1, max_length=80)
    algorithm_version: str = Field(min_length=1, max_length=40)
    confidence: float = Field(ge=0, le=1)


class AudioSectionBoundaryCandidate(StrictModel):
    position_ms: int = Field(gt=0)
    confidence: float = Field(ge=0, le=1)
    algorithm: str = Field(min_length=1, max_length=80)
    algorithm_version: str = Field(min_length=1, max_length=40)


class DeterministicAudioAnalysis(StrictModel):
    """Local PCM evidence; it contains no semantic listening claim."""

    analyzer: Literal["local-pcm-physical-analysis"] = "local-pcm-physical-analysis"
    analyzer_version: Literal["1.0.0"] = "1.0.0"
    decoded_sample_rate_hz: int = Field(gt=0)
    waveform_peak_envelope: list[float] = Field(min_length=1, max_length=240)
    peak_dbfs: float = Field(ge=-160, le=24)
    rms_dbfs: float = Field(ge=-160, le=24)
    silence_fraction: float = Field(ge=0, le=1)
    clipping_fraction: float = Field(ge=0, le=1)
    crest_factor_db: float = Field(ge=0, le=180)
    bpm_estimate: AudioMetricEstimate | None = None
    key_estimate: AudioMetricEstimate | None = None
    section_boundary_candidates: list[AudioSectionBoundaryCandidate] = Field(
        default_factory=list,
        max_length=24,
    )
    analyzed_at: datetime
    evidence_boundary: str = Field(min_length=3, max_length=1200)


class AudioQcIssueRecord(StrictModel):
    code: str = Field(min_length=3, max_length=120)
    severity: Literal["INFO", "ATTENTION"]
    message: str = Field(min_length=3, max_length=600)
    observed: float | int | str | None = None
    threshold: float | int | str | None = None


class AudioQcTechnicalMetrics(StrictModel):
    """Measured delivery properties; never an aesthetic or rights score."""

    codec: str = Field(min_length=1, max_length=80)
    container: str | None = Field(default=None, max_length=120)
    duration_seconds: float = Field(gt=0)
    sample_rate_hz: int = Field(gt=0)
    bit_depth: int | None = Field(default=None, gt=0, le=64)
    bitrate_bps: int | None = Field(default=None, gt=0)
    channels: int = Field(ge=1, le=32)
    channel_layout: str | None = Field(default=None, max_length=120)
    integrated_lufs: float | None = None
    loudness_range_lu: float | None = Field(default=None, ge=0)
    true_peak_dbtp: float | None = None
    sample_peak_dbfs: float | None = None
    decoded_sample_count: int | None = Field(default=None, ge=0)
    clipped_sample_count: int | None = Field(default=None, ge=0)
    clipped_sample_fraction: float | None = Field(default=None, ge=0, le=1)
    leading_silence_seconds: float | None = Field(default=None, ge=0)
    trailing_silence_seconds: float | None = Field(default=None, ge=0)
    spectral_rolloff_hz_p50: float | None = Field(default=None, ge=0)
    spectral_rolloff_hz_p95: float | None = Field(default=None, ge=0)
    spectral_bandwidth_proxy_hz: float | None = Field(default=None, ge=0)
    spectral_bandwidth_method: Literal[
        "p95_of_framewise_85pct_energy_rolloff"
    ] = "p95_of_framewise_85pct_energy_rolloff"


class AudioQcReport(StrictModel):
    """Checksum-bound local release-delivery evidence for one stored Take."""

    version: Literal["audio-qc-v2"] = "audio-qc-v2"
    level: Literal[
        "FILE_INTACT",
        "TECHNICAL_ATTENTION",
        "RELEASE_CANDIDATE",
    ]
    file_name: str = Field(min_length=1, max_length=500)
    file_size_bytes: int = Field(gt=0)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    metrics: AudioQcTechnicalMetrics
    issues: list[AudioQcIssueRecord] = Field(default_factory=list, max_length=32)
    analyzed_at: datetime
    analysis_errors: list[str] = Field(default_factory=list, max_length=8)
    evidence_boundary: str = Field(min_length=3, max_length=1600)


class SunoTimestampedLyricSegment(StrictModel):
    """One provider-returned sung-text segment with its observed time range."""

    text: str = Field(min_length=1, max_length=500)
    start_seconds: float = Field(ge=0)
    end_seconds: float = Field(ge=0)
    alignment_succeeded: bool

    @model_validator(mode="after")
    def time_range_is_ordered(self) -> "SunoTimestampedLyricSegment":
        if self.end_seconds < self.start_seconds:
            raise ValueError("timestamped lyric segment ends before it starts")
        return self


class SunoLyricsFidelityReport(StrictModel):
    """Evidence that compares frozen submitted lyrics with one Suno Take.

    This report is deliberately separate from physical-file verification and
    from aesthetic review.  It can prove omissions, extra repetitions and
    ordering differences in provider-returned timestamped lyrics; it cannot
    prove pronunciation, pitch, emotion, voice identity or musical quality.
    """

    version: Literal["suno-lyrics-fidelity-v1"] = "suno-lyrics-fidelity-v1"
    status: Literal["MATCHED", "DEVIATED", "UNAVAILABLE"]
    provider: Literal["sunoapi_org"] = "sunoapi_org"
    provider_task_id: str = Field(min_length=1, max_length=240)
    provider_audio_id: str = Field(min_length=1, max_length=240)
    requested_lyrics_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    provider_prompt_sha256: str | None = Field(
        default=None,
        pattern=r"^[0-9a-f]{64}$",
    )
    provider_prompt_matches_request: bool | None = None
    requested_line_count: int = Field(ge=0, le=2000)
    actual_segment_count: int = Field(ge=0, le=2000)
    ordered_match_count: int = Field(ge=0, le=2000)
    ordered_coverage_ratio: float = Field(ge=0, le=1)
    missing_occurrence_count: int = Field(ge=0, le=2000)
    extra_occurrence_count: int = Field(ge=0, le=2000)
    reordered_occurrence_count: int = Field(ge=0, le=2000)
    actual_segments: list[SunoTimestampedLyricSegment] = Field(
        default_factory=list,
        max_length=2000,
    )
    provider_alignment_value: float | None = None
    provider_response_sha256: str | None = Field(
        default=None,
        pattern=r"^[0-9a-f]{64}$",
    )
    issues: list[str] = Field(default_factory=list, max_length=16)
    checked_at: datetime
    evidence_boundary: str = Field(min_length=3, max_length=1600)

    @model_validator(mode="after")
    def evidence_shape_matches_status(self) -> "SunoLyricsFidelityReport":
        if self.actual_segment_count != len(self.actual_segments):
            raise ValueError("timestamped lyric segment count does not match evidence")
        if self.ordered_match_count > self.requested_line_count:
            raise ValueError("ordered lyric matches exceed the compared sequences")
        if self.status == "MATCHED":
            if self.provider_prompt_matches_request is not True:
                raise ValueError("matched lyrics require matching provider prompt evidence")
            if (
                self.requested_line_count == 0
                or self.actual_segment_count == 0
                or self.ordered_coverage_ratio != 1
                or self.missing_occurrence_count
                or self.extra_occurrence_count
                or self.reordered_occurrence_count
            ):
                raise ValueError("matched lyrics require complete ordered occurrence evidence")
        return self


class MusicQualityAssessment(StrictModel):
    """Evidence-bound quality pass over a physical Take.

    The local analyzer can identify signal health, duration fit and energy
    contrast candidates. It cannot prove that a song is beautiful, that a
    singer is expressive, or that lyrics are intelligible; those remain human
    listening questions and are explicitly carried forward.
    """

    version: Literal["music-quality-assessment-v1"] = "music-quality-assessment-v1"
    status: Literal["PHYSICAL_PASS", "PHYSICAL_ATTENTION", "NOT_ASSESSED"]
    physical_score: int = Field(ge=0, le=100)
    dimensions: dict[str, int] = Field(min_length=1, max_length=12)
    observed_facts: list[str] = Field(default_factory=list, max_length=16)
    risks: list[str] = Field(default_factory=list, max_length=12)
    not_assessed: list[str] = Field(default_factory=list, max_length=12)
    next_experiment_variable: str = Field(min_length=3, max_length=200)
    expected_change: str = Field(min_length=3, max_length=500)
    evidence_boundary: str = Field(min_length=3, max_length=1200)
    assessed_at: datetime

    @field_validator("dimensions")
    @classmethod
    def dimension_scores_are_bounded(cls, value: dict[str, int]) -> dict[str, int]:
        if any(score < 0 or score > 100 for score in value.values()):
            raise ValueError("music quality dimension scores must be between 0 and 100")
        return value


class ProviderBenchmarkSample(StrictModel):
    provider: str = Field(min_length=2, max_length=120)
    adapter: str | None = Field(default=None, max_length=120)
    model_id: str | None = Field(default=None, max_length=120)
    take_id: str
    duration_seconds: float | None = Field(default=None, ge=0)
    physical_score: int | None = Field(default=None, ge=0, le=100)
    human_score: int | None = Field(default=None, ge=1, le=5)
    human_reason: str | None = Field(default=None, max_length=2000)
    evidence_status: Literal["PHYSICAL_ONLY", "PHYSICAL_AND_HUMAN", "MISSING_PHYSICAL"]


class ProviderBenchmarkSnapshot(StrictModel):
    version: Literal["provider-benchmark-v1"] = "provider-benchmark-v1"
    project_id: str
    run_id: str
    samples: list[ProviderBenchmarkSample] = Field(default_factory=list, max_length=20)
    comparable_sample_count: int = Field(ge=0)
    boundary: str = Field(min_length=3, max_length=1200)
    generated_at: datetime


class CreativeTextSelectionSegment(StrictModel):
    position: Literal["full", "head", "middle", "tail"]
    start_char: int = Field(ge=0)
    end_char: int = Field(gt=0)

    @model_validator(mode="after")
    def range_is_non_empty(self) -> "CreativeTextSelectionSegment":
        if self.end_char <= self.start_char:
            raise ValueError("text selection range must be non-empty")
        return self


class CreativeTextSelection(StrictModel):
    strategy: Literal["full", "head_middle_tail", "legacy_unknown_truncated"]
    segments: list[CreativeTextSelectionSegment] = Field(
        default_factory=list,
        max_length=3,
    )

    @model_validator(mode="after")
    def segments_match_strategy(self) -> "CreativeTextSelection":
        positions = [segment.position for segment in self.segments]
        if self.strategy == "full" and positions != ["full"]:
            raise ValueError("full text selection requires one full range")
        if self.strategy == "head_middle_tail" and positions != [
            "head",
            "middle",
            "tail",
        ]:
            raise ValueError("head/middle/tail selection requires three ordered ranges")
        if self.strategy == "legacy_unknown_truncated" and self.segments:
            raise ValueError("legacy unknown selection cannot invent source ranges")
        return self


class CreativeSourceAsset(StrictModel):
    """One immutable local source plus its explicit creative-use contract."""

    id: str
    project_id: str
    revision_added: int = Field(ge=1)
    filename: str = Field(min_length=1, max_length=240)
    relative_path: str = Field(min_length=1, max_length=500)
    sha256: str = Field(min_length=64, max_length=64)
    media_type: str = Field(min_length=1, max_length=120)
    kind: CreativeSourceKind
    creative_use: CreativeSourceUse = "spark"
    fidelity: CreativeSourceFidelity = "open_interpretation"
    user_note: str | None = Field(default=None, max_length=1200)
    size_bytes: int = Field(ge=1)
    analysis_status: CreativeSourceAnalysisStatus
    analysis_boundary: str = Field(min_length=3, max_length=1200)
    extraction_method: str | None = Field(default=None, max_length=120)
    extracted_text: str | None = Field(default=None, max_length=50_000)
    extracted_text_sha256: str | None = Field(default=None, min_length=64, max_length=64)
    extraction_truncated: bool = False
    extracted_text_source_chars: int | None = Field(default=None, ge=1)
    extracted_text_selection: CreativeTextSelection | None = None
    image_width: int | None = Field(default=None, gt=0, le=100_000)
    image_height: int | None = Field(default=None, gt=0, le=100_000)
    semantic_analysis: CreativeSourceSemanticAnalysis | None = None
    audio_rights_basis: AudioSourceRightsBasis | None = None
    audio_borrow_intent: str | None = Field(default=None, min_length=3, max_length=1200)
    audio_avoid_intent: str | None = Field(default=None, max_length=1200)
    duration_seconds: float | None = Field(default=None, ge=1, le=900)
    codec: str | None = Field(default=None, min_length=1, max_length=40)
    sample_rate_hz: int | None = Field(default=None, gt=0)
    channels: int | None = Field(default=None, ge=1, le=8)
    bitrate_bps: int | None = Field(default=None, gt=0)
    deterministic_audio_analysis: DeterministicAudioAnalysis | None = None
    active: bool = True
    created_at: datetime

    @model_validator(mode="after")
    def analysis_matches_observed_modality(self) -> "CreativeSourceAsset":
        if self.analysis_status == "READY_TEXT":
            if not self.extracted_text or not self.extracted_text_sha256:
                raise ValueError("READY_TEXT source requires extracted text and checksum")
            if self.extracted_text_selection is None:
                self.extracted_text_selection = CreativeTextSelection(
                    strategy=(
                        "legacy_unknown_truncated"
                        if self.extraction_truncated
                        else "full"
                    ),
                    segments=(
                        []
                        if self.extraction_truncated
                        else [
                            CreativeTextSelectionSegment(
                                position="full",
                                start_char=0,
                                end_char=len(self.extracted_text),
                            )
                        ]
                    ),
                )
            if (
                self.extracted_text_source_chars is None
                and self.extracted_text_selection.strategy == "full"
            ):
                self.extracted_text_source_chars = len(self.extracted_text)
            if self.extracted_text_selection.strategy == "full":
                if self.extraction_truncated:
                    raise ValueError("full text selection cannot be marked truncated")
                if self.extracted_text_source_chars != len(self.extracted_text):
                    raise ValueError(
                        "full text selection must cover every normalized source character"
                    )
                full_segment = self.extracted_text_selection.segments[0]
                if (
                    full_segment.start_char != 0
                    or full_segment.end_char != self.extracted_text_source_chars
                ):
                    raise ValueError("full text selection range must cover the complete source")
            elif self.extracted_text_selection.strategy == "head_middle_tail":
                if not self.extraction_truncated:
                    raise ValueError("head/middle/tail selection must be marked truncated")
                if (
                    self.extracted_text_source_chars is None
                    or self.extracted_text_source_chars <= len(self.extracted_text)
                ):
                    raise ValueError(
                        "head/middle/tail selection requires the larger normalized source length"
                    )
                segments = self.extracted_text_selection.segments
                if any(
                    segment.end_char > self.extracted_text_source_chars
                    for segment in segments
                ) or any(
                    left.end_char > right.start_char
                    for left, right in zip(segments, segments[1:])
                ):
                    raise ValueError(
                        "head/middle/tail source ranges must be ordered, disjoint, and in bounds"
                    )
            elif not self.extraction_truncated:
                raise ValueError("legacy unknown selection must be marked truncated")
        elif any(
            value is not None
            for value in (
                self.extracted_text,
                self.extracted_text_sha256,
                self.extracted_text_source_chars,
                self.extracted_text_selection,
            )
        ):
            raise ValueError("non-text-ready source cannot expose extracted text")
        if self.kind == "image":
            if self.image_width is None or self.image_height is None:
                raise ValueError("image source requires measured dimensions")
            if self.analysis_status == "READY_MULTIMODAL":
                if self.semantic_analysis is None:
                    raise ValueError("READY_MULTIMODAL image requires semantic analysis evidence")
                if self.semantic_analysis.source_sha256 != self.sha256:
                    raise ValueError("semantic analysis source checksum does not match image")
            elif self.analysis_status != "NEEDS_MULTIMODAL_ANALYSIS":
                raise ValueError("image source has an invalid analysis state")
            elif self.semantic_analysis is not None:
                raise ValueError("unanalysed image cannot expose semantic analysis")
        elif self.image_width is not None or self.image_height is not None:
            raise ValueError("non-image source cannot expose image dimensions")
        elif self.semantic_analysis is not None:
            raise ValueError("non-image source cannot expose visual semantic analysis")
        audio_fields = (
            self.audio_rights_basis,
            self.audio_borrow_intent,
            self.duration_seconds,
            self.codec,
            self.sample_rate_hz,
            self.channels,
            self.deterministic_audio_analysis,
        )
        if self.kind == "audio":
            if self.creative_use != "sonic_reference" or self.fidelity != "open_interpretation":
                raise ValueError("audio source requires the reference-only creative contract")
            if self.analysis_status != "READY_AUDIO_PHYSICAL":
                raise ValueError("audio source requires READY_AUDIO_PHYSICAL evidence")
            if any(value is None for value in audio_fields):
                raise ValueError("audio source requires rights, intent, media facts, and analysis")
            if self.extracted_text is not None or self.semantic_analysis is not None:
                raise ValueError("audio source cannot expose text or visual semantic analysis")
        else:
            if self.creative_use == "sonic_reference":
                raise ValueError("sonic_reference use is reserved for reference audio")
            if any(value is not None for value in (*audio_fields, self.audio_avoid_intent, self.bitrate_bps)):
                raise ValueError("non-audio source cannot expose audio evidence")
        return self


class UpdateCreativeSourceRequest(StrictModel):
    expected_revision: int = Field(ge=1)
    creative_use: CreativeSourceUse
    fidelity: CreativeSourceFidelity
    user_note: str | None = Field(default=None, max_length=1200)
    active: bool = True


class AnalyzeCreativeSourceRequest(StrictModel):
    expected_revision: int = Field(ge=1)
    prompt: str | None = Field(default=None, min_length=1, max_length=4000)


WorkOrderConstraintCategory = Literal["fact", "delivery", "rights", "safety", "budget"]
WorkOrderStatementSource = Literal["user", "project_field", "source_asset", "system_policy"]
EvidenceConfidence = Literal["user_stated", "direct_observation", "model_observation"]
AcceptanceLayer = Literal["contract", "creative", "physical", "music", "user"]
AcceptanceEvidenceRequirement = Literal[
    "structured_direction",
    "provider_receipt",
    "physical_audio",
    "audio_review",
    "human_review",
]
TaskNodeKind = Literal["deterministic", "agent"]


class WorkOrderConstraint(StrictModel):
    id: str = Field(min_length=3, max_length=120)
    statement: str = Field(min_length=3, max_length=1200)
    category: WorkOrderConstraintCategory
    source: WorkOrderStatementSource
    rationale: str = Field(min_length=3, max_length=1200)


class WorkOrderPreference(StrictModel):
    id: str = Field(min_length=3, max_length=120)
    statement: str = Field(min_length=3, max_length=1200)
    source: WorkOrderStatementSource
    challengeable: bool = True


class WorkOrderEvidence(StrictModel):
    id: str = Field(min_length=3, max_length=240)
    source_kind: str = Field(min_length=1, max_length=120)
    provenance: str = Field(min_length=3, max_length=500)
    confidence: EvidenceConfidence
    observation: str = Field(min_length=1, max_length=1200)
    boundary: str = Field(min_length=3, max_length=1200)
    source_sha256: str | None = Field(default=None, min_length=64, max_length=64)


class WorkAcceptanceCriterion(StrictModel):
    id: str = Field(min_length=3, max_length=120)
    layer: AcceptanceLayer
    dimension: str = Field(min_length=2, max_length=120)
    requirement: str = Field(min_length=3, max_length=1200)
    hard_failure: bool = False
    evidence_required: AcceptanceEvidenceRequirement


class WorkAcceptanceRubric(StrictModel):
    version: Literal["work-rubric-v1"] = "work-rubric-v1"
    criteria: list[WorkAcceptanceCriterion] = Field(min_length=3, max_length=16)

    @field_validator("criteria")
    @classmethod
    def criterion_ids_are_unique(
        cls, value: list[WorkAcceptanceCriterion]
    ) -> list[WorkAcceptanceCriterion]:
        ids = [criterion.id for criterion in value]
        if len(ids) != len(set(ids)):
            raise ValueError("acceptance criterion ids must be unique")
        return value


class AgentRunBudgetPolicy(StrictModel):
    """Frozen v1 request budget retained byte-for-byte for historical hashes."""

    planned_agent_requests: int = Field(ge=0, le=16)
    structural_repair_allowance: Literal[0, 1]
    resume_request_allowance: int = Field(default=0, ge=0, le=4)
    max_agent_requests: int = Field(ge=0, le=21)
    max_total_tokens: int = Field(ge=0, le=500_000)
    music_generation_authorized: Literal[False] = False

    @model_validator(mode="after")
    def maximum_matches_plan_and_repair(self) -> "AgentRunBudgetPolicy":
        if self.max_agent_requests != (
            self.planned_agent_requests
            + self.structural_repair_allowance
            + self.resume_request_allowance
        ):
            raise ValueError(
                "max_agent_requests must equal planned, repair, and resume allowances"
            )
        return self


class AgentRunBudgetPolicyV2(StrictModel):
    """A bounded recovery policy for new Runs without rewriting v1 work orders."""

    version: Literal["agent-run-budget-v2"] = "agent-run-budget-v2"
    planned_agent_requests: int = Field(ge=0, le=16)
    # These are high-water circuit breakers, not creative product limits.
    # Recovery is admitted per stage and stops on repeated no-progress
    # evidence; the totals only prevent a damaged local process from looping
    # forever without producing new state.
    automatic_recovery_allowance: int = Field(default=1, ge=0, le=96)
    structural_repair_allowance: int = Field(default=1, ge=0, le=32)
    transient_retry_allowance: int = Field(default=1, ge=0, le=64)
    resume_request_allowance: int = Field(default=0, ge=0, le=64)
    max_agent_requests: int = Field(ge=0, le=128)
    max_total_tokens: int = Field(ge=0, le=2_000_000)
    music_generation_authorized: Literal[False] = False

    @model_validator(mode="after")
    def maximum_matches_bounded_recovery(self) -> "AgentRunBudgetPolicyV2":
        if self.structural_repair_allowance > self.automatic_recovery_allowance:
            raise ValueError(
                "structural_repair_allowance cannot exceed automatic recovery allowance"
            )
        if self.transient_retry_allowance > self.automatic_recovery_allowance:
            raise ValueError(
                "transient_retry_allowance cannot exceed automatic recovery allowance"
            )
        if self.max_agent_requests != (
            self.planned_agent_requests
            + self.automatic_recovery_allowance
            + self.resume_request_allowance
        ):
            raise ValueError(
                "max_agent_requests must equal planned, automatic recovery, and resume allowances"
            )
        return self


class WorkOrderProviderBoundary(StrictModel):
    text_engine: RunEngine
    text_model: str | None = Field(default=None, max_length=120)
    text_direction_authorized: bool
    music_generation_authorized: Literal[False] = False
    external_tools_authorized: Literal[False] = False
    boundary: str = Field(min_length=3, max_length=1200)


class CreativeWorkOrder(StrictModel):
    """Historical v1 work order. Its serialized shape is hash-bound and immutable."""

    version: Literal["creative-work-order-v1"] = "creative-work-order-v1"
    source_revision: int = Field(ge=1)
    intent_kernel: str = Field(min_length=3)
    hard_constraints: list[WorkOrderConstraint] = Field(min_length=2, max_length=24)
    soft_preferences: list[WorkOrderPreference] = Field(default_factory=list, max_length=24)
    challengeable_assumptions: list[str] = Field(default_factory=list, max_length=16)
    open_creative_variables: list[str] = Field(min_length=3, max_length=20)
    unresolved_questions: list[str] = Field(default_factory=list, max_length=16)
    evidence: list[WorkOrderEvidence] = Field(min_length=1, max_length=20)
    acceptance_rubric: WorkAcceptanceRubric
    provider_boundary: WorkOrderProviderBoundary
    budget_boundary: AgentRunBudgetPolicy
    created_at: datetime


class CreativeWorkOrderV2(StrictModel):
    """New work-order contract with an explicit bounded recovery budget."""

    version: Literal["creative-work-order-v2"] = "creative-work-order-v2"
    source_revision: int = Field(ge=1)
    intent_kernel: str = Field(min_length=3)
    hard_constraints: list[WorkOrderConstraint] = Field(min_length=2, max_length=24)
    soft_preferences: list[WorkOrderPreference] = Field(default_factory=list, max_length=24)
    challengeable_assumptions: list[str] = Field(default_factory=list, max_length=16)
    open_creative_variables: list[str] = Field(min_length=3, max_length=20)
    unresolved_questions: list[str] = Field(default_factory=list, max_length=16)
    evidence: list[WorkOrderEvidence] = Field(min_length=1, max_length=20)
    acceptance_rubric: WorkAcceptanceRubric
    provider_boundary: WorkOrderProviderBoundary
    budget_boundary: AgentRunBudgetPolicyV2
    created_at: datetime


class CreativeContract(StrictModel):
    """The single context object shared by planning, compilation, and review.

    The historical work order remains immutable for compatibility and billing
    evidence. This smaller contract is the user-intent handoff that downstream
    stages can consume without rebuilding their own partial context.
    """

    version: Literal["creative-contract-v1"] = "creative-contract-v1"
    source_revision: int = Field(ge=1)
    intent_kernel: str = Field(min_length=3)
    active_source_ids: list[str] = Field(default_factory=list, max_length=12)
    hard_constraints: list[str] = Field(min_length=1, max_length=24)
    soft_preferences: list[str] = Field(default_factory=list, max_length=24)
    open_variables: list[str] = Field(min_length=1, max_length=24)
    unresolved_questions: list[str] = Field(default_factory=list, max_length=16)
    quality_targets: list[str] = Field(min_length=1, max_length=16)
    evidence_refs: list[str] = Field(default_factory=list, max_length=24)
    provider_boundary: str = Field(min_length=3, max_length=1200)


class DirectionRunPreflight(StrictModel):
    version: Literal["direction-run-preflight-v1"] = "direction-run-preflight-v1"
    preflight_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    project_id: str
    source_revision: int = Field(ge=1)
    run_purpose: RunPurpose = "direction"
    parent_run_id: str | None = None
    active_source_ids: list[str] = Field(default_factory=list, max_length=12)
    engine: RunEngine
    engine_version: str
    model: str | None = Field(default=None, max_length=120)
    runtime_status: str = Field(min_length=2, max_length=120)
    execution_available: bool
    task_graph: list[TaskGraphNode] = Field(max_length=16)
    planned_stages: list[str] = Field(max_length=16)
    work_order: CreativeWorkOrder | CreativeWorkOrderV2
    work_order_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    budget_policy: AgentRunBudgetPolicy | AgentRunBudgetPolicyV2
    compiled_at: datetime
    expires_at: datetime
    effect_boundary: str = Field(min_length=3, max_length=1200)


class TaskGraphNode(StrictModel):
    key: str = Field(min_length=2, max_length=120)
    label: str = Field(min_length=2, max_length=120)
    kind: TaskNodeKind
    selected: bool
    consumes_agent_request: bool
    reason: str = Field(min_length=3, max_length=1200)
    skip_reason: str | None = Field(default=None, min_length=3, max_length=1200)
    depends_on: list[str] = Field(default_factory=list, max_length=8)

    @model_validator(mode="after")
    def selection_and_request_kind_are_consistent(self) -> "TaskGraphNode":
        if self.consumes_agent_request and self.kind != "agent":
            raise ValueError("only agent nodes can consume an agent request")
        if self.selected == (self.skip_reason is not None):
            raise ValueError("selected nodes must omit skip_reason; skipped nodes must explain it")
        return self


class CreativeBrief(StrictModel):
    theme: str
    narrative: str
    emotional_thesis: str
    keywords: list[str]
    non_negotiables: list[str]
    open_questions: list[str]
    creative_freedoms: list[str] = Field(default_factory=list)
    assumptions_to_challenge: list[str] = Field(default_factory=list)


class CreativeStance(StrictModel):
    """Keep attributed source evidence separate from the Agent's invention.

    A direction may deliberately invent a narrative or counter-reading, but it
    must never present that invention as a fact observed in an uploaded image
    or other open creative material.
    """

    mode: Literal[
        "source_faithful",
        "atmosphere_first",
        "counter_narrative",
        "user_directed",
    ]
    observed_evidence: list[str] = Field(min_length=1, max_length=12)
    agent_proposal: str = Field(min_length=3, max_length=1600)
    must_preserve: list[str] = Field(min_length=1, max_length=12)
    must_avoid: list[str] = Field(min_length=1, max_length=12)
    assumptions: list[str] = Field(default_factory=list, max_length=12)


class EmotionProfile(StrictModel):
    valence: float = Field(ge=0, le=1)
    energy: float = Field(ge=0, le=1)
    tension: float = Field(ge=0, le=1)
    space: float = Field(ge=0, le=1)
    warmth: float = Field(ge=0, le=1)
    dominant: list[str]
    central_conflict: str
    rationale: list[str]


class MusicDNA(StrictModel):
    genre: str
    # BPM is a creative description here. Provider/model limits belong to the
    # selected adapter, not to the model-neutral direction schema.
    bpm: int = Field(gt=0)
    key_mode: str
    meter: str
    texture: list[str]
    instrumentation: list[str]
    dynamic_arc: str
    mix_perspective: str


class MusicDirectionDecision(StrictModel):
    emotion_profile: EmotionProfile
    music_dna: MusicDNA


class UnderstandingAndDirection(StrictModel):
    """One coherent interpretation pass instead of two failure-prone handoffs."""

    creative_brief: CreativeBrief
    creative_stance: CreativeStance
    music_direction: MusicDirectionDecision


class ArrangementSection(StrictModel):
    name: str
    start_seconds: int = Field(ge=0)
    end_seconds: int = Field(gt=0)
    narrative_function: str
    energy: float = Field(ge=0, le=1)
    sound_actions: list[str]

    @model_validator(mode="after")
    def ends_after_start(self) -> "ArrangementSection":
        if self.end_seconds <= self.start_seconds:
            raise ValueError("end_seconds must be greater than start_seconds")
        return self


class ArrangementPlan(StrictModel):
    sections: list[ArrangementSection] = Field(min_length=1)


class GenerationDurationPlan(StrictModel):
    """Provider-neutral creative timing target.

    The optional provider fields are retained only so historical persisted
    plans remain readable. New plans leave them unset; provider feasibility,
    bounds and auto-duration behavior are compiled by the selected adapter.
    """

    planning_scope: Literal["provider_neutral"] = "provider_neutral"
    provider: str | None = None
    model_id: str | None = None
    project_target_seconds: int = Field(ge=1)
    arrangement_seconds: int = Field(ge=0)
    recommended_seconds: int = Field(ge=1)
    preview_seconds: int = Field(ge=1)
    minimum_seconds: int | None = Field(default=None, ge=1)
    maximum_seconds: int | None = Field(default=None, ge=1)
    section_count: int = Field(ge=0)
    fits_single_generation: bool | None = None
    provider_auto_duration_supported: bool | None = None
    rationale: list[str] = Field(min_length=1, max_length=8)

    @model_validator(mode="after")
    def legacy_provider_bounds_are_coherent(self) -> "GenerationDurationPlan":
        if (self.minimum_seconds is None) != (self.maximum_seconds is None):
            raise ValueError("legacy provider bounds must be both present or both absent")
        if (
            self.minimum_seconds is not None
            and self.maximum_seconds is not None
            and self.minimum_seconds > self.maximum_seconds
        ):
            raise ValueError("legacy minimum_seconds cannot exceed maximum_seconds")
        return self


LyricSectionRole = Literal[
    "verse",
    "pre_chorus",
    "chorus",
    "bridge",
    "intro",
    "interlude",
    "solo",
    "outro",
    "instrumental",
    "other",
]
LyricSectionType = Literal["vocal", "instrumental"]


class LyricSection(StrictModel):
    name: str
    role: LyricSectionRole = "other"
    section_type: LyricSectionType = "vocal"
    purpose: str
    lyrics: list[str] = Field(default_factory=list, max_length=100)
    vocal_delivery: str

    @model_validator(mode="before")
    @classmethod
    def infer_legacy_role(cls, value: Any) -> Any:
        if not isinstance(value, dict) or value.get("role"):
            return value
        normalized = str(value.get("name", "")).strip().lower().replace("-", " ")
        inferred = "other"
        if "pre chorus" in normalized or "预副歌" in normalized:
            inferred = "pre_chorus"
        elif "chorus" in normalized or "副歌" in normalized:
            inferred = "chorus"
        elif "verse" in normalized or "主歌" in normalized:
            inferred = "verse"
        elif "bridge" in normalized or "桥段" in normalized:
            inferred = "bridge"
        elif "intro" in normalized or "前奏" in normalized:
            inferred = "intro"
        elif "interlude" in normalized or "间奏" in normalized:
            inferred = "interlude"
        elif "solo" in normalized or "独奏" in normalized:
            inferred = "solo"
        elif "outro" in normalized or "尾奏" in normalized:
            inferred = "outro"
        elif normalized in {"inst", "instrumental", "器乐"}:
            inferred = "instrumental"
        return {**value, "role": inferred}

    @model_validator(mode="after")
    def lyrics_match_section_type(self) -> "LyricSection":
        sung_lines = [line.strip() for line in self.lyrics if line.strip()]
        if self.section_type == "vocal" and not sung_lines:
            raise ValueError("vocal lyric sections require at least one non-empty lyric line")
        if self.section_type == "instrumental" and sung_lines:
            raise ValueError("instrumental sections cannot contain sung lyric lines")
        return self


LyricExpressionMode = Literal["poetic", "conversational", "direct", "narrative", "hybrid"]


class LyricExpressionStrategy(StrictModel):
    """Auditable diction decision made before lyrics are drafted."""

    mode: LyricExpressionMode
    directness: float = Field(ge=0, le=1)
    imagery_density: float = Field(ge=0, le=1)
    colloquiality: float = Field(ge=0, le=1)
    rhyme_priority: float = Field(ge=0, le=1)
    rationale: list[str] = Field(min_length=1, max_length=8)
    hook_strategy: str = Field(min_length=1, max_length=500)


class SongPlan(StrictModel):
    working_title: str
    language: str
    lyrics_origin: Literal["user_provided", "agent_original", "mixed"]
    perspective: str
    core_hook: str
    structure: list[str] = Field(min_length=1, max_length=30)
    sections: list[LyricSection] = Field(min_length=1, max_length=30)
    melodic_strategy: str
    lyrical_arc: str
    writing_notes: list[str]
    avoid: list[str]
    # Optional at the persistence boundary so runs saved before this field was
    # introduced remain readable. New vocal runs are required to populate it
    # by the quality gate.
    lyric_expression_strategy: LyricExpressionStrategy | None = None


class LyricTranslationDraftLine(StrictModel):
    """One provider-returned translation line keyed to a frozen lyric position."""

    id: str = Field(pattern=r"^s\d{2}l\d{3}$")
    zh: str = Field(min_length=1, max_length=1000)


class LyricTranslationDraft(StrictModel):
    """The only shape a text model may return for a display translation."""

    lines: list[LyricTranslationDraftLine] = Field(min_length=1, max_length=300)


class LyricTranslationLine(StrictModel):
    id: str = Field(pattern=r"^s\d{2}l\d{3}$")
    section_index: int = Field(ge=0, le=29)
    line_index: int = Field(ge=0, le=99)
    section_name: str = Field(min_length=1, max_length=240)
    section_role: LyricSectionRole
    source_text: str = Field(min_length=1, max_length=2000)
    source_line_sha256: str = Field(min_length=64, max_length=64)
    translated_text: str = Field(min_length=1, max_length=1000)

    @model_validator(mode="after")
    def source_hash_matches_text(self) -> "LyricTranslationLine":
        expected = hashlib.sha256(self.source_text.encode("utf-8")).hexdigest()
        if self.source_line_sha256 != expected:
            raise ValueError("source_line_sha256 does not match source_text")
        expected_id = f"s{self.section_index:02d}l{self.line_index:03d}"
        if self.id != expected_id:
            raise ValueError("translation line id does not match its position")
        return self


class LyricTranslationArtifact(StrictModel):
    """Display-only Chinese translation bound to one immutable English lyric plan.

    This artifact is deliberately project-level.  Music-generation contracts do
    not reference it, so it can never become sung text by field projection.
    """

    id: str
    version: Literal["lyric-translation-v1"] = "lyric-translation-v1"
    project_id: str
    run_id: str
    song_plan_sha256: str = Field(min_length=64, max_length=64)
    lyrics_source_sha256: str = Field(min_length=64, max_length=64)
    source_language: Literal["en"] = "en"
    target_language: Literal["zh-CN"] = "zh-CN"
    lines: list[LyricTranslationLine] = Field(min_length=1, max_length=300)
    provider: Literal["minimax_m3", "deepseek"]
    model: str = Field(min_length=1, max_length=240)
    prompt_version: Literal["lyrics-zh-display-translation-v1"] = (
        "lyrics-zh-display-translation-v1"
    )
    request_sha256: str = Field(min_length=64, max_length=64)
    response_sha256: str = Field(min_length=64, max_length=64)
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    attempt_count: int = Field(default=1, ge=0, le=2)
    fallback_from_provider: Literal["minimax_m3"] | None = None
    created_at: datetime
    reused_from_translation_id: str | None = None
    display_only: Literal[True] = True
    eligible_for_music_generation: Literal[False] = False
    evidence_boundary: str = Field(min_length=1, max_length=1200)

    @model_validator(mode="after")
    def translation_lineage_is_coherent(self) -> "LyricTranslationArtifact":
        positions = [
            (line.section_index, line.line_index)
            for line in self.lines
        ]
        if positions != sorted(positions):
            raise ValueError("translation lines must follow the frozen lyric order")
        expected_ids = [
            f"s{line.section_index:02d}l{line.line_index:03d}"
            for line in self.lines
        ]
        actual_ids = [line.id for line in self.lines]
        if actual_ids != expected_ids or len(set(actual_ids)) != len(actual_ids):
            raise ValueError("translation lines must have unique ordered positional ids")
        canonical_lines = [
            {
                "id": line.id,
                "section_index": line.section_index,
                "line_index": line.line_index,
                "section_name": line.section_name,
                "section_role": line.section_role,
                "source_text": line.source_text,
                "source_line_sha256": line.source_line_sha256,
            }
            for line in self.lines
        ]
        canonical = json.dumps(
            canonical_lines,
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        expected_source_sha = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        if self.lyrics_source_sha256 != expected_source_sha:
            raise ValueError("lyrics_source_sha256 does not match translation source lines")
        if self.reused_from_translation_id is not None and self.attempt_count != 0:
            raise ValueError("reused translations cannot claim a new provider attempt")
        return self


class VocalDesign(StrictModel):
    voice_role: str
    character: str
    vocal_range: str
    delivery: str
    harmony_strategy: str
    processing: list[str]
    pronunciation_notes: list[str]
    avoid: list[str]


class SoundPlan(StrictModel):
    foreground: list[str]
    midground: list[str]
    background: list[str]
    spatial_strategy: str
    dynamic_strategy: str
    mix_notes: list[str]
    avoid: list[str]


class GenerationPackage(StrictModel):
    adapter_mode: Literal["manual_only"] = "manual_only"
    generation_status: GenerationStatus = "NOT_CONNECTED"
    vocal_status: VocalDecision
    prompt_zh: str
    prompt_en: str
    negative_guidance: list[str]
    structural_notes: list[str]
    lyric_direction: str | None = None
    lyric_content: str | None = None
    provenance_note: str


CreativeSkillPackId = Literal["lyric_reality_v1", "hook_dynamic_v1"]


class CreativeSkillPackDirective(StrictModel):
    """A bounded, versioned creative capability contract.

    It is not a new persona or a claim that audio was evaluated.  The directive
    freezes why a pack was activated and what the text-plan/provider projection
    must make visible.
    """

    id: CreativeSkillPackId
    version: str = Field(min_length=3, max_length=80)
    title: str = Field(min_length=3, max_length=120)
    trigger_reason: str = Field(min_length=3, max_length=1200)
    source_refs: list[str] = Field(min_length=1, max_length=12)
    prompt_contract: list[str] = Field(min_length=1, max_length=8)
    required_output_paths: list[str] = Field(min_length=1, max_length=8)
    provider_requirement_id: str = Field(min_length=3, max_length=160)
    provider_statement: str = Field(min_length=3, max_length=1600)
    criticality: Literal["MUST", "SHOULD"] = "MUST"
    approximation_allowed: bool = False


class LyricRealityEvidence(StrictModel):
    version: Literal["lyric-reality-v1"] = "lyric-reality-v1"
    factual_anchors: list[str] = Field(min_length=1, max_length=8)
    scene_anchors: list[str] = Field(min_length=1, max_length=8)
    avoid_abstractions: list[str] = Field(min_length=1, max_length=8)
    hook_grounding: str = Field(min_length=3, max_length=800)
    evidence_boundary: Literal["USER_SOURCE_AND_AGENT_PROPOSAL"] = (
        "USER_SOURCE_AND_AGENT_PROPOSAL"
    )


class HookDynamicEvidence(StrictModel):
    version: Literal["hook-dynamic-v1"] = "hook-dynamic-v1"
    hook_entry_section: str = Field(min_length=1, max_length=240)
    hook_return_section: str = Field(min_length=1, max_length=240)
    contrast_section: str = Field(min_length=1, max_length=240)
    contrast_mechanism: str = Field(min_length=3, max_length=1000)
    release_mechanism: str = Field(min_length=3, max_length=1000)
    evidence_boundary: Literal["TEXT_PLAN_MECHANICS_ONLY"] = "TEXT_PLAN_MECHANICS_ONLY"


class MusicCompilation(StrictModel):
    """One model-neutral music package assembled in a single shared context."""

    song_plan: SongPlan | None = None
    arrangement: ArrangementPlan
    vocal_design: VocalDesign | None = None
    sound_plan: SoundPlan
    generation_package: GenerationPackage
    lyric_reality: LyricRealityEvidence | None = None
    hook_dynamic: HookDynamicEvidence | None = None


class Critique(StrictModel):
    """Advisory text review, not a calibrated measurement of music quality."""

    overall_score: int = Field(ge=0, le=100)
    dimensions: dict[str, int]
    strengths: list[str]
    risks: list[str]
    next_actions: list[str]
    human_review_questions: list[str]
    score_basis: Literal["UNCALIBRATED_TEXT_SELF_REVIEW"] = (
        "UNCALIBRATED_TEXT_SELF_REVIEW"
    )
    score_comparability: Literal["NOT_COMPARABLE_ACROSS_RUNS"] = (
        "NOT_COMPARABLE_ACROSS_RUNS"
    )
    audio_evidence_status: Literal["NOT_LISTENED"] = "NOT_LISTENED"

    @field_validator("dimensions")
    @classmethod
    def dimension_scores_are_bounded(cls, value: dict[str, int]) -> dict[str, int]:
        if any(score < 0 or score > 100 for score in value.values()):
            raise ValueError("critique dimension scores must be between 0 and 100")
        return value


class CriticRevisionBasis(StrictModel):
    parent_overall_score: int = Field(ge=0, le=100)
    strengths_to_preserve: list[str]
    risks_to_resolve: list[str]
    next_actions_to_apply: list[str]
    user_instruction: str | None = None


class UserRevisionBasis(StrictModel):
    """Frozen user instruction and optional exact lyric replacement for one child Run."""

    scope: UserRevisionScope
    instruction: str = Field(min_length=3, max_length=5_000)
    section_names: list[str] = Field(default_factory=list, max_length=12)
    replacement_lyrics: str | None = Field(default=None, min_length=3, max_length=30_000)
    lyrics_edit_template: str | None = Field(default=None, min_length=3, max_length=30_000)
    selection_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")

    @field_validator("lyrics_edit_template")
    @classmethod
    def normalized_lyrics_edit_template(cls, value: str | None) -> str | None:
        if value is None:
            return None
        normalized = value.strip()
        if len(normalized) < 3:
            raise ValueError("lyrics_edit_template must contain at least 3 non-space characters")
        lyric_edit_directives(normalized)
        return normalized

    @model_validator(mode="after")
    def basis_is_internally_consistent(self) -> "UserRevisionBasis":
        if self.scope == "arrangement" and not self.section_names:
            raise ValueError("arrangement refinement requires at least one section name")
        if self.scope != "arrangement" and self.section_names:
            raise ValueError("section_names are only valid for arrangement refinement")
        if self.scope != "lyrics" and self.replacement_lyrics is not None:
            raise ValueError("replacement_lyrics are only valid for lyrics refinement")
        if self.scope != "lyrics" and self.lyrics_edit_template is not None:
            raise ValueError("lyrics_edit_template is only valid for lyrics refinement")
        if self.replacement_lyrics is not None and self.lyrics_edit_template is not None:
            raise ValueError("replacement_lyrics and lyrics_edit_template are mutually exclusive")
        payload = {
            "scope": self.scope,
            "instruction": self.instruction,
            "section_names": self.section_names,
            "replacement_lyrics": self.replacement_lyrics,
        }
        # Historical user revisions were hashed before local edit templates
        # existed.  Keep their selection hashes valid when the optional field
        # is absent; new templates are included in the frozen hash.
        if self.lyrics_edit_template is not None:
            payload["lyrics_edit_template"] = self.lyrics_edit_template
        encoded = json.dumps(
            payload,
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        if self.selection_sha256 != hashlib.sha256(encoded).hexdigest():
            raise ValueError("user revision selection_sha256 does not match frozen input")
        return self


class UserRevisionEffect(StrictModel):
    """Deterministic, user-visible evidence that a text-plan edit took effect.

    This is intentionally a comparison of the two text plans, not a claim that
    the eventual audio has improved.  It lets the product distinguish a real
    revision from a new version that only restates the previous direction.
    """

    version: Literal["user-revision-effect-v1"] = "user-revision-effect-v1"
    scope: UserRevisionScope
    selection_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    changed_fields: list[str] = Field(min_length=1, max_length=12)
    protected_items: list[str] = Field(default_factory=list, max_length=8)
    summary: str = Field(min_length=3, max_length=800)
    evidence_boundary: Literal["TEXT_PLAN_DIFF_ONLY"] = "TEXT_PLAN_DIFF_ONLY"


class FeedbackInterpretationItem(StrictModel):
    """One transparent reading of a user revision instruction.

    ``source`` distinguishes an exact user phrase from a deterministic scope
    inference. It is never an audio diagnosis or a model judgement.
    """

    text: str = Field(min_length=1, max_length=1200)
    source: Literal["user_explicit", "deterministic_inference"]
    target_surface: UserRevisionTargetSurface | None = None


class FeedbackInterpretation(StrictModel):
    """Frozen, provider-free interpretation of one user-owned text revision."""

    version: Literal["feedback-interpretation-v1"] = "feedback-interpretation-v1"
    selection_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    scope: UserRevisionScope
    original_feedback: str = Field(min_length=3, max_length=5_000)
    source: Literal["user_plan_revision_instruction"] = "user_plan_revision_instruction"
    parser: Literal["deterministic-feedback-parser-v1"] = (
        "deterministic-feedback-parser-v1"
    )
    keep: list[FeedbackInterpretationItem] = Field(default_factory=list, max_length=12)
    change_targets: list[FeedbackInterpretationItem] = Field(min_length=1, max_length=12)
    non_goals: list[FeedbackInterpretationItem] = Field(
        default_factory=list, max_length=12
    )
    uncertain: list[FeedbackInterpretationItem] = Field(
        default_factory=list, max_length=12
    )
    evidence_boundary: Literal["USER_TEXT_INTERPRETATION_ONLY"] = (
        "USER_TEXT_INTERPRETATION_ONLY"
    )
    audio_evidence_status: Literal["NOT_LISTENED"] = "NOT_LISTENED"

    @model_validator(mode="after")
    def change_targets_have_a_surface(self) -> "FeedbackInterpretation":
        if any(item.target_surface is None for item in self.change_targets):
            raise ValueError("feedback change targets require a target surface")
        return self


class ChangeManifestDelta(StrictModel):
    """One bounded text-plan delta associated with a requested target surface."""

    target_surface: UserRevisionTargetSurface
    requested_text: str = Field(min_length=1, max_length=1200)
    changed_fields: list[str] = Field(min_length=1, max_length=12)
    before_excerpt: str = Field(min_length=1, max_length=800)
    after_excerpt: str = Field(min_length=1, max_length=800)
    before_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    after_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class ChangeManifestUnresolved(StrictModel):
    target_surface: UserRevisionTargetSurface | None = None
    requested_text: str = Field(min_length=1, max_length=1200)
    reason: str = Field(min_length=3, max_length=1200)


class ChangeManifest(StrictModel):
    """Auditable plan delta, deliberately separate from a claim about audio quality."""

    version: Literal["change-manifest-v1"] = "change-manifest-v1"
    selection_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    scope: UserRevisionScope
    requested: list[FeedbackInterpretationItem] = Field(min_length=1, max_length=12)
    applied: list[ChangeManifestDelta] = Field(min_length=1, max_length=12)
    preserved: list[FeedbackInterpretationItem] = Field(default_factory=list, max_length=16)
    unresolved: list[ChangeManifestUnresolved] = Field(default_factory=list, max_length=16)
    summary: str = Field(min_length=3, max_length=1200)
    evidence_boundary: Literal["TEXT_PLAN_DELTA_ONLY"] = "TEXT_PLAN_DELTA_ONLY"
    audio_evidence_status: Literal["NOT_LISTENED"] = "NOT_LISTENED"

    @model_validator(mode="after")
    def applied_changes_match_requested_surfaces(self) -> "ChangeManifest":
        requested_surfaces = {
            item.target_surface
            for item in self.requested
            if item.target_surface is not None
        }
        if any(delta.target_surface not in requested_surfaces for delta in self.applied):
            raise ValueError("change manifest cannot apply an unrequested target surface")
        return self


class RevisionSuggestionDisposition(StrictModel):
    suggestion: str = Field(min_length=1, max_length=1000)
    source: Literal["risk", "next_action", "user_instruction"]
    status: Literal["addressed", "deferred", "rejected"]
    rationale: str = Field(min_length=3, max_length=1200)
    text_evidence: list[str] = Field(default_factory=list, max_length=8)


class RevisionAssessment(StrictModel):
    evidence_boundary: Literal["TEXT_DIRECTION_ONLY"] = "TEXT_DIRECTION_ONLY"
    dispositions: list[RevisionSuggestionDisposition] = Field(min_length=1, max_length=40)
    unresolved_items: list[str] = Field(default_factory=list, max_length=40)
    summary: str = Field(min_length=3, max_length=1200)


class DirectionOutputs(StrictModel):
    creative_brief: CreativeBrief | None = None
    # Optional for persisted historical runs that predate CreativeStance.
    creative_stance: CreativeStance | None = None
    emotion_profile: EmotionProfile | None = None
    music_dna: MusicDNA | None = None
    song_plan: SongPlan | None = None
    arrangement: list[ArrangementSection] = Field(default_factory=list)
    vocal_design: VocalDesign | None = None
    sound_plan: SoundPlan | None = None
    generation_package: GenerationPackage | None = None
    lyric_reality: LyricRealityEvidence | None = None
    hook_dynamic: HookDynamicEvidence | None = None
    duration_plan: GenerationDurationPlan | None = None
    critique: Critique | None = None
    revision_assessment: RevisionAssessment | None = None


class AgentTraceStep(StrictModel):
    sequence: int = Field(ge=1)
    name: str
    stage_key: str | None = None
    engine: str
    engine_version: str
    status: StepStatus
    input_summary: str
    output_summary: str
    started_at: datetime
    completed_at: datetime | None = None


class RunUsage(StrictModel):
    requests: int = Field(default=0, ge=0)
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)
    latency_ms: int = Field(default=0, ge=0)
    estimated_cost_usd: float | None = Field(default=None, ge=0)


class StageBudgetForecast(StrictModel):
    """Conservative, versioned admission decision made before one provider request."""

    version: Literal["stage-budget-forecast-v1"] = "stage-budget-forecast-v1"
    estimator_version: str = Field(min_length=3, max_length=120)
    stage_key: str = Field(min_length=2, max_length=120)
    estimated_input_tokens: int = Field(ge=0)
    reserved_output_tokens: int = Field(ge=0)
    required_tail_input_tokens: int = Field(ge=0)
    required_tail_output_tokens: int = Field(ge=0)
    required_tail_requests: int = Field(ge=0, le=16)
    committed_tokens_before: int = Field(ge=0)
    committed_requests_before: int = Field(ge=0)
    token_budget_limit: int = Field(ge=0)
    request_budget_limit: int = Field(ge=0)
    remaining_tokens_before: int = Field(ge=0)
    remaining_requests_before: int = Field(ge=0)
    total_required_tokens: int = Field(ge=0)
    total_required_requests: int = Field(ge=1)
    feasible: bool
    reason_code: BudgetForecastReason

    @model_validator(mode="after")
    def totals_and_reason_are_consistent(self) -> "StageBudgetForecast":
        expected_tokens = (
            self.estimated_input_tokens
            + self.reserved_output_tokens
            + self.required_tail_input_tokens
            + self.required_tail_output_tokens
        )
        if self.total_required_tokens != expected_tokens:
            raise ValueError("total_required_tokens does not match the forecast parts")
        if self.total_required_requests != 1 + self.required_tail_requests:
            raise ValueError("total_required_requests does not match the tail request count")
        if self.remaining_tokens_before != max(
            0, self.token_budget_limit - self.committed_tokens_before
        ):
            raise ValueError("remaining_tokens_before does not match committed tokens")
        if self.remaining_requests_before != max(
            0, self.request_budget_limit - self.committed_requests_before
        ):
            raise ValueError("remaining_requests_before does not match committed requests")
        if self.feasible != (self.reason_code == "READY"):
            raise ValueError("feasible forecasts must use READY and blocked forecasts must not")
        return self

    @property
    def current_request_reservation(self) -> int:
        return self.estimated_input_tokens + self.reserved_output_tokens


class StageFailureCapsule(StrictModel):
    """Bounded persisted evidence needed to recover without blind resampling."""

    version: Literal["stage-failure-capsule-v1"] = "stage-failure-capsule-v1"
    failure_class: AttemptFailureClass
    error_code: str = Field(min_length=3, max_length=120)
    safe_summary: str = Field(min_length=1, max_length=500)
    response_sha256: str | None = Field(default=None, min_length=64, max_length=64)
    response_excerpt: str | None = Field(default=None, max_length=24_000)
    response_excerpt_truncated: bool = False
    validation_issue_codes: list[str] = Field(default_factory=list, max_length=16)
    required_correction: str | None = Field(default=None, max_length=2000)
    failure_fingerprint_sha256: str = Field(min_length=64, max_length=64)
    recovery_strategy: str = Field(
        default="STOP_AND_REVIEW",
        min_length=3,
        max_length=120,
    )
    next_action: str = Field(
        default="保留失败证据，检查原因后再决定是否继续",
        min_length=3,
        max_length=500,
    )

    @model_validator(mode="after")
    def truncation_requires_an_excerpt(self) -> "StageFailureCapsule":
        if self.response_excerpt_truncated and self.response_excerpt is None:
            raise ValueError("a truncated failure response must retain an excerpt")
        return self


class StageAttempt(StrictModel):
    id: str
    run_id: str
    stage_key: str
    ordinal: int = Field(ge=1)
    status: StageAttemptStatus
    started_at: datetime
    response_received_at: datetime | None = None
    completed_at: datetime | None = None
    provider: str
    model: str | None = None
    attempt_kind: AttemptKind = "LEGACY"
    initiated_by: AttemptInitiator = "LEGACY"
    predecessor_attempt_id: str | None = None
    request_sha256: str | None = Field(default=None, min_length=64, max_length=64)
    request_prompt_sha256: str | None = Field(default=None, min_length=64, max_length=64)
    request_character_count: int | None = Field(default=None, ge=0)
    budget_forecast: StageBudgetForecast | None = None
    budget_charge_requests: int = Field(default=0, ge=0)
    budget_charge_tokens: int = Field(default=0, ge=0)
    budget_charge_basis: BudgetChargeBasis = "LEGACY"
    backoff_ms: int | None = Field(default=None, ge=0, le=60_000)
    recovery_contract_sha256: str | None = Field(default=None, min_length=64, max_length=64)
    provider_request_id: str | None = Field(default=None, max_length=240)
    finish_reason: str | None = Field(default=None, max_length=120)
    response_character_count: int | None = Field(default=None, ge=0)
    response_sha256: str | None = Field(default=None, min_length=64, max_length=64)
    usage: RunUsage = Field(default_factory=RunUsage)
    usage_completeness: UsageCompleteness = "PROVIDER_OMITTED"
    error_code: str | None = Field(default=None, max_length=120)
    error_class: str | None = Field(default=None, max_length=240)
    retryable: bool = False
    safe_message: str | None = Field(default=None, max_length=500)
    repair_of_attempt_id: str | None = None
    failure_capsule: StageFailureCapsule | None = None

    @model_validator(mode="after")
    def receipt_failure_and_budget_evidence_are_consistent(self) -> "StageAttempt":
        if (
            self.failure_capsule is not None
            and self.response_sha256 is not None
            and self.failure_capsule.response_sha256 != self.response_sha256
        ):
            raise ValueError("failure capsule response hash must match the attempt receipt")
        if self.status == "SUCCEEDED" and self.failure_capsule is not None:
            raise ValueError("a successful attempt cannot retain a failure capsule")
        if self.budget_charge_basis == "OBSERVED" and self.usage_completeness != "COMPLETE":
            raise ValueError("observed budget charges require complete provider usage")
        if self.budget_charge_basis == "RESERVED" and self.budget_forecast is None:
            raise ValueError("reserved budget charges require a submission forecast")
        return self


class RunError(StrictModel):
    code: str
    stage: str
    message: str
    retryable: bool = False
    budget_forecast: StageBudgetForecast | None = None


class RunQualityReview(StrictModel):
    """Read-only deterministic evidence for a persisted quality-guard conflict."""

    version: Literal["run-quality-review-v1"] = "run-quality-review-v1"
    project_id: str
    run_id: str
    scope: Literal["lyrics", "general"]
    issue_codes: list[str]
    user_lyric_line_count: int = Field(ge=0)
    song_plan_lyric_line_count: int = Field(ge=0)
    generation_package_lyric_line_count: int = Field(ge=0)
    missing_user_lyric_lines: list[str]
    additional_song_plan_lyric_lines: list[str]
    song_plan_lyrics_origin: Literal["user_provided", "agent_original", "mixed"] | None
    expected_origin: Literal["user_provided", "agent_original", "mixed"]
    package_matches_user_lyrics: bool
    package_matches_song_plan: bool
    summary: str = Field(min_length=3, max_length=2000)
    recommended_instruction: str = Field(min_length=3, max_length=2000)
    credential_reads: Literal[0] = 0
    repository_writes: Literal[0] = 0
    external_requests: Literal[0] = 0


class RunRecovery(StrictModel):
    """Single read-only recovery contract for every persisted Run state."""

    version: Literal["run-recovery-v1"] = "run-recovery-v1"
    project_id: str
    run_id: str
    status: RunStatus
    category: RunRecoveryCategory
    primary_action: RunRecoveryAction
    can_resume: bool
    can_create_corrective_revision: bool
    active_child_run_id: str | None = None
    summary: str = Field(min_length=3, max_length=2000)
    effect_boundary: str = Field(min_length=3, max_length=1200)
    quality_review: RunQualityReview | None = None
    credential_reads: Literal[0] = 0
    repository_writes: Literal[0] = 0
    external_requests: Literal[0] = 0


class DirectionRun(StrictModel):
    id: str
    project_id: str
    source_revision: int = Field(ge=1)
    engine: RunEngine
    engine_version: str
    workflow_version: str = "music-workflow-v3"
    run_purpose: RunPurpose = "direction"
    parent_run_id: str | None = None
    revision_number: int = Field(default=1, ge=1)
    revision_reason: str | None = None
    revision_instruction: str | None = None
    revision_context_sha256: str | None = Field(default=None, min_length=64, max_length=64)
    revision_basis: CriticRevisionBasis | TakeFeedbackJointRevisionBasis | UserRevisionBasis | None = None
    user_revision_effect: UserRevisionEffect | None = None
    # Optional and append-only: historical Runs remain readable without
    # fabricating a feedback interpretation or a revision outcome.
    feedback_interpretation: FeedbackInterpretation | None = None
    change_manifest: ChangeManifest | None = None
    creative_skill_packs: list[CreativeSkillPackDirective] = Field(
        default_factory=list, max_length=4
    )
    revision_dispositions: list[RevisionSuggestionDisposition] = Field(default_factory=list)
    revision_unresolved_items: list[str] = Field(default_factory=list)
    search_round_id: str | None = None
    search_role: SearchRole | None = None
    search_instruction: str | None = Field(default=None, max_length=4000)
    model: str | None = None
    status: RunStatus
    current_stage: str | None = None
    planned_stages: list[str] = Field(default_factory=list)
    task_graph: list[TaskGraphNode] = Field(default_factory=list, max_length=16)
    work_order: CreativeWorkOrder | CreativeWorkOrderV2 | None = None
    work_order_sha256: str | None = Field(default=None, min_length=64, max_length=64)
    creative_contract: CreativeContract | None = None
    creative_contract_sha256: str | None = Field(default=None, min_length=64, max_length=64)
    budget_policy: AgentRunBudgetPolicy | AgentRunBudgetPolicyV2 | None = None
    source_snapshot: CreateProjectRequest | None = None
    source_asset_snapshot: list[CreativeSourceAsset] = Field(default_factory=list, max_length=12)
    outputs: DirectionOutputs = Field(default_factory=DirectionOutputs)
    trace: list[AgentTraceStep] = Field(default_factory=list)
    stage_attempts: list[StageAttempt] = Field(default_factory=list)
    legacy_usage: RunUsage = Field(default_factory=RunUsage)
    usage: RunUsage = Field(default_factory=RunUsage)
    resume_count: int = Field(default=0, ge=0)
    error: RunError | None = None
    created_at: datetime
    started_at: datetime | None = None
    completed_at: datetime | None = None

    @model_validator(mode="after")
    def lineage_modes_do_not_overlap(self) -> "DirectionRun":
        search_fields = (self.search_round_id, self.search_role, self.search_instruction)
        if any(value is not None for value in search_fields) and not all(
            value is not None for value in search_fields
        ):
            raise ValueError("search run lineage fields must be present together")
        if self.search_round_id is not None and (
            self.run_purpose != "direction" or self.parent_run_id is not None
        ):
            raise ValueError("Creative Search and Critic revision lineage cannot overlap")
        if (self.work_order is None) != (self.work_order_sha256 is None):
            raise ValueError("work_order and work_order_sha256 must be present together")
        if self.work_order is not None:
            encoded = json.dumps(
                self.work_order.model_dump(mode="json"),
                ensure_ascii=False,
                allow_nan=False,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
            if self.work_order_sha256 != hashlib.sha256(encoded).hexdigest():
                raise ValueError("work_order_sha256 does not match the frozen work order")
        if self.work_order is not None and self.budget_policy != self.work_order.budget_boundary:
            raise ValueError("run budget_policy must match its frozen work order")
        if (self.creative_contract is None) != (self.creative_contract_sha256 is None):
            raise ValueError("creative_contract and creative_contract_sha256 must be present together")
        if self.creative_contract is not None:
            encoded_contract = json.dumps(
                self.creative_contract.model_dump(mode="json"),
                ensure_ascii=False,
                allow_nan=False,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
            if self.creative_contract_sha256 != hashlib.sha256(encoded_contract).hexdigest():
                raise ValueError("creative_contract_sha256 does not match the shared creative contract")
        attempts_by_id: dict[str, StageAttempt] = {}
        for attempt in self.stage_attempts:
            predecessor_id = attempt.predecessor_attempt_id
            if predecessor_id is not None:
                predecessor = attempts_by_id.get(predecessor_id)
                if predecessor is None:
                    raise ValueError("attempt predecessor must appear earlier in the same run")
                if predecessor.stage_key != attempt.stage_key:
                    raise ValueError("attempt predecessor must belong to the same stage")
                if predecessor.ordinal >= attempt.ordinal:
                    raise ValueError("attempt predecessor ordinal must be earlier")
                if (
                    attempt.attempt_kind
                    in {
                        "STRUCTURAL_REPAIR",
                        "CONTRACT_REPAIR",
                        "REFLECTIVE_RECOVERY",
                    }
                    and predecessor.request_sha256 is not None
                    and attempt.request_sha256 is not None
                    and predecessor.request_sha256 == attempt.request_sha256
                ):
                    raise ValueError("reflective recovery cannot repeat the predecessor request")
            elif attempt.attempt_kind in {
                "STRUCTURAL_REPAIR",
                "CONTRACT_REPAIR",
                "TRANSIENT_RETRY",
                "REFLECTIVE_RECOVERY",
            }:
                raise ValueError("recovery attempts require predecessor_attempt_id")
            if (
                attempt.repair_of_attempt_id is not None
                and attempt.predecessor_attempt_id is not None
                and attempt.repair_of_attempt_id != attempt.predecessor_attempt_id
            ):
                raise ValueError("legacy repair lineage and predecessor lineage disagree")
            attempts_by_id[attempt.id] = attempt
        return self


class SearchBudgetPolicy(StrictModel):
    """Frozen text-agent boundary; it never authorizes music generation."""

    max_direction_runs: Literal[4] = 4
    max_agent_requests: int = Field(ge=4, le=64)
    max_total_tokens: int = Field(ge=1000, le=2_000_000)
    music_generation_authorized: Literal[False] = False


class SearchBudgetUsage(StrictModel):
    direction_runs_started: int = Field(default=0, ge=0)
    agent_requests: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)


class SearchRoleExecution(StrictModel):
    role: SearchRole
    status: SearchRoleRunStatus = "READY"
    attempt_run_ids: list[str] = Field(default_factory=list, max_length=8)
    successful_run_id: str | None = None
    error: str | None = Field(default=None, max_length=1000)
    started_at: datetime | None = None
    completed_at: datetime | None = None

    @model_validator(mode="after")
    def successful_role_has_one_successful_run(self) -> "SearchRoleExecution":
        if len(self.attempt_run_ids) != len(set(self.attempt_run_ids)):
            raise ValueError("search role attempt run ids must be unique")
        if self.status == "SUCCEEDED":
            if self.successful_run_id is None:
                raise ValueError("successful search role requires successful_run_id")
            if self.successful_run_id not in self.attempt_run_ids:
                raise ValueError("successful_run_id must belong to attempt_run_ids")
        elif self.successful_run_id is not None:
            raise ValueError("only a succeeded search role can have successful_run_id")
        return self


class DeclaredDifference(StrictModel):
    dimension: DifferenceDimension
    baseline_value: str = Field(min_length=1, max_length=1200)
    candidate_value: str = Field(min_length=1, max_length=1200)
    rationale: str = Field(min_length=3, max_length=1200)
    provider_projection_paths: list[str] = Field(default_factory=list, max_length=16)


class DirectionHypothesis(StrictModel):
    search_round_id: str
    run_id: str
    role: SearchRole
    thesis: str = Field(min_length=3, max_length=1200)
    assumptions_challenged: list[str] = Field(default_factory=list, max_length=12)
    risk_statement: str = Field(min_length=3, max_length=1200)
    expected_learning: str = Field(min_length=3, max_length=1200)
    declared_differences: list[DeclaredDifference] = Field(default_factory=list, max_length=6)

    @field_validator("declared_differences")
    @classmethod
    def difference_dimensions_are_unique(
        cls, value: list[DeclaredDifference]
    ) -> list[DeclaredDifference]:
        dimensions = [difference.dimension for difference in value]
        if len(dimensions) != len(set(dimensions)):
            raise ValueError("declared difference dimensions must be unique")
        return value


class IntegratedSearchCandidate(StrictModel):
    role: SearchRole
    run_id: str
    thesis: str = Field(min_length=3, max_length=1200)
    differentiated_dimensions: list[DifferenceDimension] = Field(max_length=6)
    tradeoff: str = Field(min_length=3, max_length=1200)


class CreativeSearchIntegration(StrictModel):
    version: Literal["creative-search-integration-v1"] = "creative-search-integration-v1"
    candidates: list[IntegratedSearchCandidate] = Field(min_length=4, max_length=4)
    unresolved_tensions: list[str] = Field(min_length=1, max_length=12)
    selection_rule: str = Field(min_length=3, max_length=1200)
    evidence_boundary: str = Field(min_length=3, max_length=1200)

    @field_validator("candidates")
    @classmethod
    def candidate_roles_are_complete(
        cls, value: list[IntegratedSearchCandidate]
    ) -> list[IntegratedSearchCandidate]:
        if tuple(candidate.role for candidate in value) != SEARCH_ROLES:
            raise ValueError("integrated candidates must preserve the four search roles in order")
        return value


class PairwiseDifferenceAudit(StrictModel):
    left_role: SearchRole
    right_role: SearchRole
    differing_dimensions: list[DifferenceDimension] = Field(max_length=6)
    evidence: dict[DifferenceDimension, str] = Field(default_factory=dict)
    passed: bool


class ProviderProjectionAudit(StrictModel):
    role: SearchRole
    run_id: str
    adapter: Literal[
        "eleven_music",
        "minimax_music",
        "mureka_music",
        "stable_audio",
    ]
    dimension: DifferenceDimension
    status: ProjectionStatus
    provider_paths: list[str] = Field(default_factory=list, max_length=8)
    reason: str = Field(min_length=3, max_length=1000)

    @model_validator(mode="after")
    def paths_match_projection_status(self) -> "ProviderProjectionAudit":
        if self.status == "PROJECTABLE" and not self.provider_paths:
            raise ValueError("projectable dimensions require provider paths")
        if self.status == "UNSUPPORTED" and self.provider_paths:
            raise ValueError("unsupported dimensions cannot claim provider paths")
        return self


class CreativeSearchQualityAudit(StrictModel):
    audit_version: Literal["creative-search-quality-v1"] = "creative-search-quality-v1"
    status: SearchAuditStatus = "NOT_RUN"
    minimum_pairwise_differences: Literal[3] = 3
    pairwise: list[PairwiseDifferenceAudit] = Field(default_factory=list, max_length=6)
    provider_projections: list[ProviderProjectionAudit] = Field(
        default_factory=list,
        max_length=48,
    )
    issues: list[str] = Field(default_factory=list, max_length=40)
    audited_at: datetime | None = None


class CreativeSearchRound(StrictModel):
    id: str
    project_id: str
    source_revision: int = Field(ge=1)
    source_snapshot: CreateProjectRequest
    source_asset_snapshot: list[CreativeSourceAsset] = Field(default_factory=list, max_length=12)
    task_graph: list[TaskGraphNode] = Field(default_factory=list, max_length=16)
    work_order: CreativeWorkOrder | CreativeWorkOrderV2 | None = None
    work_order_sha256: str | None = Field(default=None, min_length=64, max_length=64)
    engine: Literal["creative_agent", "deepseek"] = "creative_agent"
    model: str | None = None
    status: SearchRoundStatus = "DRAFT"
    roles_required: list[SearchRole] = Field(default_factory=lambda: list(SEARCH_ROLES))
    budget_policy: SearchBudgetPolicy
    budget_usage: SearchBudgetUsage = Field(default_factory=SearchBudgetUsage)
    role_executions: list[SearchRoleExecution] = Field(
        default_factory=lambda: [SearchRoleExecution(role=role) for role in SEARCH_ROLES]
    )
    blind_review_state: BlindReviewState = "NOT_STARTED"
    hypotheses: list[DirectionHypothesis] = Field(default_factory=list, max_length=4)
    integration: CreativeSearchIntegration | None = None
    quality_audit: CreativeSearchQualityAudit = Field(
        default_factory=CreativeSearchQualityAudit
    )
    created_at: datetime
    updated_at: datetime | None = None
    completed_at: datetime | None = None

    @field_validator("roles_required")
    @classmethod
    def roles_are_fixed_and_ordered(cls, value: list[SearchRole]) -> list[SearchRole]:
        if tuple(value) != SEARCH_ROLES:
            raise ValueError("roles_required must be core, counterfactual, minimal, wildcard")
        return value

    @model_validator(mode="after")
    def hypothesis_lineage_is_consistent(self) -> "CreativeSearchRound":
        if (self.work_order is None) != (self.work_order_sha256 is None):
            raise ValueError("search work_order and hash must be present together")
        if self.work_order is not None:
            encoded = json.dumps(
                self.work_order.model_dump(mode="json"),
                ensure_ascii=False,
                allow_nan=False,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
            if self.work_order_sha256 != hashlib.sha256(encoded).hexdigest():
                raise ValueError("search work_order_sha256 does not match its payload")
        if tuple(execution.role for execution in self.role_executions) != SEARCH_ROLES:
            raise ValueError("role_executions must follow the fixed search role order")
        roles: set[SearchRole] = set()
        run_ids: set[str] = set()
        for hypothesis in self.hypotheses:
            if hypothesis.search_round_id != self.id:
                raise ValueError("hypothesis search_round_id does not match its round")
            if hypothesis.role in roles:
                raise ValueError("a search round cannot contain duplicate hypothesis roles")
            if hypothesis.run_id in run_ids:
                raise ValueError("a search round cannot reuse a direction run")
            roles.add(hypothesis.role)
            run_ids.add(hypothesis.run_id)
        projection_keys = [
            (
                projection.role,
                projection.run_id,
                projection.adapter,
                projection.dimension,
            )
            for projection in self.quality_audit.provider_projections
        ]
        if len(projection_keys) != len(set(projection_keys)):
            raise ValueError("provider projection audit entries must be unique")
        if self.quality_audit.status == "PASSED":
            expected_pairs = {
                (left, right)
                for index, left in enumerate(SEARCH_ROLES)
                for right in SEARCH_ROLES[index + 1 :]
            }
            observed_pairs = {
                (item.left_role, item.right_role) for item in self.quality_audit.pairwise
            }
            if observed_pairs != expected_pairs or not all(
                item.passed for item in self.quality_audit.pairwise
            ):
                raise ValueError("passed search audit requires all six pairwise gates")
        if self.status == "COMPLETED":
            successful_roles = {
                execution.role
                for execution in self.role_executions
                if execution.status == "SUCCEEDED"
            }
            if successful_roles != set(SEARCH_ROLES):
                raise ValueError("completed search round requires four succeeded roles")
            if roles != set(SEARCH_ROLES) or self.quality_audit.status != "PASSED":
                raise ValueError("completed search round requires four audited hypotheses")
            if self.blind_review_state != "READY":
                raise ValueError("completed search round must be ready for blind review")
        terminal = self.status in {"COMPLETED", "FAILED", "CANCELLED"}
        if terminal != (self.completed_at is not None):
            raise ValueError("completed_at must be present exactly for terminal search rounds")
        return self


class TakeEvaluation(StrictModel):
    score: int = Field(ge=1, le=5)
    favorite: bool = False
    reason: str = Field(min_length=3, max_length=2000)
    created_at: datetime


class EvaluateTakeRequest(StrictModel):
    score: int = Field(ge=1, le=5)
    favorite: bool = False
    reason: str = Field(min_length=3, max_length=2000)


class GenerationQuote(StrictModel):
    billing_mode: Literal[
        "metered_usd",
        "token_plan_quota",
        "provider_quota",
    ] = "metered_usd"
    rate_usd_per_minute: float | None = Field(default=None, gt=0)
    pricing_observed_at: datetime
    pricing_source_url: str
    estimated_cost_usd: float | None = Field(default=None, ge=0)
    max_cost_usd: float | None = Field(default=None, gt=0, le=2)
    catalog_value_cny: float | None = Field(default=None, gt=0)
    estimated_points_if_fallback: int | None = Field(default=None, ge=1)
    max_generation_requests: int | None = Field(default=None, ge=1, le=1)
    max_paid_outputs: int | None = Field(default=None, ge=1, le=3)
    estimated_provider_credits: float | None = Field(default=None, gt=0)
    provider_credit_unit: str | None = Field(default=None, min_length=1, max_length=120)
    quota_statement: str | None = Field(default=None, min_length=1, max_length=1000)
    boundary: str | None = Field(default=None, min_length=1, max_length=1000)
    expires_at: datetime

    @model_validator(mode="after")
    def billing_fields_match_mode(self) -> "GenerationQuote":
        if self.billing_mode == "metered_usd":
            if any(
                value is None
                for value in (
                    self.rate_usd_per_minute,
                    self.estimated_cost_usd,
                    self.max_cost_usd,
                )
            ):
                raise ValueError("metered_usd quote requires all USD fields")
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
                raise ValueError("metered_usd quote cannot contain quota fields")
        elif self.billing_mode == "token_plan_quota":
            if any(
                value is not None
                for value in (
                    self.rate_usd_per_minute,
                    self.estimated_cost_usd,
                    self.max_cost_usd,
                )
            ):
                raise ValueError("token_plan_quota quote cannot contain USD fields")
            if any(
                value is None
                for value in (
                    self.catalog_value_cny,
                    self.estimated_points_if_fallback,
                    self.max_generation_requests,
                    self.quota_statement,
                )
            ):
                raise ValueError("token_plan_quota quote requires its quota boundary fields")
            if self.estimated_provider_credits is not None or self.provider_credit_unit is not None:
                raise ValueError("token_plan_quota quote cannot contain provider-credit fields")
            if self.max_paid_outputs is not None:
                raise ValueError("token_plan_quota quote cannot contain paid-output fields")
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
                raise ValueError("provider_quota quote cannot contain USD or Token Plan fields")
            if self.max_generation_requests != 1 or self.quota_statement is None:
                raise ValueError("provider_quota quote requires one request and a quota statement")
            if (self.estimated_provider_credits is None) != (self.provider_credit_unit is None):
                raise ValueError("provider credit estimate and unit must be present together")
        return self


class GenerationJobError(StrictModel):
    code: str
    message: str
    ambiguous_submission: bool = False


class GenerationRouteCandidateEvidence(StrictModel):
    """Auditable score components for every locally considered provider route."""

    version: Literal["generation-route-candidate-v2"] = (
        "generation-route-candidate-v2"
    )
    adapter: Literal[
        "eleven_music",
        "minimax_music",
        "mureka_music",
        "stable_audio",
        "sunoapi_org",
    ]
    provider: Literal[
        "elevenlabs",
        "minimax",
        "mureka",
        "stability",
        "sunoapi_org",
    ]
    model_id: str | None = Field(default=None, max_length=120)
    projection_status: Literal["COMPATIBLE", "INCOMPATIBLE"]
    capability_score: float = Field(ge=-100, le=100)
    quality_posterior: float = Field(ge=-12, le=12)
    reliability_posterior: float = Field(ge=-3, le=3)
    lyrics_fidelity_posterior: float = Field(default=0, ge=-3, le=3)
    uncertainty_penalty: float = Field(default=0, ge=0, le=20)
    total_score: float = Field(ge=-140, le=140)
    quality_evidence_ids: list[str] = Field(default_factory=list, max_length=64)
    reliability_evidence_ids: list[str] = Field(default_factory=list, max_length=128)
    lyrics_fidelity_evidence_ids: list[str] = Field(
        default_factory=list,
        max_length=128,
    )
    exclusion_code: str | None = Field(default=None, max_length=240)
    reasons: list[str] = Field(default_factory=list, max_length=16)


class GenerationRouteDecision(StrictModel):
    """The internal, auditable result of autonomous provider selection."""

    version: Literal["generation-route-v1", "generation-route-v2"] = (
        "generation-route-v1"
    )
    adapter: Literal[
        "eleven_music",
        "minimax_music",
        "mureka_music",
        "stable_audio",
        "sunoapi_org",
    ]
    provider: Literal["elevenlabs", "minimax", "mureka", "stability", "sunoapi_org"]
    model_id: Literal[
        "music_v2",
        "music-3.0",
        "music-2.6",
        "auto",
        "stable-audio-3",
        "V4",
        "V4_5",
        "V4_5PLUS",
        "V4_5ALL",
        "V5",
        "V5_5",
    ]
    reason: str = Field(min_length=3, max_length=1200)
    capability_match: list[str] = Field(default_factory=list, max_length=12)
    alternatives_considered: list[str] = Field(default_factory=list, max_length=8)
    evidence_version: str | None = Field(default=None, max_length=120)
    candidate_evidence: list[GenerationRouteCandidateEvidence] = Field(
        default_factory=list,
        max_length=8,
    )
    search_advisories: list[str] = Field(default_factory=list, max_length=8)
    compiler_version: str = Field(min_length=2, max_length=120)
    created_at: datetime
    decision_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class GenerationJob(StrictModel):
    id: str
    project_id: str
    run_id: str
    source_revision: int = Field(ge=1)
    adapter: Literal[
        "eleven_music",
        "minimax_music",
        "mureka_music",
        "stable_audio",
        "sunoapi_org",
    ] = "eleven_music"
    provider: Literal["elevenlabs", "minimax", "mureka", "stability", "sunoapi_org"] = "elevenlabs"
    model_id: Literal[
        "music_v2",
        "music-3.0",
        "music-2.6",
        "auto",
        "stable-audio-3",
        "V4",
        "V4_5",
        "V4_5PLUS",
        "V4_5ALL",
        "V5",
        "V5_5",
    ] = "music_v2"
    route_decision: GenerationRouteDecision | None = None
    output_format: Literal[
        "mp3_48000_192",
        "mp3_48000_320",
        "mp3_44100_256",
        "mp3",
        "wav",
        "provider_original",
    ] = "mp3_48000_192"
    compiler_version: str = "legacy-unversioned"
    vocal_status: VocalDecision
    duration_mode: GenerationDurationMode = "custom"
    # This is an auditable record of the duration accepted by the selected
    # provider compiler.  Provider-specific limits belong to that compiler;
    # keeping Eleven Music's 3--600 second window here would make the shared
    # persistence contract silently reject routes with different capabilities.
    duration_ms: int = Field(gt=0)
    duration_contract: Literal["exact_requested", "provider_inferred_target"] = (
        "exact_requested"
    )
    projection_route: Literal[
        "eleven_music.simple_prompt",
        "eleven_music.composition_plan",
        "minimax_music.text_lyrics",
        "mureka_music.text_lyrics",
        "mureka_music.instrumental",
        "stable_audio.text_to_audio",
        "sunoapi_org.custom_vocal",
        "sunoapi_org.custom_instrumental",
    ] | None = None
    input_brief_sha256: str | None = Field(
        default=None,
        min_length=64,
        max_length=64,
    )
    intent_sha256: str | None = Field(
        default=None,
        min_length=64,
        max_length=64,
    )
    projection_contract_status: Literal["LEGACY_HASH_ONLY", "FROZEN_INTENT_V2"] = (
        "LEGACY_HASH_ONLY"
    )
    input_brief_snapshot: dict[str, Any] | None = None
    intent_snapshot: dict[str, Any] | None = None
    projection_coverage_snapshot: list[dict[str, Any]] | None = None
    projection_loss_snapshot: dict[str, Any] | None = None
    projection_coverage_sha256: str | None = Field(
        default=None,
        pattern=r"^[0-9a-f]{64}$",
    )
    authorization_binding_version: Literal[
        "authorization-binding-v1",
        "authorization-binding-v2",
    ] = "authorization-binding-v1"
    request_payload: dict[str, object]
    payload_sha256: str = Field(min_length=64, max_length=64)
    lyrics_sha256: str | None = Field(
        default=None,
        pattern=r"^[0-9a-f]{64}$",
    )
    request_sha256: str = Field(min_length=64, max_length=64)
    local_idempotency_key_hash: str = Field(min_length=64, max_length=64)
    quote: GenerationQuote
    terms_attested: bool
    status: GenerationJobStatus = "AWAITING_AUTHORIZATION"
    provider_song_id: str | None = None
    provider_output_ids: list[str] = Field(default_factory=list, max_length=3)
    provider_completion_status: str | None = Field(default=None, max_length=120)
    provider_callback_delivery_status: Literal[
        "NOT_APPLICABLE",
        "CALLBACK_DELIVERY_NOT_USED",
        "CALLBACK_DELIVERY_DEGRADED",
    ] | None = None
    provider_reported_duration_ms: int | None = Field(default=None, gt=0)
    take_id: str | None = None
    # Most providers return one take. SunoAPI.org returns exactly two paid
    # songs per request, so both identities must remain attached to the Job.
    # ``take_id`` remains the backward-compatible primary take.
    take_ids: list[str] = Field(default_factory=list, max_length=3)
    quarantine_path: str | None = None
    quarantine_paths: list[str] = Field(default_factory=list, max_length=3)
    error: GenerationJobError | None = None
    created_at: datetime
    authorized_at: datetime | None = None
    submitted_at: datetime | None = None
    completed_at: datetime | None = None

    @model_validator(mode="after")
    def projection_snapshots_are_atomic_and_hash_bound(self) -> "GenerationJob":
        snapshots = (
            self.input_brief_snapshot,
            self.intent_snapshot,
            self.projection_coverage_snapshot,
            self.projection_loss_snapshot,
            self.projection_coverage_sha256,
        )
        if self.projection_contract_status == "LEGACY_HASH_ONLY":
            if any(value is not None for value in snapshots):
                raise ValueError("legacy projection jobs cannot contain v2 snapshots")
            if self.authorization_binding_version != "authorization-binding-v1":
                raise ValueError("legacy projection jobs require authorization binding v1")
            return self

        if any(value is None for value in snapshots):
            raise ValueError("frozen intent v2 jobs require all projection snapshots")
        if self.authorization_binding_version != "authorization-binding-v2":
            raise ValueError("frozen intent v2 jobs require authorization binding v2")
        if self.input_brief_sha256 is None or self.intent_sha256 is None:
            raise ValueError("frozen intent v2 jobs require input and intent hashes")
        if self.projection_route is None:
            raise ValueError("frozen intent v2 jobs require a projection route")

        def digest(value: Any) -> str:
            encoded = json.dumps(
                value,
                ensure_ascii=False,
                allow_nan=False,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
            return hashlib.sha256(encoded).hexdigest()

        if digest(self.input_brief_snapshot) != self.input_brief_sha256:
            raise ValueError("input brief snapshot does not match its hash")
        if digest(self.intent_snapshot) != self.intent_sha256:
            raise ValueError("intent snapshot does not match its hash")
        coverage_contract = {
            "intent_coverage": self.projection_coverage_snapshot,
            "projection_loss": self.projection_loss_snapshot,
        }
        if digest(coverage_contract) != self.projection_coverage_sha256:
            raise ValueError("projection coverage snapshots do not match their hash")
        return self

    @model_validator(mode="after")
    def multi_output_identity_is_consistent(self) -> "GenerationJob":
        if len(set(self.take_ids)) != len(self.take_ids):
            raise ValueError("multi-output take identities must be distinct")
        if len(set(self.provider_output_ids)) != len(self.provider_output_ids):
            raise ValueError("provider output identities must be distinct")
        if self.take_ids and self.take_id != self.take_ids[0]:
            raise ValueError("primary take_id must be the first multi-output take")
        if self.adapter == "sunoapi_org" and self.status == "VERIFIED":
            if len(self.take_ids) != 2 or len(self.provider_output_ids) != 2:
                raise ValueError("verified SunoAPI.org jobs require both paid outputs")
        if (
            self.adapter == "mureka_music"
            and self.compiler_version == "mureka-music-intent-v3"
            and self.status == "VERIFIED"
        ):
            if self.request_payload.get("n") != 2:
                raise ValueError("verified Mureka v3 jobs require the frozen n=2 payload")
            if len(self.take_ids) != 2 or len(self.provider_output_ids) != 2:
                raise ValueError("verified Mureka v3 jobs require both paid outputs")
        return self

    @model_validator(mode="after")
    def frozen_suno_lyrics_match_the_payload(self) -> "GenerationJob":
        if self.adapter != "sunoapi_org":
            return self
        prompt = self.request_payload.get("prompt")
        if self.vocal_status == "required":
            if not isinstance(prompt, str) or not prompt.strip():
                raise ValueError("Suno vocal jobs require frozen submitted lyrics")
            observed = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
            if self.lyrics_sha256 != observed:
                raise ValueError("Suno submitted lyrics do not match their frozen checksum")
        elif self.lyrics_sha256 is not None:
            raise ValueError("Suno instrumental jobs cannot expose a lyrics checksum")
        return self


class GenerationProjectionRequest(StrictModel):
    run_id: str
    adapter: Literal[
        "eleven_music",
        "minimax_music",
        "mureka_music",
        "stable_audio",
        "sunoapi_org",
    ] = "eleven_music"
    model_id: Literal[
        "music_v2",
        "music-3.0",
        "music-2.6",
        "auto",
        "stable-audio-3",
        "V4",
        "V4_5",
        "V4_5PLUS",
        "V4_5ALL",
        "V5",
        "V5_5",
    ] | None = None
    duration_mode: GenerationDurationMode = "custom"
    # This request is shared by every adapter.  It only establishes a positive
    # target; the selected adapter is responsible for its real duration window.
    duration_seconds: int = Field(default=30, gt=0)
    max_cost_usd: float | None = Field(default=None, gt=0, le=2)

    @model_validator(mode="after")
    def validates_provider_route(self) -> "GenerationProjectionRequest":
        if self.adapter == "eleven_music":
            if self.model_id not in {None, "music_v2"}:
                raise ValueError("eleven_music only supports model_id=music_v2")
        elif self.adapter == "minimax_music" and self.model_id not in {None, "music-3.0", "music-2.6"}:
            raise ValueError("minimax_music supports music-3.0 or music-2.6")
        elif self.adapter == "mureka_music" and self.model_id not in {None, "auto"}:
            raise ValueError("mureka_music currently uses model_id=auto")
        elif self.adapter == "stable_audio" and self.model_id not in {None, "stable-audio-3"}:
            raise ValueError("stable_audio supports model_id=stable-audio-3")
        elif self.adapter == "sunoapi_org" and self.model_id not in {
            None,
            "V4",
            "V4_5",
            "V4_5PLUS",
            "V4_5ALL",
            "V5",
            "V5_5",
        }:
            raise ValueError("sunoapi_org model must be selected by the agent compiler")
        if self.adapter == "minimax_music" and self.max_cost_usd is not None:
            raise ValueError("MiniMax Token Plan authorization does not accept a USD cost cap")
        if self.adapter in {"mureka_music", "stable_audio", "sunoapi_org"} and self.max_cost_usd is not None:
            raise ValueError("Provider-quota authorization does not accept a USD cost cap")
        return self


class AutonomousGenerationPreviewRequest(StrictModel):
    """Select and price the exact autonomous route without authorizing it."""

    run_id: str = Field(min_length=1, max_length=120)
    expected_creative_contract_sha256: str | None = Field(
        default=None, min_length=64, max_length=64
    )


class AutonomousGenerationPreview(StrictModel):
    """Zero-network, zero-write contract shown before the one final confirmation."""

    version: Literal["autonomous-generation-preview-v1"] = (
        "autonomous-generation-preview-v1"
    )
    project_id: str
    run_id: str
    creative_contract_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    route_decision: GenerationRouteDecision
    quote: GenerationQuote
    payload_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    max_paid_outputs: int | None = Field(default=None, ge=1, le=3)
    external_requests: Literal[0] = 0
    repository_writes: Literal[0] = 0

    @model_validator(mode="after")
    def paid_output_boundary_matches_quote(self) -> "AutonomousGenerationPreview":
        if self.max_paid_outputs != self.quote.max_paid_outputs:
            raise ValueError("preview paid-output boundary must match its quote")
        return self


class ConfirmGenerationRequest(StrictModel):
    """One user confirmation for an agent-selected route and one paid submission."""

    run_id: str = Field(min_length=1, max_length=120)
    rights_attested: bool
    authorize: Literal[True]
    expected_creative_contract_sha256: str | None = Field(
        default=None, min_length=64, max_length=64
    )
    expected_payload_sha256: str | None = Field(
        default=None, min_length=64, max_length=64
    )
    expected_route_decision_sha256: str | None = Field(
        default=None, min_length=64, max_length=64
    )
    expected_max_paid_outputs: int | None = Field(default=None, ge=1, le=3)

    @model_validator(mode="after")
    def preview_hashes_are_atomic(self) -> "ConfirmGenerationRequest":
        hashes = (
            self.expected_payload_sha256,
            self.expected_route_decision_sha256,
        )
        if any(value is not None for value in hashes) and any(
            value is None for value in hashes
        ):
            raise ValueError("autonomous preview hashes must be supplied together")
        return self


class GenerationBatchPreviewRequest(StrictModel):
    """Select one or more compatible provider routes without authorizing them."""

    run_id: str = Field(min_length=1, max_length=120)
    mode: GenerationSelectionMode = "agent_recommended"
    requested_adapter: Literal[
        "eleven_music",
        "minimax_music",
        "mureka_music",
        "stable_audio",
        "sunoapi_org",
    ] | None = None
    requested_adapters: list[
        Literal[
            "eleven_music",
            "minimax_music",
            "mureka_music",
            "stable_audio",
            "sunoapi_org",
        ]
    ] = Field(default_factory=list, max_length=5)
    expected_creative_contract_sha256: str | None = Field(
        default=None, min_length=64, max_length=64
    )

    @model_validator(mode="after")
    def selected_provider_is_explicit(self) -> "GenerationBatchPreviewRequest":
        if self.mode == "selected_provider" and self.requested_adapter is None:
            raise ValueError("selected_provider mode requires requested_adapter")
        if self.mode != "selected_provider" and self.requested_adapter is not None:
            raise ValueError("requested_adapter is only valid in selected_provider mode")
        if self.mode == "selected_providers" and not self.requested_adapters:
            raise ValueError("selected_providers mode requires requested_adapters")
        if self.mode != "selected_providers" and self.requested_adapters:
            raise ValueError("requested_adapters is only valid in selected_providers mode")
        if len(set(self.requested_adapters)) != len(self.requested_adapters):
            raise ValueError("requested_adapters must not contain duplicates")
        return self


class GenerationBatchRoutePreview(StrictModel):
    adapter: Literal[
        "eleven_music",
        "minimax_music",
        "mureka_music",
        "stable_audio",
        "sunoapi_org",
    ]
    provider: Literal["elevenlabs", "minimax", "mureka", "stability", "sunoapi_org"]
    model_id: str = Field(min_length=1, max_length=120)
    projection_request: GenerationProjectionRequest
    route_decision: GenerationRouteDecision
    quote: GenerationQuote
    input_brief_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    intent_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    payload_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    max_paid_outputs: int = Field(ge=1, le=3)


class GenerationBatchPreview(StrictModel):
    version: Literal["generation-batch-preview-v1"] = "generation-batch-preview-v1"
    project_id: str
    run_id: str
    creative_contract_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    mode: GenerationSelectionMode
    requested_adapter: str | None = None
    requested_adapters: list[str] = Field(default_factory=list, max_length=5)
    routes: list[GenerationBatchRoutePreview] = Field(min_length=1, max_length=5)
    excluded_routes: list[GenerationRouteCandidateEvidence] = Field(
        default_factory=list, max_length=5
    )
    total_generation_requests: int = Field(ge=1, le=5)
    total_paid_outputs: int = Field(ge=1, le=15)
    batch_preview_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    external_requests: Literal[0] = 0
    repository_writes: Literal[0] = 0


class ConfirmGenerationBatchRequest(StrictModel):
    run_id: str = Field(min_length=1, max_length=120)
    mode: GenerationSelectionMode = "agent_recommended"
    requested_adapter: Literal[
        "eleven_music",
        "minimax_music",
        "mureka_music",
        "stable_audio",
        "sunoapi_org",
    ] | None = None
    requested_adapters: list[
        Literal[
            "eleven_music",
            "minimax_music",
            "mureka_music",
            "stable_audio",
            "sunoapi_org",
        ]
    ] = Field(default_factory=list, max_length=5)
    rights_attested: bool
    authorize: Literal[True]
    expected_creative_contract_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    expected_batch_preview_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def selected_provider_is_explicit(self) -> "ConfirmGenerationBatchRequest":
        if self.mode == "selected_provider" and self.requested_adapter is None:
            raise ValueError("selected_provider mode requires requested_adapter")
        if self.mode != "selected_provider" and self.requested_adapter is not None:
            raise ValueError("requested_adapter is only valid in selected_provider mode")
        if self.mode == "selected_providers" and not self.requested_adapters:
            raise ValueError("selected_providers mode requires requested_adapters")
        if self.mode != "selected_providers" and self.requested_adapters:
            raise ValueError("requested_adapters is only valid in selected_providers mode")
        if len(set(self.requested_adapters)) != len(self.requested_adapters):
            raise ValueError("requested_adapters must not contain duplicates")
        return self


class ResumeGenerationBatchRequest(StrictModel):
    """Resume only the never-submitted jobs in an already authorized batch."""

    expected_batch_preview_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    authorize: Literal[True]
    continue_after_unknown: bool = False
    acknowledged_unknown_job_ids: list[str] = Field(
        default_factory=list,
        max_length=5,
    )
    authorized_pending_job_ids: list[str] = Field(
        default_factory=list,
        max_length=5,
    )
    expected_generation_requests: int | None = Field(default=None, ge=1, le=5)
    expected_max_paid_outputs: int | None = Field(default=None, ge=1, le=15)

    @field_validator(
        "acknowledged_unknown_job_ids",
        "authorized_pending_job_ids",
    )
    @classmethod
    def continuation_job_ids_are_unique(cls, value: list[str]) -> list[str]:
        if any(not item.strip() or len(item) > 120 for item in value):
            raise ValueError("continuation job IDs must be non-empty and at most 120 characters")
        if len(set(value)) != len(value):
            raise ValueError("continuation job IDs must not contain duplicates")
        return value

    @model_validator(mode="after")
    def continuation_confirmation_is_atomic(self) -> "ResumeGenerationBatchRequest":
        continuation_fields = (
            self.acknowledged_unknown_job_ids,
            self.authorized_pending_job_ids,
            self.expected_generation_requests,
            self.expected_max_paid_outputs,
        )
        if not self.continue_after_unknown:
            if any(value not in (None, []) for value in continuation_fields):
                raise ValueError(
                    "UNKNOWN continuation fields require continue_after_unknown=true"
                )
            return self
        if (
            not self.acknowledged_unknown_job_ids
            or not self.authorized_pending_job_ids
            or self.expected_generation_requests is None
            or self.expected_max_paid_outputs is None
        ):
            raise ValueError(
                "UNKNOWN continuation requires exact UNKNOWN and pending job sets "
                "plus request and output limits"
            )
        if self.expected_generation_requests != len(self.authorized_pending_job_ids):
            raise ValueError(
                "expected_generation_requests must match authorized_pending_job_ids"
            )
        return self


class GenerationBatchRouteBinding(StrictModel):
    adapter: Literal[
        "eleven_music",
        "minimax_music",
        "mureka_music",
        "stable_audio",
        "sunoapi_org",
    ]
    provider: Literal["elevenlabs", "minimax", "mureka", "stability", "sunoapi_org"]
    model_id: str = Field(min_length=1, max_length=120)
    job_id: str = Field(min_length=1, max_length=120)
    payload_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    route_decision_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    max_paid_outputs: int = Field(ge=1, le=3)


class GenerationBatchContinuationAuthorization(StrictModel):
    """One auditable permission to skip frozen UNKNOWN jobs in one batch.

    This record never authorizes the acknowledged UNKNOWN jobs themselves.  It
    only allow-lists the exact jobs that had never been submitted when the user
    made the additional confirmation.
    """

    version: Literal["generation-batch-continuation-authorization-v1"] = (
        "generation-batch-continuation-authorization-v1"
    )
    id: str = Field(min_length=1, max_length=120)
    project_id: str = Field(min_length=1, max_length=120)
    batch_id: str = Field(min_length=1, max_length=120)
    batch_preview_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    acknowledged_unknown_job_ids: list[str] = Field(min_length=1, max_length=5)
    authorized_pending_job_ids: list[str] = Field(min_length=1, max_length=5)
    authorized_generation_requests: int = Field(ge=1, le=5)
    authorized_max_paid_outputs: int = Field(ge=1, le=15)
    request_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    authorized_at: datetime
    authorization_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def authorization_is_canonical_and_hash_bound(
        self,
    ) -> "GenerationBatchContinuationAuthorization":
        if self.acknowledged_unknown_job_ids != sorted(
            set(self.acknowledged_unknown_job_ids)
        ):
            raise ValueError("acknowledged UNKNOWN job IDs must be unique and sorted")
        if self.authorized_pending_job_ids != sorted(
            set(self.authorized_pending_job_ids)
        ):
            raise ValueError("authorized pending job IDs must be unique and sorted")
        if self.authorized_generation_requests != len(
            self.authorized_pending_job_ids
        ):
            raise ValueError("authorized request count must match the pending allow-list")
        seed = {
            "version": self.version,
            "id": self.id,
            "project_id": self.project_id,
            "batch_id": self.batch_id,
            "batch_preview_sha256": self.batch_preview_sha256,
            "acknowledged_unknown_job_ids": self.acknowledged_unknown_job_ids,
            "authorized_pending_job_ids": self.authorized_pending_job_ids,
            "authorized_generation_requests": self.authorized_generation_requests,
            "authorized_max_paid_outputs": self.authorized_max_paid_outputs,
            "request_sha256": self.request_sha256,
            "authorized_at": self.authorized_at.isoformat(),
        }
        encoded = json.dumps(
            seed,
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        if hashlib.sha256(encoded).hexdigest() != self.authorization_sha256:
            raise ValueError("continuation authorization integrity hash does not match")
        return self


class GenerationBatch(StrictModel):
    version: Literal["generation-batch-v1"] = "generation-batch-v1"
    id: str
    project_id: str
    run_id: str
    mode: GenerationSelectionMode
    requested_adapter: str | None = None
    requested_adapters: list[str] = Field(default_factory=list, max_length=5)
    creative_contract_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    batch_preview_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    routes: list[GenerationBatchRouteBinding] = Field(min_length=1, max_length=5)
    job_ids: list[str] = Field(min_length=1, max_length=5)
    total_generation_requests: int = Field(ge=1, le=5)
    total_paid_outputs: int = Field(ge=1, le=15)
    continuation_authorizations: list[GenerationBatchContinuationAuthorization] = Field(
        default_factory=list,
        max_length=5,
    )
    status: Literal[
        "AUTHORIZED",
        "RUNNING",
        "PAUSED",
        "COMPLETED",
        "PARTIAL",
        "FAILED",
    ] = "AUTHORIZED"
    pause_code: str | None = Field(default=None, min_length=2, max_length=120)
    pause_message: str | None = Field(default=None, min_length=2, max_length=500)
    selected_take_id: str | None = None
    selection_reason: str | None = Field(default=None, min_length=3, max_length=2000)
    selected_at: datetime | None = None
    created_at: datetime
    updated_at: datetime

    @model_validator(mode="after")
    def selection_fields_are_atomic(self) -> "GenerationBatch":
        fields = (self.selected_take_id, self.selection_reason, self.selected_at)
        if any(value is not None for value in fields) and any(
            value is None for value in fields
        ):
            raise ValueError("generation batch selection fields must be supplied together")
        if (self.pause_code is None) != (self.pause_message is None):
            raise ValueError("generation batch pause fields must be supplied together")
        if self.status == "PAUSED" and self.pause_code is None:
            raise ValueError("paused generation batch requires a reason")
        if self.status != "PAUSED" and self.pause_code is not None:
            raise ValueError("only a paused generation batch can carry a pause reason")
        return self


class SelectGenerationBatchTakeRequest(StrictModel):
    take_id: str = Field(min_length=1, max_length=120)
    reason: str = Field(min_length=3, max_length=2000)


class CreateGenerationJobRequest(GenerationProjectionRequest):
    terms_attested: bool
    expected_input_brief_sha256: str | None = Field(
        default=None,
        min_length=64,
        max_length=64,
    )
    expected_intent_sha256: str | None = Field(
        default=None,
        min_length=64,
        max_length=64,
    )
    expected_payload_sha256: str | None = Field(
        default=None,
        min_length=64,
        max_length=64,
    )

    @model_validator(mode="after")
    def requires_rights_attestation_and_atomic_preview_binding(
        self,
    ) -> "CreateGenerationJobRequest":
        if not self.terms_attested:
            raise ValueError("rights and identity attestation is required")
        preview_hashes = (
            self.expected_input_brief_sha256,
            self.expected_intent_sha256,
            self.expected_payload_sha256,
        )
        if any(value is not None for value in preview_hashes) and any(
            value is None for value in preview_hashes
        ):
            raise ValueError("projection preview hashes must be supplied together")
        return self


class ExecuteGenerationJobRequest(StrictModel):
    authorize: Literal[True]
    expected_request_sha256: str = Field(min_length=64, max_length=64)
    expected_max_cost_usd: float | None = Field(default=None, gt=0, le=2)
    expected_max_generation_requests: int | None = Field(default=None, ge=1, le=1)
    expected_max_paid_outputs: int | None = Field(default=None, ge=1, le=3)


class RetryGenerationVerificationRequest(StrictModel):
    """Bind one explicit, read-only Provider verification retry to a frozen Job."""

    expected_request_sha256: str = Field(min_length=64, max_length=64)


class RevalidateQuarantinedAudioRequest(StrictModel):
    """Authorize local-only revalidation of bytes already tied to one Job."""

    expected_request_sha256: str = Field(min_length=64, max_length=64)


class ReleasePackageRequest(StrictModel):
    """Creator-supplied metadata for one local release-preparation package.

    This is deliberately an attestation, not a claim that the application has
    cleared commercial rights or registered a copyright.
    """

    expected_take_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    release_title: str = Field(min_length=1, max_length=160)
    rights_holder: str = Field(min_length=1, max_length=160)
    composer: str = Field(min_length=1, max_length=160)
    lyricist: str | None = Field(default=None, max_length=160)
    performer: str | None = Field(default=None, max_length=160)
    intended_platforms: list[
        Literal[
            "douyin_soda",
            "netease_cloud_music",
            "qq_music",
            "other_distributor",
        ]
    ] = Field(min_length=1, max_length=4)
    commercial_rights_attested: Literal[True]
    source_rights_attested: Literal[True]

    @field_validator("intended_platforms")
    @classmethod
    def intended_platforms_are_unique(cls, value: list[str]) -> list[str]:
        unique = list(dict.fromkeys(value))
        if len(unique) != len(value):
            raise ValueError("intended platforms must not repeat")
        return unique


class GenerationTake(StrictModel):
    id: str
    project_id: str
    run_id: str
    filename: str
    relative_path: str
    sha256: str
    mime_type: str
    size_bytes: int = Field(ge=1)
    duration_seconds: float | None = Field(default=None, ge=0)
    provider: str
    provider_job_id: str | None = None
    provider_reported_duration_ms: int | None = Field(default=None, gt=0)
    origin: Literal[
        "manual_import",
        "generated_api",
        "manual_reconciliation",
    ] = "manual_import"
    generation_job_id: str | None = None
    adapter: str | None = None
    model_id: str | None = None
    output_format: str | None = None
    request_sha256: str | None = None
    codec: str | None = None
    sample_rate_hz: int | None = Field(default=None, gt=0)
    channels: int | None = Field(default=None, ge=1, le=8)
    bitrate_bps: int | None = Field(default=None, gt=0)
    audio_qc: AudioQcReport | None = None
    lyrics_fidelity: SunoLyricsFidelityReport | None = None
    deterministic_audio_analysis: DeterministicAudioAnalysis | None = None
    quality_assessment: MusicQualityAssessment | None = None
    imported_at: datetime
    evaluation: TakeEvaluation | None = None

    @model_validator(mode="after")
    def audio_qc_is_bound_to_this_take(self) -> "GenerationTake":
        if self.audio_qc is None:
            return self
        if self.audio_qc.sha256 != self.sha256:
            raise ValueError("audio QC checksum does not match the Take")
        if self.audio_qc.file_size_bytes != self.size_bytes:
            raise ValueError("audio QC file size does not match the Take")
        return self

    @model_validator(mode="after")
    def lyrics_fidelity_is_bound_to_this_take(self) -> "GenerationTake":
        if self.lyrics_fidelity is None:
            return self
        if self.adapter != "sunoapi_org":
            raise ValueError("Suno lyric fidelity evidence requires a Suno Take")
        if self.provider_job_id != self.lyrics_fidelity.provider_audio_id:
            raise ValueError("Suno lyric fidelity evidence is bound to another audio ID")
        return self


class AudioEvidenceMarker(StrictModel):
    id: str
    project_id: str
    take_id: str
    start_ms: int = Field(ge=0)
    end_ms: int = Field(gt=0)
    arrangement_section_ref: str | None = Field(default=None, max_length=240)
    lyric_section_ref: str | None = Field(default=None, max_length=240)
    category: AudioEvidenceCategory
    observation: str = Field(min_length=3, max_length=2000)
    confidence: float = Field(ge=0, le=1)
    source: AudioEvidenceSource = "manual"
    intentional_artifact: bool = False
    user_verdict: AudioEvidenceVerdict | None = None
    created_at: datetime
    updated_at: datetime

    @model_validator(mode="after")
    def range_is_positive(self) -> "AudioEvidenceMarker":
        if self.end_ms <= self.start_ms:
            raise ValueError("end_ms must be greater than start_ms")
        return self


class CreateAudioEvidenceRequest(StrictModel):
    take_id: str = Field(min_length=1, max_length=120)
    start_ms: int = Field(ge=0)
    end_ms: int = Field(gt=0)
    arrangement_section_ref: str | None = Field(default=None, max_length=240)
    lyric_section_ref: str | None = Field(default=None, max_length=240)
    category: AudioEvidenceCategory
    observation: str = Field(min_length=3, max_length=2000)
    confidence: float = Field(default=1, ge=0, le=1)
    intentional_artifact: bool = False
    user_verdict: AudioEvidenceVerdict | None = None

    @model_validator(mode="after")
    def range_is_positive(self) -> "CreateAudioEvidenceRequest":
        if self.end_ms <= self.start_ms:
            raise ValueError("end_ms must be greater than start_ms")
        return self


class UpdateAudioEvidenceRequest(StrictModel):
    start_ms: int = Field(ge=0)
    end_ms: int = Field(gt=0)
    arrangement_section_ref: str | None = Field(default=None, max_length=240)
    lyric_section_ref: str | None = Field(default=None, max_length=240)
    category: AudioEvidenceCategory
    observation: str = Field(min_length=3, max_length=2000)
    confidence: float = Field(default=1, ge=0, le=1)
    intentional_artifact: bool = False
    user_verdict: AudioEvidenceVerdict | None = None

    @model_validator(mode="after")
    def range_is_positive(self) -> "UpdateAudioEvidenceRequest":
        if self.end_ms <= self.start_ms:
            raise ValueError("end_ms must be greater than start_ms")
        return self


class TakeCriterionReviewRequest(StrictModel):
    criterion_id: str = Field(min_length=3, max_length=120)
    status: Literal["PASS", "FAIL", "NEEDS_REVIEW"]
    rationale: str = Field(min_length=3, max_length=1200)
    evidence_marker_ids: list[str] = Field(default_factory=list, max_length=24)

    @field_validator("evidence_marker_ids")
    @classmethod
    def marker_ids_are_unique(cls, value: list[str]) -> list[str]:
        if len(value) != len(set(value)):
            raise ValueError("evidence marker ids must be unique")
        return value


class AssessTakeRequest(StrictModel):
    rights_and_delivery_confirmed: bool
    reviews: list[TakeCriterionReviewRequest] = Field(default_factory=list, max_length=16)
    user_verdict: TakeUserVerdict = "PENDING"
    user_reason: str | None = Field(default=None, max_length=1200)

    @model_validator(mode="after")
    def verdict_requires_reason(self) -> "AssessTakeRequest":
        if self.user_verdict != "PENDING" and not (self.user_reason or "").strip():
            raise ValueError("accepting or rejecting a Take requires a user reason")
        if len({review.criterion_id for review in self.reviews}) != len(self.reviews):
            raise ValueError("each acceptance criterion may be reviewed only once")
        return self


class TakeAcceptanceCriterion(StrictModel):
    criterion_id: str = Field(min_length=3, max_length=120)
    layer: AcceptanceLayer
    dimension: str = Field(min_length=2, max_length=120)
    requirement: str = Field(min_length=3, max_length=1200)
    hard_failure: bool
    status: AcceptanceCriterionStatus
    rationale: str = Field(min_length=3, max_length=1200)
    evidence_marker_ids: list[str] = Field(default_factory=list, max_length=24)
    source: Literal["deterministic", "direction_contract", "human_review"]


class TakeAcceptanceAssessment(StrictModel):
    id: str
    project_id: str
    take_id: str
    run_id: str
    work_order_sha256: str = Field(min_length=64, max_length=64)
    criteria: list[TakeAcceptanceCriterion] = Field(min_length=4, max_length=24)
    user_verdict: TakeUserVerdict
    user_reason: str | None = Field(default=None, max_length=1200)
    overall_status: TakeAcceptanceStatus
    created_at: datetime
    updated_at: datetime


class TasteEvidence(StrictModel):
    id: str
    project_id: str
    run_id: str
    take_id: str | None = None
    evidence_type: Literal["run_selection", "take_evaluation", "take_acceptance"]
    reason: str
    attributes: list[str] = Field(default_factory=list)
    created_at: datetime


class PersonalTasteEvidenceSource(StrictModel):
    evidence_id: str = Field(min_length=3, max_length=240)
    evidence_kind: Literal["take_evaluation", "take_comparison", "batch_selection"]
    project_id: str
    project_title: str = Field(min_length=1, max_length=240)
    take_id: str | None = None
    reason: str = Field(min_length=1, max_length=1200)
    score: int | None = Field(default=None, ge=1, le=5)
    favorite: bool | None = None
    created_at: datetime


class PersonalTasteSignal(StrictModel):
    id: str = Field(min_length=3, max_length=120)
    dimension: str = Field(min_length=2, max_length=120)
    title: str = Field(min_length=2, max_length=160)
    statement: str = Field(min_length=3, max_length=1200)
    status: Literal["ACTIVE", "MUTED", "EVIDENCE_ONLY"]
    confidence: Literal["LOW", "MEDIUM", "USER_CONFIRMED"]
    evidence_count: int = Field(ge=1)
    project_count: int = Field(ge=1)
    sources: list[PersonalTasteEvidenceSource] = Field(min_length=1, max_length=24)
    applied_to_new_runs: bool
    control_reason: str | None = Field(default=None, max_length=600)
    boundary: str = Field(min_length=3, max_length=1200)


class PersonalTasteProfile(StrictModel):
    version: Literal["personal-taste-profile-v1"] = "personal-taste-profile-v1"
    generated_at: datetime
    eligible_project_count: int = Field(ge=0)
    eligible_evidence_count: int = Field(ge=0)
    excluded_evidence_count: int = Field(ge=0)
    active_signal_count: int = Field(ge=0)
    signals: list[PersonalTasteSignal] = Field(default_factory=list, max_length=24)
    boundary: str = Field(min_length=3, max_length=1200)


class UpdatePersonalTasteSignalRequest(StrictModel):
    enabled: bool
    reason: str | None = Field(default=None, max_length=600)


class CreativeProject(StrictModel):
    schema_version: Literal[17] = 17
    id: str
    revision: int = Field(default=1, ge=1)
    status: ProjectStatus = "DRAFT"
    generation_status: GenerationStatus = "NOT_CONNECTED"
    created_at: datetime
    updated_at: datetime
    source: CreateProjectRequest
    source_assets: list[CreativeSourceAsset] = Field(default_factory=list, max_length=12)
    runs: list[DirectionRun] = Field(default_factory=list)
    selected_run_id: str | None = None
    generation_batches: list[GenerationBatch] = Field(default_factory=list)
    generation_jobs: list[GenerationJob] = Field(default_factory=list)
    takes: list[GenerationTake] = Field(default_factory=list)
    search_rounds: list[CreativeSearchRound] = Field(default_factory=list)
    audio_evidence: list[AudioEvidenceMarker] = Field(default_factory=list)
    take_acceptance: list[TakeAcceptanceAssessment] = Field(default_factory=list)
    taste_evidence: list[TasteEvidence] = Field(default_factory=list)
    take_comparisons: list[TakeComparisonEvidence] = Field(default_factory=list)
    lyric_translations: list[LyricTranslationArtifact] = Field(
        default_factory=list,
        max_length=100,
    )
    generation_reconciliations: list[GenerationReconciliationRecord] = Field(
        default_factory=list
    )


class ProjectSummary(StrictModel):
    """Small, user-facing project row; never sends the full aggregate graph."""

    id: str
    title: str
    # Keep the original title as user input.  The optional display title can
    # make imported filenames and blank-name drafts legible in the library.
    display_title: str | None = None
    status: ProjectStatus
    revision: int = Field(ge=1)
    created_at: datetime
    updated_at: datetime
    creation_mode: CreationMode
    intent: str
    target_duration_seconds: int = Field(gt=0)
    vocals: VocalMode
    run_count: int = Field(ge=0)
    take_count: int = Field(ge=0)
    source_count: int = Field(ge=0)
    selected_run_status: RunStatus | None = None
    latest_take_id: str | None = None
    cover_asset_id: str | None = None
    cover_filename: str | None = None


class TrashEntry(StrictModel):
    """Recoverable project deletion record."""

    id: str
    title: str
    deleted_at: datetime
    purge_at: datetime
    revision: int = Field(ge=1)
    run_count: int = Field(ge=0)
    take_count: int = Field(ge=0)
    has_external_submission: bool = False
    restore_available: bool = True


class DeletePreview(StrictModel):
    id: str
    title: str
    can_trash: bool
    can_purge: bool
    reason: str
    registered_media_count: int = Field(ge=0)
    external_submission_count: int = Field(ge=0)
    purge_warning: str


class HealthResponse(StrictModel):
    status: Literal["READY", "DEGRADED"] = "READY"
    service: Literal["ai-music-director"] = "ai-music-director"
    phase: Literal["MUSIC_INTELLIGENCE_AGENT"] = "MUSIC_INTELLIGENCE_AGENT"
    components: dict[str, str]


class MediaHealthEntry(StrictModel):
    project_id: str
    asset_id: str
    asset_type: Literal["creative_source", "take"]
    filename: str
    status: Literal[
        "READY",
        "MISSING",
        "SIZE_MISMATCH",
        "CHECKSUM_MISMATCH",
        "UNREADABLE",
    ]
    reason: str
    expected_size_bytes: int = Field(ge=1)
    observed_size_bytes: int | None = Field(default=None, ge=0)
    checksum_verified: bool


class MediaHealthReport(StrictModel):
    status: Literal["READY", "DEGRADED"]
    project_id: str | None = None
    checked_at: datetime
    checksum_verification: Literal["FULL", "SKIPPED"]
    entries: list[MediaHealthEntry]
    ready_count: int = Field(ge=0)
    degraded_count: int = Field(ge=0)


class AudioReviewCapability(StrictModel):
    adapter_id: str = Field(min_length=3, max_length=120)
    provider: str = Field(min_length=2, max_length=120)
    status: Literal["UNAVAILABLE", "UNVERIFIED", "BENCHMARK_FAILED", "READY"]
    benchmark_status: Literal["NOT_RUN", "FAILED", "PASSED"]
    supported_tasks: list[str] = Field(default_factory=list, max_length=12)
    checked_at: datetime
    boundary: str = Field(min_length=3, max_length=1200)


class CreationModeCapability(StrictModel):
    id: CreationMode
    label: str
    vocal_support: Literal["required", "optional", "forbidden"]
    planned_outputs: list[str]
    constraints: list[str]


class CapabilitiesResponse(StrictModel):
    input_modalities: list[str]
    agent_output_boundary: str
    audio_understanding: str
    music_generation: str
    modes: list[CreationModeCapability]


MusicModelProviderCapabilityStatus = Literal[
    "DOCUMENTED_AVAILABLE",
    "DOCUMENTED_AVAILABLE_OTHER_ROUTE",
    "DOCUMENTED_UNAVAILABLE",
    "UNKNOWN",
]
MusicModelProductSupportStatus = Literal[
    "AVAILABLE",
    "PROVIDER_ONLY",
    "GATED",
    "UNAVAILABLE",
]
MusicModelEvidenceGrade = Literal[
    "G0_UNKNOWN",
    "G1_DOCUMENTED",
    "G2_OFFLINE_CONTRACT",
    "G3_LIVE_PIPELINE",
    "G4_TASK_BENCHMARKED",
    "G5_USER_ACCEPTED",
]


class MusicModelAcceptedInput(StrictModel):
    input_key: str = Field(pattern=r"^[a-z0-9][a-z0-9_.-]{1,79}$")
    provider_field: str = Field(min_length=1, max_length=120)
    modality: Literal["text", "lyrics", "structured_plan", "control"]
    provider_capability_status: MusicModelProviderCapabilityStatus
    product_support_status: MusicModelProductSupportStatus
    evidence_grade: MusicModelEvidenceGrade
    boundary: str = Field(min_length=3, max_length=1200)


class MusicModelHardLimit(StrictModel):
    limit_key: str = Field(pattern=r"^[a-z0-9][a-z0-9_.-]{1,79}$")
    minimum: int | None = None
    maximum: int | None = None
    exact_value: int | str | bool | None = None
    unit: str = Field(min_length=1, max_length=40)
    scope: Literal["provider", "product"]
    enforcement: Literal[
        "provider_documented",
        "local_adapter",
        "post_generation_observed",
    ]
    evidence_grade: MusicModelEvidenceGrade
    boundary: str = Field(min_length=3, max_length=1200)

    @model_validator(mode="after")
    def limit_has_value_and_valid_range(self) -> "MusicModelHardLimit":
        if self.minimum is None and self.maximum is None and self.exact_value is None:
            raise ValueError("hard limit requires a range or exact value")
        if self.exact_value is not None and (
            self.minimum is not None or self.maximum is not None
        ):
            raise ValueError("hard limit cannot combine exact_value with a range")
        if (
            self.minimum is not None
            and self.maximum is not None
            and self.minimum > self.maximum
        ):
            raise ValueError("hard limit minimum cannot exceed maximum")
        return self


class MusicModelFieldProjection(StrictModel):
    direct: list[str] = Field(default_factory=list, max_length=40)
    compiled: list[str] = Field(default_factory=list, max_length=40)
    approximate: list[str] = Field(default_factory=list, max_length=40)
    unsupported: list[str] = Field(default_factory=list, max_length=40)

    @model_validator(mode="after")
    def projection_categories_do_not_overlap(self) -> "MusicModelFieldProjection":
        groups = {
            "direct": self.direct,
            "compiled": self.compiled,
            "approximate": self.approximate,
            "unsupported": self.unsupported,
        }
        seen: dict[str, str] = {}
        for group_name, values in groups.items():
            if len(values) != len(set(values)):
                raise ValueError(f"{group_name} fields must be unique")
            for value in values:
                previous = seen.get(value)
                if previous is not None:
                    raise ValueError(
                        f"field {value!r} appears in both {previous} and {group_name}"
                    )
                seen[value] = group_name
        return self


class MusicModelCapabilityEvidence(StrictModel):
    capability_key: str = Field(pattern=r"^[a-z0-9][a-z0-9_.-]{1,79}$")
    provider_capability_status: MusicModelProviderCapabilityStatus
    product_support_status: MusicModelProductSupportStatus
    evidence_grade: MusicModelEvidenceGrade
    boundary: str = Field(min_length=3, max_length=1200)


class MusicModelCurrentEvidence(StrictModel):
    evidence_id: str = Field(pattern=r"^[a-z0-9][a-z0-9_.-]{2,119}$")
    capability_keys: list[str] = Field(min_length=1, max_length=20)
    grade: MusicModelEvidenceGrade
    observed_at: datetime
    evidence_ref: str = Field(min_length=3, max_length=500)
    summary: str = Field(min_length=3, max_length=1200)
    boundary: str = Field(min_length=3, max_length=1200)

    @field_validator("capability_keys")
    @classmethod
    def capability_keys_are_unique(cls, value: list[str]) -> list[str]:
        if len(value) != len(set(value)):
            raise ValueError("capability_keys must be unique")
        return value

    @field_validator("observed_at")
    @classmethod
    def evidence_time_has_timezone(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("observed_at must include a timezone")
        return value


class MusicModelInputGuidance(StrictModel):
    prompt_strategy: list[str] = Field(min_length=1, max_length=20)
    high_value_materials: list[str] = Field(min_length=1, max_length=20)
    preserve_creative_space: list[str] = Field(min_length=1, max_length=20)
    avoid: list[str] = Field(min_length=1, max_length=20)


class MusicModelPassport(StrictModel):
    schema_version: Literal[1] = 1
    passport_version: str = Field(pattern=r"^[0-9]{4}-[0-9]{2}-[0-9]{2}\.[0-9]+$")
    provider: Literal["minimax", "elevenlabs"]
    model_id: Literal["music-3.0", "music_v2"]
    route_id: str = Field(pattern=r"^[a-z0-9][a-z0-9_.-]{2,119}$")
    route_summary: str = Field(min_length=3, max_length=500)
    provider_capability_status: MusicModelProviderCapabilityStatus
    product_support_status: MusicModelProductSupportStatus
    route_pipeline_evidence_grade: MusicModelEvidenceGrade
    route_pipeline_evidence_boundary: str = Field(min_length=3, max_length=1200)
    accepted_inputs: list[MusicModelAcceptedInput] = Field(min_length=1, max_length=12)
    hard_limits: list[MusicModelHardLimit] = Field(min_length=1, max_length=20)
    fields: MusicModelFieldProjection
    capabilities: list[MusicModelCapabilityEvidence] = Field(min_length=1, max_length=30)
    input_guidance: MusicModelInputGuidance
    prompt_compiler: str = Field(min_length=3, max_length=120)
    prompt_compiler_version: str = Field(min_length=1, max_length=120)
    rights_and_billing_gate: list[str] = Field(min_length=1, max_length=20)
    recommended_for: list[str] = Field(min_length=1, max_length=20)
    avoid_for: list[str] = Field(min_length=1, max_length=20)
    not_guaranteed: list[str] = Field(min_length=1, max_length=30)
    current_evidence: list[MusicModelCurrentEvidence] = Field(min_length=1, max_length=20)
    observed_at: datetime
    source_urls: list[str] = Field(min_length=1, max_length=20)

    @field_validator("observed_at")
    @classmethod
    def passport_time_has_timezone(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("observed_at must include a timezone")
        return value

    @field_validator("source_urls")
    @classmethod
    def source_urls_are_https_and_unique(cls, value: list[str]) -> list[str]:
        if len(value) != len(set(value)):
            raise ValueError("source_urls must be unique")
        if any(not url.startswith("https://") for url in value):
            raise ValueError("source_urls must use https")
        return value

    @model_validator(mode="after")
    def passport_keys_are_unique_and_evidence_is_bound(self) -> "MusicModelPassport":
        input_keys = [item.input_key for item in self.accepted_inputs]
        limit_keys = [item.limit_key for item in self.hard_limits]
        capability_keys = [item.capability_key for item in self.capabilities]
        for label, keys in (
            ("accepted input", input_keys),
            ("hard limit", limit_keys),
            ("capability", capability_keys),
        ):
            if len(keys) != len(set(keys)):
                raise ValueError(f"{label} keys must be unique")
        known_capabilities = set(capability_keys)
        for evidence in self.current_evidence:
            missing = set(evidence.capability_keys) - known_capabilities
            if missing:
                raise ValueError(
                    "current evidence references unknown capabilities: "
                    + ", ".join(sorted(missing))
                )
        return self


class MusicModelPassportRegistry(StrictModel):
    schema_version: Literal[1] = 1
    registry_version: str = Field(pattern=r"^[0-9]{4}-[0-9]{2}-[0-9]{2}\.[0-9]+$")
    observed_at: datetime
    evidence_scale: dict[MusicModelEvidenceGrade, str]
    passports: list[MusicModelPassport] = Field(min_length=1, max_length=20)

    @field_validator("observed_at")
    @classmethod
    def registry_time_has_timezone(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("observed_at must include a timezone")
        return value

    @model_validator(mode="after")
    def registry_contract_is_complete(self) -> "MusicModelPassportRegistry":
        expected_grades = {
            "G0_UNKNOWN",
            "G1_DOCUMENTED",
            "G2_OFFLINE_CONTRACT",
            "G3_LIVE_PIPELINE",
            "G4_TASK_BENCHMARKED",
            "G5_USER_ACCEPTED",
        }
        if set(self.evidence_scale) != expected_grades:
            raise ValueError("evidence_scale must define every grade exactly once")
        route_ids = [passport.route_id for passport in self.passports]
        if len(route_ids) != len(set(route_ids)):
            raise ValueError("route_id must be unique within one registry version")
        return self
