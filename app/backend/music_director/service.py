from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import re
from collections import Counter
from copy import deepcopy
from contextlib import nullcontext
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from decimal import Decimal, ROUND_CEILING
from pathlib import Path
from typing import BinaryIO
from uuid import uuid4

from pydantic import ValidationError

from .audio_assets import AudioAssetError, AudioAssetStore
from .audio_evidence import AudioEvidenceContractError, validate_audio_evidence_candidate
from .audio_qc import analyze_audio_qc
from .agent_engine import (
    AgentEngineUnavailableError,
    AgentStageError,
    OpenAIAgentEngine,
)
from .director import ENGINE_VERSION as HEURISTIC_ENGINE_VERSION
from .director import HeuristicMusicEngine
from .creative_search import (
    CreativeSearchContractError,
    create_search_round as build_search_round,
    role_search_context,
)
from .creative_search_quality import (
    MINIMUM_STRUCTURAL_DIFFERENCES,
    audit_search_round,
    declared_dimensions,
    integrate_search_hypotheses,
    projectable_dimensions_for_role,
)
from .creative_agent_engine import CreativeAgentEngine
from .deepseek_engine import DeepSeekAgentEngine
from .eleven_music_adapter import (
    ElevenMusicAdapter,
    ElevenMusicAmbiguousSubmissionError,
    ElevenMusicCredentialMissingError,
    ElevenMusicError,
    ElevenMusicInvalidResponseError,
    ElevenMusicRejectedError,
    ElevenMusicVerificationError,
)
from .generation import (
    ELEVEN_MUSIC_RATE_USD_PER_MINUTE,
    ELEVEN_EXECUTABLE_FROZEN_COMPILER_VERSIONS,
    GENERATION_COMPILER_VERSION,
    GenerationPreflightError,
    canonical_sha256,
)
from .generation_projection import (
    GenerationProjectionPreview,
    compile_generation_projection,
)
from .generation_route_evidence import (
    adapt_project_route_evidence,
    route_context_from_project,
    score_candidate_route,
)
from .minimax_generation import (
    MINIMAX_COMPILER_VERSION,
    MINIMAX_EXECUTABLE_FROZEN_COMPILER_VERSIONS,
)
from .minimax_music_adapter import (
    MiniMaxMusicAdapter,
    MiniMaxMusicAmbiguousSubmissionError,
    MiniMaxMusicAssetDownloadError,
    MiniMaxMusicCredentialMissingError,
    MiniMaxMusicError,
    MiniMaxMusicInvalidResponseError,
    MiniMaxMusicRejectedError,
    MiniMaxMusicVerificationError,
)
from .mureka_music_adapter import (
    MUREKA_COMPILER_VERSION,
    MUREKA_LEGACY_COMPILER_VERSION,
    MUREKA_MODEL_ID,
    MUREKA_PAID_OUTPUTS_PER_TASK,
    MurekaMusicAdapter,
    MurekaMusicAmbiguousSubmissionError,
    MurekaMusicAssetDownloadError,
    MurekaMusicAudioResult,
    MurekaMusicChoiceAudio,
    MurekaMusicCredentialMissingError,
    MurekaMusicError,
    MurekaMusicInvalidResponseError,
    MurekaMusicRecoveryRequiredError,
    MurekaMusicRejectedError,
    MurekaMusicVerificationError,
)
from .minimax_vision_adapter import MiniMaxVisionAdapter
from .minimax_m3_engine import MiniMaxM3AgentEngine
from .stable_audio_adapter import (
    STABLE_AUDIO_COMPILER_VERSION,
    STABLE_AUDIO_LEGACY_COMPILER_VERSION,
    STABLE_AUDIO_MODEL_ID,
    StableAudioAdapter,
    StableAudioAmbiguousSubmissionError,
    StableAudioCredentialMissingError,
    StableAudioError,
    StableAudioInvalidResponseError,
    StableAudioRejectedError,
    StableAudioVerificationError,
)
from .sunoapi_adapter import (
    SUNOAPI_COMPILER_VERSION,
    SUNOAPI_LEGACY_COMPILER_VERSION,
    SunoApiAdapter,
    SunoApiAmbiguousSubmissionError,
    SunoApiAssetDownloadError,
    SunoApiCredentialMissingError,
    SunoApiError,
    SunoApiGenerationResult,
    SunoApiInvalidResponseError,
    SunoApiLyricsEvidenceError,
    SunoApiRecoveryRequiredError,
    SunoApiRejectedError,
    SunoApiTimestampedLyrics,
    SunoApiTrackAudio,
    SunoApiVerificationError,
)
from .suno_lyrics_fidelity import (
    LyricsFidelityInputError,
    compare_suno_lyrics,
)
from .media_health import audit_registered_file
from .music_quality import assess_music_quality
from .lyrics_translation import (
    LyricsTranslationContractError,
    generate_translation,
    is_english_song_plan,
    lyric_source_records,
    lyrics_source_sha256,
    reuse_translation,
    song_plan_sha256,
)
from .release_package import (
    ReleasePackageArtifact,
    ReleasePackageError,
    build_release_package as build_release_zip,
)
from .revision_source import source_for_user_revision
from .revision_manifest import (
    RevisionManifestNoEffectError,
    build_change_manifest,
    interpret_user_revision,
)
from .creative_skill_packs import (
    select_creative_skill_packs,
    validate_skill_pack_outputs,
)
from .generation_reconciliation import (
    GenerationReconciliationError,
    GenerationReconciliationRecord,
    UnknownSubmissionReconciliation,
    assert_manual_reconciliation_take_lineage,
    build_manual_reconciliation_record,
    build_no_result_reconciliation_record,
    build_unknown_submission_reconciliation,
    manual_reconciliation_take_fields,
    reject_unknown_submission_blind_retry,
)
from .models import (
    AssessTakeRequest,
    AgentRunBudgetPolicy,
    AgentRunBudgetPolicyV2,
    AnalyzeCreativeSourceRequest,
    AutonomousGenerationPreview,
    AutonomousGenerationPreviewRequest,
    AudioEvidenceMarker,
    AudioQcReport,
    AudioSourceRightsBasis,
    BindSunoApiTaskIdRequest,
    ChangeManifest,
    CreateGenerationJobRequest,
    CreateAudioEvidenceRequest,
    ConfirmGenerationBatchRequest,
    CreateProjectRequest,
    ConfirmGenerationRequest,
    CreateRunRevisionRequest,
    CreateUserRevisionRequest,
    CreateSearchRoundRequest,
    CreativeSourceAsset,
    CreativeSourceFidelity,
    CreativeSourceSemanticAnalysis,
    CreativeSourceUse,
    Critique,
    CriticRevisionBasis,
    CreativeProject,
    CreativeSearchRound,
    DirectionRunPreflight,
    DirectionRun,
    EvaluateTakeRequest,
    FeedbackInterpretation,
    ExecuteGenerationJobRequest,
    GenerationJob,
    GenerationJobError,
    GenerationBatch,
    GenerationBatchContinuationAuthorization,
    GenerationBatchPreview,
    GenerationBatchPreviewRequest,
    GenerationBatchRouteBinding,
    GenerationBatchRoutePreview,
    GenerationProjectionRequest,
    GenerationRouteDecision,
    GenerationRouteCandidateEvidence,
    ProviderBenchmarkSample,
    ProviderBenchmarkSnapshot,
    GenerationQuote,
    GenerationTake,
    LyricTranslationArtifact,
    MediaHealthEntry,
    MediaHealthReport,
    DeletePreview,
    PersonalTasteProfile,
    ProjectSummary,
    TrashEntry,
    RunError,
    RunQualityReview,
    RunRecovery,
    SearchBudgetPolicy,
    SearchBudgetUsage,
    SearchRole,
    SearchRoleExecution,
    SelectGenerationBatchTakeRequest,
    SelectRunRequest,
    ResumeGenerationBatchRequest,
    RunPreflightRequest,
    RunPreflightConfirmation,
    RunRevisionPreflightRequest,
    UserRevisionBasis,
    UserRevisionEffect,
    UserRevisionPreflightRequest,
    RetryGenerationVerificationRequest,
    RevalidateQuarantinedAudioRequest,
    ReleasePackageRequest,
    StageBudgetForecast,
    StageFailureCapsule,
    StartRunRequest,
    SunoLyricsFidelityReport,
    SunoTimestampedLyricSegment,
    TasteEvidence,
    TaskGraphNode,
    TakeEvaluation,
    TakeAcceptanceAssessment,
    UpdateProjectRequest,
    UpdateAudioEvidenceRequest,
    UpdateCreativeSourceRequest,
    UpdatePersonalTasteSignalRequest,
)
from .voice_profiles import VoiceProfile, VoiceProfileStore
from .personal_brain import (
    PersonalTasteControlStore,
    build_personal_taste_profile,
    work_order_context_from_profile,
)
from .quality import (
    QualityGateError,
    contains_artist_identity_imitation,
    contains_named_existing_work_reference,
    validate_direction_outputs,
)
from .lyrics_contract import lyric_edit_marker_text, parse_lyrics_seed
from .repository import JsonProjectRepository
from .reference_audio import (
    MAX_REFERENCE_AUDIO_ASSETS,
    ReferenceAudioError,
    ReferenceAudioStore,
)
from .provider_verification import (
    ProviderVerificationEvidence,
    ProviderVerificationEvidenceStore,
)
from .source_assets import (
    DuplicateSourceAssetError,
    MAX_SOURCE_ASSETS,
    SourceAssetError,
    SourceAssetStore,
)


def _user_revision_basis_context_dump(basis: UserRevisionBasis) -> dict[str, object]:
    """Keep the frozen context shape stable for revisions created pre-template."""

    payload = basis.model_dump(mode="json")
    if basis.lyrics_edit_template is None:
        payload.pop("lyrics_edit_template", None)
    return payload
from .take_acceptance import TakeAcceptanceContractError, build_take_acceptance
from .take_comparison import (
    CreateTakeComparisonRequest,
    TakeComparisonContractError,
    TakeComparisonEvidence,
    build_take_comparison_evidence,
)
from .take_feedback import (
    TakeFeedbackContractError,
    TakeFeedbackJointRevisionBasis,
    TakeFeedbackProposal,
    TakeFeedbackRevisionBasis,
    TakeFeedbackSelection,
    assert_take_feedback_joint_basis_integrity,
    build_take_feedback_proposal,
    combine_take_feedback_revision_basis,
    select_take_feedback_experiment,
    selected_experiment_instruction,
)
from .work_order import (
    STRUCTURAL_REPAIRS_PER_STAGE,
    TRANSIENT_RETRIES_PER_STAGE,
    build_agent_capability_graph as build_task_graph,
    build_creative_contract,
    build_work_order,
    creative_contract_sha256,
    work_order_sha256,
)


logger = logging.getLogger(__name__)


READ_ONLY_VERIFICATION_RETRY_CODES = frozenset(
    {
        "VERIFICATION_NETWORK_ERROR",
        "VERIFICATION_PROVIDER_ERROR",
        "VERIFICATION_UNEXPECTED_STATUS",
        "VERIFICATION_INVALID_RESPONSE",
        "ACCESS_VERIFICATION_FAILED",
    }
)


EXECUTABLE_ELEVEN_COMPILER_VERSIONS = ELEVEN_EXECUTABLE_FROZEN_COMPILER_VERSIONS
EXECUTABLE_MINIMAX_COMPILER_VERSIONS = (
    MINIMAX_EXECUTABLE_FROZEN_COMPILER_VERSIONS
)
EXECUTABLE_MUREKA_COMPILER_VERSIONS = frozenset(
    {MUREKA_LEGACY_COMPILER_VERSION, MUREKA_COMPILER_VERSION}
)
EXECUTABLE_STABLE_AUDIO_COMPILER_VERSIONS = frozenset(
    {STABLE_AUDIO_LEGACY_COMPILER_VERSION, STABLE_AUDIO_COMPILER_VERSION}
)
EXECUTABLE_SUNOAPI_COMPILER_VERSIONS = frozenset(
    {SUNOAPI_LEGACY_COMPILER_VERSION, SUNOAPI_COMPILER_VERSION}
)

LOCAL_QUARANTINE_REVALIDATION_ADAPTERS = frozenset(
    {"eleven_music", "minimax_music", "stable_audio"}
)
LOCAL_QUARANTINE_REVALIDATION_ERROR_CODES = frozenset(
    {"PHYSICAL_AUDIO_VALIDATION_FAILED", "PROVIDER_DURATION_METADATA_MISMATCH"}
)
MUREKA_MAX_SUPPORTED_DURATION_MS = 600_000


class ProjectRevisionConflictError(RuntimeError):
    pass


class RunNotFoundError(LookupError):
    pass


class RunConflictError(RuntimeError):
    pass


class RunPreflightConflictError(RuntimeError):
    pass


class SearchRoundNotFoundError(LookupError):
    pass


class SearchRoundConflictError(RuntimeError):
    pass


class InvalidRunStateError(RuntimeError):
    pass


class UserRevisionNoEffectError(RuntimeError):
    """A user-directed plan revision did not change the requested text surface."""

    def __init__(self, message: str, *, error_code: str = "USER_REVISION_NOT_APPLIED"):
        super().__init__(message)
        self.error_code = error_code


class TakeNotFoundError(LookupError):
    pass


class SourceAssetNotFoundError(LookupError):
    pass


class SourceAnalysisConflictError(RuntimeError):
    pass


class AudioEvidenceNotFoundError(LookupError):
    pass


class DuplicateAudioError(RuntimeError):
    pass


class GenerationJobNotFoundError(LookupError):
    pass


class ProjectTrashConflictError(RuntimeError):
    pass


class PersonalTasteSignalNotFoundError(LookupError):
    pass


class GenerationJobConflictError(RuntimeError):
    pass


class GenerationCandidateIncompatibleError(GenerationJobConflictError):
    """One provider projection is unsafe; autonomous routing may try another."""

    def __init__(self, message: str, *, code: str) -> None:
        super().__init__(message)
        self.code = code


class GenerationProviderUnavailableError(RuntimeError):
    pass


_GENERATION_ROUTE_LABELS = {
    "eleven_music": "Eleven Music",
    "minimax_music": "MiniMax",
    "mureka_music": "Mureka",
    "stable_audio": "Stable Audio",
    "sunoapi_org": "Suno",
}


def _direct_generation_route_failure(
    incompatible: list[tuple[str, str]],
) -> str:
    """Explain a zero-call routing failure without blaming the composition."""

    compiler_failures: list[str] = []
    true_boundaries: list[str] = []
    for adapter, code in incompatible:
        label = _GENERATION_ROUTE_LABELS.get(adapter, adapter)
        if (
            "PROJECTION_LOSS" in code
            or "PROMPT_BUDGET" in code
            or "STYLE_LIMIT" in code
        ):
            compiler_failures.append(label)
            continue
        if code == "STABLE_AUDIO_VOCAL_UNSUPPORTED":
            true_boundaries.append("Stable Audio 不支持完整人声歌")
            continue
        true_boundaries.append(f"{label} 不支持当前方案")

    clauses = ["没有提交，也没有扣费。"]
    if compiler_failures:
        clauses.append(
            "、".join(dict.fromkeys(compiler_failures))
            + " 的提示词编译失败；这是系统问题，作品无需修改。"
        )
    if true_boundaries:
        clauses.append("；".join(dict.fromkeys(true_boundaries)) + "。")
    clauses.append(
        "系统会自动处理可压缩的信息；只有模型真的不支持人声、语言或时长时，才需要改作品。"
    )
    return "".join(clauses)


@dataclass(frozen=True)
class _SunoApiPreservation:
    take_ids: tuple[str, ...] = ()
    provider_output_ids: tuple[str, ...] = ()
    quarantine_paths: tuple[str, ...] = ()


@dataclass(frozen=True)
class _MurekaPreservation:
    take_ids: tuple[str, ...] = ()
    provider_output_ids: tuple[str, ...] = ()
    quarantine_paths: tuple[str, ...] = ()


class MusicDirectorService:
    RUN_PREFLIGHT_TTL = timedelta(minutes=15)

    def __init__(
        self,
        repository: JsonProjectRepository,
        heuristic_engine: HeuristicMusicEngine | None = None,
        openai_engine: OpenAIAgentEngine | None = None,
        deepseek_engine: DeepSeekAgentEngine | None = None,
        minimax_m3_engine: MiniMaxM3AgentEngine | None = None,
        creative_agent_engine: CreativeAgentEngine | None = None,
        audio_store: AudioAssetStore | None = None,
        source_store: SourceAssetStore | None = None,
        reference_audio_store: ReferenceAudioStore | None = None,
        eleven_music_adapter: ElevenMusicAdapter | None = None,
        minimax_music_adapter: MiniMaxMusicAdapter | None = None,
        minimax_vision_adapter: MiniMaxVisionAdapter | None = None,
        mureka_music_adapter: MurekaMusicAdapter | None = None,
        stable_audio_adapter: StableAudioAdapter | None = None,
        sunoapi_adapter: SunoApiAdapter | None = None,
        provider_verification_store: ProviderVerificationEvidenceStore | None = None,
        personal_taste_control_store: PersonalTasteControlStore | None = None,
        voice_profile_store: VoiceProfileStore | None = None,
    ):
        self.repository = repository
        self.heuristic_engine = heuristic_engine or HeuristicMusicEngine()
        self.openai_engine = openai_engine or OpenAIAgentEngine()
        self.deepseek_engine = deepseek_engine or DeepSeekAgentEngine()
        self.minimax_m3_engine = minimax_m3_engine or MiniMaxM3AgentEngine()
        self.creative_agent_engine = creative_agent_engine or CreativeAgentEngine(
            primary=self.minimax_m3_engine,
            fallback=self.deepseek_engine,
        )
        self.agent_engines = {
            "openai": self.openai_engine,
            "deepseek": self.deepseek_engine,
            "minimax_m3": self.minimax_m3_engine,
            "creative_agent": self.creative_agent_engine,
        }
        self._lyrics_translation_locks: dict[tuple[str, str], asyncio.Lock] = {}
        self._repository_integrity_status = "NOT_CHECKED"
        # /api/health must stay a cheap process/readiness probe.  A full media
        # audit parses every registered audio file and remains available via
        # /api/media-health; health only reports the latest explicit audit.
        self._last_registered_media_audit_status: str | None = None
        self.audio_store = audio_store or AudioAssetStore(repository.root.parent / "audio")
        self.source_store = source_store or SourceAssetStore(repository.root.parent / "sources")
        self.reference_audio_store = reference_audio_store or ReferenceAudioStore(
            repository.root.parent / "sources"
        )
        self.eleven_music_adapter = eleven_music_adapter or ElevenMusicAdapter()
        self.eleven_music_verification = None
        self.minimax_music_adapter = minimax_music_adapter or MiniMaxMusicAdapter()
        self.minimax_music_verification = None
        self.mureka_music_adapter = mureka_music_adapter or MurekaMusicAdapter()
        self.mureka_music_verification = None
        self.stable_audio_adapter = stable_audio_adapter or StableAudioAdapter()
        self.stable_audio_verification = None
        self.sunoapi_adapter = sunoapi_adapter or SunoApiAdapter()
        self.sunoapi_verification = None
        self.provider_verification_store = (
            provider_verification_store
            or ProviderVerificationEvidenceStore(
                repository.root.parent / "provider-verification-evidence.json"
            )
        )
        self.personal_taste_control_store = (
            personal_taste_control_store
            or PersonalTasteControlStore(
                repository.root / "_brain" / "personal-taste-controls.json"
            )
        )
        self.voice_profile_store = voice_profile_store or VoiceProfileStore(
            repository.root.parent / "voice-profiles.json"
        )
        # Keep the legacy adapter injectable for historical tests and frozen
        # evidence. Production source analysis now uses the same MiniMax-M3
        # model as the creative Agent primary.
        self.minimax_vision_adapter = minimax_vision_adapter
        self.source_multimodal_adapter = minimax_vision_adapter or self.minimax_m3_engine
        self._source_analysis_lock = asyncio.Lock()

    def list_voice_profiles(self) -> list[VoiceProfile]:
        return [profile for profile in self.voice_profile_store.list() if profile.status == "ACTIVE"]

    async def create_mureka_voice_profile(
        self,
        *,
        name: str,
        sample_filename: str,
        sample_bytes: bytes,
        rights_confirmed: bool,
    ) -> VoiceProfile:
        if not rights_confirmed:
            raise ValueError("创建声音前必须确认你拥有录音和声音的使用权")
        if not name.strip():
            raise ValueError("请给这个声音起一个名字")
        if len(sample_bytes) > 10 * 1024 * 1024:
            raise ValueError("声音样本必须小于 10 MB")
        suffix = Path(sample_filename).suffix.lower()
        if suffix not in {".mp3", ".m4a"}:
            raise ValueError("声音样本请使用 MP3 或 M4A")
        provider_voice_id = await self.mureka_music_adapter.clone_vocal(
            sample_filename=sample_filename,
            sample_bytes=sample_bytes,
            description=name,
        )
        return self.voice_profile_store.add(
            name=name,
            provider_voice_id=provider_voice_id,
            sample_filename=sample_filename,
            sample_bytes=sample_bytes,
            rights_confirmed=rights_confirmed,
        )

    def revoke_voice_profile(self, profile_id: str) -> VoiceProfile:
        return self.voice_profile_store.remove(profile_id)

    def validate_voice_profile_for_source(self, profile_id: str | None) -> None:
        if profile_id is None:
            return
        profile = self.voice_profile_store.get(profile_id)
        if profile is None or profile.status != "ACTIVE":
            raise ValueError("选择的声音不存在或已停用")
        if profile.provider != "mureka":
            raise ValueError("当前保存的声音只能用于其对应的音乐服务")

    def personal_taste_profile(self) -> PersonalTasteProfile:
        return build_personal_taste_profile(
            self.repository.list(),
            controls=self.personal_taste_control_store.load(),
        )

    def update_personal_taste_signal(
        self,
        signal_id: str,
        request: UpdatePersonalTasteSignalRequest,
    ) -> PersonalTasteProfile:
        profile = self.personal_taste_profile()
        if not any(signal.id == signal_id for signal in profile.signals):
            raise PersonalTasteSignalNotFoundError(signal_id)
        self.personal_taste_control_store.set(
            signal_id,
            enabled=request.enabled,
            reason=request.reason,
        )
        return self.personal_taste_profile()

    def _personalize_work_order(
        self,
        work_order,
        request: CreateProjectRequest | None = None,
    ):
        """Add only active, user-correctable listening preferences to a new order."""

        preferences, evidence = work_order_context_from_profile(
            self.personal_taste_profile(),
            preference_capacity=max(0, 24 - len(work_order.soft_preferences)),
            evidence_capacity=max(0, 20 - len(work_order.evidence)),
            request=request,
        )
        if not preferences or not evidence:
            return work_order
        return work_order.model_copy(
            update={
                "soft_preferences": [*work_order.soft_preferences, *preferences],
                "evidence": [*work_order.evidence, *evidence],
            }
        )

    def create_project(self, request: CreateProjectRequest) -> CreativeProject:
        self.validate_voice_profile_for_source(request.voice_profile_id)
        now = datetime.now(timezone.utc)
        project = CreativeProject(
            id=str(uuid4()),
            status="DRAFT",
            generation_status="NOT_CONNECTED",
            created_at=now,
            updated_at=now,
            source=request,
        )
        return self.repository.save(project)

    def update_project(self, project_id: str, request: UpdateProjectRequest) -> CreativeProject:
        self.validate_voice_profile_for_source(request.source.voice_profile_id)
        def update(project: CreativeProject) -> CreativeProject:
            if project.revision != request.expected_revision:
                raise ProjectRevisionConflictError(
                    f"expected revision {request.expected_revision}, found {project.revision}"
                )
            project.source = request.source
            project.revision += 1
            project.status = "DRAFT"
            project.selected_run_id = None
            project.updated_at = datetime.now(timezone.utc)
            return project

        return self.repository.mutate(project_id, update)

    def add_source_asset(
        self,
        project_id: str,
        *,
        filename: str,
        content: bytes,
        media_type: str | None,
        creative_use: CreativeSourceUse,
        fidelity: CreativeSourceFidelity,
        user_note: str | None,
    ) -> CreativeSourceAsset:
        """Persist one source, then atomically attach it as a new project revision."""

        project = self.repository.get(project_id)
        if len(project.source_assets) >= MAX_SOURCE_ASSETS:
            raise SourceAssetError("project already has the maximum of 12 creative sources")
        digest = self.source_store.sha256(content)
        if any(asset.sha256 == digest for asset in project.source_assets):
            raise DuplicateSourceAssetError("this creative source is already attached to the project")
        asset = self.source_store.store(
            project_id=project.id,
            revision_added=project.revision + 1,
            filename=filename,
            content=content,
            declared_media_type=media_type,
            creative_use=creative_use,
            fidelity=fidelity,
            user_note=user_note,
        )

        def attach(latest: CreativeProject) -> CreativeSourceAsset:
            if latest.revision != project.revision:
                raise ProjectRevisionConflictError(
                    "project changed while the creative source was being stored"
                )
            if len(latest.source_assets) >= MAX_SOURCE_ASSETS:
                raise SourceAssetError("project already has the maximum of 12 creative sources")
            if any(existing.sha256 == asset.sha256 for existing in latest.source_assets):
                raise DuplicateSourceAssetError(
                    "this creative source is already attached to the project"
                )
            latest.source_assets.append(asset)
            latest.revision += 1
            latest.status = "DRAFT"
            latest.selected_run_id = None
            latest.updated_at = asset.created_at
            return asset

        try:
            return self.repository.mutate(project_id, attach)
        except Exception:
            self.source_store.remove(asset.relative_path)
            raise

    def add_reference_audio_source(
        self,
        project_id: str,
        *,
        filename: str,
        content: bytes,
        rights_basis: AudioSourceRightsBasis,
        borrow_intent: str,
        avoid_intent: str | None,
        user_note: str | None,
    ) -> CreativeSourceAsset:
        """Persist reference audio as evidence, never as a generated Take."""

        project = self.repository.get(project_id)
        audio_count = sum(asset.kind == "audio" for asset in project.source_assets)
        if len(project.source_assets) >= MAX_SOURCE_ASSETS:
            raise ReferenceAudioError("project already has the maximum of 12 creative sources")
        if audio_count >= MAX_REFERENCE_AUDIO_ASSETS:
            raise ReferenceAudioError("project already has the maximum of 3 reference audio sources")
        digest = self.reference_audio_store.sha256(content)
        if any(asset.sha256 == digest for asset in project.source_assets):
            raise DuplicateSourceAssetError("this creative source is already attached to the project")
        asset = self.reference_audio_store.store(
            project_id=project.id,
            revision_added=project.revision + 1,
            filename=filename,
            content=content,
            rights_basis=rights_basis,
            borrow_intent=borrow_intent,
            avoid_intent=avoid_intent,
            user_note=user_note,
        )

        def attach(latest: CreativeProject) -> CreativeSourceAsset:
            if latest.revision != project.revision:
                raise ProjectRevisionConflictError(
                    "project changed while the reference audio was being stored"
                )
            if len(latest.source_assets) >= MAX_SOURCE_ASSETS:
                raise ReferenceAudioError("project already has the maximum of 12 creative sources")
            if sum(item.kind == "audio" for item in latest.source_assets) >= MAX_REFERENCE_AUDIO_ASSETS:
                raise ReferenceAudioError(
                    "project already has the maximum of 3 reference audio sources"
                )
            if any(item.sha256 == asset.sha256 for item in latest.source_assets):
                raise DuplicateSourceAssetError(
                    "this creative source is already attached to the project"
                )
            latest.source_assets.append(asset)
            latest.revision += 1
            latest.status = "DRAFT"
            latest.selected_run_id = None
            latest.updated_at = asset.created_at
            return asset

        try:
            return self.repository.mutate(project_id, attach)
        except Exception:
            self.reference_audio_store.remove(asset.relative_path)
            raise

    def update_source_asset(
        self,
        project_id: str,
        asset_id: str,
        request: UpdateCreativeSourceRequest,
    ) -> CreativeSourceAsset:
        now = datetime.now(timezone.utc)

        def update(project: CreativeProject) -> CreativeSourceAsset:
            if project.revision != request.expected_revision:
                raise ProjectRevisionConflictError(
                    f"expected revision {request.expected_revision}, found {project.revision}"
                )
            for index, asset in enumerate(project.source_assets):
                if asset.id != asset_id:
                    continue
                if asset.kind == "audio" and (
                    request.creative_use != "sonic_reference"
                    or request.fidelity != "open_interpretation"
                ):
                    raise ReferenceAudioError(
                        "reference audio must keep its reference-only creative contract"
                    )
                changed = asset.model_copy(
                    update={
                        "creative_use": request.creative_use,
                        "fidelity": request.fidelity,
                        "user_note": request.user_note,
                        "active": request.active,
                    }
                )
                project.source_assets[index] = changed
                project.revision += 1
                project.status = "DRAFT"
                project.selected_run_id = None
                project.updated_at = now
                return changed
            raise SourceAssetNotFoundError(asset_id)

        return self.repository.mutate(project_id, update)

    def read_source_asset(
        self,
        project_id: str,
        asset_id: str,
    ) -> tuple[CreativeSourceAsset, bytes]:
        project = self.repository.get(project_id)
        for asset in project.source_assets:
            if asset.id == asset_id:
                if asset.kind == "audio":
                    return asset, self.reference_audio_store.read_verified(asset)
                return asset, self.source_store.read_verified(asset)
        raise SourceAssetNotFoundError(asset_id)

    async def analyze_source_asset(
        self,
        project_id: str,
        asset_id: str,
        request: AnalyzeCreativeSourceRequest,
    ) -> CreativeSourceAsset:
        """Run one explicit MiniMax source analysis and persist immutable evidence."""

        async with self._source_analysis_lock:
            project = self.repository.get(project_id)
            if project.revision != request.expected_revision:
                raise ProjectRevisionConflictError(
                    f"expected revision {request.expected_revision}, found {project.revision}"
                )
            asset = next((item for item in project.source_assets if item.id == asset_id), None)
            if asset is None:
                raise SourceAssetNotFoundError(asset_id)
            if asset.kind != "image":
                raise SourceAnalysisConflictError("only image sources can use MiniMax-M3 analysis")
            if asset.analysis_status == "READY_MULTIMODAL":
                raise SourceAnalysisConflictError(
                    "this image already has MiniMax visual evidence; automatic re-analysis is disabled"
                )
            if asset.analysis_status != "NEEDS_MULTIMODAL_ANALYSIS":
                raise SourceAnalysisConflictError("this source is not ready for visual analysis")

            image_bytes = self.source_store.read_verified(asset)
            result = await self.source_multimodal_adapter.analyze(
                image_bytes=image_bytes,
                media_type=asset.media_type,
                prompt=request.prompt,
            )
            semantic_analysis = CreativeSourceSemanticAnalysis(
                provider=result.provider,
                capability_id=result.capability_id,
                adapter_version=result.adapter_version,
                endpoint=result.endpoint,
                source_sha256=asset.sha256,
                prompt=result.prompt,
                content=result.content,
                content_sha256=hashlib.sha256(result.content.encode("utf-8")).hexdigest(),
                trace_id=result.trace_id,
                analyzed_at=result.analyzed_at,
                evidence_boundary=(
                    f"{result.provider} analyzed the exact checksummed image. Its output is model-generated "
                    "visual evidence, not ground truth, user intent, copyright clearance, or proof that a musical "
                    "interpretation is correct. The creative Agent may consume this text only as attributed evidence."
                ),
            )

            def attach_analysis(latest: CreativeProject) -> CreativeSourceAsset:
                for index, latest_asset in enumerate(latest.source_assets):
                    if latest_asset.id != asset_id:
                        continue
                    if latest_asset.sha256 != asset.sha256:
                        raise SourceAnalysisConflictError(
                            "source changed before visual evidence could be saved"
                        )
                    if latest_asset.analysis_status == "READY_MULTIMODAL":
                        raise SourceAnalysisConflictError(
                            "this image already has MiniMax visual evidence"
                        )
                    changed = latest_asset.model_copy(
                        update={
                            "analysis_status": "READY_MULTIMODAL",
                            "analysis_boundary": semantic_analysis.evidence_boundary,
                            "semantic_analysis": semantic_analysis,
                        }
                    )
                    latest.source_assets[index] = changed
                    latest.revision += 1
                    latest.status = "DRAFT"
                    latest.selected_run_id = None
                    latest.updated_at = result.analyzed_at
                    return changed
                raise SourceAssetNotFoundError(asset_id)

            return self.repository.mutate(project_id, attach_analysis)

    def preview_run(
        self,
        project_id: str,
        request: RunPreflightRequest,
    ) -> DirectionRunPreflight:
        """Compile the exact direction contract without persisting or calling a Provider."""

        project = self.repository.get(project_id)
        active_sources = [asset for asset in project.source_assets if asset.active]
        self._assert_observable_source(project, active_sources)
        compiled_at = datetime.now(timezone.utc)
        agent_engine = self.agent_engines.get(request.engine)
        model = request.model or (agent_engine.model if agent_engine else None)
        engine_version = (
            HEURISTIC_ENGINE_VERSION
            if request.engine == "heuristic"
            else agent_engine.engine_version
        )
        engine_availability = "READY" if agent_engine is None else agent_engine.availability()
        runtime_status = (
            "CONFIGURED_UNVERIFIED"
            if agent_engine is not None and engine_availability == "READY"
            else engine_availability
        )
        task_graph = build_task_graph(project.source, active_sources)
        work_order = build_work_order(
            project.source,
            active_sources,
            source_revision=project.revision,
            engine=request.engine,
            model=model,
            task_graph=task_graph,
            max_total_tokens=request.max_total_tokens,
            created_at=compiled_at,
            contract_version="v2",
        )
        work_order = self._personalize_work_order(work_order, project.source)
        work_order_hash = work_order_sha256(work_order)
        active_source_ids = [asset.id for asset in active_sources]
        preflight_id = self._run_preflight_id(
            project_id=project.id,
            source_revision=project.revision,
            active_source_ids=active_source_ids,
            engine=request.engine,
            engine_version=engine_version,
            model=model,
            work_order_sha256_value=work_order_hash,
            compiled_at=compiled_at,
        )
        return DirectionRunPreflight(
            preflight_id=preflight_id,
            project_id=project.id,
            source_revision=project.revision,
            active_source_ids=active_source_ids,
            engine=request.engine,
            engine_version=engine_version,
            model=model,
            runtime_status=runtime_status,
            execution_available=engine_availability in {"READY", "TEST_RUNNER"},
            task_graph=task_graph,
            planned_stages=[
                node.label
                for node in task_graph
                if node.kind == "agent" and node.selected
            ],
            work_order=work_order,
            work_order_sha256=work_order_hash,
            budget_policy=work_order.budget_boundary,
            compiled_at=compiled_at,
            expires_at=compiled_at + self.RUN_PREFLIGHT_TTL,
            effect_boundary=(
                "零外部调用预检：没有创建 Run、没有提交模型请求、没有消耗 Token，"
                "也没有授权 Eleven Music、MiniMax Music 或任何外部工具。"
            ),
        )

    def create_run(self, project_id: str, request: StartRunRequest) -> DirectionRun:
        agent_engine = self.agent_engines.get(request.engine)
        if agent_engine is not None:
            engine = agent_engine
            availability = engine.availability()
            if availability not in {"READY", "TEST_RUNNER"}:
                raise AgentEngineUnavailableError(availability)

        admission = self.repository.global_agent_lock() if agent_engine else nullcontext()
        with admission:
            if agent_engine is not None:
                if self._has_active_agent_run():
                    raise RunConflictError("another model-agent run is already active")
                if self._has_active_search_round():
                    raise RunConflictError("a Creative Search round is currently running")

            def append_run(project: CreativeProject) -> DirectionRun:
                active_sources = [asset for asset in project.source_assets if asset.active]
                self._assert_observable_source(project, active_sources)
                skill_packs = select_creative_skill_packs(project.source)
                now = datetime.now(timezone.utc)
                model = request.model or (agent_engine.model if agent_engine else None)
                task_graph = build_task_graph(project.source, active_sources)
                work_order_created_at = (
                    request.preflight.compiled_at.astimezone(timezone.utc)
                    if request.preflight is not None
                    else now
                )
                work_order = build_work_order(
                    project.source,
                    active_sources,
                    source_revision=project.revision,
                    engine=request.engine,
                    model=model,
                    task_graph=task_graph,
                    max_total_tokens=request.max_total_tokens,
                    created_at=work_order_created_at,
                    contract_version="v2",
                )
                work_order = self._personalize_work_order(work_order, project.source)
                work_order_hash = work_order_sha256(work_order)
                creative_contract = build_creative_contract(project.source, active_sources, work_order)
                creative_contract_hash = creative_contract_sha256(creative_contract)
                engine_version = (
                    HEURISTIC_ENGINE_VERSION
                    if request.engine == "heuristic"
                    else agent_engine.engine_version
                )
                if request.preflight is not None:
                    self._validate_run_preflight(
                        confirmation=request.preflight,
                        project_id=project.id,
                        source_revision=project.revision,
                        active_source_ids=[asset.id for asset in active_sources],
                        engine=request.engine,
                        engine_version=engine_version,
                        model=model,
                        work_order_sha256_value=work_order_hash,
                        now=now,
                    )
                run = DirectionRun(
                    id=str(uuid4()),
                    project_id=project.id,
                    source_revision=project.revision,
                    engine=request.engine,
                    engine_version=engine_version,
                    model=model,
                    status="QUEUED",
                    current_stage="queued",
                    planned_stages=[
                        node.label
                        for node in task_graph
                        if node.kind == "agent" and node.selected
                    ],
                    task_graph=task_graph,
                    work_order=work_order,
                    work_order_sha256=work_order_hash,
                    creative_contract=creative_contract,
                    creative_contract_sha256=creative_contract_hash,
                    budget_policy=work_order.budget_boundary,
                    source_snapshot=project.source.model_copy(deep=True),
                    source_asset_snapshot=[
                        asset.model_copy(deep=True) for asset in active_sources
                    ],
                    creative_skill_packs=skill_packs,
                    created_at=now,
                )
                project.runs.append(run)
                project.updated_at = now
                return run

            return self.repository.mutate(project_id, append_run)

    @staticmethod
    def _assert_observable_source(
        project: CreativeProject,
        active_sources: list[CreativeSourceAsset],
    ) -> None:
        pending_images = [
            asset
            for asset in active_sources
            if asset.kind == "image"
            and asset.analysis_status == "NEEDS_MULTIMODAL_ANALYSIS"
        ]
        if pending_images:
            raise RunConflictError(
                "active image sources require visual analysis before the Agent run; "
                "the system will not treat a filename or user note as proof that it saw the image"
            )
        if not project.source.inspiration.strip() and not any(
            asset.extracted_text
            or asset.user_note
            or asset.semantic_analysis
            or asset.audio_borrow_intent
            for asset in active_sources
        ):
            raise RunConflictError(
                "project has no text or attributed source evidence the current Agent can observe"
            )

    @staticmethod
    def _run_preflight_id(
        *,
        project_id: str,
        source_revision: int,
        active_source_ids: list[str],
        engine: str,
        engine_version: str,
        model: str | None,
        work_order_sha256_value: str,
        compiled_at: datetime,
    ) -> str:
        payload = {
            "project_id": project_id,
            "source_revision": source_revision,
            "active_source_ids": active_source_ids,
            "engine": engine,
            "engine_version": engine_version,
            "model": model,
            "work_order_sha256": work_order_sha256_value,
            "compiled_at": compiled_at.astimezone(timezone.utc).isoformat(),
        }
        encoded = json.dumps(
            payload,
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def _validate_run_preflight(
        self,
        *,
        confirmation: RunPreflightConfirmation,
        project_id: str,
        source_revision: int,
        active_source_ids: list[str],
        engine: str,
        engine_version: str,
        model: str | None,
        work_order_sha256_value: str,
        now: datetime,
    ) -> None:
        compiled_at = confirmation.compiled_at.astimezone(timezone.utc)
        if compiled_at > now + timedelta(seconds=30):
            raise RunPreflightConflictError("run preflight timestamp is in the future")
        if now - compiled_at > self.RUN_PREFLIGHT_TTL:
            raise RunPreflightConflictError("run preflight expired; create a new zero-cost preflight")
        if confirmation.source_revision != source_revision:
            raise RunPreflightConflictError(
                "project changed after the run preflight; review a new zero-cost preflight"
            )
        if confirmation.work_order_sha256 != work_order_sha256_value:
            raise RunPreflightConflictError(
                "run contract changed after preflight; review a new zero-cost preflight"
            )
        expected_id = self._run_preflight_id(
            project_id=project_id,
            source_revision=source_revision,
            active_source_ids=active_source_ids,
            engine=engine,
            engine_version=engine_version,
            model=model,
            work_order_sha256_value=work_order_sha256_value,
            compiled_at=compiled_at,
        )
        if confirmation.preflight_id != expected_id:
            raise RunPreflightConflictError(
                "run preflight identity does not match the current task graph and sources"
            )

    def get_take_feedback_proposal(self, take_id: str) -> TakeFeedbackProposal:
        """Compile a zero-call next-version proposal from one evaluated physical Take."""

        for project in self.repository.list():
            take = next((item for item in project.takes if item.id == take_id), None)
            if take is None:
                continue
            parent = self._find_run(project, take.run_id)
            package = parent.outputs.generation_package
            vocal_status = package.vocal_status if package is not None else "undecided"
            return build_take_feedback_proposal(
                take=take,
                expected_project_id=project.id,
                expected_run_id=parent.id,
                vocal_status=vocal_status,
            )
        raise TakeNotFoundError(take_id)

    def _select_take_feedback_basis(
        self,
        take_id: str,
        selection: TakeFeedbackSelection,
    ) -> tuple[CreativeProject, DirectionRun, TakeFeedbackRevisionBasis]:
        for project in self.repository.list():
            take = next((item for item in project.takes if item.id == take_id), None)
            if take is None:
                continue
            parent = self._find_run(project, take.run_id)
            package = parent.outputs.generation_package
            proposal = build_take_feedback_proposal(
                take=take,
                expected_project_id=project.id,
                expected_run_id=parent.id,
                vocal_status=package.vocal_status if package is not None else "undecided",
            )
            basis = select_take_feedback_experiment(
                proposal,
                selection,
                current_take=take,
            )
            return project, parent, basis
        raise TakeNotFoundError(take_id)

    def preview_take_feedback_revision(
        self,
        take_id: str,
        selection: TakeFeedbackSelection,
        *,
        model: str | None = None,
        max_total_tokens: int | None = None,
    ) -> DirectionRunPreflight:
        """Freeze one listening experiment into the existing zero-call text preflight."""

        project, parent, basis = self._select_take_feedback_basis(take_id, selection)
        instruction = selected_experiment_instruction(basis)
        preview = self.preview_run_revision(
            project.id,
            parent.id,
            RunRevisionPreflightRequest(
                engine="creative_agent",
                instruction=instruction,
                model=model,
                max_total_tokens=max_total_tokens,
            ),
            _take_feedback_basis=basis,
        )
        return preview

    def create_take_feedback_revision(
        self,
        take_id: str,
        selection: TakeFeedbackSelection,
        *,
        model: str | None = None,
        max_total_tokens: int | None = None,
        preflight: RunPreflightConfirmation | None,
    ) -> DirectionRun:
        """Queue one text-only revision bound to exactly one listening experiment."""

        project, parent, basis = self._select_take_feedback_basis(take_id, selection)
        request = CreateRunRevisionRequest(
            engine="creative_agent",
            instruction=selected_experiment_instruction(basis),
            model=model,
            max_total_tokens=max_total_tokens,
            preflight=preflight,
        )
        return self.create_run_revision(
            project.id,
            parent.id,
            request,
            _take_feedback_context=(take_id, selection),
        )

    @staticmethod
    def _user_revision_basis(request: UserRevisionPreflightRequest) -> UserRevisionBasis:
        payload = {
            "scope": request.scope,
            "instruction": request.instruction.strip(),
            "section_names": request.section_names,
            "replacement_lyrics": request.replacement_lyrics.strip()
            if request.replacement_lyrics is not None
            else None,
        }
        if request.lyrics_edit_template is not None:
            payload["lyrics_edit_template"] = request.lyrics_edit_template.strip()
        encoded = json.dumps(
            payload,
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return UserRevisionBasis(
            **payload,
            selection_sha256=hashlib.sha256(encoded).hexdigest(),
        )

    @staticmethod
    def _source_for_user_revision(
        source: CreateProjectRequest,
        basis: UserRevisionBasis,
    ) -> CreateProjectRequest:
        """Compatibility wrapper for the shared revision-source contract."""

        return source_for_user_revision(source, basis)

    @staticmethod
    def _reviewed_lyric_lines(run: DirectionRun) -> tuple[str, ...]:
        song_plan = run.outputs.song_plan
        if song_plan is None:
            return ()
        return tuple(
            line.strip()
            for section in song_plan.sections
            if section.section_type == "vocal"
            for line in section.lyrics
            if line.strip()
        )

    @staticmethod
    def _reviewed_lyric_sections(
        run: DirectionRun,
    ) -> tuple[tuple[str, tuple[str, ...]], ...]:
        song_plan = run.outputs.song_plan
        if song_plan is None:
            return ()
        return tuple(
            (
                section.name.strip(),
                tuple(line.strip() for line in section.lyrics if line.strip()),
            )
            for section in song_plan.sections
            if section.section_type == "vocal"
        )

    @staticmethod
    def _lyric_section_label_key(label: str) -> str:
        """Normalize repeatable section labels without merging real verses."""

        key = " ".join(label.strip().casefold().replace("_", "-").split())
        match = re.fullmatch(
            r"(pre-chorus|post-chorus|chorus|refrain|hook)(?:\s+\d+)?",
            key,
        )
        return match.group(1) if match else key

    @staticmethod
    def _lyric_edit_template_sections(
        template: str,
    ) -> tuple[tuple[str, tuple[tuple[str, str], ...]], ...]:
        """Parse the editor text while preserving repeated section occurrences."""

        sections: list[tuple[str, list[tuple[str, str]]]] = []
        current: str | None = None
        for raw_line in template.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith("[") and line.endswith("]"):
                current = line[1:-1].strip()
                sections.append((current, []))
                continue
            if line.startswith("【") and line.endswith("】"):
                current = line[1:-1].strip()
                sections.append((current, []))
                continue
            marker = lyric_edit_marker_text(line)
            if marker is not None:
                if current is None:
                    raise InvalidRunStateError(
                        "局部歌词指令必须放在对应段落标题下方。"
                    )
                sections[-1][1].append(("marker", marker))
                continue
            if current is not None:
                sections[-1][1].append(("literal", line))
        return tuple((name, tuple(tokens)) for name, tokens in sections)

    @classmethod
    def _assert_local_lyric_edit_scope(
        cls,
        parent: DirectionRun,
        result: DirectionRun,
        template: str,
    ) -> None:
        """Ensure a local template did not allow unrelated lyric drift."""

        template_sections = cls._lyric_edit_template_sections(template)
        parent_sections = cls._reviewed_lyric_sections(parent)
        result_sections = cls._reviewed_lyric_sections(result)
        if not template_sections:
            raise InvalidRunStateError("局部歌词模板没有可识别的段落内容。")

        if len(result_sections) != len(parent_sections):
            raise InvalidRunStateError(
                "Agent 修改了歌词段落结构；局部歌词修改只能替换引号指令所在位置。"
            )
        for (parent_name, _), (result_name, _) in zip(
            parent_sections,
            result_sections,
            strict=True,
        ):
            if cls._lyric_section_label_key(parent_name) != cls._lyric_section_label_key(
                result_name
            ):
                raise InvalidRunStateError(
                    "Agent 修改了歌词段落结构；局部歌词修改只能替换引号指令所在位置。"
                )

        template_index = 0
        matched_templates: dict[int, tuple[tuple[str, str], ...]] = {}
        for section_name, tokens in template_sections:
            section_key = cls._lyric_section_label_key(section_name)
            while template_index < len(parent_sections):
                parent_name, parent_lines = parent_sections[template_index]
                if cls._lyric_section_label_key(parent_name) == section_key:
                    matched_templates[template_index] = tokens
                    template_index += 1
                    break
                if result_sections[template_index][1] != parent_lines:
                    raise InvalidRunStateError(
                        "Agent 修改了未被局部歌词模板标记的歌词段落。"
                    )
                template_index += 1
            else:
                raise InvalidRunStateError(
                    f"局部歌词模板引用了当前方案不存在的段落：{section_name}"
                )

        for section_index in range(template_index, len(parent_sections)):
            if result_sections[section_index][1] != parent_sections[section_index][1]:
                raise InvalidRunStateError(
                    "Agent 修改了未被局部歌词模板标记的歌词段落。"
                )

        for section_index, tokens in matched_templates.items():
            result_lines = result_sections[section_index][1]
            cursor = 0
            for token_index, (kind, value) in enumerate(tokens):
                if kind == "literal":
                    if cursor >= len(result_lines) or result_lines[cursor] != value:
                        raise InvalidRunStateError(
                            "Agent 没有逐字保留你编辑器里未加引号的歌词；"
                            "请只把需要 Agent 改写的位置写成单独引号指令。"
                        )
                    cursor += 1
                    continue
                next_literal = next(
                    next_value
                    for next_kind, next_value in tokens[token_index + 1 :]
                    if next_kind == "literal"
                ) if any(
                    next_kind == "literal"
                    for next_kind, _ in tokens[token_index + 1 :]
                ) else None
                if next_literal is None:
                    if cursor >= len(result_lines):
                        raise InvalidRunStateError(
                            "Agent 没有为局部歌词指令生成新的演唱歌词。"
                        )
                    cursor = len(result_lines)
                    continue
                try:
                    next_index = result_lines.index(next_literal, cursor)
                except ValueError as exc:
                    raise InvalidRunStateError(
                        "Agent 没有保留局部歌词指令后方的未标记歌词。"
                    ) from exc
                if next_index == cursor:
                    raise InvalidRunStateError(
                        "Agent 没有为局部歌词指令生成新的演唱歌词。"
                    )
                cursor = next_index
            if tokens and tokens[-1][0] == "literal" and cursor != len(result_lines):
                raise InvalidRunStateError(
                    "Agent 在局部歌词指令之外新增了未标记歌词。"
                )

    @classmethod
    def _validate_user_lyric_change_request(
        cls,
        parent: DirectionRun,
        basis: UserRevisionBasis,
    ) -> None:
        """Reject an explicit full replacement that is only a copy of this version."""

        if basis.scope != "lyrics" or basis.replacement_lyrics is None:
            return
        supplied = tuple(
            line.strip()
            for line in basis.replacement_lyrics.splitlines()
            if line.strip()
            and not (line.strip().startswith("[") and line.strip().endswith("]"))
        )
        if supplied and supplied == cls._reviewed_lyric_lines(parent):
            raise InvalidRunStateError(
                "你提供的完整新版歌词与当前版本完全相同。"
                "若想让 Agent 改词，请不要填写完整新版歌词，只说明要怎样更贴近现实；"
                "若要逐行保留，请先在这里真正修改歌词。"
            )

    @classmethod
    def _assert_user_lyric_revision_changed(
        cls,
        parent: DirectionRun,
        result: DirectionRun,
        basis: UserRevisionBasis,
    ) -> None:
        """Compatibility entry point for the original lyric-only contract."""

        cls._build_user_revision_effect(parent, result, basis)

    @staticmethod
    def _revision_value(value: object) -> str:
        """Produce a stable, provider-free comparison surface for text-plan outputs."""

        def encode_model(item: object) -> object:
            if hasattr(item, "model_dump"):
                return item.model_dump(mode="json", exclude_none=True)  # type: ignore[union-attr]
            raise TypeError(f"unsupported revision comparison value: {type(item).__name__}")

        return json.dumps(
            value,
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
            default=encode_model,
        )

    @classmethod
    def _selected_arrangement_surface(
        cls,
        run: DirectionRun,
        section_name: str,
    ) -> str:
        song_plan = run.outputs.song_plan
        return cls._revision_value(
            {
                "arrangement": [
                    section
                    for section in run.outputs.arrangement
                    if section.name == section_name
                ],
                "song_plan": [
                    section
                    for section in (song_plan.sections if song_plan is not None else [])
                    if section.name == section_name
                ],
            }
        )

    @classmethod
    def _build_user_revision_effect(
        cls,
        parent: DirectionRun,
        result: DirectionRun,
        basis: UserRevisionBasis,
    ) -> UserRevisionEffect:
        """Make the requested edit observable or reject the child as a no-op.

        The model's Revision Auditor is useful explanatory text, but it cannot be
        the product's proof that a user request changed a plan.  This comparison
        is deliberately deterministic and bounded to the requested surface.
        """

        if basis.scope == "lyrics":
            before_lines = cls._reviewed_lyric_lines(parent)
            after_lines = cls._reviewed_lyric_lines(result)
            if basis.lyrics_edit_template is not None:
                cls._assert_local_lyric_edit_scope(
                    parent,
                    result,
                    basis.lyrics_edit_template,
                )
            if before_lines == after_lines:
                raise UserRevisionNoEffectError(
                    "你要求修改歌词，但新版的演唱歌词没有任何实际变化；"
                    "本次不会被标记为完成的新方案。请补充一个真实场景、人物动作、地点或想保留的句子后重试。",
                    error_code="LYRICS_NOT_CHANGED",
                )
            protected = ["原方案和已生成音频仍完整保留"]
            if basis.replacement_lyrics is not None:
                protected.insert(0, "你提供的完整新版歌词已按逐行保留要求写入")
                summary = "已采用你提供的完整新版歌词，并保留为后续音乐生成的唯一演唱文本。"
            elif basis.lyrics_edit_template is not None:
                protected.insert(0, "未标记歌词按原文保留，只改动引号指令所在位置")
                summary = "已按局部歌词指令生成新方案；未标记歌词保持不变，是否更好听仍需试听确认。"
            else:
                summary = "Agent 已改写实际演唱歌词；修改只验证文字方案差异，是否更好听仍需试听确认。"
            return UserRevisionEffect(
                scope="lyrics",
                selection_sha256=basis.selection_sha256,
                changed_fields=["演唱歌词"],
                protected_items=protected,
                summary=summary,
            )

        if basis.scope == "arrangement":
            changed_sections = [
                name
                for name in basis.section_names
                if cls._selected_arrangement_surface(parent, name)
                != cls._selected_arrangement_surface(result, name)
            ]
            if not changed_sections:
                raise UserRevisionNoEffectError(
                    "你选择的段落编曲没有任何实际变化；本次不会被标记为完成的新方案。"
                    "请把想听到的推进、留白、配器或能量变化再说具体一点后重试。",
                    error_code="ARRANGEMENT_NOT_CHANGED",
                )
            return UserRevisionEffect(
                scope="arrangement",
                selection_sha256=basis.selection_sha256,
                changed_fields=[f"{name} 的段落编曲" for name in changed_sections],
                protected_items=["未选择的段落、原方案和已生成音频仍完整保留"],
                summary="已更新你选择的段落编曲；此处只验证文字方案发生了变化，不代替实际试听。",
            )

        surfaces = (
            ("叙事与创作方向", parent.outputs.creative_brief, result.outputs.creative_brief),
            ("情绪走向", parent.outputs.emotion_profile, result.outputs.emotion_profile),
            ("音乐基调", parent.outputs.music_dna, result.outputs.music_dna),
            ("歌词与曲式", parent.outputs.song_plan, result.outputs.song_plan),
            ("段落编曲", parent.outputs.arrangement, result.outputs.arrangement),
            ("人声设计", parent.outputs.vocal_design, result.outputs.vocal_design),
            ("声音设计", parent.outputs.sound_plan, result.outputs.sound_plan),
            ("音乐生成交接", parent.outputs.generation_package, result.outputs.generation_package),
        )
        changed_fields = [
            label
            for label, before, after in surfaces
            if cls._revision_value(before) != cls._revision_value(after)
        ]
        if not changed_fields:
            raise UserRevisionNoEffectError(
                "你要求调整整体方案，但新版没有任何可验证的文字方案变化；"
                "本次不会被标记为完成的新方案。请把想保留和想改变的听感说得更具体一些后重试。"
            )
        return UserRevisionEffect(
            scope="overall",
            selection_sha256=basis.selection_sha256,
            changed_fields=changed_fields,
            protected_items=["原方案和已生成音频仍完整保留"],
            summary="已更新可验证的文字方案；是否更接近你的期待仍需要在生成后试听确认。",
        )

    @staticmethod
    def _user_revision_instruction(basis: UserRevisionBasis) -> str:
        if basis.scope == "lyrics":
            if basis.replacement_lyrics:
                suffix = "；用户已提供完整新版歌词，必须逐行保留"
            elif basis.lyrics_edit_template:
                suffix = "；用户提供了局部歌词编辑模板，只改引号指令槽位，未标记歌词必须原文保留"
            else:
                suffix = ""
            return f"用户要修改歌词：{basis.instruction}{suffix}"
        if basis.scope == "arrangement":
            return (
                "用户要调整段落 "
                + "、".join(basis.section_names)
                + f"：{basis.instruction}"
            )
        return f"用户要整体调整本版方向：{basis.instruction}"

    def _validate_user_revision_parent(
        self,
        project: CreativeProject,
        parent: DirectionRun,
        basis: UserRevisionBasis,
    ) -> tuple[CreateProjectRequest, Critique | None, tuple[str, ...]]:
        """User ownership is sufficient for a new plan; Critic is only optional context."""

        if parent.status != "SUCCEEDED":
            raise InvalidRunStateError(
                "方案修改需要一份已经完成的方案"
            )
        source = self._source_for_revision_parent(project, parent)
        missing_outputs = self._missing_complete_output_names(
            source,
            parent,
            include_critique=False,
        )
        if missing_outputs:
            raise InvalidRunStateError(
                "方案修改需要完整的创作方案；缺少：" + ", ".join(missing_outputs)
            )
        if basis.scope == "arrangement":
            known_sections = {
                section.name
                for section in parent.outputs.arrangement
            }
            if parent.outputs.song_plan is not None:
                known_sections.update(
                    section.name for section in parent.outputs.song_plan.sections
                )
            unknown_sections = [
                section for section in basis.section_names if section not in known_sections
            ]
            if unknown_sections:
                raise InvalidRunStateError(
                    "要调整的段落不属于当前方案：" + "、".join(unknown_sections)
                )
        self._validate_user_lyric_change_request(parent, basis)
        revised_source = self._source_for_user_revision(source, basis)
        deterministic_failures = self._deterministic_quality_failures(
            revised_source,
            parent,
        )
        return revised_source, parent.outputs.critique, deterministic_failures

    def preview_user_revision(
        self,
        project_id: str,
        parent_run_id: str,
        request: UserRevisionPreflightRequest,
    ) -> DirectionRunPreflight:
        basis = self._user_revision_basis(request)
        return self.preview_run_revision(
            project_id,
            parent_run_id,
            RunRevisionPreflightRequest(
                engine=request.engine,
                instruction=request.instruction,
                model=request.model,
                max_total_tokens=request.max_total_tokens,
            ),
            _user_revision_basis=basis,
        )

    def create_user_revision(
        self,
        project_id: str,
        parent_run_id: str,
        request: CreateUserRevisionRequest,
    ) -> DirectionRun:
        basis = self._user_revision_basis(request)
        return self.create_run_revision(
            project_id,
            parent_run_id,
            CreateRunRevisionRequest(
                engine=request.engine,
                instruction=request.instruction,
                model=request.model,
                max_total_tokens=request.max_total_tokens,
                preflight=request.preflight,
            ),
            _user_revision_basis=basis,
        )

    def preview_run_revision(
        self,
        project_id: str,
        parent_run_id: str,
        request: RunRevisionPreflightRequest,
        *,
        _take_feedback_basis: TakeFeedbackRevisionBasis | None = None,
        _user_revision_basis: UserRevisionBasis | None = None,
    ) -> DirectionRunPreflight:
        """Compile a text refinement contract without creating or executing a Run."""

        project = self.repository.get(project_id)
        parent = self._find_run(project, parent_run_id)
        if _take_feedback_basis is not None and _user_revision_basis is not None:
            raise InvalidRunStateError("revision cannot mix listening and plan-edit contexts")
        if _user_revision_basis is not None:
            source, _, deterministic_quality_failures = self._validate_user_revision_parent(
                project,
                parent,
                _user_revision_basis,
            )
            run_purpose = "user_refinement"
            auditor_reason = (
                "Verify that the user-directed plan change is concrete while preserving "
                "unaffected creative identity; Critic evidence is optional context only."
            )
            instruction_label = "User-led plan refinement instruction"
            effect_boundary = (
                "零外部调用方案修改预检：冻结当前方案、用户修改范围、可选完整歌词、"
                "请求和 Token 边界；没有创建新 Run，也没有调用创作语言模型或音乐生成 Provider。"
            )
        elif _take_feedback_basis is None:
            source, _, deterministic_quality_failures = self._validate_revision_parent(
                project,
                parent,
            )
            run_purpose = "critic_refinement"
            auditor_reason = (
                "Verify every frozen Critic suggestion against concrete revised text evidence."
            )
            instruction_label = "Critic-directed revision instruction"
            effect_boundary = (
                "零外部调用优化预检：冻结 Critic 建议、用户补充、请求和 Token 边界；"
                "没有创建新 Run，也没有调用创作语言模型或音乐生成 Provider。"
            )
        else:
            source, _, deterministic_quality_failures = (
                self._validate_take_feedback_parent(project, parent)
            )
            run_purpose = "take_feedback_refinement"
            auditor_reason = (
                "Verify the one frozen user-selected listening experiment against concrete "
                "revised text evidence; use Critic evidence only when it exists."
            )
            instruction_label = "Listening-feedback revision instruction"
            effect_boundary = (
                "零外部调用试听反馈预检：只冻结真实试听评价、一个用户选择的待验证实验、"
                "可用时的 Critic 参考、请求与 Token 边界；不创建 Run，不调用文字 Agent，"
                "也不调用音乐 Provider。"
            )
        revision_sources = [
            asset.model_copy(deep=True) for asset in parent.source_asset_snapshot
        ]
        task_graph = [
            *build_task_graph(source, revision_sources),
            TaskGraphNode(
                key="revision_auditor",
                label="Revision Auditor",
                kind="agent",
                selected=True,
                consumes_agent_request=True,
                reason=auditor_reason,
                depends_on=["evaluation_and_revision"],
            ),
        ]
        engine = self.agent_engines[request.engine]
        model = request.model or engine.model
        compiled_at = datetime.now(timezone.utc)
        work_order = build_work_order(
            source,
            revision_sources,
            source_revision=parent.source_revision,
            engine=request.engine,
            model=model,
            task_graph=task_graph,
            max_total_tokens=request.max_total_tokens,
            created_at=compiled_at,
            contract_version="v2",
        )
        work_order = self._personalize_work_order(work_order, source)
        if request.instruction or deterministic_quality_failures:
            frozen_questions = [
                *(
                    [
                        "Deterministic quality failures: "
                        + ", ".join(deterministic_quality_failures)
                    ]
                    if deterministic_quality_failures
                    else []
                ),
                *(
                    [
                        f"{instruction_label}: "
                        + (
                            self._user_revision_instruction(_user_revision_basis)
                            if _user_revision_basis is not None
                            else request.instruction
                        )
                    ]
                    if request.instruction
                    else []
                ),
            ]
            work_order = work_order.model_copy(
                update={
                    "unresolved_questions": [
                        *work_order.unresolved_questions,
                        *frozen_questions,
                    ]
                }
            )
        work_order_hash = work_order_sha256(work_order)
        active_source_ids = [asset.id for asset in revision_sources]
        availability = engine.availability()
        runtime_status = (
            "CONFIGURED_UNVERIFIED" if availability == "READY" else availability
        )
        return DirectionRunPreflight(
            preflight_id=self._run_preflight_id(
                project_id=project.id,
                source_revision=parent.source_revision,
                active_source_ids=active_source_ids,
                engine=request.engine,
                engine_version=engine.engine_version,
                model=model,
                work_order_sha256_value=work_order_hash,
                compiled_at=compiled_at,
            ),
            project_id=project.id,
            source_revision=parent.source_revision,
            run_purpose=run_purpose,
            parent_run_id=parent.id,
            active_source_ids=active_source_ids,
            engine=request.engine,
            engine_version=engine.engine_version,
            model=model,
            runtime_status=runtime_status,
            execution_available=availability in {"READY", "TEST_RUNNER"},
            task_graph=task_graph,
            planned_stages=[
                node.label
                for node in task_graph
                if node.kind == "agent" and node.selected
            ],
            work_order=work_order,
            work_order_sha256=work_order_hash,
            budget_policy=work_order.budget_boundary,
            compiled_at=compiled_at,
            expires_at=compiled_at + self.RUN_PREFLIGHT_TTL,
            effect_boundary=effect_boundary,
        )

    def create_run_revision(
        self,
        project_id: str,
        parent_run_id: str,
        request: CreateRunRevisionRequest,
        *,
        _take_feedback_context: tuple[str, TakeFeedbackSelection] | None = None,
        _user_revision_basis: UserRevisionBasis | None = None,
    ) -> DirectionRun:
        """Queue an immutable creative-Agent revision with frozen evidence lineage."""

        engine = self.agent_engines[request.engine]
        availability = engine.availability()
        if availability not in {"READY", "TEST_RUNNER"}:
            raise AgentEngineUnavailableError(availability)
        now = datetime.now(timezone.utc)

        def append_revision(project: CreativeProject) -> DirectionRun:
            parent = self._find_run(project, parent_run_id)
            feedback_basis: TakeFeedbackRevisionBasis | None = None
            user_basis = _user_revision_basis
            feedback_interpretation: FeedbackInterpretation | None = None
            run_purpose = "critic_refinement"
            if _take_feedback_context is not None and user_basis is not None:
                raise InvalidRunStateError("revision cannot mix listening and plan-edit contexts")
            if user_basis is not None:
                source, critic, deterministic_quality_failures = (
                    self._validate_user_revision_parent(project, parent, user_basis)
                )
                # This is intentionally deterministic and provider-free. It
                # records which text-plan surface must demonstrably change;
                # the language model still receives the original frozen user
                # request via the existing revision context.
                feedback_interpretation = interpret_user_revision(user_basis)
                run_purpose = "user_refinement"
            elif _take_feedback_context is not None:
                take_id, selection = _take_feedback_context
                take = next(
                    (item for item in project.takes if item.id == take_id),
                    None,
                )
                if take is None:
                    raise TakeNotFoundError(take_id)
                if take.project_id != project.id or take.run_id != parent.id:
                    raise TakeFeedbackContractError(
                        "Take feedback lineage changed before the revision was queued",
                        code="TAKE_FEEDBACK_RUN_LINEAGE_MISMATCH",
                    )
                package = parent.outputs.generation_package
                proposal = build_take_feedback_proposal(
                    take=take,
                    expected_project_id=project.id,
                    expected_run_id=parent.id,
                    vocal_status=package.vocal_status if package is not None else "undecided",
                )
                feedback_basis = select_take_feedback_experiment(
                    proposal,
                    selection,
                    current_take=take,
                )
                expected_instruction = selected_experiment_instruction(feedback_basis)
                if request.instruction != expected_instruction:
                    raise TakeFeedbackContractError(
                        "feedback revision instruction changed after selection",
                        code="TAKE_FEEDBACK_INSTRUCTION_MISMATCH",
                    )
                source, critic, deterministic_quality_failures = (
                    self._validate_take_feedback_parent(project, parent)
                )
                run_purpose = "take_feedback_refinement"
            else:
                source, critic, deterministic_quality_failures = (
                    self._validate_revision_parent(project, parent)
                )

            critic_basis = (
                CriticRevisionBasis(
                    parent_overall_score=critic.overall_score,
                    strengths_to_preserve=list(critic.strengths),
                    risks_to_resolve=list(critic.risks),
                    next_actions_to_apply=list(critic.next_actions),
                    user_instruction=request.instruction,
                )
                if critic is not None
                else None
            )
            basis: CriticRevisionBasis | TakeFeedbackJointRevisionBasis | UserRevisionBasis
            if feedback_basis is not None:
                basis = combine_take_feedback_revision_basis(
                    critic_basis=critic_basis,
                    take_feedback_basis=feedback_basis,
                )
                reason = (
                    "根据真实试听评价验证："
                    f"{feedback_basis.selected_experiment.title}"
                )
            elif user_basis is not None:
                basis = user_basis
                reason = self._user_revision_instruction(user_basis)
            else:
                if critic_basis is None:
                    raise InvalidRunStateError(
                        "Critic optimization requires the parent Critic output"
                    )
                basis = critic_basis
                reason = request.instruction or (
                    (
                        f"Resolve {len(deterministic_quality_failures)} deterministic "
                        "quality failures"
                    )
                    if deterministic_quality_failures
                    else (
                        f"Apply {len(critic_basis.risks_to_resolve)} Critic risks and "
                        f"{len(critic_basis.next_actions_to_apply)} next actions"
                    )
                )

            revision_context = self._build_revision_context(
                parent,
                user_instruction=request.instruction,
                deterministic_quality_failures=deterministic_quality_failures,
                take_feedback_basis=feedback_basis,
                user_revision_basis=user_basis,
            )
            context_sha256 = self._revision_context_sha256(revision_context)
            unresolved = list(
                dict.fromkeys(
                    [
                        *deterministic_quality_failures,
                        *(
                            []
                            if user_basis is not None
                            else (critic.risks if critic is not None else [])
                        ),
                        *(
                            []
                            if user_basis is not None
                            else (critic.next_actions if critic is not None else [])
                        ),
                    ]
                )
            )
            if request.instruction:
                unresolved.append(request.instruction)
            revision_model = request.model or engine.model
            revision_sources = [
                asset.model_copy(deep=True) for asset in parent.source_asset_snapshot
            ]
            task_graph = [
                *build_task_graph(source, revision_sources),
                TaskGraphNode(
                    key="revision_auditor",
                    label="Revision Auditor",
                    kind="agent",
                    selected=True,
                    consumes_agent_request=True,
                    reason=(
                        "Verify the one frozen user-selected listening experiment against "
                        "concrete revised text evidence; use Critic evidence only when it exists."
                        if feedback_basis is not None
                        else (
                            "Verify the user-directed plan change against concrete revised text evidence; "
                            "preserve unaffected creative identity and do not require Critic approval."
                            if user_basis is not None
                            else "Verify every frozen Critic suggestion against concrete revised text evidence."
                        )
                    ),
                    depends_on=["evaluation_and_revision"],
                ),
            ]
            work_order_created_at = (
                request.preflight.compiled_at.astimezone(timezone.utc)
                if request.preflight is not None
                else now
            )
            work_order = build_work_order(
                source,
                revision_sources,
                source_revision=parent.source_revision,
                engine=request.engine,
                model=revision_model,
                task_graph=task_graph,
                max_total_tokens=request.max_total_tokens,
                created_at=work_order_created_at,
                contract_version="v2",
            )
            work_order = self._personalize_work_order(work_order, source)
            if request.instruction or deterministic_quality_failures:
                frozen_questions = [
                    *(
                        [
                            "Deterministic quality failures: "
                            + ", ".join(deterministic_quality_failures)
                        ]
                        if deterministic_quality_failures
                        else []
                    ),
                    *(
                        [
                            (
                                "Listening-feedback revision instruction: "
                                if feedback_basis is not None
                                else (
                                    "User-led plan refinement instruction: "
                                    if user_basis is not None
                                    else "Critic-directed revision instruction: "
                                )
                            )
                            + (
                                self._user_revision_instruction(user_basis)
                                if user_basis is not None
                                else f"{request.instruction}"
                            )
                        ]
                        if request.instruction
                        else []
                    ),
                ]
                work_order = work_order.model_copy(
                    update={
                        "unresolved_questions": [
                            *work_order.unresolved_questions,
                            *frozen_questions,
                        ]
                    }
                )
            work_order_hash = work_order_sha256(work_order)
            selected_skill_packs = select_creative_skill_packs(
                source, user_revision_basis=user_basis
            )
            skill_packs = list(parent.creative_skill_packs)
            for pack in selected_skill_packs:
                if pack.id not in {item.id for item in skill_packs}:
                    skill_packs.append(pack)
            creative_contract = build_creative_contract(source, revision_sources, work_order)
            creative_contract_hash = creative_contract_sha256(creative_contract)
            if request.preflight is not None:
                self._validate_run_preflight(
                    confirmation=request.preflight,
                    project_id=project.id,
                    source_revision=parent.source_revision,
                    active_source_ids=[asset.id for asset in revision_sources],
                    engine=request.engine,
                    engine_version=engine.engine_version,
                    model=revision_model,
                    work_order_sha256_value=work_order_hash,
                    now=now,
                )
            revision = DirectionRun(
                id=str(uuid4()),
                project_id=project.id,
                source_revision=parent.source_revision,
                engine=request.engine,
                engine_version=engine.engine_version,
                model=revision_model,
                status="QUEUED",
                current_stage="queued",
                planned_stages=[
                    node.label
                    for node in task_graph
                    if node.kind == "agent" and node.selected
                ],
                task_graph=task_graph,
                work_order=work_order,
                work_order_sha256=work_order_hash,
                creative_contract=creative_contract,
                creative_contract_sha256=creative_contract_hash,
                budget_policy=work_order.budget_boundary,
                source_snapshot=source.model_copy(deep=True),
                source_asset_snapshot=revision_sources,
                run_purpose=run_purpose,
                parent_run_id=parent.id,
                revision_number=max(
                    (existing.revision_number for existing in project.runs),
                    default=0,
                )
                + 1,
                revision_reason=reason,
                revision_instruction=request.instruction,
                revision_context_sha256=context_sha256,
                revision_basis=basis,
                feedback_interpretation=feedback_interpretation,
                creative_skill_packs=skill_packs,
                revision_unresolved_items=unresolved,
                created_at=now,
            )
            project.runs.append(revision)
            project.updated_at = now
            return revision

        with self.repository.global_agent_lock():
            if self._has_active_agent_run():
                raise RunConflictError("another model-agent run is already active")
            if self._has_active_search_round():
                raise RunConflictError("a Creative Search round is currently running")
            return self.repository.mutate(project_id, append_revision)

    def create_search_round(
        self,
        project_id: str,
        request: CreateSearchRoundRequest,
    ) -> CreativeSearchRound:
        engine = self.agent_engines[request.engine]
        availability = engine.availability()
        if availability not in {"READY", "TEST_RUNNER"}:
            raise AgentEngineUnavailableError(availability)
        def append_round(project: CreativeProject) -> CreativeSearchRound:
            observable_sources = [asset for asset in project.source_assets if asset.active]
            if not project.source.inspiration.strip() and not any(
                asset.extracted_text
                or asset.user_note
                or asset.semantic_analysis
                or asset.audio_borrow_intent
                for asset in observable_sources
            ):
                raise SearchRoundConflictError(
                    "project has no text or MiniMax visual evidence the current Agent can observe"
                )
            try:
                search_round = build_search_round(
                    project,
                    budget_policy=SearchBudgetPolicy(
                        max_agent_requests=request.max_agent_requests,
                        max_total_tokens=request.max_total_tokens,
                    ),
                    engine=request.engine,
                    model=request.model or engine.model,
                )
            except CreativeSearchContractError as exc:
                raise SearchRoundConflictError(str(exc)) from exc
            search_round = search_round.model_copy(update={"status": "READY"})
            project.search_rounds.append(search_round)
            project.updated_at = search_round.updated_at or search_round.created_at
            return search_round

        with self.repository.global_agent_lock():
            if self._has_active_agent_run():
                raise SearchRoundConflictError("another model-agent run is already active")
            if self._has_active_search_round():
                raise SearchRoundConflictError("another Creative Search round is running")
            return self.repository.mutate(project_id, append_round)

    def get_search_round(self, round_id: str) -> CreativeSearchRound:
        for project in self.repository.list():
            for search_round in project.search_rounds:
                if search_round.id == round_id:
                    return search_round
        raise SearchRoundNotFoundError(round_id)

    async def execute_search_round(
        self,
        project_id: str,
        round_id: str,
    ) -> CreativeSearchRound:
        search_round = self.get_search_round(round_id)
        engine = self.agent_engines[search_round.engine]
        availability = engine.availability()
        if availability not in {"READY", "TEST_RUNNER"}:
            raise AgentEngineUnavailableError(availability)
        if self._has_active_agent_run():
            raise SearchRoundConflictError("another model-agent run is already active")

        now = datetime.now(timezone.utc)

        def start(latest: CreativeProject) -> CreativeSearchRound:
            search_round = self._find_search_round(latest, round_id)
            if search_round.status not in {"READY", "PARTIAL"}:
                raise SearchRoundConflictError(
                    f"search round is {search_round.status}"
                )
            started = search_round.model_copy(
                update={
                    "status": "RUNNING",
                    "quality_audit": search_round.quality_audit.model_copy(
                        update={"status": "NOT_RUN", "issues": [], "audited_at": None}
                    ),
                    "updated_at": now,
                    "completed_at": None,
                }
            )
            self._replace_search_round(latest, started)
            latest.updated_at = now
            return started

        with self.repository.global_agent_lock():
            if self._has_active_agent_run():
                raise SearchRoundConflictError("another model-agent run is already active")
            if self._has_active_search_round():
                raise SearchRoundConflictError("another Creative Search round is running")
            self.repository.mutate(project_id, start)

        for role in self.get_search_round(round_id).roles_required:
            latest_project = self.repository.get(project_id)
            latest_round = self._find_search_round(latest_project, round_id)
            if latest_round.status == "CANCELLED":
                return latest_round
            execution = self._find_role_execution(latest_round, role)
            if execution.status == "SUCCEEDED":
                continue
            planned_requests = (
                latest_round.work_order.budget_boundary.planned_agent_requests
                if latest_round.work_order is not None
                else len(OpenAIAgentEngine.planned_stages(latest_round.source_snapshot)) + 1
            )
            if not self._search_budget_allows_next(
                latest_round,
                planned_requests=planned_requests,
            ):
                return self._pause_search_for_budget(project_id, round_id)
            queued = self._queue_search_role_run(project_id, round_id, role)
            result = await self.execute_run(project_id, queued.id)
            self._record_search_role_result(project_id, round_id, role, result)

        def finalize_round(latest_project: CreativeProject) -> CreativeSearchRound:
            latest_round = self._find_search_round(latest_project, round_id)
            executions = {
                execution.role: execution for execution in latest_round.role_executions
            }
            if not all(
                execution.status == "SUCCEEDED" for execution in executions.values()
            ):
                completed = latest_round.model_copy(
                    update={"status": "PARTIAL", "updated_at": datetime.now(timezone.utc)}
                )
                self._replace_search_round(latest_project, completed)
                latest_project.updated_at = completed.updated_at or latest_project.updated_at
                return completed
            runs_by_role = {
                role: self._find_run(
                    latest_project,
                    executions[role].successful_run_id or "",
                )
                for role in latest_round.roles_required
            }
            hypotheses, quality_audit = audit_search_round(latest_round, runs_by_role)
            integration = (
                integrate_search_hypotheses(hypotheses, quality_audit)
                if quality_audit.status == "PASSED"
                else None
            )
            completed_at = datetime.now(timezone.utc)
            final_status = "COMPLETED" if quality_audit.status == "PASSED" else "FAILED"
            finalized = latest_round.model_copy(
                update={
                    "status": final_status,
                    "hypotheses": hypotheses,
                    "quality_audit": quality_audit,
                    "integration": integration,
                    "blind_review_state": (
                        "READY" if quality_audit.status == "PASSED" else "NOT_STARTED"
                    ),
                    "updated_at": completed_at,
                    "completed_at": completed_at,
                }
            )
            self._replace_search_round(latest_project, finalized)
            latest_project.updated_at = completed_at
            return finalized

        return self.repository.mutate(project_id, finalize_round)

    def cancel_search_round(self, round_id: str) -> CreativeSearchRound:
        search_round = self.get_search_round(round_id)
        if search_round.status in {"COMPLETED", "FAILED", "CANCELLED"}:
            return search_round
        current_ids = [
            execution.attempt_run_ids[-1]
            for execution in search_round.role_executions
            if execution.status == "RUNNING" and execution.attempt_run_ids
        ]
        for run_id in current_ids:
            self.cancel_run(search_round.project_id, run_id)

        def cancel_round(project: CreativeProject) -> CreativeSearchRound:
            current = self._find_search_round(project, round_id)
            if current.status in {"COMPLETED", "FAILED", "CANCELLED"}:
                return current
            now = datetime.now(timezone.utc)
            executions = [
                execution.model_copy(
                    update={
                        "status": "CANCELLED",
                        "successful_run_id": None,
                        "error": "Creative Search cancelled by user",
                        "completed_at": now,
                    }
                )
                if execution.status == "RUNNING"
                else execution
                for execution in current.role_executions
            ]
            cancelled = current.model_copy(
                update={
                    "status": "CANCELLED",
                    "role_executions": executions,
                    "updated_at": now,
                    "completed_at": now,
                }
            )
            self._replace_search_round(project, cancelled)
            project.updated_at = now
            return cancelled

        return self.repository.mutate(search_round.project_id, cancel_round)

    async def execute_run(self, project_id: str, run_id: str) -> DirectionRun:
        def start(latest: CreativeProject) -> tuple[DirectionRun, bool]:
            queued = self._find_run(latest, run_id)
            if queued.status not in {"QUEUED", "INTERRUPTED"}:
                raise InvalidRunStateError(f"run is {queued.status}")
            is_resume = queued.status == "INTERRUPTED" or queued.resume_count > 0
            started_at = datetime.now(timezone.utc)
            started = queued.model_copy(
                update={
                    "status": "RUNNING",
                    "current_stage": "starting",
                    "started_at": queued.started_at or started_at,
                    "completed_at": None,
                    "error": None,
                }
            )
            self._replace_run(latest, started)
            latest.updated_at = started_at
            return started, is_resume

        queued, is_resume = self.repository.mutate(project_id, start)
        project = self.repository.get(project_id)

        async def persist_stage(snapshot: DirectionRun) -> None:
            snapshot = self._preserve_run_lineage(snapshot, queued)
            budget_error: str | None = None

            def persist(latest: CreativeProject) -> None:
                nonlocal budget_error
                current = self._find_run(latest, run_id)
                if current.status == "CANCELLED":
                    raise asyncio.CancelledError
                if queued.search_round_id is not None:
                    search_round = self._find_search_round(
                        latest,
                        queued.search_round_id,
                    )
                    attempt_ids = {
                        attempt_id
                        for execution in search_round.role_executions
                        for attempt_id in execution.attempt_run_ids
                    }
                    prior_runs = [
                        run
                        for run in latest.runs
                        if run.id in attempt_ids and run.id != snapshot.id
                    ]
                    observed_requests = snapshot.usage.requests + sum(
                        run.usage.requests for run in prior_runs
                    )
                    observed_tokens = snapshot.usage.total_tokens + sum(
                        run.usage.total_tokens for run in prior_runs
                    )
                    if observed_requests > search_round.budget_policy.max_agent_requests:
                        budget_error = "Creative Search agent-request budget was exceeded"
                    elif observed_tokens > search_round.budget_policy.max_total_tokens:
                        budget_error = "Creative Search token budget was exceeded"
                self._replace_run(latest, snapshot)
                latest.updated_at = datetime.now(timezone.utc)

            self.repository.mutate(project_id, persist)
            if budget_error is not None:
                raise RuntimeError(budget_error)

        try:
            source = queued.source_snapshot
            if source is None:
                if queued.source_revision != project.revision:
                    raise InvalidRunStateError(
                        "historical run input cannot be recovered because its source snapshot is missing"
                    )
                source = project.source
            if queued.engine == "heuristic":
                result = self.heuristic_engine.direct(
                    project_id,
                    source,
                    run_id=run_id,
                    source_revision=queued.source_revision,
                    source_assets=queued.source_asset_snapshot,
                    task_graph=queued.task_graph,
                    work_order=queued.work_order,
                )
                result = self._preserve_run_lineage(result, queued)
                validate_direction_outputs(source, result.outputs)
            else:
                engine = self.agent_engines[queued.engine]
                engine = engine.with_model(queued.model) if queued.model else engine
                revision_context = None
                search_context = None
                # Keep the post-stage lyric-effect check valid for ordinary first
                # directions as well as revisions.  A first direction has no
                # parent, therefore it has no user revision basis; previously the
                # variable was only initialised inside the parent branch.  That
                # allowed all Agent stages to complete and then incorrectly marked
                # the run as failed while finalising it.
                user_basis: UserRevisionBasis | None = None
                feedback_interpretation: FeedbackInterpretation | None = None
                if queued.parent_run_id is not None:
                    parent = self._find_run(project, queued.parent_run_id)
                    feedback_basis: TakeFeedbackRevisionBasis | None = None
                    if queued.run_purpose == "user_refinement":
                        if not isinstance(queued.revision_basis, UserRevisionBasis):
                            raise InvalidRunStateError(
                                "user plan revision basis is missing or has the wrong contract"
                            )
                        user_basis = queued.revision_basis
                        revised_source, _, deterministic_quality_failures = (
                            self._validate_user_revision_parent(
                                project,
                                parent,
                                user_basis,
                            )
                        )
                        if queued.source_snapshot != revised_source:
                            raise InvalidRunStateError(
                                "user plan revision source snapshot changed after the run was queued"
                            )
                        feedback_interpretation = (
                            queued.feedback_interpretation
                            or interpret_user_revision(user_basis)
                        )
                        if (
                            feedback_interpretation.selection_sha256
                            != user_basis.selection_sha256
                        ):
                            raise InvalidRunStateError(
                                "user revision feedback interpretation changed after the run was queued"
                            )
                    elif queued.run_purpose == "take_feedback_refinement":
                        if not isinstance(
                            queued.revision_basis,
                            TakeFeedbackJointRevisionBasis,
                        ):
                            raise InvalidRunStateError(
                                "take-feedback revision basis is missing or has the wrong contract"
                            )
                        assert_take_feedback_joint_basis_integrity(
                            queued.revision_basis
                        )
                        feedback_basis = queued.revision_basis.take_feedback_basis
                        take = next(
                            (
                                item
                                for item in project.takes
                                if item.id == feedback_basis.take_id
                            ),
                            None,
                        )
                        if (
                            take is None
                            or take.project_id != project.id
                            or take.run_id != parent.id
                            or take.sha256 != feedback_basis.take_sha256
                        ):
                            raise InvalidRunStateError(
                                "take-feedback source lineage changed after the run was queued"
                            )
                        _, _, deterministic_quality_failures = (
                            self._validate_take_feedback_parent(project, parent)
                        )
                    else:
                        _, _, deterministic_quality_failures = (
                            self._validate_revision_parent(project, parent)
                        )
                    revision_context = self._resolve_revision_context(
                        parent,
                        user_instruction=queued.revision_instruction,
                        deterministic_quality_failures=deterministic_quality_failures,
                        expected_sha256=queued.revision_context_sha256,
                        take_feedback_basis=feedback_basis,
                        user_revision_basis=user_basis,
                    )
                if queued.search_round_id is not None:
                    if queued.search_role is None:
                        raise InvalidRunStateError("search run is missing its role")
                    search_round = self._find_search_round(project, queued.search_round_id)
                    if search_round.source_revision != queued.source_revision:
                        raise InvalidRunStateError("search run source revision changed")
                    search_context = role_search_context(
                        search_round,
                        queued.search_role,
                    )
                result = await engine.direct(
                    project_id,
                    source,
                    run_id,
                    source_revision=queued.source_revision,
                    on_stage=persist_stage,
                    revision_context=revision_context,
                    search_context=search_context,
                    source_assets=queued.source_asset_snapshot,
                    resume_run=queued if is_resume else None,
                    task_graph=queued.task_graph,
                    work_order=queued.work_order,
                    work_order_hash=queued.work_order_sha256,
                    budget_policy=queued.budget_policy,
                    skill_packs=queued.creative_skill_packs,
                )
                result = self._preserve_run_lineage(result, queued)
                validate_skill_pack_outputs(
                    queued.creative_skill_packs, result.outputs
                )
                if user_basis is not None:
                    effect = self._build_user_revision_effect(parent, result, user_basis)
                    assert feedback_interpretation is not None
                    manifest = build_change_manifest(
                        parent,
                        result,
                        user_basis,
                        feedback_interpretation,
                    )
                    result = result.model_copy(
                        update={
                            "user_revision_effect": effect,
                            "feedback_interpretation": feedback_interpretation,
                            "change_manifest": manifest,
                        }
                    )
                assessment = result.outputs.revision_assessment
                if assessment is not None:
                    result = result.model_copy(
                        update={
                            "revision_dispositions": assessment.dispositions,
                            "revision_unresolved_items": assessment.unresolved_items,
                        }
                    )
            def finalize(latest: CreativeProject) -> DirectionRun:
                current = self._find_run(latest, run_id)
                if current.status == "CANCELLED":
                    return current
                self._replace_run(latest, result)
                # A completed direction is immediately actionable. Leaving a successful
                # revision unselected made the UI show its plan while generation still
                # targeted no direction at all. Search candidates deliberately remain
                # unselected because they require a conscious comparison first.
                if result.status == "SUCCEEDED" and result.search_round_id is None:
                    latest.selected_run_id = result.id
                latest.status = "READY_FOR_REVIEW"
                latest.updated_at = datetime.now(timezone.utc)
                return result

            return self.repository.mutate(project_id, finalize)
        except asyncio.CancelledError:
            return self.cancel_run(project_id, run_id)
        except AgentEngineUnavailableError as exc:
            return self._fail_run(project_id, run_id, "ENGINE_UNAVAILABLE", "startup", str(exc), False)
        except AgentStageError as exc:
            return self._fail_run(
                project_id,
                run_id,
                exc.error_code,
                exc.stage,
                str(exc),
                exc.retryable,
                budget_forecast=exc.budget_forecast,
                error_class=exc.error_class,
                failure_capsule=exc.failure_capsule,
            )
        except QualityGateError as exc:
            return self._fail_run(project_id, run_id, "QUALITY_GUARD_FAILED", "quality_guard", str(exc), False)
        except (UserRevisionNoEffectError, RevisionManifestNoEffectError) as exc:
            return self._fail_run(
                project_id,
                run_id,
                exc.error_code,
                "revision_effect",
                str(exc),
                False,
            )
        except Exception as exc:
            return self._fail_run(
                project_id,
                run_id,
                "UNEXPECTED_ENGINE_ERROR",
                queued.current_stage or "unknown",
                (str(exc).strip() or exc.__class__.__name__)[:500],
                False,
            )

    def resume_run(self, project_id: str, run_id: str) -> DirectionRun:
        """Queue a failed/interrupted Run from its first unfinished stage."""

        with self.repository.global_agent_lock():
            if self._has_active_agent_run():
                raise RunConflictError("another model-agent run is already active")
            if self._has_active_search_round():
                raise RunConflictError("a Creative Search round is currently running")

            def queue_resume(project: CreativeProject) -> DirectionRun:
                run = self._find_run(project, run_id)
                self._validate_run_continuation(project, run)
                budget_policy = self._expanded_resume_budget(run)
                work_order = run.work_order
                work_order_hash = run.work_order_sha256
                if budget_policy is not None and work_order is not None:
                    work_order = work_order.model_copy(
                        update={"budget_boundary": budget_policy}
                    )
                    work_order_hash = work_order_sha256(work_order)
                queued = run.model_copy(
                    update={
                        "status": "QUEUED",
                        "current_stage": "resume_queued",
                        "completed_at": None,
                        "error": None,
                        "resume_count": run.resume_count + 1,
                        "budget_policy": budget_policy,
                        "work_order": work_order,
                        "work_order_sha256": work_order_hash,
                    }
                )
                self._replace_run(project, queued)
                project.updated_at = datetime.now(timezone.utc)
                return queued

            return self.repository.mutate(project_id, queue_resume)

    def cancel_run(self, project_id: str, run_id: str) -> DirectionRun:
        def cancel(project: CreativeProject) -> DirectionRun:
            run = self._find_run(project, run_id)
            if run.status in {"SUCCEEDED", "FAILED", "CANCELLED"}:
                return run
            completed_at = datetime.now(timezone.utc)
            updates = {
                "status": "CANCELLED",
                "current_stage": "cancelled",
                "completed_at": completed_at,
            }
            cancelled = run.model_copy(update=updates)
            if cancelled.trace and cancelled.trace[-1].status == "RUNNING":
                cancelled.trace[-1] = cancelled.trace[-1].model_copy(
                    update={"status": "CANCELLED", "completed_at": completed_at}
                )
            if cancelled.stage_attempts and cancelled.stage_attempts[-1].status in {
                "QUEUED",
                "SUBMITTING",
                "RESPONSE_RECEIVED",
                "VALIDATING",
            }:
                cancelled.stage_attempts[-1] = cancelled.stage_attempts[-1].model_copy(
                    update={
                        "status": "CANCELLED",
                        "completed_at": completed_at,
                        "error_code": "CANCELLED_BY_USER",
                        "safe_message": "Agent run cancelled by user",
                    }
                )
            self._replace_run(project, cancelled)
            project.updated_at = completed_at
            return cancelled

        return self.repository.mutate(project_id, cancel)

    def select_run(self, project_id: str, request: SelectRunRequest) -> CreativeProject:
        def select(project: CreativeProject) -> CreativeProject:
            run = self._find_run(project, request.run_id)
            if run.status != "SUCCEEDED":
                raise InvalidRunStateError("only a succeeded run can be selected")
            project.selected_run_id = run.id
            if request.reason and len(request.reason.strip()) >= 3:
                project.taste_evidence.append(
                    TasteEvidence(
                        id=str(uuid4()),
                        project_id=project.id,
                        run_id=run.id,
                        evidence_type="run_selection",
                        reason=request.reason,
                        attributes=self._evidence_attributes(run),
                        created_at=datetime.now(timezone.utc),
                    )
                )
            project.updated_at = datetime.now(timezone.utc)
            return project

        return self.repository.mutate(project_id, select)

    def get_run(self, run_id: str) -> DirectionRun:
        for project in self.repository.list():
            for run in project.runs:
                if run.id == run_id:
                    return run
        raise RunNotFoundError(run_id)

    def get_run_quality_review(self, run_id: str) -> RunQualityReview:
        """Explain a persisted quality-guard conflict without changing any state."""

        run = self.get_run(run_id)
        project = self.repository.get(run.project_id)
        current = self._find_run(project, run_id)
        if not (
            current.status == "NEEDS_REVIEW"
            and (
                current.current_stage == "quality_guard"
                or (
                    current.error is not None
                    and current.error.stage == "quality_guard"
                )
            )
        ):
            raise InvalidRunStateError(
                "quality review is only available for a NEEDS_REVIEW run blocked at quality_guard"
            )
        source = self._source_for_revision_parent(project, current)
        return self._build_run_quality_review(source, current)

    def get_run_recovery(self, run_id: str) -> RunRecovery:
        """Return the real next action for any Run state, with a zero-effect boundary."""

        run = self.get_run(run_id)
        project = self.repository.get(run.project_id)
        current = self._find_run(project, run_id)

        can_resume = self._can_resume_run(project, current)
        active_corrective_child = next(
            (
                candidate
                for candidate in reversed(project.runs)
                if candidate.parent_run_id == current.id
                and candidate.run_purpose == "critic_refinement"
                and candidate.status in {"QUEUED", "RUNNING"}
            ),
            None,
        )
        can_create_corrective_revision = False
        if (
            active_corrective_child is None
            and current.status in {"SUCCEEDED", "NEEDS_REVIEW"}
        ):
            try:
                self._validate_revision_parent(project, current)
            except InvalidRunStateError:
                pass
            else:
                can_create_corrective_revision = True

        quality_review = None
        is_quality_review = (
            current.status == "NEEDS_REVIEW"
            and self._is_quality_guard_run(current)
        )
        if is_quality_review:
            try:
                source = self._source_for_revision_parent(project, current)
            except InvalidRunStateError:
                source = None
            if source is not None:
                quality_review = self._build_run_quality_review(source, current)

        if current.status in {"QUEUED", "RUNNING"}:
            category = "active"
            primary_action = "wait"
            summary = "Agent 正在理解材料并形成完整音乐方案。"
        elif current.status == "SUCCEEDED":
            if project.selected_run_id != current.id:
                category = "completed_unselected"
                primary_action = "select_run"
                summary = "创作方案已经完成；采用后即可进入真实音乐生成。"
            elif any(take.run_id == current.id for take in project.takes):
                category = "ready_to_listen"
                primary_action = "listen"
                summary = "音乐已经生成，可以直接试听并告诉 Agent 哪些地方需要调整。"
            else:
                category = "ready_to_generate"
                primary_action = "generate"
                summary = "创作方案已准备好；确认后 Agent 会自主选择合适模型生成音乐。"
        elif is_quality_review:
            category = "quality_review"
            if active_corrective_child is not None:
                primary_action = "wait"
                summary = (
                    "该冲突已经有一个追加式纠偏版本正在排队或运行；"
                    "请打开该版本查看实时进度，不要重复创建。"
                )
            elif can_create_corrective_revision:
                primary_action = "create_corrective_revision"
                summary = "当前创作已保存；Agent 可以只调整冲突部分并继续。"
            else:
                primary_action = "start_new_run"
                summary = "当前成果不足以继续调整，Agent 需要换一种创作方式重新组织。"
        elif current.status == "NEEDS_REVIEW":
            category = "review_required"
            primary_action = "start_new_run"
            summary = "这份创作仍有未决问题，当前成果已完整保留。"
        elif current.status in {"FAILED", "INTERRUPTED"} and can_resume:
            category = "resumable_failure"
            primary_action = "resume"
            summary = "已经完成的内容都已保存，Agent 可以从未完成的位置继续。"
        elif current.status in {"FAILED", "INTERRUPTED"}:
            category = "terminal_failure"
            primary_action = "start_new_run"
            summary = "创作模型连续没有完成响应；当前成果已保存，可以换一种方式继续。"
        else:
            category = "cancelled"
            primary_action = "start_new_run"
            summary = "这次创作已取消；已有记录仍然保留。"

        return RunRecovery(
            project_id=project.id,
            run_id=current.id,
            status=current.status,
            category=category,
            primary_action=primary_action,
            can_resume=can_resume,
            can_create_corrective_revision=can_create_corrective_revision,
            active_child_run_id=(
                active_corrective_child.id
                if active_corrective_child is not None
                else None
            ),
            summary=summary,
            effect_boundary=(
                "只读恢复判定：零凭据读取、零仓库写入、零外部请求；"
                "返回的动作能力严格沿用现有后端授权边界。"
            ),
            quality_review=quality_review,
        )

    def list_runs(self, project_id: str) -> list[DirectionRun]:
        return self.repository.get(project_id).runs

    def revalidate_run(self, run_id: str) -> DirectionRun:
        run = self.get_run(run_id)

        def revalidate(project: CreativeProject) -> DirectionRun:
            current = self._find_run(project, run_id)
            if current.status in {"QUEUED", "RUNNING"}:
                raise InvalidRunStateError("active run cannot be revalidated")
            if current.current_stage != "quality_guard" and (
                current.error is None or current.error.stage != "quality_guard"
            ):
                raise InvalidRunStateError("only quality-guard runs can be revalidated")
            source = current.source_snapshot
            if source is None:
                if current.source_revision != project.revision:
                    raise InvalidRunStateError(
                        "historical run input cannot be recovered because its source snapshot is missing"
                    )
                source = project.source
            try:
                # Revalidation is the explicit compatibility path for frozen
                # historical Runs.  Their derived duration snapshot may still
                # carry the provider fields compiled by an older release; do
                # not turn that migration detail into a new creative failure.
                # Newly executed Runs remain strict in Agent/heuristic admission.
                validate_direction_outputs(
                    source,
                    current.outputs,
                    allow_legacy_provider_duration_plan=True,
                )
            except QualityGateError as exc:
                current.status = "NEEDS_REVIEW"
                current.current_stage = "quality_guard"
                current.error = RunError(
                    code="QUALITY_REVIEW_REQUIRED",
                    stage="quality_guard",
                    message=str(exc),
                    retryable=False,
                )
            else:
                current.status = "SUCCEEDED"
                current.current_stage = "human_review"
                current.error = None
            current.completed_at = current.completed_at or datetime.now(timezone.utc)
            self._replace_run(project, current)
            project.status = "READY_FOR_REVIEW"
            project.updated_at = datetime.now(timezone.utc)
            return current

        return self.repository.mutate(run.project_id, revalidate)

    def export_run(self, run_id: str, format_name: str) -> tuple[str, str, str]:
        run = self.get_run(run_id)
        if run.status != "SUCCEEDED" or run.outputs.generation_package is None:
            raise InvalidRunStateError("only a succeeded run with a generation package can be exported")
        project = self.repository.get(run.project_id)
        source = run.source_snapshot or project.source
        payload = {
            "schema_version": 3,
            "export_type": "manual_generation_package",
            "project": {
                "id": project.id,
                "title": source.title,
                "creation_mode": source.creation_mode,
                "intent": source.intent,
                "target_duration_seconds": source.target_duration_seconds,
            },
            "run": {
                "id": run.id,
                "engine": run.engine,
                "engine_version": run.engine_version,
                "model": run.model,
                "source_revision": run.source_revision,
                "workflow_version": run.workflow_version,
                "planned_stages": run.planned_stages,
                "task_graph": [node.model_dump(mode="json") for node in run.task_graph],
                "work_order_sha256": run.work_order_sha256,
                "budget_policy": (
                    run.budget_policy.model_dump(mode="json")
                    if run.budget_policy is not None
                    else None
                ),
            },
            "creative_work_order": (
                run.work_order.model_dump(mode="json") if run.work_order is not None else None
            ),
            "generation_package": run.outputs.generation_package.model_dump(mode="json"),
            "music_dna": (
                run.outputs.music_dna.model_dump(mode="json") if run.outputs.music_dna else None
            ),
            "arrangement": [section.model_dump(mode="json") for section in run.outputs.arrangement],
            "sound_plan": (
                run.outputs.sound_plan.model_dump(mode="json") if run.outputs.sound_plan else None
            ),
            "song_plan": (
                run.outputs.song_plan.model_dump(mode="json") if run.outputs.song_plan else None
            ),
            "vocal_design": (
                run.outputs.vocal_design.model_dump(mode="json") if run.outputs.vocal_design else None
            ),
            "exported_at": datetime.now(timezone.utc).isoformat(),
            "boundary": "manual_only; no external platform submission was performed",
        }
        safe_stem = "".join(character if character.isalnum() else "-" for character in source.title).strip("-")
        if format_name == "json":
            return (
                json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                "application/json",
                f"{safe_stem or project.id}-generation-package.json",
            )
        if format_name != "md":
            raise ValueError("format must be json or md")
        package = run.outputs.generation_package
        sections = "\n".join(
            f"- {section.start_seconds}–{section.end_seconds}s · {section.name}: {section.narrative_function}"
            for section in run.outputs.arrangement
        )
        song_section = ""
        if run.outputs.song_plan:
            song = run.outputs.song_plan
            lyric_blocks = "\n\n".join(
                f"### {section.name}\n\n" + "\n".join(section.lyrics)
                for section in song.sections
            )
            song_section = f"""\n## Song & Lyrics\n\n**{song.working_title}** · {song.language} · {song.perspective}\n\nHook: {song.core_hook}\n\n{lyric_blocks}\n"""
        vocal_section = ""
        if run.outputs.vocal_design:
            vocal = run.outputs.vocal_design
            vocal_section = f"""\n## Vocal Design\n\n- Role: {vocal.voice_role}\n- Character: {vocal.character}\n- Vocal range: {vocal.vocal_range}\n- Delivery: {vocal.delivery}\n- Harmony: {vocal.harmony_strategy}\n"""
        markdown = f"""# {source.title} · Manual Generation Package

> Run `{run.id}` · {run.engine}/{run.model or run.engine_version}  
> Boundary: manual only. This export did not submit to an external platform.
> Vocal decision: `{package.vocal_status}`.

## 中文 Prompt

{package.prompt_zh}

## English Prompt

{package.prompt_en}

## Structure

{sections}
{song_section}
{vocal_section}

## Avoid

{chr(10).join(f'- {item}' for item in package.negative_guidance)}

## Provenance

{package.provenance_note}
"""
        return markdown, "text/markdown; charset=utf-8", f"{safe_stem or project.id}-generation-package.md"

    def provider_verification(
        self,
        provider: str,
        credential: str | None = None,
    ) -> ProviderVerificationEvidence | None:
        adapter, attribute = self._provider_verification_binding(provider)
        if credential is None:
            credential = self._adapter_api_key(adapter)
        if credential is None:
            setattr(self, attribute, None)
            return None
        evidence = self.provider_verification_store.load(provider, credential)
        setattr(self, attribute, evidence)
        return evidence

    @staticmethod
    def _adapter_api_key(adapter: object) -> str | None:
        reader = getattr(adapter, "api_key", None)
        if not callable(reader):
            return None
        credential = reader()
        return credential if isinstance(credential, str) and credential.strip() else None

    def _provider_verification_binding(self, provider: str):
        bindings = {
            "eleven_music": (self.eleven_music_adapter, "eleven_music_verification"),
            "minimax_music": (self.minimax_music_adapter, "minimax_music_verification"),
            "mureka_music": (self.mureka_music_adapter, "mureka_music_verification"),
            "stable_audio": (self.stable_audio_adapter, "stable_audio_verification"),
            "sunoapi_org": (self.sunoapi_adapter, "sunoapi_verification"),
        }
        try:
            return bindings[provider]
        except KeyError as exc:
            raise ValueError("unsupported provider verification id") from exc

    def _persist_provider_verification(
        self,
        provider: str,
        credential: str | None,
        verification: object,
    ):
        if not credential:
            # Legacy/offline adapters used by local deterministic tests do not
            # expose credentials. They may still exercise generation, but they
            # cannot create restart-persistent credential-bound evidence.
            _, attribute = self._provider_verification_binding(provider)
            setattr(self, attribute, verification)
            return verification
        evidence = self.provider_verification_store.save_success(
            provider,
            credential,
            verification,
        )
        _, attribute = self._provider_verification_binding(provider)
        setattr(self, attribute, evidence)
        return evidence

    def _invalidate_rejected_provider_verification(self, provider: str, exc: object) -> None:
        # A transient outage or rate limit does not rewrite the last successful
        # observation. A definitive authentication/authorization rejection does.
        # Some providers report authentication failure inside a successful HTTP
        # envelope, so the documented provider code must also be considered.
        provider_auth_codes = {
            "minimax_music": {"MINIMAX_1004", "MINIMAX_2049"},
            "sunoapi_org": {"CREDENTIAL_REJECTED"},
        }
        if (
            getattr(exc, "status_code", None) in {401, 403}
            or getattr(exc, "code", None) in provider_auth_codes.get(provider, set())
        ):
            self._reset_provider_verification(provider)

    def _reset_provider_verification(self, provider: str) -> None:
        _, attribute = self._provider_verification_binding(provider)
        setattr(self, attribute, None)
        self.provider_verification_store.delete(provider)

    async def verify_eleven_music_provider(self):
        credential = self._adapter_api_key(self.eleven_music_adapter)
        try:
            verification = await self.eleven_music_adapter.verify_subscription()
        except ElevenMusicError as exc:
            self._invalidate_rejected_provider_verification("eleven_music", exc)
            raise
        return self._persist_provider_verification(
            "eleven_music", credential, verification
        )

    def reset_eleven_music_verification(self) -> None:
        self._reset_provider_verification("eleven_music")

    async def verify_minimax_music_provider(self):
        credential = self._adapter_api_key(self.minimax_music_adapter)
        try:
            verification = await self.minimax_music_adapter.verify_token_plan()
        except MiniMaxMusicError as exc:
            self._invalidate_rejected_provider_verification("minimax_music", exc)
            raise
        return self._persist_provider_verification(
            "minimax_music", credential, verification
        )

    def reset_minimax_music_verification(self) -> None:
        self._reset_provider_verification("minimax_music")

    async def verify_mureka_music_provider(self):
        credential = self._adapter_api_key(self.mureka_music_adapter)
        try:
            verification = await self.mureka_music_adapter.verify_billing()
        except MurekaMusicError as exc:
            self._invalidate_rejected_provider_verification("mureka_music", exc)
            raise
        return self._persist_provider_verification(
            "mureka_music", credential, verification
        )

    def reset_mureka_music_verification(self) -> None:
        self._reset_provider_verification("mureka_music")

    async def verify_stable_audio_provider(self):
        credential = self._adapter_api_key(self.stable_audio_adapter)
        try:
            verification = await self.stable_audio_adapter.verify_balance()
        except StableAudioError as exc:
            self._invalidate_rejected_provider_verification("stable_audio", exc)
            raise
        return self._persist_provider_verification(
            "stable_audio", credential, verification
        )

    def reset_stable_audio_verification(self) -> None:
        self._reset_provider_verification("stable_audio")

    async def verify_sunoapi_provider(self):
        credential = self._adapter_api_key(self.sunoapi_adapter)
        try:
            verification = await self.sunoapi_adapter.verify_credits()
        except SunoApiError as exc:
            self._invalidate_rejected_provider_verification("sunoapi_org", exc)
            raise
        return self._persist_provider_verification(
            "sunoapi_org", credential, verification
        )

    def reset_sunoapi_verification(self) -> None:
        self._reset_provider_verification("sunoapi_org")

    async def _verify_generation_provider(self, adapter: str):
        if adapter == "eleven_music":
            return await self.verify_eleven_music_provider()
        if adapter == "minimax_music":
            return await self.verify_minimax_music_provider()
        if adapter == "mureka_music":
            return await self.verify_mureka_music_provider()
        if adapter == "stable_audio":
            return await self.verify_stable_audio_provider()
        if adapter == "sunoapi_org":
            return await self.verify_sunoapi_provider()
        raise GenerationProviderUnavailableError(f"unknown generation adapter: {adapter}")

    async def retry_generation_verification(
        self,
        job_id: str,
        request: RetryGenerationVerificationRequest,
    ) -> GenerationJob:
        """Retry only the read-only access check for a pre-submission Job.

        This deliberately never calls a music-generation endpoint. A successful
        check reopens the frozen Job for a fresh, explicit user authorization;
        a failed check keeps the Job non-executable and records the latest
        credential-safe verification error.
        """

        job = self.get_generation_job(job_id)
        if request.expected_request_sha256 != job.request_sha256:
            raise GenerationJobConflictError(
                "generation request changed; create a new zero-cost preflight"
            )
        if job.submitted_at is not None or job.error is None:
            raise GenerationJobConflictError(
                "only a pre-submission verification failure can be retried"
            )
        if job.error.ambiguous_submission:
            raise GenerationReconciliationError(
                "UNKNOWN_SUBMISSION cannot enter verification retry; reconcile it first",
                code="UNKNOWN_SUBMISSION_VERIFICATION_RETRY_FORBIDDEN",
            )
        if job.error.code not in READ_ONLY_VERIFICATION_RETRY_CODES:
            raise GenerationJobConflictError(
                "this Job was not blocked by a retryable read-only verification error"
            )
        if job.status not in {"REJECTED", "VERIFICATION_FAILED"}:
            raise GenerationJobConflictError(
                "the Job is not in a retryable verification-failure state"
            )

        try:
            await self._verify_generation_provider(job.adapter)
        except (
            ElevenMusicCredentialMissingError,
            ElevenMusicVerificationError,
            MiniMaxMusicCredentialMissingError,
            MiniMaxMusicVerificationError,
            MurekaMusicCredentialMissingError,
            MurekaMusicVerificationError,
            StableAudioCredentialMissingError,
            StableAudioVerificationError,
        ) as exc:
            now = datetime.now(timezone.utc)

            def retain_failure(latest: CreativeProject) -> GenerationJob:
                current = self._find_generation_job(latest, job_id)
                if current.submitted_at is not None:
                    raise GenerationJobConflictError(
                        "the Job crossed the provider-submission boundary"
                    )
                failed = current.model_copy(
                    update={
                        "status": "VERIFICATION_FAILED",
                        "error": GenerationJobError(
                            code=exc.code,
                            message=str(exc),
                            ambiguous_submission=False,
                        ),
                        "completed_at": now,
                    }
                )
                self._replace_generation_job(latest, failed)
                latest.updated_at = now
                return failed

            return self.repository.mutate(job.project_id, retain_failure)
        except (
            ElevenMusicRejectedError,
            MiniMaxMusicRejectedError,
            MurekaMusicRejectedError,
            StableAudioRejectedError,
        ) as exc:
            raise GenerationJobConflictError(
                f"Provider explicitly rejected the read-only verification: {exc.code}"
            ) from exc
        except (
            ElevenMusicError,
            MiniMaxMusicError,
            MurekaMusicError,
            StableAudioError,
        ) as exc:
            now = datetime.now(timezone.utc)

            def retain_unexpected_failure(latest: CreativeProject) -> GenerationJob:
                current = self._find_generation_job(latest, job_id)
                failed = current.model_copy(
                    update={
                        "status": "VERIFICATION_FAILED",
                        "error": GenerationJobError(
                            code=exc.code,
                            message=str(exc),
                            ambiguous_submission=False,
                        ),
                        "completed_at": now,
                    }
                )
                self._replace_generation_job(latest, failed)
                latest.updated_at = now
                return failed

            return self.repository.mutate(job.project_id, retain_unexpected_failure)

        now = datetime.now(timezone.utc)

        def reopen(latest: CreativeProject) -> GenerationJob:
            current = self._find_generation_job(latest, job_id)
            if current.submitted_at is not None:
                raise GenerationJobConflictError(
                    "the Job crossed the provider-submission boundary"
                )
            reopened = current.model_copy(
                update={
                    "status": "AWAITING_AUTHORIZATION",
                    "error": None,
                    "authorized_at": None,
                    "completed_at": None,
                }
            )
            self._replace_generation_job(latest, reopened)
            # This is still the exact frozen request.  It merely crossed the
            # read-only account-verification boundary again, so expose the
            # batch as ready for one explicit resume confirmation.  Do not
            # submit it here and do not revive unrelated rejected routes.
            for batch in latest.generation_batches:
                if reopened.id not in batch.job_ids:
                    continue
                batch.status = "AUTHORIZED"
                batch.pause_code = None
                batch.pause_message = None
                batch.updated_at = now
            latest.updated_at = now
            return reopened

        return self.repository.mutate(job.project_id, reopen)

    def preview_generation_projection(
        self,
        project_id: str,
        request: GenerationProjectionRequest,
    ) -> GenerationProjectionPreview:
        """Compile the exact local provider payload without writes or provider I/O."""

        project = self.repository.get(project_id)
        run = self._find_run(project, request.run_id)
        return self._compile_generation_projection(project, run, request)

    @staticmethod
    def _generation_intent_binding_sha256(
        project: CreativeProject,
        run: DirectionRun,
    ) -> str:
        """Return the immutable generation binding for a persisted direction.

        New runs already carry a frozen ``CreativeContract`` and must keep its
        original hash.  Older runs legitimately predate that contract.  They
        must not be upgraded by inventing a CreativeContract or by accepting a
        missing optimistic-concurrency value.  Instead, derive a read-only,
        versioned hash over the exact frozen source and fields consumed by the
        generation compiler.  The public wire field retains its historical
        ``creative_contract_sha256`` name for compatibility, but this legacy
        branch is explicitly *not* a reconstructed CreativeContract.
        """

        if run.creative_contract_sha256 is not None:
            return run.creative_contract_sha256

        return canonical_sha256(
            {
                "version": "legacy-generation-intent-binding-v1",
                "project_id": project.id,
                "project_source": project.source.model_dump(mode="json"),
                "run_id": run.id,
                "source_revision": run.source_revision,
                "source_snapshot": (
                    run.source_snapshot.model_dump(mode="json")
                    if run.source_snapshot is not None
                    else None
                ),
                "source_asset_snapshot": [
                    asset.model_dump(mode="json")
                    for asset in run.source_asset_snapshot
                ],
                "work_order": (
                    run.work_order.model_dump(mode="json")
                    if run.work_order is not None
                    else None
                ),
                "work_order_sha256": run.work_order_sha256,
                "revision_basis": (
                    run.revision_basis.model_dump(mode="json")
                    if run.revision_basis is not None
                    else None
                ),
                "generation_outputs": {
                    "creative_brief": (
                        run.outputs.creative_brief.model_dump(mode="json")
                        if run.outputs.creative_brief is not None
                        else None
                    ),
                    "emotion_profile": (
                        run.outputs.emotion_profile.model_dump(mode="json")
                        if run.outputs.emotion_profile is not None
                        else None
                    ),
                    "music_dna": (
                        run.outputs.music_dna.model_dump(mode="json")
                        if run.outputs.music_dna is not None
                        else None
                    ),
                    "song_plan": (
                        run.outputs.song_plan.model_dump(mode="json")
                        if run.outputs.song_plan is not None
                        else None
                    ),
                    "arrangement": [
                        section.model_dump(mode="json")
                        for section in run.outputs.arrangement
                    ],
                    "vocal_design": (
                        run.outputs.vocal_design.model_dump(mode="json")
                        if run.outputs.vocal_design is not None
                        else None
                    ),
                    "sound_plan": (
                        run.outputs.sound_plan.model_dump(mode="json")
                        if run.outputs.sound_plan is not None
                        else None
                    ),
                    "generation_package": (
                        run.outputs.generation_package.model_dump(mode="json")
                        if run.outputs.generation_package is not None
                        else None
                    ),
                    "duration_plan": (
                        run.outputs.duration_plan.model_dump(mode="json")
                        if run.outputs.duration_plan is not None
                        else None
                    ),
                },
            }
        )

    def preview_autonomous_generation(
        self,
        project_id: str,
        request: AutonomousGenerationPreviewRequest,
    ) -> AutonomousGenerationPreview:
        """Select and price one route without a provider call or repository write."""

        projection_request, decision = self.choose_generation_route(project_id, request)
        # A preview is deliberately zero-write: a creator may inspect the route
        # for any succeeded version before deciding whether to make it primary.
        # The selection boundary remains mandatory when authorization creates a
        # GenerationJob below.
        project = self.repository.get(project_id)
        run = self._find_run(project, request.run_id)
        projection_preview = self._compile_generation_projection(
            project,
            run,
            projection_request,
            allow_unselected_run=True,
        )
        quote = GenerationQuote(
            **projection_preview.projection.billing.as_generation_quote_kwargs()
        )
        return AutonomousGenerationPreview(
            project_id=project.id,
            run_id=run.id,
            creative_contract_sha256=self._generation_intent_binding_sha256(
                project, run
            ),
            route_decision=decision,
            quote=quote,
            payload_sha256=projection_preview.projection.payload_sha256,
            max_paid_outputs=quote.max_paid_outputs,
        )

    def preview_generation_batch(
        self,
        project_id: str,
        request: GenerationBatchPreviewRequest,
    ) -> GenerationBatchPreview:
        """Compile every authorized comparison route without writes or provider I/O."""

        project = self.repository.get(project_id)
        run = self._find_run(project, request.run_id)
        binding_sha256 = self._generation_intent_binding_sha256(project, run)
        if request.expected_creative_contract_sha256 is not None:
            if binding_sha256 != request.expected_creative_contract_sha256:
                raise GenerationJobConflictError(
                    "创作上下文已变化，请重新打开当前方案后再准备生成"
                )
        _recommended_request, recommended = self.choose_generation_route(
            project_id,
            AutonomousGenerationPreviewRequest(
                run_id=request.run_id,
                expected_creative_contract_sha256=request.expected_creative_contract_sha256,
            ),
        )
        compatible = [
            item
            for item in recommended.candidate_evidence
            if item.projection_status == "COMPATIBLE"
        ]
        if request.mode == "agent_recommended":
            selected = [
                item for item in compatible if item.adapter == recommended.adapter
            ]
        elif request.mode == "selected_provider":
            selected = [
                item
                for item in compatible
                if item.adapter == request.requested_adapter
            ]
            if not selected:
                configured = any(
                    item.adapter == request.requested_adapter
                    for item in recommended.candidate_evidence
                )
                if not configured:
                    raise GenerationProviderUnavailableError(
                        "你选择的音乐服务尚未配置或当前不可用，请在设置中完成验证"
                    )
                raise GenerationPreflightError(
                    "你选择的音乐服务无法完整承载当前方案；未提交、未扣费。"
                    "请选择其他服务或改用 Agent 推荐。",
                    code="SELECTED_GENERATION_ROUTE_INCOMPATIBLE",
                )
        elif request.mode == "selected_providers":
            compatible_by_adapter = {item.adapter: item for item in compatible}
            selected = [
                compatible_by_adapter[adapter]
                for adapter in request.requested_adapters
                if adapter in compatible_by_adapter
            ]
            missing = [
                adapter
                for adapter in request.requested_adapters
                if adapter not in compatible_by_adapter
            ]
            if missing:
                configured_adapters = {
                    item.adapter for item in recommended.candidate_evidence
                }
                unavailable = [
                    adapter for adapter in missing if adapter not in configured_adapters
                ]
                if unavailable:
                    raise GenerationProviderUnavailableError(
                        "你选择的音乐服务尚未配置或当前不可用："
                        + ", ".join(unavailable)
                    )
                raise GenerationPreflightError(
                    "你选择的部分音乐服务无法完整承载当前方案；"
                    "没有提交、没有扣费。请取消这些模型或改用全部兼容模型。",
                    code="SELECTED_GENERATION_ROUTE_INCOMPATIBLE",
                )
        else:
            selected = compatible
        if not selected:
            raise GenerationPreflightError(
                "当前没有能完整承载这版方案的已配置音乐服务；未提交、未扣费。",
                code="NO_COMPATIBLE_GENERATION_ROUTE",
            )

        routes: list[GenerationBatchRoutePreview] = []
        for evidence in selected:
            projection_request = self._projection_request_for_candidate(
                project,
                run.id,
                evidence.adapter,
                evidence.model_id,
            )
            projection_preview = self._compile_generation_projection(
                project,
                run,
                projection_request,
                allow_unselected_run=True,
            )
            quote = GenerationQuote(
                **projection_preview.projection.billing.as_generation_quote_kwargs()
            )
            decision = self._route_decision_for_candidate(
                recommended,
                evidence,
                compiler_version=projection_preview.projection.compiler_version,
                selection_mode=request.mode,
            )
            routes.append(
                GenerationBatchRoutePreview(
                    adapter=evidence.adapter,
                    provider=evidence.provider,
                    model_id=projection_preview.projection.model_id,
                    projection_request=projection_request,
                    route_decision=decision,
                    quote=quote,
                    input_brief_sha256=projection_preview.input_brief_sha256,
                    intent_sha256=projection_preview.intent_sha256,
                    payload_sha256=projection_preview.projection.payload_sha256,
                    max_paid_outputs=quote.max_paid_outputs or 1,
                )
            )
        selected_adapters = {item.adapter for item in routes}
        excluded = [
            item
            for item in recommended.candidate_evidence
            if item.adapter not in selected_adapters
        ]
        total_outputs = sum(item.max_paid_outputs for item in routes)
        preview_seed = {
            "version": "generation-batch-preview-v1",
            "project_id": project.id,
            "run_id": run.id,
            "creative_contract_sha256": binding_sha256,
            "mode": request.mode,
            "requested_adapter": request.requested_adapter,
            "requested_adapters": request.requested_adapters,
            "routes": [
                {
                    "adapter": item.adapter,
                    "provider": item.provider,
                    "model_id": item.model_id,
                    "projection_request": item.projection_request.model_dump(mode="json"),
                    "route_decision_sha256": item.route_decision.decision_sha256,
                    "quote": {
                        "billing_mode": item.quote.billing_mode,
                        "pricing_source_url": item.quote.pricing_source_url,
                        "rate_usd_per_minute": item.quote.rate_usd_per_minute,
                        "estimated_cost_usd": item.quote.estimated_cost_usd,
                        "max_cost_usd": item.quote.max_cost_usd,
                        "catalog_value_cny": item.quote.catalog_value_cny,
                        "estimated_points_if_fallback": (
                            item.quote.estimated_points_if_fallback
                        ),
                        "max_generation_requests": item.quote.max_generation_requests,
                        "max_paid_outputs": item.quote.max_paid_outputs,
                        "estimated_provider_credits": (
                            item.quote.estimated_provider_credits
                        ),
                        "provider_credit_unit": item.quote.provider_credit_unit,
                        "quota_statement": item.quote.quota_statement,
                        "boundary": item.quote.boundary,
                    },
                    "input_brief_sha256": item.input_brief_sha256,
                    "intent_sha256": item.intent_sha256,
                    "payload_sha256": item.payload_sha256,
                    "max_paid_outputs": item.max_paid_outputs,
                }
                for item in routes
            ],
            "excluded_routes": [item.model_dump(mode="json") for item in excluded],
            "total_generation_requests": len(routes),
            "total_paid_outputs": total_outputs,
        }
        return GenerationBatchPreview(
            project_id=project.id,
            run_id=run.id,
            creative_contract_sha256=binding_sha256,
            mode=request.mode,
            requested_adapter=request.requested_adapter,
            requested_adapters=request.requested_adapters,
            routes=routes,
            excluded_routes=excluded,
            total_generation_requests=len(routes),
            total_paid_outputs=total_outputs,
            batch_preview_sha256=canonical_sha256(preview_seed),
        )

    def _projection_request_for_candidate(
        self,
        project: CreativeProject,
        run_id: str,
        adapter: str,
        model_id: str | None,
    ) -> GenerationProjectionRequest:
        target_seconds = project.source.target_duration_seconds
        max_cost_usd = None
        if adapter == "eleven_music":
            estimate = (
                ELEVEN_MUSIC_RATE_USD_PER_MINUTE
                * Decimal(target_seconds)
                / Decimal(60)
            ).quantize(Decimal("0.000001"), rounding=ROUND_CEILING)
            max_cost_usd = float(max(Decimal("0.10"), estimate))
        return GenerationProjectionRequest(
            run_id=run_id,
            adapter=adapter,  # type: ignore[arg-type]
            model_id=model_id,  # type: ignore[arg-type]
            duration_mode="custom",
            duration_seconds=target_seconds,
            max_cost_usd=max_cost_usd,
        )

    @staticmethod
    def _route_decision_for_candidate(
        base: GenerationRouteDecision,
        selected: GenerationRouteCandidateEvidence,
        *,
        compiler_version: str,
        selection_mode: str,
    ) -> GenerationRouteDecision:
        reasons = list(selected.reasons)
        if selection_mode == "selected_provider":
            reasons.append("创作者在付费预览中明确选择了这条兼容路线")
        elif selection_mode == "selected_providers":
            reasons.append("创作者在付费预览中明确选择了这条多模型对比路线")
        elif selection_mode == "compare_all_compatible":
            reasons.append("本路线属于本次全部兼容模型对比")
        seed = {
            "version": "generation-route-v2",
            "adapter": selected.adapter,
            "provider": selected.provider,
            "model_id": selected.model_id,
            "reason": "；".join(reasons),
            "capability_match": reasons,
            "evidence_version": base.evidence_version,
            "candidate_evidence": [
                item.model_dump(mode="json") for item in base.candidate_evidence
            ],
            "search_advisories": base.search_advisories,
            "selection_mode": selection_mode,
        }
        return GenerationRouteDecision(
            version="generation-route-v2",
            adapter=selected.adapter,
            provider=selected.provider,
            model_id=selected.model_id,  # type: ignore[arg-type]
            reason="；".join(reasons),
            capability_match=reasons,
            alternatives_considered=[
                item.adapter
                for item in base.candidate_evidence
                if item.adapter != selected.adapter
            ],
            evidence_version=base.evidence_version,
            candidate_evidence=base.candidate_evidence,
            search_advisories=base.search_advisories,
            compiler_version=compiler_version,
            created_at=datetime.now(timezone.utc),
            decision_sha256=canonical_sha256(seed),
        )

    def create_generation_batch(
        self,
        project_id: str,
        request: ConfirmGenerationBatchRequest,
    ) -> tuple[GenerationBatch, list[GenerationJob]]:
        """Persist one auditable authorization over one or more provider jobs."""

        if not request.rights_attested or not request.authorize:
            raise GenerationJobConflictError("请先完成权利确认")
        project = self.repository.get(project_id)
        unresolved = next(
            (
                job
                for job in reversed(project.generation_jobs)
                if job.status == "UNKNOWN_SUBMISSION"
            ),
            None,
        )
        if unresolved is not None:
            raise GenerationReconciliationError(
                "上一次音乐提交的结果仍不确定；必须先核对并处理原请求，"
                "系统不会创建新的付费生成批次来碰运气",
                code="UNRESOLVED_UNKNOWN_SUBMISSION",
            )
        existing = next(
            (
                batch
                for batch in project.generation_batches
                if batch.batch_preview_sha256 == request.expected_batch_preview_sha256
            ),
            None,
        )
        if existing is not None:
            jobs = [
                self._find_generation_job(project, job_id)
                for job_id in existing.job_ids
            ]
            return existing, jobs
        preview = self.preview_generation_batch(
            project_id,
            GenerationBatchPreviewRequest(
                run_id=request.run_id,
                mode=request.mode,
                requested_adapter=request.requested_adapter,
                requested_adapters=request.requested_adapters,
                expected_creative_contract_sha256=(
                    request.expected_creative_contract_sha256
                ),
            ),
        )
        if preview.batch_preview_sha256 != request.expected_batch_preview_sha256:
            raise GenerationJobConflictError(
                "生成路线、费用或输出数量在预览后已变化；请刷新后再确认"
            )
        jobs: list[GenerationJob] = []
        route_bindings: list[GenerationBatchRouteBinding] = []
        for route in preview.routes:
            job = self.create_generation_job(
                project_id,
                CreateGenerationJobRequest(
                    **route.projection_request.model_dump(),
                    terms_attested=True,
                    expected_input_brief_sha256=route.input_brief_sha256,
                    expected_intent_sha256=route.intent_sha256,
                    expected_payload_sha256=route.payload_sha256,
                ),
            )

            def bind_route(latest: CreativeProject) -> GenerationJob:
                current = self._find_generation_job(latest, job.id)
                if current.route_decision is None:
                    current.route_decision = route.route_decision
                elif (
                    current.route_decision.decision_sha256
                    != route.route_decision.decision_sha256
                ):
                    raise GenerationJobConflictError(
                        "已有生成任务的路线证据与当前批次不一致"
                    )
                return current

            job = self.repository.mutate(project_id, bind_route)
            jobs.append(job)
            route_bindings.append(
                GenerationBatchRouteBinding(
                    adapter=route.adapter,
                    provider=route.provider,
                    model_id=route.model_id,
                    job_id=job.id,
                    payload_sha256=route.payload_sha256,
                    route_decision_sha256=route.route_decision.decision_sha256,
                    max_paid_outputs=route.max_paid_outputs,
                )
            )
        now = datetime.now(timezone.utc)
        candidate = GenerationBatch(
            id=str(uuid4()),
            project_id=project_id,
            run_id=request.run_id,
            mode=request.mode,
            requested_adapter=request.requested_adapter,
            requested_adapters=request.requested_adapters,
            creative_contract_sha256=preview.creative_contract_sha256,
            batch_preview_sha256=preview.batch_preview_sha256,
            routes=route_bindings,
            job_ids=[job.id for job in jobs],
            total_generation_requests=preview.total_generation_requests,
            total_paid_outputs=preview.total_paid_outputs,
            created_at=now,
            updated_at=now,
        )

        def append_batch(latest: CreativeProject) -> GenerationBatch:
            current = next(
                (
                    item
                    for item in latest.generation_batches
                    if item.batch_preview_sha256 == candidate.batch_preview_sha256
                ),
                None,
            )
            if current is not None:
                return current
            existing_job_ids = {job.id for job in latest.generation_jobs}
            if any(job_id not in existing_job_ids for job_id in candidate.job_ids):
                raise GenerationJobConflictError(
                    "生成批次包含尚未持久化的任务，已停止提交"
                )
            latest.generation_batches.append(candidate)
            latest.updated_at = now
            return candidate

        batch = self.repository.mutate(project_id, append_batch)
        return batch, jobs

    def refresh_generation_batch_status(
        self,
        project_id: str,
        batch_id: str,
    ) -> GenerationBatch:
        def refresh(project: CreativeProject) -> GenerationBatch:
            batch = next(
                (item for item in project.generation_batches if item.id == batch_id),
                None,
            )
            if batch is None:
                raise GenerationJobNotFoundError(batch_id)
            statuses = [
                self._find_generation_job(project, job_id).status
                for job_id in batch.job_ids
            ]
            if all(status == "VERIFIED" for status in statuses):
                next_status = "COMPLETED"
            elif all(
                status
                in {
                    "VERIFICATION_FAILED",
                    "REJECTED",
                    "RECONCILED_NO_RESULT",
                    "VALIDATION_FAILED",
                }
                for status in statuses
            ):
                next_status = "FAILED"
            elif all(status == "AWAITING_AUTHORIZATION" for status in statuses):
                next_status = (
                    "PAUSED" if batch.status == "PAUSED" else "AUTHORIZED"
                )
            elif any(status == "SUBMITTING" for status in statuses):
                next_status = "RUNNING"
            elif batch.status == "PAUSED" and any(
                status == "AWAITING_AUTHORIZATION" for status in statuses
            ):
                next_status = "PAUSED"
            else:
                # A mixture of completed/failed/unknown and never-submitted jobs is
                # paused or partially delivered, not actively running.
                next_status = "PARTIAL"
            batch.status = next_status
            if next_status != "PAUSED":
                batch.pause_code = None
                batch.pause_message = None
            batch.updated_at = datetime.now(timezone.utc)
            return batch

        return self.repository.mutate(project_id, refresh)

    @staticmethod
    def _generation_execution_request(job: GenerationJob) -> ExecuteGenerationJobRequest:
        return ExecuteGenerationJobRequest(
            authorize=True,
            expected_request_sha256=job.request_sha256,
            expected_max_cost_usd=(
                job.quote.max_cost_usd
                if job.quote.billing_mode == "metered_usd"
                else None
            ),
            expected_max_generation_requests=(
                job.quote.max_generation_requests
                if job.quote.billing_mode != "metered_usd"
                else None
            ),
            expected_max_paid_outputs=job.quote.max_paid_outputs,
        )

    def claim_generation_batch_job(
        self,
        project_id: str,
        batch_id: str,
        job_id: str,
        *,
        continuation_authorization_id: str | None = None,
    ) -> tuple[GenerationJob, bool]:
        """Claim one frozen route using the batch's original authorization time."""

        job = self.get_generation_job(job_id)
        return self._claim_generation_job(
            job_id,
            self._generation_execution_request(job),
            authorized_batch=(project_id, batch_id),
            continuation_authorization_id=continuation_authorization_id,
        )

    @staticmethod
    def _generation_batch_continuation_request_seed(
        *,
        project_id: str,
        batch_id: str,
        batch_preview_sha256: str,
        acknowledged_unknown_job_ids: list[str],
        authorized_pending_job_ids: list[str],
        authorized_generation_requests: int,
        authorized_max_paid_outputs: int,
    ) -> dict[str, object]:
        return {
            "version": "generation-batch-continuation-request-v1",
            "project_id": project_id,
            "batch_id": batch_id,
            "batch_preview_sha256": batch_preview_sha256,
            "acknowledged_unknown_job_ids": acknowledged_unknown_job_ids,
            "authorized_pending_job_ids": authorized_pending_job_ids,
            "authorized_generation_requests": authorized_generation_requests,
            "authorized_max_paid_outputs": authorized_max_paid_outputs,
        }

    @staticmethod
    def _generation_batch_continuation_authorization_seed(
        *,
        authorization_id: str,
        project_id: str,
        batch_id: str,
        batch_preview_sha256: str,
        acknowledged_unknown_job_ids: list[str],
        authorized_pending_job_ids: list[str],
        authorized_generation_requests: int,
        authorized_max_paid_outputs: int,
        request_sha256: str,
        authorized_at: datetime,
    ) -> dict[str, object]:
        return {
            "version": "generation-batch-continuation-authorization-v1",
            "id": authorization_id,
            "project_id": project_id,
            "batch_id": batch_id,
            "batch_preview_sha256": batch_preview_sha256,
            "acknowledged_unknown_job_ids": acknowledged_unknown_job_ids,
            "authorized_pending_job_ids": authorized_pending_job_ids,
            "authorized_generation_requests": authorized_generation_requests,
            "authorized_max_paid_outputs": authorized_max_paid_outputs,
            "request_sha256": request_sha256,
            "authorized_at": authorized_at.isoformat(),
        }

    @staticmethod
    def _find_generation_batch_continuation_authorization(
        batch: GenerationBatch,
        authorization_id: str,
    ) -> GenerationBatchContinuationAuthorization:
        authorization = next(
            (
                item
                for item in batch.continuation_authorizations
                if item.id == authorization_id
            ),
            None,
        )
        if authorization is None:
            raise GenerationJobConflictError(
                "这次继续操作没有对应的持久化确认，已停止提交"
            )
        return authorization

    def _assert_generation_batch_continuation_scope(
        self,
        project: CreativeProject,
        batch: GenerationBatch,
        authorization: GenerationBatchContinuationAuthorization,
        *,
        require_initial_pending_match: bool,
    ) -> list[GenerationJob]:
        """Revalidate the exact persisted allow-list at a provider-call boundary."""

        try:
            authorization = GenerationBatchContinuationAuthorization.model_validate(
                authorization.model_dump(mode="json")
            )
        except ValidationError as exc:
            raise GenerationJobConflictError(
                "继续授权记录完整性校验失败，已停止提交"
            ) from exc
        if (
            authorization.project_id != project.id
            or authorization.batch_id != batch.id
            or batch.project_id != project.id
            or authorization.batch_preview_sha256 != batch.batch_preview_sha256
        ):
            raise GenerationJobConflictError(
                "继续授权与原项目或批次不一致，已停止提交"
            )
        jobs = [self._find_generation_job(project, job_id) for job_id in batch.job_ids]
        jobs_by_id = {job.id: job for job in jobs}
        if len(jobs_by_id) != len(batch.job_ids):
            raise GenerationJobConflictError("原生成批次的任务集合不完整，已停止提交")
        routes_by_job_id = {route.job_id: route for route in batch.routes}
        if set(routes_by_job_id) != set(jobs_by_id):
            raise GenerationJobConflictError("原生成批次的路线集合不完整，已停止提交")
        unknown_job_ids = sorted(
            job.id for job in jobs if job.status == "UNKNOWN_SUBMISSION"
        )
        if unknown_job_ids != authorization.acknowledged_unknown_job_ids:
            raise GenerationReconciliationError(
                "生成任务的未知状态集合已变化；需要重新确认后才能继续其他服务",
                code="GENERATION_BATCH_CONTINUATION_SCOPE_CHANGED",
            )
        authorized_ids = set(authorization.authorized_pending_job_ids)
        if any(job_id not in jobs_by_id for job_id in authorized_ids):
            raise GenerationJobConflictError(
                "继续授权包含不属于原批次的任务，已停止提交"
            )
        pending_job_ids = sorted(
            job.id for job in jobs if job.status == "AWAITING_AUTHORIZATION"
        )
        if require_initial_pending_match:
            if pending_job_ids != authorization.authorized_pending_job_ids:
                raise GenerationJobConflictError(
                    "尚未提交任务集合已变化；请刷新后重新确认"
                )
        elif any(job_id not in authorized_ids for job_id in pending_job_ids):
            raise GenerationJobConflictError(
                "检测到未包含在继续白名单中的待提交任务，已停止提交"
            )
        submitting_outside_allowlist = [
            job.id
            for job in jobs
            if job.status == "SUBMITTING" and job.id not in authorized_ids
        ]
        if submitting_outside_allowlist:
            raise GenerationJobConflictError(
                "检测到未包含在继续白名单中的执行中任务，已停止提交"
            )
        authorized_jobs = [jobs_by_id[job_id] for job_id in authorized_ids]
        for job in authorized_jobs:
            route = routes_by_job_id[job.id]
            if (
                route.payload_sha256 != job.payload_sha256
                or route.max_paid_outputs != (job.quote.max_paid_outputs or 1)
            ):
                raise GenerationJobConflictError(
                    "继续授权中的任务与原批次路线不一致，已停止提交"
                )
        authorized_outputs = sum(
            routes_by_job_id[job.id].max_paid_outputs for job in authorized_jobs
        )
        if (
            authorization.authorized_generation_requests != len(authorized_ids)
            or authorization.authorized_max_paid_outputs != authorized_outputs
        ):
            raise GenerationJobConflictError(
                "继续授权的请求数或输出上限与原批次不一致，已停止提交"
            )
        request_seed = self._generation_batch_continuation_request_seed(
            project_id=project.id,
            batch_id=batch.id,
            batch_preview_sha256=batch.batch_preview_sha256,
            acknowledged_unknown_job_ids=authorization.acknowledged_unknown_job_ids,
            authorized_pending_job_ids=authorization.authorized_pending_job_ids,
            authorized_generation_requests=(
                authorization.authorized_generation_requests
            ),
            authorized_max_paid_outputs=authorization.authorized_max_paid_outputs,
        )
        if canonical_sha256(request_seed) != authorization.request_sha256:
            raise GenerationJobConflictError("继续授权请求校验失败，已停止提交")
        return jobs

    def authorize_generation_batch_continuation(
        self,
        project_id: str,
        batch_id: str,
        request: ResumeGenerationBatchRequest,
    ) -> GenerationBatchContinuationAuthorization:
        """Persist one exact, idempotent permission to skip frozen UNKNOWN jobs."""

        if not request.continue_after_unknown:
            raise GenerationJobConflictError("这不是 UNKNOWN 后继续操作")
        acknowledged_unknown_job_ids = sorted(request.acknowledged_unknown_job_ids)
        authorized_pending_job_ids = sorted(request.authorized_pending_job_ids)
        expected_generation_requests = request.expected_generation_requests
        expected_max_paid_outputs = request.expected_max_paid_outputs
        if expected_generation_requests is None or expected_max_paid_outputs is None:
            raise GenerationJobConflictError("继续授权缺少请求数或输出数量确认")
        request_seed = self._generation_batch_continuation_request_seed(
            project_id=project_id,
            batch_id=batch_id,
            batch_preview_sha256=request.expected_batch_preview_sha256,
            acknowledged_unknown_job_ids=acknowledged_unknown_job_ids,
            authorized_pending_job_ids=authorized_pending_job_ids,
            authorized_generation_requests=expected_generation_requests,
            authorized_max_paid_outputs=expected_max_paid_outputs,
        )
        request_sha256 = canonical_sha256(request_seed)

        def persist(
            project: CreativeProject,
        ) -> GenerationBatchContinuationAuthorization:
            batch = next(
                (item for item in project.generation_batches if item.id == batch_id),
                None,
            )
            if batch is None:
                raise GenerationJobNotFoundError(batch_id)
            if batch.batch_preview_sha256 != request.expected_batch_preview_sha256:
                raise GenerationJobConflictError(
                    "这次继续操作与原生成批次不一致，已停止提交"
                )
            existing = next(
                (
                    item
                    for item in batch.continuation_authorizations
                    if item.request_sha256 == request_sha256
                ),
                None,
            )
            if existing is not None:
                self._assert_generation_batch_continuation_scope(
                    project,
                    batch,
                    existing,
                    require_initial_pending_match=False,
                )
                return existing
            jobs = [
                self._find_generation_job(project, job_id) for job_id in batch.job_ids
            ]
            if any(job.status == "SUBMITTING" for job in jobs):
                raise GenerationJobConflictError(
                    "这批音乐已有任务正在提交，不能扩大继续范围"
                )
            current_unknown_job_ids = sorted(
                job.id for job in jobs if job.status == "UNKNOWN_SUBMISSION"
            )
            current_pending_jobs = [
                job for job in jobs if job.status == "AWAITING_AUTHORIZATION"
            ]
            current_pending_job_ids = sorted(job.id for job in current_pending_jobs)
            if not current_unknown_job_ids:
                raise GenerationJobConflictError(
                    "当前批次没有结果未知的任务，请使用普通继续操作"
                )
            if not current_pending_jobs:
                raise GenerationJobConflictError("当前批次没有尚未提交的任务")
            if current_unknown_job_ids != acknowledged_unknown_job_ids:
                raise GenerationJobConflictError(
                    "确认的未知任务与服务器记录不一致，已停止提交"
                )
            if current_pending_job_ids != authorized_pending_job_ids:
                raise GenerationJobConflictError(
                    "确认的待提交任务与服务器记录不一致，已停止提交"
                )
            current_generation_requests = len(current_pending_jobs)
            current_max_paid_outputs = sum(
                job.quote.max_paid_outputs or 1 for job in current_pending_jobs
            )
            if (
                current_generation_requests != expected_generation_requests
                or current_max_paid_outputs != expected_max_paid_outputs
            ):
                raise GenerationJobConflictError(
                    "确认的请求数或最大输出数与服务器记录不一致，已停止提交"
                )
            now = datetime.now(timezone.utc)
            authorization_id = str(uuid4())
            authorization_seed = (
                self._generation_batch_continuation_authorization_seed(
                    authorization_id=authorization_id,
                    project_id=project.id,
                    batch_id=batch.id,
                    batch_preview_sha256=batch.batch_preview_sha256,
                    acknowledged_unknown_job_ids=acknowledged_unknown_job_ids,
                    authorized_pending_job_ids=authorized_pending_job_ids,
                    authorized_generation_requests=current_generation_requests,
                    authorized_max_paid_outputs=current_max_paid_outputs,
                    request_sha256=request_sha256,
                    authorized_at=now,
                )
            )
            authorization = GenerationBatchContinuationAuthorization(
                id=authorization_id,
                project_id=project.id,
                batch_id=batch.id,
                batch_preview_sha256=batch.batch_preview_sha256,
                acknowledged_unknown_job_ids=acknowledged_unknown_job_ids,
                authorized_pending_job_ids=authorized_pending_job_ids,
                authorized_generation_requests=current_generation_requests,
                authorized_max_paid_outputs=current_max_paid_outputs,
                request_sha256=request_sha256,
                authorized_at=now,
                authorization_sha256=canonical_sha256(authorization_seed),
            )
            batch.continuation_authorizations.append(authorization)
            batch.updated_at = now
            project.updated_at = now
            return authorization

        authorization = self.repository.mutate(project_id, persist)
        self.validate_generation_batch_continuation(
            project_id,
            batch_id,
            continuation_authorization_id=authorization.id,
        )
        return authorization

    def validate_generation_batch_continuation(
        self,
        project_id: str,
        batch_id: str,
        *,
        continuation_authorization_id: str,
    ) -> GenerationBatchContinuationAuthorization:
        project = self.repository.get(project_id)
        batch = next(
            (item for item in project.generation_batches if item.id == batch_id),
            None,
        )
        if batch is None:
            raise GenerationJobNotFoundError(batch_id)
        authorization = self._find_generation_batch_continuation_authorization(
            batch,
            continuation_authorization_id,
        )
        jobs = self._assert_generation_batch_continuation_scope(
            project,
            batch,
            authorization,
            require_initial_pending_match=False,
        )
        adapters = {
            "eleven_music": self.eleven_music_adapter,
            "minimax_music": self.minimax_music_adapter,
            "mureka_music": self.mureka_music_adapter,
            "stable_audio": self.stable_audio_adapter,
            "sunoapi_org": self.sunoapi_adapter,
        }
        allowlist = set(authorization.authorized_pending_job_ids)
        missing = [
            job.adapter
            for job in jobs
            if job.id in allowlist
            and job.status == "AWAITING_AUTHORIZATION"
            and not adapters[job.adapter].credentials_available()
        ]
        if missing:
            raise GenerationProviderUnavailableError(
                "remaining generation provider credential is unavailable: "
                + ", ".join(missing)
            )
        return authorization

    def validate_generation_batch_resume(
        self,
        project_id: str,
        batch_id: str,
        *,
        expected_batch_preview_sha256: str,
    ) -> GenerationBatch:
        """Validate a user-initiated resume without creating or re-previewing jobs."""

        project = self.repository.get(project_id)
        batch = next(
            (item for item in project.generation_batches if item.id == batch_id),
            None,
        )
        if batch is None:
            raise GenerationJobNotFoundError(batch_id)
        if batch.batch_preview_sha256 != expected_batch_preview_sha256:
            raise GenerationJobConflictError(
                "这次继续操作与原生成批次不一致，已停止提交"
            )
        jobs = [self._find_generation_job(project, job_id) for job_id in batch.job_ids]
        if any(job.status == "UNKNOWN_SUBMISSION" for job in jobs):
            raise GenerationReconciliationError(
                "有一项音乐任务的提交结果仍不确定；必须先核对原任务，"
                "系统不会继续提交后续付费任务",
                code="GENERATION_BATCH_UNKNOWN_SUBMISSION",
            )
        if any(job.status == "SUBMITTING" for job in jobs):
            raise GenerationJobConflictError("这批音乐仍在生成，请等待当前任务完成")
        pending = [job for job in jobs if job.status == "AWAITING_AUTHORIZATION"]
        if not pending:
            return batch
        adapters = {
            "eleven_music": self.eleven_music_adapter,
            "minimax_music": self.minimax_music_adapter,
            "mureka_music": self.mureka_music_adapter,
            "stable_audio": self.stable_audio_adapter,
            "sunoapi_org": self.sunoapi_adapter,
        }
        missing = [job.adapter for job in pending if not adapters[job.adapter].credentials_available()]
        if missing:
            raise GenerationProviderUnavailableError(
                "remaining generation provider credential is unavailable: "
                + ", ".join(missing)
            )
        return batch

    def start_generation_batch_execution(
        self,
        project_id: str,
        batch_id: str,
        *,
        continuation_authorization_id: str | None = None,
    ) -> tuple[GenerationBatch, bool]:
        """Mark a validated batch worker as active before its first provider claim."""

        def start(project: CreativeProject) -> tuple[GenerationBatch, bool]:
            batch = next(
                (item for item in project.generation_batches if item.id == batch_id),
                None,
            )
            if batch is None:
                raise GenerationJobNotFoundError(batch_id)
            jobs = [self._find_generation_job(project, job_id) for job_id in batch.job_ids]
            if any(job.status == "UNKNOWN_SUBMISSION" for job in jobs):
                if continuation_authorization_id is None:
                    raise GenerationReconciliationError(
                        "有一项音乐任务的提交结果仍不确定；必须先核对原任务",
                        code="GENERATION_BATCH_UNKNOWN_SUBMISSION",
                    )
                authorization = (
                    self._find_generation_batch_continuation_authorization(
                        batch,
                        continuation_authorization_id,
                    )
                )
                self._assert_generation_batch_continuation_scope(
                    project,
                    batch,
                    authorization,
                    require_initial_pending_match=False,
                )
                allowed_pending = set(authorization.authorized_pending_job_ids)
                has_pending = any(
                    job.status == "AWAITING_AUTHORIZATION"
                    and job.id in allowed_pending
                    for job in jobs
                )
            else:
                if continuation_authorization_id is not None:
                    raise GenerationJobConflictError(
                        "未知任务集合已变化；这份继续授权不能再次使用"
                    )
                has_pending = any(
                    job.status == "AWAITING_AUTHORIZATION" for job in jobs
                )
            if not has_pending:
                return batch, False
            if batch.status == "RUNNING":
                return batch, False
            batch.status = "RUNNING"
            batch.pause_code = None
            batch.pause_message = None
            batch.updated_at = datetime.now(timezone.utc)
            project.updated_at = batch.updated_at
            return batch, True

        return self.repository.mutate(project_id, start)

    def pause_generation_batch(
        self,
        project_id: str,
        batch_id: str,
        *,
        code: str,
        message: str,
    ) -> GenerationBatch:
        """Preserve never-submitted jobs and expose one non-technical resume state."""

        def pause(project: CreativeProject) -> GenerationBatch:
            batch = next(
                (item for item in project.generation_batches if item.id == batch_id),
                None,
            )
            if batch is None:
                raise GenerationJobNotFoundError(batch_id)
            jobs = [self._find_generation_job(project, job_id) for job_id in batch.job_ids]
            if any(job.status == "UNKNOWN_SUBMISSION" for job in jobs):
                batch.status = "PARTIAL"
                batch.pause_code = None
                batch.pause_message = None
                return batch
            if not any(job.status == "AWAITING_AUTHORIZATION" for job in jobs):
                return batch
            batch.status = "PAUSED"
            batch.pause_code = code[:120]
            batch.pause_message = message[:500]
            batch.updated_at = datetime.now(timezone.utc)
            project.updated_at = batch.updated_at
            return batch

        return self.repository.mutate(project_id, pause)

    async def execute_generation_batch(
        self,
        project_id: str,
        batch_id: str,
        *,
        continuation_authorization_id: str | None = None,
    ) -> GenerationBatch:
        """Execute an authorized batch sequentially and stop on ambiguity.

        A batch is one user authorization, not a license to run provider calls in
        parallel.  Each never-submitted job is claimed only after the previous job
        reaches a deterministic terminal state.  VERIFIED and terminal failures are
        skipped on resume; UNKNOWN_SUBMISSION stops the batch so the original task can
        be reconciled before any more paid calls occur.
        """

        while True:
            project = self.repository.get(project_id)
            batch = next(
                (item for item in project.generation_batches if item.id == batch_id),
                None,
            )
            if batch is None:
                raise GenerationJobNotFoundError(batch_id)
            jobs = [
                self._find_generation_job(project, job_id) for job_id in batch.job_ids
            ]
            if any(job.status == "UNKNOWN_SUBMISSION" for job in jobs):
                if continuation_authorization_id is None:
                    return self.refresh_generation_batch_status(project_id, batch_id)
                try:
                    authorization = (
                        self._find_generation_batch_continuation_authorization(
                            batch,
                            continuation_authorization_id,
                        )
                    )
                    self._assert_generation_batch_continuation_scope(
                        project,
                        batch,
                        authorization,
                        require_initial_pending_match=False,
                    )
                except (
                    GenerationJobConflictError,
                    GenerationReconciliationError,
                ):
                    return self.refresh_generation_batch_status(project_id, batch_id)
                allowed_pending_job_ids = set(
                    authorization.authorized_pending_job_ids
                )
            else:
                if continuation_authorization_id is not None:
                    return self.refresh_generation_batch_status(project_id, batch_id)
                allowed_pending_job_ids = {job.id for job in jobs}
            # An existing SUBMITTING job belongs to another live worker or survived a
            # process interruption.  Never execute it again from a new batch worker.
            if any(job.status == "SUBMITTING" for job in jobs):
                return self.refresh_generation_batch_status(project_id, batch_id)
            pending = next(
                (
                    job
                    for job in jobs
                    if job.status == "AWAITING_AUTHORIZATION"
                    and job.id in allowed_pending_job_ids
                ),
                None,
            )
            if pending is None:
                return self.refresh_generation_batch_status(project_id, batch_id)

            claimed, claimed_now = self.claim_generation_batch_job(
                project_id,
                batch_id,
                pending.id,
                continuation_authorization_id=continuation_authorization_id,
            )
            self.refresh_generation_batch_status(project_id, batch_id)
            if not claimed_now:
                continue
            finished = await self.execute_generation_job(claimed.id)
            self.refresh_generation_batch_status(project_id, batch_id)
            if finished.status == "UNKNOWN_SUBMISSION":
                return self.refresh_generation_batch_status(project_id, batch_id)

    def select_generation_batch_take(
        self,
        project_id: str,
        batch_id: str,
        request: SelectGenerationBatchTakeRequest,
    ) -> GenerationBatch:
        """Record one explicit human winner from the real outputs in a batch."""

        def select(project: CreativeProject) -> GenerationBatch:
            batch = next(
                (item for item in project.generation_batches if item.id == batch_id),
                None,
            )
            if batch is None:
                raise GenerationJobNotFoundError(batch_id)
            jobs = [
                self._find_generation_job(project, job_id) for job_id in batch.job_ids
            ]
            take_ids = {
                take_id
                for job in jobs
                for take_id in ([job.take_id] if job.take_id else []) + list(job.take_ids)
            }
            if request.take_id not in take_ids:
                raise GenerationJobConflictError(
                    "选择的试听版本不属于这个多模型生成批次"
                )
            take = next(
                (item for item in project.takes if item.id == request.take_id),
                None,
            )
            if take is None:
                raise GenerationJobConflictError("选择的试听版本尚未完成物理校验")
            now = datetime.now(timezone.utc)
            batch.selected_take_id = request.take_id
            batch.selection_reason = request.reason.strip()
            batch.selected_at = now
            batch.updated_at = now
            project.updated_at = now
            return batch

        return self.repository.mutate(project_id, select)

    def choose_generation_route(
        self,
        project_id: str,
        request: (
            ConfirmGenerationRequest
            | AutonomousGenerationPreviewRequest
            | GenerationBatchPreviewRequest
        ),
    ) -> tuple[GenerationProjectionRequest, GenerationRouteDecision]:
        """Choose a provider from the creative contract, never from the UI.

        This is deliberately a small, deterministic router over the adapters that
        are actually implemented in this product. New providers can be added to
        the candidate list without exposing their names or model ids to creators.
        """
        project = self.repository.get(project_id)
        run = self._find_run(project, request.run_id)
        binding_sha256 = self._generation_intent_binding_sha256(project, run)
        previewing_only = isinstance(
            request,
            (AutonomousGenerationPreviewRequest, GenerationBatchPreviewRequest),
        )
        if request.expected_creative_contract_sha256 is not None:
            observed = binding_sha256
            if observed != request.expected_creative_contract_sha256:
                raise GenerationJobConflictError(
                    "创作上下文已变化，请重新打开当前方案后再确认生成"
                )
        package = run.outputs.generation_package
        if package is None:
            raise GenerationJobConflictError("selected run has no generation package")

        saved_voice_id = project.source.voice_profile_id
        if saved_voice_id:
            self.validate_voice_profile_for_source(saved_voice_id)

        vocal = package.vocal_status
        creation_mode = project.source.creation_mode
        target_seconds = project.source.target_duration_seconds
        if not 3 <= target_seconds <= 600:
            raise GenerationPreflightError(
                "当前作品时长超出已接入音乐服务的一次生成范围。"
                "创作方案没有被截短，也没有提交或扣费；"
                "需要先接入支持该时长的路线，或由你明确同意分段生成。",
                code="NO_COMPATIBLE_GENERATION_DURATION",
            )
        candidates: list[tuple[str, int, str | None, list[str]]] = []
        eleven_ready = self.eleven_music_adapter.credentials_available()
        minimax_ready = self.minimax_music_adapter.credentials_available()
        mureka_ready = self.mureka_music_adapter.credentials_available()
        stable_ready = self.stable_audio_adapter.credentials_available()
        sunoapi_ready = self.sunoapi_adapter.credentials_available()
        if eleven_ready:
            score = 50
            reasons = ["当前账户已配置 Eleven Music"]
            if vocal == "forbidden":
                score += 2
                reasons.append("当前路线支持纯器乐和段落化编排")
            if creation_mode in {
                "instrumental_music",
                "screen_score",
                "game_score",
                "functional_music",
            }:
                score += 2
                reasons.append("已接入精确时长与段落结构投影")
            candidates.append(("eleven_music", score, "music_v2", reasons))
        if minimax_ready:
            score = 50
            reasons = ["当前账户已配置 MiniMax Music"]
            if vocal == "required":
                score += 3
                reasons.append("当前路线可完整提交已审阅歌词；成品仍需逐首核验")
            candidates.append(("minimax_music", score, "music-3.0", reasons))
        if mureka_ready:
            score = 50
            reasons = ["当前账户已配置 Mureka"]
            if vocal == "required":
                score += 3
                reasons.append("当前路线可把歌词与音乐提示分开提交")
            candidates.append(("mureka_music", score, MUREKA_MODEL_ID, reasons))
        if stable_ready:
            score = 52
            reasons = ["当前账户已配置 Stable Audio 3.0"]
            if vocal == "forbidden":
                reasons.append("项目明确为纯器乐")
                if creation_mode in {
                    "screen_score",
                    "game_score",
                    "functional_music",
                    "experimental_sound",
                }:
                    score += 3
                    reasons.append("当前路线直接接受器乐、配乐与声音设计提示")
            candidates.append(("stable_audio", score, STABLE_AUDIO_MODEL_ID, reasons))
        if sunoapi_ready:
            score = 50
            reasons = ["当前账户已配置第三方 SunoAPI.org"]
            if vocal == "required":
                score += 3
                reasons.append("Custom Mode 可完整提交已审阅歌词；成品仍需逐首核验")
            reasons.append("新任务固定使用 V5.5；超过 360 秒会在提交前明确拒绝")
            candidates.append(("sunoapi_org", score, None, reasons))
        if saved_voice_id:
            # A provider voice identity is not portable. Never silently
            # degrade to another model and claim the user's voice was used.
            candidates = [candidate for candidate in candidates if candidate[0] == "mureka_music"]
            if not candidates:
                raise GenerationProviderUnavailableError(
                    "当前作品选择了已保存的 Mureka 声音，但 Mureka 尚未连接。请先连接 Mureka，或清除声音选择。"
                )
        if not candidates:
            raise GenerationProviderUnavailableError(
                "当前没有已配置的音乐生成服务。请先在系统设置中配置一个服务，再回到作品确认生成。"
            )
        # Human listening evidence and delivery facts are bounded posteriors,
        # not another opaque model vote.  Provider marketing claims do not get
        # large language/quality bonuses; the shared corpus is read-only and its
        # evidence IDs are persisted in the route decision.
        evidence_corpus = adapt_project_route_evidence(self.repository.list())
        route_context = route_context_from_project(project, run.id)
        provider_by_adapter = {
            "eleven_music": "elevenlabs",
            "minimax_music": "minimax",
            "mureka_music": "mureka",
            "stable_audio": "stability",
            "sunoapi_org": "sunoapi_org",
        }
        compiler_by_adapter = {
            "eleven_music": GENERATION_COMPILER_VERSION,
            "minimax_music": MINIMAX_COMPILER_VERSION,
            "mureka_music": MUREKA_COMPILER_VERSION,
            "stable_audio": STABLE_AUDIO_COMPILER_VERSION,
            "sunoapi_org": SUNOAPI_COMPILER_VERSION,
        }
        search_advisories: list[str] = []
        if run.search_round_id is not None:
            search_round = self._find_search_round(project, run.search_round_id)
            if (
                search_round.status != "COMPLETED"
                or search_round.quality_audit.status != "PASSED"
            ):
                search_advisories.append(
                    "Creative Search 仍有未完成的探索证据；当前只基于已选成功方向生成"
                )

        incompatible: list[tuple[str, str]] = []
        candidate_evidence: list[GenerationRouteCandidateEvidence] = []
        compatible: list[
            tuple[
                float,
                int,
                GenerationProjectionRequest,
                GenerationProjectionPreview,
                GenerationRouteCandidateEvidence,
                list[str],
            ]
        ] = []
        for rank, (adapter, capability_score, model_id, capability_reasons) in enumerate(
            candidates
        ):
            route_cost_cap = None
            if adapter == "eleven_music":
                estimate = (
                    ELEVEN_MUSIC_RATE_USD_PER_MINUTE
                    * Decimal(target_seconds)
                    / Decimal(60)
                ).quantize(Decimal("0.000001"), rounding=ROUND_CEILING)
                route_cost_cap = float(max(Decimal("0.10"), estimate))
            projection_request = GenerationProjectionRequest(
                run_id=run.id,
                adapter=adapter,  # type: ignore[arg-type]
                model_id=model_id,  # type: ignore[arg-type]
                duration_mode="custom",
                duration_seconds=target_seconds,
                max_cost_usd=route_cost_cap,
            )
            try:
                # The optional keyword is intentionally limited to preview
                # calls.  Besides making the authorization boundary explicit,
                # this keeps the established injection seam for confirmation
                # tests and extensions that compile the normal selected route.
                if previewing_only:
                    preview = self._compile_generation_projection(
                        project,
                        run,
                        projection_request,
                        allow_unselected_run=True,
                    )
                else:
                    preview = self._compile_generation_projection(
                        project,
                        run,
                        projection_request,
                    )
            except (GenerationPreflightError, GenerationCandidateIncompatibleError) as exc:
                # Projection happens before the Job and provider-submission
                # boundaries. A provider that cannot express this frozen intent
                # is skipped locally; this is not a paid retry.
                incompatible.append((adapter, exc.code))
                candidate_evidence.append(
                    GenerationRouteCandidateEvidence(
                        adapter=adapter,  # type: ignore[arg-type]
                        provider=provider_by_adapter[adapter],  # type: ignore[arg-type]
                        model_id=model_id,
                        projection_status="INCOMPATIBLE",
                        capability_score=float(capability_score),
                        quality_posterior=0,
                        reliability_posterior=0,
                        total_score=float(capability_score),
                        exclusion_code=exc.code,
                        reasons=[
                            *capability_reasons,
                            f"本地投影不兼容：{exc.code}",
                        ],
                    )
                )
                continue
            if (
                preview.projection.external_requests != 0
                or preview.projection.repository_writes != 0
            ):
                raise GenerationJobConflictError(
                    "生成路线预检越过了本地只读边界，已停止且未提交"
                )

            selected_model_id = preview.projection.model_id
            posterior = score_candidate_route(
                adapter=adapter,
                model_id=selected_model_id,
                context=route_context,
                evaluations=evidence_corpus.evaluations,
                jobs=evidence_corpus.jobs,
                lyrics=evidence_corpus.lyrics,
            )
            total_score = round(capability_score + posterior.total_delta, 6)
            reasons = list(capability_reasons)
            if posterior.quality.evidence_ids:
                if posterior.quality.score > 0:
                    reasons.append("同类真实试听反馈提高了这条路线的优先级")
                elif posterior.quality.score < 0:
                    reasons.append("同类真实试听反馈降低了这条路线的优先级")
                else:
                    reasons.append("同类试听反馈目前保持中性")
            else:
                reasons.append("暂无可比试听证据，未把供应商宣传当作音质结论")
            if posterior.reliability.evidence_ids:
                reasons.append("已计入同模型同任务类型的真实交付记录")
            if posterior.lyrics_fidelity.evidence_ids:
                if posterior.lyrics_fidelity.score > 0:
                    reasons.append("同类成品的实际唱词核验提高了这条路线的优先级")
                elif posterior.lyrics_fidelity.score < 0:
                    reasons.append("同类成品出现漏唱、重复或乱序，已降低这条路线的优先级")
            evidence = GenerationRouteCandidateEvidence(
                adapter=adapter,  # type: ignore[arg-type]
                provider=provider_by_adapter[adapter],  # type: ignore[arg-type]
                model_id=selected_model_id,
                projection_status="COMPATIBLE",
                capability_score=float(capability_score),
                quality_posterior=round(posterior.quality.score, 6),
                reliability_posterior=round(posterior.reliability.score, 6),
                lyrics_fidelity_posterior=round(
                    posterior.lyrics_fidelity.score,
                    6,
                ),
                total_score=total_score,
                quality_evidence_ids=list(posterior.quality.evidence_ids),
                reliability_evidence_ids=list(posterior.reliability.evidence_ids),
                lyrics_fidelity_evidence_ids=list(
                    posterior.lyrics_fidelity.evidence_ids
                ),
                reasons=reasons,
            )
            candidate_evidence.append(evidence)
            compatible.append(
                (
                    total_score,
                    rank,
                    projection_request,
                    preview,
                    evidence,
                    reasons,
                )
            )

        if compatible:
            compatible.sort(key=lambda item: (-item[0], item[1]))
            (
                _selected_score,
                _selected_rank,
                projection_request,
                preview,
                selected_evidence,
                reasons,
            ) = compatible[0]
            adapter = selected_evidence.adapter
            provider = selected_evidence.provider
            selected_model_id = preview.projection.model_id
            compiler = compiler_by_adapter[adapter]
            if incompatible:
                reasons.append(
                    f"Agent 已在本地排除 {len(incompatible)} 条无法完整承载本方案的路线"
                )
            reasons.extend(search_advisories)
            now = datetime.now(timezone.utc)
            alternative_adapters = [
                item[4].adapter for item in compatible[1:]
            ] + [
                item.adapter
                for item in candidate_evidence
                if item.projection_status == "INCOMPATIBLE"
            ]
            candidate_payload = [
                item.model_dump(mode="json") for item in candidate_evidence
            ]
            decision_seed = {
                "version": "generation-route-v2",
                "project_id": project.id,
                "run_id": run.id,
                "creative_contract_sha256": binding_sha256,
                "adapter": adapter,
                "provider": provider,
                "model_id": selected_model_id,
                "reason": "；".join(reasons),
                "capability_match": reasons,
                "evidence_version": "generation-route-evidence-v1",
                "candidate_evidence": candidate_payload,
                "search_advisories": search_advisories,
            }
            decision_hash = canonical_sha256(decision_seed)
            decision = GenerationRouteDecision(
                version="generation-route-v2",
                adapter=adapter,
                provider=provider,
                model_id=selected_model_id,
                reason="；".join(reasons),
                capability_match=reasons,
                alternatives_considered=alternative_adapters,
                evidence_version="generation-route-evidence-v1",
                candidate_evidence=candidate_evidence,
                search_advisories=search_advisories,
                compiler_version=compiler,
                created_at=now,
                decision_sha256=decision_hash,
            )
            return projection_request, decision

        exclusion_codes = {code for _, code in incompatible}
        if exclusion_codes == {"SOURCE_SNAPSHOT_MISMATCH"}:
            raise GenerationPreflightError(
                "这版方案的歌词修订没有正确衔接到生成来源。"
                "这是系统链路问题，不代表作品无法生成；没有提交、没有扣费。"
                "刷新后重新准备生成即可。",
                code="SOURCE_SNAPSHOT_MISMATCH",
            )
        raise GenerationPreflightError(
            _direct_generation_route_failure(incompatible),
            code="NO_COMPATIBLE_GENERATION_ROUTE",
        )

    def create_autonomous_generation_job(
        self,
        project_id: str,
        request: ConfirmGenerationRequest,
    ) -> tuple[GenerationJob, GenerationRouteDecision]:
        project = self.repository.get(project_id)
        unresolved_unknown = next(
            (
                job
                for job in reversed(project.generation_jobs)
                if job.status == "UNKNOWN_SUBMISSION"
            ),
            None,
        )
        if unresolved_unknown is not None:
            raise GenerationReconciliationError(
                "上一次音乐提交的结果仍不确定；必须先核对并处理原请求，"
                "系统不会创建新的付费生成任务来碰运气",
                code="UNRESOLVED_UNKNOWN_SUBMISSION",
            )
        projection_request, decision = self.choose_generation_route(project_id, request)
        preview = self.preview_generation_projection(project_id, projection_request)
        quote = GenerationQuote(**preview.projection.billing.as_generation_quote_kwargs())
        requires_paid_output_binding = quote.max_paid_outputs is not None
        if requires_paid_output_binding and (
            request.expected_payload_sha256 is None
            or request.expected_route_decision_sha256 is None
            or request.expected_max_paid_outputs is None
        ):
            raise GenerationJobConflictError(
                "本次多输出计费尚未由当前预览明确授权；请刷新零费用预览后再确认"
            )
        if (
            request.expected_payload_sha256 is not None
            and request.expected_payload_sha256 != preview.projection.payload_sha256
        ):
            raise GenerationJobConflictError(
                "生成内容在预览后已变化；请刷新零费用预览后再确认"
            )
        if (
            request.expected_route_decision_sha256 is not None
            and request.expected_route_decision_sha256 != decision.decision_sha256
        ):
            raise GenerationJobConflictError(
                "生成路线在预览后已变化；请刷新零费用预览后再确认"
            )
        if (
            request.expected_max_paid_outputs is not None
            and request.expected_max_paid_outputs != quote.max_paid_outputs
        ):
            raise GenerationJobConflictError(
                "授权的计费输出数量与当前报价不一致；请刷新零费用预览后再确认"
            )
        job = self.create_generation_job(
            project_id,
            CreateGenerationJobRequest(
                **projection_request.model_dump(),
                terms_attested=request.rights_attested,
                expected_input_brief_sha256=preview.input_brief_sha256,
                expected_intent_sha256=preview.intent_sha256,
                expected_payload_sha256=preview.projection.payload_sha256,
            ),
        )

        def bind_decision(project: CreativeProject) -> GenerationJob:
            current = self._find_generation_job(project, job.id)
            # Repeated confirmation of the same frozen request must return the
            # original decision byte-for-byte instead of rewriting its time or
            # audit hash while the same Job is still active.
            routed_job = (
                current
                if current.route_decision is not None
                else current.model_copy(update={"route_decision": decision})
            )
            self._replace_generation_job(
                project,
                routed_job,
            )
            project.updated_at = datetime.now(timezone.utc)
            return routed_job

        return self.repository.mutate(project_id, bind_decision), decision

    def create_generation_job(
        self,
        project_id: str,
        request: CreateGenerationJobRequest,
    ) -> GenerationJob:
        """Persist a deterministic, zero-network preflight and local cost quote."""

        project = self.repository.get(project_id)
        run = self._find_run(project, request.run_id)
        preview = self._compile_generation_projection(project, run, request)
        projection = preview.projection
        expected_hashes = {
            "input brief": request.expected_input_brief_sha256,
            "music intent": request.expected_intent_sha256,
            "provider payload": request.expected_payload_sha256,
        }
        observed_hashes = {
            "input brief": preview.input_brief_sha256,
            "music intent": preview.intent_sha256,
            "provider payload": projection.payload_sha256,
        }
        for label, expected in expected_hashes.items():
            if expected is not None and expected != observed_hashes[label]:
                raise GenerationJobConflictError(
                    f"{label} changed after local preview; compile a new zero-cost preview"
                )

        quote = GenerationQuote(**projection.billing.as_generation_quote_kwargs())
        if quote.billing_mode != "metered_usd":
            billing_binding: dict[str, object] = {
                "billing_mode": quote.billing_mode,
                "max_generation_requests": quote.max_generation_requests,
                "max_paid_outputs": quote.max_paid_outputs,
                "catalog_value_cny": quote.catalog_value_cny,
                "estimated_points_if_fallback": quote.estimated_points_if_fallback,
                "estimated_provider_credits": quote.estimated_provider_credits,
                "provider_credit_unit": quote.provider_credit_unit,
            }
        else:
            billing_binding = {
                "billing_mode": quote.billing_mode,
                "max_cost_usd": quote.max_cost_usd,
            }

        input_brief_snapshot = preview.input_brief.model_dump(mode="json")
        intent_snapshot = preview.intent.model_dump(mode="json")
        projection_coverage_snapshot = [
            item.model_dump(mode="json") for item in projection.intent_coverage
        ]
        projection_loss_snapshot = projection.projection_loss.model_dump(mode="json")
        projection_coverage_sha256 = canonical_sha256(
            {
                "intent_coverage": projection_coverage_snapshot,
                "projection_loss": projection_loss_snapshot,
            }
        )

        bound_request_sha256 = canonical_sha256(
            {
                "authorization_binding_version": "authorization-binding-v2",
                "project_id": project.id,
                "run_id": run.id,
                "source_revision": run.source_revision,
                "projection_route": projection.route,
                "input_brief_sha256": preview.input_brief_sha256,
                "intent_sha256": preview.intent_sha256,
                "projection_coverage_sha256": projection_coverage_sha256,
                "adapter": projection.adapter,
                "provider": projection.provider,
                "model_id": projection.model_id,
                "output_format": projection.output_format,
                "compiler_version": projection.compiler_version,
                "duration_mode": projection.duration_mode,
                "duration_ms": projection.duration_ms,
                "duration_contract": projection.duration_contract,
                **billing_binding,
                "provider_payload": projection.payload,
            }
        )
        now = datetime.now(timezone.utc)
        job_id = str(uuid4())
        candidate = GenerationJob(
            id=job_id,
            project_id=project.id,
            run_id=run.id,
            source_revision=run.source_revision,
            adapter=projection.adapter,
            provider=projection.provider,
            model_id=projection.model_id,
            output_format=projection.output_format,
            compiler_version=projection.compiler_version,
            vocal_status=preview.intent.vocal_decision,
            duration_mode=projection.duration_mode,
            duration_ms=projection.duration_ms,
            duration_contract=projection.duration_contract,
            projection_route=projection.route,
            input_brief_sha256=preview.input_brief_sha256,
            intent_sha256=preview.intent_sha256,
            projection_contract_status="FROZEN_INTENT_V2",
            input_brief_snapshot=deepcopy(input_brief_snapshot),
            intent_snapshot=deepcopy(intent_snapshot),
            projection_coverage_snapshot=deepcopy(projection_coverage_snapshot),
            projection_loss_snapshot=deepcopy(projection_loss_snapshot),
            projection_coverage_sha256=projection_coverage_sha256,
            authorization_binding_version="authorization-binding-v2",
            request_payload=deepcopy(projection.payload),
            payload_sha256=projection.payload_sha256,
            lyrics_sha256=projection.lyrics_sha256,
            request_sha256=bound_request_sha256,
            local_idempotency_key_hash=hashlib.sha256(
                f"{project.id}:{job_id}:{bound_request_sha256}".encode("utf-8")
            ).hexdigest(),
            quote=quote,
            terms_attested=request.terms_attested,
            status="AWAITING_AUTHORIZATION",
            created_at=now,
        )

        def append_preflight(latest: CreativeProject) -> GenerationJob:
            latest_run = self._find_run(latest, request.run_id)
            self._validate_generation_source(
                latest,
                latest_run,
                adapter=request.adapter,
            )
            for existing in latest.generation_jobs:
                if (
                    existing.request_sha256 == candidate.request_sha256
                    and existing.status
                    in {
                        "AWAITING_AUTHORIZATION",
                        "SUBMITTING",
                        "UNKNOWN_SUBMISSION",
                    }
                ):
                    return existing
            latest.generation_jobs.append(candidate)
            latest.updated_at = now
            return candidate

        return self.repository.mutate(project_id, append_preflight)

    def _compile_generation_projection(
        self,
        project: CreativeProject,
        run: DirectionRun,
        request: GenerationProjectionRequest,
        *,
        allow_unselected_run: bool = False,
    ) -> GenerationProjectionPreview:
        """Apply generation policy, then invoke the shared pure projection compiler."""

        self._validate_generation_source(
            project,
            run,
            adapter=request.adapter,
            require_selected=not allow_unselected_run,
        )
        package = run.outputs.generation_package
        if package is None:
            raise GenerationJobConflictError("selected run has no generation package")
        duration_plan = run.outputs.duration_plan
        if duration_plan is None:
            raise GenerationJobConflictError("selected run has no duration plan")
        if (
            request.adapter == "eleven_music"
            and request.duration_mode == "agent_recommended"
            and duration_plan.fits_single_generation is False
        ):
            raise GenerationJobConflictError(
                "agent_recommended duration cannot represent a project that exceeds one generation"
            )
        if (
            request.duration_mode == "agent_recommended"
            and request.duration_seconds != duration_plan.recommended_seconds
        ):
            raise GenerationJobConflictError(
                "agent_recommended duration must match the selected run duration plan"
            )
        if (
            request.duration_mode == "validation_preview"
            and request.duration_seconds != duration_plan.preview_seconds
        ):
            raise GenerationJobConflictError(
                "validation_preview duration must match the selected run duration plan"
            )
        if request.adapter == "minimax_music" and request.duration_mode == "validation_preview":
            raise GenerationJobConflictError(
                "MiniMax Music does not expose an exact preview duration; "
                "use agent_recommended or custom as a non-binding duration target"
            )

        combined_instruction = "\n".join(
            value
            for value in (
                project.source.inspiration,
                project.source.reference_notes,
                project.source.lyrics_seed,
                project.source.vocal_direction,
                package.prompt_zh,
                package.prompt_en,
                package.lyric_content,
            )
            if value
        )
        if contains_artist_identity_imitation(combined_instruction):
            raise GenerationJobConflictError(
                "generation material contains an artist identity imitation instruction"
            )

        preview = compile_generation_projection(
            project=project,
            run=run,
            adapter=request.adapter,
            model_id=request.model_id,
            duration_mode=request.duration_mode,
            duration_ms=request.duration_seconds * 1_000,
            max_cost_usd=(
                request.max_cost_usd if request.max_cost_usd is not None else 0.10
                if request.adapter == "eleven_music"
                else None
            ),
        )
        provider_payload_text = json.dumps(
            preview.projection.payload,
            ensure_ascii=False,
            sort_keys=True,
        )
        if contains_named_existing_work_reference(provider_payload_text):
            raise GenerationCandidateIncompatibleError(
                "provider request still names or imitates an existing film, song, "
                "game, or other work; create a new direction that translates the "
                "reference into original musical attributes before preflight",
                code="PROVIDER_NAMED_WORK_REFERENCE",
            )
        return preview

    def get_generation_job(self, job_id: str) -> GenerationJob:
        for project in self.repository.list():
            for job in project.generation_jobs:
                if job.id == job_id:
                    return job
        raise GenerationJobNotFoundError(job_id)

    def claim_generation_job(
        self,
        job_id: str,
        request: ExecuteGenerationJobRequest,
    ) -> tuple[GenerationJob, bool]:
        """Bind one explicit authorization to one persisted request and claim it once."""

        return self._claim_generation_job(job_id, request)

    def _claim_generation_job(
        self,
        job_id: str,
        request: ExecuteGenerationJobRequest,
        *,
        authorized_batch: tuple[str, str] | None = None,
        continuation_authorization_id: str | None = None,
    ) -> tuple[GenerationJob, bool]:
        """Claim one job, optionally under a previously persisted batch authorization."""

        if continuation_authorization_id is not None and authorized_batch is None:
            raise GenerationJobConflictError(
                "继续授权只能用于其原始生成批次"
            )
        located = self.get_generation_job(job_id)
        with self.repository.global_generation_lock():
            current = self.get_generation_job(job_id)
            reject_unknown_submission_blind_retry(current)
            self._validate_execution_binding(current, request)
            if current.status != "AWAITING_AUTHORIZATION":
                return current, False
            authorization_time = datetime.now(timezone.utc)
            if authorized_batch is not None:
                batch_project_id, batch_id = authorized_batch
                if current.project_id != batch_project_id:
                    raise GenerationJobConflictError(
                        "生成任务不属于这个已授权批次"
                    )
                batch_project = self.repository.get(batch_project_id)
                batch = next(
                    (
                        item
                        for item in batch_project.generation_batches
                        if item.id == batch_id
                    ),
                    None,
                )
                if batch is None or current.id not in batch.job_ids:
                    raise GenerationJobConflictError(
                        "生成任务不属于这个已授权批次"
                    )
                if continuation_authorization_id is None:
                    batch_jobs = [
                        self._find_generation_job(batch_project, item)
                        for item in batch.job_ids
                    ]
                    if any(
                        job.status == "UNKNOWN_SUBMISSION" for job in batch_jobs
                    ):
                        raise GenerationReconciliationError(
                            "有一项音乐任务的提交结果仍不确定；普通继续不会提交后续任务",
                            code="GENERATION_BATCH_UNKNOWN_SUBMISSION",
                        )
                else:
                    continuation_authorization = (
                        self._find_generation_batch_continuation_authorization(
                            batch,
                            continuation_authorization_id,
                        )
                    )
                    self._assert_generation_batch_continuation_scope(
                        batch_project,
                        batch,
                        continuation_authorization,
                        require_initial_pending_match=False,
                    )
                    if (
                        current.id
                        not in continuation_authorization.authorized_pending_job_ids
                    ):
                        raise GenerationJobConflictError(
                            "这个任务不在本次继续授权的白名单中"
                        )
                route = next(
                    (item for item in batch.routes if item.job_id == current.id),
                    None,
                )
                if route is None or (
                    route.payload_sha256 != current.payload_sha256
                    or route.max_paid_outputs
                    != (current.quote.max_paid_outputs or 1)
                ):
                    raise GenerationJobConflictError(
                        "生成任务与原批次授权内容不一致，已停止提交"
                    )
                authorization_time = batch.created_at
            adapter = {
                "eleven_music": self.eleven_music_adapter,
                "minimax_music": self.minimax_music_adapter,
                "mureka_music": self.mureka_music_adapter,
                "stable_audio": self.stable_audio_adapter,
                "sunoapi_org": self.sunoapi_adapter,
            }[current.adapter]
            if not adapter.credentials_available():
                raise GenerationProviderUnavailableError(
                    f"{current.adapter} credential is not configured"
                )
            for project in self.repository.list():
                for other in project.generation_jobs:
                    if other.id != job_id and other.status == "SUBMITTING":
                        raise GenerationJobConflictError(
                            "another external music generation is already in progress"
                        )

            now = datetime.now(timezone.utc)

            def claim(latest: CreativeProject) -> tuple[GenerationJob, bool]:
                job = self._find_generation_job(latest, job_id)
                reject_unknown_submission_blind_retry(job)
                self._validate_execution_binding(job, request)
                if job.status != "AWAITING_AUTHORIZATION":
                    return job, False
                if authorized_batch is not None:
                    _, batch_id = authorized_batch
                    latest_batch = next(
                        (
                            item
                            for item in latest.generation_batches
                            if item.id == batch_id
                        ),
                        None,
                    )
                    if latest_batch is None or job.id not in latest_batch.job_ids:
                        raise GenerationJobConflictError(
                            "生成任务不属于这个已授权批次"
                        )
                    if continuation_authorization_id is None:
                        if any(
                            self._find_generation_job(latest, item).status
                            == "UNKNOWN_SUBMISSION"
                            for item in latest_batch.job_ids
                        ):
                            raise GenerationReconciliationError(
                                "有一项音乐任务的提交结果仍不确定；普通继续不会提交后续任务",
                                code="GENERATION_BATCH_UNKNOWN_SUBMISSION",
                            )
                    else:
                        latest_authorization = (
                            self._find_generation_batch_continuation_authorization(
                                latest_batch,
                                continuation_authorization_id,
                            )
                        )
                        self._assert_generation_batch_continuation_scope(
                            latest,
                            latest_batch,
                            latest_authorization,
                            require_initial_pending_match=False,
                        )
                        if job.id not in latest_authorization.authorized_pending_job_ids:
                            raise GenerationJobConflictError(
                                "这个任务不在本次继续授权的白名单中"
                            )
                run = self._find_run(latest, job.run_id)
                self._validate_generation_source(latest, run, adapter=job.adapter)
                if authorization_time >= job.quote.expires_at:
                    raise GenerationJobConflictError(
                        "generation quote expired before authorization; create a new zero-cost preflight"
                    )
                claimed = job.model_copy(
                    update={
                        "status": "SUBMITTING",
                        "authorized_at": authorization_time,
                        "error": None,
                    }
                )
                self._replace_generation_job(latest, claimed)
                latest.status = "APPROVED_FOR_GENERATION"
                latest.updated_at = now
                return claimed, True

            return self.repository.mutate(located.project_id, claim)

    async def execute_generation_job(self, job_id: str) -> GenerationJob:
        """Execute a previously claimed job exactly once; never retry provider submission."""

        job = self.get_generation_job(job_id)
        if job.status != "SUBMITTING":
            return job

        try:
            self._validate_generation_payload_integrity(job)
        except GenerationJobConflictError as exc:
            return self._finish_generation_job(
                job,
                status="REJECTED",
                code="PAYLOAD_INTEGRITY_MISMATCH",
                message=str(exc),
            )

        try:
            await self._verify_generation_provider(job.adapter)
        except (
            ElevenMusicCredentialMissingError,
            ElevenMusicRejectedError,
            ElevenMusicVerificationError,
            MiniMaxMusicCredentialMissingError,
            MiniMaxMusicRejectedError,
            MiniMaxMusicVerificationError,
            MurekaMusicCredentialMissingError,
            MurekaMusicRejectedError,
            MurekaMusicVerificationError,
            StableAudioCredentialMissingError,
            StableAudioRejectedError,
            StableAudioVerificationError,
            SunoApiCredentialMissingError,
            SunoApiVerificationError,
        ) as exc:
            return self._finish_generation_job(
                job,
                status="VERIFICATION_FAILED",
                code=exc.code,
                message=str(exc),
                provider_song_id=getattr(exc, "trace_id", None),
                provider_completion_status=getattr(exc, "provider_status", None),
            )
        except (
            ElevenMusicRejectedError,
            MiniMaxMusicRejectedError,
            MurekaMusicRejectedError,
            StableAudioRejectedError,
        ) as exc:
            return self._finish_generation_job(
                job,
                status="REJECTED",
                code=exc.code,
                message=str(exc),
                provider_song_id=getattr(exc, "trace_id", None),
                provider_completion_status=getattr(exc, "provider_status", None),
            )
        except (
            ElevenMusicError,
            MiniMaxMusicError,
            MurekaMusicError,
            StableAudioError,
            SunoApiError,
        ) as exc:
            return self._finish_generation_job(
                job,
                status="VERIFICATION_FAILED",
                code=exc.code,
                message=str(exc),
                provider_song_id=getattr(exc, "trace_id", None),
            )
        except Exception as exc:
            return self._finish_generation_job(
                job,
                status="VERIFICATION_FAILED",
                code="ACCESS_VERIFICATION_FAILED",
                message=(str(exc).strip() or exc.__class__.__name__)[:500],
            )

        try:
            job = self._mark_generation_submitted(job)
        except Exception as exc:
            return self._finish_generation_job(
                job,
                status="REJECTED",
                code="LOCAL_SUBMISSION_MARK_FAILED",
                message=(
                    "The paid provider request was not started because its local "
                    f"submission marker could not be persisted: {str(exc).strip() or exc.__class__.__name__}"
                )[:500],
            )

        provider_content_type = "application/octet-stream"
        try:
            if job.adapter == "sunoapi_org":
                sunoapi_result = await self.sunoapi_adapter.compose(
                    job.request_payload,
                    task_observer=lambda task_id: self._mark_sunoapi_task_id(
                        job,
                        task_id,
                    ),
                )
                completed = self._attach_sunoapi_generation_result(job, sunoapi_result)
                return await self._best_effort_verify_sunoapi_lyrics(
                    completed,
                    provider_prompts={
                        track.song_id: track.provider_prompt
                        for track in sunoapi_result.tracks
                    },
                )
            if job.adapter == "mureka_music":
                mureka_result = await self.mureka_music_adapter.compose(
                    job.request_payload,
                    task_observer=lambda task_id: self._mark_mureka_task_id(
                        job,
                        task_id,
                    ),
                    preferred_output_format=job.output_format,
                )
                return self._attach_mureka_generation_result(job, mureka_result)
            if job.adapter == "minimax_music":
                minimax_result = await self.minimax_music_adapter.compose(
                    job.request_payload
                )
                audio_bytes = minimax_result.audio_bytes
                provider_content_type = minimax_result.content_type
                provider_job_id = minimax_result.trace_id
                provider_reported_duration_ms = minimax_result.provider_duration_ms
                provider_label = "MiniMax Music"
            elif job.adapter == "stable_audio":
                stable_result = await self.stable_audio_adapter.compose(
                    job.request_payload
                )
                audio_bytes = stable_result.audio_bytes
                provider_content_type = stable_result.content_type
                provider_job_id = stable_result.generation_id
                provider_reported_duration_ms = None
                provider_label = "Stable Audio"
            else:
                eleven_result = await self.eleven_music_adapter.compose(
                    job.request_payload,
                    output_format=job.output_format,
                )
                audio_bytes = eleven_result.audio_bytes
                provider_content_type = eleven_result.content_type
                provider_job_id = eleven_result.song_id
                provider_reported_duration_ms = None
                provider_label = "Eleven Music"
        except (
            SunoApiRecoveryRequiredError,
        ) as exc:
            preserved = self._preserve_sunoapi_tracks(
                job,
                task_id=exc.trace_id,
                tracks=exc.partial_tracks,
            )
            return self._finish_generation_job(
                job,
                status="UNKNOWN_SUBMISSION",
                code=exc.code,
                message=str(exc),
                ambiguous=True,
                provider_song_id=exc.trace_id,
                take_ids=preserved.take_ids,
                provider_output_ids=preserved.provider_output_ids,
                quarantine_paths=preserved.quarantine_paths,
            )
        except MurekaMusicRecoveryRequiredError as exc:
            preserved = self._preserve_mureka_choices(
                job,
                task_id=exc.trace_id,
                choices=exc.partial_choices,
            )
            return self._finish_generation_job(
                job,
                status="UNKNOWN_SUBMISSION",
                code=exc.code,
                message=str(exc),
                ambiguous=True,
                provider_song_id=exc.trace_id,
                take_ids=preserved.take_ids,
                provider_output_ids=preserved.provider_output_ids,
                quarantine_paths=preserved.quarantine_paths,
            )
        except (
            ElevenMusicAmbiguousSubmissionError,
            MiniMaxMusicAmbiguousSubmissionError,
            MurekaMusicAmbiguousSubmissionError,
            StableAudioAmbiguousSubmissionError,
            SunoApiAmbiguousSubmissionError,
        ) as exc:
            return self._finish_generation_job(
                job,
                status="UNKNOWN_SUBMISSION",
                code=exc.code,
                message=str(exc),
                ambiguous=True,
                provider_song_id=getattr(exc, "trace_id", None),
            )
        except (MiniMaxMusicAssetDownloadError, MurekaMusicAssetDownloadError) as exc:
            return self._finish_generation_job(
                job,
                status="VALIDATION_FAILED",
                code=exc.code,
                message=str(exc),
                provider_song_id=exc.trace_id,
            )
        except (
            ElevenMusicInvalidResponseError,
            MiniMaxMusicInvalidResponseError,
            MurekaMusicInvalidResponseError,
            StableAudioInvalidResponseError,
            SunoApiInvalidResponseError,
        ) as exc:
            return self._finish_generation_job(
                job,
                status="VALIDATION_FAILED",
                code=exc.code,
                message=str(exc),
                provider_song_id=getattr(exc, "trace_id", None),
            )
        except (
            ElevenMusicRejectedError,
            MiniMaxMusicRejectedError,
            MurekaMusicRejectedError,
            StableAudioRejectedError,
            SunoApiRejectedError,
        ) as exc:
            return self._finish_generation_job(
                job,
                status="REJECTED",
                code=exc.code,
                message=str(exc),
                provider_song_id=getattr(exc, "trace_id", None),
                provider_completion_status=getattr(exc, "provider_status", None),
            )
        except (
            ElevenMusicError,
            MiniMaxMusicError,
            MurekaMusicError,
            StableAudioError,
            SunoApiError,
        ) as exc:
            return self._finish_generation_job(
                job,
                status="UNKNOWN_SUBMISSION" if exc.ambiguous_submission else "REJECTED",
                code=exc.code,
                message=str(exc),
                ambiguous=exc.ambiguous_submission,
                provider_song_id=getattr(exc, "trace_id", None),
            )
        except Exception as exc:
            return self._finish_generation_job(
                job,
                status="UNKNOWN_SUBMISSION",
                code="UNEXPECTED_PROVIDER_SUBMISSION_ERROR",
                message=(str(exc).strip() or exc.__class__.__name__)[:500],
                ambiguous=True,
            )

        if not provider_job_id:
            missing_result_code = {
                "eleven_music": "MISSING_PROVIDER_SONG_ID",
                "minimax_music": "MISSING_PROVIDER_TRACE_ID",
            }.get(job.adapter, "MISSING_PROVIDER_RESULT_ID")
            quarantine_path = self.audio_store.quarantine(
                job.project_id, job.id, audio_bytes
            )
            return self._finish_generation_job(
                job,
                status="UNKNOWN_SUBMISSION",
                code=missing_result_code,
                message=(
                    f"{provider_label} returned audio without a traceable result ID; bytes were isolated and "
                    "were not promoted to a verified take"
                ),
                ambiguous=True,
                quarantine_path=quarantine_path,
                provider_reported_duration_ms=provider_reported_duration_ms,
            )

        take_id = str(uuid4())
        try:
            if job.adapter == "minimax_music":
                metadata = self.audio_store.store_generated_minimax_mp3(
                    job.project_id,
                    take_id,
                    audio_bytes,
                    declared_content_type=provider_content_type,
                )
            elif job.adapter == "mureka_music":
                metadata = self.audio_store.store_generated_provider_audio(
                    job.project_id,
                    take_id,
                    audio_bytes,
                    provider_slug="mureka-music",
                    expected_codecs=("MP3", "WAV", "FLAC"),
                    expected_sample_rate_hz=None,
                    expected_duration_seconds=None,
                    declared_content_type=provider_content_type,
                )
            elif job.adapter == "stable_audio":
                stable_expected_codec = (
                    "WAV" if job.output_format == "wav" else "MP3"
                )
                metadata = self.audio_store.store_generated_provider_audio(
                    job.project_id,
                    take_id,
                    audio_bytes,
                    provider_slug="stable-audio",
                    expected_codecs=(stable_expected_codec,),
                    expected_sample_rate_hz=44_100,
                    expected_duration_seconds=job.duration_ms / 1000,
                    declared_content_type=provider_content_type,
                )
            else:
                metadata = self.audio_store.store_generated_mp3(
                    job.project_id,
                    take_id,
                    audio_bytes,
                    expected_duration_seconds=job.duration_ms / 1000,
                    declared_content_type=provider_content_type,
                )
        except AudioAssetError as exc:
            quarantine_path = self.audio_store.quarantine(
                job.project_id, job.id, audio_bytes
            )
            return self._finish_generation_job(
                job,
                status="VALIDATION_FAILED",
                code="PHYSICAL_AUDIO_VALIDATION_FAILED",
                message=str(exc),
                provider_song_id=provider_job_id,
                quarantine_path=quarantine_path,
                provider_reported_duration_ms=provider_reported_duration_ms,
            )

        if (
            job.adapter in {"minimax_music", "mureka_music"}
            and provider_reported_duration_ms is not None
        ):
            physical_duration_seconds = float(metadata["duration_seconds"])
            provider_duration_seconds = provider_reported_duration_ms / 1000
            duration_tolerance = max(1.5, provider_duration_seconds * 0.05)
            if (
                abs(physical_duration_seconds - provider_duration_seconds)
                > duration_tolerance
            ):
                self.audio_store.remove(str(metadata["relative_path"]))
                quarantine_path = self.audio_store.quarantine(
                    job.project_id, job.id, audio_bytes
                )
                return self._finish_generation_job(
                    job,
                    status="VALIDATION_FAILED",
                    code="PROVIDER_DURATION_METADATA_MISMATCH",
                    message=(
                        f"{provider_label} reported duration does not match the downloaded physical audio; "
                        "the audio was isolated and no automatic generation retry will occur"
                    ),
                    provider_song_id=provider_job_id,
                    provider_reported_duration_ms=provider_reported_duration_ms,
                    quarantine_path=quarantine_path,
                )

        now = datetime.now(timezone.utc)
        take = GenerationTake(
            id=take_id,
            project_id=job.project_id,
            run_id=job.run_id,
            provider=provider_label,
            provider_job_id=provider_job_id,
            provider_reported_duration_ms=provider_reported_duration_ms,
            origin="generated_api",
            generation_job_id=job.id,
            adapter=job.adapter,
            model_id=job.model_id,
            output_format=job.output_format,
            request_sha256=job.request_sha256,
            imported_at=now,
            **metadata,
        )

        def attach_verified(latest: CreativeProject) -> GenerationJob:
            current = self._find_generation_job(latest, job.id)
            if current.status != "SUBMITTING":
                raise GenerationJobConflictError(
                    "generation job left SUBMITTING before audio could be attached"
                )
            if any(existing.sha256 == take.sha256 for existing in latest.takes):
                raise DuplicateAudioError("generated audio is already attached to the project")
            latest.takes.append(take)
            completed = current.model_copy(
                update={
                    "status": "VERIFIED",
                    "provider_song_id": provider_job_id,
                    "provider_reported_duration_ms": provider_reported_duration_ms,
                    "take_id": take.id,
                    "completed_at": now,
                    "error": None,
                }
            )
            self._replace_generation_job(latest, completed)
            latest.generation_status = "IMPORTED"
            latest.updated_at = now
            return completed

        try:
            completed = self.repository.mutate(job.project_id, attach_verified)
        except Exception:
            self.audio_store.remove(take.relative_path)
            raise
        return self._best_effort_analyze_verified_takes(completed)

    def import_take(
        self,
        project_id: str,
        run_id: str,
        *,
        filename: str,
        content: bytes,
        provider: str,
        provider_job_id: str | None = None,
    ) -> GenerationTake:
        project = self.repository.get(project_id)
        run = self._find_run(project, run_id)
        if run.status != "SUCCEEDED":
            raise InvalidRunStateError("audio can only be attached to a succeeded run")
        checksum = hashlib.sha256(content).hexdigest()
        if any(take.sha256 == checksum for take in project.takes):
            raise DuplicateAudioError("this audio file is already attached to the project")
        take_id = str(uuid4())
        metadata = self.audio_store.store(project.id, take_id, filename, content)
        take = GenerationTake(
            id=take_id,
            project_id=project.id,
            run_id=run.id,
            provider=provider,
            provider_job_id=provider_job_id,
            imported_at=datetime.now(timezone.utc),
            **metadata,
        )
        try:
            def attach(latest: CreativeProject) -> GenerationTake:
                current_run = self._find_run(latest, run_id)
                if current_run.status != "SUCCEEDED":
                    raise InvalidRunStateError(
                        "audio can only be attached to a succeeded run"
                    )
                if any(existing.sha256 == checksum for existing in latest.takes):
                    raise DuplicateAudioError(
                        "this audio file is already attached to the project"
                    )
                latest.takes.append(take)
                latest.generation_status = "IMPORTED"
                latest.updated_at = datetime.now(timezone.utc)
                return take

            self.repository.mutate(project_id, attach)
        except Exception:
            self.audio_store.remove(take.relative_path)
            raise
        return take

    def get_generation_reconciliation(
        self,
        job_id: str,
    ) -> UnknownSubmissionReconciliation:
        """Return the deterministic, zero-call recovery contract for one UNKNOWN job."""

        job = self.get_generation_job(job_id)
        return build_unknown_submission_reconciliation(job)

    def bind_sunoapi_recovery_task_id(
        self,
        job_id: str,
        request: BindSunoApiTaskIdRequest,
    ) -> GenerationJob:
        """Persist a user-found task ID without contacting or resubmitting to SunoAPI.org.

        The binding is intentionally one-shot.  Once attached, every subsequent
        recovery operation must use ``recover_task`` on that exact ID, whose
        adapter implementation is GET-only.
        """

        located = self.get_generation_job(job_id)
        normalized = request.task_id
        observed_at = datetime.now(timezone.utc)

        with self.repository.global_generation_lock():
            current = self.get_generation_job(job_id)
            if current.adapter != "sunoapi_org" or current.provider != "sunoapi_org":
                raise GenerationJobConflictError(
                    "only an unresolved SunoAPI.org job can accept a provider task ID"
                )
            if current.status != "UNKNOWN_SUBMISSION":
                raise GenerationJobConflictError(
                    "only an UNKNOWN_SUBMISSION job can accept a provider task ID"
                )
            if current.provider_song_id is not None:
                raise GenerationJobConflictError(
                    "this unresolved job is already bound to a provider task ID"
                )
            for project in self.repository.list():
                for other in project.generation_jobs:
                    if (
                        other.id != current.id
                        and other.adapter == "sunoapi_org"
                        and other.provider_song_id == normalized
                    ):
                        raise GenerationJobConflictError(
                            "this provider task ID is already bound to another generation job"
                        )

            def bind(latest: CreativeProject) -> GenerationJob:
                latest_job = self._find_generation_job(latest, job_id)
                if (
                    latest_job.adapter != "sunoapi_org"
                    or latest_job.provider != "sunoapi_org"
                ):
                    raise GenerationJobConflictError(
                        "only an unresolved SunoAPI.org job can accept a provider task ID"
                    )
                if latest_job.status != "UNKNOWN_SUBMISSION":
                    raise GenerationJobConflictError(
                        "only an UNKNOWN_SUBMISSION job can accept a provider task ID"
                    )
                if latest_job.provider_song_id is not None:
                    raise GenerationJobConflictError(
                        "this unresolved job is already bound to a provider task ID"
                    )
                bound = latest_job.model_copy(
                    update={"provider_song_id": normalized}
                )
                self._replace_generation_job(latest, bound)
                latest.updated_at = observed_at
                return bound

            return self.repository.mutate(located.project_id, bind)

    def revalidate_quarantined_generation_audio(
        self,
        job_id: str,
        request: RevalidateQuarantinedAudioRequest,
    ) -> GenerationJob:
        """Promote one already-downloaded quarantine file without Provider I/O.

        This recovery path is intentionally limited to single-output Jobs whose
        original submission identity is already persisted.  It re-runs local
        codec/duration checks against the exact registered quarantine path and
        never calls a credential store or generation adapter.
        """

        located = self.get_generation_job(job_id)
        quarantine_path = self._quarantine_revalidation_path(located, request)
        audio_bytes = self.audio_store.read_quarantined(
            located.project_id,
            located.id,
            quarantine_path,
        )
        take_id = str(uuid4())
        metadata: dict | None = None
        try:
            metadata = self._store_revalidated_generation_audio(
                located,
                take_id,
                audio_bytes,
            )
            provider_duration_ms = self._revalidated_provider_duration_ms(
                located,
                physical_duration_seconds=float(metadata["duration_seconds"]),
            )
            if (
                located.adapter in {"minimax_music", "mureka_music"}
                and provider_duration_ms is not None
                and not self._provider_duration_matches_physical_audio(
                    provider_duration_ms,
                    float(metadata["duration_seconds"]),
                )
            ):
                raise AudioAssetError(
                    "provider duration metadata still does not match the quarantined audio"
                )
        except Exception:
            if metadata is not None:
                self.audio_store.remove(str(metadata["relative_path"]))
            raise

        assert metadata is not None

        now = datetime.now(timezone.utc)
        provider_label = {
            "eleven_music": "Eleven Music",
            "minimax_music": "MiniMax Music",
            "mureka_music": "Mureka",
            "stable_audio": "Stable Audio",
        }[located.adapter]
        take = GenerationTake(
            id=take_id,
            project_id=located.project_id,
            run_id=located.run_id,
            provider=provider_label,
            provider_job_id=located.provider_song_id,
            provider_reported_duration_ms=provider_duration_ms,
            origin="generated_api",
            generation_job_id=located.id,
            adapter=located.adapter,
            model_id=located.model_id,
            output_format=located.output_format,
            request_sha256=located.request_sha256,
            imported_at=now,
            **metadata,
        )

        def attach(latest: CreativeProject) -> GenerationJob:
            current = self._find_generation_job(latest, job_id)
            current_quarantine_path = self._quarantine_revalidation_path(
                current,
                request,
            )
            if current_quarantine_path != quarantine_path:
                raise GenerationJobConflictError(
                    "the registered quarantine file changed during local revalidation"
                )
            if current.provider_song_id != take.provider_job_id:
                raise GenerationJobConflictError(
                    "the Provider result identity changed during local revalidation"
                )
            if any(existing.sha256 == take.sha256 for existing in latest.takes):
                raise DuplicateAudioError("generated audio is already attached to the project")
            latest.takes.append(take)
            completed = current.model_copy(
                update={
                    "status": "VERIFIED",
                    "provider_reported_duration_ms": provider_duration_ms,
                    "take_id": take.id,
                    "quarantine_path": None,
                    "quarantine_paths": [],
                    "error": None,
                    "completed_at": now,
                }
            )
            self._replace_generation_job(latest, completed)
            latest.generation_status = "IMPORTED"
            latest.updated_at = now
            return completed

        try:
            completed = self.repository.mutate(located.project_id, attach)
        except Exception:
            self.audio_store.remove(take.relative_path)
            raise
        try:
            self.audio_store.remove(quarantine_path)
        except OSError:
            # The verified copy and aggregate commit are authoritative.  An
            # unreferenced quarantine copy is safe to clean up later.
            pass
        return self._best_effort_analyze_verified_takes(completed)

    @staticmethod
    def _quarantine_revalidation_path(
        job: GenerationJob,
        request: RevalidateQuarantinedAudioRequest,
    ) -> str:
        if request.expected_request_sha256 != job.request_sha256:
            raise GenerationJobConflictError(
                "generation request changed; the quarantined file was not touched"
            )
        if job.adapter == "sunoapi_org":
            raise GenerationJobConflictError(
                "SunoAPI.org requires both paid outputs; single-file quarantine revalidation is forbidden"
            )
        if job.adapter not in LOCAL_QUARANTINE_REVALIDATION_ADAPTERS:
            raise GenerationJobConflictError(
                "this generation adapter does not support local quarantine revalidation"
            )
        if job.status != "VALIDATION_FAILED" or job.error is None:
            raise GenerationJobConflictError(
                "only a VALIDATION_FAILED Job can revalidate quarantined audio"
            )
        if job.error.code not in LOCAL_QUARANTINE_REVALIDATION_ERROR_CODES:
            raise GenerationJobConflictError(
                "this failure did not retain locally revalidatable audio"
            )
        if job.submitted_at is None or not job.provider_song_id:
            raise GenerationJobConflictError(
                "the original Provider submission identity is incomplete"
            )
        if job.take_id is not None or job.take_ids or job.provider_output_ids:
            raise GenerationJobConflictError(
                "the Job already contains output identities and cannot use single-file recovery"
            )
        paths = list(dict.fromkeys([*job.quarantine_paths, job.quarantine_path]))
        paths = [path for path in paths if path]
        if len(paths) != 1:
            raise GenerationJobConflictError(
                "exactly one registered quarantine file is required"
            )
        return paths[0]

    def _store_revalidated_generation_audio(
        self,
        job: GenerationJob,
        take_id: str,
        audio_bytes: bytes,
    ) -> dict:
        if job.adapter == "minimax_music":
            return self.audio_store.store_generated_minimax_mp3(
                job.project_id,
                take_id,
                audio_bytes,
            )
        if job.adapter == "mureka_music":
            return self.audio_store.store_generated_provider_audio(
                job.project_id,
                take_id,
                audio_bytes,
                provider_slug="mureka-music",
                expected_codecs=("MP3", "WAV", "FLAC"),
                expected_sample_rate_hz=None,
                expected_duration_seconds=None,
            )
        if job.adapter == "stable_audio":
            stable_expected_codec = "WAV" if job.output_format == "wav" else "MP3"
            return self.audio_store.store_generated_provider_audio(
                job.project_id,
                take_id,
                audio_bytes,
                provider_slug="stable-audio",
                expected_codecs=(stable_expected_codec,),
                expected_sample_rate_hz=44_100,
                expected_duration_seconds=job.duration_ms / 1000,
            )
        return self.audio_store.store_generated_mp3(
            job.project_id,
            take_id,
            audio_bytes,
            expected_duration_seconds=job.duration_ms / 1000,
        )

    @staticmethod
    def _provider_duration_matches_physical_audio(
        provider_duration_ms: int,
        physical_duration_seconds: float,
    ) -> bool:
        provider_duration_seconds = provider_duration_ms / 1000
        duration_tolerance = max(1.5, provider_duration_seconds * 0.05)
        return (
            abs(physical_duration_seconds - provider_duration_seconds)
            <= duration_tolerance
        )

    @classmethod
    def _revalidated_provider_duration_ms(
        cls,
        job: GenerationJob,
        *,
        physical_duration_seconds: float,
    ) -> int | None:
        duration_ms = job.provider_reported_duration_ms
        if (
            job.adapter != "mureka_music"
            or job.compiler_version != "mureka-music-intent-v2"
            or job.error is None
            or job.error.code != "PROVIDER_DURATION_METADATA_MISMATCH"
            or duration_ms is None
            or duration_ms <= MUREKA_MAX_SUPPORTED_DURATION_MS
            or duration_ms % 1000 != 0
        ):
            return duration_ms

        # Legacy adapter v2 multiplied Mureka's documented millisecond integer
        # by 1000.  Repair only that exact 1000x signature when the corrected
        # candidate independently agrees with the physical MP3.
        legacy_candidate_ms = duration_ms // 1000
        if not 3_000 <= legacy_candidate_ms <= MUREKA_MAX_SUPPORTED_DURATION_MS:
            return duration_ms
        if cls._provider_duration_matches_physical_audio(
            legacy_candidate_ms,
            physical_duration_seconds,
        ):
            return legacy_candidate_ms
        return duration_ms

    def reconcile_generation_job_with_audio(
        self,
        job_id: str,
        *,
        filename: str,
        content: bytes,
    ) -> GenerationTake:
        """Bind a user-supplied physical result to an UNKNOWN job without provider I/O.

        Project, Run, Provider, model and request lineage are derived exclusively
        from the persisted job.  The uploaded file is written first so the domain
        contract can verify measured bytes, then the Take, immutable reconciliation
        record and terminal job state are appended in one repository mutation.
        """

        located = self.get_generation_job(job_id)
        if located.adapter == "mureka_music":
            raise GenerationReconciliationError(
                "Mureka 每次任务有两个计费输出，单个文件不能把原任务标记为已完成；"
                "请使用已保存的任务号继续找回原任务。",
                code="MUREKA_PAID_OUTPUT_SET_REQUIRED_FOR_RECONCILIATION",
            )
        if located.adapter == "sunoapi_org":
            raise GenerationReconciliationError(
                "SunoAPI.org 每次任务有两个付费输出，单个文件不能把原任务标记为已完成；"
                "有任务号时请继续找回原任务，没有任务号时请先在平台核对。",
                code="SUNOAPI_PAIR_REQUIRED_FOR_RECONCILIATION",
            )
        take_id = str(uuid4())
        metadata = self.audio_store.store(
            located.project_id,
            take_id,
            filename,
            content,
        )
        resolved_at = datetime.now(timezone.utc)
        try:
            def attach(
                latest: CreativeProject,
            ) -> tuple[GenerationTake, GenerationJob]:
                current = self._find_generation_job(latest, job_id)
                run = self._find_run(latest, current.run_id)
                reconciliation = build_unknown_submission_reconciliation(current)
                record = build_manual_reconciliation_record(
                    reconciliation=reconciliation,
                    current_job=current,
                    repository_project_id=latest.id,
                    resolved_run_id=run.id,
                    take_id=take_id,
                    filename=str(metadata["filename"]),
                    content=content,
                    stored_sha256=str(metadata["sha256"]),
                    stored_size_bytes=int(metadata["size_bytes"]),
                    physical_audio_verified=True,
                    existing_takes=latest.takes,
                    existing_records=latest.generation_reconciliations,
                    resolved_at=resolved_at,
                )
                take_payload = {
                    **metadata,
                    **manual_reconciliation_take_fields(record),
                    "provider_reported_duration_ms": current.provider_reported_duration_ms,
                    "imported_at": resolved_at,
                }
                take = GenerationTake.model_validate(take_payload)
                assert_manual_reconciliation_take_lineage(record, take)
                latest.takes.append(take)
                latest.generation_reconciliations.append(record)
                completed = current.model_copy(
                    update={
                        "status": "VERIFIED",
                        "take_id": take.id,
                        "completed_at": resolved_at,
                    }
                )
                self._replace_generation_job(latest, completed)
                latest.generation_status = "IMPORTED"
                latest.updated_at = resolved_at
                return take, completed

            take, completed = self.repository.mutate(located.project_id, attach)
        except Exception:
            self.audio_store.remove(str(metadata["relative_path"]))
            raise
        self._best_effort_analyze_verified_takes(completed)
        try:
            latest = self.repository.get(located.project_id)
        except Exception as exc:
            logger.warning(
                "verified Take refresh failed after local analysis "
                "project_id=%s job_id=%s take_id=%s error_type=%s",
                located.project_id,
                completed.id,
                take.id,
                exc.__class__.__name__,
            )
            return take
        refreshed = next((item for item in latest.takes if item.id == take.id), None)
        if refreshed is None:
            logger.warning(
                "verified Take was not found during post-analysis refresh "
                "project_id=%s job_id=%s take_id=%s",
                located.project_id,
                completed.id,
                take.id,
            )
            return take
        return refreshed

    def reconcile_generation_job_no_result(
        self,
        job_id: str,
        *,
        user_confirmed_no_result: bool,
    ) -> GenerationReconciliationRecord:
        """Record a Provider-console no-result finding without reviving authorization."""

        located = self.get_generation_job(job_id)
        resolved_at = datetime.now(timezone.utc)

        def resolve(latest: CreativeProject) -> GenerationReconciliationRecord:
            current = self._find_generation_job(latest, job_id)
            run = self._find_run(latest, current.run_id)
            reconciliation = build_unknown_submission_reconciliation(current)
            record = build_no_result_reconciliation_record(
                reconciliation=reconciliation,
                current_job=current,
                repository_project_id=latest.id,
                resolved_run_id=run.id,
                user_confirmed_no_result=user_confirmed_no_result,
                existing_records=latest.generation_reconciliations,
                resolved_at=resolved_at,
            )
            latest.generation_reconciliations.append(record)
            completed = current.model_copy(
                update={
                    "status": "RECONCILED_NO_RESULT",
                    "completed_at": resolved_at,
                }
            )
            self._replace_generation_job(latest, completed)
            latest.updated_at = resolved_at
            return record

        return self.repository.mutate(located.project_id, resolve)

    def evaluate_take(self, take_id: str, request: EvaluateTakeRequest) -> GenerationTake:
        for summary in self.repository.list():
            if not any(take.id == take_id for take in summary.takes):
                continue

            def evaluate(project: CreativeProject) -> GenerationTake:
                for index, take in enumerate(project.takes):
                    if take.id != take_id:
                        continue
                    evaluation = TakeEvaluation(
                        score=request.score,
                        favorite=request.favorite,
                        reason=request.reason,
                        created_at=datetime.now(timezone.utc),
                    )
                    updated = take.model_copy(update={"evaluation": evaluation})
                    project.takes[index] = updated
                    project.taste_evidence = [
                        evidence
                        for evidence in project.taste_evidence
                        if not (
                            evidence.evidence_type == "take_evaluation"
                            and evidence.take_id == take_id
                        )
                    ]
                    project.taste_evidence.append(
                        TasteEvidence(
                            id=str(uuid4()),
                            project_id=project.id,
                            run_id=take.run_id,
                            take_id=take.id,
                            evidence_type="take_evaluation",
                            reason=request.reason,
                            attributes=[
                                f"score:{request.score}",
                                f"favorite:{str(request.favorite).lower()}",
                            ],
                            created_at=evaluation.created_at,
                        )
                    )
                    project.generation_status = "VERIFIED"
                    project.updated_at = evaluation.created_at
                    return updated
                raise TakeNotFoundError(take_id)

            return self.repository.mutate(summary.id, evaluate)
        raise TakeNotFoundError(take_id)

    def record_take_comparison(
        self,
        project_id: str,
        request: CreateTakeComparisonRequest,
    ) -> TakeComparisonEvidence:
        """Persist one explicit A/B choice from a single verified paid task.

        Candidate metadata is resolved from the project aggregate inside the
        same repository mutation.  The API never accepts client-supplied file
        hashes, provider identities, or lineage snapshots.
        """

        compared_at = datetime.now(timezone.utc)

        def record(project: CreativeProject) -> TakeComparisonEvidence:
            take_by_id = {take.id: take for take in project.takes}
            try:
                candidates = tuple(
                    take_by_id[take_id] for take_id in request.candidate_take_ids
                )
            except KeyError as exc:
                raise TakeNotFoundError(str(exc.args[0])) from exc

            generation_job_ids = {take.generation_job_id for take in candidates}
            if None in generation_job_ids or len(generation_job_ids) != 1:
                raise TakeComparisonContractError(
                    "compared Takes must come from the same generation task",
                    code="TAKE_COMPARISON_JOB_MISMATCH",
                )
            job_id = next(iter(generation_job_ids))
            job = self._find_generation_job(project, str(job_id))
            if job.status != "VERIFIED":
                raise TakeComparisonContractError(
                    "pairwise evidence requires a verified generation task",
                    code="TAKE_COMPARISON_JOB_NOT_VERIFIED",
                )
            if tuple(job.take_ids) != request.candidate_take_ids:
                raise TakeComparisonContractError(
                    "comparison must contain the exact two outputs from one generation task",
                    code="TAKE_COMPARISON_OUTPUT_SET_MISMATCH",
                )
            if len(job.take_ids) != 2:
                raise TakeComparisonContractError(
                    "pairwise evidence requires exactly two outputs",
                    code="TAKE_COMPARISON_PAIR_REQUIRED",
                )
            run = self._find_run(project, job.run_id)
            if any(take.run_id != run.id for take in candidates):
                raise TakeComparisonContractError(
                    "compared Takes do not match the generation task run",
                    code="TAKE_COMPARISON_RUN_MISMATCH",
                )
            for take in candidates:
                self._require_healthy_take(take)

            evidence = build_take_comparison_evidence(
                evidence_id=str(uuid4()),
                project_id=project.id,
                request=request,
                candidate_takes=candidates,
                created_at=compared_at,
            )
            existing = next(
                (
                    item
                    for item in project.take_comparisons
                    if item.selection_sha256 == evidence.selection_sha256
                ),
                None,
            )
            if existing is not None:
                return existing
            project.take_comparisons.append(evidence)
            project.updated_at = compared_at
            return evidence

        return self.repository.mutate(project_id, record)

    def add_audio_evidence(
        self,
        project_id: str,
        request: CreateAudioEvidenceRequest,
    ) -> AudioEvidenceMarker:
        now = datetime.now(timezone.utc)

        def attach(project: CreativeProject) -> AudioEvidenceMarker:
            marker = AudioEvidenceMarker(
                id=str(uuid4()),
                project_id=project.id,
                take_id=request.take_id,
                start_ms=request.start_ms,
                end_ms=request.end_ms,
                arrangement_section_ref=request.arrangement_section_ref,
                lyric_section_ref=request.lyric_section_ref,
                category=request.category,
                observation=request.observation,
                confidence=request.confidence,
                source="manual",
                intentional_artifact=request.intentional_artifact,
                user_verdict=request.user_verdict,
                created_at=now,
                updated_at=now,
            )
            take = validate_audio_evidence_candidate(project, marker)
            self._require_healthy_take(take)
            project.audio_evidence.append(marker)
            project.updated_at = now
            return marker

        return self.repository.mutate(project_id, attach)

    def _best_effort_analyze_verified_takes(
        self,
        job: GenerationJob,
    ) -> GenerationJob:
        """Attach local physical evidence without weakening a VERIFIED result.

        The Job and its audio files are already authoritative before this helper
        runs.  Each Take is therefore isolated: a local analyzer or persistence
        failure is logged and cannot demote the Job, delete audio, or prevent a
        sibling paid output from being analyzed.
        """

        if job.status != "VERIFIED":
            return job

        take_ids = list(
            dict.fromkeys(
                take_id
                for take_id in (job.take_id, *job.take_ids)
                if take_id is not None
            )
        )
        for take_id in take_ids:
            try:
                project = self.repository.get(job.project_id)
                current_job = self._find_generation_job(project, job.id)
                if current_job.status != "VERIFIED":
                    return current_job
                take = next(
                    (item for item in project.takes if item.id == take_id),
                    None,
                )
                if take is None:
                    raise TakeNotFoundError(take_id)
                if take.generation_job_id != job.id:
                    raise GenerationJobConflictError(
                        "verified Take is not bound to the completed generation job"
                    )
                if (
                    take.audio_qc is not None
                    and take.deterministic_audio_analysis is not None
                    and take.quality_assessment is not None
                ):
                    continue
                self.analyze_take_physical(job.project_id, take_id)
            except Exception as exc:
                logger.warning(
                    "best-effort local analysis failed for verified Take "
                    "project_id=%s job_id=%s take_id=%s error_type=%s",
                    job.project_id,
                    job.id,
                    take_id,
                    exc.__class__.__name__,
                )

        try:
            latest = self.repository.get(job.project_id)
            return self._find_generation_job(latest, job.id)
        except Exception as exc:
            logger.warning(
                "verified Job refresh failed after local analysis "
                "project_id=%s job_id=%s error_type=%s",
                job.project_id,
                job.id,
                exc.__class__.__name__,
            )
            return job

    def analyze_take_physical(
        self,
        project_id: str,
        take_id: str,
    ) -> GenerationTake:
        project = self.repository.get(project_id)
        take = next((item for item in project.takes if item.id == take_id), None)
        if take is None:
            raise TakeNotFoundError(take_id)
        handle, _ = self.audio_store.open_registered(
            take.relative_path,
            expected_size_bytes=take.size_bytes,
        )
        try:
            physical_path = str(handle.name)
            content = handle.read()
        finally:
            handle.close()
        if hashlib.sha256(content).hexdigest() != take.sha256:
            raise AudioEvidenceContractError(
                "physical Take checksum no longer matches its record"
            )
        analysis = self.reference_audio_store.analyze_content(content)
        audio_qc: AudioQcReport | None = None
        try:
            qc_result = analyze_audio_qc(physical_path)
            audio_qc = AudioQcReport.model_validate(qc_result.to_dict())
            if (
                audio_qc.sha256 != take.sha256
                or audio_qc.file_size_bytes != take.size_bytes
            ):
                raise ValueError("audio technical QC does not match the registered Take")
        except Exception as exc:
            audio_qc = None
            logger.warning(
                "audio technical QC unavailable; preserving prior physical analysis "
                "project_id=%s take_id=%s error_type=%s",
                project_id,
                take_id,
                exc.__class__.__name__,
            )
        now = datetime.now(timezone.utc)

        def attach(project_latest: CreativeProject) -> GenerationTake:
            for index, current in enumerate(project_latest.takes):
                if current.id != take_id:
                    continue
                if current.sha256 != take.sha256:
                    raise AudioEvidenceContractError(
                        "physical Take changed before analysis could be saved"
                    )
                updates: dict[str, object] = {
                    "deterministic_audio_analysis": analysis,
                }
                if audio_qc is not None:
                    updates["audio_qc"] = audio_qc
                updated = current.model_copy(update=updates)
                project_latest.takes[index] = updated
                project_latest.audio_evidence = [
                    marker
                    for marker in project_latest.audio_evidence
                    if not (
                        marker.take_id == take_id
                        and marker.source == "deterministic_analysis"
                    )
                ]
                end_ms = round((current.duration_seconds or 0) * 1000)
                if end_ms <= 0:
                    raise AudioEvidenceContractError(
                        "Take duration must be measured before physical analysis"
                    )
                candidates = [
                    AudioEvidenceMarker(
                        id=str(uuid4()),
                        project_id=project_latest.id,
                        take_id=take_id,
                        start_ms=0,
                        end_ms=end_ms,
                        category="observation",
                        observation=(
                            f"本地 PCM 物理分析：Peak {analysis.peak_dbfs} dBFS，"
                            f"RMS {analysis.rms_dbfs} dBFS，静音比例 {analysis.silence_fraction:.3%}，"
                            f"削波比例 {analysis.clipping_fraction:.3%}。"
                        ),
                        confidence=1,
                        source="deterministic_analysis",
                        created_at=now,
                        updated_at=now,
                    )
                ]
                if analysis.bpm_estimate is not None:
                    bpm = analysis.bpm_estimate
                    candidates.append(
                        AudioEvidenceMarker(
                            id=str(uuid4()),
                            project_id=project_latest.id,
                            take_id=take_id,
                            start_ms=0,
                            end_ms=end_ms,
                            category="observation",
                            observation=(
                                f"BPM 估计 {bpm.value}（{bpm.algorithm} v{bpm.algorithm_version}，"
                                f"置信 {bpm.confidence}）；是包络 onset 的确定性估计，不是听音结论。"
                            ),
                            confidence=bpm.confidence,
                            source="deterministic_analysis",
                            created_at=now,
                            updated_at=now,
                        )
                    )
                if analysis.clipping_fraction >= 0.001:
                    candidates.append(
                        AudioEvidenceMarker(
                            id=str(uuid4()),
                            project_id=project_latest.id,
                            take_id=take_id,
                            start_ms=0,
                            end_ms=end_ms,
                            category="issue",
                            observation=(
                                f"检测到 {analysis.clipping_fraction:.3%} 样本接近满幅；"
                                "这是物理削波候选，仍需人工判断是否为有意设计。"
                            ),
                            confidence=0.95,
                            source="deterministic_analysis",
                            created_at=now,
                            updated_at=now,
                        )
                    )
                if analysis.silence_fraction >= 0.15:
                    candidates.append(
                        AudioEvidenceMarker(
                            id=str(uuid4()),
                            project_id=project_latest.id,
                            take_id=take_id,
                            start_ms=0,
                            end_ms=end_ms,
                            category="question",
                            observation=(
                                f"低于 -50 dBFS 的样本占 {analysis.silence_fraction:.3%}；"
                                "这是静音比例候选，不等于作品存在音乐问题。"
                            ),
                            confidence=0.8,
                            source="deterministic_analysis",
                            created_at=now,
                            updated_at=now,
                        )
                    )
                for boundary in analysis.section_boundary_candidates:
                    start_ms = max(0, boundary.position_ms - 250)
                    candidate_end = min(end_ms, boundary.position_ms + 250)
                    if candidate_end <= start_ms:
                        continue
                    candidates.append(
                        AudioEvidenceMarker(
                            id=str(uuid4()),
                            project_id=project_latest.id,
                            take_id=take_id,
                            start_ms=start_ms,
                            end_ms=candidate_end,
                            category="transition",
                            observation=(
                                "两秒 RMS 能量变化形成段落边界候选；"
                                "不是系统听出的曲式事实。"
                            ),
                            confidence=boundary.confidence,
                            source="deterministic_analysis",
                            created_at=now,
                            updated_at=now,
                        )
                    )
                project_latest.audio_evidence.extend(candidates)
                project_latest.updated_at = now
                return updated
            raise TakeNotFoundError(take_id)

        self.repository.mutate(project_id, attach)
        return self.assess_take_quality(project_id, take_id)

    def assess_take_quality(
        self,
        project_id: str,
        take_id: str,
    ) -> GenerationTake:
        """Persist an evidence-bound quality pass after physical analysis."""
        project = self.repository.get(project_id)
        take = next((item for item in project.takes if item.id == take_id), None)
        if take is None:
            raise TakeNotFoundError(take_id)
        run = self._find_run(project, take.run_id)
        assessment = assess_music_quality(project, run, take)
        now = datetime.now(timezone.utc)

        def attach_quality(latest: CreativeProject) -> GenerationTake:
            for index, current in enumerate(latest.takes):
                if current.id != take_id:
                    continue
                updated = current.model_copy(
                    update={"quality_assessment": assessment}
                )
                latest.takes[index] = updated
                latest.updated_at = now
                return updated
            raise TakeNotFoundError(take_id)

        return self.repository.mutate(project_id, attach_quality)

    def provider_benchmark(
        self,
        project_id: str,
        run_id: str | None = None,
    ) -> ProviderBenchmarkSnapshot:
        """Return a comparable, evidence-bound sample set for one creative brief.

        This is descriptive evidence only. It never ranks a provider from one
        Take and never feeds a marketing claim into autonomous routing.
        """
        project = self.repository.get(project_id)
        selected_run_id = run_id or project.selected_run_id
        if not selected_run_id:
            raise RunNotFoundError("project has no selected run")
        run = self._find_run(project, selected_run_id)
        samples: list[ProviderBenchmarkSample] = []
        for take in project.takes:
            if take.run_id != run.id:
                continue
            quality = take.quality_assessment
            evaluation = take.evaluation
            physical = quality.physical_score if quality else None
            human_score = evaluation.score if evaluation else None
            samples.append(
                ProviderBenchmarkSample(
                    provider=take.provider,
                    adapter=take.adapter,
                    model_id=take.model_id,
                    take_id=take.id,
                    duration_seconds=take.duration_seconds,
                    physical_score=physical,
                    human_score=human_score,
                    human_reason=evaluation.reason if evaluation else None,
                    evidence_status=(
                        "PHYSICAL_AND_HUMAN"
                        if physical is not None and human_score is not None
                        else "PHYSICAL_ONLY"
                        if physical is not None
                        else "MISSING_PHYSICAL"
                    ),
                )
            )
        comparable = sum(
            1 for sample in samples if sample.evidence_status == "PHYSICAL_AND_HUMAN"
        )
        return ProviderBenchmarkSnapshot(
            project_id=project.id,
            run_id=run.id,
            samples=samples,
            comparable_sample_count=comparable,
            boundary=(
                "只有同一 Run、相同创作合同、同时具备物理质量证据和人工评分的 Take 才算可比较样本；"
                "样本不足时不会自动改变 Provider 路由。"
            ),
            generated_at=datetime.now(timezone.utc),
        )

    def update_audio_evidence(
        self,
        project_id: str,
        marker_id: str,
        request: UpdateAudioEvidenceRequest,
    ) -> AudioEvidenceMarker:
        now = datetime.now(timezone.utc)

        def update(project: CreativeProject) -> AudioEvidenceMarker:
            for index, current in enumerate(project.audio_evidence):
                if current.id != marker_id:
                    continue
                marker = current.model_copy(
                    update={
                        "start_ms": request.start_ms,
                        "end_ms": request.end_ms,
                        "arrangement_section_ref": request.arrangement_section_ref,
                        "lyric_section_ref": request.lyric_section_ref,
                        "category": request.category,
                        "observation": request.observation,
                        "confidence": request.confidence,
                        "intentional_artifact": request.intentional_artifact,
                        "user_verdict": request.user_verdict,
                        "updated_at": now,
                    }
                )
                take = validate_audio_evidence_candidate(project, marker)
                self._require_healthy_take(take)
                project.audio_evidence[index] = marker
                project.updated_at = now
                return marker
            raise AudioEvidenceNotFoundError(marker_id)

        return self.repository.mutate(project_id, update)

    def _require_healthy_take(self, take: GenerationTake) -> None:
        audit = audit_registered_file(
            root=self.audio_store.root,
            relative_path=take.relative_path,
            expected_size_bytes=take.size_bytes,
            expected_sha256=take.sha256,
            verify_checksum=True,
            require_readable_audio=True,
            forbidden_top_level="_quarantine",
        )
        if audit.status != "READY":
            raise AudioEvidenceContractError(
                "audio evidence cannot be attached because the physical Take is not verified"
            )

    def assess_take(
        self,
        project_id: str,
        take_id: str,
        request: AssessTakeRequest,
    ) -> TakeAcceptanceAssessment:
        now = datetime.now(timezone.utc)

        def assess(project: CreativeProject) -> TakeAcceptanceAssessment:
            take = next((item for item in project.takes if item.id == take_id), None)
            if take is None:
                raise TakeNotFoundError(take_id)
            run = self._find_run(project, take.run_id)
            if run.work_order is not None and run.work_order_sha256:
                work_order = run.work_order
                order_sha256 = run.work_order_sha256
            else:
                source = run.source_snapshot or project.source
                assets = run.source_asset_snapshot or [
                    item for item in project.source_assets if item.active
                ]
                graph = build_task_graph(source, assets)
                work_order = build_work_order(
                    source,
                    assets,
                    source_revision=run.source_revision,
                    engine=run.engine,
                    model=run.model,
                    task_graph=graph,
                    max_total_tokens=(
                        run.budget_policy.max_total_tokens
                        if run.budget_policy is not None
                        else None
                    ),
                    created_at=run.created_at,
                )
                order_sha256 = work_order_sha256(work_order)
            audit = audit_registered_file(
                root=self.audio_store.root,
                relative_path=take.relative_path,
                expected_size_bytes=take.size_bytes,
                expected_sha256=take.sha256,
                verify_checksum=True,
                require_readable_audio=True,
                forbidden_top_level="_quarantine",
            )
            existing = next(
                (item for item in project.take_acceptance if item.take_id == take.id),
                None,
            )
            assessment = build_take_acceptance(
                project=project,
                run=run,
                take=take,
                rubric=work_order.acceptance_rubric,
                work_order_sha256=order_sha256,
                media_audit=audit,
                request=request,
                assessment_id=existing.id if existing else str(uuid4()),
                created_at=existing.created_at if existing else now,
                updated_at=now,
            )
            project.take_acceptance = [
                item for item in project.take_acceptance if item.take_id != take.id
            ]
            project.take_acceptance.append(assessment)
            project.taste_evidence = [
                item
                for item in project.taste_evidence
                if not (
                    item.evidence_type == "take_acceptance" and item.take_id == take.id
                )
            ]
            if request.user_verdict != "PENDING":
                project.taste_evidence.append(
                    TasteEvidence(
                        id=str(uuid4()),
                        project_id=project.id,
                        run_id=run.id,
                        take_id=take.id,
                        evidence_type="take_acceptance",
                        reason=request.user_reason or request.user_verdict,
                        attributes=[
                            f"verdict:{request.user_verdict.lower()}",
                            f"overall:{assessment.overall_status.lower()}",
                        ],
                        created_at=now,
                    )
                )
            project.updated_at = now
            return assessment

        return self.repository.mutate(project_id, assess)

    def open_take_audio(self, take_id: str) -> tuple[GenerationTake, BinaryIO, int]:
        """Resolve a physical audio file exclusively through a registered take."""

        for project in self.repository.list():
            for take in project.takes:
                if take.id != take_id:
                    continue
                handle, size_bytes = self.audio_store.open_registered(
                    take.relative_path,
                    expected_size_bytes=take.size_bytes,
                )
                return take, handle, size_bytes
        raise TakeNotFoundError(take_id)

    def build_release_package(
        self,
        project_id: str,
        take_id: str,
        request: ReleasePackageRequest,
    ) -> ReleasePackageArtifact:
        """Build a download-only evidence ZIP from one immutable registered Take.

        The method intentionally has no provider, transcoding, or repository
        mutation path.  It re-verifies the registered bytes before reading them
        so a package cannot describe a missing or substituted audio file.
        """

        project = self.repository.get(project_id)
        take = next((item for item in project.takes if item.id == take_id), None)
        if take is None:
            raise TakeNotFoundError(take_id)
        if take.sha256 != request.expected_take_sha256:
            raise GenerationJobConflictError(
                "the selected audio changed; refresh the release details before downloading"
            )
        self._require_healthy_take(take)
        job: GenerationJob | None = None
        if take.generation_job_id:
            try:
                job = self._find_generation_job(project, take.generation_job_id)
            except GenerationJobNotFoundError as exc:
                raise ReleasePackageError(
                    "generated audio has no recoverable provider job lineage"
                ) from exc
        handle, size_bytes = self.audio_store.open_registered(
            take.relative_path,
            expected_size_bytes=take.size_bytes,
        )
        try:
            content = handle.read()
        finally:
            handle.close()
        if size_bytes != take.size_bytes:
            raise ReleasePackageError(
                "registered audio size no longer matches its record"
            )
        return build_release_zip(
            project=project,
            take=take,
            job=job,
            audio_content=content,
            request=request,
        )

    def get_project(self, project_id: str) -> CreativeProject:
        return self.repository.get(project_id)

    async def create_lyrics_translation(
        self,
        project_id: str,
        run_id: str,
    ) -> LyricTranslationArtifact:
        """Create or reuse one display-only Chinese translation.

        The operation is isolated from DirectionRun and GenerationJob state.
        It may call one text model plus one bounded fallback, but never a music
        provider. A per-run lock makes repeated UI clicks idempotent.
        """

        key = (project_id, run_id)
        lock = self._lyrics_translation_locks.setdefault(key, asyncio.Lock())
        async with lock:
            project = self.repository.get(project_id)
            run = self._find_run(project, run_id)
            if run.status not in {"SUCCEEDED", "NEEDS_REVIEW"}:
                raise InvalidRunStateError("方案还没有完成，暂时不能生成中文对照。")
            song_plan = run.outputs.song_plan
            if song_plan is None:
                raise LyricsTranslationContractError(
                    "当前方案没有演唱歌词，因此不需要中文对照。"
                )
            if not is_english_song_plan(song_plan):
                raise LyricsTranslationContractError(
                    "只有英文演唱方案需要生成中文对照。"
                )
            records = lyric_source_records(song_plan)
            source_sha = lyrics_source_sha256(records)
            plan_sha = song_plan_sha256(song_plan)
            existing = next(
                (
                    item
                    for item in reversed(project.lyric_translations)
                    if item.run_id == run_id
                    and item.song_plan_sha256 == plan_sha
                    and item.lyrics_source_sha256 == source_sha
                ),
                None,
            )
            if existing is not None:
                return existing
            reusable = next(
                (
                    item
                    for item in reversed(project.lyric_translations)
                    if item.lyrics_source_sha256 == source_sha
                ),
                None,
            )
            if reusable is not None:
                artifact = reuse_translation(
                    source=reusable,
                    project_id=project_id,
                    run_id=run_id,
                    song_plan=song_plan,
                )
            else:
                artifact = await generate_translation(
                    project_id=project_id,
                    run_id=run_id,
                    song_plan=song_plan,
                    primary=self.minimax_m3_engine,
                    fallback=self.deepseek_engine,
                )

            def append(current_project: CreativeProject) -> LyricTranslationArtifact:
                current_run = self._find_run(current_project, run_id)
                current_plan = current_run.outputs.song_plan
                if current_plan is None:
                    raise LyricsTranslationContractError(
                        "保存中文对照前方案歌词已不可用，请重新打开该版本。"
                    )
                current_records = lyric_source_records(current_plan)
                if (
                    song_plan_sha256(current_plan) != artifact.song_plan_sha256
                    or lyrics_source_sha256(current_records)
                    != artifact.lyrics_source_sha256
                ):
                    raise LyricsTranslationContractError(
                        "歌词在翻译期间已经变化；没有保存旧版对照，请重试。"
                    )
                duplicate = next(
                    (
                        item
                        for item in reversed(current_project.lyric_translations)
                        if item.run_id == run_id
                        and item.song_plan_sha256 == artifact.song_plan_sha256
                        and item.lyrics_source_sha256 == artifact.lyrics_source_sha256
                    ),
                    None,
                )
                if duplicate is not None:
                    return duplicate
                if len(current_project.lyric_translations) >= 100:
                    raise LyricsTranslationContractError(
                        "这个项目保存的歌词对照已达到上限，请先归档旧项目。"
                    )
                current_project.lyric_translations.append(artifact)
                current_project.updated_at = datetime.now(timezone.utc)
                return artifact

            return self.repository.mutate(project_id, append)

    def list_projects(self) -> list[CreativeProject]:
        return self.repository.list()

    def assert_repository_storage_ready(self) -> None:
        self.repository.assert_storage_ready()

    def set_repository_integrity_status(self, status: str) -> None:
        if status not in {"READY", "FAILED", "NOT_CHECKED"}:
            raise ValueError("invalid repository integrity status")
        self._repository_integrity_status = status

    def repository_integrity_status(self) -> str:
        return self._repository_integrity_status

    def registered_media_health_status(self) -> str:
        return self._last_registered_media_audit_status or "NOT_CHECKED"

    def list_project_summaries(self) -> list[ProjectSummary]:
        summaries: list[ProjectSummary] = []
        for project in self.repository.list():
            selected = next(
                (run for run in project.runs if run.id == project.selected_run_id), None
            )
            raw_title = project.source.title.strip()
            needs_plan_title = (
                not raw_title
                or raw_title == "未命名作品"
                or len(raw_title) > 36
                or "_cgi-bin_" in raw_title
                or "/" in raw_title
            )
            display_title = raw_title
            if needs_plan_title:
                candidates = [selected] if selected is not None else []
                candidates.extend(
                    run for run in reversed(project.runs) if run is not selected
                )
                for candidate in candidates:
                    song_plan = candidate.outputs.song_plan
                    working_title = (
                        song_plan.working_title
                        if song_plan is not None
                        else None
                    )
                    if working_title and working_title.strip():
                        display_title = working_title.strip()
                        break
            cover = next(
                (
                    asset
                    for asset in project.source_assets
                    if asset.active and asset.kind == "image"
                ),
                None,
            )
            summaries.append(
                ProjectSummary(
                    id=project.id,
                    title=project.source.title,
                    display_title=display_title or None,
                    status=project.status,
                    revision=project.revision,
                    created_at=project.created_at,
                    updated_at=project.updated_at,
                    creation_mode=project.source.creation_mode,
                    intent=project.source.intent,
                    target_duration_seconds=project.source.target_duration_seconds,
                    vocals=project.source.vocals,
                    run_count=len(project.runs),
                    take_count=len(project.takes),
                    source_count=len([asset for asset in project.source_assets if asset.active]),
                    selected_run_status=selected.status if selected else None,
                    latest_take_id=project.takes[-1].id if project.takes else None,
                    cover_asset_id=cover.id if cover else None,
                    cover_filename=cover.filename if cover else None,
                )
            )
        return summaries

    def trash_project(self, project_id: str) -> TrashEntry:
        project = self.repository.get(project_id)
        active_jobs = [
            job
            for job in project.generation_jobs
            if job.status in {"SUBMITTING", "UNKNOWN_SUBMISSION"}
        ]
        if active_jobs:
            raise ProjectTrashConflictError(
                "该作品仍有未确认的外部生成任务，请先完成找回或对账后再移入回收站。"
            )
        manifest = self.repository.trash(project_id)
        return TrashEntry(
            id=project_id,
            title=manifest["title"],
            deleted_at=datetime.fromisoformat(manifest["deleted_at"]),
            purge_at=datetime.fromisoformat(manifest["purge_at"]),
            revision=manifest["revision"],
            run_count=manifest["run_count"],
            take_count=manifest["take_count"],
            has_external_submission=manifest["has_external_submission"],
        )

    def list_trash(self) -> list[TrashEntry]:
        return [
            TrashEntry(
                id=entry["project_id"],
                title=entry["title"],
                deleted_at=datetime.fromisoformat(entry["deleted_at"]),
                purge_at=datetime.fromisoformat(entry["purge_at"]),
                revision=entry["revision"],
                run_count=entry["run_count"],
                take_count=entry["take_count"],
                has_external_submission=entry.get("has_external_submission", False),
            )
            for entry in self.repository.list_trash()
        ]

    def restore_project(self, project_id: str) -> CreativeProject:
        try:
            return self.repository.restore(project_id)
        except FileExistsError as exc:
            raise ProjectTrashConflictError("已有同 ID 的作品，无法恢复。") from exc

    def delete_preview(self, project_id: str) -> DeletePreview:
        project = self.repository.get(project_id)
        external = sum(
            job.status in {"SUBMITTING", "UNKNOWN_SUBMISSION"}
            for job in project.generation_jobs
        )
        return DeletePreview(
            id=project.id,
            title=project.source.title,
            can_trash=external == 0,
            can_purge=external == 0,
            reason=(
                "可以移入回收站，30 天内可恢复。"
                if external == 0
                else "作品仍有未确认的外部任务，完成找回后才能删除。"
            ),
            registered_media_count=len(project.source_assets) + len(project.takes),
            external_submission_count=external,
            purge_warning=(
                "永久删除会移除作品记录及其已登记的本地素材和音频；"
                "外部平台文件与工程备份不在本次清理范围内。"
            ),
        )

    @staticmethod
    def _project_media_reference_keys(project: CreativeProject) -> set[tuple[str, str]]:
        references = {
            (
                "reference" if asset.kind == "audio" else "source",
                asset.relative_path,
            )
            for asset in project.source_assets
        }
        references.update(("audio", take.relative_path) for take in project.takes)
        for job in project.generation_jobs:
            if job.quarantine_path:
                references.add(("audio", job.quarantine_path))
            references.update(("audio", path) for path in job.quarantine_paths)
        return references

    def _media_references_outside(self, excluded_project_ids: set[str]) -> set[tuple[str, str]]:
        references: set[tuple[str, str]] = set()
        for project in self.repository.list():
            if project.id not in excluded_project_ids:
                references.update(self._project_media_reference_keys(project))
        for entry in self.repository.list_trash():
            project_id = str(entry["project_id"])
            if project_id not in excluded_project_ids:
                references.update(
                    self._project_media_reference_keys(
                        self.repository.get_trashed(project_id)
                    )
                )
        return references

    def _validate_trashed_media_for_purge(
        self,
        project: CreativeProject,
        *,
        outside_references: set[tuple[str, str]],
    ) -> None:
        for asset in project.source_assets:
            namespace = "reference" if asset.kind == "audio" else "source"
            key = (namespace, asset.relative_path)
            if key in outside_references:
                raise ProjectTrashConflictError(
                    "有本地素材仍被其他作品引用，已停止永久删除。"
                )
            audit = audit_registered_file(
                root=(
                    self.reference_audio_store.root
                    if asset.kind == "audio"
                    else self.source_store.root
                ),
                relative_path=asset.relative_path,
                expected_size_bytes=asset.size_bytes,
                expected_sha256=asset.sha256,
                verify_checksum=True,
                require_readable_audio=asset.kind == "audio",
            )
            if audit.status not in {"READY", "MISSING"}:
                raise ProjectTrashConflictError(
                    f"素材“{asset.filename}”与登记记录不一致，已停止永久删除。"
                )

        for take in project.takes:
            if ("audio", take.relative_path) in outside_references:
                raise ProjectTrashConflictError(
                    "有试听音频仍被其他作品引用，已停止永久删除。"
                )
            audit = audit_registered_file(
                root=self.audio_store.root,
                relative_path=take.relative_path,
                expected_size_bytes=take.size_bytes,
                expected_sha256=take.sha256,
                verify_checksum=True,
                require_readable_audio=True,
                forbidden_top_level="_quarantine",
            )
            if audit.status not in {"READY", "MISSING"}:
                raise ProjectTrashConflictError(
                    f"试听音频“{take.filename}”与登记记录不一致，已停止永久删除。"
                )

    def _remove_trashed_project_media(self, project: CreativeProject) -> None:
        for asset in project.source_assets:
            if asset.kind == "audio":
                self.reference_audio_store.remove(asset.relative_path)
            else:
                self.source_store.remove(asset.relative_path)
        for take in project.takes:
            self.audio_store.remove(take.relative_path)
        quarantine_paths = {
            path
            for job in project.generation_jobs
            for path in ([job.quarantine_path] if job.quarantine_path else [])
            + list(job.quarantine_paths)
        }
        for path in quarantine_paths:
            self.audio_store.remove(path)

    def purge_project(self, project_id: str) -> DeletePreview:
        entry = self.repository.list_trash()
        manifest = next((item for item in entry if item.get("project_id") == project_id), None)
        if manifest is None:
            raise ProjectNotFoundError(project_id)
        if manifest.get("has_external_submission"):
            raise ProjectTrashConflictError("未确认的外部任务尚未完成对账，不能永久删除。")
        project = self.repository.get_trashed(project_id)
        outside_references = self._media_references_outside({project_id})
        self._validate_trashed_media_for_purge(
            project,
            outside_references=outside_references,
        )
        registered_media_count = len(project.source_assets) + len(project.takes)
        self._remove_trashed_project_media(project)
        self.repository.purge(project_id)
        return DeletePreview(
            id=project_id,
            title=manifest.get("title", "已删除作品"),
            can_trash=False,
            can_purge=False,
            reason="作品记录及已登记的本地素材、音频已永久删除。",
            registered_media_count=registered_media_count,
            external_submission_count=0,
            purge_warning="外部平台文件与工程备份不在本次清理范围内。",
        )

    def clear_trash(self) -> list[DeletePreview]:
        """Permanently remove all recoverable project records in one explicit action."""

        manifests = self.repository.list_trash()
        protected = [item.get("title", "未命名作品") for item in manifests if item.get("has_external_submission")]
        if protected:
            raise ProjectTrashConflictError(
                "以下作品仍有未确认的外部任务，不能清空回收站：" + "、".join(protected)
            )
        projects = [
            self.repository.get_trashed(str(manifest["project_id"]))
            for manifest in manifests
        ]
        excluded = {project.id for project in projects}
        outside_references = self._media_references_outside(excluded)
        for project in projects:
            self._validate_trashed_media_for_purge(
                project,
                outside_references=outside_references,
            )
        purged: list[tuple[dict, int]] = []
        for project, manifest in zip(projects, manifests, strict=True):
            registered_media_count = len(project.source_assets) + len(project.takes)
            self._remove_trashed_project_media(project)
            self.repository.purge(project.id)
            purged.append((manifest, registered_media_count))
        return [
            DeletePreview(
                id=str(manifest["project_id"]),
                title=str(manifest.get("title", "已删除作品")),
                can_trash=False,
                can_purge=False,
                reason="作品记录及已登记的本地素材、音频已永久删除。",
                registered_media_count=registered_media_count,
                external_submission_count=0,
                purge_warning="外部平台文件与工程备份不在本次清理范围内。",
            )
            for manifest, registered_media_count in purged
        ]

    def media_health(
        self,
        project_id: str | None = None,
        *,
        verify_checksum: bool = True,
    ) -> MediaHealthReport:
        projects = [self.repository.get(project_id)] if project_id else self.repository.list()
        entries: list[MediaHealthEntry] = []
        for project in projects:
            for asset in project.source_assets:
                audit = audit_registered_file(
                    root=(
                        self.reference_audio_store.root
                        if asset.kind == "audio"
                        else self.source_store.root
                    ),
                    relative_path=asset.relative_path,
                    expected_size_bytes=asset.size_bytes,
                    expected_sha256=asset.sha256,
                    verify_checksum=verify_checksum,
                    require_readable_audio=asset.kind == "audio",
                )
                entries.append(
                    MediaHealthEntry(
                        project_id=project.id,
                        asset_id=asset.id,
                        asset_type="creative_source",
                        filename=asset.filename,
                        status=audit.status,  # type: ignore[arg-type]
                        reason=audit.reason,
                        expected_size_bytes=asset.size_bytes,
                        observed_size_bytes=audit.observed_size_bytes,
                        checksum_verified=audit.checksum_verified,
                    )
                )
            for take in project.takes:
                audit = audit_registered_file(
                    root=self.audio_store.root,
                    relative_path=take.relative_path,
                    expected_size_bytes=take.size_bytes,
                    expected_sha256=take.sha256,
                    verify_checksum=verify_checksum,
                    require_readable_audio=True,
                    forbidden_top_level="_quarantine",
                )
                entries.append(
                    MediaHealthEntry(
                        project_id=project.id,
                        asset_id=take.id,
                        asset_type="take",
                        filename=take.filename,
                        status=audit.status,  # type: ignore[arg-type]
                        reason=audit.reason,
                        expected_size_bytes=take.size_bytes,
                        observed_size_bytes=audit.observed_size_bytes,
                        checksum_verified=audit.checksum_verified,
                    )
                )
        degraded_count = sum(entry.status != "READY" for entry in entries)
        report = MediaHealthReport(
            status="DEGRADED" if degraded_count else "READY",
            project_id=project_id,
            checked_at=datetime.now(timezone.utc),
            checksum_verification="FULL" if verify_checksum else "SKIPPED",
            entries=entries,
            ready_count=len(entries) - degraded_count,
            degraded_count=degraded_count,
        )
        if project_id is None:
            self._last_registered_media_audit_status = report.status
        elif report.status == "DEGRADED":
            # One bad registered file is enough to invalidate a previous
            # all-clear.  A project-local READY result cannot prove that the
            # rest of the repository is healthy, so only a global audit may
            # restore READY after degradation.
            self._last_registered_media_audit_status = "DEGRADED"
        return report

    def recover_interrupted_runs(self) -> int:
        count = 0
        # Prescan only raw status fields. Completed projects are not expanded
        # into large model graphs during every process start; each candidate is
        # still fully validated by repository.mutate before recovery.
        for project_id in self.repository.recovery_candidate_ids():

            def recover(project: CreativeProject) -> int:
                recovered = 0
                changed = False
                for index, run in enumerate(project.runs):
                    if run.status not in {"QUEUED", "RUNNING"}:
                        continue
                    interrupted_at = datetime.now(timezone.utc)
                    interrupted = run.model_copy(
                        update={
                            "status": "INTERRUPTED",
                            "current_stage": "interrupted_by_restart",
                            "completed_at": interrupted_at,
                        }
                    )
                    if interrupted.trace and interrupted.trace[-1].status == "RUNNING":
                        interrupted.trace[-1] = interrupted.trace[-1].model_copy(
                            update={
                                "status": "INTERRUPTED",
                                "output_summary": "local process restarted",
                                "completed_at": interrupted_at,
                            }
                        )
                    if interrupted.stage_attempts and interrupted.stage_attempts[-1].status in {
                        "QUEUED",
                        "SUBMITTING",
                        "RESPONSE_RECEIVED",
                        "VALIDATING",
                    }:
                        interrupted.stage_attempts[-1] = interrupted.stage_attempts[-1].model_copy(
                            update={
                                "status": "INTERRUPTED",
                                "completed_at": interrupted_at,
                                "error_code": "LOCAL_PROCESS_RESTARTED",
                                "safe_message": "Local process restarted during this stage",
                            }
                        )
                    project.runs[index] = interrupted
                    recovered += 1
                    changed = True
                for index, search_round in enumerate(project.search_rounds):
                    if search_round.status != "RUNNING":
                        continue
                    interrupted_at = datetime.now(timezone.utc)
                    executions = [
                        execution.model_copy(
                            update={
                                "status": "INTERRUPTED",
                                "successful_run_id": None,
                                "error": "Local process restarted during this role",
                                "completed_at": interrupted_at,
                            }
                        )
                        if execution.status == "RUNNING"
                        else execution
                        for execution in search_round.role_executions
                    ]
                    project.search_rounds[index] = search_round.model_copy(
                        update={
                            "status": "PARTIAL",
                            "role_executions": executions,
                            "budget_usage": self._search_budget_usage(project, search_round),
                            "updated_at": interrupted_at,
                            "completed_at": None,
                        }
                    )
                    recovered += 1
                    changed = True
                for index, job in enumerate(project.generation_jobs):
                    if job.status != "SUBMITTING":
                        continue
                    was_submitted = job.submitted_at is not None
                    project.generation_jobs[index] = job.model_copy(
                        update={
                            "status": "UNKNOWN_SUBMISSION" if was_submitted else "REJECTED",
                            "completed_at": datetime.now(timezone.utc),
                            "error": GenerationJobError(
                                code=(
                                    "INTERRUPTED_DURING_PROVIDER_SUBMISSION"
                                    if was_submitted
                                    else "INTERRUPTED_BEFORE_PROVIDER_SUBMISSION"
                                ),
                                message=(
                                    "The local process restarted after the paid submission marker "
                                    "was persisted. Provider outcome is unknown and this job will "
                                    "not be retried automatically."
                                    if was_submitted
                                    else "The local process restarted before the paid submission "
                                    "marker was persisted. No provider request was started by this execution."
                                ),
                                ambiguous_submission=was_submitted,
                            ),
                        }
                    )
                    recovered += 1
                    changed = True
                for batch in project.generation_batches:
                    if batch.status != "RUNNING":
                        continue
                    statuses = [
                        self._find_generation_job(project, job_id).status
                        for job_id in batch.job_ids
                    ]
                    if any(status == "UNKNOWN_SUBMISSION" for status in statuses):
                        batch.status = "PARTIAL"
                        batch.pause_code = None
                        batch.pause_message = None
                    elif any(
                        status == "AWAITING_AUTHORIZATION" for status in statuses
                    ):
                        batch.status = "PAUSED"
                        batch.pause_code = "LOCAL_PROCESS_RESTARTED"
                        batch.pause_message = (
                            "应用在批次执行期间重新启动；已经完成的版本会保留，"
                            "尚未提交的任务没有扣费。可以从原批次继续。"
                        )
                    elif all(status == "VERIFIED" for status in statuses):
                        batch.status = "COMPLETED"
                        batch.pause_code = None
                        batch.pause_message = None
                    elif all(
                        status
                        in {
                            "VERIFICATION_FAILED",
                            "REJECTED",
                            "RECONCILED_NO_RESULT",
                            "VALIDATION_FAILED",
                        }
                        for status in statuses
                    ):
                        batch.status = "FAILED"
                        batch.pause_code = None
                        batch.pause_message = None
                    else:
                        batch.status = "PARTIAL"
                        batch.pause_code = None
                        batch.pause_message = None
                    batch.updated_at = datetime.now(timezone.utc)
                    recovered += 1
                    changed = True
                if changed:
                    project.updated_at = datetime.now(timezone.utc)
                return recovered

            count += self.repository.mutate(project_id, recover)
        return count

    def _mark_generation_submitted(self, job: GenerationJob) -> GenerationJob:
        """Persist the last local boundary immediately before the paid HTTP call."""

        submitted_at = datetime.now(timezone.utc)

        def mark(latest: CreativeProject) -> GenerationJob:
            current = self._find_generation_job(latest, job.id)
            if current.status != "SUBMITTING":
                raise GenerationJobConflictError(
                    "generation job left SUBMITTING before provider submission"
                )
            if current.submitted_at is not None:
                raise GenerationJobConflictError(
                    "generation job already has a provider submission marker"
                )
            marked = current.model_copy(update={"submitted_at": submitted_at})
            self._replace_generation_job(latest, marked)
            latest.updated_at = submitted_at
            return marked

        return self.repository.mutate(job.project_id, mark)

    def _mark_sunoapi_task_id(self, job: GenerationJob, task_id: str) -> GenerationJob:
        """Persist the provider task ID before any polling or asset download.

        SunoAPI.org has already accepted the paid POST at this point.  Losing this
        identity would make safe GET-only recovery impossible, so this write is
        deliberately inside the adapter's task observer boundary.
        """

        normalized = task_id.strip()
        if not normalized or len(normalized) > 240:
            raise GenerationJobConflictError("SunoAPI.org returned an invalid task ID")
        observed_at = datetime.now(timezone.utc)

        def mark(latest: CreativeProject) -> GenerationJob:
            current = self._find_generation_job(latest, job.id)
            if current.status != "SUBMITTING":
                raise GenerationJobConflictError(
                    "generation job left SUBMITTING before the SunoAPI.org task ID could be recorded"
                )
            if current.provider_song_id not in {None, normalized}:
                raise GenerationJobConflictError(
                    "generation job is already bound to another provider task"
                )
            observed = current.model_copy(
                update={
                    "provider_song_id": normalized,
                    "provider_callback_delivery_status": "CALLBACK_DELIVERY_NOT_USED",
                }
            )
            self._replace_generation_job(latest, observed)
            latest.updated_at = observed_at
            return observed

        return self.repository.mutate(job.project_id, mark)

    def _mark_mureka_task_id(self, job: GenerationJob, task_id: str) -> GenerationJob:
        """Persist a paid Mureka task identity before query or asset download."""

        normalized = task_id.strip()
        if not normalized or len(normalized) > 240:
            raise GenerationJobConflictError("Mureka returned an invalid task ID")
        observed_at = datetime.now(timezone.utc)

        def mark(latest: CreativeProject) -> GenerationJob:
            current = self._find_generation_job(latest, job.id)
            if current.status != "SUBMITTING":
                raise GenerationJobConflictError(
                    "generation job left SUBMITTING before the Mureka task ID could be recorded"
                )
            if current.provider_song_id not in {None, normalized}:
                raise GenerationJobConflictError(
                    "generation job is already bound to another provider task"
                )
            observed = current.model_copy(update={"provider_song_id": normalized})
            self._replace_generation_job(latest, observed)
            latest.updated_at = observed_at
            return observed

        return self.repository.mutate(job.project_id, mark)

    def _build_mureka_take(
        self,
        job: GenerationJob,
        choice: MurekaMusicChoiceAudio,
        *,
        take_id: str,
    ) -> GenerationTake:
        expected_codecs = (
            (choice.expected_codec,)
            if choice.expected_codec is not None
            else ("MP3", "WAV", "FLAC")
        )
        metadata = self.audio_store.store_generated_provider_audio(
            job.project_id,
            take_id,
            choice.audio_bytes,
            provider_slug="mureka-music",
            expected_codecs=expected_codecs,
            expected_sample_rate_hz=None,
            expected_duration_seconds=None,
            declared_content_type=choice.content_type,
        )
        try:
            if choice.provider_duration_ms is not None:
                physical_seconds = float(metadata["duration_seconds"])
                provider_seconds = choice.provider_duration_ms / 1000
                tolerance = max(1.5, provider_seconds * 0.05)
                if abs(physical_seconds - provider_seconds) > tolerance:
                    raise AudioAssetError(
                        "Mureka duration metadata does not match the downloaded physical audio"
                    )
            return GenerationTake(
                id=take_id,
                project_id=job.project_id,
                run_id=job.run_id,
                provider="Mureka",
                provider_job_id=choice.output_id,
                provider_reported_duration_ms=choice.provider_duration_ms,
                origin="generated_api",
                generation_job_id=job.id,
                adapter="mureka_music",
                model_id=job.model_id,
                output_format=job.output_format,
                request_sha256=job.request_sha256,
                imported_at=datetime.now(timezone.utc),
                **metadata,
            )
        except Exception:
            try:
                self.audio_store.remove(str(metadata["relative_path"]))
            except OSError:
                pass
            raise

    def _preserve_mureka_choices(
        self,
        job: GenerationJob,
        *,
        task_id: str | None,
        choices: tuple[MurekaMusicChoiceAudio, ...],
    ) -> _MurekaPreservation:
        """Validate and retain each paid output without requiring the pair to finish."""

        project = self.repository.get(job.project_id)
        current = self._find_generation_job(project, job.id)
        existing_by_output = {
            take.provider_job_id: take
            for take in project.takes
            if take.generation_job_id == job.id
            and take.adapter == "mureka_music"
            and take.provider_job_id
        }
        staged: list[tuple[GenerationTake, MurekaMusicChoiceAudio]] = []
        quarantines = list(current.quarantine_paths)
        if current.quarantine_path and current.quarantine_path not in quarantines:
            quarantines.append(current.quarantine_path)
        observed_output_ids = list(current.provider_output_ids)
        seen_batch_outputs: dict[str, tuple[int, str]] = {}
        seen_batch_indexes: dict[int, str] = {}

        for choice in sorted(choices[:3], key=lambda item: item.index):
            if choice.output_id not in observed_output_ids:
                observed_output_ids.append(choice.output_id)
            incoming_sha = hashlib.sha256(choice.audio_bytes).hexdigest()
            duplicate = seen_batch_outputs.get(choice.output_id)
            index_owner = seen_batch_indexes.get(choice.index)
            if duplicate is not None or (
                index_owner is not None and index_owner != choice.output_id
            ):
                # Exact repeats are idempotent. Conflicting bytes/indices are
                # isolated, and never become a second Take for one provider ID.
                if duplicate != (choice.index, incoming_sha):
                    quarantine = self._quarantine_mureka_bytes(job, choice.audio_bytes)
                    if quarantine and quarantine not in quarantines:
                        quarantines.append(quarantine)
                continue
            seen_batch_outputs[choice.output_id] = (choice.index, incoming_sha)
            seen_batch_indexes[choice.index] = choice.output_id
            existing = existing_by_output.get(choice.output_id)
            try:
                if existing is not None:
                    if incoming_sha != existing.sha256:
                        raise AudioAssetError(
                            "Mureka changed bytes for an already-bound output identity"
                        )
                    audit = audit_registered_file(
                        root=self.audio_store.root,
                        relative_path=existing.relative_path,
                        expected_size_bytes=existing.size_bytes,
                        expected_sha256=existing.sha256,
                        verify_checksum=True,
                        require_readable_audio=True,
                        forbidden_top_level="_quarantine",
                    )
                    if audit.status == "READY":
                        continue
                    staged.append(
                        (
                            self._build_mureka_take(
                                job,
                                choice,
                                take_id=existing.id,
                            ),
                            choice,
                        )
                    )
                    continue
                staged.append(
                    (
                        self._build_mureka_take(job, choice, take_id=str(uuid4())),
                        choice,
                    )
                )
            except (AudioAssetError, OSError, ValidationError):
                quarantine = self._quarantine_mureka_bytes(job, choice.audio_bytes)
                if quarantine and quarantine not in quarantines:
                    quarantines.append(quarantine)

        now = datetime.now(timezone.utc)

        def attach_partial(latest: CreativeProject) -> _MurekaPreservation:
            latest_job = self._find_generation_job(latest, job.id)
            if latest_job.status not in {"SUBMITTING", "UNKNOWN_SUBMISSION"}:
                raise GenerationJobConflictError(
                    "Mureka outputs cannot be attached after the Job was finalized"
                )
            if task_id and latest_job.provider_song_id not in {None, task_id}:
                raise GenerationJobConflictError(
                    "Mureka recovery returned another provider task"
                )
            for take, _choice in staged:
                for index, candidate in enumerate(latest.takes):
                    if candidate.id == take.id:
                        latest.takes[index] = take
                        break
                else:
                    latest.takes.append(take)
            take_ids = list(latest_job.take_ids)
            for take in latest.takes:
                if (
                    take.generation_job_id == job.id
                    and take.adapter == "mureka_music"
                    and take.id not in take_ids
                ):
                    take_ids.append(take.id)
            output_ids = list(latest_job.provider_output_ids)
            for output_id in observed_output_ids:
                if output_id not in output_ids:
                    output_ids.append(output_id)
            merged_quarantines = list(latest_job.quarantine_paths)
            for path in quarantines:
                if path not in merged_quarantines:
                    merged_quarantines.append(path)
            take_ids = take_ids[:3]
            output_ids = output_ids[:3]
            merged_quarantines = merged_quarantines[:3]
            updated = latest_job.model_copy(
                update={
                    "provider_song_id": task_id or latest_job.provider_song_id,
                    "provider_output_ids": output_ids,
                    "take_id": take_ids[0] if take_ids else None,
                    "take_ids": take_ids,
                    "quarantine_path": (
                        merged_quarantines[0] if merged_quarantines else None
                    ),
                    "quarantine_paths": merged_quarantines,
                }
            )
            self._replace_generation_job(latest, updated)
            latest.updated_at = now
            return _MurekaPreservation(
                take_ids=tuple(take_ids),
                provider_output_ids=tuple(output_ids),
                quarantine_paths=tuple(merged_quarantines),
            )

        try:
            return self.repository.mutate(job.project_id, attach_partial)
        except Exception:
            fallback_quarantines = list(quarantines)
            for take, choice in staged:
                quarantine = self._quarantine_mureka_bytes(job, choice.audio_bytes)
                if quarantine and quarantine not in fallback_quarantines:
                    fallback_quarantines.append(quarantine)
                try:
                    self.audio_store.remove(take.relative_path)
                except OSError:
                    pass
            return _MurekaPreservation(
                take_ids=tuple(current.take_ids),
                provider_output_ids=tuple(current.provider_output_ids),
                quarantine_paths=tuple(fallback_quarantines[:3]),
            )

    def _quarantine_mureka_bytes(
        self,
        job: GenerationJob,
        content: bytes,
    ) -> str | None:
        try:
            return self.audio_store.quarantine(
                job.project_id,
                f"{job.id}-{uuid4().hex}",
                content,
            )
        except OSError:
            return None

    def _attach_mureka_generation_result(
        self,
        job: GenerationJob,
        result: MurekaMusicAudioResult,
    ) -> GenerationJob:
        """Verify Mureka v3 only after both paid choices are physical Takes."""

        ordered_choices = tuple(sorted(result.choices, key=lambda item: item.index))
        if (
            len(ordered_choices) != MUREKA_PAID_OUTPUTS_PER_TASK
            or len({choice.output_id for choice in ordered_choices})
            != MUREKA_PAID_OUTPUTS_PER_TASK
        ):
            preserved = self._preserve_mureka_choices(
                job,
                task_id=result.task_id,
                choices=ordered_choices,
            )
            return self._finish_generation_job(
                job,
                status="UNKNOWN_SUBMISSION",
                code="PAID_OUTPUT_SET_INVALID",
                message="Mureka did not return the two distinct outputs authorized by the frozen request",
                ambiguous=True,
                provider_song_id=result.task_id,
                provider_completion_status=result.provider_status,
                take_ids=preserved.take_ids,
                provider_output_ids=preserved.provider_output_ids,
                quarantine_paths=preserved.quarantine_paths,
            )
        current = self.get_generation_job(job.id)
        if current.provider_song_id not in {None, result.task_id}:
            preserved = self._preserve_mureka_choices(
                job,
                task_id=result.task_id,
                choices=ordered_choices,
            )
            return self._finish_generation_job(
                job,
                status="UNKNOWN_SUBMISSION",
                code="TASK_ID_MISMATCH",
                message="Mureka returned a result for another provider task",
                ambiguous=True,
                take_ids=preserved.take_ids,
                provider_output_ids=preserved.provider_output_ids,
                quarantine_paths=preserved.quarantine_paths,
            )

        preserved = self._preserve_mureka_choices(
            job,
            task_id=result.task_id,
            choices=ordered_choices,
        )
        project = self.repository.get(job.project_id)
        by_output = {
            take.provider_job_id: take
            for take in project.takes
            if take.generation_job_id == job.id
            and take.adapter == "mureka_music"
            and take.provider_job_id
        }
        output_ids = [choice.output_id for choice in ordered_choices]
        ordered_takes = [by_output.get(output_id) for output_id in output_ids]
        physical_ready = True
        for take in ordered_takes:
            if take is None:
                physical_ready = False
                break
            audit = audit_registered_file(
                root=self.audio_store.root,
                relative_path=take.relative_path,
                expected_size_bytes=take.size_bytes,
                expected_sha256=take.sha256,
                verify_checksum=True,
                require_readable_audio=True,
                forbidden_top_level="_quarantine",
            )
            if audit.status != "READY":
                physical_ready = False
                break
        if not physical_ready:
            return self._finish_generation_job(
                job,
                status="UNKNOWN_SUBMISSION",
                code="PAID_OUTPUT_SET_PHYSICAL_VALIDATION_INCOMPLETE",
                message=(
                    "Mureka completed the paid task, but both outputs are not physical "
                    "validated Takes; recover the original task with GET only"
                ),
                ambiguous=True,
                provider_song_id=result.task_id,
                provider_completion_status=result.provider_status,
                take_ids=preserved.take_ids,
                provider_output_ids=preserved.provider_output_ids,
                quarantine_paths=preserved.quarantine_paths,
            )

        now = datetime.now(timezone.utc)
        ordered_take_ids = [take.id for take in ordered_takes if take is not None]

        def verify_pair(latest: CreativeProject) -> GenerationJob:
            latest_job = self._find_generation_job(latest, job.id)
            if latest_job.status not in {"SUBMITTING", "UNKNOWN_SUBMISSION"}:
                raise GenerationJobConflictError(
                    "Mureka job left its recoverable state before both outputs were attached"
                )
            if latest_job.provider_song_id not in {None, result.task_id}:
                raise GenerationJobConflictError(
                    "generation job is bound to another Mureka task"
                )
            latest_take_ids = {take.id for take in latest.takes}
            if any(take_id not in latest_take_ids for take_id in ordered_take_ids):
                raise GenerationJobConflictError(
                    "one physically validated Mureka take is no longer registered"
                )
            completed = latest_job.model_copy(
                update={
                    "status": "VERIFIED",
                    "provider_song_id": result.task_id,
                    "provider_output_ids": output_ids,
                    "provider_completion_status": result.provider_status,
                    "provider_reported_duration_ms": ordered_choices[0].provider_duration_ms,
                    "take_id": ordered_take_ids[0],
                    "take_ids": ordered_take_ids,
                    "quarantine_path": None,
                    "quarantine_paths": [],
                    "completed_at": now,
                    "error": None,
                }
            )
            self._replace_generation_job(latest, completed)
            latest.generation_status = "IMPORTED"
            latest.updated_at = now
            return completed

        try:
            completed = self.repository.mutate(job.project_id, verify_pair)
        except Exception as exc:
            return self._finish_generation_job(
                job,
                status="UNKNOWN_SUBMISSION",
                code="LOCAL_PAID_OUTPUT_ATTACHMENT_FAILED",
                message=(
                    "Both Mureka files were preserved, but their final binding failed: "
                    f"{str(exc).strip() or exc.__class__.__name__}"
                ),
                ambiguous=True,
                provider_song_id=result.task_id,
                take_ids=tuple(ordered_take_ids),
                provider_output_ids=tuple(output_ids),
                quarantine_paths=preserved.quarantine_paths,
            )
        return self._best_effort_analyze_verified_takes(completed)

    async def recover_mureka_generation_job(self, job_id: str) -> GenerationJob:
        """GET-only recovery for one persisted Mureka task; never submit again."""

        job = self.get_generation_job(job_id)
        if job.adapter != "mureka_music":
            raise GenerationJobConflictError(
                "provider-result recovery is only available for Mureka jobs"
            )
        if job.status != "UNKNOWN_SUBMISSION":
            raise GenerationJobConflictError(
                "only an unresolved Mureka task can use provider-result recovery"
            )
        if not job.provider_song_id:
            raise GenerationJobConflictError(
                "this unresolved Mureka task has no provider task ID for safe recovery"
            )
        expected_output_count = (
            MUREKA_PAID_OUTPUTS_PER_TASK
            if job.compiler_version in EXECUTABLE_MUREKA_COMPILER_VERSIONS
            else job.request_payload.get("n")
            if isinstance(job.request_payload.get("n"), int)
            else None
        )
        try:
            result = await self.mureka_music_adapter.recover_task(
                job.provider_song_id,
                vocal_request=bool(job.request_payload.get("lyrics")),
                expected_output_count=expected_output_count,
                preferred_output_format=job.output_format,
            )
        except MurekaMusicRecoveryRequiredError as exc:
            preserved = self._preserve_mureka_choices(
                job,
                task_id=exc.trace_id or job.provider_song_id,
                choices=exc.partial_choices,
            )
            return self._finish_generation_job(
                job,
                status="UNKNOWN_SUBMISSION",
                code=exc.code,
                message=str(exc),
                ambiguous=True,
                provider_song_id=exc.trace_id or job.provider_song_id,
                take_ids=preserved.take_ids,
                provider_output_ids=preserved.provider_output_ids,
                quarantine_paths=preserved.quarantine_paths,
            )
        except (MurekaMusicAmbiguousSubmissionError, MurekaMusicInvalidResponseError) as exc:
            return self._finish_generation_job(
                job,
                status="UNKNOWN_SUBMISSION",
                code=exc.code,
                message=str(exc),
                ambiguous=True,
                provider_song_id=exc.trace_id or job.provider_song_id,
            )
        except MurekaMusicRejectedError as exc:
            return self._finish_generation_job(
                job,
                status="REJECTED",
                code=exc.code,
                message=str(exc),
                provider_song_id=exc.trace_id or job.provider_song_id,
            )
        return self._attach_mureka_generation_result(job, result)

    def _build_sunoapi_take(
        self,
        job: GenerationJob,
        track: SunoApiTrackAudio,
        *,
        take_id: str,
    ) -> GenerationTake:
        metadata = self.audio_store.store_generated_provider_mp3(
            job.project_id,
            take_id,
            track.audio_bytes,
            provider_slug="sunoapi-org",
            expected_sample_rate_hz=None,
            expected_duration_seconds=None,
            declared_content_type=track.content_type,
        )
        if track.provider_duration_ms is not None:
            physical_duration_seconds = float(metadata["duration_seconds"])
            provider_duration_seconds = track.provider_duration_ms / 1000
            duration_tolerance = max(1.5, provider_duration_seconds * 0.05)
            if abs(physical_duration_seconds - provider_duration_seconds) > duration_tolerance:
                self.audio_store.remove(str(metadata["relative_path"]))
                raise AudioAssetError(
                    "SunoAPI.org duration metadata does not match the downloaded physical MP3"
                )
        return GenerationTake(
            id=take_id,
            project_id=job.project_id,
            run_id=job.run_id,
            provider="SunoAPI.org (third-party)",
            provider_job_id=track.song_id,
            provider_reported_duration_ms=track.provider_duration_ms,
            origin="generated_api",
            generation_job_id=job.id,
            adapter="sunoapi_org",
            model_id=job.model_id,
            output_format=job.output_format,
            request_sha256=job.request_sha256,
            imported_at=datetime.now(timezone.utc),
            **metadata,
        )

    def _preserve_sunoapi_tracks(
        self,
        job: GenerationJob,
        *,
        task_id: str | None,
        tracks: tuple[SunoApiTrackAudio, ...],
    ) -> _SunoApiPreservation:
        """Physically validate and bind every recovered paid output independently."""

        project = self.repository.get(job.project_id)
        current = self._find_generation_job(project, job.id)
        existing_by_output = {
            take.provider_job_id: take
            for take in project.takes
            if take.generation_job_id == job.id
            and take.adapter == "sunoapi_org"
            and take.provider_job_id
        }
        staged: list[tuple[GenerationTake, SunoApiTrackAudio]] = []
        quarantines = list(current.quarantine_paths)
        if current.quarantine_path:
            quarantines.append(current.quarantine_path)
        observed_output_ids = list(current.provider_output_ids)

        for track in tracks[:2]:
            if track.song_id not in observed_output_ids:
                observed_output_ids.append(track.song_id)
            existing = existing_by_output.get(track.song_id)
            incoming_sha = hashlib.sha256(track.audio_bytes).hexdigest()
            try:
                if existing is not None:
                    if incoming_sha != existing.sha256:
                        raise AudioAssetError(
                            "SunoAPI.org changed bytes for an already-bound output identity"
                        )
                    audit = audit_registered_file(
                        root=self.audio_store.root,
                        relative_path=existing.relative_path,
                        expected_size_bytes=existing.size_bytes,
                        expected_sha256=existing.sha256,
                        verify_checksum=True,
                        require_readable_audio=True,
                        forbidden_top_level="_quarantine",
                    )
                    if audit.status == "READY":
                        continue
                    # The provider bytes still match the recorded identity, so a
                    # missing/corrupt local copy can be restored without another POST.
                    staged.append(
                        (
                            self._build_sunoapi_take(
                                job,
                                track,
                                take_id=existing.id,
                            ),
                            track,
                        )
                    )
                    continue
                staged.append(
                    (
                        self._build_sunoapi_take(job, track, take_id=str(uuid4())),
                        track,
                    )
                )
            except (AudioAssetError, OSError, ValidationError):
                quarantine = self._quarantine_sunoapi_bytes(job, track.audio_bytes)
                if quarantine and quarantine not in quarantines:
                    quarantines.append(quarantine)

        now = datetime.now(timezone.utc)

        def attach_partial(latest: CreativeProject) -> _SunoApiPreservation:
            latest_job = self._find_generation_job(latest, job.id)
            if latest_job.status not in {"SUBMITTING", "UNKNOWN_SUBMISSION"}:
                raise GenerationJobConflictError(
                    "SunoAPI.org outputs cannot be attached after the Job was finalized"
                )
            if task_id and latest_job.provider_song_id not in {None, task_id}:
                raise GenerationJobConflictError(
                    "SunoAPI.org recovery returned another provider task"
                )
            for take, _track in staged:
                for index, candidate in enumerate(latest.takes):
                    if candidate.id == take.id:
                        latest.takes[index] = take
                        break
                else:
                    latest.takes.append(take)
            take_ids = list(latest_job.take_ids)
            for take in latest.takes:
                if (
                    take.generation_job_id == job.id
                    and take.adapter == "sunoapi_org"
                    and take.id not in take_ids
                ):
                    take_ids.append(take.id)
            output_ids = list(latest_job.provider_output_ids)
            for output_id in observed_output_ids:
                if output_id not in output_ids:
                    output_ids.append(output_id)
            merged_quarantines = list(latest_job.quarantine_paths)
            for path in quarantines:
                if path not in merged_quarantines:
                    merged_quarantines.append(path)
            take_ids = take_ids[:2]
            output_ids = output_ids[:2]
            merged_quarantines = merged_quarantines[:2]
            updated = latest_job.model_copy(
                update={
                    "provider_song_id": task_id or latest_job.provider_song_id,
                    "provider_output_ids": output_ids,
                    "take_id": take_ids[0] if take_ids else None,
                    "take_ids": take_ids,
                    "quarantine_path": (
                        merged_quarantines[0] if merged_quarantines else None
                    ),
                    "quarantine_paths": merged_quarantines,
                }
            )
            self._replace_generation_job(latest, updated)
            latest.updated_at = now
            return _SunoApiPreservation(
                take_ids=tuple(take_ids),
                provider_output_ids=tuple(output_ids),
                quarantine_paths=tuple(merged_quarantines),
            )

        try:
            return self.repository.mutate(job.project_id, attach_partial)
        except Exception:
            # Never discard provider bytes when the local metadata transaction
            # fails.  Move staged copies to the isolated namespace before
            # letting the Job remain recoverable.
            fallback_quarantines = list(quarantines)
            for take, track in staged:
                quarantine = self._quarantine_sunoapi_bytes(job, track.audio_bytes)
                if quarantine and quarantine not in fallback_quarantines:
                    fallback_quarantines.append(quarantine)
                try:
                    self.audio_store.remove(take.relative_path)
                except OSError:
                    pass
            return _SunoApiPreservation(
                take_ids=tuple(current.take_ids),
                provider_output_ids=tuple(current.provider_output_ids),
                quarantine_paths=tuple(fallback_quarantines[:2]),
            )

    def _quarantine_sunoapi_bytes(
        self,
        job: GenerationJob,
        content: bytes,
    ) -> str | None:
        try:
            return self.audio_store.quarantine(
                job.project_id,
                f"{job.id}-{uuid4().hex}",
                content,
            )
        except OSError:
            # The provider task ID remains the recovery anchor even if the
            # local disk is temporarily unable to retain the bytes.
            return None

    def _attach_sunoapi_generation_result(
        self,
        job: GenerationJob,
        result: SunoApiGenerationResult,
    ) -> GenerationJob:
        """Promote a SunoAPI.org task only when both paid files are physical takes."""

        if len(result.tracks) != 2 or result.tracks[0].song_id == result.tracks[1].song_id:
            return self._finish_generation_job(
                job,
                status="UNKNOWN_SUBMISSION",
                code="PAID_OUTPUT_PAIR_INVALID",
                message="SunoAPI.org did not return two distinct paid outputs",
                ambiguous=True,
                provider_song_id=result.task_id,
            )
        current = self.get_generation_job(job.id)
        if current.provider_song_id not in {None, result.task_id}:
            preserved = self._preserve_sunoapi_tracks(
                job,
                task_id=result.task_id,
                tracks=result.tracks,
            )
            return self._finish_generation_job(
                job,
                status="UNKNOWN_SUBMISSION",
                code="TASK_ID_MISMATCH",
                message="SunoAPI.org returned a result for another provider task",
                ambiguous=True,
                take_ids=preserved.take_ids,
                provider_output_ids=preserved.provider_output_ids,
                quarantine_paths=preserved.quarantine_paths,
            )

        preserved = self._preserve_sunoapi_tracks(
            job,
            task_id=result.task_id,
            tracks=result.tracks,
        )
        project = self.repository.get(job.project_id)
        by_output = {
            take.provider_job_id: take
            for take in project.takes
            if take.generation_job_id == job.id
            and take.adapter == "sunoapi_org"
            and take.provider_job_id
        }
        output_ids = [track.song_id for track in result.tracks]
        ordered_takes = [by_output.get(output_id) for output_id in output_ids]
        if any(take is None for take in ordered_takes):
            return self._finish_generation_job(
                job,
                status="UNKNOWN_SUBMISSION",
                code="PAID_OUTPUT_PAIR_PHYSICAL_VALIDATION_INCOMPLETE",
                message=(
                    "SunoAPI.org completed the paid task, but both outputs were not "
                    "physically validated; use the original-task recovery action"
                ),
                ambiguous=True,
                provider_song_id=result.task_id,
                take_ids=preserved.take_ids,
                provider_output_ids=preserved.provider_output_ids,
                quarantine_paths=preserved.quarantine_paths,
            )

        now = datetime.now(timezone.utc)
        ordered_take_ids = [take.id for take in ordered_takes if take is not None]

        def verify_pair(latest: CreativeProject) -> GenerationJob:
            latest_job = self._find_generation_job(latest, job.id)
            if latest_job.status not in {"SUBMITTING", "UNKNOWN_SUBMISSION"}:
                raise GenerationJobConflictError(
                    "generation job left its recoverable state before both outputs were attached"
                )
            if latest_job.provider_song_id not in {None, result.task_id}:
                raise GenerationJobConflictError(
                    "generation job is bound to another provider task"
                )
            latest_take_ids = {take.id for take in latest.takes}
            if any(take_id not in latest_take_ids for take_id in ordered_take_ids):
                raise GenerationJobConflictError(
                    "one physically validated SunoAPI.org take is no longer registered"
                )
            completed = latest_job.model_copy(
                update={
                    "status": "VERIFIED",
                    "provider_song_id": result.task_id,
                    "provider_output_ids": output_ids,
                    "provider_completion_status": result.provider_status,
                    "provider_callback_delivery_status": (
                        "CALLBACK_DELIVERY_DEGRADED"
                        if result.provider_status == "CALLBACK_EXCEPTION"
                        else "CALLBACK_DELIVERY_NOT_USED"
                    ),
                    "provider_reported_duration_ms": result.tracks[0].provider_duration_ms,
                    "take_id": ordered_take_ids[0],
                    "take_ids": ordered_take_ids,
                    "completed_at": now,
                    "error": None,
                }
            )
            self._replace_generation_job(latest, completed)
            latest.generation_status = "IMPORTED"
            latest.updated_at = now
            return completed

        try:
            completed = self.repository.mutate(job.project_id, verify_pair)
        except Exception as exc:
            return self._finish_generation_job(
                job,
                status="UNKNOWN_SUBMISSION",
                code="LOCAL_PAIR_ATTACHMENT_FAILED",
                message=(
                    "Both SunoAPI.org files were preserved, but their final local "
                    f"binding failed: {str(exc).strip() or exc.__class__.__name__}"
                ),
                ambiguous=True,
                provider_song_id=result.task_id,
                take_ids=tuple(ordered_take_ids),
                provider_output_ids=tuple(output_ids),
                quarantine_paths=preserved.quarantine_paths,
            )
        return self._best_effort_analyze_verified_takes(completed)

    @staticmethod
    def _sunoapi_unavailable_lyrics_report(
        job: GenerationJob,
        take: GenerationTake,
        *,
        provider_prompt: str | None,
        issue: str,
    ) -> SunoLyricsFidelityReport:
        """Describe a missing read-only check without weakening the audio result."""

        prompt = job.request_payload.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip() or job.lyrics_sha256 is None:
            raise GenerationJobConflictError(
                "Suno lyric verification requires the frozen submitted lyrics"
            )
        requested = compare_suno_lyrics(prompt, ())
        provider_prompt_sha256 = (
            hashlib.sha256(provider_prompt.encode("utf-8")).hexdigest()
            if isinstance(provider_prompt, str)
            else None
        )
        provider_prompt_matches = (
            provider_prompt_sha256 == job.lyrics_sha256
            if provider_prompt_sha256 is not None
            else None
        )
        return SunoLyricsFidelityReport(
            status="UNAVAILABLE",
            provider_task_id=job.provider_song_id or "unavailable",
            provider_audio_id=take.provider_job_id or "unavailable",
            requested_lyrics_sha256=job.lyrics_sha256,
            provider_prompt_sha256=provider_prompt_sha256,
            provider_prompt_matches_request=provider_prompt_matches,
            requested_line_count=requested.requested_lines,
            actual_segment_count=0,
            ordered_match_count=0,
            ordered_coverage_ratio=0,
            missing_occurrence_count=0,
            extra_occurrence_count=0,
            reordered_occurrence_count=0,
            issues=[issue],
            checked_at=datetime.now(timezone.utc),
            evidence_boundary=(
                "The existing paid audio file remains physically verified, but its "
                "provider timestamped-lyrics evidence was unavailable. No music was "
                "submitted and no generation charge was requested by this check."
            ),
        )

    @staticmethod
    def _sunoapi_lyrics_report(
        job: GenerationJob,
        take: GenerationTake,
        evidence: SunoApiTimestampedLyrics,
        *,
        provider_prompt: str | None,
    ) -> SunoLyricsFidelityReport:
        prompt = job.request_payload.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip() or job.lyrics_sha256 is None:
            raise GenerationJobConflictError(
                "Suno lyric verification requires the frozen submitted lyrics"
            )
        if evidence.task_id != job.provider_song_id:
            raise GenerationJobConflictError(
                "Suno timestamped lyrics belong to another provider task"
            )
        if evidence.audio_id != take.provider_job_id:
            raise GenerationJobConflictError(
                "Suno timestamped lyrics belong to another audio output"
            )

        comparison = compare_suno_lyrics(
            prompt,
            tuple(segment.text for segment in evidence.segments),
        )
        provider_prompt_sha256 = (
            hashlib.sha256(provider_prompt.encode("utf-8")).hexdigest()
            if isinstance(provider_prompt, str)
            else None
        )
        provider_prompt_matches = (
            provider_prompt_sha256 == job.lyrics_sha256
            if provider_prompt_sha256 is not None
            else None
        )
        complete_alignment = all(
            segment.alignment_succeeded for segment in evidence.segments
        )
        if provider_prompt_matches is False or (
            comparison.status == "DEVIATED" and complete_alignment
        ):
            status = "DEVIATED"
        elif (
            comparison.status == "MATCHED"
            and provider_prompt_matches is True
            and complete_alignment
        ):
            status = "MATCHED"
        else:
            status = "UNAVAILABLE"

        issues = list(comparison.issues)
        if provider_prompt_matches is False:
            issues.insert(0, "provider_prompt_mismatch")
        elif provider_prompt_matches is None:
            issues.insert(0, "provider_prompt_unavailable")
        if not complete_alignment:
            issues.append("provider_alignment_partial")
        if status == "UNAVAILABLE" and not issues:
            issues.append("lyrics_evidence_unavailable")

        return SunoLyricsFidelityReport(
            status=status,
            provider_task_id=evidence.task_id,
            provider_audio_id=evidence.audio_id,
            requested_lyrics_sha256=job.lyrics_sha256,
            provider_prompt_sha256=provider_prompt_sha256,
            provider_prompt_matches_request=provider_prompt_matches,
            requested_line_count=comparison.requested_lines,
            actual_segment_count=len(evidence.segments),
            ordered_match_count=comparison.ordered_match_count,
            ordered_coverage_ratio=comparison.coverage,
            missing_occurrence_count=comparison.missing_count,
            extra_occurrence_count=comparison.extra_count,
            reordered_occurrence_count=comparison.reordered_count,
            actual_segments=[
                SunoTimestampedLyricSegment(
                    text=segment.text,
                    start_seconds=segment.start_seconds,
                    end_seconds=segment.end_seconds,
                    alignment_succeeded=segment.alignment_succeeded,
                )
                for segment in evidence.segments
            ],
            provider_alignment_value=evidence.provider_alignment_value,
            provider_response_sha256=evidence.response_sha256,
            issues=list(dict.fromkeys(issues))[:16],
            checked_at=evidence.received_at,
            evidence_boundary=(
                "This compares frozen submitted lyrics with provider-returned "
                "timestamped sung-text order and occurrence counts. It does not "
                "prove pronunciation, pitch, emotion, voice identity, musical "
                "quality, or creator acceptance."
            ),
        )

    def _persist_sunoapi_lyrics_report(
        self,
        job: GenerationJob,
        take_id: str,
        report: SunoLyricsFidelityReport,
    ) -> GenerationTake:
        def persist(project: CreativeProject) -> GenerationTake:
            latest_job = self._find_generation_job(project, job.id)
            if (
                latest_job.status != "VERIFIED"
                or latest_job.provider_song_id != job.provider_song_id
                or latest_job.lyrics_sha256 != job.lyrics_sha256
                or take_id not in latest_job.take_ids
            ):
                raise GenerationJobConflictError(
                    "Suno lyric verification inputs changed before evidence was saved"
                )
            for index, take in enumerate(project.takes):
                if take.id != take_id:
                    continue
                if (
                    take.generation_job_id != latest_job.id
                    or take.provider_job_id != report.provider_audio_id
                ):
                    raise GenerationJobConflictError(
                        "Suno lyric evidence no longer matches the selected Take"
                    )
                replacement = take.model_copy(update={"lyrics_fidelity": report})
                project.takes[index] = replacement
                project.updated_at = datetime.now(timezone.utc)
                return replacement
            raise TakeNotFoundError(take_id)

        return self.repository.mutate(job.project_id, persist)

    async def verify_sunoapi_job_lyrics(
        self,
        job_id: str,
        *,
        provider_prompts: dict[str, str | None] | None = None,
    ) -> list[GenerationTake]:
        """Verify both existing Suno outputs without submitting or regenerating music."""

        job = self.get_generation_job(job_id)
        if job.adapter != "sunoapi_org" or job.status != "VERIFIED":
            raise GenerationJobConflictError(
                "lyric verification requires a physically verified SunoAPI.org job"
            )
        if job.vocal_status != "required":
            raise GenerationJobConflictError(
                "instrumental SunoAPI.org jobs do not have sung lyrics to verify"
            )
        if (
            not job.provider_song_id
            or not job.lyrics_sha256
            or len(job.take_ids) != 2
        ):
            raise GenerationJobConflictError(
                "the SunoAPI.org job is missing its task, lyrics, or two-output binding"
            )

        adapter_get_lyrics = getattr(self.sunoapi_adapter, "get_timestamped_lyrics", None)
        if not callable(adapter_get_lyrics):
            raise GenerationJobConflictError(
                "this SunoAPI.org adapter cannot retrieve timestamped lyric evidence"
            )

        prompts = dict(provider_prompts or {})
        if provider_prompts is None:
            adapter_get_tracks = getattr(self.sunoapi_adapter, "get_recorded_tracks", None)
            if callable(adapter_get_tracks):
                try:
                    recorded = await adapter_get_tracks(job.provider_song_id)
                    prompts.update(
                        {track.song_id: track.provider_prompt for track in recorded}
                    )
                except Exception as exc:
                    logger.warning(
                        "Suno recorded-prompt evidence unavailable "
                        "project_id=%s job_id=%s error_type=%s",
                        job.project_id,
                        job.id,
                        exc.__class__.__name__,
                    )

        project = self.repository.get(job.project_id)
        takes_by_id = {take.id: take for take in project.takes}
        updated: list[GenerationTake] = []
        for take_id in job.take_ids:
            take = takes_by_id.get(take_id)
            if (
                take is None
                or take.generation_job_id != job.id
                or not take.provider_job_id
            ):
                raise GenerationJobConflictError(
                    "a SunoAPI.org paid output is missing its bound local Take"
                )
            provider_prompt = prompts.get(take.provider_job_id)
            try:
                evidence = await adapter_get_lyrics(
                    job.provider_song_id,
                    take.provider_job_id,
                )
                report = self._sunoapi_lyrics_report(
                    job,
                    take,
                    evidence,
                    provider_prompt=provider_prompt,
                )
            except (SunoApiLyricsEvidenceError, LyricsFidelityInputError) as exc:
                report = self._sunoapi_unavailable_lyrics_report(
                    job,
                    take,
                    provider_prompt=provider_prompt,
                    issue=getattr(exc, "code", "lyrics_evidence_unavailable").lower(),
                )
            updated.append(
                self._persist_sunoapi_lyrics_report(job, take.id, report)
            )
        return updated

    async def _best_effort_verify_sunoapi_lyrics(
        self,
        job: GenerationJob,
        *,
        provider_prompts: dict[str, str | None] | None = None,
    ) -> GenerationJob:
        if job.adapter != "sunoapi_org" or job.status != "VERIFIED":
            return job
        if job.vocal_status != "required":
            return job
        if not callable(getattr(self.sunoapi_adapter, "get_timestamped_lyrics", None)):
            return job
        try:
            await self.verify_sunoapi_job_lyrics(
                job.id,
                provider_prompts=provider_prompts,
            )
        except Exception as exc:
            logger.warning(
                "best-effort Suno lyrics verification failed "
                "project_id=%s job_id=%s error_type=%s",
                job.project_id,
                job.id,
                exc.__class__.__name__,
            )
        try:
            return self.get_generation_job(job.id)
        except Exception:
            return job

    async def recover_sunoapi_generation_job(self, job_id: str) -> GenerationJob:
        """GET-only recovery for one persisted SunoAPI.org task; never resubmit."""

        job = self.get_generation_job(job_id)
        if job.adapter != "sunoapi_org":
            raise GenerationJobConflictError(
                "provider-result recovery is only available for SunoAPI.org jobs"
            )
        if job.status != "UNKNOWN_SUBMISSION":
            raise GenerationJobConflictError(
                "only an unresolved SunoAPI.org task can use provider-result recovery"
            )
        if not job.provider_song_id:
            raise GenerationJobConflictError(
                "this unresolved task has no provider task ID for safe recovery"
            )
        try:
            result = await self.sunoapi_adapter.recover_task(job.provider_song_id)
        except SunoApiRecoveryRequiredError as exc:
            preserved = self._preserve_sunoapi_tracks(
                job,
                task_id=exc.trace_id or job.provider_song_id,
                tracks=exc.partial_tracks,
            )
            return self._finish_generation_job(
                job,
                status="UNKNOWN_SUBMISSION",
                code=exc.code,
                message=str(exc),
                ambiguous=True,
                provider_song_id=exc.trace_id or job.provider_song_id,
                take_ids=preserved.take_ids,
                provider_output_ids=preserved.provider_output_ids,
                quarantine_paths=preserved.quarantine_paths,
            )
        except SunoApiAmbiguousSubmissionError as exc:
            return self._finish_generation_job(
                job,
                status="UNKNOWN_SUBMISSION",
                code=exc.code,
                message=str(exc),
                ambiguous=True,
                provider_song_id=exc.trace_id or job.provider_song_id,
            )
        except SunoApiRejectedError as exc:
            return self._finish_generation_job(
                job,
                status="REJECTED",
                code=exc.code,
                message=str(exc),
                provider_song_id=exc.trace_id or job.provider_song_id,
                provider_completion_status=getattr(exc, "provider_status", None),
            )
        except SunoApiInvalidResponseError as exc:
            return self._finish_generation_job(
                job,
                status="VALIDATION_FAILED",
                code=exc.code,
                message=str(exc),
                provider_song_id=exc.trace_id or job.provider_song_id,
            )
        completed = self._attach_sunoapi_generation_result(job, result)
        return await self._best_effort_verify_sunoapi_lyrics(
            completed,
            provider_prompts={
                track.song_id: track.provider_prompt for track in result.tracks
            },
        )

    def _finish_generation_job(
        self,
        job: GenerationJob,
        *,
        status: str,
        code: str,
        message: str,
        ambiguous: bool = False,
        provider_song_id: str | None = None,
        provider_completion_status: str | None = None,
        provider_reported_duration_ms: int | None = None,
        quarantine_path: str | None = None,
        take_ids: tuple[str, ...] | list[str] | None = None,
        provider_output_ids: tuple[str, ...] | list[str] | None = None,
        quarantine_paths: tuple[str, ...] | list[str] | None = None,
    ) -> GenerationJob:
        now = datetime.now(timezone.utc)

        def finish(latest: CreativeProject) -> GenerationJob:
            current = self._find_generation_job(latest, job.id)
            if current.status not in {"SUBMITTING", "UNKNOWN_SUBMISSION"}:
                return current
            merged_take_ids = list(current.take_ids)
            for take_id in take_ids or ():
                if take_id not in merged_take_ids:
                    merged_take_ids.append(take_id)
            merged_output_ids = list(current.provider_output_ids)
            for output_id in provider_output_ids or ():
                if output_id not in merged_output_ids:
                    merged_output_ids.append(output_id)
            merged_quarantines = list(current.quarantine_paths)
            if current.quarantine_path and current.quarantine_path not in merged_quarantines:
                merged_quarantines.append(current.quarantine_path)
            if quarantine_path and quarantine_path not in merged_quarantines:
                merged_quarantines.append(quarantine_path)
            for path in quarantine_paths or ():
                if path not in merged_quarantines:
                    merged_quarantines.append(path)
            merged_take_ids = merged_take_ids[:3]
            merged_output_ids = merged_output_ids[:3]
            merged_quarantines = merged_quarantines[:3]
            finished = current.model_copy(
                update={
                    "status": status,
                    "provider_song_id": (
                        provider_song_id
                        if provider_song_id is not None
                        else current.provider_song_id
                    ),
                    "provider_output_ids": merged_output_ids,
                    "provider_completion_status": (
                        provider_completion_status
                        if provider_completion_status is not None
                        else current.provider_completion_status
                    ),
                    "provider_reported_duration_ms": (
                        provider_reported_duration_ms
                        if provider_reported_duration_ms is not None
                        else current.provider_reported_duration_ms
                    ),
                    "take_id": (
                        merged_take_ids[0] if merged_take_ids else current.take_id
                    ),
                    "take_ids": merged_take_ids,
                    "quarantine_path": (
                        merged_quarantines[0] if merged_quarantines else None
                    ),
                    "quarantine_paths": merged_quarantines,
                    "error": GenerationJobError(
                        code=code,
                        message=message[:500],
                        ambiguous_submission=ambiguous,
                    ),
                    "completed_at": now,
                }
            )
            self._replace_generation_job(latest, finished)
            latest.updated_at = now
            return finished

        return self.repository.mutate(job.project_id, finish)

    @staticmethod
    def _validate_generation_source(
        project: CreativeProject,
        run: DirectionRun,
        *,
        adapter: str | None = None,
        require_selected: bool = True,
    ) -> None:
        if require_selected and project.selected_run_id != run.id:
            raise GenerationJobConflictError(
                "external generation requires the currently selected direction"
            )
        if run.status != "SUCCEEDED":
            raise GenerationJobConflictError(
                "external generation requires a succeeded direction"
            )
        if run.source_revision != project.revision:
            raise GenerationJobConflictError(
                "selected direction is stale after the project source changed"
            )
        package = run.outputs.generation_package
        if package is None:
            raise GenerationJobConflictError("selected direction has no generation package")
        if package.vocal_status == "undecided":
            raise GenerationJobConflictError(
                "这份旧方案的人声决策尚未收口；请先让 Agent 根据创作需要补全人声或纯器乐方向。"
            )
        if run.search_round_id is not None:
            if run.search_role is None:
                raise GenerationJobConflictError(
                    "Creative Search direction is missing role lineage"
                )
            search_round = MusicDirectorService._find_search_round(
                project,
                run.search_round_id,
            )
            role_execution = next(
                (
                    item
                    for item in search_round.role_executions
                    if item.role == run.search_role
                    and item.status == "SUCCEEDED"
                    and item.successful_run_id == run.id
                ),
                None,
            )
            if role_execution is None:
                raise GenerationJobConflictError(
                    "selected Creative Search direction has no matching successful role lineage"
                )
            hypothesis = next(
                (
                    item
                    for item in search_round.hypotheses
                    if item.role == run.search_role and item.run_id == run.id
                ),
                None,
            )
            if search_round.status == "COMPLETED" and hypothesis is None:
                raise GenerationJobConflictError(
                    "selected Creative Search direction has no matching hypothesis lineage"
                )
            # Search completeness and pairwise differentiation are exploration
            # evidence, not authorization or physical-safety boundaries.  A
            # creator may select one successful hypothesis before the other
            # directions finish; only the selected Run's role/hypothesis lineage
            # remains a hard integrity requirement here.

    @staticmethod
    def _validate_execution_binding(
        job: GenerationJob,
        request: ExecuteGenerationJobRequest,
    ) -> None:
        MusicDirectorService._validate_generation_payload_integrity(job)
        executable_versions = {
            "eleven_music": EXECUTABLE_ELEVEN_COMPILER_VERSIONS,
            "minimax_music": EXECUTABLE_MINIMAX_COMPILER_VERSIONS,
            "mureka_music": EXECUTABLE_MUREKA_COMPILER_VERSIONS,
            "stable_audio": EXECUTABLE_STABLE_AUDIO_COMPILER_VERSIONS,
            "sunoapi_org": EXECUTABLE_SUNOAPI_COMPILER_VERSIONS,
        }[job.adapter]
        if job.compiler_version not in executable_versions:
            raise GenerationJobConflictError(
                "generation compiler is not an executable frozen version; "
                "create a new zero-cost preflight"
            )
        if request.expected_request_sha256 != job.request_sha256:
            raise GenerationJobConflictError(
                "generation request changed; create a new zero-cost preflight"
            )
        if job.quote.billing_mode != "metered_usd":
            if request.expected_max_cost_usd is not None:
                raise GenerationJobConflictError(
                    "provider-quota authorization must not assert a USD cost cap"
                )
            if (
                request.expected_max_generation_requests
                != job.quote.max_generation_requests
            ):
                raise GenerationJobConflictError(
                    "authorized generation-request cap does not match the persisted quote"
                )
            if request.expected_max_paid_outputs != job.quote.max_paid_outputs:
                raise GenerationJobConflictError(
                    "authorized paid-output cap does not match the persisted quote"
                )
        else:
            if request.expected_max_generation_requests is not None:
                raise GenerationJobConflictError(
                    "metered USD authorization must not assert provider request units"
                )
            if request.expected_max_paid_outputs is not None:
                raise GenerationJobConflictError(
                    "metered USD authorization must not assert paid-output units"
                )
            if (
                request.expected_max_cost_usd is None
                or job.quote.max_cost_usd is None
                or abs(request.expected_max_cost_usd - job.quote.max_cost_usd) > 0.000001
            ):
                raise GenerationJobConflictError(
                    "authorized cost cap does not match the persisted quote"
                )

    @staticmethod
    def _validate_generation_payload_integrity(job: GenerationJob) -> None:
        current_payload_sha256 = canonical_sha256(job.request_payload)
        if current_payload_sha256 != job.payload_sha256:
            raise GenerationJobConflictError(
                "frozen provider payload failed its integrity check; create a new zero-cost preflight"
            )
        if job.projection_contract_status == "LEGACY_HASH_ONLY":
            return
        if job.projection_contract_status != "FROZEN_INTENT_V2":
            raise GenerationJobConflictError("generation projection contract status is unknown")
        required_snapshots = (
            job.input_brief_snapshot,
            job.intent_snapshot,
            job.projection_coverage_snapshot,
            job.projection_loss_snapshot,
            job.projection_coverage_sha256,
        )
        if any(value is None for value in required_snapshots):
            raise GenerationJobConflictError(
                "frozen intent projection snapshots are incomplete; create a new zero-cost preflight"
            )
        if canonical_sha256(job.input_brief_snapshot) != job.input_brief_sha256:
            raise GenerationJobConflictError("frozen input brief failed its integrity check")
        if canonical_sha256(job.intent_snapshot) != job.intent_sha256:
            raise GenerationJobConflictError("frozen music intent failed its integrity check")
        observed_coverage_sha256 = canonical_sha256(
            {
                "intent_coverage": job.projection_coverage_snapshot,
                "projection_loss": job.projection_loss_snapshot,
            }
        )
        if observed_coverage_sha256 != job.projection_coverage_sha256:
            raise GenerationJobConflictError("frozen projection coverage failed its integrity check")

    def _fail_run(
        self,
        project_id: str,
        run_id: str,
        code: str,
        stage: str,
        message: str,
        retryable: bool,
        *,
        budget_forecast: StageBudgetForecast | None = None,
        error_class: str | None = None,
        failure_capsule: StageFailureCapsule | None = None,
    ) -> DirectionRun:
        def fail(project: CreativeProject) -> DirectionRun:
            run = self._find_run(project, run_id)
            if run.status == "CANCELLED":
                return run
            completed_at = datetime.now(timezone.utc)
            failed = run.model_copy(
                update={
                    "status": "FAILED",
                    "current_stage": stage,
                    "error": RunError(
                        code=code,
                        stage=stage,
                        message=message[:500],
                        retryable=retryable,
                        budget_forecast=budget_forecast,
                    ),
                    "completed_at": completed_at,
                }
            )
            if failed.trace and failed.trace[-1].status == "RUNNING":
                failed.trace[-1] = failed.trace[-1].model_copy(
                    update={
                        "status": "FAILED",
                        "output_summary": code,
                        "completed_at": completed_at,
                    }
                )
            if failed.stage_attempts and failed.stage_attempts[-1].status in {
                "QUEUED",
                "SUBMITTING",
                "RESPONSE_RECEIVED",
                "VALIDATING",
            }:
                failed.stage_attempts[-1] = failed.stage_attempts[-1].model_copy(
                    update={
                        "status": "FAILED",
                        "completed_at": completed_at,
                        "error_code": code,
                        "error_class": error_class,
                        "retryable": retryable,
                        "safe_message": message[:500],
                        "failure_capsule": failure_capsule,
                    }
                )
            self._replace_run(project, failed)
            project.updated_at = completed_at
            return failed

        return self.repository.mutate(project_id, fail)

    @staticmethod
    def _source_for_revision_parent(
        project: CreativeProject,
        parent: DirectionRun,
    ) -> CreateProjectRequest:
        source = parent.source_snapshot
        if source is None:
            if parent.source_revision != project.revision:
                raise InvalidRunStateError("parent run source snapshot is unavailable")
            source = project.source
        return source

    @staticmethod
    def _is_quality_guard_run(run: DirectionRun) -> bool:
        return run.current_stage == "quality_guard" or (
            run.error is not None and run.error.stage == "quality_guard"
        )

    def _validate_run_continuation(
        self,
        project: CreativeProject,
        run: DirectionRun,
    ) -> None:
        """Validate every frozen input before advertising or queuing a resume."""

        if run.status not in {"FAILED", "INTERRUPTED"}:
            raise InvalidRunStateError(f"run is {run.status}")
        if self._is_quality_guard_run(run):
            raise InvalidRunStateError(
                "quality_guard runs cannot be resumed; create a corrective "
                "revision or a new direction run"
            )
        if run.engine not in self.agent_engines:
            raise InvalidRunStateError("heuristic runs cannot be resumed")
        if run.source_snapshot is None and run.source_revision != project.revision:
            raise InvalidRunStateError(
                "historical run input cannot be recovered because its source snapshot is missing"
            )
        if (run.work_order is None) != (run.work_order_sha256 is None):
            raise InvalidRunStateError("run work order lineage is incomplete")
        if run.work_order is not None:
            if run.work_order_sha256 != work_order_sha256(run.work_order):
                raise InvalidRunStateError("run work order changed after it was queued")
            if run.budget_policy != run.work_order.budget_boundary:
                raise InvalidRunStateError("run budget boundary changed after it was queued")

        if run.search_round_id is not None:
            raise InvalidRunStateError(
                "Creative Search role runs cannot be resumed as standalone runs; "
                "continue or replace them through the parent Search Round"
            )

        source_for_run = run.source_snapshot or project.source
        revision_context: dict[str, object] | None = None
        is_revision = (
            run.run_purpose in {
                "critic_refinement",
                "take_feedback_refinement",
                "user_refinement",
            }
            or run.parent_run_id is not None
        )
        if is_revision:
            if (
                run.run_purpose
                not in {
                    "critic_refinement",
                    "take_feedback_refinement",
                    "user_refinement",
                }
                or run.parent_run_id is None
            ):
                raise InvalidRunStateError("revision run lineage is incomplete")
            try:
                parent = self._find_run(project, run.parent_run_id)
            except RunNotFoundError as exc:
                raise InvalidRunStateError("revision parent run is missing") from exc
            feedback_basis: TakeFeedbackRevisionBasis | None = None
            user_basis: UserRevisionBasis | None = None
            if run.run_purpose == "user_refinement":
                if not isinstance(run.revision_basis, UserRevisionBasis):
                    raise InvalidRunStateError(
                        "user plan revision basis is missing or has the wrong contract"
                    )
                user_basis = run.revision_basis
                source, _, deterministic_failures = self._validate_user_revision_parent(
                    project,
                    parent,
                    user_basis,
                )
            elif run.run_purpose == "take_feedback_refinement":
                source, _, deterministic_failures = (
                    self._validate_take_feedback_parent(project, parent)
                )
            else:
                source, _, deterministic_failures = self._validate_revision_parent(
                    project,
                    parent,
                )
            if run.source_revision != parent.source_revision:
                raise InvalidRunStateError("revision source revision changed after it was queued")
            if run.source_snapshot is None or run.source_snapshot != source:
                raise InvalidRunStateError("revision source snapshot changed after it was queued")
            if run.source_asset_snapshot != parent.source_asset_snapshot:
                raise InvalidRunStateError("revision source assets changed after it was queued")
            if run.run_purpose == "take_feedback_refinement":
                if not isinstance(run.revision_basis, TakeFeedbackJointRevisionBasis):
                    raise InvalidRunStateError(
                        "take-feedback revision basis is missing or has the wrong contract"
                    )
                try:
                    assert_take_feedback_joint_basis_integrity(run.revision_basis)
                except TakeFeedbackContractError as exc:
                    raise InvalidRunStateError(
                        "take-feedback revision basis failed integrity validation"
                    ) from exc
                feedback_basis = run.revision_basis.take_feedback_basis
                take = next(
                    (item for item in project.takes if item.id == feedback_basis.take_id),
                    None,
                )
                if (
                    take is None
                    or take.project_id != project.id
                    or take.run_id != parent.id
                    or take.sha256 != feedback_basis.take_sha256
                ):
                    raise InvalidRunStateError(
                        "take-feedback source lineage changed after the run was queued"
                    )
            revision_context = self._resolve_revision_context(
                parent,
                user_instruction=run.revision_instruction,
                deterministic_quality_failures=deterministic_failures,
                expected_sha256=run.revision_context_sha256,
                take_feedback_basis=feedback_basis,
                user_revision_basis=user_basis,
            )

        # Continuation expands the internal circuit breaker to the current
        # per-stage recovery policy. It does not impose a creative character
        # quota and it does not authorize any music-generation call.
        if (
            run.engine in self.agent_engines
            and isinstance(run.budget_policy, (AgentRunBudgetPolicy, AgentRunBudgetPolicyV2))
        ):
            prospective_budget = self._expanded_resume_budget(run)
            if prospective_budget is None:
                raise InvalidRunStateError("run has no recoverable budget policy")
            engine = self.agent_engines.get(run.engine)
            if not isinstance(engine, OpenAIAgentEngine):
                raise InvalidRunStateError("run engine cannot produce a continuation forecast")
            try:
                forecast = engine.continuation_forecast(
                    source_for_run,
                    run,
                    revision_context=revision_context,
                    budget_policy=prospective_budget,
                )
            except (ValueError, ValidationError) as exc:
                raise InvalidRunStateError("run continuation contract cannot be compiled") from exc
            if forecast is None:
                raise InvalidRunStateError("run has no unfinished stage to resume")
            if not forecast.feasible:
                raise InvalidRunStateError(
                    "resume would exceed the frozen budget: "
                    f"{forecast.reason_code}; remaining requests="
                    f"{forecast.remaining_requests_before}, required="
                    f"{forecast.total_required_requests}, remaining tokens="
                    f"{forecast.remaining_tokens_before}, required="
                    f"{forecast.total_required_tokens}"
                )

    @staticmethod
    def _expanded_resume_budget(
        run: DirectionRun,
    ) -> AgentRunBudgetPolicy | AgentRunBudgetPolicyV2 | None:
        policy = run.budget_policy
        if isinstance(policy, AgentRunBudgetPolicyV2):
            planned = max(policy.planned_agent_requests, len(run.planned_stages))
            structural = max(
                policy.structural_repair_allowance,
                planned * STRUCTURAL_REPAIRS_PER_STAGE,
            )
            transient = max(
                policy.transient_retry_allowance,
                planned * TRANSIENT_RETRIES_PER_STAGE,
            )
            automatic = max(
                policy.automatic_recovery_allowance,
                structural + transient,
            )
            succeeded_stage_keys = {
                attempt.stage_key
                for attempt in run.stage_attempts
                if attempt.status == "SUCCEEDED"
            }
            unfinished = max(1, planned - len(succeeded_stage_keys))
            resume_allowance = min(
                64,
                128 - planned - automatic,
                max(policy.resume_request_allowance, run.resume_count) + unfinished,
            )
            return policy.model_copy(
                update={
                    "planned_agent_requests": planned,
                    "automatic_recovery_allowance": automatic,
                    "structural_repair_allowance": structural,
                    "transient_retry_allowance": transient,
                    "resume_request_allowance": resume_allowance,
                    "max_agent_requests": planned + automatic + resume_allowance,
                    "max_total_tokens": max(policy.max_total_tokens, 1_000_000),
                }
            )
        if isinstance(policy, AgentRunBudgetPolicy):
            # Historical v1 work orders remain immutable except for the one
            # explicit continuation unit their schema was designed to record.
            resume_allowance = min(4, policy.resume_request_allowance + 1)
            return policy.model_copy(
                update={
                    "resume_request_allowance": resume_allowance,
                    "max_agent_requests": (
                        policy.planned_agent_requests
                        + policy.structural_repair_allowance
                        + resume_allowance
                    ),
                }
            )
        return None

    def _can_resume_run(
        self,
        project: CreativeProject,
        run: DirectionRun,
    ) -> bool:
        try:
            self._validate_run_continuation(project, run)
        except InvalidRunStateError:
            return False
        return True

    @staticmethod
    def _deterministic_quality_failures(
        source: CreateProjectRequest,
        parent: DirectionRun,
    ) -> tuple[str, ...]:
        try:
            # A historical parent is immutable revision evidence.  Accept its
            # complete legacy duration snapshot while continuing to surface
            # every real deterministic contract failure.
            validate_direction_outputs(
                source,
                parent.outputs,
                allow_legacy_provider_duration_plan=True,
            )
        except QualityGateError as exc:
            return tuple(exc.failures)
        return ()

    @staticmethod
    def _missing_complete_output_names(
        source: CreateProjectRequest,
        parent: DirectionRun,
        *,
        include_critique: bool = True,
    ) -> tuple[str, ...]:
        outputs = parent.outputs
        required = {
            "creative_brief": outputs.creative_brief,
            "emotion_profile": outputs.emotion_profile,
            "music_dna": outputs.music_dna,
            "arrangement": outputs.arrangement or None,
            "sound_plan": outputs.sound_plan,
            "generation_package": outputs.generation_package,
            "duration_plan": outputs.duration_plan,
        }
        if include_critique:
            required["critique"] = outputs.critique
        expects_vocals = source.creation_mode == "vocal_song" or source.vocals == "vocal"
        if expects_vocals:
            required["song_plan"] = outputs.song_plan
            required["vocal_design"] = outputs.vocal_design
        return tuple(name for name, value in required.items() if value is None)

    def _validate_revision_parent(
        self,
        project: CreativeProject,
        parent: DirectionRun,
    ) -> tuple[CreateProjectRequest, Critique, tuple[str, ...]]:
        """Apply one parent gate for revision preview, creation, and execution."""

        quality_blocked = (
            parent.status == "NEEDS_REVIEW"
            and self._is_quality_guard_run(parent)
        )
        if parent.status != "SUCCEEDED" and not quality_blocked:
            raise InvalidRunStateError(
                "Critic optimization requires a SUCCEEDED parent direction or a "
                "NEEDS_REVIEW parent blocked at quality_guard"
            )

        source = self._source_for_revision_parent(project, parent)
        critic = parent.outputs.critique
        if critic is None:
            raise InvalidRunStateError(
                "Critic optimization requires the parent Critic output"
            )
        deterministic_failures = self._deterministic_quality_failures(source, parent)

        if quality_blocked:
            missing_outputs = self._missing_complete_output_names(source, parent)
            if missing_outputs:
                raise InvalidRunStateError(
                    "quality-guard corrective revision requires complete outputs; missing: "
                    + ", ".join(missing_outputs)
                )
            if not deterministic_failures:
                raise InvalidRunStateError(
                    "quality-guard failures are no longer reproducible; revalidate the parent run"
                )
        elif not critic.risks and not critic.next_actions:
            raise InvalidRunStateError(
                "Critic optimization requires at least one risk or next action"
            )

        return source, critic, deterministic_failures

    def _validate_take_feedback_parent(
        self,
        project: CreativeProject,
        parent: DirectionRun,
    ) -> tuple[CreateProjectRequest, Critique | None, tuple[str, ...]]:
        """Validate a listening-led revision without fabricating Critic evidence."""

        if parent.status != "SUCCEEDED":
            raise InvalidRunStateError(
                "Listening-feedback optimization requires a completed parent direction"
            )
        source = self._source_for_revision_parent(project, parent)
        missing_outputs = self._missing_complete_output_names(
            source,
            parent,
            include_critique=False,
        )
        if missing_outputs:
            raise InvalidRunStateError(
                "Listening-feedback optimization requires complete creative outputs; missing: "
                + ", ".join(missing_outputs)
            )
        deterministic_failures = self._deterministic_quality_failures(source, parent)
        return source, parent.outputs.critique, deterministic_failures

    @staticmethod
    def _multiset_excess(
        source_lines: tuple[str, ...],
        baseline_lines: tuple[str, ...],
    ) -> list[str]:
        remaining = Counter(baseline_lines)
        excess: list[str] = []
        for line in source_lines:
            if remaining[line] > 0:
                remaining[line] -= 1
            else:
                excess.append(line)
        return excess

    def _build_run_quality_review(
        self,
        source: CreateProjectRequest,
        run: DirectionRun,
    ) -> RunQualityReview:
        parsed_user = parse_lyrics_seed(
            source.lyrics_seed or "",
            project_title=source.title,
        )
        user_lines = parsed_user.lyric_lines
        song_plan = run.outputs.song_plan
        song_plan_lines = tuple(
            line.strip()
            for section in (song_plan.sections if song_plan is not None else [])
            if section.section_type == "vocal"
            for line in section.lyrics
            if line.strip()
        )
        section_labels = (
            [section.name for section in song_plan.sections]
            if song_plan is not None
            else []
        )
        package = run.outputs.generation_package
        package_lines = parse_lyrics_seed(
            package.lyric_content if package and package.lyric_content else "",
            allowed_section_labels=section_labels,
        ).lyric_lines

        missing_user_lines = self._multiset_excess(user_lines, song_plan_lines)
        additional_song_plan_lines = self._multiset_excess(
            song_plan_lines,
            user_lines,
        )
        user_counts = Counter(user_lines)
        if not user_lines:
            expected_origin = "agent_original"
        elif all(
            line in user_counts for line in song_plan_lines
        ):
            expected_origin = "user_provided"
        else:
            expected_origin = "mixed"
        issue_codes = list(self._deterministic_quality_failures(source, run))
        lyric_scope = any(
            code.startswith("supplied_lyric")
            or code.startswith("lyrics_seed")
            or code.startswith("vocal_song_lyric")
            or code
            in {
                "vocal_song_missing_song_plan",
                "vocal_song_missing_lyric_content",
                "generation_package_lyrics_mismatch_song_plan",
            }
            for code in issue_codes
        )
        origin = song_plan.lyrics_origin if song_plan is not None else None
        origin_text = origin or "未提供"
        if not lyric_scope:
            summary = (
                f"确定性质检发现 {len(issue_codes)} 项问题："
                f"{', '.join(issue_codes) or '未复现稳定问题码'}。"
                "这些问题不属于用户歌词保真冲突；歌词计数仅作为只读背景证据。"
            )
            recommended_instruction = (
                "逐项修复列出的确定性质检问题，保持用户已有硬约束与无关歌词内容不变；"
                "不要把非歌词问题转换成歌词改写任务。"
            )
        else:
            summary = (
                f"用户原词 {len(user_lines)} 行，Song Plan {len(song_plan_lines)} 行，"
                f"缺少 {len(missing_user_lines)} 个用户歌词行次，存在 "
                f"{len(additional_song_plan_lines)} 个额外 Song Plan 歌词行次；"
                f"Generation Package 交接 {len(package_lines)} 行。"
                f"Song Plan 来源标记为 {origin_text}，按当前实际内容应为 {expected_origin}。"
            )
        if lyric_scope and user_lines:
            recommended_instruction = (
                "以用户提供的原词为硬约束：恢复所有缺失的用户歌词行并保持相对顺序；"
                "额外原创或重复行次可按结构需要保留、改写或删除。若含用户原词之外的"
                "真正新增文字，将 lyrics_origin 设为 mixed，否则设为 user_provided；"
                "并让 Generation Package 的 lyric_content 与修正后的 Song Plan 完全一致。"
            )
        elif lyric_scope:
            recommended_instruction = (
                "修复列出的确定性质检问题，保持歌词来源为 agent_original，"
                "并让 Generation Package 的 lyric_content 与 Song Plan 完全一致。"
            )

        return RunQualityReview(
            project_id=run.project_id,
            run_id=run.id,
            scope="lyrics" if lyric_scope else "general",
            issue_codes=issue_codes,
            user_lyric_line_count=len(user_lines),
            song_plan_lyric_line_count=len(song_plan_lines),
            generation_package_lyric_line_count=len(package_lines),
            missing_user_lyric_lines=missing_user_lines,
            additional_song_plan_lyric_lines=additional_song_plan_lines,
            song_plan_lyrics_origin=origin,
            expected_origin=expected_origin,
            package_matches_user_lyrics=package_lines == user_lines,
            package_matches_song_plan=package_lines == song_plan_lines,
            summary=summary,
            recommended_instruction=recommended_instruction,
        )

    @staticmethod
    def _build_revision_context(
        parent: DirectionRun,
        *,
        user_instruction: str | None,
        deterministic_quality_failures: tuple[str, ...],
        take_feedback_basis: TakeFeedbackRevisionBasis | None = None,
        user_revision_basis: UserRevisionBasis | None = None,
    ) -> dict[str, object]:
        critic = parent.outputs.critique
        if take_feedback_basis is not None and user_revision_basis is not None:
            raise InvalidRunStateError("revision cannot mix listening and plan-edit contexts")
        if user_revision_basis is not None:
            context: dict[str, object] = {
                "context_version": "user-plan-revision-context-v1",
                "parent_run_id": parent.id,
                "parent_revision_number": parent.revision_number,
                "parent_status": parent.status,
                "deterministic_quality_failures": list(
                    deterministic_quality_failures
                ),
                "baseline_complete_outputs": parent.outputs.model_dump(
                    mode="json", exclude_none=True
                ),
                "user_plan_refinement": _user_revision_basis_context_dump(
                    user_revision_basis
                ),
                "user_instruction": user_instruction,
            }
            if critic is not None:
                context["critic_reference"] = {
                    "overall_score": critic.overall_score,
                    "strengths_to_preserve": critic.strengths,
                    "risks_to_resolve": critic.risks,
                    "next_actions_to_apply": critic.next_actions,
                    "human_review_questions": critic.human_review_questions,
                    "evidence_boundary": critic.score_basis,
                }
            return context
        if take_feedback_basis is None:
            if critic is None:
                raise InvalidRunStateError("revision parent has no Critic output")
            return {
                "context_version": "critic-revision-context-v2",
                "parent_run_id": parent.id,
                "parent_revision_number": parent.revision_number,
                "parent_status": parent.status,
                "deterministic_quality_failures": list(
                    deterministic_quality_failures
                ),
                "baseline_complete_outputs": parent.outputs.model_dump(
                    mode="json", exclude_none=True
                ),
                "critic_focus": {
                    "overall_score": critic.overall_score,
                    "strengths_to_preserve": critic.strengths,
                    "risks_to_resolve": critic.risks,
                    "next_actions_to_apply": critic.next_actions,
                    "human_review_questions": critic.human_review_questions,
                },
                "user_instruction": user_instruction,
            }
        context: dict[str, object] = {
            "context_version": "take-feedback-revision-context-v1",
            "parent_run_id": parent.id,
            "parent_revision_number": parent.revision_number,
            "parent_status": parent.status,
            "deterministic_quality_failures": list(
                deterministic_quality_failures
            ),
            "baseline_complete_outputs": parent.outputs.model_dump(
                mode="json", exclude_none=True
            ),
            "take_feedback": take_feedback_basis.model_dump(mode="json"),
            "user_instruction": user_instruction,
        }
        if critic is not None:
            context["critic_focus"] = {
                "overall_score": critic.overall_score,
                "strengths_to_preserve": critic.strengths,
                "risks_to_resolve": critic.risks,
                "next_actions_to_apply": critic.next_actions,
                "human_review_questions": critic.human_review_questions,
            }
        return context

    @staticmethod
    def _build_legacy_revision_context(
        parent: DirectionRun,
        *,
        user_instruction: str | None,
    ) -> dict[str, object]:
        """Rebuild the exact pre-v0.8.1 context for append-only Run compatibility."""

        critic = parent.outputs.critique
        if critic is None:
            raise InvalidRunStateError("revision parent has no Critic output")
        return {
            "parent_run_id": parent.id,
            "parent_revision_number": parent.revision_number,
            "baseline_complete_outputs": parent.outputs.model_dump(
                mode="json", exclude_none=True
            ),
            "critic_focus": {
                "overall_score": critic.overall_score,
                "strengths_to_preserve": critic.strengths,
                "risks_to_resolve": critic.risks,
                "next_actions_to_apply": critic.next_actions,
                "human_review_questions": critic.human_review_questions,
            },
            "user_instruction": user_instruction,
        }

    def _build_schema_v8_revision_context(
        self,
        parent: DirectionRun,
        *,
        user_instruction: str | None,
    ) -> dict[str, object]:
        """Rebuild contexts frozen before lyric-section role migration in Schema v9."""

        context = deepcopy(
            self._build_legacy_revision_context(
                parent,
                user_instruction=user_instruction,
            )
        )
        outputs = context.get("baseline_complete_outputs")
        if isinstance(outputs, dict):
            song_plan = outputs.get("song_plan")
            if isinstance(song_plan, dict):
                sections = song_plan.get("sections")
                if isinstance(sections, list):
                    for section in sections:
                        if isinstance(section, dict):
                            section.pop("role", None)
                            section.pop("section_type", None)
        return context

    def _resolve_revision_context(
        self,
        parent: DirectionRun,
        *,
        user_instruction: str | None,
        deterministic_quality_failures: tuple[str, ...],
        expected_sha256: str | None,
        take_feedback_basis: TakeFeedbackRevisionBasis | None = None,
        user_revision_basis: UserRevisionBasis | None = None,
    ) -> dict[str, object]:
        """Resolve a frozen v2 or legacy context without silently changing its hash."""

        if expected_sha256 is None:
            raise InvalidRunStateError("revision context hash is missing")
        current = self._build_revision_context(
            parent,
            user_instruction=user_instruction,
            deterministic_quality_failures=deterministic_quality_failures,
            take_feedback_basis=take_feedback_basis,
            user_revision_basis=user_revision_basis,
        )
        if self._revision_context_sha256(current) == expected_sha256:
            return current
        # Phase 12 deliberately downgraded model-specific timing and undecided-
        # vocal rules from hard gates to creative targets. A corrective Run
        # queued before that change must still be able to resume with its exact
        # original hashed context after the parent is revalidated.
        historical_failures = self._legacy_phase11_quality_failures(parent)
        if historical_failures != deterministic_quality_failures:
            historical_parent = parent.model_copy(update={"status": "NEEDS_REVIEW"})
            historical = self._build_revision_context(
                historical_parent,
                user_instruction=user_instruction,
                deterministic_quality_failures=historical_failures,
                take_feedback_basis=take_feedback_basis,
                user_revision_basis=user_revision_basis,
            )
            if self._revision_context_sha256(historical) == expected_sha256:
                return historical
        # Feedback revisions created before this contract stored the Critic-only
        # v2 context. Preserve their frozen hashes when Critic evidence exists.
        if take_feedback_basis is not None and parent.outputs.critique is not None:
            critic_only = self._build_revision_context(
                parent,
                user_instruction=user_instruction,
                deterministic_quality_failures=deterministic_quality_failures,
            )
            if self._revision_context_sha256(critic_only) == expected_sha256:
                return critic_only
            if historical_failures != deterministic_quality_failures:
                historical_parent = parent.model_copy(update={"status": "NEEDS_REVIEW"})
                historical_critic_only = self._build_revision_context(
                    historical_parent,
                    user_instruction=user_instruction,
                    deterministic_quality_failures=historical_failures,
                )
                if self._revision_context_sha256(historical_critic_only) == expected_sha256:
                    return historical_critic_only
        if parent.outputs.critique is None:
            raise InvalidRunStateError(
                "revision context changed after the run was queued"
            )
        legacy = self._build_legacy_revision_context(
            parent,
            user_instruction=user_instruction,
        )
        if self._revision_context_sha256(legacy) == expected_sha256:
            return legacy
        schema_v8 = self._build_schema_v8_revision_context(
            parent,
            user_instruction=user_instruction,
        )
        if self._revision_context_sha256(schema_v8) == expected_sha256:
            return schema_v8
        raise InvalidRunStateError(
            "revision context changed after the run was queued"
        )

    @staticmethod
    def _legacy_phase11_quality_failures(
        parent: DirectionRun,
    ) -> tuple[str, ...]:
        """Reconstruct only the retired Phase 11 soft gates for hash recovery."""

        source = parent.source_snapshot
        if source is None:
            return ()
        failures: list[str] = []
        sections = parent.outputs.arrangement
        if sections:
            if sections[0].start_seconds != 0:
                failures.append("arrangement_must_start_at_zero")
            if sections[-1].end_seconds != source.target_duration_seconds:
                failures.append("arrangement_must_end_at_target_duration")
            for previous, current in zip(sections, sections[1:]):
                if previous.end_seconds != current.start_seconds:
                    failures.append("arrangement_has_gap_or_overlap")
                    break
        package = parent.outputs.generation_package
        if package is None:
            return tuple(failures)
        if source.creation_mode == "vocal_song" or source.vocals == "vocal":
            expected_vocal_status = "required"
        elif source.creation_mode == "instrumental_music" or source.vocals == "instrumental":
            expected_vocal_status = "forbidden"
        else:
            expected_vocal_status = "undecided"
        if package.vocal_status != expected_vocal_status:
            failures.append("generation_package_vocal_status_mismatch")
        if expected_vocal_status == "undecided":
            if "人声角色未决" not in package.prompt_zh:
                failures.append("undecided_vocal_marker_missing_zh")
            if "Vocal role remains undecided" not in package.prompt_en:
                failures.append("undecided_vocal_marker_missing_en")
        return tuple(failures)

    @staticmethod
    def _revision_context_sha256(context: dict[str, object]) -> str:
        encoded = json.dumps(
            context,
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    @staticmethod
    def _preserve_run_lineage(
        snapshot: DirectionRun,
        queued: DirectionRun,
    ) -> DirectionRun:
        return snapshot.model_copy(
            update={
                "run_purpose": queued.run_purpose,
                "parent_run_id": queued.parent_run_id,
                "revision_number": queued.revision_number,
                "revision_reason": queued.revision_reason,
                "revision_instruction": queued.revision_instruction,
                "revision_context_sha256": queued.revision_context_sha256,
                "revision_basis": queued.revision_basis,
                "user_revision_effect": queued.user_revision_effect,
                "feedback_interpretation": queued.feedback_interpretation,
                "change_manifest": queued.change_manifest,
                "creative_skill_packs": queued.creative_skill_packs,
                "revision_dispositions": queued.revision_dispositions,
                "revision_unresolved_items": queued.revision_unresolved_items,
                "search_round_id": queued.search_round_id,
                "search_role": queued.search_role,
                "search_instruction": queued.search_instruction,
                "source_asset_snapshot": queued.source_asset_snapshot,
                "planned_stages": queued.planned_stages,
                "task_graph": queued.task_graph,
                "work_order": queued.work_order,
                "work_order_sha256": queued.work_order_sha256,
                "creative_contract": queued.creative_contract,
                "creative_contract_sha256": queued.creative_contract_sha256,
                "budget_policy": queued.budget_policy,
            }
        )

    def _queue_search_role_run(
        self,
        project_id: str,
        round_id: str,
        role: SearchRole,
    ) -> DirectionRun:
        now = datetime.now(timezone.utc)

        def queue(project: CreativeProject) -> DirectionRun:
            search_round = self._find_search_round(project, round_id)
            if search_round.status != "RUNNING":
                raise SearchRoundConflictError(
                    f"search round is {search_round.status}"
                )
            execution = self._find_role_execution(search_round, role)
            if execution.status == "SUCCEEDED":
                raise SearchRoundConflictError(f"search role {role} already succeeded")
            if len(execution.attempt_run_ids) >= 8:
                raise SearchRoundConflictError(
                    f"search role {role} reached the local retry safety limit"
                )
            run = DirectionRun(
                id=str(uuid4()),
                project_id=project.id,
                source_revision=search_round.source_revision,
                engine=search_round.engine,
                engine_version=self.agent_engines[search_round.engine].engine_version,
                model=search_round.model or self.agent_engines[search_round.engine].model,
                status="QUEUED",
                current_stage="queued",
                planned_stages=OpenAIAgentEngine.planned_stages(
                    search_round.source_snapshot
                ),
                task_graph=[node.model_copy(deep=True) for node in search_round.task_graph],
                work_order=(
                    search_round.work_order.model_copy(deep=True)
                    if search_round.work_order is not None
                    else None
                ),
                work_order_sha256=search_round.work_order_sha256,
                budget_policy=(
                    search_round.work_order.budget_boundary.model_copy(deep=True)
                    if search_round.work_order is not None
                    else None
                ),
                source_snapshot=search_round.source_snapshot.model_copy(deep=True),
                source_asset_snapshot=[
                    asset.model_copy(deep=True)
                    for asset in search_round.source_asset_snapshot
                ],
                search_round_id=search_round.id,
                search_role=role,
                search_instruction=json.dumps(
                    role_search_context(search_round, role),
                    ensure_ascii=False,
                    sort_keys=True,
                ),
                created_at=now,
            )
            project.runs.append(run)
            updated_execution = execution.model_copy(
                update={
                    "status": "RUNNING",
                    "attempt_run_ids": [*execution.attempt_run_ids, run.id],
                    "successful_run_id": None,
                    "error": None,
                    "started_at": execution.started_at or now,
                    "completed_at": None,
                }
            )
            executions = [
                updated_execution if item.role == role else item
                for item in search_round.role_executions
            ]
            updated_round = search_round.model_copy(
                update={"role_executions": executions, "updated_at": now}
            )
            updated_round = updated_round.model_copy(
                update={
                    "budget_usage": self._search_budget_usage(project, updated_round)
                }
            )
            self._replace_search_round(project, updated_round)
            project.updated_at = now
            return run

        return self.repository.mutate(project_id, queue)

    def _record_search_role_result(
        self,
        project_id: str,
        round_id: str,
        role: SearchRole,
        run: DirectionRun,
    ) -> CreativeSearchRound:
        now = datetime.now(timezone.utc)

        def record(project: CreativeProject) -> CreativeSearchRound:
            search_round = self._find_search_round(project, round_id)
            if search_round.status == "CANCELLED":
                return search_round
            execution = self._find_role_execution(search_round, role)
            if not execution.attempt_run_ids or execution.attempt_run_ids[-1] != run.id:
                raise SearchRoundConflictError("search role attempt lineage changed")
            mapped_status = (
                "SUCCEEDED"
                if run.status == "SUCCEEDED"
                else "CANCELLED"
                if run.status == "CANCELLED"
                else "INTERRUPTED"
                if run.status == "INTERRUPTED"
                else "FAILED"
            )
            error = None
            if run.error is not None:
                error = f"{run.error.code}: {run.error.message}"[:1000]
            elif mapped_status != "SUCCEEDED":
                error = f"direction run ended as {run.status}"
            updated_execution = execution.model_copy(
                update={
                    "status": mapped_status,
                    "successful_run_id": run.id if mapped_status == "SUCCEEDED" else None,
                    "error": error,
                    "completed_at": now,
                }
            )
            executions = [
                updated_execution if item.role == role else item
                for item in search_round.role_executions
            ]
            updated_round = search_round.model_copy(
                update={"role_executions": executions, "updated_at": now}
            )
            updated_round = updated_round.model_copy(
                update={
                    "budget_usage": self._search_budget_usage(project, updated_round)
                }
            )
            self._replace_search_round(project, updated_round)
            project.updated_at = now
            return updated_round

        return self.repository.mutate(project_id, record)

    def _pause_search_for_budget(
        self,
        project_id: str,
        round_id: str,
    ) -> CreativeSearchRound:
        now = datetime.now(timezone.utc)

        def pause(project: CreativeProject) -> CreativeSearchRound:
            search_round = self._find_search_round(project, round_id)
            issue = (
                "Creative Search paused before the next role because its frozen "
                "agent-request or token budget was exhausted"
            )
            paused = search_round.model_copy(
                update={
                    "status": "PARTIAL",
                    "quality_audit": search_round.quality_audit.model_copy(
                        update={"status": "NOT_RUN", "issues": [issue], "audited_at": None}
                    ),
                    "updated_at": now,
                }
            )
            self._replace_search_round(project, paused)
            project.updated_at = now
            return paused

        return self.repository.mutate(project_id, pause)

    @staticmethod
    def _search_budget_usage(
        project: CreativeProject,
        search_round: CreativeSearchRound,
    ) -> SearchBudgetUsage:
        attempt_ids = {
            run_id
            for execution in search_round.role_executions
            for run_id in execution.attempt_run_ids
        }
        runs = [run for run in project.runs if run.id in attempt_ids]
        return SearchBudgetUsage(
            direction_runs_started=len(runs),
            agent_requests=sum(run.usage.requests for run in runs),
            total_tokens=sum(run.usage.total_tokens for run in runs),
        )

    @staticmethod
    def _search_budget_allows_next(
        search_round: CreativeSearchRound,
        *,
        planned_requests: int,
    ) -> bool:
        usage = search_round.budget_usage
        policy = search_round.budget_policy
        return (
            usage.agent_requests + planned_requests <= policy.max_agent_requests
            and usage.total_tokens < policy.max_total_tokens
        )

    def _has_active_search_round(self) -> bool:
        return any(
            search_round.status == "RUNNING"
            for project in self.repository.list()
            for search_round in project.search_rounds
        )

    def _has_active_agent_run(self) -> bool:
        return any(
            run.engine in self.agent_engines and run.status in {"QUEUED", "RUNNING"}
            for project in self.repository.list()
            for run in project.runs
        )

    @staticmethod
    def _find_search_round(
        project: CreativeProject,
        round_id: str,
    ) -> CreativeSearchRound:
        for search_round in project.search_rounds:
            if search_round.id == round_id:
                return search_round
        raise SearchRoundNotFoundError(round_id)

    @staticmethod
    def _replace_search_round(
        project: CreativeProject,
        replacement: CreativeSearchRound,
    ) -> None:
        for index, search_round in enumerate(project.search_rounds):
            if search_round.id == replacement.id:
                project.search_rounds[index] = replacement
                return
        raise SearchRoundNotFoundError(replacement.id)

    @staticmethod
    def _find_role_execution(
        search_round: CreativeSearchRound,
        role: SearchRole,
    ) -> SearchRoleExecution:
        for execution in search_round.role_executions:
            if execution.role == role:
                return execution
        raise SearchRoundConflictError(f"search role {role} is missing")

    @staticmethod
    def _find_run(project: CreativeProject, run_id: str) -> DirectionRun:
        for run in project.runs:
            if run.id == run_id:
                return run
        raise RunNotFoundError(run_id)

    @staticmethod
    def _replace_run(project: CreativeProject, replacement: DirectionRun) -> None:
        for index, run in enumerate(project.runs):
            if run.id == replacement.id:
                project.runs[index] = replacement
                return
        raise RunNotFoundError(replacement.id)

    @staticmethod
    def _find_generation_job(project: CreativeProject, job_id: str) -> GenerationJob:
        for job in project.generation_jobs:
            if job.id == job_id:
                return job
        raise GenerationJobNotFoundError(job_id)

    @staticmethod
    def _replace_generation_job(
        project: CreativeProject,
        replacement: GenerationJob,
    ) -> None:
        for index, job in enumerate(project.generation_jobs):
            if job.id == replacement.id:
                project.generation_jobs[index] = replacement
                return
        raise GenerationJobNotFoundError(replacement.id)

    @staticmethod
    def _evidence_attributes(run: DirectionRun) -> list[str]:
        outputs = run.outputs
        attributes: list[str] = []
        if outputs.music_dna:
            attributes.extend([outputs.music_dna.genre, outputs.music_dna.dynamic_arc])
        if outputs.emotion_profile:
            attributes.extend(outputs.emotion_profile.dominant[:3])
        return list(dict.fromkeys(attributes))[:6]
